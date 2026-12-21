import asyncio
import logging
import sys
import uuid
from contextlib import asynccontextmanager

import anthropic
from fastapi import FastAPI, HTTPException
from langfuse import get_client
from langgraph.errors import GraphRecursionError
from mcp import Client, StdioServerParameters
from pydantic import BaseModel, Field

from agent_graph import SERVER, build_app, run_question
from mcp_tools import to_langchain_tool

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(api: FastAPI):
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with Client(params) as client:
        listed = await client.list_tools()
        tools = [to_langchain_tool(client, t) for t in listed.tools]
        api.state.agent = build_app(tools)

        yield                      # ← the API serves requests while we're paused here
    get_client().flush()           # on shutdown: send any pending traces


api = FastAPI(title="Patient Record Assistant", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    thread_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9-]{1,64}$")


class AskResponse(BaseModel):
    answer: str
    tools_used: list[str]
    thread_id: str


@api.get("/health")
async def health():
    return {"status": "ok"}


@api.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest):
    thread_id = body.thread_id or str(uuid.uuid4())
    try:
        async with asyncio.timeout(60):
            answer, tool_calls = await run_question(api.state.agent, body.question, thread_id)
    except TimeoutError:
        logger.warning("Agent run timed out after 60s (thread_id=%s)", thread_id)
        raise HTTPException(status_code=504, detail="The request took too long. Please try again.")
    except GraphRecursionError:
        logger.warning("Agent hit the recursion limit without finishing (thread_id=%s)", thread_id)
        raise HTTPException(
            status_code=422,
            detail="The assistant couldn't finish answering this question. Try rephrasing it more specifically.",
        )
    except anthropic.RateLimitError:
        logger.error("Anthropic rate limit hit (thread_id=%s)", thread_id)
        raise HTTPException(status_code=503, detail="The service is busy right now. Please try again shortly.")
    except anthropic.APIError as exc:
        logger.exception("Anthropic API error: %s (thread_id=%s)", type(exc).__name__, thread_id)
        raise HTTPException(status_code=502, detail="The language model service failed. Please try again later.")
    tools = [call["name"] for call in tool_calls]
    return AskResponse(answer=answer, tools_used=tools, thread_id=thread_id)