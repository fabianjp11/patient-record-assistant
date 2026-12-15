import sys
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langfuse import get_client
from mcp import Client, StdioServerParameters
from pydantic import BaseModel, Field

from agent_graph import SERVER, build_app, run_question
from mcp_tools import to_langchain_tool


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
    thread_id: str | None = None   # send it again to continue a conversation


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
    answer, tool_calls = await run_question(api.state.agent, body.question, thread_id)
    tools = [call["name"] for call in tool_calls]
    return AskResponse(answer=answer, tools_used=tools, thread_id=thread_id)