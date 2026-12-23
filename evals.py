import asyncio
import sys
import re
from mcp import Client, StdioServerParameters
from agent_graph import SERVER, build_app, run_question
from mcp_tools import to_langchain_tool
from langfuse import get_client
from agent_graph import langfuse_handler

RUNS_PER_CASE = 3   # 1 while debugging, 3 for the real baseline

CASES = [
    {
        "id": "cleo-active-count",
        "question": "How many active conditions does Cleo have?",
        "must_contain": ["11"],
        "expected_tools": ["get_conditions"],
    },
    {
        "id": "list-all-patients",
        "question": "Which patients do we have?",
        "must_contain": ["Cleo", "Cyndy", "Fernando", "Ignacio", "Julio"],
        "expected_tools": ["list_patients"],
    },
    {
        "id": "unknown-patient",
        "question": "What are the conditions of patient 123?",
        "must_contain": ["123"],
        "expected_tools": ["get_conditions"],
    },
    {
        "id": "fernando-active-count",
        "question": "How many active conditions does Fernando have?",
        "must_contain": ["12"],
        "expected_tools": ["get_conditions"],
    },
    {
        "id": "ignacio-age",
        "question": "How old is Ignacio?",
        "must_contain": ["95"],
        "expected_tools": ["list_patients"],
    },
    {
        "id": "julio-only-active",
        "question": "what is Julio's only active condition?",
        "must_contain": ["Medication review"],
        "expected_tools": ["get_conditions"],
    },
    {
        "id": "oldest-patient",
        "question": "Who is the oldest patient?",
        "must_contain": ["Ignacio"],
        "expected_tools": ["list_patients"],
    },
    {
        "id": "fernando-total-count",
        "question": "How many conditions has Fernando had in total, including resolved ones?",
        "must_contain": ["52"],
        "expected_tools": ["get_conditions"],
    },
    {
        "id": "ignacio-resolved-count",
        "question": "How many of Ignacio's conditions are resolved?",
        "must_contain": ["21"],
        "expected_tools": ["get_conditions"],
    },
    {
        "id": "fernando-smoking",
        "question": "Has Fernando ever smoked?",
        "must_contain": ["17"],
        "expected_tools": ["search_notes"],
    },
    {
        "id": "fernando-inhaler",
        "question": "Which inhaler does Fernando use?",
        "must_contain": ["albuterol"],
        "expected_tools": ["search_notes"],
    },
    {
        "id": "ignacio-bp-medication",
        "question": "What medication does Ignacio take for blood pressure?",
        "must_contain": ["lisinopril"],
        "expected_tools": ["search_notes"],
    },
    {
        "id": "fernando-allergies",
        "question": "What is Fernando allergic to?",
        "must_contain": ["aspirin"],
        "expected_tools": ["search_notes"],
    },
]


def check(case: dict, answer: str, tool_calls: list[dict]) -> list[str]:
    """Return a list of failure messages. Empty list = pass."""
    failures = []
    for text in case["must_contain"]:
        if not re.search(rf"\b{re.escape(text)}\b", answer, re.IGNORECASE):
            failures.append(f"answer missing '{text}'")
    tools = [call["name"] for call in tool_calls]
    for tool in case["expected_tools"]:
        if tool not in tools:
            failures.append(f"tool not called: {tool}")
    return failures

async def main():

    passed = total = 0

    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    async with Client(params) as client:         # the server stays open while the agent runs
        listed = await client.list_tools()
        tools = [to_langchain_tool(client, t) for t in listed.tools]

        app = build_app(tools)

        for case in CASES:
            for run in range(RUNS_PER_CASE):
                thread_id = f"{case['id']}-{run}"
                answer, tool_calls = await run_question(app, case["question"], thread_id, tags=["eval"])
                failures = check(case, answer, tool_calls)
                get_client().create_score(
                    trace_id=langfuse_handler.last_trace_id,
                    name="eval_pass",
                    value=0 if failures else 1,
                    data_type="BOOLEAN",
                    comment="; ".join(failures) or None,  # the failure reasons, visible in Langfuse
                )
                total += 1
                if not failures:
                    passed += 1
                    print(f"PASS {thread_id}")
                else:
                    for failure in failures:
                        print(f"   - {failure}")
                    print(f"FAIL {thread_id}")
                    print(f"   answer: {answer[:150]}")
        get_client().flush()
        print(f"TOTAL: {passed}/{total} ({passed / total:.0%})")


if __name__ == "__main__":
    asyncio.run(main())