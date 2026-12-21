import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient
from langgraph.errors import GraphRecursionError
from api import api

@pytest.fixture
def client():
    api.state.agent = None        # never used: run_question is fake
    return TestClient(api)

def fake_run_question(monkeypatch, error=None):
    async def fake(app, question, thread_id, tags=None):
        if error:
            raise error
        return "Fake answer", [{"name": "get_conditions"}]
    monkeypatch.setattr("api.run_question", fake)

def test_ask_returns_answer(client, monkeypatch):
    fake_run_question(monkeypatch)
    response = client.post("/ask", json={"question": "Hi", "thread_id": "abc-1"})
    assert response.status_code == 200
    assert response.json() == {"answer": "Fake answer", "tools_used": ["get_conditions"], "thread_id": "abc-1"}

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_ask_generates_thread_id(client, monkeypatch):
    fake_run_question(monkeypatch)
    response = client.post("/ask", json={"question": "Hi"})
    assert response.status_code == 200
    assert response.json()["thread_id"]

@pytest.mark.parametrize("body", [
    {"question": ""},
    {"question": "x" * 501},
    {},
    {"question": "Hi", "thread_id": "string!"},
])
def test_invalid_requests_return_422(client, monkeypatch, body):
    fake_run_question(monkeypatch)
    response = client.post("/ask", json=body)
    assert response.status_code == 422


REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

@pytest.mark.parametrize("error, status", [
    (TimeoutError(), 504),
    (GraphRecursionError("secret detail"), 422),
    (anthropic.RateLimitError("secret detail", response=httpx2.Response(429, request=REQUEST), body=None), 503),
    (anthropic.APIConnectionError(message="secret detail", request=REQUEST), 502),
])
def test_errors_map_to_status(client, monkeypatch, error, status):
    fake_run_question(monkeypatch, error=error)
    response = client.post("/ask", json={"question": "Hi"})
    assert response.status_code == status
    assert "secret detail" not in response.text