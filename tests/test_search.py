import numpy as np
import pytest

import mcp_server
import notes_index
from mcp.server.mcpserver.exceptions import ToolError

WORDS = ["smok", "allerg", "inhaler", "pain"]


def fake_vector(text: str) -> np.ndarray:
    """One number per keyword (how often it appears), normalized like the real model."""
    vector = np.array([text.lower().count(word) for word in WORDS] + [0.1], dtype=np.float32)
    return vector / np.linalg.norm(vector)


class FakeModel:
    def __init__(self):
        self.passage_calls = 0

    def passage_embed(self, texts):
        self.passage_calls += 1
        return (fake_vector(text) for text in texts)

    def query_embed(self, query):
        return iter([fake_vector(query)])


CHUNKS = [
    {"patient_id": "p1", "patient_name": "Ann", "note_id": "n1", "date": "2020-01-01",
     "section": "Social History", "text": "Quit smoking."},
    {"patient_id": "p1", "patient_name": "Ann", "note_id": "n2", "date": "2021-01-01",
     "section": "Allergies", "text": "Allergic to aspirin."},
    {"patient_id": "p2", "patient_name": "Bob", "note_id": "n3", "date": "2022-01-01",
     "section": "Social History", "text": "Never smoked."},
    # Same text as n1 apart from the date and the extra space.
    {"patient_id": "p1", "patient_name": "Ann", "note_id": "n4", "date": "2023-01-01",
     "section": "Social History", "text": "Quit  smoking."},
]


@pytest.fixture
def fake_model(monkeypatch, tmp_path):
    model = FakeModel()
    monkeypatch.setattr(notes_index, "get_model", lambda: model)
    monkeypatch.setattr(notes_index, "build_chunks", lambda: CHUNKS)
    monkeypatch.setattr(notes_index, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(notes_index, "INDEX_FILE", tmp_path / "index.npy")
    notes_index.build_index.cache_clear()
    yield model
    notes_index.build_index.cache_clear()


def test_best_match_comes_first(fake_model):
    hits = notes_index.search_notes("allergies", top_k=1)
    assert hits[0]["text"] == "Allergic to aspirin."



def test_patient_filter(fake_model):
    hits = notes_index.search_notes("smoking", patient_id="p2")
    assert [hit["patient_name"] for hit in hits] == ["Bob"]
    assert hits[0]["text"] == "Never smoked."


def test_duplicates_are_skipped(fake_model):
    hits = notes_index.search_notes("smoking", patient_id="p1", top_k=5)
    texts = [" ".join(hit["text"].split()) for hit in hits]
    assert texts.count("Quit smoking.") == 1


def test_same_text_is_kept_for_each_patient(fake_model, monkeypatch):
    bob_chunk = {"patient_id": "p2", "patient_name": "Bob", "note_id": "n5", "date": "2024-01-01",
                 "section": "Social History", "text": "Quit smoking."}
    monkeypatch.setattr(notes_index, "build_chunks", lambda: CHUNKS + [bob_chunk])
    hits = notes_index.search_notes("smoking")
    names = [hit["patient_name"] for hit in hits if " ".join(hit["text"].split()) == "Quit smoking."]
    assert sorted(names) == ["Ann", "Bob"]


def test_index_is_saved_and_reused(fake_model):
    notes_index.build_index()
    notes_index.build_index.cache_clear()
    notes_index.build_index()
    assert fake_model.passage_calls == 1


@pytest.mark.parametrize("top_k", [0, 11])
def test_tool_rejects_bad_top_k(fake_model, top_k):
    with pytest.raises(ToolError):
        mcp_server.search_notes("smoking", top_k=top_k)


def test_tool_rejects_unknown_patient(fake_model):
    with pytest.raises(ToolError):
        mcp_server.search_notes("smoking", patient_id="does-not-exist")