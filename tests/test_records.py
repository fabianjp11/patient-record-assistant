import pytest
import fhir_store
import mcp_server
from mcp.server.mcpserver.exceptions import ToolError

@pytest.fixture
def cleo_id():
    return next(p["id"] for p in fhir_store.list_patients() if p["name"] == "Cleo Paucek")

def test_counts_for_cleo(cleo_id):
    result = mcp_server.get_conditions(cleo_id)
    assert result["counts"] == {"total": 30, "active": 11, "resolved": 19}

def test_active_only_filters_conditions_but_not_counts(cleo_id):
    result = mcp_server.get_conditions(cleo_id, active_only=True)
    assert len(result["conditions"]) == 11
    assert all(c["status"] == "active" for c in result["conditions"])
    assert result["counts"]["total"] == 30

def test_unknown_id_raises_tool_error():
    with pytest.raises(ToolError):
        mcp_server.get_conditions("does-not-exist")

def test_notes_for_cleo(cleo_id):
    notes = fhir_store.get_notes(cleo_id)
    assert len(notes) == 56
    dates = [note["date"] for note in notes]
    assert dates == sorted(dates)
    assert all(note["text"] and "# Chief Complaint" in note["text"] for note in notes)

def test_notes_unknown_id_raises_key_error():
    with pytest.raises(KeyError):
        fhir_store.get_notes("does-not-exist")
