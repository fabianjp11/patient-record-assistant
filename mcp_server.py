from typing import Any
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
import fhir_store
import notes_index

server = MCPServer(
    "patient-records",
    instructions="Read-only access to synthetic FHIR patient records: list patients and look up their conditions.",
)

@server.tool()
def list_patients() -> list[dict]:
    """List all patients with id, name, gender and birthdate.
        Use this first to find a patient's id from their name."""
    return fhir_store.list_patients()

@server.tool()
def get_conditions(patient_id: str, active_only: bool = False) -> dict[str, Any]:
    """Get a patient's conditions (condition, status, onset, resolved) by patient id.
        Includes pre-computed counts (total, active, resolved): use them instead of counting the list.
        Set active_only=True to return only active conditions; counts always cover all conditions."""

    try:
        all_conditions = fhir_store.get_conditions(patient_id)
    except KeyError as exc:
        raise ToolError(str(exc)) from exc
    active = sum(1 for condition in all_conditions if condition["status"] == "active")
    resolved = sum(1 for condition in all_conditions if condition["status"] == "resolved")
    total = len(all_conditions)
    if active_only:
        conditions = [condition for condition in all_conditions if condition["status"] == "active"]
    else:
        conditions = all_conditions
    return {
        "patient_id": patient_id,
        "counts": {"total": total, "active": active, "resolved": resolved},
        "conditions": conditions,
    }


@server.tool()
def search_notes(query: str, patient_id: str | None = None, top_k: int = 5) -> list[dict[str, Any]]:
    """Search the free-text clinical notes by meaning and return the most relevant note sections.
        Write query as the topic only, without the patient's name (e.g. "smoking history").
        Use this for questions the structured tools can't answer, such as smoking history,
        allergies, medications, social history or what was planned at a visit.
        Pass patient_id (from list_patients) to search one patient's notes; omit it to search all patients.
        Each hit has patient_name, date, section, text and score (higher = closer match); top_k is 1-10.
        Hits are the closest matches, not proof: if none of them answer the question, say so."""
    if patient_id is not None and patient_id not in fhir_store.load_bundles():
        raise ToolError(f"Unknown patient id: {patient_id}")
    if not 1 <= top_k <= 10:
        raise ToolError(f"top_k must be between 1 and 10, got {top_k}")

    hits = notes_index.search_notes(query, patient_id, top_k)
    keys = ("patient_name", "date", "section", "text", "score")
    return [{key: hit[key] for key in keys} for hit in hits]


if __name__ == "__main__":
    notes_index.get_model()
    notes_index.build_index()
    server.run()      # stdio by default