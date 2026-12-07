from typing import Any
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
import fhir_store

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


if __name__ == "__main__":
    server.run()      # stdio by default