from notes_index import build_chunks, chunk_note

FAKE_NOTE = """
2020-01-01

# Chief Complaint
Headache.

# Allergies

# Assessment and Plan
Tension headache.

## Plan
Rest and fluids.
"""


def test_chunk_note_splits_sections():
    chunks = chunk_note({"text": FAKE_NOTE})
    assert chunks == [
        {"section": "Chief Complaint", "text": "Headache."},
        {"section": "Assessment and Plan", "text": "Tension headache.\n\n## Plan\nRest and fluids."},
    ]


def test_build_chunks_for_all_patients():
    chunks = build_chunks()
    assert len(chunks) == 1194
    keys = {"section", "text", "patient_id", "patient_name", "note_id", "date"}
    assert all(chunk.keys() == keys for chunk in chunks)
