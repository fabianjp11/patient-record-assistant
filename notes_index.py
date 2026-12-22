import fhir_store


def chunk_note(note: dict) -> list[dict]:
    """Split one note into [{"section": "Chief Complaint", "text": ...}, ...], one chunk per "# " heading."""
    chunks = []
    section = None
    lines = []

    def save():
        text = "\n".join(lines).strip()
        if section is not None and text:
            chunks.append({"section": section, "text": text})

    for line in note["text"].splitlines():
        if line.startswith("# "):
            save()
            section = line[2:].strip()
            lines = []
        elif section is not None:  # lines before the first heading (the date) are skipped
            lines.append(line)

    save()  # the last section has no heading after it
    return chunks


def build_chunks() -> list[dict]:
    """Every section of every note, with patient_id, patient_name, note_id and date added."""
    chunks = []
    for patient in fhir_store.list_patients():
        for note in fhir_store.get_notes(patient["id"]):
            for chunk in chunk_note(note):
                chunks.append(
                    {
                        **chunk,
                        "patient_id": patient["id"],
                        "patient_name": patient["name"],
                        "note_id": note["id"],
                        "date": note["date"],
                    }
                )
    return chunks


if __name__ == "__main__":
    chunks = build_chunks()
    print(len(chunks), "chunks")
    for chunk in chunks[:7]:
        print(chunk["patient_name"], chunk["date"], chunk["section"], "->", chunk["text"][:60])
