from functools import lru_cache
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

import fhir_store


MODEL_NAME = "BAAI/bge-small-en-v1.5"
CACHE_DIR = Path(__file__).parent / ".model_cache"
INDEX_FILE = CACHE_DIR / "notes_index.npy"


@lru_cache
def get_model() -> TextEmbedding:
    return TextEmbedding(MODEL_NAME, cache_dir=str(CACHE_DIR))


def embedding_text(chunk: dict) -> str:
    """What gets embedded: a short header for context, plus the chunk text."""
    return f"{chunk['patient_name']}, {chunk['date']}, {chunk['section']}:\n{chunk['text']}"


@lru_cache
def build_index() -> tuple[list[dict], np.ndarray]:
    """All chunks plus a matrix with one embedding per row (1194 x 384)."""
    chunks = build_chunks()
    if INDEX_FILE.exists():
        matrix = np.load(INDEX_FILE)
        if matrix.shape[0] == len(chunks):
            return chunks, matrix

    texts = [embedding_text(chunk) for chunk in chunks]
    matrix = np.array(list(get_model().passage_embed(texts)))
    CACHE_DIR.mkdir(exist_ok=True)
    np.save(INDEX_FILE, matrix)
    return chunks, matrix


def search_notes(query: str, patient_id: str | None = None, top_k: int = 5) -> list[dict]:
    """The top_k chunks closest in meaning to the query, best first."""
    chunks, matrix = build_index()
    query_vector = np.array(list(get_model().query_embed(query)))[0]
    scores = matrix @ query_vector  # one score per chunk
    order = np.argsort(-scores)     # chunk positions, highest score first

    results = []
    seen = set()
    for i in order:
        chunk = chunks[i]
        if patient_id is not None and chunk["patient_id"] != patient_id:
            continue
        # Collapse whitespace so texts that differ only in spacing count as duplicates.
        key = (chunk["patient_id"], chunk["section"], " ".join(chunk["text"].split()))
        if key in seen:
            continue
        seen.add(key)
        results.append({**chunk, "score": round(float(scores[i]), 3)})
        if len(results) == top_k:
            break
    return results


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
    fernando = next(p["id"] for p in fhir_store.list_patients() if p["name"] == "Fernando Stehr")
    for query, patient_id in [
        ("contraceptive implant", None),
        ("smoking history", fernando),
        ("Has Fernando ever smoked?", None),
    ]:
        print("\nQ:", query)
        for hit in search_notes(query, patient_id, top_k=3):
            print(f"  {hit['score']}  {hit['patient_name']}  {hit['date']}  {hit['section']}")
