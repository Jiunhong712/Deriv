from __future__ import annotations

from collections.abc import Iterable

from rag_core.models import Chunk, Document


def chunk_documents(documents: Iterable[Document], target_chars: int = 700) -> list[Chunk]:
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")

    sorted_documents = sorted(
        documents,
        key=lambda document: (
            document.doc_title.casefold(),
            document.section.casefold(),
            document.body,
        ),
    )

    chunks: list[Chunk] = []
    next_chunk_number = 1
    for document in sorted_documents:
        for start_char, end_char, text in _chunk_body(document.body, target_chars):
            chunks.append(
                Chunk(
                    chunk_id=f"chunk_{next_chunk_number}",
                    doc_title=document.doc_title,
                    section=document.section,
                    text=text,
                    start_char=start_char,
                    end_char=end_char,
                )
            )
            next_chunk_number += 1
    return chunks


def _chunk_body(body: str, target_chars: int) -> list[tuple[int, int, str]]:
    if body == "":
        return [(0, 0, "")]

    chunks: list[tuple[int, int, str]] = []
    chunk_start = 0
    chunk_text = ""
    cursor = 0

    for line in body.splitlines(keepends=True):
        if chunk_text and len(chunk_text) + len(line) > target_chars:
            chunk_end = cursor
            chunks.append((chunk_start, chunk_end, chunk_text))
            chunk_start = cursor
            chunk_text = ""

        chunk_text += line
        cursor += len(line)

    if chunk_text or not chunks:
        chunks.append((chunk_start, cursor, chunk_text))

    return chunks