from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag_core.models import Document, Query


def parse_document_text(raw_text: str) -> Document:
    """Parse a knowledge-base text document with Title/Section headers."""
    header_text, separator, body = raw_text.partition("\n\n")
    if separator == "":
        header_text, separator, body = raw_text.partition("\r\n\r\n")
    if separator == "":
        raise ValueError("document text must contain a blank line before the body")

    header_lines = header_text.splitlines()
    if len(header_lines) < 2:
        raise ValueError("document text must contain Title and Section headers")

    title_prefix = "Title:"
    section_prefix = "Section:"
    title_line = header_lines[0]
    section_line = header_lines[1]
    if not title_line.startswith(title_prefix):
        raise ValueError("document text must start with a Title: header")
    if not section_line.startswith(section_prefix):
        raise ValueError("document text must contain a Section: header after Title")

    return Document(
        doc_title=title_line[len(title_prefix) :].strip(),
        section=section_line[len(section_prefix) :].strip(),
        body=body,
    )


def load_documents(kb_dir: Path) -> list[Document]:
    documents = [
        parse_document_text(path.read_text(encoding="utf-8"))
        for path in sorted(kb_dir.glob("*.txt"), key=lambda item: str(item))
    ]
    return sorted(
        documents,
        key=lambda document: (
            document.doc_title.casefold(),
            document.section.casefold(),
            document.body,
        ),
    )


def load_queries(path: Path) -> list[Query]:
    data = read_json(path)
    if not isinstance(data, list):
        raise ValueError("queries JSON must be an array")
    return sorted((Query.from_dict(item) for item in data), key=lambda query: query.query_id)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))