from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rag_core.chunking import chunk_documents
from rag_core.io import load_documents, parse_document_text
from rag_core.models import Document


class DocumentLoadingAndChunkingTests(unittest.TestCase):
    def test_parse_document_text_reads_title_section_and_body_exactly(self) -> None:
        raw_text = "Title: Account Login\nSection: Access Help\n\nFirst line.\n\nSecond line with trailing spaces.  \n"

        document = parse_document_text(raw_text)

        self.assertEqual(document.doc_title, "Account Login")
        self.assertEqual(document.section, "Access Help")
        self.assertEqual(document.body, "First line.\n\nSecond line with trailing spaces.  \n")

    def test_load_documents_uses_content_not_filename_for_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            kb_dir = Path(tmp_dir)
            (kb_dir / "zzz.txt").write_text(
                "Title: Beta Title\nSection: Later\n\nBody B", encoding="utf-8"
            )
            (kb_dir / "aaa.txt").write_text(
                "Title: Alpha Title\nSection: Earlier\n\nBody A", encoding="utf-8"
            )

            documents = load_documents(kb_dir)

        self.assertEqual(
            documents,
            [
                Document("Alpha Title", "Earlier", "Body A"),
                Document("Beta Title", "Later", "Body B"),
            ],
        )

    def test_chunk_documents_preserves_exact_body_text_and_offsets(self) -> None:
        body = "alpha\nbeta\ngamma"
        document = Document("Doc", "Sec", body)

        chunks = chunk_documents([document], target_chars=100)

        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(chunk.chunk_id, "chunk_1")
        self.assertEqual(chunk.doc_title, "Doc")
        self.assertEqual(chunk.section, "Sec")
        self.assertEqual(chunk.text, body)
        self.assertEqual(chunk.start_char, 0)
        self.assertEqual(chunk.end_char, len(body))
        self.assertEqual(body[chunk.start_char : chunk.end_char], chunk.text)

    def test_chunk_documents_splits_large_body_at_line_boundaries_and_reconstructs_text(self) -> None:
        body = "first line\nsecond line\nthird line\nfourth line"
        document = Document("Doc", "Sec", body)

        chunks = chunk_documents([document], target_chars=22)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks[:-1]:
            self.assertTrue(chunk.text.endswith("\n"), chunk.text)
        for chunk in chunks:
            self.assertEqual(body[chunk.start_char : chunk.end_char], chunk.text)
        self.assertEqual("".join(chunk.text for chunk in chunks), body)
        self.assertEqual([chunk.chunk_id for chunk in chunks], [f"chunk_{i}" for i in range(1, len(chunks) + 1)])


if __name__ == "__main__":
    unittest.main()