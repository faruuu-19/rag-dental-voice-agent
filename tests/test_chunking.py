import unittest
from pathlib import Path

from app.services.chunking import chunk_document


class ChunkingTests(unittest.TestCase):
    def test_chunk_document_creates_multiple_chunks(self) -> None:
        text = " ".join(["word"] * 450)
        chunks = chunk_document(Path("example.md"), text, chunk_size_words=180, chunk_overlap_words=30)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].source, "example.md")


if __name__ == "__main__":
    unittest.main()
