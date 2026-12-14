import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import ingest


class PdfTextExtractionTests(unittest.TestCase):
    def test_chunks_long_text_with_default_size_and_overlap(self):
        text = "0123456789" * 110

        chunks = ingest.chunk_text(text)

        self.assertTrue(all(len(chunk) <= 500 for chunk in chunks))
        self.assertTrue(all(
            chunks[index][-50:] == chunks[index + 1][:50]
            for index in range(len(chunks) - 1)
        ))
        self.assertEqual(
            chunks[0] + "".join(chunk[50:] for chunk in chunks[1:]),
            text,
        )

    def test_extracts_selectable_and_scanned_pages_independently(self):
        text_page = MagicMock()
        text_page.get_text.return_value = "This is selectable text with enough characters."

        scanned_page = MagicMock()
        scanned_page.get_text.return_value = ""
        scanned_page.get_pixmap.return_value.tobytes.return_value = b"png image"

        document = MagicMock()
        document.__enter__.return_value = document
        document.__iter__.return_value = iter([text_page, scanned_page])
        ocr_engine = MagicMock()
        ocr_engine.return_value = ([[None, "Recognized scanned text", 0.99]], [0.1])

        with patch("ingest.fitz.open", return_value=document):
            with patch("ingest._get_ocr_engine", return_value=ocr_engine):
                pages = ingest.extract_text_from_pdf(Path("mixed.pdf"))

        self.assertEqual(pages, [
            "This is selectable text with enough characters.",
            "Recognized scanned text",
        ])
        text_page.get_pixmap.assert_not_called()
        scanned_page.get_pixmap.assert_called_once_with(dpi=200)
        ocr_engine.assert_called_once_with(b"png image")


if __name__ == "__main__":
    unittest.main()
