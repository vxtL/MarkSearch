"""Unit tests for InvertedIndex, BM25 ranking, Top-K heap, and MarkSearchEngine."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.core.engine import MarkSearchEngine
from src.core.inverted_index import build_snippet

SAMPLE_NOTES_DIR = Path(__file__).resolve().parent.parent / "examples" / "notes"


class TestInvertedIndexAndEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = MarkSearchEngine()
        self.engine.index_directory(SAMPLE_NOTES_DIR)

    def test_inverted_index_matches_linear_scan_baseline(self) -> None:
        """Cross-check inverted index BM25 against brute-force linear scan."""
        queries = [
            ("dijkstra", "or", None),
            ("最短路径 dijkstra", "or", None),
            ("倒排索引 bm25", "and", None),
            ("heap", "or", "data-structure"),
            ("编辑距离", "or", None),
        ]
        for query, mode, tag in queries:
            idx_hits = self.engine.search(query, top_k=10, mode=mode, tag=tag).hits
            lin_hits = self.engine.linear_scan_search(query, top_k=10, mode=mode, tag=tag)

            self.assertEqual(
                [h.doc_id for h in idx_hits],
                [h.doc_id for h in lin_hits],
                f"Order mismatch for query={query!r}, mode={mode}, tag={tag}",
            )
            for h1, h2 in zip(idx_hits, lin_hits):
                self.assertAlmostEqual(h1.score, h2.score, places=6)

    def test_heap_topk_matches_full_sort(self) -> None:
        heap_hits = self.engine.search("算法 复杂度", top_k=3, use_heap=True).hits
        sort_hits = self.engine.search("算法 复杂度", top_k=3, use_heap=False).hits
        self.assertEqual([h.doc_id for h in heap_hits], [h.doc_id for h in sort_hits])
        for h1, h2 in zip(heap_hits, sort_hits):
            self.assertAlmostEqual(h1.score, h2.score, places=6)

    def test_fuzzy_fallback_on_typo(self) -> None:
        resp = self.engine.search("dijktra")
        self.assertEqual(len(resp.hits), 0)
        self.assertTrue(any(s.term == "dijkstra" for s in resp.suggestions))

    def test_incremental_add_update_and_remove(self) -> None:
        self.engine.add_markdown_text(
            "temp/new_note.md",
            "---\ntitle: Quantum Sorting\ntags: [quantum]\n---\n\nUniqueTokenXYZ appears here.",
        )
        hits = self.engine.search("UniqueTokenXYZ").hits
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].doc_id, "temp/new_note.md")

        # Update existing doc
        self.engine.add_markdown_text(
            "temp/new_note.md",
            "# Updated Note\n\nAnotherUniqueABC only.",
        )
        self.assertEqual(len(self.engine.search("UniqueTokenXYZ").hits), 0)
        self.assertEqual(len(self.engine.search("AnotherUniqueABC").hits), 1)

        # Remove doc
        self.assertTrue(self.engine.remove_document("temp/new_note.md"))
        self.assertEqual(len(self.engine.search("AnotherUniqueABC").hits), 0)
        self.assertFalse(self.engine.remove_document("temp/nonexistent.md"))

    def test_edge_and_error_conditions(self) -> None:
        self.assertEqual(self.engine.search("").hits, [])
        self.assertEqual(self.engine.search("   ").hits, [])
        self.assertEqual(self.engine.search("dijkstra", top_k=0).hits, [])

        with self.assertRaises(ValueError):
            self.engine.search("dijkstra", mode="xor")

        with self.assertRaises(FileNotFoundError):
            MarkSearchEngine().index_directory(Path("/nonexistent/path/for/marksearch"))

    def test_snippet_highlights_all_terms_regardless_of_token_order(self) -> None:
        """CJK unigram and bigram hits in the same run must all be highlighted."""
        _, snippet_html = build_snippet("最短路径是图论问题", ["图", "最短"])
        self.assertEqual(snippet_html, "<mark>最短</mark>路径是<mark>图</mark>论问题")

        engine = MarkSearchEngine()
        engine.add_markdown_text("a.md", "# A\n\n堆是一种树形结构，最短路径常用堆。")
        hit = engine.search("堆 最短").hits[0]
        self.assertIn("<mark>最短</mark>", hit.snippet_html)

    def test_export_index_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "index.json"
            self.engine.index.save_json(out_path)
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["num_docs"], self.engine.index.num_docs)
            self.assertIn("dijkstra", payload["postings"])


if __name__ == "__main__":
    unittest.main()
