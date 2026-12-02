"""Unit tests for NoteGraph algorithms and local HTTP API integration."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.core.engine import MarkSearchEngine
from src.core.parser import parse_markdown_text
from src.web.server import dispatch_request

SAMPLE_NOTES_DIR = Path(__file__).resolve().parent.parent / "examples" / "notes"


class TestNoteGraph(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = MarkSearchEngine()
        self.engine.index_directory(SAMPLE_NOTES_DIR)
        self.graph = self.engine.graph

    def test_orphans_and_broken_links(self) -> None:
        self.assertEqual(self.graph.find_orphan_notes(), ["misc/git-cheatsheet.md"])
        broken = self.graph.find_broken_links()
        self.assertEqual(len(broken), 1)
        self.assertEqual(broken[0].source_doc_id, "data-structures/union-find.md")
        self.assertEqual(broken[0].target_raw, "kruskal-mst")

    def test_bfs_shortest_path(self) -> None:
        # Same node
        self.assertEqual(
            self.graph.shortest_path("index.md", "index.md"),
            ["index.md"],
        )
        # Reachable pair
        path = self.graph.shortest_path("dp/edit-distance.md", "graphs/a-star.md", undirected=True)
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(path[0], "dp/edit-distance.md")
        self.assertEqual(path[-1], "graphs/a-star.md")
        self.assertLessEqual(len(path), 4)

        # Unreachable orphan note
        self.assertIsNone(
            self.graph.shortest_path("index.md", "misc/git-cheatsheet.md", undirected=True)
        )
        # Unknown node
        self.assertIsNone(self.graph.shortest_path("index.md", "unknown.md"))

    def test_components_cycles_and_pagerank(self) -> None:
        comps = self.graph.connected_components()
        self.assertEqual(len(comps), 2)
        self.assertEqual(len(comps[0]), 12)
        self.assertEqual(comps[1], ["misc/git-cheatsheet.md"])

        cycles = self.graph.detect_cycles()
        self.assertGreater(len(cycles), 0)

        pr = self.graph.compute_pagerank()
        self.assertAlmostEqual(sum(pr.values()), 1.0, places=4)
        self.assertGreater(pr["graphs/dijkstra.md"], pr["misc/git-cheatsheet.md"])


class TestDeepGraph(unittest.TestCase):
    def test_long_link_chain_does_not_overflow_recursion(self) -> None:
        """A chain deeper than the recursion limit (e.g. daily notes) must not crash."""
        engine = MarkSearchEngine()
        n = 3000
        for i in range(n):
            engine.index.add_document(
                parse_markdown_text(f"# Day {i}\n\n[[day{i + 1:05d}]]\n", f"day{i:05d}.md")
            )
        # Close the chain into one big cycle so the back edge sits at depth n.
        engine.index.add_document(parse_markdown_text("# End\n\n[[day00000]]\n", f"day{n:05d}.md"))
        engine._rebuild_aux_structures()

        cycles = engine.graph.detect_cycles()
        self.assertEqual(len(cycles), 1)
        self.assertEqual(len(cycles[0]), n + 1)
        self.assertEqual(cycles[0][0], "day00000.md")

        status, _, _ = dispatch_request(engine, "GET", "/api/stats")
        self.assertEqual(status, 200)


class TestWebServerAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = MarkSearchEngine()
        cls.engine.index_directory(SAMPLE_NOTES_DIR)

    def _get_json(self, path: str):
        status, ctype, body = dispatch_request(self.engine, "GET", path)
        self.assertIn("application/json", ctype)
        return status, json.loads(body.decode("utf-8"))

    def test_endpoints(self) -> None:
        status, ctype, body = dispatch_request(self.engine, "GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("MarkSearch", body.decode("utf-8"))

        status, stats = self._get_json("/api/stats")
        self.assertEqual(status, 200)
        self.assertEqual(stats["num_docs"], 13)

        status, search_resp = self._get_json("/api/search?q=dijkstra&mode=or")
        self.assertEqual(status, 200)
        self.assertGreater(search_resp["total_hits"], 0)

        status, bad_mode = self._get_json("/api/search?q=dijkstra&mode=invalid")
        self.assertEqual(status, 400)
        self.assertIn("error", bad_mode)

        status, ac_resp = self._get_json("/api/autocomplete?prefix=dij")
        self.assertEqual(status, 200)
        self.assertTrue(any(item["term"] == "dijkstra" for item in ac_resp["suggestions"]))

        status, graph_resp = self._get_json("/api/graph")
        self.assertEqual(status, 200)
        self.assertEqual(len(graph_resp["nodes"]), 13)

        status, path_resp = self._get_json("/api/graph/path?src=index.md&dst=graphs/a-star.md")
        self.assertEqual(status, 200)
        self.assertEqual(path_resp["path"], ["index.md", "graphs/a-star.md"])

        status, missing_doc = self._get_json("/api/doc?id=no_such_file.md")
        self.assertEqual(status, 404)
        self.assertIn("error", missing_doc)


if __name__ == "__main__":
    unittest.main()
