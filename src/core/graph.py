"""Directed note link graph with BFS shortest path, cycle, orphan, and PageRank analysis."""

from __future__ import annotations

import posixpath
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .parser import Document


@dataclass(frozen=True)
class BrokenLink:
    """An unresolved outgoing link from a source note."""

    source_doc_id: str
    target_raw: str


class NoteGraph:
    """Adjacency-list directed graph built from Markdown internal links."""

    def __init__(self, documents: Dict[str, Document]) -> None:
        self.documents = documents
        self.adj: Dict[str, List[str]] = {doc_id: [] for doc_id in documents}
        self.rev_adj: Dict[str, List[str]] = {doc_id: [] for doc_id in documents}
        self.broken_links: List[BrokenLink] = []
        self._build_graph()

    def _build_graph(self) -> None:
        # Lookup indices for resolving WikiLinks and Markdown relative links
        stem_lookup: Dict[str, List[str]] = {}
        title_lookup: Dict[str, List[str]] = {}

        for doc_id, doc in self.documents.items():
            stem = Path(doc_id).stem.lower()
            stem_lookup.setdefault(stem, []).append(doc_id)
            title_lookup.setdefault(doc.title.strip().lower(), []).append(doc_id)

        for src_id, doc in self.documents.items():
            seen_targets: Set[str] = set()
            for raw_link in doc.out_links:
                resolved = self._resolve_link(src_id, raw_link, stem_lookup, title_lookup)
                if resolved is None:
                    self.broken_links.append(BrokenLink(src_id, raw_link))
                    continue
                if resolved == src_id or resolved in seen_targets:
                    continue
                seen_targets.add(resolved)
                self.adj[src_id].append(resolved)
                self.rev_adj[resolved].append(src_id)

        for doc_id in self.adj:
            self.adj[doc_id].sort()
            self.rev_adj[doc_id].sort()

    def _resolve_link(
        self,
        src_id: str,
        raw_link: str,
        stem_lookup: Dict[str, List[str]],
        title_lookup: Dict[str, List[str]],
    ) -> Optional[str]:
        cleaned = raw_link.strip().replace("\\", "/")
        if not cleaned:
            return None

        # 1. Resolve relative to source document directory
        src_dir = posixpath.dirname(src_id)
        candidates = [posixpath.normpath(posixpath.join(src_dir, cleaned))]
        if not cleaned.lower().endswith(".md"):
            candidates.append(posixpath.normpath(posixpath.join(src_dir, cleaned + ".md")))

        # 2. Direct root-relative path
        candidates.append(posixpath.normpath(cleaned.lstrip("/")))
        if not cleaned.lower().endswith(".md"):
            candidates.append(posixpath.normpath(cleaned.lstrip("/") + ".md"))

        for cand in candidates:
            if cand in self.documents:
                return cand

        # 3. Match by filename stem (case-insensitive)
        stem_key = Path(cleaned).stem.lower()
        if stem_key in stem_lookup:
            return sorted(stem_lookup[stem_key])[0]

        # 4. Match by document title (case-insensitive)
        title_key = cleaned.lower()
        if title_key in title_lookup:
            return sorted(title_lookup[title_key])[0]

        return None

    def shortest_path(
        self,
        source: str,
        target: str,
        *,
        undirected: bool = True,
    ) -> Optional[List[str]]:
        """Find shortest link path between two notes using BFS in O(V + E)."""
        if source not in self.documents or target not in self.documents:
            return None
        if source == target:
            return [source]

        visited: Set[str] = {source}
        parent: Dict[str, Optional[str]] = {source: None}
        queue: deque[str] = deque([source])

        while queue:
            curr = queue.popleft()
            neighbors = list(self.adj[curr])
            if undirected:
                neighbors.extend(self.rev_adj[curr])

            for nxt in neighbors:
                if nxt in visited:
                    continue
                visited.add(nxt)
                parent[nxt] = curr
                if nxt == target:
                    return self._reconstruct_path(parent, target)
                queue.append(nxt)

        return None

    @staticmethod
    def _reconstruct_path(parent: Dict[str, Optional[str]], target: str) -> List[str]:
        path: List[str] = []
        curr: Optional[str] = target
        while curr is not None:
            path.append(curr)
            curr = parent[curr]
        path.reverse()
        return path

    def find_orphan_notes(self) -> List[str]:
        """Return notes with both in-degree == 0 and out-degree == 0."""
        return sorted(
            doc_id
            for doc_id in self.documents
            if not self.adj[doc_id] and not self.rev_adj[doc_id]
        )

    def find_broken_links(self) -> List[BrokenLink]:
        return list(self.broken_links)

    def connected_components(self) -> List[List[str]]:
        """Find weakly connected components via BFS in O(V + E)."""
        visited: Set[str] = set()
        components: List[List[str]] = []

        for doc_id in sorted(self.documents):
            if doc_id in visited:
                continue
            comp: List[str] = []
            queue: deque[str] = deque([doc_id])
            visited.add(doc_id)

            while queue:
                curr = queue.popleft()
                comp.append(curr)
                for nxt in self.adj[curr] + self.rev_adj[curr]:
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)

            comp.sort()
            components.append(comp)

        components.sort(key=lambda c: (-len(c), c[0]))
        return components

    def detect_cycles(self) -> List[List[str]]:
        """Detect directed cycles using 3-color DFS (0=unvisited, 1=visiting, 2=done).

        Implemented iteratively with an explicit stack: chained notes (e.g. daily
        notes each linking to the next) can be thousands deep, which overflows
        Python's recursion limit. Visit order matches the former recursive version.
        """
        color: Dict[str, int] = {doc_id: 0 for doc_id in self.documents}
        path: List[str] = []  # current DFS path (gray nodes)
        path_pos: Dict[str, int] = {}
        cycles: List[List[str]] = []
        seen_signatures: Set[Tuple[str, ...]] = set()

        for root in sorted(self.documents):
            if color[root] != 0:
                continue
            color[root] = 1
            path_pos[root] = 0
            path.append(root)
            # each frame: (node, index of the next neighbor to examine)
            frames: List[Tuple[str, int]] = [(root, 0)]

            while frames:
                u, i = frames[-1]
                neighbors = self.adj[u]
                if i < len(neighbors):
                    frames[-1] = (u, i + 1)
                    v = neighbors[i]
                    if color[v] == 0:
                        color[v] = 1
                        path_pos[v] = len(path)
                        path.append(v)
                        frames.append((v, 0))
                    elif color[v] == 1:
                        cycle = path[path_pos[v] :]
                        # Canonicalize cycle rotation to deduplicate
                        min_idx = min(range(len(cycle)), key=lambda k: cycle[k])
                        sig = tuple(cycle[min_idx:] + cycle[:min_idx])
                        if sig not in seen_signatures:
                            seen_signatures.add(sig)
                            cycles.append(list(sig))
                else:
                    frames.pop()
                    path.pop()
                    del path_pos[u]
                    color[u] = 2

        return cycles

    def compute_pagerank(
        self,
        *,
        damping: float = 0.85,
        iterations: int = 30,
    ) -> Dict[str, float]:
        """Compute iterative PageRank scores for note importance."""
        n = len(self.documents)
        if n == 0:
            return {}

        ranks: Dict[str, float] = {doc_id: 1.0 / n for doc_id in self.documents}
        base = (1.0 - damping) / n

        for _ in range(iterations):
            dangling_sum = sum(
                ranks[doc_id] for doc_id in self.documents if not self.adj[doc_id]
            )
            new_ranks: Dict[str, float] = {}
            for doc_id in self.documents:
                inbound = sum(
                    ranks[src] / len(self.adj[src])
                    for src in self.rev_adj[doc_id]
                    if self.adj[src]
                )
                new_ranks[doc_id] = base + damping * (inbound + dangling_sum / n)
            ranks = new_ranks

        return ranks

    def to_dict(self) -> Dict[str, object]:
        """Serialize graph structure and analytics for CLI/Web consumption."""
        pagerank = self.compute_pagerank()
        nodes = []
        edges = []

        for doc_id in sorted(self.documents):
            doc = self.documents[doc_id]
            nodes.append(
                {
                    "id": doc_id,
                    "title": doc.title,
                    "tags": doc.tags,
                    "in_degree": len(self.rev_adj[doc_id]),
                    "out_degree": len(self.adj[doc_id]),
                    "pagerank": round(pagerank.get(doc_id, 0.0), 4),
                }
            )
            for target in self.adj[doc_id]:
                edges.append({"source": doc_id, "target": target})

        return {
            "nodes": nodes,
            "edges": edges,
            "orphans": self.find_orphan_notes(),
            "broken_links": [
                {"source": b.source_doc_id, "target": b.target_raw}
                for b in self.broken_links
            ],
            "components": self.connected_components(),
            "cycles": self.detect_cycles(),
        }
