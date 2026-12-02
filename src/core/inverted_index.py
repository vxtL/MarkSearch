"""Inverted index with BM25 ranking and min-heap Top-K retrieval.

Key data structures & complexities:
- postings: dict[term, dict[doc_id, Posting]]
- BM25 scoring over candidate docs matching query terms: O(sum df(t))
- Top-K selection using a min-heap of size K: O(M log K) where M is the
  number of matched documents (vs O(M log M) full sort).
"""

from __future__ import annotations

import heapq
import html
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .parser import Document
from .tokenizer import tokenize, tokenize_query, tokenize_with_spans


@dataclass
class Posting:
    """Term occurrence info within a single document."""

    tf: int
    title_tf: int = 0


@dataclass
class SearchHit:
    """A single ranked search result."""

    doc_id: str
    title: str
    score: float
    matched_terms: List[str]
    tags: List[str]
    snippet: str
    snippet_html: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "score": round(self.score, 4),
            "matched_terms": self.matched_terms,
            "tags": self.tags,
            "snippet": self.snippet,
            "snippet_html": self.snippet_html,
        }


class InvertedIndex:
    """In-memory inverted index supporting BM25 ranking and incremental updates."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        title_boost: float = 2.0,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.title_boost = title_boost

        self.documents: Dict[str, Document] = {}
        self.postings: Dict[str, Dict[str, Posting]] = {}
        self.doc_lengths: Dict[str, int] = {}
        self._total_tokens: int = 0

    @property
    def num_docs(self) -> int:
        return len(self.documents)

    @property
    def avg_doc_len(self) -> float:
        if not self.documents:
            return 0.0
        return self._total_tokens / len(self.documents)

    @property
    def vocabulary_size(self) -> int:
        return len(self.postings)

    def doc_frequencies(self) -> Dict[str, int]:
        """Return mapping term -> document frequency."""
        return {term: len(doc_map) for term, doc_map in self.postings.items()}

    def add_document(self, doc: Document) -> None:
        """Index a document (replaces existing entry if doc_id already exists)."""
        if doc.doc_id in self.documents:
            self.remove_document(doc.doc_id)

        body_terms = tokenize(doc.plain_text)
        title_terms = tokenize(doc.title)
        tag_terms = tokenize(" ".join(doc.tags))

        term_counts: Dict[str, int] = {}
        for t in body_terms:
            term_counts[t] = term_counts.get(t, 0) + 1
        for t in tag_terms:
            term_counts[t] = term_counts.get(t, 0) + 1

        title_counts: Dict[str, int] = {}
        for t in title_terms:
            title_counts[t] = title_counts.get(t, 0) + 1
            if t not in term_counts:
                term_counts[t] = 0

        doc_len = max(1, len(body_terms) + len(title_terms))
        self.documents[doc.doc_id] = doc
        self.doc_lengths[doc.doc_id] = doc_len
        self._total_tokens += doc_len

        for term, tf in term_counts.items():
            t_tf = title_counts.get(term, 0)
            if term not in self.postings:
                self.postings[term] = {}
            self.postings[term][doc.doc_id] = Posting(tf=tf, title_tf=t_tf)

    def remove_document(self, doc_id: str) -> bool:
        """Remove a document and clean up empty posting lists."""
        if doc_id not in self.documents:
            return False

        self._total_tokens -= self.doc_lengths.pop(doc_id, 0)
        self.documents.pop(doc_id, None)

        empty_terms: List[str] = []
        for term, doc_map in self.postings.items():
            if doc_id in doc_map:
                del doc_map[doc_id]
                if not doc_map:
                    empty_terms.append(term)
        for term in empty_terms:
            del self.postings[term]
        return True

    def idf(self, term: str) -> float:
        """Compute BM25+ style non-negative IDF for a term."""
        n_docs = self.num_docs
        if n_docs == 0:
            return 0.0
        df = len(self.postings.get(term, ()))
        return math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        mode: str = "or",
        tag: Optional[str] = None,
        use_heap: bool = True,
    ) -> List[SearchHit]:
        """Search documents with BM25 ranking.

        Args:
            query: Raw query string.
            top_k: Maximum number of results to return.
            mode: 'or' (any term matches) or 'and' (all query terms must match).
            tag: Optional tag filter (case-insensitive).
            use_heap: If True, use O(M log K) min-heap Top-K; else O(M log M) full sort.
        """
        if top_k <= 0 or not query or not query.strip() or self.num_docs == 0:
            return []

        query_terms = list(dict.fromkeys(tokenize_query(query)))
        if not query_terms:
            return []

        normalized_tag = tag.strip().lower() if tag else None
        mode = mode.lower()
        if mode not in ("or", "and"):
            raise ValueError(f"Unsupported search mode: {mode!r}. Use 'or' or 'and'.")

        # In AND mode, intersect posting doc_ids starting from the rarest term
        allowed_docs: Optional[Set[str]] = None
        if mode == "and":
            term_doc_sets = [set(self.postings.get(t, {}).keys()) for t in query_terms]
            term_doc_sets.sort(key=len)
            allowed_docs = set(term_doc_sets[0])
            for s in term_doc_sets[1:]:
                allowed_docs &= s
                if not allowed_docs:
                    return []

        avgdl = self.avg_doc_len or 1.0
        scores: Dict[str, float] = {}
        matched_map: Dict[str, List[str]] = {}

        for term in query_terms:
            doc_map = self.postings.get(term)
            if not doc_map:
                continue
            term_idf = self.idf(term)
            for doc_id, posting in doc_map.items():
                if allowed_docs is not None and doc_id not in allowed_docs:
                    continue
                doc = self.documents[doc_id]
                if normalized_tag and normalized_tag not in doc.tags:
                    continue

                effective_tf = posting.tf + self.title_boost * posting.title_tf
                dl = self.doc_lengths[doc_id]
                denom = effective_tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                bm25 = term_idf * (effective_tf * (self.k1 + 1.0)) / denom

                scores[doc_id] = scores.get(doc_id, 0.0) + bm25
                matched_map.setdefault(doc_id, []).append(term)

        if not scores:
            return []

        ranked_ids = self._select_top_k(scores, top_k, use_heap=use_heap)
        hits: List[SearchHit] = []
        for doc_id, score in ranked_ids:
            doc = self.documents[doc_id]
            matched_terms = matched_map[doc_id]
            snippet, snippet_html = build_snippet(doc.plain_text, matched_terms)
            hits.append(
                SearchHit(
                    doc_id=doc_id,
                    title=doc.title,
                    score=score,
                    matched_terms=matched_terms,
                    tags=list(doc.tags),
                    snippet=snippet,
                    snippet_html=snippet_html,
                )
            )
        return hits

    @staticmethod
    def _select_top_k(
        scores: Dict[str, float],
        top_k: int,
        *,
        use_heap: bool = True,
    ) -> List[Tuple[str, float]]:
        """Select Top-K (doc_id, score) pairs sorted by (-score, doc_id)."""
        if not use_heap or top_k >= len(scores):
            return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]

        # Maintain a bounded min-heap of size top_k -> O(M log K)
        # Tie-breaking: for equal scores, prefer lexicographically smaller doc_id.
        heap: List[Tuple[float, str]] = []
        for doc_id, score in scores.items():
            entry = (score, doc_id)
            if len(heap) < top_k:
                heapq.heappush(heap, entry)
            else:
                # Replace root if new item is strictly better
                min_score, min_id = heap[0]
                if score > min_score or (score == min_score and doc_id < min_id):
                    heapq.heapreplace(heap, entry)

        heap.sort(key=lambda item: (-item[0], item[1]))
        return [(doc_id, score) for score, doc_id in heap]

    def save_json(self, output_path: Path) -> None:
        """Persist index metadata and posting statistics to JSON."""
        payload = {
            "k1": self.k1,
            "b": self.b,
            "title_boost": self.title_boost,
            "num_docs": self.num_docs,
            "avg_doc_len": self.avg_doc_len,
            "vocabulary_size": self.vocabulary_size,
            "doc_lengths": self.doc_lengths,
            "postings": {
                term: {
                    doc_id: {"tf": p.tf, "title_tf": p.title_tf}
                    for doc_id, p in doc_map.items()
                }
                for term, doc_map in self.postings.items()
            },
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def build_snippet(
    plain_text: str,
    matched_terms: Sequence[str],
    *,
    window_chars: int = 160,
) -> Tuple[str, str]:
    """Generate a contextual text snippet and an HTML-highlighted snippet."""
    if not plain_text:
        return "", ""

    term_set = set(matched_terms)
    spans = tokenize_with_spans(plain_text)
    # tokenize_with_spans emits all CJK unigrams of a run before its bigrams, so
    # spans are not in positional order; windowing and interval merging need them sorted.
    hit_spans = sorted((s.start, s.end) for s in spans if s.term in term_set)

    if not hit_spans:
        raw = plain_text[:window_chars]
        suffix = "..." if len(plain_text) > window_chars else ""
        snippet = raw + suffix
        return snippet, html.escape(snippet)

    # Center the window around the first matched occurrence
    first_start = hit_spans[0][0]
    win_start = max(0, first_start - window_chars // 3)
    win_end = min(len(plain_text), win_start + window_chars)
    if win_end - win_start < window_chars and win_start > 0:
        win_start = max(0, win_end - window_chars)

    # Merge overlapping highlight intervals within [win_start, win_end)
    rel_intervals: List[Tuple[int, int]] = []
    for s, e in hit_spans:
        if e <= win_start or s >= win_end:
            continue
        cs = max(s, win_start) - win_start
        ce = min(e, win_end) - win_start
        if rel_intervals and cs <= rel_intervals[-1][1]:
            prev_s, prev_e = rel_intervals[-1]
            rel_intervals[-1] = (prev_s, max(prev_e, ce))
        else:
            rel_intervals.append((cs, ce))

    segment = plain_text[win_start:win_end]
    prefix = "..." if win_start > 0 else ""
    suffix = "..." if win_end < len(plain_text) else ""

    plain_snippet = f"{prefix}{segment}{suffix}"

    html_parts: List[str] = [prefix]
    cursor = 0
    for s, e in rel_intervals:
        if s > cursor:
            html_parts.append(html.escape(segment[cursor:s]))
        html_parts.append(f"<mark>{html.escape(segment[s:e])}</mark>")
        cursor = e
    if cursor < len(segment):
        html_parts.append(html.escape(segment[cursor:]))
    html_parts.append(suffix)

    return plain_snippet, "".join(html_parts)
