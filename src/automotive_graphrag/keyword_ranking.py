"""Rank Basic's passages by keywords (BM25) as well as by embedding similarity (F-90).

A rewritten query often uses another name than the manual ("rear finisher" for its "seatback
board"), and one note in a long table barely moves the passage's embedding, so the passage that
holds the answer ranks just below the top 10. Over the 112 questions of SM3E Q4 v4 and Q5 v2,
fusing both rankings raised gold-page recall in 10 passages by 4.7 points (95% interval +0.7 to
+8.9). The number of passages stays the same. Off unless ``BASIC_KEYWORD_RANKING`` is set.
"""

from __future__ import annotations

import math
import os
import re
import threading
from collections import Counter, OrderedDict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

KEYWORD_RANKING_VERSION = 1
CANDIDATES = 60
"""How many passages of each ranking are fused."""
RRF_K = 60
_K1, _B = 1.2, 0.75
_WORD = re.compile(r"[a-z0-9]+")
_CJK_RUN = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]+")
_MAX_CACHED = 2
_CACHE: OrderedDict[tuple[str, int, int], KeywordIndex] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def keyword_ranking_enabled() -> bool:
    return os.environ.get("BASIC_KEYWORD_RANKING", "").strip().lower() in {"1", "true", "yes", "on"}


def tokenize(text: str) -> list[str]:
    """Lower-case words without a plural "s"; character pairs for scripts without spaces."""
    lowered = text.lower()
    tokens = [word.rstrip("s") or word for word in _WORD.findall(lowered)]
    for run in _CJK_RUN.findall(lowered):
        tokens.extend([run] if len(run) == 1 else (run[i:i + 2] for i in range(len(run) - 1)))
    return tokens


class KeywordIndex:
    """BM25 over the text units of one index."""

    def __init__(self, units: Iterable[tuple[str, str]]) -> None:
        self.ids: list[str] = []
        postings: dict[str, tuple[list[int], list[int]]] = {}
        lengths = []
        for position, (unit, text) in enumerate(units):
            counts = Counter(tokenize(text))
            self.ids.append(unit)
            lengths.append(sum(counts.values()))
            for word, count in counts.items():
                positions, frequencies = postings.setdefault(word, ([], []))
                positions.append(position)
                frequencies.append(count)
        self._postings = {
            word: (np.array(positions), np.array(frequencies, dtype=float))
            for word, (positions, frequencies) in postings.items()
        }
        sizes = np.array(lengths, dtype=float)
        average = sizes.mean() if len(sizes) and sizes.mean() else 1.0
        self._norm = _K1 * (1 - _B + _B * sizes / average)

    def rank(self, query: str, limit: int = CANDIDATES) -> list[str]:
        """Ids of the best passages that share at least one word with the query, best first."""
        scores = np.zeros(len(self.ids))
        # Sorted, so rounding and therefore ties do not depend on the process's hash seed.
        for word in sorted(set(tokenize(query))):
            if word not in self._postings:
                continue
            positions, frequencies = self._postings[word]
            weight = math.log(1 + (len(self.ids) - len(positions) + 0.5) / (len(positions) + 0.5))
            scores[positions] += weight * frequencies * (_K1 + 1) / (frequencies + self._norm[positions])
        order = np.argsort(-scores, kind="stable")[:limit]
        return [self.ids[i] for i in order if scores[i] > 0]


def keyword_index(root: Path, text_units: Any = None) -> KeywordIndex:
    """The project's keyword index, built once per version of its text units (about a second)."""
    import pandas as pd

    path = Path(root) / "output" / "text_units.parquet"
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    with _CACHE_LOCK:
        if key not in _CACHE:
            if text_units is None:
                text_units = pd.read_parquet(path, columns=["id", "text"])
            _CACHE[key] = KeywordIndex(zip(text_units["id"].astype(str), text_units["text"].astype(str)))
            while len(_CACHE) > _MAX_CACHED:
                _CACHE.popitem(last=False)
        _CACHE.move_to_end(key)
        return _CACHE[key]


def fuse(rankings: Sequence[Sequence[str]], limit: int) -> list[str]:
    """Reciprocal rank fusion; a tie keeps the order of the first ranking."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, unit in enumerate(ranking):
            scores[unit] = scores.get(unit, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores, key=lambda unit: -scores[unit])[:limit]


def fuse_results(store: Any, vector: Any, results: list[Any], query: str, index: KeywordIndex) -> list[Any]:
    """As many passages as ``results`` (the closest by embedding), chosen by both rankings."""
    from graphrag_vectors.vector_store import VectorStoreSearchResult

    wide = store.similarity_search_by_vector(query_embedding=vector, k=max(CANDIDATES, len(results)))
    by_id = {str(item.document.id): item for item in [*wide, *results]}
    chosen = []
    for unit in fuse([[str(item.document.id) for item in wide], index.rank(query)], len(results)):
        if unit not in by_id:
            by_id[unit] = VectorStoreSearchResult(document=store.search_by_id(unit), score=0.0)
        chosen.append(by_id[unit])
    return chosen
