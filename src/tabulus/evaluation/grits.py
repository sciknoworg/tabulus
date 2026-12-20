"""GriTS-Con for physical CSV table grids (Smock, Pesala, Abraham, 2022).

The GriTS factored 2D-MSS heuristic and tie-breaking are adapted from
Microsoft Table Transformer, src/grits.py, commit
16d124f616109746b7785f03085100f1f6247575 (MIT license).
This implementation vectorizes the independent inner alignments and reuses
string rewards; it does not change the original alignment objective.

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from math import fsum
import unicodedata

from tabulus.evaluation.rms import RMSScores, mapping_scores


@dataclass(frozen=True)
class GriTSContentStatistics:
    """Content F1, precision, recall and upper bound on the [0,1] scale."""

    scores: RMSScores
    gold_count: int
    predicted_count: int
    matched_credit: float
    upper_bound_f1: float


def normalize_grid(rows: Iterable[Sequence[str]]) -> tuple[tuple[str, ...], ...]:
    """Retain order, case, punctuation, and blanks; NFC/whitespace normalize.

    CSV does not encode merged-cell span topology. Short rows are right-padded
    with empty strings; no rows, columns or headers are deleted or reordered.
    """
    grid = tuple(tuple(" ".join(unicodedata.normalize("NFC", str(cell) if cell is not None else "").split())
                       for cell in row) for row in rows)
    width = max((len(row) for row in grid), default=0)
    return tuple(row + ("",) * (width - len(row)) for row in grid)


def _content_reward(a: str, b: str) -> float:
    # The upstream function uses the matching blocks of SequenceMatcher with
    # its default settings. ratio() is exactly 2*matched characters/(|a|+|b|).
    return 1.0 if a == b else SequenceMatcher(None, a, b).ratio()


def _encode(grid, np):
    values = {}
    result = np.empty((len(grid), len(grid[0]) if grid else 0), dtype=np.intp)
    for i, row in enumerate(grid):
        for j, cell in enumerate(row):
            result[i, j] = values.setdefault(cell, len(values))
    return result, tuple(values)


def _inner_scores(a, b, rewards, np):
    """Align each pair of rows along columns, vectorized over row pairs.

    The dynamic-programming value is identical to upstream align_1d. Keeping
    only two inner DP rows avoids allocating a four-dimensional reward map.
    """
    previous = np.zeros((b.shape[1] + 1, a.shape[0], b.shape[0]), dtype=float)
    for i in range(a.shape[1]):
        current = np.zeros_like(previous)
        for j in range(b.shape[1]):
            similarities = rewards[a[:, i, None], b[None, :, j]]
            current[j + 1] = np.maximum(
                previous[j] + similarities,
                np.maximum(previous[j + 1], current[j]),
            )
        previous = current
    return previous[-1]


def _align_outer(rewards, np):
    """Order-preserving outer alignment; upstream ties prefer diag, up, left."""
    m, n = rewards.shape
    scores = np.zeros((m + 1, n + 1), dtype=float)
    pointers = np.zeros((m + 1, n + 1), dtype=np.int8)
    pointers[1:, 0] = -1
    pointers[0, 1:] = 1
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            diagonal = scores[i - 1, j - 1] + rewards[i - 1, j - 1]
            up = scores[i - 1, j]
            left = scores[i, j - 1]
            if diagonal >= up and diagonal >= left:
                scores[i, j] = diagonal
            elif up >= left:
                scores[i, j] = up
                pointers[i, j] = -1
            else:
                scores[i, j] = left
                pointers[i, j] = 1
    alignment = []
    i, j = m, n
    while i or j:
        pointer = pointers[i, j]
        if pointer == -1:
            i -= 1
        elif pointer == 1:
            j -= 1
        else:
            i -= 1
            j -= 1
            alignment.append((i, j))
    return tuple(reversed(alignment)), float(scores[m, n])


def grits_content_statistics(
    gold: Iterable[Sequence[str]], prediction: Iterable[Sequence[str]],
) -> GriTSContentStatistics:
    """Compute GriTS-Con using the factored 2D-MSS alignment heuristic.

    Rows and columns align independently in their original order, and credit
    is summed over their aligned cross-product. As in the original metric,
    matched empty cells receive credit and denominators include all rectangular
    grid positions. Batch missing-output policy is handled by the shared scorer.
    """
    expected, observed = normalize_grid(gold), normalize_grid(prediction)
    g_count = len(expected) * (len(expected[0]) if expected else 0)
    p_count = len(observed) * (len(observed[0]) if observed else 0)
    if not g_count or not p_count:
        scores = mapping_scores(0, g_count, p_count)
        return GriTSContentStatistics(scores, g_count, p_count, 0.0, scores.f1)

    # Keep NumPy optional for non-evaluation users.
    try:
        import numpy as np
    except ImportError as error:
        raise RuntimeError("GriTS-Con requires Tabulus's optional evaluation dependencies.") from error
    a, a_values = _encode(expected, np)
    b, b_values = _encode(observed, np)
    rewards = np.empty((len(a_values), len(b_values)), dtype=float)
    for i, x in enumerate(a_values):
        for j, y in enumerate(b_values):
            rewards[i, j] = _content_reward(x, y)
    row_pairs, row_upper = _align_outer(_inner_scores(a, b, rewards, np), np)
    col_pairs, col_upper = _align_outer(_inner_scores(a.T, b.T, rewards, np), np)
    credit = fsum(float(rewards[a[gi, gj], b[pi, pj]])
                  for gi, pi in row_pairs for gj, pj in col_pairs)
    scores = mapping_scores(credit, g_count, p_count)
    upper = mapping_scores(min(row_upper, col_upper), g_count, p_count).f1
    return GriTSContentStatistics(scores, g_count, p_count, credit, max(scores.f1, upper))


def grits_con(gold: Iterable[Sequence[str]], prediction: Iterable[Sequence[str]]) -> RMSScores:
    """Return GriTS-Con precision, recall and F1 on [0,1]."""
    return grits_content_statistics(gold, prediction).scores
