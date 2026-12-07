"""Deterministic handwriting transcription evaluation metrics."""

from __future__ import annotations

import re
from collections.abc import Sequence

_DEL_PATTERN = re.compile(r"\[del\](.*?)\[/del\]", flags=re.DOTALL)


def _levenshtein(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Compute exact Levenshtein edit distance over token or character sequences."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        curr = [i]
        for j, h_tok in enumerate(hyp, start=1):
            cost = 0 if r_tok == h_tok else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER = (S + D + I) / len(reference))."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    edits = _levenshtein(list(reference), list(hypothesis))
    return edits / len(reference)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) on whitespace-normalized word tokens."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    edits = _levenshtein(ref_words, hyp_words)
    return edits / len(ref_words)


def extract_deleted_spans(text: str) -> list[str]:
    """Extract diplomatic strikethrough spans marked with [del]...[/del]."""
    return [span.strip() for span in _DEL_PATTERN.findall(text)]


def compute_transcription_metrics(reference: str, hypothesis: str) -> dict[str, float | int]:
    """Return CER, WER, and strikethrough span counts for one prediction pair."""
    ref_dels = extract_deleted_spans(reference)
    hyp_dels = extract_deleted_spans(hypothesis)
    ref_words = reference.split()
    word_edits = _levenshtein(ref_words, hypothesis.split())
    char_edits = _levenshtein(reference, hypothesis)
    return {
        "char_edits": char_edits,
        "word_edits": word_edits,
        "reference_chars": len(reference),
        "reference_words": len(ref_words),
        "cer": round(char_edits / len(reference), 6) if reference else float(bool(char_edits)),
        "wer": round(word_edits / len(ref_words), 6) if ref_words else float(bool(word_edits)),
        "page_exact_match_accuracy": int(reference == hypothesis),
        "ref_del_count": len(ref_dels),
        "hyp_del_count": len(hyp_dels),
    }
