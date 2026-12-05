"""Writer-disjoint dataset splitting to prevent handwriting leakage across splits."""

from __future__ import annotations

import math
import random
from collections import defaultdict

from exam_ml.data.manifest import SampleRecord, SplitName


def split_by_writer(
    records: list[SampleRecord],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> list[SampleRecord]:
    """Assign train/val/test splits grouped strictly by writer_id."""
    if not records:
        return []
    total = train_ratio + val_ratio + test_ratio
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")

    active_splits: list[tuple[SplitName, float]] = [
        (name, ratio)
        for name, ratio in (("train", train_ratio), ("val", val_ratio), ("test", test_ratio))
        if ratio > 0.0
    ]
    grouped: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.writer_id].append(rec)

    writer_ids = sorted(grouped.keys())
    if len(writer_ids) < len(active_splits):
        raise ValueError(
            f"Need at least {len(active_splits)} unique writers for splits "
            f"{[name for name, _ in active_splits]}, got {len(writer_ids)}"
        )

    rng = random.Random(seed)
    rng.shuffle(writer_ids)

    n_writers = len(writer_ids)
    # Guarantee at least 1 writer per active split before allocating remaining counts.
    counts: dict[SplitName, int] = {name: 1 for name, _ in active_splits}
    remaining = n_writers - len(active_splits)
    if remaining > 0:
        exact_extra = [(name, ratio * remaining) for name, ratio in active_splits]
        for name, extra in exact_extra:
            counts[name] += math.floor(extra)
        leftover = n_writers - sum(counts.values())
        ranked = sorted(
            exact_extra,
            key=lambda item: item[1] - math.floor(item[1]),
            reverse=True,
        )
        for name, _ in ranked[:leftover]:
            counts[name] += 1

    writer_to_split: dict[str, SplitName] = {}
    cursor = 0
    for name, _ in active_splits:
        count = counts[name]
        for writer_id in writer_ids[cursor : cursor + count]:
            writer_to_split[writer_id] = name
        cursor += count

    return [
        rec.model_copy(update={"split": writer_to_split[rec.writer_id]})
        for rec in records
    ]
