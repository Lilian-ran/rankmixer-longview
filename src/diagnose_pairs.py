"""Compare nearby observed exposures with opposite long-view labels."""

import numpy as np
import pandas as pd


def _pair_counts(pairs):
    wrong = pairs["margin"] > 0
    return {
        "pairs": len(pairs),
        "users": int(pairs["user_id"].nunique()),
        "wrong": int(wrong.sum()),
        "wrong_users": int(pairs.loc[wrong, "user_id"].nunique()),
        "correct": int((pairs["margin"] < 0).sum()),
        "ties": int((pairs["margin"] == 0).sum()),
        "wrong_rate": float(wrong.mean()) if len(pairs) else None,
    }


def _exposure(pair, prefix):
    duration = pair[prefix + "duration_ms"]
    play_time = pair[prefix + "play_time_ms"]
    return {
        "video_id": int(pair[prefix + "video_id"]),
        "time_ms": int(pair[prefix + "time_ms"]),
        "duration_ms": None if pd.isna(duration) else int(duration),
        "play_time_ms": None if pd.isna(play_time) else int(play_time),
        "score": float(pair[prefix + "score"]),
        "long_view": int(pair[prefix + "long_view"]),
    }


def _nearby_pairs(frame, scores):
    keys = ["user_id", "date", "tab"]
    fields = ["time_ms", "video_id", "play_time_ms", "duration_ms", "long_view"]
    rows = frame.loc[:, keys + fields].copy()
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(rows),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite prediction for each exposure.")
    if not rows["long_view"].isin([0, 1]).all():
        raise ValueError("Expected binary long-view labels.")

    rows["score"] = scores
    rows = rows.sort_values(keys + ["time_ms"], ignore_index=True)
    rows["unique_time"] = ~rows.duplicated(keys + ["time_ms"], keep=False)
    prev = rows.groupby(keys, sort=False)[fields + ["score", "unique_time"]].shift()
    gap_ms = rows["time_ms"] - prev["time_ms"]
    eligible = (
        rows["unique_time"]
        & prev["unique_time"].eq(True)
        & gap_ms.gt(0) & gap_ms.le(600_000)
        & rows["video_id"].ne(prev["video_id"])
        & rows["long_view"].ne(prev["long_view"])
    )
    pairs = rows.loc[eligible].join(prev.loc[eligible].add_prefix("prev_"))
    pairs["gap_seconds"] = gap_ms[eligible] / 1000
    # Positive margin means the non-long exposure received the higher score.
    pairs["margin"] = (pairs["score"] - pairs["prev_score"]) * (1 - 2 * pairs["long_view"].astype(int))
    return pairs


def _representative_error(pairs):
    wrong = pairs.loc[pairs["margin"] > 0]
    if wrong.empty:
        return None
    representative = (wrong["margin"] - wrong["margin"].median()).abs().idxmin()
    pair = wrong.loc[representative]
    earlier, later = _exposure(pair, "prev_"), _exposure(pair, "")
    positive, negative = (earlier, later) if earlier["long_view"] else (later, earlier)
    return {
        "user_id": int(pair["user_id"]),
        "date": int(pair["date"]),
        "tab": int(pair["tab"]),
        "gap_seconds": float(pair["gap_seconds"]),
        "wrong_margin": float(pair["margin"]),
        "long_view": positive,
        "no_long_view": negative,
    }


def diagnose_watch_time_gap(frame, scores):
    """Within the original pairs, examine a large gap in realized watch time."""
    pairs = _nearby_pairs(frame, scores)
    later_is_long = pairs["long_view"].eq(1)
    long_ms = pairs["play_time_ms"].where(later_is_long, pairs["prev_play_time_ms"])
    short_ms = pairs["prev_play_time_ms"].where(later_is_long, pairs["play_time_ms"])
    selected = pairs.loc[long_ms.ge(30_000) & short_ms.between(0, 5_000, inclusive="left")]
    short_is_zero = short_ms.loc[selected.index].eq(0)
    positive_play = selected.loc[~short_is_zero]
    return {
        "overall": _pair_counts(selected),
        "zero_seconds": _pair_counts(selected.loc[short_is_zero]),
        "under_five_nonzero": _pair_counts(positive_play),
        "example_nonzero": _representative_error(positive_play),
    }


def diagnose_pairs(frame, scores):
    """Report wrong orderings among adjacent, unambiguous exposure pairs."""
    pairs = _nearby_pairs(frame, scores)
    durations = pairs[["duration_ms", "prev_duration_ms"]]
    known = durations.gt(0).all(axis=1)
    both_long = durations.gt(18_000).all(axis=1)
    by_duration = {
        "both_over_18s": _pair_counts(pairs[known & both_long]),
        "at_least_one_at_most_18s": _pair_counts(pairs[known & ~both_long]),
        "unknown": _pair_counts(pairs[~known]),
    }
    return {
        "definition": "Adjacent in the same user, date and tab. Distinct videos, opposite observed labels, unique timestamps, and a gap in (0, 600] seconds. Wrong means the non-long exposure scored higher. Ties are included in the denominator and counted separately.",
        "example_rule": "Wrong pair with score gap nearest the median wrong gap. Ties are resolved by user, date, tab and time order.",
        "overall": _pair_counts(pairs),
        "by_duration": by_duration,
        "example": _representative_error(pairs),
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Inspect 30-second vs. under-5-second pairs in saved predictions.")
    parser.add_argument("validation_parquet")
    args = parser.parse_args()
    validation = pd.read_parquet(args.validation_parquet)
    print(json.dumps(diagnose_watch_time_gap(validation, validation["score"]), indent=2, allow_nan=False))
