"""Compare two kinds of completed non-long watches within the 1K training window."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def collect(cache_dir):
    names = ("train", "user", "video", "tab", "time_ms", "play_ms", "label",
             "history", "video_duration", "video_tag_combo", "combo_tags")
    data = {name: np.load(cache_dir / f"{name}.npy", mmap_mode="r") for name in names}
    tags = data["combo_tags"]
    has_tag = np.zeros((len(tags), int(tags.max()) + 1), dtype=bool)
    has_tag[np.arange(len(tags))[:, None], tags] = True
    has_tag[:, 0] = False
    overlap = (has_tag.astype(np.int32) @ has_tag.T.astype(np.int32)) > 0
    chunks = []
    for start in range(0, len(data["train"]), 40_000):
        anchor = data["train"][start:start + 40_000]
        candidate = data["video"][anchor]
        duration = data["video_duration"][candidate]
        candidate_tag = data["video_tag_combo"][candidate]
        prior = data["history"][anchor]
        valid = prior >= 0
        history = prior.clip(min=0)
        old_video = data["video"][history]
        matching = (valid & (duration[:, None] > 18) & (data["video_duration"][old_video] > 18)
                    & (old_video != candidate[:, None]) & (data["tab"][history] == data["tab"][anchor, None])
                    & overlap[candidate_tag[:, None], data["video_tag_combo"][old_video]])
        times = np.where(matching, data["time_ms"][history], -1)
        latest = times.max(axis=1, keepdims=True)
        # Never resolve simultaneous matching events by their file order.
        unique = matching.any(axis=1) & ((times == latest).sum(axis=1) == 1)
        row = history[np.arange(len(anchor)), times.argmax(axis=1)]
        play = data["play_ms"][row]
        elapsed = data["time_ms"][anchor] - data["time_ms"][row]
        keep = unique & (data["label"][row] == 0) & (play > 0) & (play < 18_000) & (play < elapsed)
        selected = anchor[keep]
        chunks.append(pd.DataFrame({
            "user": data["user"][selected], "tab": data["tab"][selected],
            "duration_band": np.searchsorted([30, 60], duration[keep], side="right"),
            "tag_combo": candidate_tag[keep], "watched_at_least_5s": play[keep] >= 5_000,
            "next_long_view": data["label"][selected],
        }))
    return pd.concat(chunks, ignore_index=True)


def summarize(rows):
    crude = {}
    for name, late in (("under_5s", False), ("5s_to_under_18s", True)):
        group = rows[rows.watched_at_least_5s == late]
        crude[name] = {"exposures": len(group), "users": int(group.user.nunique()),
                       "long_views": int(group.next_long_view.sum()),
                       "rate": float(group.next_long_view.mean()) if len(group) else None}
    if any(group["exposures"] == 0 for group in crude.values()):
        return {"crude": crude, "matched": None}
    keys = ["user", "tab", "duration_band", "tag_combo"]
    cells = rows.groupby(keys + ["watched_at_least_5s"]).next_long_view.agg(["size", "sum"]).unstack(fill_value=0)
    counts, positives = cells["size"], cells["sum"]
    keep = (counts[False] > 0) & (counts[True] > 0)
    counts, positives = counts[keep], positives[keep]
    if counts.empty:
        return {"crude": crude, "matched": None}
    # Each stratum contributes exactly the same weight to the two group rates.
    weights = counts.min(axis=1)
    rates = positives.div(counts)
    by_user = rates.mul(weights, axis=0).assign(weight=weights).groupby(level="user").sum()
    total = by_user.sum()
    quick, longer = (float(total[k] / total["weight"]) for k in (False, True))
    vals = by_user[[False, True, "weight"]].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(20):
        draw = rng.integers(len(vals), size=(100, len(vals)))
        sums = vals[draw].sum(axis=1)
        diffs.extend((sums[:, 1] - sums[:, 0]) / sums[:, 2])
    return {
        "crude": crude,
        "matched": {"strata": len(weights), "users": len(by_user), "weight_per_arm": int(weights.sum()),
                    "under_5s_rate": quick, "5s_to_under_18s_rate": longer, "difference": longer - quick,
                    "difference_user_bootstrap_95pct": np.quantile(diffs, [.025, .975]).tolist()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = summarize(collect(args.cache))
    result = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    print(result)
    if args.output is not None:
        args.output.write_text(result + "\n", encoding="utf-8")
