"""Measure how the association of historical feedback with the next long view varies by elapsed time."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from creator_stca_1k import TRAIN_END
from train_1k_comparison import load_cache


GAP_NAMES = ("under_30min", "30min_to_under_24h", "at_least_24h")


def collect(cache):
    tags = cache["combo_tags"]
    included = np.zeros((len(tags), int(tags.max()) + 1), dtype=np.int32)
    included[np.arange(len(tags))[:, None], tags] = 1
    included[:, 0] = 0
    overlap = (included @ included.T) > 0
    chunks = []
    completed_targets = 0
    latest_unique = 0
    for offset in range(0, len(cache["train"]), 40_000):
        anchor = cache["train"][offset:offset + 40_000]
        video = cache["video"][anchor]
        duration = cache["video_duration"][video]
        play = cache["play_ms"][anchor]
        eligible = ((duration > 18) & (play >= 0)
                    & (cache["time_ms"][anchor] + play < TRAIN_END))
        completed_targets += int(eligible.sum())
        anchor, video, duration = anchor[eligible], video[eligible], duration[eligible]
        tags_now = cache["video_tag_combo"][video]
        prior = cache["history"][anchor]
        indices = prior.clip(min=0)
        prior_video = cache["video"][indices]
        matching = ((prior >= 0) & (prior_video != video[:, None])
                    & (cache["video_duration"][prior_video] > 18)
                    & (cache["tab"][indices] == cache["tab"][anchor, None])
                    & overlap[tags_now[:, None], cache["video_tag_combo"][prior_video]])
        times = np.where(matching, cache["time_ms"][indices], -1)
        latest = times.max(axis=1, keepdims=True)
        unique = (latest[:, 0] >= 0) & ((latest == times).sum(axis=1) == 1)
        latest_unique += int(unique.sum())
        prev = indices[np.arange(len(anchor)), times.argmax(axis=1)]
        gap = cache["time_ms"][anchor] - cache["time_ms"][prev]
        prior_play = cache["play_ms"][prev]
        label = cache["label"][prev]
        quick = (label == 0) & (prior_play < 5_000) & (prior_play > 0)
        long = label == 1
        take = unique & (prior_play >= 0) & (gap > prior_play) & (quick | long)
        rows = anchor[take]
        chunks.append(pd.DataFrame({
            "user": cache["user"][rows], "tab": cache["tab"][rows], "tag": tags_now[take],
            "length": np.searchsorted([30, 60], duration[take], side="right"),
            "bucket": np.searchsorted([1_800_000, 86_400_000], gap[take], side="right"),
            "ample_time": (gap[take] >= 120_000) & (cache["video_duration"][cache["video"][prev[take]]] <= 120),
            "prior_long": long[take].astype(int), "next_long": cache["label"][rows],
        }))
    return pd.concat(chunks, ignore_index=True), completed_targets, latest_unique


def matched_contrast(frame, buckets):
    keys = ["user", "tab", "tag", "length"]
    data = frame.groupby(keys + ["bucket", "prior_long"]).next_long.agg(["size", "sum"])
    arms = [(b, state) for b in buckets for state in (0, 1)]
    counts = data["size"].unstack(["bucket", "prior_long"], fill_value=0).reindex(columns=arms, fill_value=0)
    support = counts[(counts > 0).all(axis=1)]
    if support.empty:
        return None
    positives = data["sum"].unstack(["bucket", "prior_long"], fill_value=0).loc[support.index, arms]
    weights = support.min(axis=1)
    by_user = positives.div(support).mul(weights, axis=0).groupby(level="user").sum()
    user_weights = weights.groupby(level="user").sum().to_numpy()
    rates = by_user.to_numpy().sum(axis=0) / user_weights.sum()
    differences = by_user.to_numpy()[:, 1::2] - by_user.to_numpy()[:, ::2]
    contrast = differences[:, 0] if len(buckets) == 1 else differences[:, 0] - differences[:, 1]
    rng = np.random.default_rng(42)
    draws = rng.integers(len(by_user), size=(2000, len(by_user)))
    interval = np.quantile(contrast[draws].sum(axis=1) / user_weights[draws].sum(axis=1), [.025, .975])
    return {
        "strata": len(support), "users": len(by_user), "matched_weight_per_arm": int(weights.sum()),
        "exposures_in_matched_strata": int(support.to_numpy().sum()),
        "by_gap": {GAP_NAMES[b]: {"after_quick": float(rates[2*i]), "after_long": float(rates[2*i+1]),
                                  "difference": float(rates[2*i+1] - rates[2*i])}
                   for i, b in enumerate(buckets)},
        "contrast": float(contrast.sum()/user_weights.sum()), "paired_user_95pct": interval.tolist(),
    }


def diagnose(cache):
    frame, completed, unique = collect(cache)
    crude = {}
    for b, name in enumerate(GAP_NAMES):
        arms = {}
        for state, arm in enumerate(("after_quick", "after_long")):
            rows = frame[(frame.bucket == b) & (frame.prior_long == state)]
            arms[arm] = {"exposures": len(rows), "users": int(rows.user.nunique()),
                         "next_long_rate": float(rows.next_long.mean()) if len(rows) else None}
        crude[name] = arms
    return {
        "all_train_exposures": len(cache["train"]), "eligible_completed_targets": completed,
        "with_unique_latest_match": unique, "observed_quick_or_long": len(frame),
        "crude": crude, "within_window": {name: matched_contrast(frame[frame.bucket == b], [b])
                                           for b, name in enumerate(GAP_NAMES)},
        "near_vs_far_same_strata": matched_contrast(frame[frame.bucket != 1], [0, 2]),
        "secondary_near_vs_middle_same_strata": matched_contrast(frame[frame.bucket != 2], [0, 1]),
        "sensitivity_prior_at_most_120s_and_gap_at_least_120s": matched_contrast(
            frame[(frame.bucket != 2) & frame.ample_time], [0, 1]),
        "design": "Completed training targets before April 22 local midnight; both videos >18s. Most recent different same-page video sharing any nonpadding category within the 16 model slots; skip tied latest match. Prior play must have ended before target. Elapsed time is from prior exposure to target. Within a user, page, full candidate tag combo and candidate duration stratum (>18 to <30, 30 to <60, >=60s), use the minimum arm count as weight. Near-vs-far contrast compares (long minus quick) across four simultaneously supported arms. Bootstrap resamples whole users, holding stratum weights fixed. Descriptive, not a model comparison.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = diagnose(load_cache(args.cache))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
