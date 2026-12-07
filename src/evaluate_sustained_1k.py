"""Evaluate whether a second STCA score separates brief and sustained long views."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score

from creator_stca_1k import load_creator_ranker
from evaluate_1k_comparison import grouped_auc
from train_1k_comparison import load_cache


ARMS = ("long", "scalar_sustained", "sustained", "scalar_conditional", "conditional")


def duration_band(seconds):
    return np.searchsorted([120, 180, 300], seconds, side="right")


def paired_user_interval(contributions, before, after):
    """The estimand is the exposure-weighted average across the eligible user-duration groups."""
    if contributions.empty:
        return {"estimate": None, "user_bootstrap_95pct": None}
    mass = contributions["n"].to_numpy(dtype=float)
    delta = (contributions[after] - contributions[before]).to_numpy()
    estimate = float(delta.sum() / mass.sum())
    if len(mass) < 2:
        return {"estimate": estimate, "user_bootstrap_95pct": None}
    rng = np.random.default_rng(42)
    replicates = []
    for _ in range(20):
        idx = rng.integers(len(mass), size=(100, len(mass)))
        replicates.extend(delta[idx].sum(axis=1) / mass[idx].sum(axis=1))
    return {"estimate": estimate, "user_bootstrap_95pct": np.quantile(replicates, [.025, .975]).tolist()}


def matched_comparison(users, bands, label, scores):
    frame = pd.DataFrame({"user": users, "band": bands, "y": label, **scores})
    grouped = frame.groupby(["user", "band"], sort=False)
    counts = grouped.y.agg(n="size", positive="sum")
    eligible = counts.loc[(counts.positive > 0) & (counts.positive < counts.n)].copy()
    p, n = eligible.positive, eligible.n - eligible.positive
    for arm in scores:
        ranks = grouped[arm].rank(method="average")
        sums = (frame.y * ranks).groupby([frame.user, frame.band]).sum().reindex(eligible.index)
        eligible[arm] = eligible.n * (sums - p * (p + 1) / 2) / (p * n)
    by_user = eligible.groupby(level="user").sum()
    changes = {}
    for before, after in (("long", "sustained"), ("scalar_sustained", "sustained"),
                          ("long", "conditional"), ("scalar_conditional", "conditional")):
        changes[f"{after}_minus_{before}"] = paired_user_interval(by_user, before, after)
    mass = int(eligible.n.sum())
    return {
        "rows_before_matching": len(frame), "users_before_matching": int(frame.user.nunique()),
        "eligible_rows": mass, "eligible_groups": len(eligible), "eligible_users": len(by_user),
        "near_threshold_rows": int(n.sum()), "sustained_rows": int(p.sum()),
        "number_of_possible_pairs": int((n*p).sum()),
        "auc_by_score": {name: float(eligible[name].sum()/mass) if mass else None for name in scores},
        "changes": changes,
    }


def same_video_different_users(videos, users, label, scores):
    """Enumerate cross-user comparisons of the exact same item. Weight each eligible pair equally."""
    credit = {key: 0. for key in scores}
    pair_count = video_count = 0
    participating = set()
    frame = pd.DataFrame({"video": videos, "y": label})
    for _, entries in frame.groupby("video", sort=False):
        pos = entries.index[entries.y == 1].to_numpy()
        neg = entries.index[entries.y == 0].to_numpy()
        if not len(pos) or not len(neg):
            continue
        this_video = 0
        for i in pos:
            others = neg[users[neg] != users[i]]
            if len(others):
                this_video += len(others)
                participating.add(i)
                participating.update(others)
                for arm, values in scores.items():
                    diffs = values[i] - values[others]
                    credit[arm] += (diffs > 0).sum() + .5 * (diffs == 0).sum()
        video_count += int(this_video > 0)
        pair_count += this_video
    return {"pairs": pair_count, "videos": video_count, "rows": len(participating),
            "pair_accuracy_half_credit_for_ties": {arm: v/pair_count if pair_count else None for arm,v in credit.items()}}


def score_summary(users, labels, scores, probability_arms):
    summary = {}
    for key, values in scores.items():
        if len(labels):
            result = grouped_auc(users, labels, values)
            result["auc"] = float(roc_auc_score(labels, values)) if np.unique(labels).size == 2 else None
            if key in probability_arms:
                result["log_loss"] = float(log_loss(labels, values, labels=[0, 1]))
        else:
            result = {"gauc": None, "gauc_users": 0, "gauc_exposures": 0, "auc": None}
            if key in probability_arms:
                result["log_loss"] = None
        summary[key] = result
    return summary


def evaluate(cache, rows, ranker, head):
    rows = np.asarray(rows)
    lengths = cache["video_duration"][cache["video"][rows]]
    play = cache["play_ms"][rows]
    valid = np.isfinite(lengths) & (lengths >= 60) & np.isfinite(play) & (play >= 0)
    rows, lengths, play = rows[valid], lengths[valid], play[valid]
    users, videos, long_label = (cache[key][rows] for key in ("user","video","label"))
    y = play >= 60_000
    if len(rows):
        scores = {k: np.asarray(v, dtype=float) for k,v in head.score(rows).items() if k in ARMS}
        if set(scores) != set(ARMS) or any(v.shape != rows.shape or not np.isfinite(v).all()
                                           or np.any((v < 0) | (v > 1)) for v in scores.values()):
            raise ValueError("Expected all five finite probability vectors.")
        frozen = ranker.score(rows)
        np.testing.assert_allclose(scores["long"], frozen, atol=1e-7, rtol=0)
        for cond, score in (("conditional","sustained"), ("scalar_conditional","scalar_sustained")):
            np.testing.assert_allclose(scores[score], scores["long"]*scores[cond], rtol=1e-7, atol=1e-12)
        max_change = float(np.max(np.abs(frozen - scores["long"])))
    else:
        scores = {k: np.empty(0, dtype=float) for k in ARMS}
        max_change = None
    long = (long_label == 1) & (play >= 18_000)
    near = long & (play < 30_000)
    extremes = near | (long & y)
    s = {k: v[extremes] for k,v in scores.items()}
    return {
        "seed": int(ranker.seed), "sample_rows": len(valid), "duration_eligible_with_valid_play": len(rows),
        "logged_long_and_play_at_least_18s": int(long.sum()), "near_18_to_under_30": int(near.sum()),
        "middle_30_to_under_60": int((long & (play >= 30_000) & ~y).sum()), "sustained_among_long": int((long & y).sum()),
        "all_60s_positives": int(y.sum()), "60s_without_long_label": int((y & (long_label == 0)).sum()),
        "max_abs_change_to_frozen_long_probability": max_change,
        "primary_user_duration_matched": matched_comparison(users[extremes], duration_band(lengths[extremes]), y[extremes], s),
        "all_eligible_60s": score_summary(users, y, {k:scores[k] for k in ("long","sustained","scalar_sustained")},
                                         {"sustained","scalar_sustained"}),
        "all_conditional_on_long": score_summary(users[long], y[long], {k:scores[k][long] for k in ("conditional","scalar_conditional")},
                                                {"conditional","scalar_conditional"}),
        "exploratory_same_video": same_video_different_users(videos[extremes], users[extremes], y[extremes], s),
        "primary_definition": "Among exposures with static duration >=60s and recorded long=1, compare [18s,30s) against >=60s. Compute AUC inside each user and static duration band [60,120), [120,180), [180,300), [300,+inf), then average with eligible cell size weights. Endpoints are independently scored at their own pre-exposure times.",
        "interval_definition": "2000 paired bootstrap resamples of whole eligible users; conditional on fitted models. Ties receive half credit.",
    }


def score_preselected_example(cache, head):
    rows = np.array([4062816, 3285851])
    if (not np.all(cache["video"][rows]-1 == 780903) or not np.array_equal(cache["user"][rows], [528,433])
            or not np.array_equal(cache["play_ms"][rows], [18080,119169]) or not np.all(cache["label"][rows] == 1)):
        raise ValueError("Preselected illustrative rows no longer match the original validation cache.")
    scores = head.score(rows)
    return [{"user": int(cache["user"][r]), "video": int(cache["video"][r]-1), "tab": int(cache["tab"][r]),
             "catalog_seconds": float(cache["video_duration"][cache["video"][r]]), "play_ms": float(cache["play_ms"][r]),
             "long_label": int(cache["label"][r]), "scores": {k: float(v[i]) for k,v in scores.items()}}
            for i,r in enumerate(rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--seeds", nargs="+", type=int, default=[42,2026])
    parser.add_argument("--cache", type=Path, default=root / "runs/1k_cache")
    parser.add_argument("--data-dir", type=Path, default=root / "data/kuairand-1k/KuaiRand-1K/data")
    parser.add_argument("--later", action="store_true")
    args = parser.parse_args()
    from sustained_stca_1k import load_sustained
    torch.set_num_threads(3)
    original = load_cache(args.cache)
    cache, rows = original, original["val_sample"]
    if args.later:
        from confirm_creator_stca_1k import make_window, later_ranker
        cache, rows, _, _, _ = make_window(original, args.data_dir)
    for seed in args.seeds:
        directory = args.cache.parent / f"1k_sustain_{seed}"
        checkpoint = args.cache.parent / f"1k_creator_only_stca_{seed}" / "model.json"
        ranker = later_ranker(original, cache, checkpoint) if args.later else load_creator_ranker(original, checkpoint)
        head = load_sustained(directory / "head.json", cache, ranker)
        report = evaluate(cache, rows, ranker, head)
        report["window"] = "2022-04-30 to 2022-05-08" if args.later else "2022-04-22 to 2022-04-29"
        if not args.later:
            report["preselected_same_video_example_full_validation"] = score_preselected_example(cache, head)
        path = directory / ("later.json" if args.later else "validation.json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        tmp.replace(path)
        print(path, flush=True)


if __name__ == "__main__":
    main()
