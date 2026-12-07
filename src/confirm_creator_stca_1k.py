"""Replicate fixed creator-aware STCA ranking on later regular KuaiRand-1K exposures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from creator_stca_1k import CreatorRanker, load_creator_ranker, local_midnight
from evaluate_1k_comparison import compare_margins, grouped_auc, score, user_contributions
from evaluate_watch_split_1k import gauc_difference
from prepare_1k_comparison import pair_rows
from prepare_creator_evidence_1k import TrainingHistory, local_day
from train_1k_comparison import load_cache
from train_baseline import metrics


WINDOW_START = local_midnight("2022-04-30")
WINDOW_END = local_midnight("2022-05-09")
EVIDENCE_CUTOFF = local_midnight("2022-04-22")


class WindowHistories:
    """Same complete timestamp groups as the original 16-slot cache, built on demand."""

    def __init__(self, users, times):
        self.users, self.times = users, times
        new = np.r_[True, (users[1:] != users[:-1]) | (times[1:] != times[:-1])]
        self.first = np.maximum.accumulate(np.where(new, np.arange(len(times), dtype=np.int32), 0))

    def __getitem__(self, anchors):
        first = self.first[anchors, None]
        rows = first + np.arange(-16, 0, dtype=np.int32)
        safe = rows.clip(min=0)
        users = self.users[anchors, None]
        valid = (rows >= 0) & (self.users[safe] == users)
        outside = first - 17
        idx = outside.clip(min=0)
        partial_group = (outside >= 0) & (self.users[idx] == users) & (self.times[idx] == self.times[safe])
        valid &= ~partial_group
        if np.any(valid & (self.times[safe] >= self.times[anchors, None])):
            raise ValueError("Found simultaneous or future history.")
        return np.where(valid, rows, -1)


class CutoffEvidence:
    def __init__(self, cache, training_history, snapshot):
        self.cache = cache
        self.history, self.snapshot = training_history, snapshot

    def lookup(self, anchors, candidates):
        return self.history.features(self.snapshot, self.cache["tab"][anchors], self.cache["video"][candidates])


def local_date_time(ms):
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").tz_convert("Asia/Shanghai").isoformat()


def make_window(original, data_dir):
    types = {"user_id": "int32", "video_id": "int32", "time_ms": "int64", "date": "int32", "tab": "int16",
             "long_view": "int8", "play_time_ms": "float64", "duration_ms": "float64", "is_rand": "int8"}
    source = data_dir / "log_standard_4_22_to_5_08_1k.csv"
    parts = []
    for part in pd.read_csv(source, usecols=list(types), dtype=types, chunksize=250_000):
        selected = (part.is_rand.eq(0) & part.date.between(20220430, 20220508)
                    & part.time_ms.between(WINDOW_START, WINDOW_END, inclusive="left"))
        if selected.any():
            parts.append(part.loc[selected].drop(columns="is_rand"))
    if not parts:
        raise ValueError("No regular exposures in the requested dates and local time window.")
    # An extra predecessor reveals when the oldest 16-slot boundary cuts a tied group.
    users = original["user"]
    stops = np.r_[np.flatnonzero(users[1:] != users[:-1]) + 1, len(users)]
    starts = np.r_[0, stops[:-1]]
    tails = np.concatenate([np.arange(max(lo, hi - 17), hi) for lo, hi in zip(starts, stops)])
    if np.any(original["time_ms"][tails] >= WINDOW_START):
        raise ValueError("Original-cache carryover crosses the later-window start.")
    prefix = pd.DataFrame({"user_id": users[tails], "video_id": original["video"][tails] - 1,
                           "time_ms": original["time_ms"][tails], "date": 0, "tab": original["tab"][tails],
                           "long_view": original["label"][tails], "play_time_ms": original["play_ms"][tails],
                           "duration_ms": np.nan})
    frame = pd.concat([prefix, *parts], ignore_index=True)
    del parts
    frame = frame.sort_values(["user_id", "time_ms"], kind="stable", ignore_index=True)
    keep = frame.date.to_numpy() != 0
    later = frame.loc[keep]
    if (not later.long_view.isin([0, 1]).all() or not later.tab.between(0, 14).all()
            or not later.user_id.between(0, original["manifest"]["num_users"] - 1).all()):
        raise ValueError("Model inputs or long-view labels outside their domains.")
    first, second = pair_rows(later)
    rows = np.flatnonzero(keep)
    val = np.sort(np.random.default_rng(42).choice(rows, size=min(len(rows), 100_000), replace=False))
    cache = {**original, "user": frame.user_id.to_numpy(), "video": frame.video_id.to_numpy() + 1,
             "time_ms": frame.time_ms.to_numpy(), "tab": frame.tab.to_numpy(),
             "label": frame.long_view.to_numpy(), "play_ms": frame.play_time_ms.to_numpy()}
    cache["history"] = WindowHistories(cache["user"], cache["time_ms"])
    if cache["video"].min() < 1 or cache["video"].max() >= len(original["video_tag_combo"]):
        raise ValueError("Unknown catalog video outside the static feature table.")
    gap = cache["time_ms"][second] - cache["time_ms"][first]
    if not (keep[first].all() and keep[second].all() and ((gap > 0) & (gap <= 600_000)).all()
            and (cache["video"][first] != cache["video"][second]).all()
            and (cache["user"][first] == cache["user"][second]).all()
            and (cache["tab"][first] == cache["tab"][second]).all()
            and (cache["label"][first] != cache["label"][second]).all()
            and (frame.date.to_numpy()[first] == frame.date.to_numpy()[second]).all()):
        raise ValueError("Later pair construction changed.")
    cohort_hash = hashlib.sha256()
    for keys in (val, first, second):
        for name in ("user", "time_ms", "tab", "video"):
            cohort_hash.update(np.ascontiguousarray(cache[name][keys]).tobytes())
    info = {"regular_rows": len(later), "window_users": int(later.user_id.nunique()),
            "first_observed_local_time": local_date_time(later.time_ms.min()),
            "last_observed_local_time": local_date_time(later.time_ms.max()),
            "rows_by_log_date": {int(k): int(v) for k,v in later.date.value_counts().sort_index().items()},
            "selection": "is_rand=0, log date 20220430..20220508, Asia/Shanghai time in [Apr 30 00:00, May 09 00:00).",
            "window_ending_note": "The recorded first and last instants give actual data coverage.",
            "pointwise_rows": len(val), "pair_count": len(first),
            "pair_users": len(np.unique(cache["user"][first])), "cohort_sha256": cohort_hash.hexdigest(),
            "pairs_across_local_midnight": int(np.sum(local_day(cache["time_ms"][first]) != local_day(cache["time_ms"][second]))),
            "carryover_rows": len(tails), "fixed_sample_seed": 42}
    return cache, val, first, second, info


def pair_breakdown(cache, features, first, second, before, after):
    # The original frozen mapping uses 1 for every video below 10 training exposures.
    rare = cache["video_embedding_id"][cache["video"][first]] == 1
    rare &= cache["video_embedding_id"][cache["video"][second]] == 1
    supported_a = features.lookup(first, first)[:, 3] > 0
    supported_b = features.lookup(first, second)[:, 3] > 0
    masks = {"both_rare_both_supported": rare & supported_a & supported_b,
             "both_rare_one_supported": rare & (supported_a ^ supported_b),
             "both_rare_neither_supported": rare & ~supported_a & ~supported_b,
             "at_least_one_frequent": ~rare}
    users = cache["user"][first]
    groups = {k: compare_margins(users[m], before[m], after[m]) if m.any() else {"pairs": 0, "net_correct": 0}
              for k, m in masks.items()}
    delta = (after > 0).astype(int) - (before > 0).astype(int)
    if len(first) != sum(g["pairs"] for g in groups.values()) or int(delta.sum()) != sum(g["net_correct"] for g in groups.values()):
        raise ValueError("Rare-video subgroups do not sum to the complete pair comparison.")
    by_user = pd.Series(delta).groupby(users).agg(pairs="size", net_correct="sum")
    ordered = by_user.sort_values("pairs", ascending=False, kind="stable")
    return {"status": "Post hoc exploratory breakdown of the reused later-window pairs.",
            "definition": "Rare means fewer than 10 original training exposures; author support requires earlier training feedback on other videos by that author, available at the frozen 4/22 cutoff.",
            "groups": groups, "by_user": user_contributions(users, before, after),
            "top_five_by_pair_count": [{"user": int(u), "pairs": int(r.pairs), "net_correct": int(r.net_correct)}
                                       for u, r in ordered.head(5).iterrows()],
            "users_with_net_change": [{"user": int(u), "pairs": int(r.pairs), "net_correct": int(r.net_correct)}
                                      for u, r in ordered[ordered.net_correct != 0].iterrows()]}


def later_ranker(original, cache, checkpoint):
    source_ranker = load_creator_ranker(original, checkpoint)
    evidence = source_ranker.features
    if evidence.cutoff_day != int(local_day(np.array([EVIDENCE_CUTOFF]))[0]):
        raise ValueError("Creator evidence is not the frozen Apr 22 snapshot.")
    history = TrainingHistory(original, evidence.authors)
    snapshot = history.snapshot(evidence.cutoff_day)
    # Rebuilt later-window feature lookup must exactly match the original retained snapshot.
    rows = original["val_sample"][::97]
    np.testing.assert_array_equal(history.features(snapshot, original["tab"][rows], original["video"][rows]),
                                  evidence.lookup(rows))
    features = CutoffEvidence(cache, history, snapshot)
    return CreatorRanker(cache, source_ranker.base, features, source_ranker.seed,
                        source_ranker.coefficients, source_ranker.context_coefficients,
                        creator_only=source_ranker.creator_only)


def run(original, cache, val, first, second, info, checkpoint):
    ranker = later_ranker(original, cache, checkpoint)
    arm = "F2" if ranker.creator_only else "F"
    scores, margins = {}, {}
    direction = 2 * cache["label"][first].astype(float) - 1
    for name, predict in (("E", lambda a, b: score(ranker.base, cache, a, b)), (arm, ranker.score)):
        scores[name] = predict(val, val)
        margins[name] = (predict(first, first) - predict(first, second)) * direction
        if not np.isfinite(scores[name]).all() or not np.isfinite(margins[name]).all():
            raise ValueError("Non-finite model scores.")
    users, labels = cache["user"][val], cache["label"][val]
    pointwise = {arm: {**metrics(labels, p), **grouped_auc(users, labels, p)} for arm, p in scores.items()}
    pairs = compare_margins(cache["user"][first], margins["E"], margins[arm])
    gauc = gauc_difference(users, labels, scores["E"], scores[arm])
    np.testing.assert_allclose(gauc["delta"], pointwise[arm]["gauc"] - pointwise["E"]["gauc"], atol=1e-12)
    improved = {k: bool(pointwise[arm][k] > pointwise["E"][k]) for k in ("auc", "gauc")}
    improved["log_loss"] = bool(pointwise[arm]["log_loss"] < pointwise["E"]["log_loss"])
    improved["overall_pair_accuracy"] = bool(pairs["net_correct"] > 0)
    return {"seed": int(ranker.seed), "arm": arm, "window": info, "pointwise": pointwise,
            f"gauc_{arm}_minus_E": gauc, f"pairs_E_to_{arm}": pairs,
            "exploratory_pair_breakdown": pair_breakdown(cache, ranker.features, first, second, margins["E"], margins[arm]),
            "improved_vs_E": improved, "all_four_improved": all(improved.values()),
            "controls": {"creator_snapshot_local_time": local_date_time(EVIDENCE_CUTOFF),
                         "snapshot_verified_against_original_rows": len(original["val_sample"][::97]),
                         "features": "Original frozen STCA weights, video embedding IDs, static catalog and fitted creator head; only strictly earlier observed histories advance.",
                         "history": "Use at most 16 earlier records in complete tied-timestamp groups. Both pair scores share the first anchor snapshot, including its page.",
                         "window_status": ("F2 is a follow-up defined after F was evaluated on both periods. "
                                           "This is a reused later window." if ranker.creator_only else
                                           "Later-window replication. Earlier project work had examined this period."),
                         "uncertainty": "GAUC and paired accuracy intervals resample users together 2000 times conditional on the frozen models."}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "1k_cache")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "kuairand-1k" / "KuaiRand-1K" / "data")
    args = parser.parse_args()
    torch.set_num_threads(3)
    original = load_cache(args.cache)
    cache, val, first, second, info = make_window(original, args.data_dir)
    print(json.dumps(info), flush=True)
    for checkpoint in args.checkpoints:
        report = run(original, cache, val, first, second, info, checkpoint)
        output = checkpoint.parent / "later.json"
        out = output.with_suffix(".tmp")
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        out.replace(output)
        print(f"{output}: {report['improved_vs_E']}", flush=True)

