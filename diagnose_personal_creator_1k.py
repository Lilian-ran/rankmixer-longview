"""Check earlier personal responses to a creator's other works inside the training period."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss

from evaluate_1k_comparison import grouped_auc
from prepare_creator_evidence_1k import LOCAL_OFFSET_MS, CreatorEvidence, file_digest


def midnight(day):
    return int(np.datetime64(day, "ms").astype(np.int64)) - LOCAL_OFFSET_MS


def earlier_totals(event_key, ready, event_values, query_key, anchor_time):
    """Sum rows with the exact key whose playback finished strictly before the query."""
    offset = min(ready.min(), anchor_time.min())
    width = max(ready.max(), anchor_time.max()) - offset + 1
    _, codes = np.unique(np.r_[event_key, query_key], return_inverse=True)
    keys, queries = np.split(codes.astype(np.int64), [len(ready)])
    keys = keys * width + (ready - offset)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    bottom = np.searchsorted(sorted_keys, queries * width, side="left")
    top = np.searchsorted(sorted_keys, queries * width + (anchor_time - offset), side="left")
    sums = np.r_[np.zeros((1, event_values.shape[1])), np.cumsum(event_values[order], axis=0)]
    return sums[top] - sums[bottom]


def diagnostics(cache, evidence):
    rows = cache["train"]
    end = midnight("2022-04-22")
    split = midnight("2022-04-19")
    start = midnight("2022-04-14")
    play = cache["play_ms"][rows]
    time = cache["time_ms"][rows]
    good = np.isfinite(play) & (play >= 0) & ((time + play) < end)
    rows = rows[good]
    users = cache["user"][rows]
    if np.any(np.diff(users) < 0):
        raise ValueError("Expected user-sorted training cache")
    boundaries = np.r_[0, np.flatnonzero(np.diff(users)) + 1, len(rows)]
    segments = []
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        history = rows[lo:hi]
        video = cache["video"][history]
        author = evidence.authors[video]
        time = cache["time_ms"][history]
        ready = time + np.floor(cache["play_ms"][history]).astype(np.int64)
        rare = cache["video_embedding_id"][video] == 1
        pick = rare & (time >= start) & ((ready < split) | (time >= split))
        if not pick.any():
            continue
        features = evidence.features[history]
        y = cache["label"][history]
        expected = expit(features[:, :3].sum(axis=1).astype(float))
        data = np.column_stack((np.ones(len(history)), y, y - expected))
        def totals(key):
            return earlier_totals(key, ready, data, key[pick], time[pick])
        personal = totals(author) - totals(video)
        personal[author[pick] == 0] = 0
        n, positives, residual_sum = personal.T
        if (n < 0).any() or (positives < 0).any() or (positives > n).any():
            raise ValueError("Invalid earlier-response count")
        tab = cache["tab"][history]
        page_count, page_positive, page_resid = totals(tab).T
        person_rate = (page_positive + 8) / (page_count + 16)
        person_resid = page_resid / (page_count + 16)
        signal = (residual_sum - n * person_resid) / (n + 3)
        parts = np.column_stack((history[pick], features[pick], logit(person_rate),
                                 np.log1p(n), n > 0, signal, n, positives))
        segments.append(parts)
    result = np.concatenate(segments)
    row = result[:, 0].astype(int)
    fit = cache["time_ms"][row] < split
    test = ~fit
    x, y = result[:, 1:-2], cache["label"][row]
    n, positives = result[:, -2:].T
    p = {}
    for name, cols in (("control", x[:, :-1]), ("personal", x)):
        # Identical controls include prior support; only the last input uses
        # whether this user actually watched this creator's other works at length.
        m = LogisticRegression(max_iter=500, tol=1e-7)
        m.fit(cols[fit], y[fit])
        p[name] = m.predict_proba(cols[test])[:, 1]
    sample = row[test]
    point_y = y[test]
    point_n, point_pos = n[test], positives[test]
    temp = []
    for start_idx in range(0, len(sample), 20_000):
        r = sample[start_idx:start_idx + 20_000]
        h = cache["history"][r]
        safe = h.clip(min=0)
        prev_video = cache["video"][safe]
        cur_video = cache["video"][r, None]
        prev_play = cache["play_ms"][safe]
        elapsed = cache["time_ms"][r, None] - cache["time_ms"][safe]
        seen = ((h >= 0) & (prev_play >= 0) & (prev_play < elapsed)
                & (prev_video != cur_video) & (evidence.authors[cur_video] > 0)
                & (evidence.authors[cur_video] == evidence.authors[prev_video])).any(axis=1)
        temp.append(seen)
    recent = np.concatenate(temp)
    if np.any(recent & (point_n == 0)):
        raise ValueError("Recent 16-slot evidence must also occur in the full history")
    cohorts = {}
    for name, mask in (("all_rare", np.ones(len(sample), dtype=bool)),
                       ("prior_other_video", point_n > 0), ("no_personal_prior", point_n == 0),
                       ("all_prior_long", (point_n > 0) & (point_pos == point_n)),
                       ("all_prior_nonlong", (point_n > 0) & (point_pos == 0)),
                       ("mixed_prior_outcomes", (point_pos > 0) & (point_pos < point_n))):
        labels = point_y[mask]
        if not len(labels):
            continue
        report = {"rows": len(labels), "users": int(np.unique(cache["user"][sample[mask]]).size),
                  "observed_long_rate": float(labels.mean())}
        for model, values in p.items():
            report[model] = {"mean_forecast": float(values[mask].mean()),
                             "auc": float(roc_auc_score(labels, values[mask])) if len(np.unique(labels)) == 2 else None,
                             "log_loss": float(log_loss(labels, values[mask], labels=[0, 1])),
                             **grouped_auc(cache["user"][sample[mask]], labels, values[mask])}
        cohorts[name] = report
    return {"fit_rare_exposures": int(fit.sum()), "fit_supported_exposures": int((fit & (n > 0)).sum()),
            "score_rare_exposures": len(sample), "recent_16_supported": int(recent.sum()),
            "all_history_supported": int((point_n > 0).sum()), "cohorts": cohorts,
            "design": "All histories come from the original training split. Read other videos by the same author from strictly completed earlier plays by the same user. Score Apr19-21 (answers completed by Apr22), fit the logistic diagnostic on Apr14-18 (answers completed by Apr19). Rare means <10 exposures across the original training window, used for cohort selection. Both diagnostics see page/duration logit, tag lift, global author lift and support, user's earlier same-page long rate, and personal creator support/count. Only the second sees the smoothed personal long-view residual relative to context/tag/global-author expectation, centered on this user's past same-page residual. No STCA or validation-window model is fit."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/1k_cache"))
    parser.add_argument("--evidence", type=Path, default=Path("runs/1k_creator_evidence"))
    parser.add_argument("--output", type=Path, default=Path("runs/1k_personal_creator_diagnostic.json"))
    args = parser.parse_args()
    cache = {p.stem: np.load(p, mmap_mode="r") for p in args.cache.glob("*.npy")}
    cache["manifest_sha256"] = file_digest(args.cache / "manifest.json")
    evidence = CreatorEvidence(args.evidence, cache)
    report = diagnostics(cache, evidence)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["score_rare_exposures"], report["recent_16_supported"], report["all_history_supported"])
