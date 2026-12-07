"""Evaluate a frozen long-view ranker with and without a personal creator adjustment."""

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from evaluate_1k_comparison import grouped_auc, record
from evaluate_watch_split_1k import gauc_difference


def score_metrics(users, labels, scores):
    if not len(labels):
        return {"auc": None, "log_loss": None, "gauc": None, "gauc_users": 0, "gauc_exposures": 0}
    return {
        "auc": float(roc_auc_score(labels, scores)) if labels.min() < labels.max() else None,
        "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
        **grouped_auc(users, labels, scores),
    }


def case_examples(cache, rows, cold, base, new, personal):
    """Compare neighboring scored rare items in the same user, page and duration bin."""
    users, tabs, times, videos, labels = (cache[key][rows] for key in ("user", "tab", "time_ms", "video", "label"))
    durations = cache["video_duration"][videos]
    valid = np.flatnonzero(cold & np.isfinite(durations) & (durations > 0))
    bands = np.searchsorted([18, 30, 60, 120, 180, 300], durations, side="right")
    order = valid[np.lexsort((rows[valid], times[valid], bands[valid], tabs[valid], users[valid]))]
    first, second = order[:-1], order[1:]
    eligible = ((users[first] == users[second]) & (tabs[first] == tabs[second])
                & (bands[first] == bands[second]) & (times[first] < times[second])
                & (videos[first] != videos[second]) & (labels[first] != labels[second])
                & ((personal[first, 1] > 0) | (personal[second, 1] > 0)))
    first, second = first[eligible], second[eligible]
    positive = np.where(labels[first] == 1, first, second)
    negative = np.where(labels[first] == 0, first, second)
    before = base[positive] - base[negative]
    after = new[positive] - new[negative]
    change = after - before

    def candidate(pos):
        row = rows[pos]
        return {
            **record(cache, row), "duration_s": float(durations[pos]),
            "prior_other_exposures": int(personal[pos, 1]), "prior_other_longs": int(personal[pos, 2]),
            "personal_signal": float(personal[pos, 0]),
            "base_score": float(base[pos]), "new_score": float(new[pos]),
        }

    result = {"eligible_pairs": int(len(first)), "eligible_users": int(np.unique(users[first]).size),
              "description": "Adjacent within sampled rare records of the same user, page and video duration bin. Different times, distinct videos, opposite labels, at least one personal history. Each score uses its own exposure-time history. Only strict reversals count; example is closest to median margin change per direction."}
    for name, sign in (("corrected", 1), ("new_error", -1)):
        flips = np.flatnonzero((sign * before < 0) & (sign * after > 0))
        result[name + "_count"] = len(flips)
        if len(flips):
            case = flips[np.argmin(np.abs(change[flips] - np.median(change[flips])))]
            result[name] = {"tab": int(tabs[first[case]]), "long": candidate(positive[case]),
                            "nonlong": candidate(negative[case])}
        else:
            result[name] = None
    return result


def report(cache, rows, base_probs, new_probs, personal):
    rows = np.asarray(rows)
    base, new = (np.asarray(p, dtype=float) for p in (base_probs, new_probs))
    personal = np.asarray(personal)
    if rows.ndim != 1 or personal.shape != (len(rows), 3) or base.shape != rows.shape or new.shape != rows.shape:
        raise ValueError("Expected one score and three personal history fields per exposure.")
    if not np.isfinite(personal).all() or np.any(personal[:, 1:] < 0) or np.any(personal[:, 2] > personal[:, 1]):
        raise ValueError("Invalid personal history.")
    for scores in (base, new):
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError("Invalid long-view probability.")
    cold = cache["video_embedding_id"][cache["video"][rows]] == 1
    supported = personal[:, 1] > 0
    unchanged = ~cold | ~supported
    np.testing.assert_array_equal(base[unchanged], new[unchanged],
                                  err_msg="A warm or unsupported candidate's score changed.")

    users, labels = cache["user"][rows], cache["label"][rows]
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary long-view labels.")
    cohorts = {}
    for key, mask in (("overall", np.ones(len(rows), dtype=bool)), ("cold", cold),
                      ("cold_supported", cold & supported), ("cold_unsupported", cold & ~supported),
                      ("warm", ~cold)):
        u, y, old, revised = users[mask], labels[mask], base[mask], new[mask]
        prior_metrics = score_metrics(u, y, old)
        new_metrics = score_metrics(u, y, revised)
        group = {"rows": len(y), "users": len(np.unique(u)), "base": prior_metrics, "new": new_metrics}
        if key in {"cold", "cold_supported"}:
            if prior_metrics["gauc_users"] >= 2:
                delta = gauc_difference(u, y, old, revised)
                np.testing.assert_allclose(delta["delta"], new_metrics["gauc"] - prior_metrics["gauc"], atol=1e-12)
            else:
                estimate = None if prior_metrics["gauc"] is None else new_metrics["gauc"] - prior_metrics["gauc"]
                delta = {"delta": estimate, "user_bootstrap_95pct": None}
            group["gauc_delta"] = delta
        cohorts[key] = group
    return {
        "cohorts": cohorts,
        "checks": {"warm_and_unsupported_exactly_equal": True, "unchanged_rows_checked": int(unchanged.sum())},
        "uncertainty": "Paired 95% percentile interval resampling eligible users with replacement, 2000 replicates conditional on the fitted weights.",
        "examples": case_examples(cache, rows, cold, base, new, personal),
    }
