"""Compare frozen KuaiRand-1K STCA (E) with its creator-evidence residual (F)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_1k_comparison import compare_margins, grouped_auc, record, score, user_contributions
from evaluate_watch_split_1k import gauc_difference, one_candidate_matches_partial_watch
from train_1k_comparison import load_cache, make_batch
from train_baseline import metrics


def pointwise_groups(users, labels, predictions, masks):
    result = {}
    for name, selected in masks.items():
        y, group_users = labels[selected], users[selected]
        entry = {"rows": len(y), "users": len(np.unique(group_users)), "by_arm": {}}
        if len(np.unique(y)) == 2:
            for arm, values in predictions.items():
                scores = values[selected]
                entry["by_arm"][arm] = {**metrics(y, scores), **grouped_auc(group_users, y, scores)}
        result[name] = entry
    return result


def global_intervals(users, labels, before, after, draws=2000):
    """Paired cluster bootstrap for overall AUC and log loss; sort each model's scores once."""
    unique, group = np.unique(users, return_inverse=True)
    positives, negatives = labels == 1, labels == 0
    positive_users = group[positives]
    orderings = []
    user_losses = []
    for scores in (before, after):
        order = np.argsort(scores[negatives])
        neg_scores = scores[negatives][order]
        # Score ties receive half credit in AUC.
        left = np.searchsorted(neg_scores, scores[positives], side="left")
        right = np.searchsorted(neg_scores, scores[positives], side="right")
        orderings.append((group[negatives][order], left, right))
        clipped = np.clip(scores, np.finfo(float).eps, 1 - np.finfo(float).eps)
        losses = -np.where(positives, np.log(clipped), np.log1p(-clipped))
        user_losses.append(np.bincount(group, weights=losses))
    sizes = np.bincount(group)
    g = len(unique)
    rng = np.random.default_rng(42)
    auc_changes, loss_changes = [], []
    for start in range(0, draws, 16):
        n = min(16, draws - start)
        sampled = rng.integers(g, size=(n, g))
        weights = np.bincount((sampled + np.arange(n)[:, None] * g).ravel(), minlength=n*g).reshape(n, g)
        wpos = weights[:, positive_users]
        aucs = []
        for neg_users, left, right in orderings:
            prefix = np.zeros((n, len(neg_users) + 1), dtype=np.int64)
            np.cumsum(weights[:, neg_users], axis=1, out=prefix[:, 1:])
            numerator = (wpos * (prefix[:, left] + prefix[:, right])).sum(axis=1)
            denom = 2 * wpos.sum(axis=1) * prefix[:, -1]
            aucs.append(np.divide(numerator, denom, out=np.full(n, np.nan), where=denom != 0))
        auc_changes.extend(aucs[1] - aucs[0])
        loss_changes.extend((weights @ (user_losses[1] - user_losses[0])) / (weights @ sizes))
    return {"auc": np.nanquantile(auc_changes, [.025, .975]).tolist(),
            "log_loss": np.quantile(loss_changes, [.025, .975]).tolist()}


def compare_pairs(users, before, after, selected):
    before, after, users = before[selected], after[selected], users[selected]
    if len(before) == 0:
        return {"pairs": 0, "users": 0}
    stats = compare_margins(users, before, after)
    stats["tie_to_correct"] = int(((before == 0) & (after > 0)).sum())
    stats["correct_to_tie"] = int(((before > 0) & (after == 0)).sum())
    if stats["net_correct"] != stats["corrected"] - stats["new_errors"] + stats["tie_to_correct"] - stats["correct_to_tie"]:
        raise AssertionError("Pair flips do not account for the observed gain.")
    return stats


def pick_examples(cache, ranker, counts, first, second, masks, scores, margins):
    """Take the middle strict flip among supported rare-video pairs for each direction."""
    selected = masks["both_cold_both_authors_seen"]
    before, after = margins["E"], margins["F"]
    examples = {}
    for name, direction in (("corrected", 1), ("new_error", -1)):
        idx = np.flatnonzero(selected & (direction * before < 0) & (direction * after > 0))
        if not len(idx):
            examples[name] = None
            continue
        shifts = (after - before)[idx]
        pos = idx[np.argmin(np.abs(shifts - np.median(shifts)))]
        anchor = first[pos]
        candidates = []
        for j, row in enumerate((anchor, second[pos])):
            item = record(cache, row)
            item["video_train_exposures"] = int(counts[cache["video"][row]])
            item["creator_evidence"] = np.asarray(ranker.features.lookup(np.array([anchor]), np.array([row])))[0].tolist()
            item["scores"] = {arm: float(side[j][pos]) for arm, side in scores.items()}
            candidates.append(item)
        examples[name] = {"tab": int(cache["tab"][anchor]), "candidates_in_observed_order": candidates}
    return examples


def verify_archived_baseline(report, reference):
    for field, value in reference["pointwise"]["E"].items():
        np.testing.assert_allclose(report["pointwise"]["E"][field], value, rtol=0., atol=1e-10, err_msg=field)
    for name, previous in reference["pair_groups_D_to_E"].items():
        current = report["pair_groups_E_to_F"][name]
        if current["pairs"] != previous["pairs"] or current["before"] != previous["after"]:
            raise ValueError(f"Baseline pair group changed: {name}")


def evaluate(cache, ranker):
    first, second, val = (cache[k] for k in ("pair_first", "pair_second", "val_sample"))
    lag = cache["time_ms"][second] - cache["time_ms"][first]
    if not ((cache["user"][first] == cache["user"][second]).all() and
            (cache["tab"][first] == cache["tab"][second]).all() and
            (cache["video"][first] != cache["video"][second]).all() and
            (cache["label"][first] != cache["label"][second]).all() and
            ((lag > 0) & (lag <= 600_000)).all()):
        raise ValueError("Invalid paired validation data.")
    labels, users = cache["label"][val], cache["user"][val]
    pair_users = cache["user"][first]
    counts = np.bincount(cache["video"][cache["train"]], minlength=len(cache["video_embedding_id"]))
    cold_val, cold_a, cold_b = (counts[cache["video"][rows]] < 10 for rows in (val, first, second))
    known_val, known_a, known_b = (np.asarray(ranker.features.author_seen(a, b), dtype=bool)
                                     for a, b in ((val, val), (first, first), (first, second)))
    exposed = make_batch(cache, first, split_watch_feedback=True)["history_feedback_ids"].eq(3).any(dim=1).numpy()
    pair_masks = {
        "overall": np.ones(len(first), dtype=bool), "exposed_to_state_3": exposed, "without_state_3": ~exposed,
        "mixed": cache["pair_mixed"], "clear_recent": cache["pair_clear_recent"],
        "exclusive": cache["pair_exclusive"],
        "exactly_one_candidate_matches_state_3_tags": one_candidate_matches_partial_watch(cache, first, second),
        "both_cold": cold_a & cold_b,
        "both_cold_both_authors_seen": cold_a & cold_b & known_a & known_b,
        "both_cold_only_one_author_seen": cold_a & cold_b & (known_a ^ known_b),
        "both_cold_neither_author_seen": cold_a & cold_b & ~known_a & ~known_b,
    }
    val_masks = {
        "overall": np.ones(len(val), dtype=bool), "cold_video": cold_val, "frequent_video": ~cold_val,
        "cold_video_seen_author": cold_val & known_val, "cold_video_unseen_author": cold_val & ~known_val,
    }
    scores, val_scores = {}, {}
    for name, scorer in (("E", lambda a, b: score(ranker.base, cache, a, b)),
                         ("F", ranker.score),
                         ("context_only_refit", lambda a, b: ranker.score(a, b, context_only=True)),
                         ("F_hidden_creator", lambda a, b: ranker.score(a, b, hide_creator=True))):
        values = [np.asarray(scorer(a, b), dtype=float) for a, b in ((first, first), (first, second), (val, val))]
        for p, size in zip(values, (len(first), len(first), len(val))):
            if p.shape != (size,) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
                raise ValueError(f"Invalid {name} scores, expected {size} probabilities.")
        scores[name], val_scores[name] = values[:2], values[2]
    if ranker.creator_only:
        np.testing.assert_allclose(val_scores["F_hidden_creator"], val_scores["E"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(val_scores["F"][~known_val], val_scores["E"][~known_val], atol=1e-12, rtol=0)
        for actual, baseline, support in zip(scores["F"], scores["E"], (known_a, known_b)):
            np.testing.assert_allclose(actual[~support], baseline[~support], atol=1e-12, rtol=0)
    sign = 2 * cache["label"][first].astype(float) - 1
    margins = {arm: sign * (a - b) for arm, (a, b) in scores.items()}
    groups = {name: compare_pairs(pair_users, margins["E"], margins["F"], mask)
              for name, mask in pair_masks.items()}
    for name in ("both_cold_both_authors_seen", "exactly_one_candidate_matches_state_3_tags"):
        m = pair_masks[name]
        if m.any():
            groups[name]["user_contributions"] = user_contributions(pair_users[m], margins["E"][m], margins["F"][m])
    cohorts = pointwise_groups(users, labels, val_scores, val_masks)
    pointwise = cohorts.pop("overall")["by_arm"]
    gauc_delta = gauc_difference(users, labels, val_scores["E"], val_scores["F"])
    np.testing.assert_allclose(gauc_delta["delta"], pointwise["F"]["gauc"] - pointwise["E"]["gauc"], atol=1e-12)
    improved = {name: bool(pointwise["F"][name] > pointwise["E"][name]) for name in ("auc", "gauc")}
    improved["log_loss"] = bool(pointwise["F"]["log_loss"] < pointwise["E"]["log_loss"])
    improved["overall_pair_accuracy"] = bool(groups["overall"]["net_correct"] > 0)
    return {
        "seed": int(ranker.seed), "variant": "F2_creator_only" if ranker.creator_only else "F_creator_and_context",
        "validation_rows": len(val), "pointwise": pointwise,
        "gauc_F_minus_E": gauc_delta, "improved_vs_E": improved, "all_four_improved": all(improved.values()),
        "global_95pct_user_bootstrap_F_minus_E": global_intervals(users, labels, val_scores["E"], val_scores["F"]),
        "pointwise_by_cohort": cohorts, "pair_groups_E_to_F": groups,
        "creator_vs_context_only_refit": {
            "gauc_F_minus_control": gauc_difference(users, labels, val_scores["context_only_refit"], val_scores["F"]),
            "pair_groups_control_to_F": {
                name: compare_pairs(pair_users, margins["context_only_refit"], margins["F"], pair_masks[name])
                for name in ("overall", "both_cold", "both_cold_both_authors_seen")
            },
        },
        "frozen_creator_ablation": {
            "gauc_F_minus_hidden": gauc_difference(users, labels, val_scores["F_hidden_creator"], val_scores["F"]),
            "pair_groups_hidden_to_F": {
                name: compare_pairs(pair_users, margins["F_hidden_creator"], margins["F"], pair_masks[name])
                for name in ("overall", "both_cold", "both_cold_both_authors_seen")
            },
        },
        "examples_both_cold_both_authors_seen": pick_examples(cache, ranker, counts, first, second, pair_masks, scores, margins),
        "example_selection": "Per direction, pick the supported rare pair nearest the median strict margin reversal among such pairs.",
        "definitions": {
            "cold": "Video had fewer than 10 exposures in the fixed training set, giving it the shared video ID embedding.",
            "author_seen": "The creator-evidence lookup had author support at the anchor cutoff.",
            "gauc": "Exposure-weighted average of within-user AUC across users with both labels.",
            "pairs": "Both candidates scored from earlier exposure. Count as correct only if the long-view video scores strictly higher.",
            "uncertainty": "Percentile 95% intervals resample users in pairs 2000 times, conditional on these fitted models.",
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "1k_cache")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from creator_stca_1k import load_creator_ranker

    torch.set_num_threads(3)
    cache = load_cache(args.cache)
    ranker = load_creator_ranker(cache, args.checkpoint)
    report = evaluate(cache, ranker)
    reference = args.cache.parent / f"1k_stca_watch_split_{ranker.seed}" / "comparison.json"
    if reference.is_file():
        verify_archived_baseline(report, json.loads(reference.read_text(encoding="utf-8")))
    report["archived_E_metrics_verified"] = reference.is_file()
    output = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    args.output.write_text(output, encoding="utf-8")

