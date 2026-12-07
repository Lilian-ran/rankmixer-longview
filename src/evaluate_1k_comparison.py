"""Compare trained 1K rankers on the same pre-exposure histories."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from compare_history_methods import disable_matching
from evaluate_history_feedback import group_report
from train_1k_comparison import load_cache, load_model, make_batch
from train_baseline import metrics


@torch.inference_mode()
def score(model, cache, anchors, candidates):
    model.eval()
    scores = []
    for i in range(0, len(anchors), 512):
        part = slice(i, i + 512)
        batch = make_batch(cache, anchors[part], candidates[part],
                           use_history_feedback=model.feedback_scale is not None,
                           split_watch_feedback=model.split_watch_feedback)
        logits = model(**batch)
        scores.append(logits.double().sigmoid().cpu().numpy())
    result = np.concatenate(scores)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite validation prediction.")
    return result


def compare_margins(users, before, after):
    pairs = pd.DataFrame({"user_id": users, "baseline_margin": before, "feedback_margin": after})
    result = group_report(pairs)
    return {
        "pairs": result["pairs"], "users": result["users"],
        "before": result["baseline"], "after": result["feedback"],
        "corrected": result["wrong_to_correct"], "new_errors": result["correct_to_wrong"],
        "net_correct": result["feedback"]["correct"] - result["baseline"]["correct"],
        "direction_reversals": int((before * after < 0).sum()),
        "accuracy_change": result["accuracy_change"],
        "accuracy_change_95pct_user_bootstrap": result["accuracy_change_95pct_user_bootstrap"],
    }


def grouped_auc(users, labels, scores):
    """Weight each evaluable user's AUC by their number of sampled exposures."""
    rows = pd.DataFrame({"user": users, "label": labels, "score": scores})
    ranks = rows.groupby("user")["score"].rank(method="average")
    rows["positive_rank"] = ranks * rows["label"]
    by_user = rows.groupby("user").agg(total=("label", "size"), positives=("label", "sum"),
                                        positive_rank=("positive_rank", "sum"))
    eligible = by_user.loc[(by_user.positives > 0) & (by_user.positives < by_user.total)]
    n_pos = eligible.positives.astype(float)
    n_neg = eligible.total - n_pos
    auc = (eligible.positive_rank - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return {"gauc": float(np.average(auc, weights=eligible.total)) if len(eligible) else None,
            "gauc_users": len(eligible), "gauc_exposures": int(eligible.total.sum())}


def user_contributions(users, before, after):
    delta = (after > 0).astype(int) - (before > 0).astype(int)
    grouped = pd.Series(delta).groupby(users).agg(["size", "sum"])
    largest = grouped["size"].idxmax()
    remaining = grouped.drop(largest)
    return {
        "user_count": int(len(grouped)),
        "users_net_positive": int((grouped["sum"] > 0).sum()),
        "users_net_negative": int((grouped["sum"] < 0).sum()),
        "users_net_zero": int((grouped["sum"] == 0).sum()),
        "equal_weight_per_user_accuracy_change": float((grouped["sum"] / grouped["size"]).mean()),
        "largest_by_pair_count": {"user_id": int(largest), "pairs": int(grouped.loc[largest, "size"]),
                                  "net_correct": int(grouped.loc[largest, "sum"])},
        "all_other_users": {"users": int(len(remaining)), "pairs": int(remaining["size"].sum()),
                            "net_correct": int(remaining["sum"].sum())},
    }


def archived_histories(cache, anchors):
    # Recreate the original cohort audit's cutoff in the user/time-sorted cache.
    time, users = cache["time_ms"], cache["user"]
    cutoff = anchors.astype(np.int64, copy=True)
    while True:
        prev = np.maximum(cutoff - 1, 0)
        tied = (cutoff > 0) & (users[prev] == users[anchors]) & (time[prev] == time[anchors])
        if not tied.any():
            break
        cutoff[tied] -= 1
    rows = cutoff[:, None] - np.arange(16, 0, -1)
    valid = (rows >= 0) & (users[rows.clip(min=0)] == users[anchors, None])
    return np.where(valid, rows, -1)


def history_cohorts(cache, first, second, history):
    valid = history >= 0
    rows = history.clip(min=0)
    elapsed = cache["time_ms"][first, None] - cache["time_ms"][rows]
    play = cache["play_ms"][rows]
    known = valid & (play >= 0) & (play < elapsed)
    label = cache["label"][rows]
    long = known & (label == 1)
    quick = known & (label == 0) & (play > 0) & (play < 5000)
    mixed = long[:, -2:].any(axis=1) & quick[:, -2:].any(axis=1)
    recent = rows[:, -2:]
    unique = valid[:, -2:].copy()
    for offset in (-1, 1):
        adjacent = (recent + offset).clip(0, len(cache["time_ms"]) - 1)
        other_at_same_time = ((adjacent != recent) & (cache["user"][adjacent] == cache["user"][recent])
                              & (cache["time_ms"][adjacent] == cache["time_ms"][recent]))
        unique &= ~other_at_same_time
    clear = mixed & unique.all(axis=1) & (elapsed[:, -2] <= 1_800_000)
    combo = cache["video_tag_combo"]
    tags = cache["combo_tags"]
    exclusive = np.zeros(len(first), dtype=bool)
    for i in np.flatnonzero(mixed):
        hist_video = cache["video"][rows[i]]
        videos = cache["video"][[first[i], second[i]]]
        if np.isin(videos, hist_video[valid[i]]).any():
            continue
        long_tags = np.unique(tags[combo[hist_video[long[i]]]])
        quick_tags = np.unique(tags[combo[hist_video[quick[i]]]])
        cand = tags[combo[videos]]
        has_long = (np.isin(cand, long_tags) & (cand != 0)).any(axis=1)
        has_quick = (np.isin(cand, quick_tags) & (cand != 0)).any(axis=1)
        exclusive[i] = ((has_long ^ has_quick).all() and has_long.sum() == 1)
    return {"mixed": mixed, "clear_recent_primary": clear, "exclusive_exploratory": exclusive}


def record(cache, row):
    play = cache["play_ms"][row]
    return {
        "user_id": int(cache["user"][row]), "video_id": int(cache["video"][row]) - 1,
        "timestamp_ms": int(cache["time_ms"][row]), "long_view": int(cache["label"][row]),
        "play_ms": int(play) if np.isfinite(play) and play >= 0 else None,
    }


def examples(cache, first, second, primary, original, scores, before, after):
    results = {}
    for name, sign in (("corrected", 1), ("new_error", -1)):
        options = np.flatnonzero(primary & (sign * before < 0) & (sign * after > 0))
        if not len(options):
            results[name] = None
            continue
        changes = (after - before)[options]
        i = options[np.argmin(np.abs(changes - np.median(changes)))]
        anchor = first[i]
        used = cache["history"][anchor]
        candidates = []
        for side, row in enumerate([anchor, second[i]]):
            value = record(cache, row)
            value["scores"] = {k: float(v[side][i]) for k, v in scores.items()}
            candidates.append(value)
        two = original[i, -2:]
        results[name] = {
            "tab": int(cache["tab"][anchor]),
            "two_prior_records": [record(cache, row) for row in two],
            "both_prior_records_visible_to_model": bool(np.isin(two, used).all()),
            "actual_visible_history_count": int((used >= 0).sum()),
            "candidates_in_observed_order": candidates,
        }
    return results


def evaluate(cache, simple_checkpoint, stca_checkpoint, no_feedback_checkpoint=None):
    first, second = cache["pair_first"], cache["pair_second"]
    users = cache["user"][first]
    labels = cache["label"]
    if not ((labels[first] != labels[second]).all() and (users == cache["user"][second]).all()
            and (cache["time_ms"][first] < cache["time_ms"][second]).all()
            and (cache["tab"][first] == cache["tab"][second]).all()):
        raise ValueError("Candidate endpoints do not form same-user/scene opposite-label pairs.")
    masks = {"overall": np.ones(len(first), dtype=bool), "mixed": cache["pair_mixed"],
             "clear_recent_primary": cache["pair_clear_recent"], "exclusive_exploratory": cache["pair_exclusive"]}
    archive = archived_histories(cache, first)
    actual = cache["history"][first]
    original_masks = history_cohorts(cache, first, second, archive)
    visible_masks = history_cohorts(cache, first, second, actual)
    for key, mask in original_masks.items():
        np.testing.assert_array_equal(mask, masks[key], err_msg=key)
    changed = (archive != actual).any(axis=1)
    history_checks = {}
    for key, mask in masks.items():
        history_checks[key] = {"pairs_with_any_history_omitted": int((mask & changed).sum())}
        if key in visible_masks:
            history_checks[key]["cohort_pairs_still_meeting_rule_in_model_input"] = int((mask & visible_masks[key]).sum())
            history_checks[key]["pairs_newly_meeting_rule_in_model_input"] = int((~mask & visible_masks[key]).sum())

    scores, configs, pointwise = {}, {}, {}
    sample = cache["val_sample"]
    arms = [("simple", "tag_only", simple_checkpoint), ("stca", "stca", stca_checkpoint)]
    if no_feedback_checkpoint is not None:
        arms.insert(0, ("no_feedback", "tag_only", no_feedback_checkpoint))
    for name, method, checkpoint in arms:
        model, config = load_model(cache, checkpoint)
        uses_feedback = model.feedback_scale is not None
        if (model.history_method != method or model.history_length != 16 or model.split_watch_feedback
                or uses_feedback != (name != "no_feedback")):
            raise ValueError(f"Unexpected model configuration in {checkpoint}")
        configs[name] = config
        scores[name] = (score(model, cache, first, first), score(model, cache, first, second))
        sample_scores = score(model, cache, sample, sample)
        pointwise[name] = metrics(labels[sample], sample_scores)
        if no_feedback_checkpoint is not None:
            pointwise[name].update(grouped_auc(cache["user"][sample], labels[sample], sample_scores))
        if name == "stca":
            disable_matching(model, "stca")
            scores["stca_uniform_attention"] = (score(model, cache, first, first), score(model, cache, first, second))
    for key in ("seed", "epochs", "batch_size", "optimizer", "learning_rate", "weight_decay", "width",
                "manifest_sha256", "history_length", "num_users", "num_video_embeddings", "device", "threads"):
        if any(c[key] != configs["simple"][key] for c in configs.values()):
            raise ValueError(f"Checkpoint configurations differ in {key}.")
    direction = 2 * labels[first].astype(float) - 1
    margins = {key: direction * (a - b) for key, (a, b) in scores.items()}
    groups = {key: compare_margins(users[m], margins["simple"][m], margins["stca"][m]) for key, m in masks.items()}
    m = masks["clear_recent_primary"]
    groups["clear_recent_primary"]["user_contributions"] = user_contributions(users[m], margins["simple"][m], margins["stca"][m])
    uniform = compare_margins(users[m], margins["stca"][m], margins["stca_uniform_attention"][m])
    report = {
        "seed": int(configs["simple"]["seed"]), "configs": configs,
        "design": "Both candidates scored with the earlier record's user, scene and model-visible history.",
        "pointwise_sample_count": int(len(sample)), "pointwise_validation": pointwise,
        "comparison": "before = simple, after = STCA; strict positive signed long-view probability margin is correct.",
        "groups": groups, "boundary_omission_diagnostics": history_checks,
        "mechanism": {"comparison": "before = trained STCA, after = same weights with both attention layers uniform.",
                      "clear_recent_primary": uniform},
        "primary_examples": examples(cache, first, second, m, archive, scores, margins["simple"], margins["stca"]),
        "example_rule": "Within each strict reversal direction choose the margin change nearest that direction's median.",
        "uncertainty": "Within each group resample users, keeping all their pairs together, 2000 times with seed 42. Accuracy changes are fractions; intervals are conditional on these checkpoints.",
    }
    if no_feedback_checkpoint is not None:
        report["gauc_definition"] = ("Average per-user AUC, weighted by the user's number of sampled "
                                     "exposures; skip users without both long and non-long feedback.")
        comparisons = {}
        for before, after in (("no_feedback", "simple"), ("simple", "stca"), ("no_feedback", "stca")):
            contrast = {}
            for name, subset in masks.items():
                a, b = margins[before][subset], margins[after][subset]
                stats = (groups[name].copy() if (before, after) == ("simple", "stca")
                         else compare_margins(users[subset], a, b))
                stats["ties_to_correct"] = int(((a == 0) & (b > 0)).sum())
                stats["correct_to_ties"] = int(((a > 0) & (b == 0)).sum())
                stats["ties_to_wrong"] = int(((a == 0) & (b < 0)).sum())
                stats["wrong_to_ties"] = int(((a < 0) & (b == 0)).sum())
                if name == "clear_recent_primary" and "user_contributions" not in stats:
                    stats["user_contributions"] = user_contributions(users[subset], a, b)
                contrast[name] = stats
            comparisons[f"{before}_to_{after}"] = contrast
        report["comparisons"] = comparisons
        report["input_contrast"] = {
            "no_feedback": "Simple aggregation of earlier videos with IDs, tags and time groups; no prior outcomes.",
            "simple": "Identical aggregation, with completed long/non-long and unknown prior outcomes.",
            "stca": "Simple aggregation with the same feedback and added candidate-specific attention.",
        }
        report["primary_feedback_examples"] = examples(cache, first, second, m, archive, scores,
                                                       margins["no_feedback"], margins["simple"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simple_checkpoint", type=Path)
    parser.add_argument("stca_checkpoint", type=Path)
    parser.add_argument("--no-feedback-checkpoint", type=Path,
                        help="Add a simple ranker trained without prior long-view feedback.")
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "1k_cache")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = evaluate(load_cache(args.cache), args.simple_checkpoint, args.stca_checkpoint,
                      args.no_feedback_checkpoint)
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output is None:
        print(encoded)
    else:
        args.output.write_text(encoded + "\n", encoding="utf-8")
