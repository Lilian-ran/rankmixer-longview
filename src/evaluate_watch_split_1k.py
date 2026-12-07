"""Compare history-feedback states or compare simple aggregation and STCA with split feedback."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from compare_history_methods import disable_matching
from evaluate_1k_comparison import compare_margins, grouped_auc, record, score, user_contributions
from train_1k_comparison import load_cache, load_model, make_batch
from train_baseline import metrics


@torch.inference_mode()
def predictions(model, cache, anchors, candidates, split, *, suppress):
    scores, suppressed, exposed = [], [], []
    for offset in range(0, len(anchors), 512):
        batch_slice = slice(offset, offset + 512)
        batch = make_batch(cache, anchors[batch_slice], candidates[batch_slice],
                           use_history_feedback=True, split_watch_feedback=split)
        states = batch["history_feedback_ids"]
        use_new = states.eq(3)
        scores.append(model(**batch).double().sigmoid().numpy())
        exposed.append(use_new.any(dim=1).numpy())
        if suppress:
            batch["history_feedback_ids"] = states.masked_fill(use_new, 1)
            suppressed.append(model(**batch).double().sigmoid().numpy())
    values = np.concatenate(scores)
    exposed = np.concatenate(exposed)
    fixed = np.concatenate(suppressed) if suppress else None
    if suppress:
        np.testing.assert_array_equal(values[~exposed], fixed[~exposed])
    if not np.isfinite(values).all() or (suppress and not np.isfinite(fixed).all()):
        raise ValueError("Non-finite model prediction")
    return values, fixed, exposed


def gauc_difference(users, labels, baseline, refined):
    parts = []
    for _, positions in pd.Series(np.arange(len(users))).groupby(users):
        idx = positions.to_numpy()
        y = labels[idx]
        if y.min() < y.max():
            delta = roc_auc_score(y, refined[idx]) - roc_auc_score(y, baseline[idx])
            parts.append((len(y), len(y) * delta))
    weights, weighted_delta = np.array(parts, dtype=float).T
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(20):
        ids = rng.integers(len(weights), size=(100, len(weights)))
        draws.extend(weighted_delta[ids].sum(axis=1) / weights[ids].sum(axis=1))
    return {"delta": float(weighted_delta.sum() / weights.sum()),
            "user_bootstrap_95pct": np.quantile(draws, [.025, .975]).tolist()}


def one_candidate_matches_partial_watch(cache, first, second):
    """Use only feedback visible at each pair's earlier exposure and nonpadding content tags."""
    batch = make_batch(cache, first, split_watch_feedback=True)
    partial = batch["history_feedback_ids"].eq(3).numpy()
    tags = cache["combo_tags"]
    history_tags = tags[batch["history_tag_codes"].numpy()]
    first_tags = tags[batch["candidate_tag_codes"].numpy()]
    second_tags = tags[cache["video_tag_combo"][cache["video"][second]]]
    selected = np.zeros(len(first), dtype=bool)
    for i in np.flatnonzero(partial.any(axis=1)):
        prior_tags = history_tags[i, partial[i]].ravel()
        nonpadding = prior_tags[prior_tags != 0]
        first_match = np.isin(first_tags[i], nonpadding).any()
        second_match = np.isin(second_tags[i], nonpadding).any()
        selected[i] = first_match != second_match
    return selected


def diagnostic_examples(cache, first, second, exposed, scores, before, after):
    result = {}
    for name, direction in (("corrected", 1), ("new_error", -1)):
        eligible = np.flatnonzero(exposed & (direction * before < 0) & (direction * after > 0))
        if not len(eligible):
            result[name] = None
            continue
        shifts = (after - before)[eligible]
        pos = eligible[np.argmin(np.abs(shifts - np.median(shifts)))]
        anchor = first[pos]
        states = make_batch(cache, [anchor], split_watch_feedback=True)["history_feedback_ids"][0].numpy()
        history = cache["history"][anchor][states == 3]
        candidates = []
        for j, row in enumerate([anchor, second[pos]]):
            candidate = record(cache, row)
            candidate["scores"] = {arm: float(side[j][pos]) for arm, side in scores.items()}
            candidates.append(candidate)
        result[name] = {"anchor_tab": int(cache["tab"][anchor]), "state_3_count": len(history),
                        "most_recent_state_3_example": record(cache, history[-1]),
                        "candidates": candidates}
    return result


def evaluate(cache, baseline_path, split_path, *, compare_stca=False):
    first, second, val = (cache[key] for key in ("pair_first", "pair_second", "val_sample"))
    labels = cache["label"][val]
    users = cache["user"][val]
    pair_users = cache["user"][first]
    lag = cache["time_ms"][second] - cache["time_ms"][first]
    if not ((pair_users == cache["user"][second]).all() and (cache["tab"][first] == cache["tab"][second]).all()
            and (cache["label"][first] != cache["label"][second]).all()
            and (lag > 0).all() and (lag <= 600_000).all()):
        raise ValueError("Pair endpoints must have opposite labels and share a user and page within ten minutes.")
    if compare_stca:
        before_arm, after_arm = "D", "E"
        after_method = "stca"
        frozen_arm = "E_uniform_attention"
    else:
        before_arm, after_arm = "B", "D"
        after_method = "tag_only"
        frozen_arm = "D_suppressed"
    scores, val_scores, configs = {}, {}, {}
    for arm, method, split, path in ((before_arm, "tag_only", compare_stca, baseline_path),
                                     (after_arm, after_method, True, split_path)):
        model, config = load_model(cache, path)
        if (model.history_method != method or model.feedback_scale is None or
                bool(config.get("split_watch_feedback", False)) != split):
            raise ValueError(f"Wrong model for arm {arm}")
        configs[arm] = config
        suppress = arm == after_arm and not compare_stca
        a, a_fixed, flag_first = predictions(model, cache, first, first, split, suppress=suppress)
        b, b_fixed, flag_second = predictions(model, cache, first, second, split, suppress=suppress)
        np.testing.assert_array_equal(flag_first, flag_second)
        scores[arm] = (a, b)
        vals, vals_fixed, flags = predictions(model, cache, val, val, split, suppress=suppress)
        val_scores[arm] = vals
        if arm == before_arm:
            pair_exposed, val_exposed = flag_first, flags
        else:
            if compare_stca:
                np.testing.assert_array_equal(pair_exposed, flag_first)
                np.testing.assert_array_equal(val_exposed, flags)
                disable_matching(model, "stca")
                a_fixed = score(model, cache, first, first)
                b_fixed = score(model, cache, first, second)
                vals_fixed = score(model, cache, val, val)
            scores[frozen_arm] = (a_fixed, b_fixed)
            val_scores[frozen_arm] = vals_fixed
            pair_exposed, val_exposed = flag_first, flags
    for key in ("seed", "manifest_sha256", "epochs", "batch_size", "optimizer", "learning_rate",
                "weight_decay", "width", "history_length", "num_users", "num_video_embeddings", "threads", "device"):
        if configs[before_arm][key] != configs[after_arm][key]:
            raise ValueError(f"Model configurations differ in {key}")

    sign = 2 * cache["label"][first].astype(float) - 1
    margins = {arm: (a - b) * sign for arm, (a, b) in scores.items()}
    pointwise = {arm: {**metrics(labels, pred), **grouped_auc(users, labels, pred)}
                 for arm, pred in val_scores.items()}
    coverage_gauc = {}
    for name, subset in (("exposed_to_state_3", val_exposed), ("without_state_3", ~val_exposed)):
        coverage_gauc[name] = {
            "exposures": int(subset.sum()),
            "by_arm": {arm: grouped_auc(users[subset], labels[subset], pred[subset])
                       for arm, pred in val_scores.items()},
        }
    delta = gauc_difference(users, labels, val_scores[before_arm], val_scores[after_arm])
    np.testing.assert_allclose(delta["delta"], pointwise[after_arm]["gauc"] - pointwise[before_arm]["gauc"],
                               atol=1e-12)
    masks = {"overall": np.ones(len(first), dtype=bool), "exposed_to_state_3": pair_exposed,
             "without_state_3": ~pair_exposed, "mixed": cache["pair_mixed"],
             "clear_recent": cache["pair_clear_recent"]}
    if compare_stca:
        match_group = "exactly_one_candidate_matches_state_3_tags"
        masks[match_group] = one_candidate_matches_partial_watch(cache, first, second)
        if (masks[match_group] & ~pair_exposed).any():
            raise ValueError("A category match was found without visible state 3.")
    comparison = {}
    for name, mask in masks.items():
        before, after = margins[before_arm][mask], margins[after_arm][mask]
        if len(before):
            stats = compare_margins(pair_users[mask], before, after)
            stats["tie_to_correct"] = int(((before == 0) & (after > 0)).sum())
            stats["correct_to_tie"] = int(((before > 0) & (after == 0)).sum())
            if compare_stca and name == match_group:
                stats["user_contributions"] = user_contributions(pair_users[mask], before, after)
            comparison[name] = stats
    report = {"seed": configs[before_arm]["seed"], "configs": configs, "pointwise": pointwise,
              "pointwise_gauc_by_exposure": coverage_gauc,
              f"gauc_{after_arm}_minus_{before_arm}": delta, "validation_rows": len(val),
              "validation_rows_with_state_3": int(val_exposed.sum()),
              f"pair_groups_{before_arm}_to_{after_arm}": comparison,
              "uncertainty": "Paired 95% percentile intervals resample users with replacement, 2000 draws conditional on the trained checkpoints.",
              "examples": diagnostic_examples(cache, first, second, pair_exposed, scores, margins[before_arm], margins[after_arm]),
              "example_selection": "Among exposed strict reversals in either direction, closest to the median change of signed long-view score margin."}
    if compare_stca:
        report["tag_match_group_definition"] = ("Exactly one candidate shares at least one nonpadding "
                                              "content tag with any state-3 video in the earlier snapshot. "
                                              "The cohort is selected without candidate outcomes or scores.")
        report["design"] = ("D and E both see the same completed history feedback, including state 3. "
                            "Each pair uses the earlier exposure snapshot for both candidates. E adds two "
                            "layers of candidate-to-history attention to the simple aggregation used by D.")
        report["frozen_E_uniform_attention"] = {
            "design": "Set attention query projections to zero in both trained E layers, so all visible events have equal weights. The residual branch and its value and output projections remain in place.",
            "gauc_E_minus_uniform": gauc_difference(users, labels, val_scores[frozen_arm], val_scores[after_arm]),
            "intact_to_uniform_pairs": {
                name: compare_margins(pair_users[mask], margins[after_arm][mask], margins[frozen_arm][mask])
                for name, mask in masks.items() if name in ("overall", "exposed_to_state_3") and mask.any()
            },
        }
    else:
        report["design"] = "Both candidate scores use the earlier exposure snapshot. In D_suppressed, only history code 3 is mapped to 1, with D weights fixed."
        report["frozen_D_to_suppressed_on_exposed_pairs"] = compare_margins(
            pair_users[pair_exposed], margins[after_arm][pair_exposed], margins[frozen_arm][pair_exposed])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--compare-stca", action="store_true",
                        help="Compare a split-feedback simple checkpoint (D) with split-feedback STCA (E).")
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "1k_cache")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    result = evaluate(load_cache(args.cache), args.baseline, args.split, compare_stca=args.compare_stca)
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
