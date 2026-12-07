"""Evaluate two history lengths and two aggregation methods on identical exposures."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baseline_data import load_data
from evaluate_history_feedback import pair_positions, score_candidates
from rankmixer_model import RankMixer
from train_baseline import metrics


def history_inputs(inputs, length, mask_older=False):
    fields = inputs.copy()
    for name in ("history_ids", "history_feedback_ids"):
        history = inputs[name][:, -length:]
        if mask_older:
            history = history.clone()
            history[:, :-2] = 0
        fields[name] = history
    return fields


def pair_scores(model, inputs, first, second):
    a = score_candidates(model, inputs, first, first, feedback=True)
    b = score_candidates(model, inputs, first, second, feedback=True)
    return a, b


def summarize(pairs):
    """Paired accuracy changes, including a user-clustered interaction contrast."""
    base = ["tag_only_h2", "stca_h2", "tag_only_h16", "stca_h16"]
    methods = base + ["tag_only_h16_masked", "stca_h16_masked"]
    counts = {}
    for method in methods:
        margin = pairs[method]
        counts[method] = {"correct": int((margin > 0).sum()), "wrong": int((margin < 0).sum()),
                          "ties": int((margin == 0).sum())}

    contrasts = {
        "length_in_tag_only": ("tag_only_h2", "tag_only_h16"),
        "length_in_stca": ("stca_h2", "stca_h16"),
        "stca_at_2": ("tag_only_h2", "stca_h2"),
        "stca_at_16": ("tag_only_h16", "stca_h16"),
        "show_older_to_frozen_tag_only": ("tag_only_h16_masked", "tag_only_h16"),
        "show_older_to_frozen_stca": ("stca_h16_masked", "stca_h16"),
    }
    delta = pd.DataFrame(index=pairs.index)
    effects = {}
    for name, (old, new) in contrasts.items():
        before, after = pairs[old], pairs[new]
        delta[name] = (after > 0).astype(int) - (before > 0).astype(int)
        effects[name] = {
            "corrected": int(((before < 0) & (after > 0)).sum()),
            "new_errors": int(((before > 0) & (after < 0)).sum()),
        }
    interaction = "extra_length_gain_for_stca"
    delta[interaction] = delta["length_in_stca"] - delta["length_in_tag_only"]
    effects[interaction] = {}
    grouped = delta.groupby(pairs["user_id"], sort=False)
    sums = grouped.sum().to_numpy()
    sizes = grouped.size().to_numpy()
    intervals = {}
    if len(sizes) > 1:
        rng = np.random.default_rng(42)
        replicates = []
        for _ in range(20):
            draw = rng.integers(len(sizes), size=(100, len(sizes)))
            replicates.append(sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)[:, None])
        limits = np.quantile(np.concatenate(replicates), [.025, .975], axis=0)
        intervals = dict(zip(delta.columns, limits.T.tolist()))
    for name, effect in effects.items():
        effect.update({
            "net_correct": int(delta[name].sum()),
            "accuracy_change": float(delta[name].mean()) if len(delta) else None,
            "accuracy_change_95pct_user_bootstrap": intervals.get(name),
        })
    return {"pairs": len(pairs), "users": len(sizes), "counts": counts, "effects": effects}


def compare(data_dir, runs, seed):
    frame, inputs, _, num_users, num_videos = load_data(data_dir, history_feedback=True, history_length=16)
    first, second = pair_positions(frame)
    # Keep only pair endpoints in memory for counterfactual scoring/masking.
    endpoints, local = np.unique(np.r_[first, second], return_inverse=True)
    local_first, local_second = np.split(local, [len(first)])
    input_rows = {name: tensor[endpoints] for name, tensor in inputs.items()}
    del inputs
    anchor = frame.iloc[first]
    pairs = anchor[["user_id", "date", "mixed_history"]].reset_index(drop=True).copy()
    observed = input_rows["history_ids"][local_first].ne(0).sum(dim=1).numpy()
    pairs["observed_histories"] = observed
    sign = 2 * anchor["long_view"].to_numpy(dtype=int) - 1
    identity = ["time_ms", "user_id", "video_id", "long_view"]
    validation = frame.loc[~frame["is_train"], identity].reset_index(drop=True)
    val_pos = np.flatnonzero(~frame["is_train"].to_numpy())
    pointwise, scores = {}, {}
    shared_table = None
    for length in (2, 16):
        fields = history_inputs(input_rows, length)
        for method in ("tag_only", "stca"):
            key = f"{method}_h{length}"
            run = runs / (f"{method}_{seed}" if length == 2 else f"{key}_{seed}")
            checkpoint = torch.load(run / "model.pt", weights_only=True, map_location="cpu")
            config, state = checkpoint["config"], checkpoint["model"]
            if (config.get("history_length", 2) != length or config["history_method"] != method or
                    config["seed"] != seed or not config["use_history_feedback"] or
                    (config["num_users"], config["num_videos"]) != (num_users, num_videos)):
                raise ValueError(f"Unexpected checkpoint configuration at {run}")
            table = state["tag_table"]
            if shared_table is not None and not torch.equal(table, shared_table):
                raise ValueError("Models have different category tables.")
            shared_table = table
            model = RankMixer(num_users, num_videos, width=config["width"], history_length=length,
                              history_method=method, use_history_feedback=True, tag_table=table)
            model.load_state_dict(state, strict=True)
            model.eval()
            a, b = pair_scores(model, fields, local_first, local_second)
            scores[key] = (a, b)
            pairs[key] = sign * (a.astype(float) - b.astype(float))
            saved = pd.read_parquet(run / "validation.parquet", columns=identity + ["score"])
            if not saved[identity].equals(validation):
                raise ValueError(f"Validation row identities have changed in {run}")
            np.testing.assert_allclose(a, saved.score.to_numpy()[np.searchsorted(val_pos, first)], atol=1e-6, rtol=1e-5)
            pointwise[key] = metrics(saved.long_view, saved.score)
            pointwise[key]["parameters"] = sum(param.numel() for param in model.parameters())
            if length == 16:
                masked = history_inputs(input_rows, length, mask_older=True)
                mask_a, mask_b = pair_scores(model, masked, local_first, local_second)
                pairs[f"{key}_masked"] = sign * (mask_a.astype(float) - mask_b.astype(float))
                no_older = observed <= 2
                np.testing.assert_allclose(mask_a[no_older], a[no_older], atol=1e-6, rtol=1e-5)
                np.testing.assert_allclose(mask_b[no_older], b[no_older], atol=1e-6, rtol=1e-5)
    mixed = pairs.loc[pairs.mixed_history]
    flips = {}
    for name, direction in [("corrected", 1), ("new_error", -1)]:
        candidates = mixed.loc[(direction * mixed.stca_h2 < 0) & (direction * mixed.stca_h16 > 0)]
        if candidates.empty:
            flips[name] = None
            continue
        change = candidates.stca_h16 - candidates.stca_h2
        idx = (change - change.median()).abs().idxmin()
        items = []
        for side, position in enumerate((first[idx], second[idx])):
            item = frame.iloc[position]
            items.append({"video_id": int(item.video_id), "time_ms": int(item.time_ms),
                          "long_view": int(item.long_view), "play_time_ms": int(item.play_time_ms),
                          "scores": {k: float(v[side][idx]) for k, v in scores.items()}})
        flips[name] = {"user_id": int(pairs.loc[idx, "user_id"]), "date": int(pairs.loc[idx, "date"]),
                       "observed_history_count_capped_at_16": int(observed[idx]), "candidates": items}
    return {
        "seed": seed, "pointwise_validation": pointwise,
        "design": "Both candidates are scored at the earlier exposure. Group membership is fixed from the last two histories.",
        "effect_units": "Accuracy changes are differences in fractions. Strictly higher long-view score counts as correct, ties are separate.",
        "interaction": "(STCA16 - STCA2) - (simple16 - simple2), computed on per-pair correctness.",
        "uncertainty": "Paired cluster bootstrap, 2000 user-level resamples per group, seed 42. Intervals describe validation sampling conditional on trained checkpoints.",
        "overall": summarize(pairs), "mixed_history": summarize(mixed),
        "mixed_with_full_16": summarize(mixed.loc[mixed.observed_histories == 16]),
        "mixed_examples": flips,
        "example_rule": "In each direction, choose the mixed-history STCA length flip closest to its median signed-margin change.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=Path, default=Path(__file__).resolve().parents[1] / "runs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = json.dumps(compare(args.data_dir, args.runs, args.seed), indent=2, ensure_ascii=False, allow_nan=False)
    if args.output is None:
        print(result)
    else:
        args.output.write_text(result + "\n", encoding="utf-8")
