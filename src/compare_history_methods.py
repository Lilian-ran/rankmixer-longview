"""Evaluate candidate-to-history methods on identical candidate pairs and histories."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score

from baseline_data import load_data
from evaluate_history_feedback import describe_pair, group_report, pair_positions, score_candidates
from rankmixer_model import RankMixer


METHODS = ("history_feedback", "tag_only", "overlap", "stca")


def tag_groups(table, history_ids, first_ids, second_ids, mixed):
    """Match candidate tags against each ordered history slot, ignoring padding tag 0."""
    history = table[history_ids]
    hits = []
    eligible = mixed.copy() & (history != 0).any(axis=2).all(axis=1)
    for ids in (first_ids, second_ids):
        tags = table[ids]
        equal = tags[:, None, :, None] == history[:, :, None, :]
        matches = (equal & (tags[:, None, :, None] != 0)).any(axis=(2, 3))
        hits.append(matches)
        eligible &= (tags != 0).any(axis=1) & (ids[:, None] != history_ids).all(axis=1)
    a, b = hits
    different = eligible & (a != b).any(axis=1)
    opposite = different & (a.sum(axis=1) == 1) & (b.sum(axis=1) == 1)
    return different, opposite


def summarize(group):
    methods = {}
    for name in METHODS:
        margin = group[f"{name}_margin"]
        methods[name] = {"correct": int((margin > 0).sum()), "wrong": int((margin < 0).sum()),
                         "ties": int((margin == 0).sum())}
    # group_report uses "baseline" for the first method and "feedback" for the second.
    head_to_head = group_report(group.rename(columns={"overlap_margin": "baseline_margin",
                                                      "stca_margin": "feedback_margin"}))
    return {
        "pairs": len(group), "users": int(group["user_id"].nunique()), "methods": methods,
        "overlap_wrong_stca_correct": head_to_head["wrong_to_correct"],
        "overlap_correct_stca_wrong": head_to_head["correct_to_wrong"],
        "accuracy_change_stca_minus_overlap": head_to_head["accuracy_change"],
        "accuracy_change_95pct_user_bootstrap": head_to_head["accuracy_change_95pct_user_bootstrap"],
    }


@torch.no_grad()
def disable_matching(model, method):
    """Change only how the frozen model uses a category match or an attention query."""
    if method == "overlap":
        model.overlap_effect.zero_()
    elif method == "stca":
        for attention in model.stca.attention:
            # PyTorch stores Q, K, V in consecutive row blocks. Zero Q gives
            # equally weighted unmasked history events in every head.
            width = attention.embed_dim
            attention.in_proj_weight[:width].zero_()
            attention.in_proj_bias[:width].zero_()
    else:
        raise ValueError(f"No matching perturbation defined for {method}.")


def compare_frozen(model, name, inputs, first, second, label_sign, full_margin, mixed_mask):
    disable_matching(model, name)
    a = score_candidates(model, inputs, first, first, feedback=True)
    b = score_candidates(model, inputs, first, second, feedback=True)
    perturbed = label_sign * (a.astype(float) - b.astype(float))
    report = {}
    for group, mask in (("overall", np.ones(len(first), dtype=bool)), ("mixed_history", mixed_mask)):
        before, after = full_margin[mask], perturbed[mask]
        report[group] = {
            "pairs": len(before), "intact_correct": int((before > 0).sum()),
            "perturbed_correct": int((after > 0).sum()), "perturbed_ties": int((after == 0).sum()),
            "order_reversed": int((before * after < 0).sum()),
            "intact_correct_perturbed_wrong": int(((before > 0) & (after < 0)).sum()),
            "intact_wrong_perturbed_correct": int(((before < 0) & (after > 0)).sum()),
            "median_absolute_margin_change": float(np.median(abs(before - after))) if len(before) else None,
        }
    return report


def describe_disagreement(choices, frame, inputs, table):
    if choices.empty:
        return None
    shift = choices["stca_margin"] - choices["overlap_margin"]
    row = choices.loc[(shift - shift.median()).abs().idxmin()].copy()
    for side in ("first", "second"):
        row[f"baseline_{side}"] = row[f"overlap_{side}"]
        row[f"feedback_{side}"] = row[f"stca_{side}"]
    example = describe_pair(row, frame, inputs)
    histories = example["shared_history"]
    for entry in histories:
        values = table[entry["video_id"] + 1]
        entry["encoded_tags"] = values[values > 0].tolist()
    for side, entry in zip(("first", "second"), example["candidates_in_observed_order"]):
        entry.pop("baseline_score")
        entry.pop("feedback_score")
        entry["scores"] = {key: float(row[f"{key}_{side}"]) for key in METHODS}
        values = table[entry["video_id"] + 1]
        tags = set(values[values > 0].tolist())
        entry["encoded_tags"] = sorted(tags)
        entry["matches_history_in_order"] = [bool(tags.intersection(h["encoded_tags"])) for h in histories]
    return example


def compare(data_dir, runs, seed):
    frame, inputs, _, num_users, num_videos = load_data(data_dir, history_feedback=True)
    first, second = pair_positions(frame)
    anchor = frame.iloc[first]
    pairs = pd.DataFrame({"first": first, "second": second, "user_id": anchor["user_id"].to_numpy(),
                          "mixed_history": anchor["mixed_history"].to_numpy()})
    sign = 2 * anchor["long_view"].to_numpy(dtype=int) - 1
    val = frame.loc[~frame["is_train"]].reset_index(drop=True)
    val_positions = np.flatnonzero(~frame["is_train"].to_numpy())
    pointwise = {}
    frozen = {}
    tag_table = None
    for name in METHODS:
        run = runs / f"{name}_{seed}"
        checkpoint = torch.load(run / "model.pt", weights_only=True, map_location="cpu")
        config = checkpoint["config"]
        expected = "original" if name == "history_feedback" else name
        method = config.get("history_method", "original")
        if (method != expected or config["seed"] != seed or not config["use_history_feedback"]
                or (num_users, num_videos) != (config["num_users"], config["num_videos"])):
            raise ValueError(f"Unexpected checkpoint configuration in {run}.")
        state = checkpoint["model"]
        table = state.get("tag_table")
        if table is not None:
            if tag_table is not None and not torch.equal(table, tag_table):
                raise ValueError("Checkpoints contain different category tables.")
            tag_table = table
        model = RankMixer(num_users, num_videos, width=config["width"], use_history_feedback=True,
                          history_method=method, tag_table=table)
        model.load_state_dict(state, strict=True)
        model.eval()
        a = score_candidates(model, inputs, first, first, feedback=True)
        b = score_candidates(model, inputs, first, second, feedback=True)
        pairs[f"{name}_first"], pairs[f"{name}_second"] = a, b
        pairs[f"{name}_margin"] = sign * (a.astype(float) - b.astype(float))
        columns = ["time_ms", "user_id", "video_id", "long_view"]
        stored = pd.read_parquet(run / "validation.parquet", columns=columns + ["score"])
        if not val[columns].equals(stored[columns]):
            raise ValueError(f"Validation row identities differ for {run}.")
        labels, scores = stored["long_view"], stored["score"]
        np.testing.assert_allclose(a, scores.iloc[np.searchsorted(val_positions, first)], rtol=1e-5, atol=1e-6)
        pointwise[name] = {
            "auc": float(roc_auc_score(labels, scores)), "log_loss": float(log_loss(labels, scores)),
            "model_parameters": sum(param.numel() for param in model.parameters()),
        }
        if name in ("overlap", "stca"):
            frozen[name] = compare_frozen(model, name, inputs, first, second, sign,
                                          pairs[f"{name}_margin"].to_numpy(),
                                          pairs["mixed_history"].to_numpy())

    table = tag_table.numpy()
    mixed = pairs["mixed_history"].to_numpy()
    different, opposite = tag_groups(table, inputs["history_ids"][first].numpy(),
                                     inputs["video_ids"][first].numpy(), inputs["video_ids"][second].numpy(), mixed)
    examples = {}
    target = pairs.loc[different]
    for winner, loser in [("stca", "overlap"), ("overlap", "stca")]:
        wins = target.loc[(target[f"{winner}_margin"] > 0) & (target[f"{loser}_margin"] < 0)]
        examples[f"{winner}_correct_{loser}_wrong"] = describe_disagreement(wins, frame, inputs, table)
    return {
        "seed": seed, "pointwise_validation": pointwise,
        "pair_definition": "Two distinct adjacent videos with opposite observed outcomes. Both scored with the earlier exposure's user, context and completed feedback.",
        "mixed_definition": "One previously long-viewed video and one completed non-long video with a positive play time below five seconds.",
        "tag_groups_definition": "Within mixed history, require observed tags for all four videos and exclude either candidate repeating a history video. Different means the candidates' two slot-match vectors differ. Opposite means each candidate matches just one distinct slot.",
        "overall": summarize(pairs), "mixed_history": summarize(pairs.loc[mixed]),
        "different_tag_matches": summarize(target), "opposite_exclusive_matches": summarize(pairs.loc[opposite]),
        "frozen_perturbation_definition": "With no retraining, zero only the explicit overlap contribution, or zero only the query projections in both STCA layers so attention is uniform over valid slots. Keys, values, final candidate path, embeddings and all other weights are retained.",
        "frozen_perturbations": frozen,
        "example_selection": "For each winning method in different_tag_matches, choose its disagreement nearest to the median signed margin shift in that direction.",
        "examples": examples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--runs", type=Path, default=Path(__file__).resolve().parents[1] / "runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = json.dumps(compare(args.data_dir, args.runs, args.seed), ensure_ascii=False, indent=2, allow_nan=False)
    if args.output is None:
        print(result)
    else:
        args.output.write_text(result + "\n", encoding="utf-8")
