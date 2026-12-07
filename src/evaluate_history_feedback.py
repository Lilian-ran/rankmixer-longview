"""Compare two checkpoints with the same pre-exposure history for each video pair."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baseline_data import _prior_rows, load_data
from diagnose_pairs import _nearby_pairs
from rankmixer_model import RankMixer


def pair_positions(frame):
    """Map the original pair definition to tensor positions, including repeated video IDs."""
    positions = np.flatnonzero(~frame["is_train"].to_numpy())
    val = frame.iloc[positions]
    pairs = _nearby_pairs(val, np.zeros(len(val)))
    keys = ["user_id", "date", "tab", "time_ms"]
    unique = ~val.duplicated(keys, keep=False)
    lookup = pd.Series(positions[unique], index=pd.MultiIndex.from_frame(val.loc[unique, keys]))
    sides = []
    for side_time in ("prev_time_ms", "time_ms"):
        side = pairs[keys].assign(time_ms=pairs[side_time].astype("int64"))
        sides.append(lookup.loc[pd.MultiIndex.from_frame(side)].to_numpy(dtype=np.int64, copy=True))
    return sides


@torch.inference_mode()
def score_candidates(model, inputs, anchors, candidates, feedback, swap_feedback=False):
    """Only the candidate video ID and its static duration come from the candidate row."""
    scores = []
    for start in range(0, len(anchors), 1024):
        anchor = anchors[start:start + 1024]
        candidate = candidates[start:start + 1024]
        fields = {}
        for name, tensor in inputs.items():
            if name == "history_feedback_ids" and not feedback:
                continue
            positions = candidate if name in {"video_ids", "duration_features"} else anchor
            fields[name] = tensor[positions]
            if name == "history_feedback_ids" and swap_feedback:
                fields[name] = fields[name].flip(dims=(1,))
        scores.append(model(**fields).sigmoid().cpu().numpy())
    return np.concatenate(scores) if scores else np.array([], dtype=float)


def load_checkpoint(run, feedback, num_users, num_videos):
    checkpoint = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["num_users"] != num_users or config["num_videos"] != num_videos:
        raise ValueError(f"ID table sizes do not match {run}.")
    model = RankMixer(num_users, num_videos, width=config["width"], use_history_feedback=feedback)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()


def group_report(pairs):
    # A positive signed margin is a correct ordering, zero is a tie.
    before, after = np.sign(pairs["baseline_margin"]), np.sign(pairs["feedback_margin"])
    correct_delta = (after > 0).astype(int) - (before > 0).astype(int)
    clusters = correct_delta.groupby(pairs["user_id"]).agg(["sum", "size"])
    interval = None
    if len(clusters) >= 2:
        generator = np.random.default_rng(42)
        gains, sizes = clusters["sum"].to_numpy(), clusters["size"].to_numpy()
        replicas = []
        for _ in range(20):
            # Resample whole users and keep every pair from each selected user.
            draw = generator.integers(len(clusters), size=(100, len(clusters)))
            replicas.extend(gains[draw].sum(axis=1) / sizes[draw].sum(axis=1))
        interval = np.quantile(replicas, [.025, .975]).tolist()

    counts = {}
    for name, values in (("baseline", before), ("feedback", after)):
        counts[name] = {"correct": int((values > 0).sum()), "wrong": int((values < 0).sum()),
                        "ties": int((values == 0).sum())}
    return {
        "pairs": len(pairs), "users": len(clusters), **counts,
        "wrong_to_correct": int(((before < 0) & (after > 0)).sum()),
        "correct_to_wrong": int(((before > 0) & (after < 0)).sum()),
        "accuracy_change": float(correct_delta.mean()) if len(pairs) else None,
        "accuracy_change_95pct_user_bootstrap": interval,
    }


def describe_pair(pair, frame, inputs):
    first, second = int(pair["first"]), int(pair["second"])
    anchor = frame.iloc[first]
    user = int(anchor["user_id"])
    prior = frame.loc[(frame["user_id"] == user) & (frame["time_ms"] < anchor["time_ms"])]
    prior = prior.sort_values("time_ms", kind="stable").tail(2)
    ids = inputs["history_ids"][first].tolist()
    states = inputs["history_feedback_ids"][first].tolist()
    if [idx - 1 for idx in ids if idx] != prior["video_id"].tolist():
        raise ValueError("Example history differs from the encoded history.")
    state_names = ["unknown", "completed_no_long_view", "completed_long_view"]
    shared = []
    for (_, entry), state in zip(prior.iterrows(), states[2 - len(prior):]):
        shared.append({
            "video_id": int(entry["video_id"]), "time_ms": int(entry["time_ms"]),
            "state": state_names[state],
            "play_time_ms_if_available": int(entry["play_time_ms"]) if state else None,
        })
    candidates = []
    for name, row in (("first", first), ("second", second)):
        raw = frame.iloc[row]
        candidates.append({
            "video_id": int(raw["video_id"]), "time_ms": int(raw["time_ms"]),
            "duration_ms": int(raw["duration_ms"]) if pd.notna(raw["duration_ms"]) else None,
            "play_time_ms": int(raw["play_time_ms"]) if pd.notna(raw["play_time_ms"]) else None,
            "long_view": int(raw["long_view"]),
            "baseline_score": float(pair[f"baseline_{name}"]),
            "feedback_score": float(pair[f"feedback_{name}"]),
        })
    return {"user_id": user, "date": int(anchor["date"]), "tab": int(anchor["tab"]),
            "mixed_history": bool(pair["mixed_history"]), "shared_history": shared,
            "candidates_in_observed_order": candidates}


def evaluate(data_dir, baseline_run, feedback_run):
    frame, inputs, _, num_users, num_videos = load_data(data_dir, history_feedback=True)
    first, second = pair_positions(frame)
    anchor = frame.iloc[first]
    pairs = pd.DataFrame({"first": first, "second": second, "user_id": anchor["user_id"].to_numpy(),
                          "mixed_history": anchor["mixed_history"].to_numpy(dtype=bool)})
    sign = 2 * anchor["long_view"].to_numpy(dtype=int) - 1
    for name, run, feedback in (("baseline", baseline_run, False), ("feedback", feedback_run, True)):
        model = load_checkpoint(run, feedback, num_users, num_videos)
        a = score_candidates(model, inputs, first, first, feedback)
        b = score_candidates(model, inputs, first, second, feedback)
        pairs[f"{name}_first"], pairs[f"{name}_second"] = a, b
        pairs[f"{name}_margin"] = sign * (a.astype(float) - b.astype(float))
        if feedback:
            mask = pairs["mixed_history"].to_numpy()
            context = first[mask]
            sw_a = score_candidates(model, inputs, context, context, True, swap_feedback=True)
            sw_b = score_candidates(model, inputs, context, second[mask], True, swap_feedback=True)
            swapped = sign[mask] * (sw_a.astype(float) - sw_b.astype(float))

    mixed = pairs.loc[pairs["mixed_history"]]
    recency = None
    if not mixed.empty:
        selected = mixed["first"].to_numpy(dtype=np.int64)
        past = _prior_rows(frame)[selected]
        timestamps = frame["time_ms"].to_numpy()
        minutes = (timestamps[selected, None] - timestamps[past]) / 60000
        recency = {
            "both_histories_within_30_minutes": int((minutes[:, 0] <= 30).sum()),
            "latest_history_within_30_minutes": int((minutes[:, 1] <= 30).sum()),
            "median_minutes_since_latest_history": float(np.median(minutes[:, 1])),
            "median_minutes_since_older_history": float(np.median(minutes[:, 0])),
        }
    examples = {}
    categories = {
        "corrected": (mixed["baseline_margin"] < 0) & (mixed["feedback_margin"] > 0),
        "new_error": (mixed["baseline_margin"] > 0) & (mixed["feedback_margin"] < 0),
        "still_wrong": (mixed["baseline_margin"] < 0) & (mixed["feedback_margin"] < 0),
    }
    for kind, mask in categories.items():
        choices = mixed.loc[mask]
        if choices.empty:
            examples[kind] = None
            continue
        delta = choices["feedback_margin"] - choices["baseline_margin"]
        typical = choices.loc[(delta - delta.median()).abs().idxmin()]
        examples[kind] = describe_pair(typical, frame, inputs)
    return {
        "design": "Same original adjacent validation pairs. Both candidates use the earlier exposure's user, tab, history IDs and available feedback. The labels were observed at two different exposure times.",
        "accuracy_definition": "Long-view candidate scored strictly higher. Ties are counted separately. Change is feedback minus baseline in absolute rate units.",
        "bootstrap": "Paired cluster bootstrap by user, 2000 replicates, seed 42, pair-weighted accuracy change.",
        "overall": group_report(pairs), "mixed_history": group_report(mixed),
        "mixed_history_recency": recency,
        "other_history": group_report(pairs.loc[~pairs["mixed_history"]]),
        "example_rule": "In each mixed-history category, choose the pair closest to that category's median change in signed margin.",
        "mixed_history_examples": examples,
        "mixed_history_feedback_swap": {
            "design": "Freeze the feedback checkpoint and swap only the two known feedback-state IDs while retaining both historical video IDs and their order. Diagnostic perturbation on mixed-history pairs.",
            "pairs": len(mixed), "users": int(mixed["user_id"].nunique()),
            "original_correct": int((mixed["feedback_margin"] > 0).sum()),
            "swapped_correct": int((swapped > 0).sum()), "swapped_ties": int((swapped == 0).sum()),
            "original_correct_swapped_wrong": int(((mixed["feedback_margin"] > 0) & (swapped < 0)).sum()),
            "original_wrong_swapped_correct": int(((mixed["feedback_margin"] < 0) & (swapped > 0)).sum()),
            "median_absolute_margin_change": (
                float(np.median(np.abs(mixed["feedback_margin"] - swapped))) if len(mixed) else None
            ),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("baseline_run", type=Path)
    parser.add_argument("feedback_run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(evaluate(args.data_dir, args.baseline_run, args.feedback_run), indent=2, allow_nan=False))
