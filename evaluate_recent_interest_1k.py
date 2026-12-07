"""Matched A/B/C evaluation for elapsed time and recent feedback in STCA."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit

from confirm_creator_stca_1k import later_ranker, make_window
from creator_stca_1k import load_creator_ranker, logits
from evaluate_1k_comparison import record
from evaluate_watch_split_1k import gauc_difference
from personal_creator_metrics_1k import score_metrics
from personal_creator_stca_1k import PersonalCreatorHistory, PersonalCreatorRanker, save_json
from train_1k_comparison import load_cache, load_model, make_batch

ROOT = Path("runs")
OUT = ROOT / "1k_recent_interest"


def recent_pair_contributions(users, labels, recent, before, after):
    """Partition the unseen GAUC change, retaining the original user and pair weights."""
    frame = pd.DataFrame(dict(user=users, y=labels, recent=recent, before=before, after=after))
    group = frame.groupby("user")
    n = group.y.size()
    positive = group.y.sum()
    pairs = positive * (n - positive)
    weight = n.div(pairs.where(pairs > 0)) / n[pairs > 0].sum()

    def contribution(part):
        by_user = part.groupby("user")
        rank_delta = by_user.after.rank() - by_user.before.rank()
        changed_pairs = (rank_delta * part.y).groupby(part.user).sum()
        return float((weight * changed_pairs).sum())

    total = contribution(frame)
    both = contribution(frame[frame.recent])
    neither = contribution(frame[~frame.recent])
    return {"both_recent": both, "neither_recent": neither,
            "one_recent": total - both - neither, "total": total}


def matched_pairs(cache, rows, unseen):
    user, page, video, ts, y = (cache[k][rows] for k in ("user", "tab", "video", "time_ms", "label"))
    combo = cache["video_tag_combo"][video]
    duration = cache["video_duration"][video]
    positions = np.flatnonzero(unseen & np.isfinite(duration) & (duration > 0)
                               & (cache["combo_tags"][combo] != 0).any(1))
    order = positions[np.lexsort((rows[positions], ts[positions], combo[positions],
                                  page[positions], user[positions]))]
    a, b = order[:-1], order[1:]
    keep = ((user[a] == user[b]) & (page[a] == page[b]) & (combo[a] == combo[b])
            & (video[a] != video[b]) & (ts[a] < ts[b]) & (y[a] != y[b])
            & (abs(duration[a] - duration[b]) <= 0.1 * np.minimum(duration[a], duration[b])))
    a, b = a[keep], b[keep]
    return np.where(y[a] == 1, a, b), np.where(y[a] == 0, a, b)


def prepare():
    original = load_cache(ROOT / "1k_cache")
    frequency = np.bincount(original["video"][original["train"]], minlength=len(original["video_embedding_id"]))
    for name in ("validation", "later"):
        if name == "later":
            cache, rows, _, _, _ = make_window(original, Path("data/kuairand-1k/KuaiRand-1K/data"))
        else:
            cache, rows = original, original["val_sample"]
        count = frequency[cache["video"][rows]]
        pos, neg = matched_pairs(cache, rows, count == 0)
        recent = []
        for batch in np.array_split(rows, 100):
            fields = make_batch(cache, batch, split_watch_feedback=True)
            elapsed = fields["anchor_time_ms"][:, None] - fields["history_time_ms"]
            recent.extend(((elapsed > 0) & (elapsed <= 1_800_000) & (fields["history_feedback_ids"] != 0)).any(1).numpy())
        for seed in (42, 2026):
            path = ROOT / f"1k_creator_only_stca_{seed}/model.json"
            base = later_ranker(original, cache, path) if name == "later" else load_creator_ranker(original, path)
            if seed == 42:
                historical = load_creator_ranker(original, path).features if name == "later" else base.features
                history = PersonalCreatorHistory(original, cache, historical, later_evidence=base.features)
                personal = history.lookup(rows)
            coef = json.loads((ROOT / f"1k_personal_stca_{seed}/model.json").read_text())["coefficient"]
            _, parent = PersonalCreatorRanker(base, history, coef).compare(rows, personal=personal)
            raw = logits(base.base, cache, rows)
            archived = json.loads((ROOT / f"1k_personal_stca_{seed}/{name}.json").read_text())
            rare = count < 10
            result = score_metrics(cache["user"][rows[rare]], cache["label"][rows[rare]], parent[rare])
            np.testing.assert_allclose(result["gauc"], archived["cohorts"]["cold"]["new"]["gauc"], atol=2e-8, rtol=0)
            # The two approved corrections are additive in log odds, independent of the backbone logit.
            assert not np.any(base.coefficients[:4])
            np.savez(OUT / f"{name}_{seed}_baseline.npz", rows=rows, count=count, recent=recent,
                     pos=pos, neg=neg, parent=parent, correction=logit(parent) - raw)
            print(name, seed, "matched pairs", len(pos), "baseline errors",
                  int((parent[pos] < parent[neg]).sum()), "users", len(np.unique(cache["user"][rows[pos]])), flush=True)


def evaluate(seed):
    original = load_cache(ROOT / "1k_cache")
    for name in ("validation", "later"):
        sample = np.load(OUT / f"{name}_{seed}_baseline.npz")
        rows, parent, correction, count, recent, pos, neg = (sample[k] for k in
            ("rows", "parent", "correction", "count", "recent", "pos", "neg"))
        if name == "later":
            cache, same, _, _, _ = make_window(original, Path("data/kuairand-1k/KuaiRand-1K/data"))
        else:
            cache, same = original, original["val_sample"]
        np.testing.assert_array_equal(same, rows)
        scores = {"A": parent}
        for label, timing in (("B", "elapsed"), ("C", "interest")):
            model, _ = load_model(original, ROOT / f"1k_stca_{timing}_{seed}/model.pt")
            scores[label] = expit(logits(model, cache, rows) + correction)
            if label == "C":
                with torch.no_grad():
                    model.stca.recent_projection.weight.zero_()
                scores["C_without_recent_at_inference"] = expit(logits(model, cache, rows) + correction)
                np.testing.assert_allclose(scores[label][~recent], scores["C_without_recent_at_inference"][~recent],
                                           rtol=0, atol=1e-12)
        cohorts = {"all": count >= 0, "rare": count < 10, "unseen": count == 0, "one_to_nine": (count > 0) & (count < 10),
                   "frequent": count >= 10, "unseen_with_recent": (count == 0) & recent}
        users, y = cache["user"][rows], cache["label"][rows]
        results = {}
        for key, mask in cohorts.items():
            results[key] = {"rows": int(mask.sum()),
                            "scores": {arm: score_metrics(users[mask], y[mask], p[mask]) for arm, p in scores.items()}}
            if key in ("rare", "unseen"):
                results[key]["intervals"] = {a + "_to_" + b: gauc_difference(users[mask], y[mask],
                                            scores[a][mask], scores[b][mask]) for a, b in (("A","B"), ("B","C"), ("A","C"))}
        margins = {a: p[pos] - p[neg] for a, p in scores.items()}
        pairs = {"total": len(pos), "users": len(np.unique(users[pos])),
                 "correct": {a: int((v > 0).sum()) for a, v in margins.items()},
                 "ties": {a: int((v == 0).sum()) for a, v in margins.items()}}
        for key, direction in (("corrected", 1), ("new_error", -1)):
            flipped = np.flatnonzero((direction * margins["B"] < 0) & (direction * margins["C"] > 0))
            pairs[key] = {"count": len(flipped)}
            if len(flipped):
                change = (margins["C"] - margins["B"])[flipped]
                i = flipped[np.argmin(abs(change - np.median(change)))]
                pairs[key]["example"] = [{**record(cache, rows[j]), "B": float(scores["B"][j]), "C": float(scores["C"][j]),
                                           "recent_feedback": bool(recent[j])} for j in (pos[i], neg[i])]
        mask = count == 0
        breakdown = recent_pair_contributions(users[mask], y[mask], recent[mask],
                                              scores["B"][mask], scores["C"][mask])
        np.testing.assert_allclose(breakdown["total"], results["unseen"]["intervals"]["B_to_C"]["delta"],
                                   atol=1e-12)
        save_json(OUT / f"{name}_{seed}.json", {"cohorts": results, "matched_pairs": pairs,
                                               "unseen_B_to_C_by_recent_availability": breakdown})
        print(name, seed, {k: v["gauc"] for k, v in results["rare"]["scores"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "evaluate"])
    parser.add_argument("--seed", type=int, choices=[42, 2026], default=42)
    args = parser.parse_args()
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    prepare() if args.stage == "prepare" else evaluate(args.seed)
