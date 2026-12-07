"""Compare the accepted recent-interest ranker with candidate metadata added."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from candidate_metadata_1k import attach, FIELDS
from confirm_creator_stca_1k import make_window
from creator_stca_1k import logits
from evaluate_1k_comparison import record
from evaluate_watch_split_1k import gauc_difference
from personal_creator_metrics_1k import score_metrics
from personal_creator_stca_1k import save_json
from train_1k_comparison import load_cache, load_model, make_batch

ROOT = Path("runs")
REFERENCE = ROOT / "1k_recent_interest"
OUT = ROOT / "1k_candidate_metadata"

@torch.inference_mode()
def swap_check(model, cache, rows, pos, neg, scores, correction, vocabulary):
    """Score each exposure at its own time with only the other work's three field values."""
    def swapped(target, donor):
        out = []
        for start in range(0, len(target), 512):
            part = slice(start, start + 512)
            anchors = rows[target[part]]
            fields = make_batch(cache, anchors, split_watch_feedback=True)
            codes = cache["candidate_metadata"][cache["video"][rows[donor[part]]]]
            fields["candidate_metadata"] = torch.LongTensor(codes)
            out.extend(expit(model(**fields).double().numpy() + correction[target[part]]))
        return np.array(out)

    catalogs = cache["candidate_metadata"][cache["video"][rows]]
    lhs, rhs = catalogs[pos], catalogs[neg]
    known = (lhs != 0) & (rhs != 0)
    unspecified = vocabulary["upload_type"].get("UNKNOWN", 0)
    known[:, 0] &= (lhs[:, 0] != unspecified) & (rhs[:, 0] != unspecified)
    use = ((lhs != rhs) & known).any(1)
    flipped_margin = swapped(pos, neg) - swapped(neg, pos)
    actual_margin = scores[pos] - scores[neg]
    same = (lhs == rhs).all(1)
    np.testing.assert_allclose(actual_margin[same], flipped_margin[same], atol=2e-6, rtol=0)
    return {"pairs": int(use.sum()), "correct_actual": int((actual_margin[use] > 0).sum()),
            "correct_swapped": int((flipped_margin[use] > 0).sum())}


def pair_results(cache, rows, pos, neg, before, after, vocabulary):
    user = cache["user"][rows[pos]]
    old = before[pos] - before[neg]
    new = after[pos] - after[neg]
    change = (new > 0).astype(int) - (old > 0).astype(int)
    ids = cache["candidate_metadata"][cache["video"][rows]]
    known = (ids[pos] != 0) & (ids[neg] != 0)
    unspecified = vocabulary["upload_type"].get("UNKNOWN", 0)
    known[:, 0] &= (ids[pos, 0] != unspecified) & (ids[neg, 0] != unspecified)
    different = known & (ids[pos] != ids[neg])
    masks = {"all": np.ones(len(pos), dtype=bool), "any_known_difference": different.any(1),
             "no_known_difference": ~different.any(1)}
    masks.update({field: different[:, i] for i, field in enumerate(FIELDS)})
    result = {}
    for name, mask in masks.items():
        ix = np.flatnonzero(mask)
        groups, inverse, counts = np.unique(user[ix], return_inverse=True, return_counts=True)
        gains = np.bincount(inverse, weights=change[ix], minlength=len(groups))
        draws = np.random.default_rng(42).integers(len(groups), size=(2000, len(groups)))
        interval = np.quantile(gains[draws].sum(1) / counts[draws].sum(1), [.025, .975])
        result[name] = {"pairs": len(ix), "users": len(groups), "old_correct": int(sum(old[ix] > 0)),
                        "new_correct": int(sum(new[ix] > 0)), "old_ties": int(sum(old[ix] == 0)),
                        "new_ties": int(sum(new[ix] == 0)),
                        "corrected": int(sum((old[ix] < 0) & (new[ix] > 0))),
                        "new_errors": int(sum((old[ix] > 0) & (new[ix] < 0))),
                        "accuracy_change_95pct_user_bootstrap": interval.tolist()}
    inverse_maps = [{v: k for k, v in vocabulary[f].items()} for f in FIELDS]
    for name, sign in [("corrected", 1), ("new_error", -1)]:
        flips = np.flatnonzero(different.any(1) & (sign * new > 0) & (sign * old < 0))
        if len(flips):
            delta = (new - old)[flips]
            i = flips[np.argmin(abs(delta - np.median(delta)))]
            result[name + "_example"] = [{**record(cache, rows[j]), "C": before[j], "with_fields": after[j],
                                           "fields": {f: inverse_maps[k].get(ids[j,k]) for k,f in enumerate(FIELDS)}}
                                         for j in (pos[i], neg[i])]
    return result


def evaluate():
    torch.set_num_threads(3)
    original = load_cache(ROOT / "1k_cache")
    metadata = attach(original)
    for name in ("validation", "later"):
        cache, same = original, original["val_sample"]
        if name == "later":
            cache, same, _, _, _ = make_window(original, Path("data/kuairand-1k/KuaiRand-1K/data"))
        for seed in (42, 2026):
            old, _ = load_model(original, ROOT / f"1k_stca_interest_{seed}/model.pt")
            new, _ = load_model(original, ROOT / f"1k_stca_metadata_{seed}/model.pt")
            with np.load(REFERENCE / f"{name}_{seed}_baseline.npz") as data:
                rows, count, offset, pos, neg = [data[k] for k in ("rows","count","correction","pos","neg")]
            np.testing.assert_array_equal(same, rows)
            before = expit(logits(old, cache, rows) + offset)
            after = expit(logits(new, cache, rows) + offset)
            users, y = cache["user"][rows], cache["label"][rows]
            cohorts = {}
            archived = json.loads((REFERENCE / f"{name}_{seed}.json").read_text())
            for k, mask in (("all", count >= 0), ("rare", count < 10), ("unseen", count == 0),
                            ("one_to_nine", (count > 0) & (count < 10)), ("frequent", count >= 10)):
                c = {"C": score_metrics(users[mask], y[mask], before[mask]),
                     "with_fields": score_metrics(users[mask], y[mask], after[mask])}
                np.testing.assert_allclose(c["C"]["gauc"], archived["cohorts"][k]["scores"]["C"]["gauc"], atol=1e-10, rtol=0)
                if k in ("rare", "unseen"):
                    c["delta"] = gauc_difference(users[mask], y[mask], before[mask], after[mask])
                cohorts[k] = c
            pairs = pair_results(cache, rows, pos, neg, before, after, metadata["vocabulary"])
            assert pairs["all"]["old_correct"] == archived["matched_pairs"]["correct"]["C"]
            swap = swap_check(new, cache, rows, pos, neg, after, offset, metadata["vocabulary"])
            save_json(OUT / f"{name}_{seed}.json", {"cohorts":cohorts, "pairs":pairs, "swap_check":swap})
            print(name, seed, pairs["any_known_difference"], flush=True)


if __name__ == "__main__":
    evaluate()
