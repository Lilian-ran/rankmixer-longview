"""Fit and evaluate one personal-creator correction to the frozen long-view STCA (F2)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from confirm_creator_stca_1k import later_ranker, make_window
from creator_stca_1k import PREFIX_END, design_matrix, file_digest, load_creator_ranker, temporal_partition
from personal_creator_features_1k import PersonalCreatorHistory
from prepare_creator_evidence_1k import CreatorEvidence
from train_1k_comparison import load_cache


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def is_rare(cache, rows):
    return cache["video_embedding_id"][cache["video"][rows]] == 1


def fit_models(cache, root, evidence, seeds):
    _, held = temporal_partition(cache)
    rare = is_rare(cache, held)
    rows = held[rare]
    personal = PersonalCreatorHistory(cache, cache, evidence).lookup(rows)
    signal = personal[:, 0]
    labels = cache["label"][rows].astype(float)
    if not np.isfinite(personal).all() or not np.any(signal) or np.any(signal[personal[:, 1] == 0] != 0):
        raise ValueError("Missing or invalid personal evidence.")
    author_inputs = evidence.lookup(rows)
    for seed in seeds:
        base_path = root / f"1k_creator_only_stca_{seed}" / "model.json"
        f2 = json.loads(base_path.read_text(encoding="utf-8"))
        if not f2["creator_only"] or f2["seed"] != seed or f2["evidence_sha256"] != evidence.manifest["files_sha256"]["features.npy"]:
            raise ValueError("Unexpected base model or historical author table.")
        shadow_path = root / f"1k_creator_stca_{seed}" / "out_of_time.npz"
        with np.load(shadow_path, allow_pickle=False) as shadow:
            if (shadow["seed"].item() != seed or shadow["cutoff"].item() != PREFIX_END or
                    shadow["manifest"].item() != cache["manifest_sha256"]):
                raise ValueError("Shadow predictions and base disagree.")
            np.testing.assert_array_equal(shadow["rows"], held)
            stca = shadow["logits"][rare]
        frozen = stca + design_matrix(stca, author_inputs) @ np.asarray(f2["coefficients"])
        penalty = 0.0001

        def loss(coefficient):
            z = frozen + coefficient * signal
            return np.mean(np.logaddexp(0, z) - labels * z) + 0.5 * penalty * coefficient ** 2

        result = minimize_scalar(loss, method="brent")
        if not result.success or not np.isfinite(result.x):
            raise RuntimeError(f"Scalar fit failed: {result.message}")
        state = {"seed": seed, "f2_sha256": file_digest(base_path), "cache_manifest": cache["manifest_sha256"],
                 "shadow_cutoff_ms": PREFIX_END, "shadow_sha256": file_digest(shadow_path),
                 "fit_rare_rows": len(rows), "fit_personal_support": int((personal[:, 1] > 0).sum()),
                 "coefficient": float(result.x), "l2": penalty, "target": "long_view",
                 "training_loss_before": float(loss(0)), "training_penalized_loss_after": float(result.fun)}
        out = root / f"1k_personal_stca_{seed}" / "model.json"
        save_json(out, state)
        print(f"Fitted seed {seed} on {len(rows):,} rare training exposures: weight {result.x:.4f}", flush=True)


class PersonalCreatorRanker:
    """Update F2 only when a rare candidate has known personal history on its creator."""

    def __init__(self, base, history, coefficient):
        self.base, self.history, self.coefficient = base, history, coefficient

    def compare(self, anchors, candidates=None, *, personal=None):
        candidates = anchors if candidates is None else candidates
        base = self.base.score(anchors, candidates)
        if personal is None:
            personal = self.history.lookup(anchors, candidates)
        active = is_rare(self.base.cache, candidates) & (personal[:, 1] > 0) & (personal[:, 0] != 0)
        updated = base.copy()
        updated[active] = expit(logit(base[active]) + self.coefficient * personal[active, 0])
        return base, updated

    def score(self, anchors, candidates=None):
        return self.compare(anchors, candidates)[1]


def score_window(original, cache, rows, root, evidence, seeds, *, later, window_info=None):
    from personal_creator_metrics_1k import report

    name = "later" if later else "validation"
    history = personal = None
    for seed in seeds:
        base_path = root / f"1k_creator_only_stca_{seed}" / "model.json"
        directory = root / f"1k_personal_stca_{seed}"
        state = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        if state["f2_sha256"] != file_digest(base_path) or state["cache_manifest"] != original["manifest_sha256"]:
            raise ValueError("The base model or dataset has changed.")
        base = later_ranker(original, cache, base_path) if later else load_creator_ranker(original, base_path)
        if history is None:
            history = PersonalCreatorHistory(original, cache, evidence, later_evidence=base.features if later else None)
            personal = history.lookup(rows)
        model = PersonalCreatorRanker(base, history, state["coefficient"])
        old, new = model.compare(rows, personal=personal)
        results = report(cache, rows, old, new, personal)
        reference_path = base_path.parent / ("later.json" if later else "comparison.json")
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        baseline = reference["pointwise"]["F2" if later else "F"]
        for metric in ("auc", "gauc", "log_loss"):
            np.testing.assert_allclose(results["cohorts"]["overall"]["base"][metric], baseline[metric], rtol=0, atol=1e-10)
            if not later:
                cold_baseline = reference["pointwise_by_cohort"]["cold_video"]["by_arm"]["F"]
                np.testing.assert_allclose(results["cohorts"]["cold"]["base"][metric], cold_baseline[metric], rtol=0, atol=1e-10)
        if later and window_info["cohort_sha256"] != reference["window"]["cohort_sha256"]:
            raise ValueError("The later evaluation sample differs from the archived F2 sample.")
        results.update({"seed": seed, "coefficient": state["coefficient"], "window": name,
                        "reproduced_archived_baseline": True,
                        "dates": "2022-04-30 to 2022-05-08" if later else "2022-04-22 to 2022-04-29",
                        "window_rows": len(rows), "target": "long_view"})
        if window_info:
            results["window_cohort_sha256"] = window_info["cohort_sha256"]
        save_json(directory / f"{name}.json", results)
        print(f"Evaluated {name}, seed {seed}, {len(rows):,} exposures", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "evaluate"])
    parser.add_argument("--cache", type=Path, default=Path("runs/1k_cache"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/kuairand-1k/KuaiRand-1K/data"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026])
    parser.add_argument("--later", action="store_true")
    args = parser.parse_args()
    if args.later and args.stage == "fit":
        parser.error("The later window is for evaluation only.")
    torch.set_num_threads(3)
    original = load_cache(args.cache)
    root = args.cache.parent
    evidence = CreatorEvidence(root / "1k_creator_evidence", original)
    if args.stage == "fit":
        fit_models(original, root, evidence, args.seeds)
    elif args.later:
        cache, rows, _, _, info = make_window(original, args.data_dir)
        score_window(original, cache, rows, root, evidence, args.seeds, later=True, window_info=info)
    else:
        score_window(original, original, original["val_sample"], root, evidence, args.seeds, later=False)
