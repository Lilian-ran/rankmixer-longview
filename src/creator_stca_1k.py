"""Fit an out-of-time creator-evidence scoring head on top of a frozen KuaiRand STCA."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from torch.nn import functional as F

from train_1k_comparison import build_model, load_cache, load_model, make_batch, save_checkpoint


def local_midnight(date):
    return int(np.datetime64(date, "ms").astype(np.int64)) - 8 * 3_600_000


PREFIX_END = local_midnight("2022-04-17")
TRAIN_END = local_midnight("2022-04-22")


def temporal_partition(cache):
    rows = cache["train"]
    times, play = cache["time_ms"][rows], cache["play_ms"][rows]
    known = play >= 0
    end = times + play
    prefix = rows[known & (end < PREFIX_END)]
    held = rows[known & (times >= PREFIX_END) & (end < TRAIN_END)]
    return prefix, held


def prefix_cache(cache, rows):
    counts = np.bincount(cache["video"][rows], minlength=len(cache["video_embedding_id"]))
    table = np.where(counts >= 10, cache["video_embedding_id"], 1).astype(np.int32)
    table[0] = 0
    return {**cache, "video_embedding_id": table}


@torch.inference_mode()
def logits(model, cache, anchors, candidates=None, batch_size=512):
    candidates = anchors if candidates is None else candidates
    values = []
    for start in range(0, len(anchors), batch_size):
        sl = slice(start, start + batch_size)
        batch = make_batch(cache, anchors[sl], candidates[sl], split_watch_feedback=True)
        values.append(model(**batch).double().numpy())
    return np.concatenate(values) if values else np.empty(0)


def require_stca(config):
    if config["history_method"] != "stca" or not config.get("split_watch_feedback"):
        raise ValueError("Expected the STCA checkpoint with split viewing feedback (E).")


def shadow(cache, checkpoint, directory):
    """Make honest training predictions by refitting E strictly before the head's training rows."""
    reference = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = reference["config"]
    require_stca(config)
    if config["manifest_sha256"] != cache["manifest_sha256"]:
        raise ValueError("The reference and the shadow training data differ.")
    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    prefix, held = temporal_partition(cache)
    inputs = prefix_cache(cache, prefix)
    model = build_model(inputs, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    directory.mkdir(parents=True, exist_ok=True)
    resume = directory / "shadow_last.pt"
    last_epoch = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["config"] != config or state["cutoff"] != PREFIX_END:
            raise ValueError("Shadow checkpoint has a different experiment configuration.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        last_epoch = state["epoch"]
    for epoch in range(last_epoch + 1, config["epochs"] + 1):
        rng = np.random.default_rng(np.random.SeedSequence([config["seed"], epoch]))
        order = rng.permutation(prefix)
        model.train()
        for start in range(0, len(order), config["batch_size"]):
            rows = order[start:start + config["batch_size"]]
            batch = make_batch(inputs, rows, split_watch_feedback=True)
            y = torch.from_numpy(cache["label"][rows].astype(np.float32))
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(**batch), y)
            loss.backward()
            optimizer.step()
        save_checkpoint(resume, {"config": config, "cutoff": PREFIX_END, "epoch": epoch,
                                 "model": model.state_dict(), "optimizer": optimizer.state_dict()})
        print(f"seed {config['seed']} shadow epoch {epoch}: {len(prefix):,} earlier rows", flush=True)
    values = logits(model.eval(), inputs, held, batch_size=1024)
    temporary = directory / "out_of_time.tmp.npz"
    np.savez(temporary, rows=held, logits=values, seed=config["seed"], cutoff=PREFIX_END,
             manifest=cache["manifest_sha256"])
    os.replace(temporary, directory / "out_of_time.npz")
    print(f"Saved {len(held):,} subsequent training-period predictions.", flush=True)


def design_matrix(base_logits, features, hide_creator=False):
    """Shared context correction and a creator adjustment that vanishes at zero support."""
    context, tag, author, support = features.T
    if hide_creator:
        author, support = np.zeros_like(author), np.zeros_like(support)
    # Support splits the author coefficient smoothly into low/high-history weights.
    reliability = support / (support + 2.0)
    return np.column_stack((np.ones(len(base_logits)), base_logits, context, tag,
                            author * (1 - reliability), author * reliability))


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CreatorRanker:
    def __init__(self, cache, base, features, seed, coefficients, context_coefficients, *, creator_only=False):
        self.cache, self.base, self.features = cache, base, features
        self.seed, self.coefficients = seed, coefficients
        self.context_coefficients = context_coefficients
        self.creator_only = creator_only

    def score(self, anchors, candidates=None, hide_creator=False, context_only=False):
        candidates = anchors if candidates is None else candidates
        base = logits(self.base, self.cache, anchors, candidates)
        side = self.features.lookup(anchors, candidates)
        matrix = design_matrix(base, side, hide_creator)
        if context_only:
            return expit(base + matrix[:, :4] @ self.context_coefficients)
        return expit(base + matrix @ self.coefficients)


def load_creator_ranker(cache, checkpoint_path):
    from prepare_creator_evidence_1k import CreatorEvidence

    checkpoint_path = Path(checkpoint_path)
    state = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    base_path = checkpoint_path.parent / state["base_path"]
    if file_digest(base_path) != state["base_sha256"]:
        raise ValueError("The frozen STCA file changed.")
    model, config = load_model(cache, base_path)
    require_stca(config)
    evidence = CreatorEvidence(checkpoint_path.parent / state["evidence_path"], cache)
    if evidence.manifest["files_sha256"]["features.npy"] != state["evidence_sha256"]:
        raise ValueError("Creator features differ from the ones used for fitting.")
    return CreatorRanker(cache, model, evidence, config["seed"], np.asarray(state["coefficients"]),
                         np.asarray(state["context_only_coefficients"]), creator_only=state.get("creator_only", False))


def fit(cache, checkpoint, evidence_path, directory, *, creator_only=False, shadow_from=None):
    from prepare_creator_evidence_1k import CreatorEvidence

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    require_stca(config)
    seed = config["seed"]
    evidence = CreatorEvidence(evidence_path, cache)
    with np.load((shadow_from or directory) / "out_of_time.npz", allow_pickle=False) as predictions:
        if (predictions["seed"].item() != seed or predictions["cutoff"].item() != PREFIX_END
                or predictions["manifest"].item() != cache["manifest_sha256"]
                or config["manifest_sha256"] != cache["manifest_sha256"]):
            raise ValueError("Out-of-time predictions and reference training setup differ.")
        rows, base = predictions["rows"], predictions["logits"]
    prefix, expected = temporal_partition(cache)
    np.testing.assert_array_equal(rows, expected)
    x = design_matrix(base, evidence.lookup(rows))
    y = cache["label"][rows].astype(float)
    if not np.isfinite(x).all() or not np.isfinite(base).all():
        raise ValueError("Head inputs must be finite.")
    # Fixed before validation. Shrink residual coefficients toward unchanged E.
    penalty = 0.0001

    def fit_head(inputs):
        def objective(beta):
            z = base + inputs @ beta
            loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * penalty * np.dot(beta, beta)
            grad = inputs.T @ (expit(z) - y) / len(y) + penalty * beta
            return loss, grad
        result = minimize(objective, np.zeros(inputs.shape[1]), method="L-BFGS-B", jac=True,
                          options={"ftol": 1e-12, "gtol": 1e-7})
        if not result.success:
            raise RuntimeError(f"Head fitting failed: {result.message}")
        return result

    if creator_only:
        fit_result = fit_head(np.ascontiguousarray(x[:, 4:]))
        coefficients = np.r_[np.zeros(4), fit_result.x]
        context_coefficients = np.zeros(4)
    else:
        fit_result = fit_head(x)
        coefficients = fit_result.x
        context_coefficients = fit_head(np.ascontiguousarray(x[:, :4])).x
    output = {"seed": seed, "base_path": os.path.relpath(checkpoint, directory),
              "base_sha256": file_digest(checkpoint), "evidence_path": os.path.relpath(evidence_path, directory),
              "evidence_sha256": evidence.manifest["files_sha256"]["features.npy"],
              "shadow_earlier_training_rows": len(prefix), "head_training_rows": len(rows),
              "shadow_cutoff_ms": PREFIX_END, "head_train_end_ms": TRAIN_END,
              "columns": ["intercept", "base_logit", "context_logit", "tag_lift", "author_low_support",
                          "author_high_support"], "coefficients": coefficients.tolist(), "l2": penalty,
              "creator_only": creator_only, "context_only_coefficients": context_coefficients.tolist(),
              "training_loss_before": float(np.mean(np.logaddexp(0, base) - y * base)),
              "penalized_training_loss_after": float(fit_result.fun)}
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / "model.json"
    if out.exists() and json.loads(out.read_text(encoding="utf-8")).get("creator_only", False) != creator_only:
        raise ValueError("An incompatible head already exists in this directory.")
    temporary = out.with_suffix(".tmp")
    temporary.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, out)
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["shadow", "fit"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("runs/1k_cache"))
    parser.add_argument("--evidence", type=Path, default=Path("runs/1k_creator_evidence"))
    parser.add_argument("--creator-only", action="store_true", help="Keep STCA calibration fixed, fitting only the two creator weights.")
    parser.add_argument("--shadow-from", type=Path, help="Reuse earlier out-of-time training predictions.")
    args = parser.parse_args()
    cache = load_cache(args.cache)
    if args.stage == "shadow":
        shadow(cache, args.checkpoint, args.directory)
    else:
        fit(cache, args.checkpoint, args.evidence, args.directory, creator_only=args.creator_only, shadow_from=args.shadow_from)
