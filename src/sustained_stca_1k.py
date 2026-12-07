"""Predict a minute of viewing conditional on long view using a frozen F2 ranker."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from creator_stca_1k import TRAIN_END, design_matrix, load_creator_ranker, logits
from train_1k_comparison import load_cache, make_batch


L2 = 0.001
MIN_DURATION_S = 60
MIN_LONG_MS = 18_000
SUSTAINED_MS = 60_000


def ranker_digest(ranker):
    digest = hashlib.sha256()
    for name, tensor in ranker.base.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    digest.update(ranker.coefficients.tobytes())
    return digest.hexdigest()


def training_sample(cache):
    rows = cache["train"]
    duration = cache["video_duration"][cache["video"][rows]]
    play = cache["play_ms"][rows]
    eligible = (np.isfinite(duration) & (duration >= MIN_DURATION_S)
                & (cache["label"][rows] == 1) & np.isfinite(play) & (play >= MIN_LONG_MS)
                & ((cache["time_ms"][rows] + play) < TRAIN_END))
    return rows[eligible], (play[eligible] >= SUSTAINED_MS).astype(float)


class FrozenInputs:
    def __init__(self, cache, ranker):
        if not ranker.creator_only or ranker.cache is not cache:
            raise ValueError("Pass the F2 ranker bound to the scoring cache.")
        self.cache = cache
        self.ranker = ranker
        # The existing forward path returns its pooled hidden state through an identity readout.
        # A separate frozen copy leaves the original ranker safe for independent scoring.
        self.encoder = deepcopy(ranker.base).eval().requires_grad_(False)
        self.encoder.output = torch.nn.Identity()
        self.width = ranker.base.output.in_features

    @torch.inference_mode()
    def features(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        result = np.empty((len(rows), self.width + 2), dtype=np.float64)
        # Keep the original F2 kernel and batch layout for its reported long-view output.
        base = logits(self.ranker.base, self.cache, rows)
        creator = self.ranker.features.lookup(rows, rows)
        result[:, 0] = base + design_matrix(base, creator) @ self.ranker.coefficients
        for start in range(0, len(rows), 512):
            part = rows[start:start + 512]
            batch = make_batch(self.cache, part, split_watch_feedback=True)
            seconds, missing = batch["duration_features"].numpy().T
            if missing.any() or np.any(seconds < MIN_DURATION_S):
                raise ValueError("The sustained head applies to known durations of at least 60 seconds.")
            hidden = self.encoder(**batch)
            values = result[start:start + len(part)]
            values[:, 1] = np.log1p(seconds.astype(float))
            values[:, 2:] = hidden.numpy()
        if not np.isfinite(result).all():
            raise ValueError("Found non-finite frozen inputs.")
        return result


def fit_logistic(x, y):
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1.
    z = np.ascontiguousarray((x - mean) / scale)

    def objective(beta):
        weights, bias = beta[:-1], beta[-1]
        logit = z @ weights + bias
        residual = expit(logit) - y
        loss = np.mean(np.logaddexp(0., logit) - y * logit) + L2 * (weights @ weights) / 2
        gradient = np.r_[z.T @ residual / len(y) + L2 * weights, residual.mean()]
        return loss, gradient

    opt = minimize(objective, np.zeros(z.shape[1] + 1), method="L-BFGS-B", jac=True,
                   options={"ftol": 1e-12, "gtol": 1e-7})
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError(f"Conditional head did not converge: {opt.message}")
    # Store coefficients in original feature units for prediction.
    weights = opt.x[:-1] / scale
    return {"weights": weights.tolist(), "bias": float(opt.x[-1] - mean @ weights)}


class SustainedRanker:
    def __init__(self, state, inputs):
        self.state, self.inputs = state, inputs

    def score(self, rows):
        x = self.inputs.features(rows)
        result = {"long": expit(x[:, 0])}
        for key, values in (("scalar_conditional", x[:, :2]), ("conditional", x)):
            readout = self.state[key]
            result[key] = expit(values @ np.asarray(readout["weights"]) + readout["bias"])
        result["scalar_sustained"] = result["long"] * result["scalar_conditional"]
        result["sustained"] = result["long"] * result["conditional"]
        return result


def load_sustained(path, cache, ranker):
    state = json.loads(Path(path).read_text(encoding="utf-8"))
    if state["seed"] != ranker.seed or state["ranker_sha256"] != ranker_digest(ranker):
        raise ValueError("Conditional readout and supplied F2 model differ.")
    return SustainedRanker(state, FrozenInputs(cache, ranker))


def train(cache, checkpoint, path):
    ranker = load_creator_ranker(cache, checkpoint)
    inputs = FrozenInputs(cache, ranker)
    rows, y = training_sample(cache)
    if np.unique(y).size != 2:
        raise ValueError("Both training labels are required.")
    print(f"Seed {ranker.seed}: {len(rows):,} long views, {int(y.sum()):,} reached 60s", flush=True)
    x = inputs.features(rows)
    scalar = fit_logistic(x[:, :2], y)
    full = fit_logistic(x, y)
    state = {"seed": ranker.seed, "ranker_sha256": ranker_digest(ranker),
             "rows": len(y), "sustained_rows": int(y.sum()), "train_end_ms": TRAIN_END,
             "eligible_seconds": MIN_DURATION_S, "minimum_long_play_ms": MIN_LONG_MS,
             "sustained_ms": SUSTAINED_MS, "l2_after_standardization": L2,
             "features": ["F2_long_logit", "log1p_duration_seconds"] +
                         [f"frozen_hidden_{i}" for i in range(inputs.width)],
             "scalar_conditional": scalar, "conditional": full}
    probe = rows[::max(1, len(rows) // 1000)]
    pred = SustainedRanker(state, inputs).score(probe)
    np.testing.assert_allclose(pred["long"], ranker.score(probe), rtol=0, atol=1e-12)
    for key in ("sustained", "scalar_sustained"):
        if np.any((pred[key] > pred["long"]) | (pred[key] < 0)):
            raise ValueError("Invalid nested probabilities.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("runs/1k_cache"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(limits=3, user_api="blas"):
        train(load_cache(args.cache), args.checkpoint, args.output)
