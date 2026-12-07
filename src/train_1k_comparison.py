"""Train one arm of the KuaiRand-1K comparison with strictly earlier exposure histories."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rankmixer_model import RankMixer
from train_baseline import metrics
from candidate_metadata_1k import attach
from gradient_audit import FlatMLP, sampled, tracked_step


def load_cache(cache_dir):
    cache_dir = Path(cache_dir)
    arrays = {path.stem: np.load(path, mmap_mode="r") for path in cache_dir.glob("*.npy")}
    manifest = (cache_dir / "manifest.json").read_bytes()
    arrays["manifest"] = json.loads(manifest)
    arrays["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
    return arrays


def make_batch(cache, anchors, candidates=None, *, use_history_feedback=True, split_watch_feedback=False):
    """Use the anchor's user, page, and available feedback for every candidate."""
    anchors = np.asarray(anchors)
    candidates = anchors if candidates is None else np.asarray(candidates)
    prior = cache["history"][anchors]
    present = prior >= 0
    rows = prior.clip(min=0)
    prior_times = np.where(present, cache["time_ms"][rows], 0)
    prior_videos = np.where(present, cache["video"][rows], 0)
    videos = cache["video"][candidates]
    seconds = cache["video_duration"][videos]
    missing = ~np.isfinite(seconds) | (seconds < 0)
    duration = np.column_stack((np.where(missing, 0, seconds), missing)).astype(np.float32)

    def integer(values):
        return torch.from_numpy(np.asarray(values, dtype=np.int64))

    fields = {
        "user_ids": integer(cache["user"][anchors]),
        "tab_ids": integer(cache["tab"][anchors]),
        "video_ids": integer(cache["video_embedding_id"][videos]),
        "history_ids": integer(cache["video_embedding_id"][prior_videos]),
        "duration_features": torch.from_numpy(duration),
        "history_time_ms": integer(prior_times),
        "anchor_time_ms": integer(cache["time_ms"][anchors]),
        "candidate_tag_codes": integer(cache["video_tag_combo"][videos]),
        "history_tag_codes": integer(cache["video_tag_combo"][prior_videos]),
    }
    if "candidate_metadata" in cache:
        fields["candidate_metadata"] = integer(cache["candidate_metadata"][videos])
    if use_history_feedback:
        elapsed = cache["time_ms"][anchors, None] - prior_times
        play = cache["play_ms"][rows]
        known = present & (play >= 0) & (play < elapsed)
        states = np.where(known, cache["label"][rows] + 1, 0)
        if split_watch_feedback:
            partial = ((states == 1) & (cache["video_duration"][prior_videos] > 18)
                       & (play >= 5_000) & (play < 18_000))
            states[partial] = 3
        fields["history_feedback_ids"] = integer(states)
    return fields


def build_model(cache, config):
    combo_tags = torch.tensor(cache["combo_tags"], dtype=torch.long)
    model = RankMixer(config["num_users"], config["num_video_embeddings"] - 1,
                     width=config["width"], history_length=config["history_length"],
                     history_method=config["history_method"],
                     use_history_feedback=config.get("use_history_feedback", True),
                     split_watch_feedback=config.get("split_watch_feedback", False),
                     tag_combinations=combo_tags, timing=config.get("timing", "original"),
                     metadata_size=config.get("metadata_size", 0), ffn_multiplier=config.get("ffn_multiplier", 2))
    model.block.configure_sharing(config.get("sharing", "independent"))
    if config.get("depth", 1) == 2:
        second = type(model.block)(4, config["width"], config.get("ffn_multiplier", 2))
        model.block = torch.nn.Sequential(model.block, second)
    if config.get("backbone") == "mlp":
        model.block = FlatMLP(config["width"])
    return model


def load_model(cache, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["manifest_sha256"] != cache["manifest_sha256"]:
        raise ValueError("Checkpoint and data cache differ.")
    if config.get("metadata_size") and attach(cache)["sha256"] != config["metadata_sha256"]:
        raise ValueError("Checkpoint and candidate metadata differ.")
    model = build_model(cache, config)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval(), config


@torch.inference_mode()
def predict(cache, model, indices, batch_size):
    model.eval()
    result = np.empty(len(indices), dtype=np.float32)
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        fields = make_batch(cache, batch, use_history_feedback=model.feedback_scale is not None,
                            split_watch_feedback=model.split_watch_feedback)
        result[start:start + len(batch)] = model(**fields).sigmoid().numpy()
    return result


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def train(cache_dir, run_dir, method, seed, epochs, batch_size, threads, use_history_feedback=True,
          split_watch_feedback=False, timing="original", candidate_metadata=False, sharing="independent",
          backbone="rankmixer", gradients=False, ffn_multiplier=2, depth=1):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    cache = load_cache(cache_dir)
    manifest = cache["manifest"]
    config = {
        "history_method": method, "use_history_feedback": use_history_feedback,
        "split_watch_feedback": split_watch_feedback, "seed": seed, "epochs": epochs,
        "batch_size": batch_size, "optimizer": "AdamW", "learning_rate": .002, "weight_decay": .01,
        "width": 16, "history_length": 16, "num_users": manifest["num_users"],
        "num_video_embeddings": manifest["num_video_embeddings"],
        "manifest_sha256": cache["manifest_sha256"], "device": "cpu", "threads": threads,
    }
    run_dir.mkdir(exist_ok=True, parents=True)
    if timing != "original":
        config["timing"] = timing
    if sharing != "independent":
        config["sharing"] = sharing
    if depth != 1:
        if depth != 2 or backbone != "rankmixer" or sharing != "independent":
            raise ValueError("Two-block training requires independent RankMixer FFNs.")
        config["depth"] = depth
    if ffn_multiplier != 2:
        if backbone != "rankmixer" or ffn_multiplier < 1:
            raise ValueError("A positive FFN multiplier requires the RankMixer backbone.")
        config["ffn_multiplier"] = ffn_multiplier
    if backbone != "rankmixer":
        config["backbone"] = backbone
    if candidate_metadata:
        metadata = attach(cache)
        config.update(metadata_size=metadata["size"], metadata_sha256=metadata["sha256"])
    resume = run_dir / "last.pt"
    model = build_model(cache, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    history = []
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if {"use_history_feedback": True, "split_watch_feedback": False, **state["config"]} != config:
            raise ValueError("A different experiment is already stored in this run directory.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        del state
    train_rows, validation = cache["train"], cache["val_sample"]
    gradient_path = run_dir / "gradients.jsonl"
    if gradients and gradient_path.exists():
        # Replay a partially completed epoch from the same checkpoint as the optimizer.
        completed = [line for line in gradient_path.read_text().splitlines()
                     if line.strip() and json.loads(line)["epoch"] <= len(history)]
        gradient_path.write_text("".join(line + "\n" for line in completed), encoding="utf-8")
    print(f"{method} seed {seed}: {len(train_rows):,} training rows, "
          f"{len(validation):,} pointwise validation rows", flush=True)
    for epoch in range(len(history) + 1, epochs + 1):
        start = time.monotonic()
        model.train()
        random = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        order = random.permutation(train_rows)
        total_loss = 0.
        for offset in range(0, len(order), batch_size):
            batch = order[offset:offset + batch_size]
            labels = torch.from_numpy(cache["label"][batch].astype(np.float32))
            optimizer.zero_grad(set_to_none=True)
            fields = make_batch(cache, batch, use_history_feedback=use_history_feedback,
                                split_watch_feedback=split_watch_feedback)
            loss = F.binary_cross_entropy_with_logits(model(**fields), labels)
            loss.backward()
            step = offset // batch_size + 1
            if gradients and sampled(step, (len(order) + batch_size - 1) // batch_size):
                tracked_step(optimizer, model, gradient_path, epoch, step, loss)
            else:
                optimizer.step()
            total_loss += loss.item() * len(batch)
            if (offset // batch_size + 1) % 400 == 0:
                print(f"{method}/{seed} epoch {epoch}, {offset + len(batch):,}/{len(order):,}", flush=True)
        scores = predict(cache, model, validation, batch_size)
        pointwise = metrics(cache["label"][validation], scores)
        history.append({"epoch": epoch, "training_log_loss": total_loss / len(order),
                        "validation": pointwise, "seconds": time.monotonic() - start})
        save_checkpoint(resume, {"config": config, "model": model.state_dict(),
                                 "optimizer": optimizer.state_dict(), "history": history})
        print(f"{method}/{seed} epoch {epoch}: {history[-1]}", flush=True)
    save_checkpoint(run_dir / "model.pt", {"config": config, "model": model.state_dict()})
    report = {"config": config, "training_rows": len(train_rows),
              "pointwise_validation_rows": len(validation), "history": history}
    tmp_report = run_dir / "training.json.tmp"
    tmp_report.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_report, run_dir / "training.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", required=True, choices=("tag_only", "stca"))
    feedback_options = parser.add_mutually_exclusive_group()
    feedback_options.add_argument("--without-history-feedback", dest="use_history_feedback", action="store_false",
                                  help="Use previous exposures without reading their play times or long-view outcomes.")
    feedback_options.add_argument("--split-watch-feedback", action="store_true",
                                  help="Distinguish known 5s to under 18s non-long views of videos longer than 18s.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--candidate-metadata", action="store_true")
    parser.add_argument("--backbone", choices=["rankmixer","mlp"], default="rankmixer")
    parser.add_argument("--gradients", action="store_true")
    parser.add_argument("--ffn-multiplier", type=int, default=2)
    parser.add_argument("--depth", type=int, choices=(1, 2), default=1)
    parser.add_argument("--sharing", choices=["independent", "shared", "centered"], default="independent")
    parser.add_argument("--timing", choices=["original", "elapsed", "interest"], default="original")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, batch size and threads must be positive.")
    train(args.cache, args.output, args.method, args.seed, args.epochs, args.batch_size,
          args.threads, args.use_history_feedback, args.split_watch_feedback, args.timing, args.candidate_metadata,
          args.sharing, args.backbone, args.gradients, args.ffn_multiplier, args.depth)
