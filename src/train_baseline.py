"""Train and evaluate the first dense RankMixer on standard KuaiRand-Pure exposures."""

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch.nn import functional as F

from baseline_data import load_data, load_tag_table
from diagnose_pairs import diagnose_pairs
from rankmixer_model import RankMixer


def metrics(labels, scores):
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
    }


@torch.inference_mode()
def predict(model, inputs, indices, batch_size):
    model.eval()
    scores = []
    for batch in indices.split(batch_size):
        logits = model(**{name: values[batch] for name, values in inputs.items()})
        scores.append(logits.sigmoid())
    return torch.cat(scores).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history-feedback", action="store_true",
                        help="Distinguish completed long and non-long views in the two history slots.")
    parser.add_argument("--history-method", default="original", choices=["original", "tag_only", "overlap", "stca"],
                        help="Compare categorization and target-to-history attention using the same feedback and metadata.")
    parser.add_argument("--history-length", type=int, default=2,
                        help="Maximum number of prior exposures for the tag-only or STCA model.")
    args = parser.parse_args()
    if args.history_length < 2:
        parser.error("Use a history length of at least two.")
    if args.history_length != 2 and args.history_method not in {"tag_only", "stca"}:
        parser.error("The length comparison supports --history-method tag_only or stca.")
    use_feedback = args.history_feedback or args.history_method != "original"
    if args.output is None:
        if args.history_method != "original":
            length_suffix = "" if args.history_length == 2 else f"_h{args.history_length}"
            name = f"{args.history_method}{length_suffix}_{args.seed}"
        elif use_feedback:
            name = f"history_feedback_{args.seed}"
        else:
            name = "baseline_v1" if args.seed == 42 else f"baseline_{args.seed}"
        args.output = Path(__file__).resolve().parents[1] / "runs" / name
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a new --output to preserve this run.")

    seed, epochs, batch_size, learning_rate = args.seed, 3, 2048, 0.002
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    frame, inputs, targets, num_users, num_videos = load_data(
        args.data_dir, history_feedback=use_feedback, history_length=args.history_length
    )
    train_mask = frame["is_train"].to_numpy(dtype=bool)
    train_indices = torch.from_numpy(np.flatnonzero(train_mask))
    val_indices = torch.from_numpy(np.flatnonzero(~train_mask))
    train = frame.loc[train_mask]
    val = frame.loc[~train_mask].reset_index(drop=True)
    labels = val["long_view"].to_numpy()
    assert train["time_ms"].max() < val["time_ms"].min()
    print(f"Loaded {len(train):,} training and {len(val):,} validation exposures.", flush=True)

    config = {
        "seed": seed, "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
        "optimizer": "AdamW", "weight_decay": 0.01, "width": 16,
        "model": "RankMixer", "num_users": num_users, "num_videos": num_videos,
        "use_history_feedback": use_feedback, "history_method": args.history_method, "history_length": args.history_length,
        "torch_version": str(torch.__version__), "device": "cpu", "threads": torch.get_num_threads(),
    }
    catalog_tags = None if args.history_method == "original" else load_tag_table(args.data_dir, num_videos)
    model = RankMixer(num_users, num_videos, width=config["width"], use_history_feedback=use_feedback,
                      history_method=args.history_method, tag_table=catalog_tags, history_length=args.history_length)
    config["parameters"] = sum(param.numel() for param in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=config["weight_decay"])
    history = []
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        model.train()
        order = train_indices[torch.randperm(len(train_indices))]
        total_loss = 0.0
        for batch in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(**{name: values[batch] for name, values in inputs.items()})
            loss = F.binary_cross_entropy_with_logits(logits, targets[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        scores = predict(model, inputs, val_indices, batch_size)
        val_metrics = metrics(labels, scores)
        history.append({"epoch": epoch, "train_log_loss": total_loss / len(train), "validation": val_metrics})
        print(f"Epoch {epoch}/{epochs}: train loss {total_loss / len(train):.5f}, "
              f"validation AUC {val_metrics['auc']:.5f}, loss {val_metrics['log_loss']:.5f}, "
              f"{time.monotonic() - start:.1f}s", flush=True)

    base_rate = float(train["long_view"].mean())
    tab_rates = train.groupby("tab")["long_view"].mean()
    tab_scores = val["tab"].map(tab_rates).fillna(base_rate).to_numpy()
    report = {
        "config": config, "history": history,
        "splits": {
            name: {"exposures": len(part), "users": int(part["user_id"].nunique()),
                   "first_date": int(part["date"].min()), "last_date": int(part["date"].max()),
                   "long_view_rate": float(part["long_view"].mean())}
            for name, part in [("training", train), ("validation", val)]
        },
        "validation": {
            "rankmixer": val_metrics,
            "training_rate": metrics(labels, np.full(len(val), base_rate)),
            "training_rate_by_tab": metrics(labels, tab_scores),
        },
        "pairs": diagnose_pairs(val, scores),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "baseline"
        staged.mkdir()
        torch.save({"model": model.state_dict(), "config": config}, staged / "model.pt")
        val.assign(score=scores, tab_baseline_score=tab_scores).to_parquet(staged / "validation.parquet", index=False)
        (staged / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        staged.rename(args.output)
    print(f"Saved checkpoint, validation scores, and report to {args.output}", flush=True)


if __name__ == "__main__":
    main()
