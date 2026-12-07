"""Score a real exposure and optionally demonstrate one update on its label."""

import argparse
import csv
from pathlib import Path

import torch

from inspect_samples import read_samples
from rankmixer_model import RankMixer, batch_inputs


def id_table_size(path: Path, field: str) -> int:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return 1 + max(int(row[field]) for row in csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--learn-once", action="store_true", help="Take one SGD step on this exposure and rescore it.")
    args = parser.parse_args()
    sample = next(
        row for row in read_samples(args.data_dir, user_id=1)
        if row["time_ms"] == 1649707373426 and row["inputs"]["video_id"] == 3891
    )
    torch.manual_seed(42)
    model = RankMixer(
        num_users=id_table_size(args.data_dir / "user_features_pure.csv", "user_id"),
        num_videos=id_table_size(args.data_dir / "video_features_basic_pure.csv", "video_id"),
    ).eval()
    inputs = batch_inputs([sample["inputs"]])
    with torch.inference_mode():
        logit = model(**inputs)
        score = logit.sigmoid().item()
    print("Untrained CPU model, seed 42. User 1, video 3891.")
    print(f"logit={logit.item():.6f}  long_view_score={score:.6f}  observed_long_view={sample['target']['long_view']}")

    if args.learn_once:
        target = torch.tensor([sample["target"]["long_view"]], dtype=torch.float32)
        criterion = torch.nn.BCEWithLogitsLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(**inputs), target)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.inference_mode():
            updated_logit = model(**inputs)
            updated_score = updated_logit.sigmoid().item()
            updated_loss = criterion(updated_logit, target).item()
        print(f"One SGD step on the same exposure (lr=0.05): score {score:.6f} -> {updated_score:.6f}")
        print(f"Training example BCE: {loss.item():.6f} -> {updated_loss:.6f}")


if __name__ == "__main__":
    main()
