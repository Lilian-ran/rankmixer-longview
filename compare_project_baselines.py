"""Compare the project's two simple baselines, original STCA and final models."""
import json
from pathlib import Path

import numpy as np
import torch

from confirm_creator_stca_1k import make_window
from personal_creator_metrics_1k import score_metrics
from train_1k_comparison import load_cache, load_model, predict


def main():
    torch.set_num_threads(3)
    runs = Path("runs")
    original = load_cache(runs / "1k_cache")
    results = {}
    for name in ("validation", "later"):
        cache, rows = original, original["val_sample"]
        if name == "later":
            cache, rows, *_ = make_window(original, Path("data/kuairand-1k/KuaiRand-1K/data"))
        results[name] = {}
        for seed in (42, 2026):
            with np.load(runs / f"1k_recent_interest/{name}_{seed}_baseline.npz") as archive:
                np.testing.assert_array_equal(rows, archive["rows"])
                rare = archive["count"] < 10
            users, labels = cache["user"][rows], cache["label"][rows]
            scores = {}
            for model_name, folder in (("MLP", "plain_mlp"), ("RankMixer", "no_feedback"),
                                       ("RankMixer+feedback", "tag_only"),
                                       ("RankMixer+STCA", "stca")):
                model, config = load_model(cache, runs / f"1k_{folder}_{seed}/model.pt")
                assert config["history_length"] == 16 and config["seed"] == seed
                assert (model.feedback_scale is not None) == (folder in {"tag_only", "stca"})
                predictions = predict(cache, model, rows, 512)
                overall = score_metrics(users, labels, predictions)
                scores[model_name] = [overall["auc"], overall["gauc"], overall["log_loss"],
                                      score_metrics(users[rare], labels[rare], predictions[rare])["gauc"]]
            full = json.loads((runs / f"1k_gradient_review/{name}_{seed}.json").read_text())
            for arm in ("mlp_dynamic", "rank_dynamic"):
                overall = full["all"]["metrics"][arm]
                scores[arm] = [overall["auc"], overall["gauc"], overall["log_loss"],
                               full["rare"]["metrics"][arm]["gauc"]]
            results[name][seed] = scores
        for key in scores:
            print(name, key, np.mean([s[key] for s in results[name].values()], axis=0), flush=True)
    (runs / "project_baselines.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
