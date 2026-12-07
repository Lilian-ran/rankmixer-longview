"""Compare token FFN sharing on the accepted metadata ranker using unchanged author adjustments."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from candidate_metadata_1k import attach
from confirm_creator_stca_1k import make_window
from creator_stca_1k import logits
from evaluate_candidate_metadata_1k import pair_results
from evaluate_watch_split_1k import gauc_difference
from personal_creator_metrics_1k import score_metrics
from personal_creator_stca_1k import save_json
from train_1k_comparison import load_cache, load_model, save_checkpoint

ROOT = Path("runs")
OUT = ROOT / "1k_ffn_comparison"


def evaluate(seed):
    torch.set_num_threads(3)
    original = load_cache(ROOT / "1k_cache")
    fields = attach(original)
    center_dir = ROOT / f"1k_ffn_centered_{seed}"
    models = {}
    for mode, path in (("independent", ROOT / f"1k_stca_metadata_{seed}"),
                       ("shared", ROOT / f"1k_ffn_shared_{seed}"), ("centered", center_dir)):
        models[mode], cfg = load_model(original, path / "model.pt")
    folded, folded_cfg = load_model(original, center_dir / "model.pt")
    folded.block.fold_center()
    folded_cfg.pop("sharing")
    save_checkpoint(center_dir / "folded.pt", {"config": folded_cfg, "model": folded.state_dict()})
    folded, _ = load_model(original, center_dir / "folded.pt")
    center_only, _ = load_model(original, center_dir / "model.pt")
    with torch.no_grad():
        for params in (center_only.block.weight_offsets, center_only.block.bias_offsets):
            for tensor in params:
                tensor.zero_()
    parameters = {k:sum(p.numel() for k2,p in m.block.named_parameters() if "norm" not in k2)
                  for k,m in {**models, "folded":folded}.items()}
    # Six distances per layer, scaled by the average norm of the two group weights.
    distances = {}
    for name, model in (("independent", models["independent"]), ("centered", folded)):
        distances[name] = []
        for layer in (0, 2):
            weights = torch.stack([branch[layer].weight.detach().flatten() for branch in model.block.ffns])
            norms = weights.norm(dim=1)
            left, right = torch.triu_indices(len(weights), len(weights), offset=1)
            relative = (weights[left] - weights[right]).norm(dim=1) / ((norms[left] + norms[right]) / 2)
            distances[name].append(float(relative.mean()))
    for window in ("validation", "later"):
        cache, same = original, original["val_sample"]
        if window == "later":
            cache, same, _, _, _ = make_window(original, Path("data/kuairand-1k/KuaiRand-1K/data"))
        with np.load(ROOT / f"1k_recent_interest/{window}_{seed}_baseline.npz") as data:
            rows, count, offset, pos, neg = (data[k] for k in ("rows","count","correction","pos","neg"))
        np.testing.assert_array_equal(rows, same)
        preds = {k: logits(m,cache,rows) for k,m in models.items()}
        folded_logits = logits(folded,cache,rows)
        error = float(np.max(abs(preds["centered"] - folded_logits)))
        np.testing.assert_allclose(preds["centered"], folded_logits, atol=1e-6, rtol=0)
        preds["offsets_disabled"] = logits(center_only,cache,rows)
        scores = {k:expit(v+offset) for k,v in preds.items()}
        users, labels = cache["user"][rows], cache["label"][rows]
        cohorts = {}
        archived = json.loads((ROOT / f"1k_candidate_metadata/{window}_{seed}.json").read_text())
        for cohort, active in (("all",count>=0),("rare",count<10),("unseen",count==0),
                               ("one_to_nine",(count>0)&(count<10)),("frequent",count>=10)):
            u,y=users[active], labels[active]
            stats={k:score_metrics(u,y,s[active]) for k,s in scores.items()}
            for metric in ("gauc","auc","log_loss"):
                np.testing.assert_allclose(stats["independent"][metric],archived["cohorts"][cohort]["with_fields"][metric],
                                           atol=1e-10,rtol=0)
            ci = {}
            if cohort in ("rare","unseen"):
                for a,b in (("independent","centered"),("shared","centered"),("independent","shared")):
                    ci[a+"_to_"+b]=gauc_difference(u,y,scores[a][active],scores[b][active])
            cohorts[cohort]={"rows":int(active.sum()),"metrics":stats,"differences":ci}
        pairs={arm:pair_results(cache,rows,pos,neg,scores["independent"],scores[arm],fields["vocabulary"])
               for arm in ("shared","centered")}
        save_json(OUT / f"{window}_{seed}.json", {"cohorts":cohorts,"pairs":pairs,"ffn_parameters":parameters,
                                                   "mean_relative_group_weight_distances":distances,
                                                   "folded_max_abs_logit_error":error})
        print(window,seed,{k:v["gauc"] for k,v in cohorts["rare"]["metrics"].items()},flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True)
    evaluate(parser.parse_args().seed)
