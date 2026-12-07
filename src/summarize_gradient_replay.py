"""Summarize the gradient replay logs, emit a plot, and verify archived weights."""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_mlp_gradients import ROOT, OUT
from personal_creator_stca_1k import save_json


def read(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    if len({(r["epoch"],r["step"]) for r in rows})!=len(rows):
        raise ValueError(f"Repeated sampled update in {path}")
    return rows


def summarize(rows):
    keys=rows[0]["layers"].keys()
    output={}
    for k in keys:
        samples=[r["layers"][k] for r in rows if r["layers"][k] is not None]
        if samples:
            v=np.array(samples)
            assert np.isfinite(v).all()
            output[k]=dict(samples=len(v),zero=int((v[:,0]==0).sum()),first=v[0,0],second=v[1,0],
                           last=v[-1,0],median=np.median(v[:,0]),maximum=np.max(v[:,0]),
                           median_step_norm=np.median(v[:,1]))
        else:output[k]={"samples":0}
    return output


def main():
    outputs={}
    curves=[]
    for stage,old in (("base","1k_stca_watch_split_42"),("recent","1k_stca_interest_42"),("metadata","1k_stca_metadata_42")):
        folder=ROOT/f"1k_grad_{stage}_42"
        replay=torch.load(folder/"model.pt",weights_only=True)["model"]
        archived=torch.load(ROOT/old/"model.pt",weights_only=True)["model"]
        max_error=max(float((v-archived[k]).abs().max()) for k,v in replay.items())
        config=json.loads((folder/"training.json").read_text())
        ref=json.loads((ROOT/old/"training.json").read_text())
        differences=[r["validation"]["auc"]-o["validation"]["auc"] for r,o in zip(config["history"],ref["history"])]
        rows=read(folder/"gradients.jsonl")
        outputs[stage]={"gradient_summary":summarize(rows),"max_weight_error":max_error,
                        "epoch_validation_auc_difference":differences,"sampled_steps":len(rows)}
        prefix={"base":"stca.attention.0.in_proj_weight","recent":"stca.recent_projection.weight",
                "metadata":"metadata_embedding.weight"}[stage]
        curves.append((stage,rows,[prefix,"block.ffns.0.0.weight","output.weight"]))
    for seed in (42,2026):
        for arm in ("rank","mlp"):
            rows=read(OUT/f"gate_{arm}_{seed}.jsonl")
            outputs[f"gate_{arm}_{seed}"]={"gradient_summary":summarize(rows),"sampled_steps":len(rows)}
            if seed==42 and arm=="rank":curves.append(("dynamic head",rows,["q.weight","k.weight","bias"]))
        rows=read(ROOT/f"1k_grad_mlp_{seed}/gradients.jsonl")
        outputs[f"mlp_{seed}"]={"gradient_summary":summarize(rows),"sampled_steps":len(rows)}
    save_json(OUT/"gradient_summary.json",outputs)
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),constrained_layout=True)
    for ax,(name,rows,keys) in zip(axes.flat,curves):
        steps=[(r["epoch"]-1)*2469+r["step"] for r in rows]
        for k in keys:ax.plot(steps,[r["layers"][k][0] for r in rows],".-",linewidth=.8,markersize=3,label=k)
        ax.set_yscale("symlog",linthresh=1e-5)
        ax.set_title(name)
        ax.set_xlabel("Optimizer step")
        ax.set_ylabel("Gradient L2 norm")
        ax.legend(fontsize=8)
        ax.grid(alpha=.18)
    fig.suptitle("Sampled training gradients on KuaiRand-1K (seed 42)")
    fig.savefig(OUT/"sampled_gradients.png",dpi=160)
    plt.close(fig)
    for k in ("base","recent","metadata"):
        print(k,outputs[k]["max_weight_error"],outputs[k]["epoch_validation_auc_difference"])
    for k in ("base","recent","metadata","gate_rank_42"):
        s=outputs[k]["gradient_summary"]
        for t in ("stca.attention.0.in_proj_weight","stca.recent_projection.weight","metadata_embedding.weight","q.weight","k.weight"):
            if t in s:print(k,t,s[t])
if __name__=="__main__":main()
