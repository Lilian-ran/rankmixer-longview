"""Fit matched fifth-stage readouts, compare backbones and profile CPU neural forwards."""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from torch.nn import functional as F

from dynamic_readout_1k import FrozenFeatures, Readout
from confirm_creator_stca_1k import make_window
from evaluate_watch_split_1k import gauc_difference
from personal_creator_metrics_1k import score_metrics
from personal_creator_stca_1k import save_json
from train_1k_comparison import make_batch, load_model, load_cache, save_checkpoint
from gradient_audit import sampled, tracked_step

ROOT=Path("runs")
OUT=ROOT/"1k_gradient_review"


def path(arm,seed):
    if arm in ("wide", "deep"):
        return ROOT/f"1k_{arm}_{seed}"/"model.pt"
    return ROOT/(f"1k_grad_mlp_{seed}" if arm=="mlp" else f"1k_stca_metadata_{seed}")/"model.pt"


def fit(seed,arm):
    cache=load_cache(ROOT/"1k_cache")
    model,_=load_model(cache,path(arm,seed))
    extractor=FrozenFeatures(model)
    torch.manual_seed(seed)
    head=Readout(True)
    opt=torch.optim.AdamW(head.parameters(),lr=.001)
    order=np.random.default_rng(np.random.SeedSequence([seed,1])).permutation(cache["train"])
    final_journal=OUT/f"gate_{arm}_{seed}.jsonl"
    journal=final_journal.with_suffix(f".{os.getpid()}.tmp")
    journal.write_text("",encoding="utf8")
    for start in range(0,len(order),2048):
        rows=order[start:start+2048]
        args=extractor(cache,rows)
        z,_=head(*args)
        loss=F.binary_cross_entropy_with_logits(z,torch.tensor(cache["label"][rows],dtype=z.dtype))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        step=start//2048+1
        if sampled(step,(len(order)+2047)//2048):
            tracked_step(opt,head,journal,1,step,loss)
        else:opt.step()
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("Expected frozen backbone")
    if arm=="rank":
        archived=torch.load(ROOT/f"1k_dynamic_readout/heads_{seed}.pt",weights_only=True)["dynamic"]
        for k,v in head.state_dict().items():
            torch.testing.assert_close(v,archived[k],atol=1e-7,rtol=0)
    save_checkpoint(OUT/f"gate_{arm}_{seed}.pt",head.state_dict())
    journal.replace(final_journal)


def setup(cache,arm,seed):
    features=FrozenFeatures(load_model(cache,path(arm,seed))[0])
    head=Readout(True).eval()
    file=OUT/f"gate_{arm}_{seed}.pt"
    if arm=="wide":
        file=ROOT/"1k_width_review"/file.name
    state=torch.load(file,weights_only=True) if arm!="rank" or file.exists() else torch.load(
        ROOT/f"1k_dynamic_readout/heads_{seed}.pt",weights_only=True)["dynamic"]
    head.load_state_dict(state)
    return features,head


@torch.no_grad()
def evaluate(seed, challenger="mlp"):
    original=load_cache(ROOT/"1k_cache")
    arms=("rank","wide","deep") if challenger=="deep" else ("rank",challenger)
    models={a:setup(original,a,seed) for a in arms}
    for name in ("validation","later"):
        cache, same=original,original["val_sample"]
        if name=="later":
            cache,same,_,_,_=make_window(original,Path("data/kuairand-1k/KuaiRand-1K/data"))
        with np.load(ROOT/f"1k_recent_interest/{name}_{seed}_baseline.npz") as d:
            rows,count,offset=(d[k] for k in ("rows","count","correction"))
        np.testing.assert_array_equal(rows,same)
        preds={}
        for arm,(features,head) in models.items():
            base,dynamic=[],[]
            for start in range(0,len(rows),512):
                args=features(cache,rows[start:start+512])
                base.append(args[0].double().numpy())
                dynamic.append(head(*args)[0].double().numpy())
            preds[arm+"_average"]=expit(np.concatenate(base)+offset)
            preds[arm+"_dynamic"]=expit(np.concatenate(dynamic)+offset)
        u,y=cache["user"][rows],cache["label"][rows]
        result={}
        ref=json.loads((ROOT/f"1k_dynamic_readout/{name}_{seed}.json").read_text())
        for key,mask in (("all",count>=0),("rare",count<10),("unseen",count==0),("frequent",count>=10)):
            stats={k:score_metrics(u[mask],y[mask],v[mask]) for k,v in preds.items()}
            for ag in ("average","dynamic"):
                for m in ("gauc","auc","log_loss"):
                    np.testing.assert_allclose(stats["rank_"+ag][m],ref["cohorts"][key]["metrics"][ag][m],
                                               atol=1e-9,rtol=0)
            ci={}
            if key in ("all","rare"):
                for ag in ("average","dynamic"):
                    ci[ag]=gauc_difference(u[mask],y[mask],preds[challenger+"_"+ag][mask],preds["rank_"+ag][mask])
            result[key]={"metrics":stats,f"rank_minus_{challenger}_gauc":ci}
            if challenger=="deep" and key in ("all","rare"):
                result[key]["deep_minus_wide_gauc"]=gauc_difference(
                    u[mask],y[mask],preds["wide_dynamic"][mask],preds["deep_dynamic"][mask])
        save_json(OUT/f"{name}_{seed}.json",result)
        print(name,seed,{k:v["gauc"] for k,v in result["all"]["metrics"].items()},flush=True)


@torch.inference_mode()
def bench(challenger="mlp"):
    cache=load_cache(ROOT/"1k_cache")
    arms=("rank","wide","deep") if challenger=="deep" else ("rank",challenger)
    models={arm:setup(cache,arm,42) for arm in arms}
    rng=np.random.default_rng(42)
    result={"threads":torch.get_num_threads(),"torch":str(torch.__version__),"platform":platform.platform(),"parameters":{},"sizes":{}}
    for arm,(f,h) in models.items():
        result["parameters"][arm]={"block":sum(p.numel() for p in f.model.block.parameters()),
                                   "network_and_head":sum(p.numel() for p in f.model.parameters())+sum(p.numel() for p in h.parameters())}
    for size in (1,128):
        batches=[make_batch(cache,rng.choice(cache["val_sample"],size),split_watch_feedback=True) for _ in range(24)]
        times={arm:[] for arm in models}
        for i in range(330):
            for arm in rng.permutation(list(models)):
                f,h=models[arm]
                t=time.perf_counter_ns()
                z=f.model(**batches[i%24])
                h(z,f.query,f.tokens,f.model.output(f.tokens).squeeze(-1))
                ms=(time.perf_counter_ns()-t)/1e6
                if i>=30:times[arm].append(ms)
        result["sizes"][size]={a:dict(p50_ms=float(np.median(v)),p95_ms=float(np.percentile(v,95)),
                                  rows_per_second=float(1000*size/np.mean(v))) for a,v in times.items()}
    save_json(OUT/"cost.json",result)
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["fit","evaluate","bench"])
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--arm",choices=["rank","mlp","wide","deep"],default="rank")
    args=parser.parse_args()
    if args.arm=="wide":
        OUT=ROOT/"1k_width_review"
    elif args.arm=="deep":
        OUT=ROOT/"1k_depth_review"
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    if args.mode=="fit":fit(args.seed,args.arm)
    elif args.mode=="evaluate":evaluate(args.seed, "mlp" if args.arm=="rank" else args.arm)
    else:bench("mlp" if args.arm=="rank" else args.arm)
