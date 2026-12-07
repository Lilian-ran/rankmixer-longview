"""Compare count-only and candidate matching of separate recent long/short histories."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from scipy.special import expit

from dynamic_readout_1k import FrozenFeatures, Readout
from train_1k_comparison import load_cache, load_model, save_checkpoint
from confirm_creator_stca_1k import make_window
from evaluate_watch_split_1k import gauc_difference
from personal_creator_metrics_1k import score_metrics
from personal_creator_stca_1k import save_json

ROOT = Path("runs")
OUT = ROOT / "1k_separate_recent"


def histories(cache, anchors):
    prior = cache["history"][anchors]
    idx = prior.clip(min=0)
    video = cache["video"][idx]
    elapsed = cache["time_ms"][anchors,None] - cache["time_ms"][idx]
    play = cache["play_ms"][idx]
    known = (prior >= 0) & (elapsed > 0) & (elapsed <= 1_800_000) & (play >= 0) & (play < elapsed)
    long = known & (cache["label"][idx] == 1)
    quick = (known & (cache["label"][idx] == 0) & (play > 0) & (play < 3000)
             & (cache["video_duration"][video] > 3))
    return video, np.stack([long, quick], axis=1)


def coverage(cache):
    rows = cache["train"]
    mixed = []
    for i in range(0,len(rows),16384):
        part = rows[i:i+16384]
        _,m = histories(cache,part)
        mixed.append(part[m.any(2).all(1)])
    found=np.concatenate(mixed)
    save_json(OUT/"coverage.json",dict(rows=len(rows),mixed=len(found),users=len(np.unique(cache["user"][found]))))
    print("mixed",len(found),"of",len(rows),"users",len(np.unique(cache["user"][found])),flush=True)


class Addition(nn.Module):
    def __init__(self, content):
        super().__init__()
        self.count = nn.Linear(2,1,bias=False)
        nn.init.zeros_(self.count.weight)
        self.content = content
        if content:
            self.match = nn.Linear(16,32,bias=False)
            nn.init.zeros_(self.match.weight)

    def forward(self, base, n, candidate, means):
        z = base + self.count(n.log1p()).squeeze(-1)
        if self.content:
            queries = self.match(candidate).reshape(-1,2,16)
            z = z + (queries * means).sum((1,2)) / 4
        return z


class Inputs:
    def __init__(self,cache,seed):
        m,_=load_model(cache,ROOT/f"1k_stca_metadata_{seed}/model.pt")
        self.features=FrozenFeatures(m)
        self.m=m
        self.head=Readout(True).eval().requires_grad_(False)
        state=torch.load(ROOT/f"1k_dynamic_readout/heads_{seed}.pt",weights_only=True)
        self.head.load_state_dict(state["dynamic"])
        self.tag=m._tag_mean(m.tag_combinations).detach()
        self.handle=m.stca.register_forward_pre_hook(self.capture)

    def capture(self,module,args):
        self.candidate=args[0]

    @torch.no_grad()
    def __call__(self,cache,rows):
        base=self.head(*self.features(cache,rows))[0]
        video,mask=histories(cache,rows)
        ids=torch.LongTensor(cache["video_embedding_id"][video])
        event=self.m.video_embedding(ids)+self.tag[torch.LongTensor(cache["video_tag_combo"][video])]
        m=torch.tensor(mask,dtype=torch.float32)
        n=m.sum(2)
        means=torch.bmm(m,event)/n.clamp_min(1).unsqueeze(-1)
        return base,n,self.candidate,means


def pairs(u,p,n,scores):
    if not len(p):
        return {"pairs":0}
    b=scores["B"][p]-scores["B"][n]
    c=scores["C"][p]-scores["C"][n]
    fixed=(b<0)&(c>0)
    broken=(b>0)&(c<0)
    _,inv,num=np.unique(u[p],return_inverse=True,return_counts=True)
    delta=np.bincount(inv,weights=(c>0).astype(int)-(b>0).astype(int))
    rng=np.random.default_rng(42)
    draws=rng.integers(len(num),size=(2000,len(num)))
    return {"pairs":len(p),"users":len(num),"correct":{k:int((v[p]>v[n]).sum()) for k,v in scores.items()},
            "corrected":int(fixed.sum()),"new_errors":int(broken.sum()),
            "accuracy_delta_ci":np.quantile(delta[draws].sum(1)/num[draws].sum(1),[.025,.975]).tolist()}


def run(cache,seed):
    features=Inputs(cache,seed)
    heads={k:Addition(k=="C") for k in ("B","C")}
    opts={k:torch.optim.AdamW(h.parameters(),lr=.001) for k,h in heads.items()}
    order=np.random.default_rng(np.random.SeedSequence([seed,1])).permutation(cache["train"])
    for i in range(0,len(order),2048):
        rows=order[i:i+2048]
        args=features(cache,rows)
        labels=torch.tensor(cache["label"][rows],dtype=torch.float32)
        for k,h in heads.items():
            z=h(*args)
            if i==0:
                torch.testing.assert_close(z,args[0],atol=0,rtol=0)
            opts[k].zero_grad(set_to_none=True)
            nn.functional.binary_cross_entropy_with_logits(z,labels).backward()
            opts[k].step()
    save_checkpoint(OUT/f"heads_{seed}.pt",{k:h.state_dict() for k,h in heads.items()})
    for window in ("validation","later"):
        w,same=cache,cache["val_sample"]
        if window=="later":
            w,same,_,_,_=make_window(cache,Path("data/kuairand-1k/KuaiRand-1K/data"))
        with np.load(ROOT/f"1k_recent_interest/{window}_{seed}_baseline.npz") as data:
            rows,count,offset,p,n=(data[k] for k in ("rows","count","correction","pos","neg"))
        np.testing.assert_array_equal(rows,same)
        scores={k:[] for k in ("A","B","C","swapped")}
        mixed=[]
        with torch.no_grad():
            for i in range(0,len(rows),512):
                args=features(w,rows[i:i+512])
                active=(args[1]>0).all(1)
                mixed.extend(active.numpy())
                scores["A"].append(args[0].numpy())
                for k,h in heads.items():
                    scores[k].append(h(*args).numpy())
                swap=torch.where(active[:,None,None],args[3].flip(1),args[3])
                scores["swapped"].append(heads["C"](*args[:3],swap).numpy())
        scores={k:expit(np.concatenate(v).astype(float)+offset) for k,v in scores.items()}
        mixed=np.array(mixed)
        y,u=w["label"][rows],w["user"][rows]
        cohorts={}
        for k,mask in (("all",count>=0),("rare",count<10),("unseen",count==0),("mixed",mixed)):
            m={a:score_metrics(u[mask],y[mask],s[mask]) for a,s in scores.items()}
            ci={}
            if k in ("all","rare","mixed"):
                for a,b in (("A","C"),("B","C")):
                    ci[a+"_to_"+b]=gauc_difference(u[mask],y[mask],scores[a][mask],scores[b][mask])
            cohorts[k]={"rows":int(mask.sum()),"users":len(np.unique(u[mask])),"metrics":m,"ci":ci}
        ref=json.loads((ROOT/f"1k_dynamic_readout/{window}_{seed}.json").read_text())
        for k in ("all","rare","unseen"):
            for metric in ("auc","gauc","log_loss"):
                np.testing.assert_allclose(cohorts[k]["metrics"]["A"][metric],ref["cohorts"][k]["metrics"]["dynamic"][metric],atol=1e-10,rtol=0)
        both=mixed[p]&mixed[n]
        result={"cohorts":cohorts,"similar_pairs":pairs(u,p,n,scores),"mixed_similar_pairs":pairs(u,p[both],n[both],scores)}
        save_json(OUT/f"{window}_{seed}.json",result)
        print(window,seed,result["mixed_similar_pairs"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=[42,2026])
    args=parser.parse_args()
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    cache=load_cache(ROOT/"1k_cache")
    if args.seed is None:coverage(cache)
    else:run(cache,args.seed)
