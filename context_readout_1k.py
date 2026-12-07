"""Isolate whether readout weights need the current candidate, keeping real group scores."""
import argparse
import json

import numpy as np
import torch
from scipy.special import expit

from dynamic_readout_1k import (
    ROOT, FrozenFeatures, Readout, attach, make_window, load_cache, load_model, save_checkpoint,
    save_json, score_metrics, gauc_difference, pair_results,
)
from train_1k_comparison import make_batch

OUT = ROOT / "1k_context_readout"


class ContextFeatures(FrozenFeatures):
    @torch.no_grad()
    def both(self, cache, anchors, candidates=None):
        fields = make_batch(cache, anchors, candidates, split_watch_feedback=True)
        base = self.model(**fields)
        values = self.model.output(self.tokens).squeeze(-1)
        real = (base, self.query, self.tokens, values)
        # Remove every path from current candidate to routing, including keys from the mixer.
        fields["video_ids"].fill_(1)
        fields["candidate_tag_codes"].zero_()
        fields["candidate_metadata"].zero_()
        fields["duration_features"].zero_()
        fields["duration_features"][:, 1] = 1
        self.model(**fields)
        return real, (base, self.query, self.tokens, values)


def fit(cache, features, seed):
    torch.manual_seed(seed)
    head = Readout(True)
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    order = np.random.default_rng(np.random.SeedSequence([seed,1])).permutation(cache["train"])
    for i in range(0,len(order),2048):
        rows = order[i:i+2048]
        real, context = features.both(cache,rows)
        z, weights = head(*context)
        if i == 0:
            torch.testing.assert_close(z,real[0],atol=0,rtol=0)
            assert (weights == .25).all()
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.binary_cross_entropy_with_logits(z,torch.tensor(cache["label"][rows],dtype=z.dtype)).backward()
        opt.step()
    save_checkpoint(OUT / f"head_{seed}.pt",head.state_dict())
    return head.eval()


@torch.no_grad()
def evaluate(original, seed, features, context_head, vocabulary):
    checkpoint = torch.load(ROOT / f"1k_dynamic_readout/heads_{seed}.pt", weights_only=True)
    candidate_head = Readout(True).eval()
    candidate_head.load_state_dict(checkpoint["dynamic"])
    fixed_head = Readout(False).eval()
    fixed_head.load_state_dict(checkpoint["fixed"])
    for name in ("validation","later"):
        cache, same = original, original["val_sample"]
        if name == "later":
            cache,same,_,_,_ = make_window(original,ROOT.parent / "data/kuairand-1k/KuaiRand-1K/data")
        with np.load(ROOT / f"1k_recent_interest/{name}_{seed}_baseline.npz") as d:
            rows,count,offset,p,n = (d[k] for k in ("rows","count","correction","pos","neg"))
        np.testing.assert_array_equal(rows,same)
        scores = {k:[] for k in ("average","fixed","context","dynamic")}
        for i in range(0,len(rows),512):
            real, context = features.both(cache,rows[i:i+512])
            for k,z in (("average",real[0]),("fixed",fixed_head(*real)[0]),("context",context_head(*context)[0]),
                        ("dynamic",candidate_head(*real)[0])):
                scores[k].append(z.double().numpy())
        scores = {k:expit(np.concatenate(v)+offset) for k,v in scores.items()}
        u,y = cache["user"][rows],cache["label"][rows]
        ref=json.loads((ROOT / f"1k_dynamic_readout/{name}_{seed}.json").read_text())
        cohorts={}
        for key,mask in (("all",count>=0),("rare",count<10),("unseen",count==0),("frequent",count>=10)):
            stats={k:score_metrics(u[mask],y[mask],s[mask]) for k,s in scores.items()}
            for k in ("average","fixed","dynamic"):
                for metric in ("gauc","auc","log_loss"):
                    np.testing.assert_allclose(stats[k][metric],ref["cohorts"][key]["metrics"][k][metric],atol=1e-10,rtol=0)
            ci={}
            if key in ("all","rare"):
                for a,b in (("fixed","context"),("context","dynamic")):
                    ci[a+"_to_"+b]=gauc_difference(u[mask],y[mask],scores[a][mask],scores[b][mask])
            cohorts[key]={"metrics":stats,"ci":ci}
        left,right = rows[p],rows[n]
        anchors=np.where(cache["time_ms"][left]<=cache["time_ms"][right],left,right)
        shifts=[]
        for i in range(0,len(anchors),512):
            part=slice(i,i+512)
            outputs=[]
            for candidate in (left[part],right[part]):
                real,ctx=features.both(cache,anchors[part],candidate)
                outputs.append((context_head(*ctx)[1],candidate_head(*real)[1]))
            torch.testing.assert_close(outputs[0][0],outputs[1][0],atol=0,rtol=0)
            shifts.extend((outputs[0][1]-outputs[1][1]).abs().amax(1).numpy())
        detail=pair_results(cache,rows,p,n,scores["context"],scores["dynamic"],vocabulary)
        for key in ("corrected_example","new_error_example"):
            for item in detail.get(key,[]):
                item["context"]=item.pop("C")
                item["dynamic"]=item.pop("with_fields")
        report={"cohorts":cohorts,"context_to_dynamic_pairs":detail,"invariance_pairs":len(anchors),
                "context_max_weight_change":0.,"candidate_median_max_weight_change":float(np.median(shifts))}
        save_json(OUT/f"{name}_{seed}.json",report)
        print(name,seed,{k:v["gauc"] for k,v in cohorts["all"]["metrics"].items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    seed=parser.parse_args().seed
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    cache=load_cache(ROOT/"1k_cache")
    vocab=attach(cache)["vocabulary"]
    model,_=load_model(cache,ROOT/f"1k_stca_metadata_{seed}/model.pt")
    features=ContextFeatures(model)
    head=fit(cache,features,seed)
    evaluate(cache,seed,features,head,vocab)
