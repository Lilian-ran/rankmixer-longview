"""Screen candidate-conditioned output pooling with the fourth backbone fully frozen."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from torch import nn

from candidate_metadata_1k import attach
from confirm_creator_stca_1k import make_window
from evaluate_candidate_metadata_1k import pair_results
from evaluate_watch_split_1k import gauc_difference
from personal_creator_metrics_1k import score_metrics
from personal_creator_stca_1k import save_json
from train_1k_comparison import load_cache, load_model, make_batch, save_checkpoint

ROOT = Path("runs")
OUT = ROOT / "1k_dynamic_readout"


class FrozenFeatures:
    def __init__(self, model):
        self.model = model.eval().requires_grad_(False)
        self.query = self.tokens = None
        self.hooks = [model.stca.queries[0].register_forward_pre_hook(self.read_query),
                      model.block.register_forward_hook(self.read_tokens)]

    def read_query(self, module, args):
        self.query = args[0]

    def read_tokens(self, module, args, output):
        self.tokens = output

    @torch.no_grad()
    def __call__(self, cache, anchors, candidates=None):
        self.query = self.tokens = None
        base = self.model(**make_batch(cache, anchors, candidates, split_watch_feedback=True))
        values = self.model.output(self.tokens).squeeze(-1)
        return base, self.query, self.tokens, values


class Readout(nn.Module):
    def __init__(self, dynamic, width=16, dim=8):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(4))
        self.dynamic = dynamic
        if dynamic:
            self.q = nn.Linear(width, dim, bias=False)
            self.k = nn.Linear(width, dim, bias=False)
            nn.init.zeros_(self.q.weight)

    def forward(self, base, query, tokens, values):
        scores = self.bias.expand(len(base), -1)
        if self.dynamic:
            q = self.q(nn.functional.layer_norm(query, (query.shape[-1],)))
            k = self.k(tokens)
            scores = scores + (q[:, None] * k).sum(-1) / math.sqrt(q.shape[-1])
        weights = scores.softmax(-1)
        return base + ((weights - 0.25) * values).sum(-1), weights


def train(cache, features, seed):
    torch.manual_seed(seed)
    heads = {arm:Readout(arm == "dynamic") for arm in ("fixed","dynamic")}
    optimizers = {arm:torch.optim.AdamW(head.parameters(), lr=.001) for arm,head in heads.items()}
    order = np.random.default_rng(np.random.SeedSequence([seed,1])).permutation(cache["train"])
    for offset in range(0,len(order),2048):
        rows = order[offset:offset+2048]
        args = features(cache,rows)
        y = torch.tensor(cache["label"][rows],dtype=torch.float32)
        for arm,head in heads.items():
            z,w = head(*args)
            if offset == 0:
                torch.testing.assert_close(z,args[0],atol=0,rtol=0)
                assert (w == .25).all()
            loss = nn.functional.binary_cross_entropy_with_logits(z,y)
            optimizers[arm].zero_grad(set_to_none=True)
            loss.backward()
            optimizers[arm].step()
    save_checkpoint(OUT / f"heads_{seed}.pt", {k:h.state_dict() for k,h in heads.items()})
    return heads


@torch.no_grad()
def evaluate(cache, rows, features, heads, offset):
    preds = {k:[] for k in ("average","fixed","dynamic")}
    weights = []
    for start in range(0,len(rows),512):
        args = features(cache,rows[start:start+512])
        preds["average"].append(args[0].double().numpy())
        for arm,head in heads.items():
            z,w = head(*args)
            preds[arm].append(z.double().numpy())
            if arm == "dynamic":
                weights.append(w.numpy())
    return {k:expit(np.concatenate(v)+offset) for k,v in preds.items()},np.concatenate(weights)


@torch.no_grad()
def changing_candidates(cache, rows, pos, neg, features, head):
    # Re-score both works at the earlier exposure, with identical user, page, time and history.
    first, second = rows[pos], rows[neg]
    anchors = np.where(cache["time_ms"][first] <= cache["time_ms"][second],first,second)
    shifts = []
    changed = []
    for start in range(0,len(anchors),512):
        s = slice(start,start+512)
        a = head(*features(cache,anchors[s],first[s]))[1]
        b = head(*features(cache,anchors[s],second[s]))[1]
        shifts.extend((a-b).abs().amax(1).tolist())
        changed.extend((a.argmax(1) != b.argmax(1)).tolist())
    return {"pairs":len(pos),"median_max_absolute_weight_change":float(np.median(shifts)),
            "p90_max_absolute_weight_change":float(np.quantile(shifts,.9)),
            "largest_weight_group_changed":int(sum(changed))}


def run(seed):
    torch.set_num_threads(3)
    cache = load_cache(ROOT / "1k_cache")
    fields = attach(cache)
    model,_ = load_model(cache,ROOT / f"1k_stca_metadata_{seed}/model.pt")
    features = FrozenFeatures(model)
    heads = train(cache, features, seed)
    print("Fitted on",len(cache["train"]),"training exposures",seed,flush=True)
    for name in ("validation","later"):
        window, same = cache, cache["val_sample"]
        if name == "later":
            window,same,_,_,_ = make_window(cache,Path("data/kuairand-1k/KuaiRand-1K/data"))
        with np.load(ROOT / f"1k_recent_interest/{name}_{seed}_baseline.npz") as sample:
            rows,count,offset,pos,neg = (sample[k] for k in ("rows","count","correction","pos","neg"))
        np.testing.assert_array_equal(rows,same)
        scores,weights = evaluate(window,rows,features,heads,offset)
        y,u = window["label"][rows],window["user"][rows]
        cohorts = {}
        previous=json.loads((ROOT / f"1k_candidate_metadata/{name}_{seed}.json").read_text())
        for key,mask in (("all",count>=0),("rare",count<10),("unseen",count==0),("frequent",count>=10)):
            m={k:score_metrics(u[mask],y[mask],v[mask]) for k,v in scores.items()}
            np.testing.assert_allclose(m["average"]["gauc"],previous["cohorts"][key]["with_fields"]["gauc"],rtol=0,atol=1e-10)
            ci={}
            if key in ("rare","all"):
                for a,b in (("average","fixed"),("fixed","dynamic"),("average","dynamic")):
                    ci[a+"_to_"+b]=gauc_difference(u[mask],y[mask],scores[a][mask],scores[b][mask])
            cohorts[key]={"metrics":m,"differences":ci}
        pairs={}
        for a,b in (("average","fixed"),("average","dynamic"),("fixed","dynamic")):
            report=pair_results(window,rows,pos,neg,scores[a],scores[b],fields["vocabulary"])
            for key in ("corrected_example","new_error_example"):
                for item in report.get(key,[]):
                    item[a]=item.pop("C")
                    item[b]=item.pop("with_fields")
            pairs[a+"_to_"+b]=report
        diagnostics=changing_candidates(window,rows,pos,neg,features,heads["dynamic"])
        result={"cohorts":cohorts,"pairs":pairs,"candidate_change":diagnostics,
                "fixed_weights":heads["fixed"].bias.detach().softmax(-1).tolist(),
                "dynamic_mean_weights":weights.mean(0,dtype=float).tolist(),"train_rows":len(cache["train"])}
        save_json(OUT / f"{name}_{seed}.json",result)
        print(name,seed,{k:v["gauc"] for k,v in cohorts["rare"]["metrics"].items()},flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True)
    OUT.mkdir(exist_ok=True)
    run(parser.parse_args().seed)
