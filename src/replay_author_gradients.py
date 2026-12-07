"""Re-fit both frozen-author heads on their original inputs; trace analytic gradients."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from creator_stca_1k import design_matrix, temporal_partition
from personal_creator_stca_1k import PersonalCreatorHistory, CreatorEvidence, is_rare, save_json
from train_1k_comparison import load_cache

root=Path("runs")
out=root/"1k_gradient_review"
cache=load_cache(root/"1k_cache")
features=CreatorEvidence(root/"1k_creator_evidence",cache)
_, rows=temporal_partition(cache)
rare=is_rare(cache,rows)
x=np.ascontiguousarray(design_matrix(np.zeros(len(rows)),features.lookup(rows))[:,4:])
signal=PersonalCreatorHistory(cache,cache,features).lookup(rows[rare])[:,0]
labels=cache["label"][rows].astype(float)
for seed in (42,2026):
    with np.load(root/f"1k_creator_stca_{seed}/out_of_time.npz") as shadow:
        np.testing.assert_array_equal(rows,shadow["rows"])
        z=shadow["logits"].copy()
    # Retain the original dtype on the signed, held-out backbone predictions.
    global_trace=[]
    def global_loss(beta):
        logits=z+x@beta
        loss=np.mean(np.logaddexp(0,logits)-labels*logits)+.00005*np.dot(beta,beta)
        grad=x.T@(expit(logits)-labels)/len(rows)+.0001*beta
        global_trace.append(dict(weights=beta.tolist(),gradient=grad.tolist(),loss=float(loss)))
        return loss,grad
    result=minimize(global_loss,np.zeros(2),method="L-BFGS-B",jac=True,options={"ftol":1e-12,"gtol":1e-7})
    assert result.success
    expected=json.loads((root/f"1k_creator_only_stca_{seed}/model.json").read_text())["coefficients"]
    np.testing.assert_allclose(result.x,expected[4:],atol=1e-7,rtol=0)
    frozen=z[rare]+design_matrix(z[rare],features.lookup(rows[rare]))@np.asarray(expected)
    personal_trace=[]
    def personal_loss(weight):
        logits=frozen+weight*signal
        loss=np.mean(np.logaddexp(0,logits)-labels[rare]*logits)+.00005*weight**2
        grad=np.mean((expit(logits)-labels[rare])*signal)+.0001*weight
        personal_trace.append(dict(weight=float(weight),gradient=float(grad),loss=float(loss)))
        return loss
    second=minimize_scalar(personal_loss,method="brent")
    assert second.success
    expected_personal=json.loads((root/f"1k_personal_stca_{seed}/model.json").read_text())["coefficient"]
    np.testing.assert_allclose(second.x,expected_personal,atol=1e-6,rtol=0)
    global_loss(result.x);personal_loss(second.x)
    save_json(out/f"author_{seed}.json",dict(global_trace=global_trace,personal_trace=personal_trace,
              global_rows=len(rows),personal_rows=int(rare.sum()),reproduced=True))
    print(seed,result.x,second.x,flush=True)
