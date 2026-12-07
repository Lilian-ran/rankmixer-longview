"""Test whether the candidate can select useful feedback about the same creator."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logit
from torch import nn

from personal_creator_stca_1k import (
    PersonalCreatorHistory, PersonalCreatorRanker, CreatorEvidence, design_matrix,
    is_rare, later_ranker, load_cache, load_creator_ranker, make_window, save_json, temporal_partition,
)
from evaluate_1k_comparison import grouped_auc
from train_baseline import metrics
from personal_creator_metrics_1k import case_examples
from evaluate_watch_split_1k import gauc_difference

ROOT = Path("runs")
OUT = ROOT / "1k_creator_topic_attention"
SEEDS = (42, 2026)


def retrieve(history, rows):
    cache = history.cache
    tags = cache["combo_tags"]
    bits = np.bitwise_or.reduce(np.where(tags > 0, np.left_shift(np.int64(1), tags), 0), axis=1)
    assert tags.max() < 63
    video = cache["video"][rows]
    targets = cache["video_tag_combo"][video]
    users = cache["user"][rows]
    order = np.argsort(users, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(users[order])) + 1)
    records = []
    for positions in groups:
        when = cache["time_ms"][rows[positions]]
        data = history._user_history(users[positions[0]], when.max())
        if data is None:
            continue
        vids, _, ready, outcomes, residual = data
        authors = history.authors[vids].astype(np.int64)
        start = min(ready.min(), when.min())
        span = max(ready.max(), when.max()) - start + 2
        keys = authors * span + (ready - start)
        idx = np.argsort(keys)
        target_author = history.authors[video[positions]].astype(np.int64)
        stop = keys[idx].searchsorted(target_author * span + (when - start))
        offsets = stop[:, None] - np.arange(1, 10)
        ids = idx[offsets.clip(min=0)]
        same = (offsets >= 0) & (authors[ids] == target_author[:, None]) & (target_author[:, None] > 0)
        boundary = same[:, 8] & (ready[ids[:, 8]] == ready[ids[:, 7]])
        keep = same[:, :8] & (~boundary[:, None] | (ready[ids[:, :8]] > ready[ids[:, 8:9]]))
        ids = ids[:, :8]
        keep &= vids[ids] != video[positions, None]
        combo = cache["video_tag_combo"][vids[ids]]
        known = keep & (bits[combo] != 0)
        overlaps = (bits[targets[positions], None] & bits[combo]) != 0
        sel = (known & overlaps).any(1) & (known & ~overlaps).any(1)
        if not sel.any():
            continue
        assert np.all((ready[ids] < when[:, None]) | ~keep)
        p = positions[sel]
        records.append((p, targets[p], np.where(known, combo, 0)[sel],
                        np.where(known, residual[ids], 0)[sel], (known & overlaps)[sel], outcomes[ids][sel]))
    if not records:
        raise ValueError("No mixed-category histories")
    return tuple(np.concatenate(col) for col in zip(*records))


class Pool(nn.Module):
    def __init__(self, n_tags, attention):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.attention = attention
        if attention:
            self.q = nn.Embedding(n_tags, 4, padding_idx=0)
            self.k = nn.Embedding(n_tags, 4, padding_idx=0)

    def forward(self, tags, candidate, past, values):
        valid = past != 0
        scores = torch.zeros_like(values)
        if self.attention:
            def mean(table, codes):
                ids = tags[codes]
                return table(ids).sum(-2) / (ids != 0).sum(-1, keepdim=True).clamp_min(1)
            scores = (mean(self.q, candidate)[:, None] * mean(self.k, past)).sum(-1) / 2
        weights = scores.masked_fill(~valid, -torch.inf).softmax(1)
        n = valid.sum(1)
        return self.scale * (weights * values).sum(1) * n / (n + 3)


def tensors(features):
    _, q, k, v, _, _ = features
    return torch.LongTensor(q), torch.LongTensor(k), torch.tensor(v, dtype=torch.float32)


def fit(tags, x, baseline, labels, seed, attention):
    torch.manual_seed(seed)
    model = Pool(int(tags.max()) + 1, attention)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(8):
        for batch in torch.randperm(len(labels), generator=generator).split(1024):
            pred = baseline[batch] + model(tags, *(a[batch] for a in x))
            loss = nn.functional.binary_cross_entropy_with_logits(pred, labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def counts(cache, rows, f):
    pos, _, past, _, shared, outcomes = f
    other = (past != 0) & ~shared
    # Opposite outcomes across the two groups, at least one example in each.
    cross = (((shared & (outcomes == 1)).any(1) & (other & (outcomes == 0)).any(1)) |
             ((shared & (outcomes == 0)).any(1) & (other & (outcomes == 1)).any(1)))
    return dict(rare=len(rows), eligible=len(pos), mixed_feedback=int(cross.sum()),
                users=len(np.unique(cache["user"][rows[pos]])))


def run():
    torch.set_num_threads(2)
    cache = load_cache(ROOT / "1k_cache")
    tags = torch.LongTensor(cache["combo_tags"].copy())
    evidence = CreatorEvidence(ROOT / "1k_creator_evidence", cache)
    history = PersonalCreatorHistory(cache, cache, evidence)
    _, held = temporal_partition(cache)
    rare = is_rare(cache, held)
    rows = held[rare]
    f = retrieve(history, rows)
    report = {"fit": counts(cache, rows, f)}
    print("fit coverage", report, flush=True)
    p = f[0]
    selected = rows[p]
    personal = history.lookup(selected)
    evidence_x = evidence.lookup(selected)
    models = {}
    x = tensors(f)
    for seed in SEEDS:
        base_path = ROOT / f"1k_creator_only_stca_{seed}" / "model.json"
        coefficients = json.loads(base_path.read_text())["coefficients"]
        personal_coef = json.loads((ROOT / f"1k_personal_stca_{seed}/model.json").read_text())["coefficient"]
        with np.load(ROOT / f"1k_creator_stca_{seed}/out_of_time.npz") as shadow:
            np.testing.assert_array_equal(held, shadow["rows"])
            z = shadow["logits"][rare][p]
        z = z + design_matrix(z, evidence_x) @ coefficients + personal_coef * personal[:, 0]
        models[seed] = [fit(tags, x, torch.FloatTensor(z), torch.FloatTensor(cache["label"][selected]),
                            seed, attention) for attention in (False, True)]
    for name in ("validation", "later"):
        if name == "later":
            window, sample, _, _, _ = make_window(cache, Path("data/kuairand-1k/KuaiRand-1K/data"))
        else:
            window, sample = cache, cache["val_sample"]
        rare_pos = np.flatnonzero(is_rare(window, sample))
        for seed in SEEDS:
            path = ROOT / f"1k_creator_only_stca_{seed}/model.json"
            base = later_ranker(cache, window, path) if name == "later" else load_creator_ranker(cache, path)
            if seed == SEEDS[0]:
                h = PersonalCreatorHistory(cache, window, evidence, later_evidence=base.features)
                personal = h.lookup(sample)
                f = retrieve(h, sample[rare_pos])
                report[name] = {"coverage": counts(window, sample[rare_pos], f)}
                active = rare_pos[f[0]]
                x = tensors(f)
            coef = json.loads((ROOT / f"1k_personal_stca_{seed}/model.json").read_text())["coefficient"]
            _, parent = PersonalCreatorRanker(base, h, coef).compare(sample, personal=personal)
            arms = {"parent": parent}
            with torch.no_grad():
                for arm, model in zip(("uniform", "attention"), models[seed]):
                    scores = parent.copy()
                    scores[active] = expit(logit(parent[active]) + model(tags, *x).numpy())
                    arms[arm] = scores
            stats = {}
            for cohort, indexes in (("overall", np.arange(len(sample))), ("rare", rare_pos), ("active", active)):
                r = sample[indexes]
                y = window["label"][r]
                stats[cohort] = {arm: dict(**metrics(y, scores[indexes]),
                                           **grouped_auc(window["user"][r], y, scores[indexes]))
                                 for arm, scores in arms.items()}
            archived = json.loads((ROOT / f"1k_personal_stca_{seed}/{name}.json").read_text())
            np.testing.assert_allclose(stats["rare"]["parent"]["gauc"], archived["cohorts"]["cold"]["new"]["gauc"], atol=1e-8)
            r = sample[rare_pos]
            stats["attention_vs_uniform"] = gauc_difference(window["user"][r], window["label"][r],
                                                             arms["uniform"][rare_pos], arms["attention"][rare_pos])
            stats["example_pairs"] = case_examples(window, sample, is_rare(window, sample),
                                                   arms["uniform"], arms["attention"], personal)
            report[name][seed] = stats
            save_json(OUT / "comparison.json", report)
            print(name, seed, stats["rare"], flush=True)


if __name__ == "__main__":
    run()


