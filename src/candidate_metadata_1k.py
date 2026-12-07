"""Build candidate-only static feature codes using the training vocabulary."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("runs/1k_candidate_metadata")
FIELDS = ("upload_type", "music_type", "orientation")


def prepare():
    from train_1k_comparison import load_cache
    cache = load_cache("runs/1k_cache")
    warm = np.bincount(cache["video"][cache["train"]], minlength=len(cache["video_embedding_id"])) > 0
    source = Path("data/kuairand-1k/KuaiRand-1K/data/video_features_basic_1k.csv")
    data = pd.read_csv(source, usecols=["video_id", "upload_type", "music_type", "server_width", "server_height"])
    ids = data.video_id.to_numpy() + 1
    if len(np.unique(ids)) != len(ids) or ids.min() < 1 or ids.max() >= len(warm):
        raise ValueError("Catalog and cache do not align")
    w, h = data.server_width, data.server_height
    data["orientation"] = pd.Series(np.where(w > h, "landscape", np.where(w < h, "portrait", "square"))).where((w > 0) & (h > 0))
    data["music_type"] = data.music_type.where(data.music_type >= 0)
    table = np.zeros((len(warm), len(FIELDS)), dtype=np.int32)
    offset = 1
    vocab = {}
    for col, field in enumerate(FIELDS):
        values = data[field].astype("string")
        categories = sorted(values[warm[ids]].dropna().unique())
        mapping = {name: i + offset for i, name in enumerate(categories)}
        vocab[field] = mapping
        table[ids, col] = values.map(mapping).fillna(0).astype("int32")
        offset += len(mapping)
    ROOT.mkdir(exist_ok=True)
    np.save(ROOT / "codes.npy", table)
    state = dict(cache=cache["manifest_sha256"], size=offset, vocabulary=vocab,
                 sha256=hashlib.sha256(table.tobytes()).hexdigest())
    (ROOT / "manifest.json").write_text(json.dumps(state, indent=2), encoding="utf8")


def attach(cache):
    state = json.loads((ROOT / "manifest.json").read_text(encoding="utf8"))
    codes = np.load(ROOT / "codes.npy", mmap_mode="r")
    if state["cache"] != cache["manifest_sha256"] or hashlib.sha256(codes).hexdigest() != state["sha256"]:
        raise ValueError("Candidate metadata and training cache disagree")
    cache["candidate_metadata"] = codes
    return state


if __name__ == "__main__":
    prepare()
