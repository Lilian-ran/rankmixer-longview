"""Build shared, time-safe inputs for the two KuaiRand-1K ranking models."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from audit_dataset_histories import read_exposures
from diagnose_pairs import _nearby_pairs


def catalog_arrays(data_dir, videos, train):
    path = data_dir / "video_features_basic_1k.csv"
    catalog = pd.read_csv(path, usecols=["video_id", "tag", "video_duration"],
                          dtype={"video_id": "int32", "tag": "category", "video_duration": "float64"},
                          keep_default_na=False, na_values={"video_duration": [""]})
    ids = catalog.video_id.to_numpy() + 1
    size = ids.max() + 1
    if len(np.unique(ids)) != len(ids) or ids.min() < 1:
        raise ValueError("Expected unique nonnegative catalog IDs")
    # Store padded tags once per distinct tag combination. Each video, including
    # one with a shared unknown ID embedding, retains its own static features.
    combinations = [sorted({int(tag) for tag in raw.split(",") if tag.strip() and int(tag) >= 0})
                    for raw in catalog.tag.cat.categories]
    vocabulary = sorted({tag for tags in combinations for tag in tags})
    encode = {tag: i + 1 for i, tag in enumerate(vocabulary)}
    combo_tags = np.zeros((len(combinations) + 1, max(1, max(map(len, combinations)))), dtype=np.int64)
    for code, tags in enumerate(combinations, start=1):
        combo_tags[code, :len(tags)] = [encode[tag] for tag in tags]
    combo = np.zeros(size, dtype=np.int32)
    combo[ids] = catalog.tag.cat.codes.to_numpy().astype("int32") + 1
    if videos.max() >= size or (combo[videos] == 0).any():
        raise ValueError("Some exposure videos lack a catalog entry")
    duration = np.full(size, np.nan, dtype=np.float32)
    duration[ids] = catalog.video_duration.to_numpy() / 1000
    if np.any(duration[ids] < 0):
        raise ValueError("Negative static video duration")
    train_count = np.bincount(videos[train], minlength=size)
    frequent = np.flatnonzero(train_count >= 10)
    embedding = np.ones(size, dtype=np.int32)
    embedding[0] = 0
    embedding[frequent] = np.arange(2, len(frequent) + 2, dtype=np.int32)
    return {"video_tag_combo": combo, "combo_tags": combo_tags, "video_duration": duration,
            "video_embedding_id": embedding}


def model_histories(output, users, times, first_at_time):
    """Take the most recent complete same-timestamp groups that fit in 16 slots."""
    histories = np.lib.format.open_memmap(output, mode="w+", dtype="int32", shape=(len(times), 16))
    lengths = np.zeros(17, dtype=np.int64)
    offsets = np.arange(-16, 0, dtype=np.int32)
    for start in range(0, len(times), 100_000):
        stop = min(start + 100_000, len(times))
        first = first_at_time[start:stop]
        prior = first[:, None] + offsets
        safe = prior.clip(min=0)
        valid = (prior >= 0) & (users[safe] == users[start:stop, None])
        # If the 17th prior record shares a timestamp with any selected record,
        # the boundary splits a group. Drop all selected members of that group.
        outside = first - 17
        outside_safe = outside.clip(min=0)
        same_user = (outside >= 0) & (users[outside_safe] == users[start:stop])
        valid &= ~(same_user[:, None] & (times[outside_safe, None] == times[safe]))
        if np.any(valid & (times[safe] >= times[start:stop, None])):
            raise ValueError("A history contained an exposure at or after the anchor")
        histories[start:stop] = np.where(valid, prior, -1)
        lengths += np.bincount(valid.sum(axis=1), minlength=17)
    histories.flush()
    del histories
    return lengths.tolist()


def pair_rows(frame):
    users = frame.user_id.to_numpy()
    chunks = []
    start = 0
    while start < len(frame):
        last = min(start + 250_000, len(frame)) - 1
        stop = int(users.searchsorted(users[last], side="right"))
        block = frame.iloc[start:stop]
        val = block.loc[block.date >= 20220422]
        pairs = _nearby_pairs(val, np.zeros(len(val)))
        keys = ["user_id", "date", "tab", "time_ms"]
        unique = ~val.duplicated(keys, keep=False)
        lookup = pd.Series(val.index[unique], index=pd.MultiIndex.from_frame(val.loc[unique, keys]))
        sides = []
        for time_column in ("prev_time_ms", "time_ms"):
            query = pairs[keys].assign(time_ms=pairs[time_column].astype("int64"))
            sides.append(lookup.loc[pd.MultiIndex.from_frame(query)].to_numpy(dtype="int32"))
        chunks.append(np.column_stack(sides))
        start = stop
    return np.concatenate(chunks).T


def pair_cohorts(frame, first, second, first_at_time, catalog):
    """Fix subgroup membership using the original audit's 16 recorded rows."""
    prior = first_at_time[first, None] + np.arange(-16, 0)
    safe = prior.clip(min=0)
    users, times = frame.user_id.to_numpy(), frame.time_ms.to_numpy()
    valid = (prior >= 0) & (users[safe] == users[first, None])
    elapsed = times[first, None] - times[safe]
    play = frame.play_time_ms.to_numpy()[safe]
    label = frame.long_view.to_numpy()[safe]
    known = valid & (play >= 0) & (play < elapsed)
    long = known & (label == 1)
    quick = known & (label == 0) & (play > 0) & (play < 5_000)
    mixed = long[:, -2:].any(axis=1) & quick[:, -2:].any(axis=1)
    unique_time = ~frame.duplicated(["user_id", "time_ms"], keep=False).to_numpy()
    clear = mixed & (elapsed[:, -2] <= 1_800_000) & unique_time[safe[:, -2:]].all(axis=1)
    exclusive = np.zeros(len(first), dtype=bool)
    video = frame.video_id.to_numpy() + 1
    combo, tags = catalog["video_tag_combo"], catalog["combo_tags"]
    for i in np.flatnonzero(mixed):
        histories = video[safe[i]]
        positive = set(tags[combo[histories[long[i]]]].flat) - {0}
        negative = set(tags[combo[histories[quick[i]]]].flat) - {0}
        candidates = video[[first[i], second[i]]]
        if np.isin(candidates, histories[valid[i]]).any():
            continue
        evidence = [(bool(positive.intersection(tag_row)), bool(negative.intersection(tag_row)))
                    for tag_row in tags[combo[candidates]]]
        exclusive[i] = set(evidence) == {(True, False), (False, True)}
    return {"pair_first": first, "pair_second": second, "pair_mixed": mixed,
            "pair_clear_recent": clear, "pair_exclusive": exclusive}


def prepare(data_dir, output):
    frame = read_exposures(data_dir, "1k")
    users, times = frame.user_id.to_numpy(), frame.time_ms.to_numpy()
    train_mask = frame.date.to_numpy() <= 20220421
    train = np.flatnonzero(train_mask).astype("int32")
    validation = np.flatnonzero(~train_mask).astype("int32")
    videos = frame.video_id.to_numpy() + 1
    catalog = catalog_arrays(data_dir, videos, train)
    new_time = ~frame.duplicated(["user_id", "time_ms"], keep="first").to_numpy()
    first_at_time = np.maximum.accumulate(np.where(new_time, np.arange(len(frame), dtype="int32"), 0))
    lengths = model_histories(output / "history.npy", users, times, first_at_time)
    first, second = pair_rows(frame)
    pairs = pair_cohorts(frame, first, second, first_at_time, catalog)
    counts = [len(first), int(pairs["pair_mixed"].sum()), int(pairs["pair_clear_recent"].sum()),
              int(pairs["pair_exclusive"].sum()), len(np.unique(users[first[pairs["pair_exclusive"]]]))]
    if counts != [2665, 286, 131, 14, 6] or [len(train),len(validation)] != [5055984,2916164]:
        raise ValueError(f"Expected the original 1K audit cohorts; got {counts}")
    pointwise = np.sort(np.random.default_rng(42).choice(validation, size=min(100_000, len(validation)), replace=False))
    arrays = {"user": users, "video": videos, "time_ms": times, "tab": frame.tab.to_numpy(),
              "label": frame.long_view.to_numpy(), "play_ms": frame.play_time_ms.to_numpy(),
              "train": train, "validation": validation, "val_sample": pointwise, **catalog, **pairs}
    for name, values in arrays.items():
        np.save(output / f"{name}.npy", values, allow_pickle=False)
    emb = catalog["video_embedding_id"]
    manifest = {"dataset": "KuaiRand-1K", "history_length": 16, "min_train_video_count": 10,
                "train_rows": len(train), "validation_rows": len(validation),
                "validation_sample_rows": len(pointwise), "validation_sample_seed": 42,
                "num_users": int(users.max()) + 1, "num_video_embeddings": int(emb.max()) + 1,
                "num_tags": int(catalog["combo_tags"].max()) + 1,
                "train_frequent_video_fraction": float((emb[videos[train]] > 1).mean()),
                "val_frequent_video_fraction": float((emb[videos[validation]] > 1).mean()),
                "history_slot_count_histogram": lengths,
                "pairs": counts[0], "mixed": counts[1], "clear_recent": counts[2], "exclusive": counts[3]}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "runs" / "1k_cache")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Cache directory already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / "cache"
        staged.mkdir()
        result = prepare(args.data_dir, staged)
        staged.rename(args.output)
    print(json.dumps(result, indent=2), flush=True)
