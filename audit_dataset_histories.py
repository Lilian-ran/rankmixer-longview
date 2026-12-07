"""Compare observed 16-event histories without training a model."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from diagnose_pairs import _nearby_pairs


def read_exposures(data_dir, version):
    types = {"user_id": "int32", "video_id": "int32", "time_ms": "int64", "date": "int32",
             "tab": "int16", "long_view": "int8", "play_time_ms": "float64",
             "duration_ms": "float64", "is_rand": "int8"}
    start = pd.Timestamp("2022-04-22", tz="Asia/Shanghai").value // 1_000_000
    end = pd.Timestamp("2022-04-30", tz="Asia/Shanghai").value // 1_000_000
    frames = []
    for period, train in [("4_08_to_4_21", True), ("4_22_to_5_08", False)]:
        path = data_dir / f"log_standard_{period}_{version}.csv"
        for part in pd.read_csv(path, usecols=list(types), dtype=types, chunksize=250_000):
            dated = (part.date.between(20220408, 20220421) if train else
                     part.date.between(20220422, 20220429) & part.time_ms.between(start, end, inclusive="left"))
            rows = part.loc[dated & part.is_rand.eq(0)].drop(columns="is_rand")
            if not rows.empty:
                frames.append(rows)
    frame = pd.concat(frames, ignore_index=True)
    del frames
    frame = frame.sort_values(["user_id", "time_ms"], kind="stable", ignore_index=True)
    if not frame.long_view.isin([0, 1]).all() or not frame.tab.between(0, 14).all():
        raise ValueError("Invalid long_view or tab.")
    train = frame.date <= 20220421
    if not train.any() or train.all() or frame.time_ms[train].max() >= frame.time_ms[~train].min():
        raise ValueError("Expected nonempty, non-overlapping chronological splits.")
    return frame


def attach_tag_codes(frame, data_dir, version):
    """Use one arbitrary-width bit mask per distinct tag combination. Zero is unknown."""
    catalog = pd.read_csv(data_dir / f"video_features_basic_{version}.csv", usecols=["video_id", "tag"],
                          dtype={"video_id": "int32", "tag": "category"}, keep_default_na=False)
    tag_lists = [[int(s) for s in raw.split(",") if s.strip() and int(s) >= 0]
                 for raw in catalog.tag.cat.categories]
    tag_ids = sorted({tag for tags in tag_lists for tag in tags})
    bits = {tag: 1 << i for i, tag in enumerate(tag_ids)}
    masks = np.array([sum(bits[tag] for tag in set(tags)) for tags in tag_lists], dtype=object)
    lookup = pd.Series(catalog.tag.cat.codes.to_numpy(), index=catalog.video_id)
    codes = frame.video_id.map(lookup)
    if codes.isna().any():
        raise ValueError("Exposure video missing from item catalog.")
    frame["tag_code"] = codes.to_numpy()
    return masks


def audit_batch(frame, tag_masks):
    val = frame.loc[frame.date >= 20220422]
    pairs = _nearby_pairs(val, np.zeros(len(val)))
    shared_time = val.duplicated(["user_id", "date", "tab", "time_ms"], keep=False)
    counts = Counter(pairs=len(pairs), pair_users=pairs.user_id.nunique(),
                     validation_rows_with_shared_scene_timestamp=shared_time.sum())
    if pairs.empty:
        return counts
    # Frames are sorted by user and time. The first row at an anchor timestamp
    # sets the cutoff even when another tab has an exposure at the same instant.
    keys = ["user_id", "time_ms"]
    first = np.flatnonzero(~frame.duplicated(keys).to_numpy())
    starts = pd.Series(first, index=pd.MultiIndex.from_frame(frame.iloc[first][keys]))
    anchors = pairs[["user_id", "prev_time_ms"]].set_axis(keys, axis=1)
    cutoff = starts.loc[pd.MultiIndex.from_frame(anchors)].to_numpy()
    history = cutoff[:, None] - np.arange(16, 0, -1)
    safe = history.clip(min=0)
    users = pairs.user_id.to_numpy()
    valid = (history >= 0) & (frame.user_id.to_numpy()[safe] == users[:, None])
    elapsed = anchors.time_ms.to_numpy()[:, None] - frame.time_ms.to_numpy()[safe]
    play = frame.play_time_ms.to_numpy()[safe]
    label = frame.long_view.to_numpy()[safe]
    known = valid & (play >= 0) & (play < elapsed)
    long = known & (label == 1)
    quick = known & (label == 0) & (play > 0) & (play < 5_000)
    mixed = long[:, -2:].any(axis=1) & quick[:, -2:].any(axis=1)
    recent = valid & (elapsed <= 30 * 60_000)
    # Previous records can also belong to a batch. Restrict this diagnostic to
    # two individual exposures for which the log establishes their relative order.
    unique_user_time = ~frame.duplicated(keys, keep=False).to_numpy()
    clear_recent_two = recent[:, -2] & unique_user_time[safe[:, -2:]].all(axis=1)
    counts.update(mixed_pairs=mixed.sum(), mixed_users=np.unique(users[mixed]).size,
                  mixed_with_16=(mixed & valid[:, 0]).sum(),
                  mixed_with_recent_2=(mixed & recent[:, -2]).sum(),
                  mixed_with_unambiguous_recent_2=(mixed & clear_recent_two).sum(),
                  mixed_with_recent_8=(mixed & recent[:, -8]).sum())
    if not mixed.any():
        return counts

    pairs = pairs.loc[mixed]
    safe, valid = safe[mixed], valid[mixed]
    history_ids = frame.video_id.to_numpy()[safe]
    history_masks = tag_masks[frame.tag_code.to_numpy()[safe]]
    long_tags = np.bitwise_or.reduce(np.where(long[mixed], history_masks, 0), axis=1)
    quick_tags = np.bitwise_or.reduce(np.where(quick[mixed], history_masks, 0), axis=1)
    lookup = frame.drop_duplicates("video_id").set_index("video_id").tag_code
    eligible = np.ones(len(pairs), dtype=bool)
    long_only, quick_only = [], []
    for column in ("prev_video_id", "video_id"):
        ids = pairs[column].to_numpy(dtype="int64")
        tags = tag_masks[pairs[column].map(lookup).to_numpy()]
        eligible &= (tags != 0) & ~((ids[:, None] == history_ids) & valid).any(axis=1)
        with_long, with_quick = (tags & long_tags) != 0, (tags & quick_tags) != 0
        long_only.append(with_long & ~with_quick)
        quick_only.append(with_quick & ~with_long)
    first_matches_long = long_only[0] & quick_only[1]
    exclusive = eligible & (first_matches_long | (long_only[1] & quick_only[0]))
    picked_correct = first_matches_long == pairs.prev_long_view.to_numpy()
    counts.update(exclusive_pairs=exclusive.sum(), exclusive_users=pairs.user_id[exclusive].nunique(),
                  exclusive_with_unambiguous_recent_2=(exclusive & clear_recent_two[mixed]).sum(),
                  long_match_actual_long=(exclusive & picked_correct).sum())
    return counts


def audit(data_dir, version):
    frame = read_exposures(data_dir, version)
    masks = attach_tag_codes(frame, data_dir, version)
    metrics = ["pairs", "pair_users", "validation_rows_with_shared_scene_timestamp", "mixed_pairs",
               "mixed_users", "mixed_with_16", "mixed_with_recent_2", "mixed_with_unambiguous_recent_2",
               "mixed_with_recent_8", "exclusive_pairs", "exclusive_users",
               "exclusive_with_unambiguous_recent_2", "long_match_actual_long"]
    totals = Counter(dict.fromkeys(metrics, 0))
    users = frame.user_id.to_numpy()
    start = 0
    while start < len(frame):
        # Batches never split users. User counts can therefore be added.
        boundary = min(start + 250_000, len(frame)) - 1
        stop = int(users.searchsorted(users[boundary], side="right"))
        totals.update(audit_batch(frame.iloc[start:stop], masks))
        start = stop
    return {"version": version, "training_rows": int((frame.date <= 20220421).sum()),
            "validation_rows": int((frame.date >= 20220422).sum()),
            **{key: int(value) for key, value in totals.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--version", choices=["1k", "pure"], required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.data_dir, args.version), indent=2)
    print(result)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
