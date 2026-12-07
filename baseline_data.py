"""Prepare exposure-time features and chronological splits for the first baseline."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch


TRAIN_END = 20220421
VALIDATION_END = 20220429


def load_tag_table(data_dir: Path, num_videos: int) -> torch.Tensor:
    """Index static video tags by encoded video ID. Zero is padding on both axes."""
    catalog = pd.read_csv(
        Path(data_dir) / "video_features_basic_pure.csv",
        usecols=["video_id", "tag"], dtype={"tag": str}, keep_default_na=False,
    ).set_index("video_id", verify_integrity=True)
    if not catalog.index.to_series().between(0, num_videos - 1).all():
        raise ValueError("Video ID outside embedding vocabulary.")

    by_video = {}
    vocabulary = set()
    for video_id, raw in catalog["tag"].items():
        values = [int(field) for field in raw.split(",") if field.strip()]
        tags = sorted({value for value in values if value >= 0})
        by_video[video_id] = tags
        vocabulary.update(tags)
    encoded = {tag: i for i, tag in enumerate(sorted(vocabulary), start=1)}
    slots = max(1, max((len(tags) for tags in by_video.values()), default=0))
    table = np.zeros((num_videos + 1, slots), dtype=np.int64)
    for video_id, tags in by_video.items():
        table[video_id + 1, :len(tags)] = [encoded[tag] for tag in tags]
    return torch.from_numpy(table)


def _prior_rows(frame: pd.DataFrame, history_length: int = 2) -> np.ndarray:
    """Return strictly earlier exposures, right-aligned with -1 for padding."""
    if history_length < 1:
        raise ValueError("history_length must be positive.")
    ordered = frame[["user_id", "time_ms"]].sort_values(["user_id", "time_ms"], kind="stable")
    users = ordered["user_id"].to_numpy()
    rows = ordered.index.to_numpy()
    first_in_timestamp = ~ordered.duplicated(["user_id", "time_ms"]).to_numpy()
    positions = np.arange(len(ordered))
    first_positions = np.maximum.accumulate(np.where(first_in_timestamp, positions, 0))
    history = np.full((len(ordered), history_length), -1, dtype=np.int64)
    for column, offset in enumerate(range(history_length, 0, -1)):
        previous = first_positions - offset
        safe_previous = previous.clip(min=0)
        same_user = (previous >= 0) & (users[safe_previous] == users)
        history[rows[same_user], column] = rows[safe_previous[same_user]]
    return history


def _completed_feedback(frame: pd.DataFrame, prior_rows: np.ndarray):
    """Encode the recorded outcome only after the earlier viewing time has elapsed."""
    start = frame["time_ms"].to_numpy()
    play_ms = frame["play_time_ms"].to_numpy()
    long_view = frame["long_view"].to_numpy(dtype=np.int64)
    feedback = np.zeros(prior_rows.shape, dtype=np.int64)
    recent_quick_exit = np.zeros(len(frame), dtype=bool)
    for slot in range(prior_rows.shape[1]):
        rows = prior_rows[:, slot]
        safe_rows = rows.clip(min=0)
        duration = play_ms[safe_rows]
        elapsed = start - start[safe_rows]
        known = (rows >= 0) & (duration >= 0) & (duration < elapsed)
        state = np.where(known, long_view[safe_rows] + 1, 0)
        feedback[:, slot] = state
        if slot >= prior_rows.shape[1] - 2:
            recent_quick_exit |= (state == 1) & (duration > 0) & (duration < 5000)
    # The comparison cohort uses the same two most recent slots at every length.
    mixed = recent_quick_exit & (feedback[:, -2:] == 2).any(axis=1)
    return feedback, mixed


def load_data(data_dir: Path, history_feedback: bool = False, history_length: int = 2):
    """Return (chronological frame, input tensors, labels, user size, video size)."""
    data_dir = Path(data_dir)
    columns = ["user_id", "video_id", "date", "time_ms", "tab", "duration_ms",
               "play_time_ms", "long_view", "is_rand"]
    training = pd.read_csv(data_dir / "log_standard_4_08_to_4_21_pure.csv", usecols=columns)
    later = pd.read_csv(data_dir / "log_standard_4_22_to_5_08_pure.csv", usecols=columns)
    training = training.loc[training["date"].between(20220408, TRAIN_END) & training["is_rand"].eq(0)]
    validation = later.loc[later["date"].between(20220422, VALIDATION_END) & later["is_rand"].eq(0)]
    # Some records marked April 22 have April 21 event timestamps. Require both
    # dates to fall on the validation side of the boundary before evaluating.
    start_ms = pd.Timestamp("2022-04-22", tz="Asia/Shanghai").value // 1_000_000
    end_ms = pd.Timestamp("2022-04-30", tz="Asia/Shanghai").value // 1_000_000
    validation = validation.loc[validation["time_ms"].between(start_ms, end_ms, inclusive="left")]
    if training.empty or validation.empty or training["time_ms"].max() >= validation["time_ms"].min():
        raise ValueError("Expected nonempty, time-ordered training and validation periods.")
    frame = pd.concat([training, validation], ignore_index=True).sort_values(
        "time_ms", kind="stable", ignore_index=True
    )
    del training, validation, later
    frame["is_train"] = frame["date"] <= TRAIN_END
    if not frame["long_view"].isin([0, 1]).all() or not frame["tab"].between(0, 14).all():
        raise ValueError("Unexpected long_view label or tab ID.")

    users = pd.read_csv(data_dir / "user_features_pure.csv", usecols=["user_id"])
    catalog = pd.read_csv(
        data_dir / "video_features_basic_pure.csv", usecols=["video_id", "video_duration"]
    ).set_index("video_id", verify_integrity=True)
    if not frame["user_id"].isin(users["user_id"]).all() or not frame["video_id"].isin(catalog.index).all():
        raise ValueError("An exposure has an unknown user or video ID.")
    duration = frame["video_id"].map(catalog["video_duration"])
    duration_features = np.column_stack([duration.fillna(0) / 1000, duration.isna()]).astype(np.float32)
    prior_rows = _prior_rows(frame, history_length=history_length)
    if history_feedback:
        feedback, mixed = _completed_feedback(frame, prior_rows)
        frame["mixed_history"] = mixed
    videos = frame["video_id"].to_numpy(dtype=np.int64) + 1
    # Once feedback has been gathered, reuse the index storage for video IDs.
    # Row -1 indexes the appended zero, reserved for padding in the embedding.
    video_by_row = np.append(videos, 0)
    history_ids = prior_rows
    for slot in range(history_length):
        history_ids[:, slot] = video_by_row[prior_rows[:, slot]]
    inputs = {
        "user_ids": torch.from_numpy(frame["user_id"].to_numpy(dtype=np.int64, copy=True)),
        "video_ids": torch.from_numpy(videos),
        "tab_ids": torch.from_numpy(frame["tab"].to_numpy(dtype=np.int64, copy=True)),
        "history_ids": torch.from_numpy(history_ids),
        "duration_features": torch.from_numpy(duration_features),
    }
    if history_feedback:
        inputs["history_feedback_ids"] = torch.from_numpy(feedback)
    labels = torch.from_numpy(frame["long_view"].to_numpy(dtype=np.float32))
    return frame, inputs, labels, int(users["user_id"].max()) + 1, int(catalog.index.max()) + 1
