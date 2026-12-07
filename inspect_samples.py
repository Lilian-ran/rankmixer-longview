"""把一个用户的标准曝光日志整理成可逐条检查的长播预测样本。"""

import argparse
import csv
import json
from itertools import groupby
from pathlib import Path


def read_samples(data_dir: Path, user_id: int):
    log_path = data_dir / "log_standard_4_08_to_4_21_pure.csv"
    with log_path.open(encoding="utf-8-sig", newline="") as stream:
        events = [row for row in csv.DictReader(stream) if int(row["user_id"]) == user_id]
    events.sort(key=lambda row: int(row["time_ms"]))

    with (data_dir / "video_features_basic_pure.csv").open(encoding="utf-8-sig", newline="") as stream:
        videos = {row["video_id"]: row for row in csv.DictReader(stream)}

    past_videos = []
    for timestamp, group in groupby(events, key=lambda row: int(row["time_ms"])):
        simultaneous = list(group)
        for row in simultaneous:
            video = videos[row["video_id"]]
            duration = video["video_duration"]
            yield {
                "time_ms": timestamp,
                "inputs": {
                    "user_id": user_id,
                    "video_id": int(row["video_id"]),
                    "video_duration_ms": float(duration) if duration else None,
                    "tab": int(row["tab"]),
                    "recent_exposed_video_ids": past_videos[-2:],
                },
                "target": {"long_view": int(row["long_view"])},
            }
        # 同一毫秒的曝光彼此不可见。
        past_videos.extend(int(row["video_id"]) for row in simultaneous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="KuaiRand-Pure 原始 CSV 所在目录")
    parser.add_argument("--user-id", type=int, default=1)
    parser.add_argument("--video-id", type=int, help="只显示该视频的样本")
    args = parser.parse_args()
    for sample in read_samples(args.data_dir, args.user_id):
        if args.video_id is None or sample["inputs"]["video_id"] == args.video_id:
            print(json.dumps(sample, ensure_ascii=False))
