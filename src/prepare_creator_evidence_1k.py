"""Build as-of-day creator evidence for KuaiRand-1K. All outcomes come from training."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score


DAY_MS = 86_400_000
LOCAL_OFFSET_MS = 8 * 3_600_000
DURATION_CUTS = np.array([5, 10, 15, 18, 20, 30, 45, 60, 120, 300])
TAB_COUNT = 15
DURATION_BINS = len(DURATION_CUTS) + 2
PRIOR_COUNT = 32
FEATURE_NAMES = ["context_logit", "tag_logit_lift", "author_logit_lift", "log1p_author_support"]
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "runs" / "1k_creator_evidence"


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_fingerprint(cache):
    digest = hashlib.sha256()
    for key in ("train", "video", "tab", "time_ms", "video_duration", "video_tag_combo"):
        digest.update(key.encode())
        digest.update(memoryview(cache[key]).cast("B"))
    # Validation outcomes are intentionally never read, even for the fingerprint.
    for key in ("label", "play_ms"):
        for start in range(0, len(cache["train"]), 250_000):
            rows = cache["train"][start:start + 250_000]
            digest.update(memoryview(cache[key][rows]).cast("B"))
    return digest.hexdigest()


def local_day(ms):
    return ((ms + LOCAL_OFFSET_MS) // DAY_MS).astype(np.int32)


def duration_bins(seconds):
    return np.where(np.isfinite(seconds) & (seconds >= 0),
                    np.searchsorted(DURATION_CUTS, seconds, side="right") + 1, 0).astype(np.int16)


def logits(rates):
    rates = np.clip(rates, 1e-6, 1 - 1e-6)
    return np.log(rates) - np.log1p(-rates)


def read_authors(path, size):
    catalog = pd.read_csv(path, usecols=["video_id", "author_id"],
                          dtype={"video_id": "int32", "author_id": "Int64"})
    ids = catalog.video_id.to_numpy() + 1
    if len(np.unique(ids)) != len(ids) or ids.min() < 1 or ids.max() >= size:
        raise ValueError("Unexpected catalog video IDs")
    author = catalog.author_id.fillna(-1).to_numpy(dtype=np.int64)
    known = author >= 0
    result = np.zeros(size, dtype=np.int32)
    _, code = np.unique(author[known], return_inverse=True)
    result[ids[known]] = code + 1
    return result


class TrainingHistory:
    """Index training feedback by the first local midnight strictly after it finished."""

    def __init__(self, cache, authors):
        self.cache = cache
        self.authors = authors
        self.num_authors = int(authors.max()) + 1
        self.num_combinations = int(cache["video_tag_combo"].max()) + 1
        self.duration_bin = duration_bins(cache["video_duration"])
        train = cache["train"]
        valid = np.isfinite(cache["play_ms"][train]) & (cache["play_ms"][train] >= 0)
        rows = train[valid]
        # Flooring here keeps an outcome completed exactly at midnight out of that snapshot.
        ready = local_day(cache["time_ms"][rows] + np.floor(cache["play_ms"][rows]).astype(np.int64)) + 1
        order = np.argsort(ready, kind="stable")
        rows = rows[order]
        self.ready = ready[order]
        self.train_video = cache["video"][rows]
        self.train_tab = cache["tab"][rows]
        self.train_author = authors[self.train_video]
        self.train_context, self.train_key = self.keys(self.train_tab, self.train_video)
        self.train_y = cache["label"][rows]

    def keys(self, tab, videos):
        context = tab.astype(np.int32) * DURATION_BINS + self.duration_bin[videos]
        key = context * self.num_combinations + self.cache["video_tag_combo"][videos]
        return context, key

    def snapshot(self, day):
        n = self.ready.searchsorted(day, side="right")
        y = self.train_y[:n]
        tab = self.train_tab[:n]
        context = self.train_context[:n]
        key = self.train_key[:n]
        global_rate = (y.sum() + PRIOR_COUNT * .5) / (n + PRIOR_COUNT)

        def smooth(keys, parent):
            count = np.bincount(keys, minlength=len(parent))
            positive = np.bincount(keys, weights=y, minlength=len(parent))
            return (positive + PRIOR_COUNT * parent) / (count + PRIOR_COUNT)

        tab_rate = smooth(tab, np.full(TAB_COUNT, global_rate))
        context_rate = smooth(context, np.repeat(tab_rate, DURATION_BINS))
        key_rate = smooth(key, np.repeat(context_rate, self.num_combinations))
        expected = key_rate[key]

        def aggregate(ids, size):
            ids = ids[:n]
            return (np.bincount(ids, minlength=size).astype(np.int32),
                    np.bincount(ids, weights=y, minlength=size).astype(np.int32),
                    np.bincount(ids, weights=expected, minlength=size))

        return (context_rate, key_rate, aggregate(self.train_author, self.num_authors),
                aggregate(self.train_video, len(self.authors)))

    def features(self, snapshot, tab, videos):
        context_rate, key_rate, author_stats, video_stats = snapshot
        context, key = self.keys(tab, videos)
        authors = self.authors[videos]
        # Exclude all evidence from the candidate video, including on other pages.
        count, positives, expected = (a[authors] - v[videos] for a, v in zip(author_stats, video_stats))
        known = (authors != 0) & (count > 0)
        count = np.where(known, count, 0)
        expected_rate = np.divide(expected, count, out=np.full(len(videos), .5), where=known)
        observed = (positives + PRIOR_COUNT * expected_rate) / (count + PRIOR_COUNT)
        lift = np.where(known, logits(observed) - logits(expected_rate), 0.)
        base = logits(context_rate[context])
        return np.column_stack((base, logits(key_rate[key]) - base, lift, np.log1p(count))).astype("float32")


class CreatorEvidence:
    """Look up features for an arbitrary candidate using the anchor's day and page."""

    def __init__(self, directory, cache):
        directory = Path(directory)
        self.cache = cache
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (self.manifest["cache_sha256"] != cache["manifest_sha256"]
                or self.manifest["cache_arrays_sha256"] != cache_fingerprint(cache)
                or self.manifest["feature_names"] != FEATURE_NAMES):
            raise ValueError("Creator features and base cache differ")
        for name, expected in self.manifest["files_sha256"].items():
            if file_digest(directory / name) != expected:
                raise ValueError(f"Changed creator evidence file: {name}")
        self.features = np.load(directory / "features.npy", mmap_mode="r")
        self.authors = np.load(directory / "authors.npy", mmap_mode="r")
        if self.features.shape != (len(cache["video"]), len(FEATURE_NAMES)):
            raise ValueError("Creator feature table has the wrong shape")
        self.cutoff_day = self.manifest["validation_cutoff_day"]
        self.history = None
        self.snapshot_day = None
        self.snapshot = None

    def lookup(self, anchors, candidates=None):
        anchors = np.asarray(anchors)
        if anchors.ndim != 1 or anchors.dtype.kind not in "iu" or np.any((anchors < 0) | (anchors >= len(self.features))):
            raise IndexError("Expected one vector of valid anchor rows")
        if candidates is None or candidates is anchors:
            return self.features[anchors]
        candidates = np.asarray(candidates)
        if (candidates.shape != anchors.shape or candidates.dtype.kind not in "iu"
                or np.any((candidates < 0) | (candidates >= len(self.features)))):
            raise IndexError("Expected one valid candidate exposure row per anchor")
        result = self.features[candidates]
        day = np.minimum(local_day(self.cache["time_ms"][anchors]), self.cutoff_day)
        candidate_day = np.minimum(local_day(self.cache["time_ms"][candidates]), self.cutoff_day)
        different = (self.cache["tab"][anchors] != self.cache["tab"][candidates]) | (day != candidate_day)
        if different.any():
            if self.history is None:
                self.history = TrainingHistory(self.cache, self.authors)
            for d in np.unique(day[different]):
                if d != self.snapshot_day:
                    self.snapshot = self.history.snapshot(d)
                    self.snapshot_day = d
                take = different & (day == d)
                result[take] = self.history.features(self.snapshot, self.cache["tab"][anchors[take]],
                                                     self.cache["video"][candidates[take]])
        return result

    def author_seen(self, anchors, candidates=None):
        return self.lookup(anchors, candidates)[:, 3] > 0


def summarize_training(cache, features, day, cutoff):
    train = cache["train"]
    rows = train[day[train] >= cutoff - 3]
    f = features[rows].astype(np.float64)
    y = cache["label"][rows]
    covered = f[:, 3] > 0
    rare = cache["video_embedding_id"][cache["video"][rows]] == 1
    base = 1 / (1 + np.exp(-f[:, :2].sum(axis=1)))
    revised = 1 / (1 + np.exp(-f[:, :3].sum(axis=1)))
    report = {}
    for name, cohort in (("all", np.ones(len(rows), bool)), ("other_video_by_author", covered),
                         ("rare_with_other_video_by_author", rare & covered)):
        report[name] = {"n": int(cohort.sum()), "tag_context_log_loss": float(log_loss(y[cohort], base[cohort])),
                        "with_author_log_loss": float(log_loss(y[cohort], revised[cohort])),
                        "tag_context_auc": float(roc_auc_score(y[cohort], base[cohort])),
                        "with_author_auc": float(roc_auc_score(y[cohort], revised[cohort]))}
    lo, hi = np.quantile(f[covered, 2], [.25, .75])
    for name, selected in (("low_author_lift", covered & (f[:, 2] <= lo)),
                           ("high_author_lift", covered & (f[:, 2] >= hi))):
        report[name] = {"n": int(selected.sum()), "mean_context_prediction": float(base[selected].mean()),
                        "observed_long_rate": float(y[selected].mean())}
    return report


def prepare(cache, catalog_path, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "creator"
        stage.mkdir()
        authors = read_authors(catalog_path, len(cache["video_duration"]))
        np.save(stage / "authors.npy", authors)
        history = TrainingHistory(cache, authors)
        day = local_day(cache["time_ms"])
        cutoff = int(day[cache["validation"]].min())
        if int(day[cache["train"]].max()) >= cutoff:
            raise ValueError("Train and validation local dates overlap")
        day = np.minimum(day, cutoff)
        features = np.lib.format.open_memmap(stage / "features.npy", mode="w+", dtype="float32",
                                             shape=(len(day), len(FEATURE_NAMES)))
        for d in np.unique(day):
            snapshot = history.snapshot(d)
            rows = np.flatnonzero(day == d)
            for start in range(0, len(rows), 125_000):
                batch = rows[start:start + 125_000]
                features[batch] = history.features(snapshot, cache["tab"][batch], cache["video"][batch])
            del snapshot
            print(f"Completed as-of day {d}: {len(rows):,} rows", flush=True)
        features.flush()
        for start in range(0, len(day), 125_000):
            view = features[start:start + 125_000]
            if not np.isfinite(view).all() or np.any((view[:, 3] == 0) & (view[:, 2] != 0)):
                raise ValueError("Invalid creator feature values")
        del view
        first_day = np.flatnonzero(day == day.min())
        if np.any(features[first_day] != 0):
            raise ValueError("The first training date saw future feedback")
        training_diagnostic = summarize_training(cache, features, day, cutoff)
        coverage = {}
        for name in ("train", "val_sample"):
            rows = cache[name]
            seen = features[rows, 3] > 0
            rare = cache["video_embedding_id"][cache["video"][rows]] == 1
            coverage[name] = {"count": len(rows), "covered": int(seen.sum()), "rare_count": int(rare.sum()),
                              "rare_covered": int((rare & seen).sum())}
        del features
        manifest = {"cache_sha256": cache["manifest_sha256"], "cache_arrays_sha256": cache_fingerprint(cache),
                    "catalog_sha256": file_digest(catalog_path), "feature_names": FEATURE_NAMES,
                    "files_sha256": {name: file_digest(stage / name) for name in ("features.npy", "authors.npy")},
                    "prior_pseudocount": PRIOR_COUNT, "duration_cuts_seconds": DURATION_CUTS.tolist(),
                    "validation_cutoff_day": cutoff, "coverage": coverage,
                    "training_last_three_local_days": training_diagnostic,
                    "design": "All four inputs use only training exposures whose playback ended strictly before the anchor's local midnight (UTC+8). All validation rows use the first validation midnight. Context and tag rates use 32 pseudo-exposures at their parent rates. Author support excludes the candidate video. Author lift compares observed and expected long views on other videos by the same author, with the expected total calculated from those exposures' page, duration bin and exact tag combination; 32 pseudo-exposures shrink the lift toward zero."}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        stage.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    cache = {p.stem: np.load(p, mmap_mode="r") for p in args.cache.glob("*.npy")}
    cache["manifest_sha256"] = file_digest(args.cache / "manifest.json")
    result = prepare(cache, args.catalog, args.output)
    print(json.dumps(result["coverage"]), flush=True)
