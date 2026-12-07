"""Personal responses to a creator's other videos, as of each recommendation."""

import numpy as np
from scipy.special import expit

from diagnose_personal_creator_1k import earlier_totals


class PersonalCreatorHistory:
    """Return [smoothed personal long-view residual, exposure count, long-view count]."""

    def __init__(self, original, cache, historical_evidence, *, later_evidence=None):
        self.cache = cache
        self.authors = historical_evidence.authors
        self.sources = [(original, historical_evidence, None)]
        if cache is not original:
            if later_evidence is None:
                raise ValueError("Scoring a later window requires its frozen creator evidence.")
            # make_window carries a few original rows per user for STCA. Take the
            # entire original history exactly once and add only genuinely later rows.
            self.sources.append((cache, later_evidence, int(original["time_ms"].max()) + 1))
        for source, _, _ in self.sources:
            users = source["user"]
            if np.any(users[1:] < users[:-1]):
                raise ValueError("Expected streaming histories sorted by user, then exposure time.")

    def _user_history(self, user, last_query):
        videos, pages, ready_times, outcomes, residuals = [], [], [], [], []
        for source, evidence, start_time in self.sources:
            users = source["user"]
            lo, hi = users.searchsorted([user, user + 1])
            times = source["time_ms"][lo:hi]
            begin = 0 if start_time is None else times.searchsorted(start_time)
            end = times.searchsorted(last_query)
            if end <= begin:
                continue
            rows = np.arange(lo + begin, lo + end)
            play = source["play_ms"][rows]
            valid = np.isfinite(play) & (play >= 0) & (source["time_ms"][rows] + play < last_query)
            rows = rows[valid]
            if not len(rows):
                continue
            available = evidence.lookup(rows, rows)
            expected = expit(available[:, :3].sum(axis=1).astype(float))
            y = source["label"][rows]
            videos.append(source["video"][rows])
            pages.append(source["tab"][rows])
            ready_times.append(source["time_ms"][rows] + np.floor(play[valid]).astype(np.int64))
            outcomes.append(y)
            residuals.append(y - expected)
        if not videos:
            return None
        return tuple(np.concatenate(parts) for parts in (videos, pages, ready_times, outcomes, residuals))

    def lookup(self, anchors, candidates=None):
        """Score alternate candidates at the anchor user's timestamp and page."""
        anchors = np.asarray(anchors)
        candidates = anchors if candidates is None else np.asarray(candidates)
        if anchors.ndim != 1 or candidates.shape != anchors.shape:
            raise ValueError("Expected aligned one-dimensional anchors and candidates.")
        result = np.zeros((len(anchors), 3), dtype=np.float64)
        if not len(anchors):
            return result
        for rows in (anchors, candidates):
            if rows.dtype.kind not in "iu" or np.any(rows < 0) or np.any(rows >= len(self.cache["video"])):
                raise IndexError("Query rows must be valid exposure indices.")
        by_user = self.cache["user"][anchors]
        order = np.argsort(by_user, kind="stable")
        sorted_users = by_user[order]
        boundaries = np.r_[0, np.flatnonzero(sorted_users[1:] != sorted_users[:-1]) + 1, len(order)]
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            positions = order[lo:hi]
            anchor = anchors[positions]
            when = self.cache["time_ms"][anchor]
            history = self._user_history(int(sorted_users[lo]), when.max())
            if history is None:
                continue
            videos, pages, ready, outcomes, residuals = history
            target = self.cache["video"][candidates[positions]]
            author = self.authors[target]
            values = np.column_stack((np.ones(len(videos)), outcomes, residuals))
            personal = (earlier_totals(self.authors[videos], ready, values, author, when)
                        - earlier_totals(videos, ready, values, target, when))
            personal[author == 0] = 0
            count, positive, residual_sum = personal.T
            if np.any((count < 0) | (positive < 0) | (positive > count)):
                raise ValueError("Inconsistent other-video creator history.")
            page_stats = earlier_totals(pages, ready, values, self.cache["tab"][anchor], when)
            page_residual = page_stats[:, 2] / (page_stats[:, 0] + 16)
            signal = (residual_sum - count * page_residual) / (count + 3)
            # A null history must reproduce baseline scores exactly, even if
            # subtracting two floating-point prefix sums left roundoff noise.
            result[positions] = np.column_stack((np.where(count > 0, signal, 0.), count, positive))
        return result
