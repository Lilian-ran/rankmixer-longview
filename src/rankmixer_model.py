"""A small dense RankMixer for KuaiRand long-view prediction."""

import torch
from torch import Tensor, nn


def batch_inputs(rows: list[dict], *, use_history_feedback: bool = False, history_length: int = 2,
                 split_watch_feedback: bool = False) -> dict[str, Tensor]:
    """Pack exposure-time fields. Zero is padding in the video embedding table."""
    if history_length < 1:
        raise ValueError("history_length must be positive.")
    history = []
    feedback = []
    durations = []
    for row in rows:
        recent = [video_id + 1 for video_id in row["recent_exposed_video_ids"][-history_length:]]
        history.append([0] * (history_length - len(recent)) + recent)
        if use_history_feedback:
            states = row["recent_feedback_ids"][-history_length:]
            if len(states) != len(recent) or any(state not in range(4 if split_watch_feedback else 3) for state in states):
                raise ValueError("Expected one feedback state (0, 1, or 2) for each recent video.")
            feedback.append([0] * (history_length - len(states)) + list(states))
        duration = row["video_duration_ms"]
        durations.append([duration / 1000 if duration is not None else 0, float(duration is None)])
    packed = {
        "user_ids": torch.tensor([row["user_id"] for row in rows], dtype=torch.long),
        "video_ids": torch.tensor([row["video_id"] + 1 for row in rows], dtype=torch.long),
        "tab_ids": torch.tensor([row["tab"] for row in rows], dtype=torch.long),
        "history_ids": torch.tensor(history, dtype=torch.long),
        "duration_features": torch.tensor(durations, dtype=torch.float32),
    }
    if use_history_feedback:
        packed["history_feedback_ids"] = torch.tensor(feedback, dtype=torch.long)
    return packed


class RankMixerBlock(nn.Module):
    def __init__(self, token_count: int, width: int, ffn_multiplier: int = 2):
        super().__init__()
        if width % token_count:
            raise ValueError("Token width must be divisible by the number of tokens.")
        self.mix_norm = nn.LayerNorm(width)
        self.ffns = nn.ModuleList(
            nn.Sequential(nn.Linear(width, ffn_multiplier * width), nn.GELU(), nn.Linear(ffn_multiplier * width, width))
            for _ in range(token_count)
        )
        self.ffn_norm = nn.LayerNorm(width)
        self.sharing = "independent"

    def configure_sharing(self, mode):
        if mode == "independent":
            return
        if mode not in {"shared", "centered"} or self.sharing != "independent":
            raise ValueError("Expected a new independent block and a known sharing mode")
        count = len(self.ffns)
        self.sharing = mode
        self.ffns = nn.ModuleList([self.ffns[0]])
        if mode == "centered":
            self.weight_offsets = nn.ParameterList()
            self.bias_offsets = nn.ParameterList()
            for layer in (self.ffns[0][0], self.ffns[0][2]):
                self.weight_offsets.append(nn.Parameter(layer.weight.new_zeros(count, *layer.weight.shape)))
                self.bias_offsets.append(nn.Parameter(layer.bias.new_zeros(count, *layer.bias.shape)))

    def centered_parameters(self, stage, group):
        layer = self.ffns[0][2 * stage]
        weight = layer.weight * (1 + self.weight_offsets[stage][group])
        bias = layer.bias + self.bias_offsets[stage][group]
        return weight, bias

    @torch.no_grad()
    def fold_center(self):
        import copy
        if self.sharing != "centered":
            raise ValueError("Only a centered block can be folded")
        layers = nn.ModuleList()
        for group in range(len(self.weight_offsets[0])):
            branch = copy.deepcopy(self.ffns[0])
            for stage in (0, 1):
                weight, bias = self.centered_parameters(stage, group)
                branch[2 * stage].weight.copy_(weight)
                branch[2 * stage].bias.copy_(bias)
            layers.append(branch)
        self.ffns = layers
        del self.weight_offsets, self.bias_offsets
        self.sharing = "independent"

    def forward(self, tokens: Tensor) -> Tensor:
        batch, count, width = tokens.shape
        # Each output token receives the same-numbered head from every input token.
        heads = tokens.reshape(batch, count, count, width // count)
        mixed = heads.transpose(1, 2).reshape(batch, count, width)
        combined = self.mix_norm(tokens + mixed)
        if self.sharing == "shared":
            updates = self.ffns[0](combined)
        elif self.sharing == "centered":
            branches = []
            for i in range(count):
                hidden = nn.functional.linear(combined[:, i], *self.centered_parameters(0, i))
                branches.append(nn.functional.linear(nn.functional.gelu(hidden), *self.centered_parameters(1, i)))
            updates = torch.stack(branches, dim=1)
        else:
            updates = torch.stack([ffn(combined[:, i]) for i, ffn in enumerate(self.ffns)], dim=1)
        return self.ffn_norm(combined + updates)


class TargetHistoryAttention(nn.Module):
    """Two rounds of candidate-to-history attention with oldest/newest position anchors."""

    def __init__(self, width: int, timing: str = "original"):
        super().__init__()
        if timing not in {"original", "elapsed", "interest"}:
            raise ValueError("Unknown STCA timing mode")
        self.timing = timing
        self.position = nn.Parameter(torch.empty(2, width))
        nn.init.normal_(self.position, std=0.02)
        self.attention = nn.ModuleList(
            nn.MultiheadAttention(width, 4, batch_first=True) for _ in range(2)
        )
        self.queries = nn.ModuleList(
            nn.Sequential(nn.Linear(width * depth, width), nn.SiLU(), nn.LayerNorm(width))
            for depth in (1, 2)
        )
        self.output = nn.Linear(3 * width, width, bias=False)
        nn.init.zeros_(self.output.weight)
        if timing != "original":
            self.elapsed_embedding = nn.Embedding.from_pretrained(torch.zeros(6, width), freeze=False)
        if timing == "interest":
            with torch.random.fork_rng(devices=[]):
                self.recent_projection = nn.Linear(width, width, bias=False)
            nn.init.zeros_(self.recent_projection.weight)

    def forward(self, candidate: Tensor, events: Tensor, history_ids: Tensor,
                history_time_ms: Tensor | None = None, anchor_time_ms: Tensor | None = None,
                feedback: Tensor | None = None) -> Tensor:
        valid = history_ids.ne(0)
        present = valid.any(dim=1, keepdim=True)
        # Allow a finite attention operation on empty rows, then zero their residual.
        padding = ~valid & present
        if history_time_ms is not None:
            # The cache is sorted oldest to newest. Rows from one timestamp share a position.
            starts = valid.clone()
            starts[:, 1:] &= history_time_ms[:, 1:].ne(history_time_ms[:, :-1])
            rank = starts.cumsum(dim=1)
            groups = rank[:, -1:]
            fraction = (1 - (groups - rank) / (groups - 1).clamp_min(1)).clamp_min(0)
            position = torch.lerp(self.position[0], self.position[1], fraction.to(events.dtype).unsqueeze(-1))
        elif history_ids.shape[1] == 2:
            position = self.position
        else:
            # Rank the observed events between the same learned endpoints at every length.
            count = valid.sum(dim=1, keepdim=True)
            newer_events = count - valid.cumsum(dim=1)
            fraction = (1 - newer_events / (count - 1).clamp_min(1)).clamp_min(0)
            position = torch.lerp(self.position[0], self.position[1], fraction.to(events.dtype).unsqueeze(-1))
        keys = events + position
        values = keys
        query_candidate = candidate
        if self.timing != "original":
            if anchor_time_ms is None or history_time_ms is None:
                raise ValueError("Elapsed-time attention requires exposure timestamps")
            elapsed = anchor_time_ms[:, None] - history_time_ms
            cutoffs = elapsed.new_tensor([60_000, 300_000, 1_800_000, 7_200_000, 86_400_000])
            buckets = torch.bucketize(elapsed.contiguous(), cutoffs)
            keys = keys + self.elapsed_embedding(buckets)
            if self.timing == "interest":
                if feedback is None:
                    raise ValueError("Recent-interest queries require observed feedback")
                recent = valid & (elapsed > 0) & (elapsed <= 1_800_000) & (feedback != 0)
                weights = recent.to(events.dtype)
                pooled = (events * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp_min(1)
                query_candidate = candidate + self.recent_projection(pooled)
        summaries = [candidate]
        for query_layer, attention in zip(self.queries, self.attention):
            query = query_layer(torch.cat([query_candidate, *summaries[1:]], dim=-1)).unsqueeze(1)
            summary, _ = attention(query, keys, values, key_padding_mask=padding, need_weights=False)
            summaries.append(summary.squeeze(1))
        return self.output(torch.cat(summaries, dim=-1)) * present


class RankMixer(nn.Module):
    """Four feature groups, one mixing block, and one long-view logit per row."""

    def __init__(self, num_users: int, num_videos: int, width: int = 16, *, use_history_feedback: bool = False,
                 history_method: str = "original", tag_table: Tensor | None = None, history_length: int = 2,
                 tag_combinations: Tensor | None = None, split_watch_feedback: bool = False,
                 timing: str = "original", metadata_size: int = 0, ffn_multiplier: int = 2):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, width)
        self.video_embedding = nn.Embedding(num_videos + 1, width, padding_idx=0)
        self.tab_embedding = nn.Embedding(15, width)
        self.candidate_projection = nn.Linear(width + 2, width)
        self.metadata_embedding = (nn.Embedding.from_pretrained(torch.zeros(metadata_size, width),
                                                                 freeze=False, padding_idx=0)
                                   if metadata_size else None)
        self.history_projection = nn.Linear(2 * width, width)
        self.block = RankMixerBlock(4, width, ffn_multiplier)
        self.output = nn.Linear(width, 1)
        # At initialization (and for unknown feedback) each multiplier is one.
        if split_watch_feedback and not use_history_feedback:
            raise ValueError("Splitting watch feedback requires history feedback.")
        self.split_watch_feedback = split_watch_feedback
        state_count = 4 if split_watch_feedback else 3
        self.feedback_scale = (
            nn.Embedding.from_pretrained(torch.zeros(state_count, width), freeze=False, padding_idx=0)
            if use_history_feedback else None
        )
        self.history_method = history_method
        self.history_length = history_length
        if history_length < 1 or (history_length != 2 and history_method not in {"tag_only", "stca"}):
            raise ValueError("Expected a positive history length, with variable lengths supported for tag_only and stca.")
        if history_method not in {"original", "tag_only", "overlap", "stca"}:
            raise ValueError(f"Unknown history method: {history_method}")
        if tag_combinations is not None and (tag_table is not None or history_method not in {"tag_only", "stca"}):
            raise ValueError("Tag combinations require a tag-only or STCA model with externally supplied tag codes.")
        self.register_buffer("tag_combinations", tag_combinations)
        if history_method != "original":
            tags = tag_combinations if tag_combinations is not None else tag_table
            if (tags is None or tags.ndim != 2 or tags.numel() == 0 or tags.dtype != torch.long
                    or tags.min() < 0 or tags[0].any()):
                raise ValueError("Expected padded, nonnegative category IDs with zero reserved for missing tags.")
            if tag_table is not None and tag_table.shape[0] != num_videos + 1:
                raise ValueError("The video-to-tag table must contain one row per encoded video ID.")
            self.register_buffer("tag_table", tag_table)
            # Keep the existing model's random state for minibatch shuffling.
            with torch.random.fork_rng(devices=[]):
                self.tag_embedding = nn.Embedding(int(tags.max()) + 1, width, padding_idx=0)
                if history_method == "overlap":
                    # Per slot and observed feedback state, apply a residual only on a real match.
                    self.overlap_effect = nn.Parameter(torch.zeros(2, state_count, width))
                elif history_method == "stca":
                    self.stca = TargetHistoryAttention(width, timing)

    def _tag_mean(self, tags: Tensor) -> Tensor:
        count = tags.ne(0).sum(dim=-1, keepdim=True).clamp_min(1)
        return self.tag_embedding(tags).sum(dim=-2) / count

    def forward(self, user_ids: Tensor, video_ids: Tensor, tab_ids: Tensor,
                history_ids: Tensor, duration_features: Tensor, history_feedback_ids: Tensor | None = None, *,
                history_time_ms: Tensor | None = None, candidate_tag_codes: Tensor | None = None,
                history_tag_codes: Tensor | None = None, anchor_time_ms: Tensor | None = None,
                candidate_metadata: Tensor | None = None) -> Tensor:
        if history_ids.ndim != 2 or history_ids.shape[1] != self.history_length:
            raise ValueError(f"Expected {self.history_length} right-aligned history slots per sample.")
        if history_time_ms is not None and (history_time_ms.shape != history_ids.shape
                                            or self.history_method not in {"tag_only", "stca"}):
            raise ValueError("Timestamp grouping requires aligned history times and a tag-only or STCA model.")
        # Log seconds and a separate missing flag accompany the candidate's ID.
        duration = torch.cat([duration_features[:, :1].log1p(), duration_features[:, 1:]], dim=1)
        candidate_video = self.video_embedding(video_ids)
        history_videos = self.video_embedding(history_ids)
        if self.tag_combinations is not None:
            if (candidate_tag_codes is None or candidate_tag_codes.shape != video_ids.shape
                    or history_tag_codes is None or history_tag_codes.shape != history_ids.shape):
                raise ValueError("Expected one tag combination code per candidate and history item.")
            # Rare items can share an ID embedding while keeping their own content tags.
            means = self._tag_mean(self.tag_combinations)
            candidate_video = candidate_video + means[candidate_tag_codes]
            history_videos = history_videos + means[history_tag_codes]
        elif self.history_method != "original":
            candidate_tags = self.tag_table[video_ids]
            history_tags = self.tag_table[history_ids]
            candidate_video = candidate_video + self._tag_mean(candidate_tags)
            history_videos = history_videos + self._tag_mean(history_tags)
        if self.metadata_embedding is not None:
            if candidate_metadata is None:
                raise ValueError("Candidate metadata is required for this checkpoint")
            candidate_video = candidate_video + self.metadata_embedding(candidate_metadata).sum(dim=1)
        candidate = self.candidate_projection(torch.cat([candidate_video, duration], dim=1))
        if self.feedback_scale is not None:
            if history_feedback_ids is None:
                raise ValueError("The feedback-enabled model needs history_feedback_ids.")
            history_videos = history_videos * (1 + self.feedback_scale(history_feedback_ids))
        if history_time_ms is not None:
            valid = history_ids.ne(0)
            latest = valid & history_time_ms.eq(history_time_ms[:, -1:])
            weights = torch.stack((valid & ~latest, latest), dim=1).to(history_videos.dtype)
            weights = weights / weights.sum(dim=2, keepdim=True).clamp_min(1)
            pooled_history = torch.bmm(weights, history_videos).flatten(start_dim=1)
        elif self.history_length == 2:
            pooled_history = history_videos.flatten(start_dim=1)
        else:
            # The last event is kept separate just as it was in the two-slot model.
            # Padding embeddings are zero, so only observed older events contribute.
            older_count = history_ids[:, :-1].ne(0).sum(dim=1, keepdim=True).clamp_min(1)
            older_mean = history_videos[:, :-1].sum(dim=1) / older_count
            pooled_history = torch.cat([older_mean, history_videos[:, -1]], dim=1)
        history = self.history_projection(pooled_history)
        if self.history_method == "overlap":
            # Zero padding and missing tags never count as a shared category.
            target_tags = candidate_tags[:, None, :, None]
            matches = ((target_tags == history_tags.unsqueeze(-2)) & target_tags.ne(0)).any(dim=(-2, -1))
            states = history_feedback_ids if self.feedback_scale is not None else torch.zeros_like(history_ids)
            positions = torch.arange(2, device=history_ids.device)
            effect = self.overlap_effect[positions, states]
            history = history + (effect * matches.unsqueeze(-1)).sum(dim=1)
        elif self.history_method == "stca":
            history = history + self.stca(candidate, history_videos, history_ids, history_time_ms,
                                          anchor_time_ms, history_feedback_ids)
        tokens = torch.stack([self.user_embedding(user_ids), candidate, history, self.tab_embedding(tab_ids)], dim=1)
        return self.output(self.block(tokens).mean(dim=1)).squeeze(-1)
