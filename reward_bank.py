"""Replay-owned references for discounting truncation near underestimated rewards."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from rssm import RSSM


@dataclass(frozen=True)
class RewardBankConfig:
    capacity: int = 256
    loss_quantile: float = 0.95
    radius_quantile: float = 0.05
    ema_decay: float = 0.99
    k: int = 3
    discount_factor: float = 1.25
    matcher: str = "knn"
    loss_scale_ratio: float = 1.0
    distance_input: str = "deter"

    @classmethod
    def from_settings(cls, settings):
        if settings is None:
            return None
        enabled = settings.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("reward_bank.enabled must be boolean")
        if not enabled:
            return None
        cfg = cls(**{key: value for key, value in settings.items() if key != "enabled"})
        if any(type(n) is not int for n in (cfg.k, cfg.capacity)) or not 1 <= cfg.k <= cfg.capacity:
            raise ValueError("reward_bank requires 1 <= k <= capacity (integers)")
        if cfg.matcher not in ("knn", "kde"):
            raise ValueError("reward_bank.matcher must be knn or kde")
        if cfg.distance_input not in ("deter", "feature"):
            raise ValueError("reward_bank.distance_input must be deter or feature")
        if cfg.matcher == "kde" and cfg.capacity < 3:
            raise ValueError("reward_bank.matcher=kde requires capacity >= 3")
        for name in ("loss_quantile", "radius_quantile", "ema_decay", "discount_factor", "loss_scale_ratio"):
            v = getattr(cfg, name)
            if type(v) not in (int, float) or not math.isfinite(v):
                raise ValueError(f"reward_bank.{name} must be a finite number")
        if not 0 <= cfg.loss_quantile <= 1 or not 0 <= cfg.radius_quantile <= 1:
            raise ValueError("reward_bank quantiles must be in [0, 1]")
        if not 0 <= cfg.ema_decay < 1 or cfg.discount_factor < 1:
            raise ValueError("reward_bank requires 0 <= ema_decay < 1 and discount_factor >= 1")
        if cfg.loss_scale_ratio < 1:
            raise ValueError("reward_bank.loss_scale_ratio must be >= 1")
        return cfg


def _squared_distances(query, keys):
    # Both inputs are normalized. Keep the norms explicit to support zero latents.
    return (query.square().sum(-1, keepdim=True) + keys.square().sum(-1) - 2 * (query @ keys.T)).clamp_min(0)


def loss_scales(losses, ratio):
    """Bound the widest/narrowest scale ratio; tied losses get the same midrank."""
    if losses.numel() <= 1 or ratio == 1:
        return torch.ones_like(losses)
    smaller = (losses[:, None] > losses).sum(1)
    tied = (losses[:, None] == losses).sum(1)
    rank = (smaller + 0.5 * (tied - 1)) / (len(losses) - 1)
    return ratio ** (rank - 0.5)


def kde_bandwidth(keys):
    """Median distance to the third other key (second other key for a bank of three)."""
    with torch.autocast(device_type=keys.device.type, enabled=False):
        distances = _squared_distances(keys, keys)
        distances.fill_diagonal_(torch.inf)
        kth = min(3, len(keys) - 1)
        neighbor = distances.topk(kth, largest=False).indices[:, -1]
        # Direct subtraction gives identical keys exactly zero bandwidth.
        return (keys - keys[neighbor]).norm(dim=1).quantile(0.5)


def _scaled_query_distances_sq(query, keys, valid, widths):
    with torch.autocast(device_type=query.device.type, enabled=False):
        q = F.normalize(query.detach().float(), dim=-1)
        sq = _squared_distances(q, keys)
        if widths is not None:
            sq = sq / widths.square()
        return sq.masked_fill(~valid, torch.inf)


def neighbor_distance(query, keys, valid, k, widths=None):
    """RMS of the k smallest effective distances, excluding padding."""
    sq = _scaled_query_distances_sq(query, keys, valid, widths)
    return sq.topk(k, largest=False).values.mean(-1).sqrt()


def match_score(query, keys, valid, config, widths=None):
    """Return a k-NN RMS distance or a full-bank Gaussian log mean for each query."""
    if config.matcher == "knn":
        return neighbor_distance(query, keys, valid, config.k, widths)
    sq = _scaled_query_distances_sq(query, keys, valid, widths)
    return (-0.5 * sq).logsumexp(-1) - valid.sum().clamp_min(1).float().log()


@torch.no_grad()
def discount_reward_prefix(scores, arrival_deter, view, config):
    """Match [B*T, H, D] arrival vectors (deter or feature) and discount the incoming transition scores."""
    keys, valid, threshold, *widths = view
    score = match_score(arrival_deter, keys, valid, config, *widths)
    hits = score <= threshold if config.matcher == "knn" else score >= threshold
    hits = hits & torch.isfinite(score)
    # A position is protected if it or any subsequent position is a hit.
    steps = torch.arange(hits.shape[1], device=hits.device)
    last_hit = torch.where(hits, steps, -1).amax(dim=1, keepdim=True)
    prefix = steps <= last_hit
    return torch.where(prefix.unsqueeze(-1), scores / config.discount_factor, scores), hits


def window_representatives(windows, refs, priority):
    """One representative per consecutive eligible segment. Ties keep the first frame."""
    for window in windows:
        best = None
        previous = None
        for idx in window:
            _, slot, generation = refs[idx]
            contiguous = previous == (slot, generation - 1)
            if not contiguous or priority[idx] == -math.inf:
                if best is not None:
                    yield best
                best = None
            if priority[idx] != -math.inf and (best is None or priority[idx] > priority[best]):
                best = idx
            previous = slot, generation
        if best is not None:
            yield best


class RewardBank:
    def __init__(self, config):
        self.config = config
        self._entries = {}  # FIFO: (storage time, environment slot, write generation) -> current reward CE
        self.loss_threshold = None
        self.threshold = None
        self.widths = None
        self.bandwidth = None
        self.updates = 0
        self.overwritten = 0

    @property
    def refs(self):
        return list(self._entries)

    @property
    def radius(self):
        return self.threshold if self.config.matcher == "knn" else None

    @property
    def min_entries(self):
        return 3 if self.config.matcher == "kde" else self.config.k

    def _prune(self, storage):
        if self._entries:
            generation = storage["_generation"]
            times, slots, expected = torch.tensor(self.refs, device=generation.device).T
            alive = (generation[times, slots] == expected).tolist()
            if not all(alive):
                self.overwritten += len(alive) - sum(alive)
                self._entries = {ref: ce for (ref, ce), ok in zip(self._entries.items(), alive) if ok}
                self.widths = self.bandwidth = None
        if len(self._entries) < self.min_entries:
            self.threshold = None

    def _keys(self, storage, device):
        deter = storage["deter"]
        dim = deter.shape[-1]
        if self.config.distance_input == "feature":
            dim += math.prod(storage["stoch"].shape[-2:])
        keys = torch.zeros(self.config.capacity, dim, device=device, dtype=torch.float32)
        n = len(self._entries)
        if n:
            times, slots, _ = torch.tensor(self.refs, device=deter.device).T
            vectors = deter[times, slots]
            if self.config.distance_input == "feature":
                vectors = RSSM.get_feat(storage["stoch"][times, slots], vectors)
            keys[:n] = F.normalize(vectors.to(device=device, dtype=torch.float32), dim=-1)
        valid = torch.arange(self.config.capacity, device=device) < n
        return keys, valid

    def _prepare_widths(self, keys):
        if self.config.matcher == "knn" and self.config.loss_scale_ratio == 1:
            return None  # Legacy k-NN view and distance calculation.
        if self.widths is None:
            n = len(self._entries)
            self.widths = keys.new_ones(self.config.capacity)
            scales = loss_scales(keys.new_tensor(list(self._entries.values())), self.config.loss_scale_ratio)
            if self.config.matcher == "kde" and n >= self.min_entries:
                bandwidth = kde_bandwidth(keys[:n])
                if (torch.isfinite(bandwidth) & (bandwidth > 0)).item():
                    self.bandwidth = bandwidth
                    scales = scales * bandwidth
                else:
                    self.threshold = None
            self.widths[:n] = scales
        return self.widths

    @torch.no_grad()
    def view(self, storage, device):
        self._prune(storage)
        keys, valid = self._keys(storage, device)
        widths = self._prepare_widths(keys)
        disabled = -1.0 if self.config.matcher == "knn" else torch.inf
        threshold = self.threshold if self.threshold is not None else keys.new_tensor(disabled)
        view = (keys, valid, threshold)
        return view if widths is None else (*view, widths)

    def _smooth(self, previous, value):
        return value if previous is None else previous.lerp(value, 1 - self.config.ema_decay)

    @torch.no_grad()
    def maintain(self, storage, index, get_feat, reward_head, device):
        """After latent writeback, score each distinct stored row once with the updated head."""
        self._prune(storage)  # 如果buffer中的某一feature被覆写了，那reward bank也要去除、修剪（prune）之
        coords = torch.stack(index, dim=-1).to(storage.device)
        old_count = len(self._entries)
        old = coords.new_tensor(self.refs).reshape(-1, 3)[:, :2]
        unique, inverse = torch.cat((old, coords.reshape(-1, 2))).unique(dim=0, return_inverse=True)
        times, slots = unique.T
        generation = storage["_generation"][times, slots]
        refs = torch.cat((unique, generation[:, None]), dim=1).tolist()
        batch_ids = inverse[old_count:].reshape(coords.shape[:2]).to(device)
        # Reserve entire sequences for negative radius calibration. With B=1 alternate updates.
        batch_size = batch_ids.shape[0]
        split = batch_size - max(1, batch_size // 4) if batch_size > 1 else int(self.updates % 2 == 0)
        admission = batch_ids[:split]
        eligible = ~storage["is_first"][times, slots].reshape(-1).bool()
        for flag in ("is_branch", "is_recon"):
            if flag in storage.keys():
                eligible &= ~storage[flag][times, slots].reshape(-1).bool()
        if "_ready" in storage.keys():
            eligible &= storage["_ready"][times, slots].reshape(-1).bool()
        deter = storage["deter"][times, slots].to(device)
        feat = get_feat(storage["stoch"][times, slots].to(device), deter)
        target = storage["reward"][times, slots].reshape(-1, 1).to(device=device, dtype=torch.float32)
        distribution = reward_head(feat.float())
        loss = -distribution.log_prob(target)
        error = (target - distribution.mode()).flatten()
        eligible = eligible.to(device) & torch.isfinite(loss) & torch.isfinite(error) & torch.isfinite(feat).all(-1)

        admission_ids = admission.unique()
        ordinary_loss = loss[admission_ids[eligible[admission_ids]]]
        if ordinary_loss.numel():
            threshold = torch.quantile(ordinary_loss, self.config.loss_quantile)
            self.loss_threshold = self._smooth(self.loss_threshold, threshold)
        accepted = eligible & (error > 0)
        if self.loss_threshold is None:
            accepted = torch.zeros_like(accepted)
        else:
            accepted &= loss > self.loss_threshold
        priority = error.masked_fill(~accepted, -torch.inf).tolist()
        fifo = {ref: idx for ref, idx in zip(self._entries, inverse[:old_count].tolist()) if priority[idx] != -math.inf}
        cleaned = old_count - len(fifo)
        for idx in window_representatives(admission.tolist(), refs, priority):
            fifo.setdefault(tuple(refs[idx]), idx)
        kept = list(fifo)[-self.config.capacity :]
        self._entries = dict(zip(kept, loss[[fifo[ref] for ref in kept]].tolist()))
        self.widths = self.bandwidth = None

        # Remove overlap with admission windows and bank rows before using calibration negatives.
        negative = eligible & ~accepted
        negative[admission_ids] = False
        negative[inverse[:old_count].to(device)] = False
        cal_ids = batch_ids[split:].unique()
        cal_ids = cal_ids[negative[cal_ids]]
        if len(kept) < self.min_entries:
            self.threshold = None
        else:
            keys, valid = self._keys(storage, device)
            widths = self._prepare_widths(keys)
            knn = self.config.matcher == "knn"
            if cal_ids.numel() >= self.min_entries and (knn or self.bandwidth is not None):
                calibration = feat if self.config.distance_input == "feature" else deter
                scores = match_score(calibration[cal_ids], keys, valid, self.config, widths)
                quantile = self.config.radius_quantile if knn else 1 - self.config.radius_quantile
                self.threshold = self._smooth(self.threshold, torch.quantile(scores, quantile))
        self.updates += 1
        overwritten, self.overwritten = self.overwritten, 0
        metrics = {
            "reward_bank/size": len(kept),
            "reward_bank/loss_threshold": self.loss_threshold if self.loss_threshold is not None else 0.0,
            "reward_bank/overwritten": overwritten,
            "reward_bank/cleaned": cleaned,
        }
        if self.config.matcher == "knn":
            metrics["reward_bank/radius"] = self.threshold if self.threshold is not None else -1.0
        else:
            metrics["reward_bank/kde_bandwidth"] = self.bandwidth if self.bandwidth is not None else 0.0
            if self.threshold is not None:
                metrics["reward_bank/kde_log_threshold"] = self.threshold
        return metrics
