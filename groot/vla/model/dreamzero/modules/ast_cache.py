"""Attention Sharing across Timesteps (AST) cache for the causal-chunk DiT.

AST is one of the three compression techniques in DiTFastAttn
(https://arxiv.org/abs/2406.08552). It caches the raw self-attention output per
(block, cfg_branch) and reuses it on denoising steps designated by a share
schedule, instead of recomputing the attention.

This is a baseline implementation: the share schedule is static (env-var
driven) rather than picked by offline calibration. The cache keeps only the
most-recent entry per (block_idx, cfg_branch) — older entries are discarded on
put — because all "share" steps read the most-recent computed entry.
"""

from __future__ import annotations

import torch


class ASTCache:
    def __init__(self, num_blocks: int, num_steps: int, share_schedule: set[int]):
        self.num_blocks = num_blocks
        self.num_steps = num_steps
        self.share_schedule: set[int] = set(share_schedule)
        self._store: dict[tuple[int, int], tuple[int, torch.Tensor]] = {}
        self.n_compute: int = 0
        self.n_share: int = 0

    def should_share(self, block_idx: int, step_idx: int, cfg_branch: int) -> bool:
        if step_idx is None or step_idx < 0:
            return False
        if step_idx not in self.share_schedule:
            return False
        return (block_idx, cfg_branch) in self._store

    def get(self, block_idx: int, cfg_branch: int) -> torch.Tensor:
        _, tensor = self._store[(block_idx, cfg_branch)]
        self.n_share += 1
        return tensor

    def put(self, block_idx: int, cfg_branch: int, step_idx: int, y: torch.Tensor) -> None:
        if step_idx is None or step_idx < 0:
            return
        self._store[(block_idx, cfg_branch)] = (step_idx, y.detach())
        self.n_compute += 1

    def reset(self) -> None:
        self._store.clear()
        self.n_compute = 0
        self.n_share = 0
