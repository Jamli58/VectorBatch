"""EdgeBatch's constants (Config.py of its authors' public code)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EdgeParams:
    """k (combinations to try), beta (selection weight), rho (PRIME_MODULUS), the reputation changes
    REP_INC_SUCCESS, REP_DEC_MISMATCH and REP_DEC_INITIATOR; reputations start at 1.0 and are capped
    at 10 (EdgeServer and apply_settlement). GAMMA, the reward share, is unused in the original."""
    k: int = 5
    beta: float = 0.5
    rho: int = 99_999_989
    rep_init: float = 1.0
    rep_max: float = 10.0
    inc_success: float = 1.0
    dec_mismatch: float = 0.5
    dec_initiator: float = 1.0

    def __post_init__(self) -> None:
        if self.k < 1 or self.rho < 2:
            raise ValueError(f"need k >= 1 and rho >= 2, got k = {self.k}, rho = {self.rho}")
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError(f"beta must lie in [0, 1], got {self.beta}")
        if not 0.0 <= self.rep_init <= self.rep_max:
            raise ValueError(f"need 0 <= rep_init <= rep_max, got {self.rep_init} and {self.rep_max}")
        if min(self.inc_success, self.dec_mismatch, self.dec_initiator) < 0:
            raise ValueError("reputation changes must be non-negative amounts")
