"""GLQ 5-tier Epistemic Honesty lattice for VMP restoration PoC.

Mirrors `crates/glq-comprehension/src/model.rs` (`EpistemicTier`):
  ProvedWithinModel > Conditional > Declared > Candidate > OpenFrontier

Rule: Combining evidence via `weakest_all` NEVER elevates a heuristic candidate
or unverified frontier into a formal proof.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
from typing import Iterable, Optional


class ProofVerdict(str, Enum):
    PROVED_MODEL = "proved_model"
    COUNTEREXAMPLE = "counterexample"
    UNKNOWN = "unknown"
    BUDGET_EXHAUSTED = "budget_exhausted"
    UNSUPPORTED = "unsupported"


class FrontierReason(str, Enum):
    UNKNOWN_BOUNDS = "unknown_bounds"
    UNRESOLVED_INDIRECT_BRANCH = "unresolved_indirect_branch"
    OPAQUE_HANDLER = "opaque_handler"
    OPAQUE_KEY_TRANSFORM = "opaque_key_transform"
    DYNAMIC_VIP_TARGET = "dynamic_vip_target"
    UNMODELED_INSTRUCTION = "unmodeled_instruction"
    SOLVER_TIMEOUT = "solver_timeout"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PACKED_OR_ENCRYPTED_CODE = "packed_or_encrypted_code"
    ANTI_ANALYSIS_STUB = "anti_analysis_stub"


class TierRank(int, Enum):
    OPEN_FRONTIER = 0
    CANDIDATE = 1
    DECLARED = 2
    CONDITIONAL = 3
    PROVED_WITHIN_MODEL = 4


@dataclass(frozen=True)
class EpistemicTier:
    rank: TierRank
    label: str
    detail: str = ""
    cert_digest: Optional[str] = None
    premises: tuple[str, ...] = ()
    score_milli: Optional[int] = None
    frontier_reason: Optional[FrontierReason] = None

    @staticmethod
    def proved(
        tag: str,
        solver_backend: str,
        payload: str,
        premises: Iterable[str] = (),
    ) -> "EpistemicTier":
        h = hashlib.sha256()
        h.update(b"glq_vmp.proof.v1\0")
        h.update(tag.encode("utf-8"))
        h.update(b"\0")
        h.update(solver_backend.encode("utf-8"))
        h.update(b"\0")
        h.update(payload.encode("utf-8"))
        return EpistemicTier(
            rank=TierRank.PROVED_WITHIN_MODEL,
            label="ProvedWithinModel",
            detail=f"{tag} via {solver_backend}",
            cert_digest=h.hexdigest(),
            premises=tuple(premises),
        )

    @staticmethod
    def conditional(condition: str, detail: str = "") -> "EpistemicTier":
        return EpistemicTier(
            rank=TierRank.CONDITIONAL,
            label="Conditional",
            detail=detail or condition,
            premises=(condition,),
        )

    @staticmethod
    def declared(source: str, detail: str = "") -> "EpistemicTier":
        return EpistemicTier(
            rank=TierRank.DECLARED,
            label="Declared",
            detail=detail or source,
        )

    @staticmethod
    def candidate(score_milli: int, detail: str) -> "EpistemicTier":
        return EpistemicTier(
            rank=TierRank.CANDIDATE,
            label="Candidate",
            detail=detail,
            score_milli=max(0, min(1000, score_milli)),
        )

    @staticmethod
    def frontier(reason: FrontierReason, detail: str) -> "EpistemicTier":
        return EpistemicTier(
            rank=TierRank.OPEN_FRONTIER,
            label="OpenFrontier",
            detail=detail,
            frontier_reason=reason,
        )

    @property
    def is_proved(self) -> bool:
        return self.rank == TierRank.PROVED_WITHIN_MODEL

    @property
    def is_frontier(self) -> bool:
        return self.rank == TierRank.OPEN_FRONTIER

    def badge(self) -> str:
        if self.rank == TierRank.PROVED_WITHIN_MODEL:
            short = (self.cert_digest or "")[:12]
            return f"[PROVED:{short}]"
        if self.rank == TierRank.CONDITIONAL:
            return f"[COND:{self.detail}]"
        if self.rank == TierRank.DECLARED:
            return f"[DECL:{self.detail}]"
        if self.rank == TierRank.CANDIDATE:
            return f"[CAND:{self.score_milli}]"
        reason = self.frontier_reason.value if self.frontier_reason else "unknown"
        return f"[FRONTIER:{reason}]"

    def to_dict(self) -> dict:
        d = {
            "tier": self.label,
            "detail": self.detail,
        }
        if self.cert_digest is not None:
            d["cert_digest"] = self.cert_digest
        if self.premises:
            d["premises"] = list(self.premises)
        if self.score_milli is not None:
            d["score_milli"] = self.score_milli
        if self.frontier_reason is not None:
            d["frontier_reason"] = self.frontier_reason.value
        return d

    @staticmethod
    def weakest_all(tiers: Iterable["EpistemicTier"]) -> "EpistemicTier":
        items = list(tiers)
        if not items:
            return EpistemicTier.frontier(
                FrontierReason.OPAQUE_HANDLER, "empty epistemic set"
            )
        if len(items) == 1:
            return items[0]
        weakest = min(items, key=lambda t: (t.rank.value, t.score_milli or 0))
        if weakest.rank != TierRank.PROVED_WITHIN_MODEL:
            return weakest
        # All items are ProvedWithinModel: combine into a canonical Merkle digest
        # over all child proofs (order-sensitive) so multi-path / cyclic-loop
        # functions carry a whole-tree certificate rather than only items[0].
        h = hashlib.sha256()
        h.update(b"glq_vmp.merkle.v1\0")
        premises: list[str] = []
        seen_p: set[str] = set()
        for t in items:
            h.update((t.cert_digest or t.detail).encode("utf-8"))
            h.update(b"\0")
            for p in t.premises:
                if p not in seen_p:
                    seen_p.add(p)
                    premises.append(p)
        return EpistemicTier(
            rank=TierRank.PROVED_WITHIN_MODEL,
            label="ProvedWithinModel",
            detail=f"merkle({len(items)} proofs)",
            cert_digest=h.hexdigest(),
            premises=tuple(premises),
        )
