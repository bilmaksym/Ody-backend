"""
Offer scorer — ranks Duffel flight offers against a strategy + profile.

The orchestrator hands us a *sample* of offers for one segment of one
strategy ("KBP→FCO on 2026-07-01, economy, family") and asks: which one
should we use for THIS strategy? The answer depends on the strategy's
weights (express favours duration, economy favours price) AND on profile
overrides (family penalises transfers more than solo does).

What this module does:

  1. Map each offer to a fixed set of *components* (price, duration,
     transfers, departure_time, carrier_rating, cabin_match).
  2. Normalize each component across the sample with min-max → [0..1],
     flipping direction for "lower is better" components like price.
  3. Combine into a weighted composite using ``strategy.score_weights``,
     optionally multiplied by ``profile_overrides``.
  4. Mark offers that violate ``strategy.constraints`` as feasible=False
     and demote them in the ranking — but DO NOT drop them. A bad-but-
     possible option beats a non-existent one (this is the CLAUDE.md
     "backend проверяет реальность" rule: surface the reality, let the
     user decide).

What this module does NOT do:

  - Call Duffel. It works on pre-fetched ``FlightOffer`` objects.
  - Pick the offer. It returns a sorted list; the caller picks ``[0]`` or
     does its own further filtering (e.g. union with hotel scoring).
  - Score across segments. Each call is one-segment-at-a-time.

Adding a new scoring component (e.g. "co2_emissions"):

  - Add the field to FlightOffer parsing in duffel_client.py.
  - Add a key to _KNOWN_COMPONENTS below + a raw-value lookup in
    _raw_components() + a direction in _MIN_DIRECTION.
  - Put it in the strategy's score_weights in strategies.yaml. Done.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from app.rules.loader import StrategyConstraints, StrategyDef, TripProfile
from app.services.duffel_client import FlightOffer

logger = logging.getLogger(__name__)


# ── Constants ─────────────────────────────────────────────────────────────────

# Default windows when the strategy doesn't override. 8-10 morning + 17-19
# evening = typical "convenient" departure slots that the family profile
# would single out as preferred.
_DEFAULT_PREFERRED_HOURS: tuple[int, ...] = (8, 9, 10, 17, 18, 19)

# Multiplier applied to the score of offers that violate a hard constraint.
# Not zero — a "bad but available" option may still be the only thing left
# and the UI needs to surface it (with infeasibility_reason).
_INFEASIBLE_PENALTY: float = 0.3

# Components we know how to compute. score_weights entries that aren't in
# this set are silently ignored and the rest are renormalized, so a new
# component in YAML doesn't crash older code.
_KNOWN_COMPONENTS: frozenset[str] = frozenset({
    "price", "duration", "transfers",
    "departure_time", "carrier_rating", "cabin_match",
})

# Direction per component. "min" = smaller raw value is better (price,
# duration); "max" = larger is better (carrier_rating). Components not
# listed here are treated as "max".
_MIN_DIRECTION: frozenset[str] = frozenset({
    "price", "duration", "transfers", "departure_time",
})

# Cabin rank — used both for cabin_match scoring and as documentation of
# the four cabin classes Duffel exposes.
_CABIN_RANK: dict[str, int] = {
    "economy": 1, "premium_economy": 2, "business": 3, "first": 4,
}


# ── Result type ───────────────────────────────────────────────────────────────

@dataclass(slots=True)
class ScoredOffer:
    """One offer with its weighted composite score and a per-component
    breakdown. Components and raw are useful for two things:

      1. Debugging — when an offer scores lower than expected, look at
         ``components`` to see which axis dragged it down.
      2. LLM narration (step 5) — feeding tradeoffs as numbers, not text,
         lets the narrator say "this saves €120 but adds 4 hours" without
         imagining the numbers.
    """
    offer: FlightOffer
    score: float                          # weighted composite in [0..1], higher is better
    components: dict[str, float]          # normalized component scores actually used in `score`
    raw: dict[str, float]                 # raw component values (€ for price, minutes for duration, etc.)
    feasible: bool                        # True if no hard constraint was violated
    infeasibility_reasons: list[str] = field(default_factory=list)


# ── Public entry point ────────────────────────────────────────────────────────

def score_offers(
    offers: list[FlightOffer],
    strategy: StrategyDef,
    profile: TripProfile,
    *,
    preferred_departure_hours: Optional[tuple[int, ...]] = None,
    carrier_ratings: Optional[dict[str, float]] = None,
    profile_overrides: Optional[dict[str, float]] = None,
) -> list[ScoredOffer]:
    """Score and rank flight offers for one segment.

    Args:
        offers: candidates returned by Duffel for one origin/destination/date.
                Empty list is a valid input — returns empty list.
        strategy: ``rules.strategies[...]`` — what does "express"/"economy"/...
                  mean numerically (score_weights, constraints, cabin_class).
        profile: ``rules.trip_profiles[travel_style]`` — context for hotels and
                 pace; currently unused by this function but accepted so that
                 callers don't need to refactor when profile-driven scoring
                 lands (step 5: ``scoring.yaml`` with profile_overrides table).
        preferred_departure_hours: hours of day (0..23) treated as "convenient".
                 Overrides the default morning+evening windows.
        carrier_ratings: optional ``{owner_iata: 0..1}`` map. Strategies that
                 weight ``carrier_rating`` without supplying this fall back to
                 0.5 for every carrier, which makes the component a constant
                 and effectively zeroes its contribution after normalization.
        profile_overrides: ``{component: multiplier}`` map. Applied to the
                 strategy's score_weights before renormalization. Example:
                 ``{"transfers": 1.5}`` makes the family profile penalise
                 connections more than express's baseline.

    Returns:
        New list, sorted by composite score descending. Score is always in
        [0..1] (or 0..0.3 for infeasible offers after penalty).
    """
    # ``profile`` is accepted but not yet read — see docstring. Reference it
    # once so linters don't warn about an unused parameter.
    _ = profile

    if not offers:
        return []

    if preferred_departure_hours is None:
        preferred_departure_hours = _DEFAULT_PREFERRED_HOURS
    carrier_ratings = carrier_ratings or {}

    # 1) Build the effective weight vector
    weights = _effective_weights(strategy.score_weights, profile_overrides)

    # 2) Raw component values per offer (parallel list to ``offers``)
    raw_per_offer: list[dict[str, float]] = [
        _raw_components(
            o,
            target_cabin=strategy.cabin_class,
            preferred_hours=preferred_departure_hours,
            carrier_ratings=carrier_ratings,
        )
        for o in offers
    ]

    # 3) Normalize each component across the sample
    normalized_per_offer: list[dict[str, float]] = [dict() for _ in offers]
    for component in _KNOWN_COMPONENTS:
        values = [r[component] for r in raw_per_offer]
        normalized = _normalize(component, values)
        for i, v in enumerate(normalized):
            normalized_per_offer[i][component] = v

    # 4) Combine + feasibility + assemble
    results: list[ScoredOffer] = []
    for i, o in enumerate(offers):
        norm = normalized_per_offer[i]
        composite = sum(weights.get(k, 0.0) * norm.get(k, 0.0)
                        for k in _KNOWN_COMPONENTS)
        feasible, reasons = _check_feasibility(o, strategy.constraints)
        if not feasible:
            composite *= _INFEASIBLE_PENALTY
        # Only surface components that actually contributed to the score —
        # avoids leaking noise from components with zero weight.
        contributing = {k: norm[k] for k in weights if weights[k] > 0}
        results.append(ScoredOffer(
            offer=o,
            score=composite,
            components=contributing,
            raw=raw_per_offer[i],
            feasible=feasible,
            infeasibility_reasons=reasons,
        ))

    results.sort(key=lambda r: r.score, reverse=True)
    return results


# ── Internals ─────────────────────────────────────────────────────────────────

def _effective_weights(
    strategy_weights: dict[str, float],
    profile_overrides: Optional[dict[str, float]],
) -> dict[str, float]:
    """Filter to known components, apply profile multipliers, renormalize.

    Why renormalize: strategies.yaml is written so each strategy's weights
    sum to ~1.0 (we test this). After dropping unknown components and
    applying overrides, the sum drifts. We bring it back to 1.0 so a
    score's magnitude is comparable across strategies.
    """
    weights = {k: v for k, v in strategy_weights.items()
               if k in _KNOWN_COMPONENTS and v > 0}
    if profile_overrides:
        weights = {k: v * profile_overrides.get(k, 1.0)
                   for k, v in weights.items()}
    total = sum(weights.values())
    if total <= 0:
        return {}
    return {k: v / total for k, v in weights.items()}


def _raw_components(
    offer: FlightOffer,
    *,
    target_cabin: str,
    preferred_hours: tuple[int, ...],
    carrier_ratings: dict[str, float],
) -> dict[str, float]:
    return {
        "price": float(offer.total_amount),
        "duration": float(offer.total_duration_minutes),
        "transfers": float(_count_transfers(offer)),
        "departure_time": _departure_hour_distance(offer, preferred_hours),
        # Unknown carriers default to 0.5 — neutral, not a penalty.
        "carrier_rating": float(carrier_ratings.get(offer.owner_iata, 0.5)),
        "cabin_match": _cabin_match(offer.cabin_class, target_cabin),
    }


def _count_transfers(offer: FlightOffer) -> int:
    """Total connections summed across all slices. A round trip with one
    layover on each leg has ``transfers=2``."""
    return sum(max(0, len(sl.segments) - 1) for sl in offer.slices)


def _departure_hour_distance(
    offer: FlightOffer, preferred: tuple[int, ...]
) -> float:
    """Distance in hours from the offer's first-slice departure hour to
    the *nearest* preferred hour. 0 = perfect, 12 = worst case (opposite
    side of the clock).

    Why first slice only: outbound is what user mostly cares about on the
    departure-time axis. Return-leg time gets weighted into other
    components (overall duration, transfers).
    """
    if not preferred:
        return 0.0
    if not offer.slices or not offer.slices[0].segments:
        return 12.0
    dep = offer.slices[0].segments[0].departing_at
    try:
        # ISO8601: "2026-07-01T08:30:00" or "...T08:30:00+02:00".
        # We only need the hour, no need for full datetime parsing.
        if "T" not in dep:
            return 12.0
        time_part = dep.split("T", 1)[1]
        hour = int(time_part[:2])
    except (ValueError, IndexError):
        logger.debug("offer %s: unparseable departing_at %r", offer.offer_id, dep)
        return 12.0
    return float(min(abs(hour - p) for p in preferred))


def _cabin_match(offer_cabin: str, target_cabin: str) -> float:
    """1.0 if equal, 0.5 if offer is *higher* than target (free upgrade —
    welcome but not what we asked for), 0.0 if lower.

    Strategy comfort with cabin_class=business will reward business and
    first equally at 1.0 only because business is target, first is higher
    → 0.5. We don't try to reward "the highest available" because
    upgrades cost money and we want the *cheapest* matching cabin.
    """
    offer_rank = _CABIN_RANK.get(offer_cabin, 1)
    target_rank = _CABIN_RANK.get(target_cabin, 1)
    if offer_rank == target_rank:
        return 1.0
    if offer_rank > target_rank:
        return 0.5
    return 0.0


def _normalize(component: str, values: list[float]) -> list[float]:
    """Min-max normalize to [0..1]. For min-direction components (price,
    duration, transfers, departure_time) we flip so that the smallest raw
    value gets 1.0. For max-direction we keep the raw direction.

    Degenerate case (all values equal): return all 1.0 — the component
    doesn't help us distinguish offers, so it contributes a constant which
    cancels out across the sorted comparison.
    """
    if not values:
        return []
    lo, hi = min(values), max(values)
    span = hi - lo
    if span == 0:
        return [1.0] * len(values)
    if component in _MIN_DIRECTION:
        return [1.0 - (v - lo) / span for v in values]
    return [(v - lo) / span for v in values]


def _check_feasibility(
    offer: FlightOffer, constraints: StrategyConstraints
) -> tuple[bool, list[str]]:
    """Hard constraint checks. Returns ``(True, [])`` if all pass.

    Reasons strings are user-facing — they'll surface in the UI as
    "недоступно: ..." annotations, so they're concise and contain numbers
    rather than codes.
    """
    reasons: list[str] = []
    if constraints.max_transfers is not None:
        actual = _count_transfers(offer)
        if actual > constraints.max_transfers:
            reasons.append(
                f"max_transfers={constraints.max_transfers}, got {actual}"
            )
    if constraints.max_total_duration_h is not None:
        actual_h = offer.total_duration_minutes / 60.0
        if actual_h > constraints.max_total_duration_h:
            reasons.append(
                f"max_total_duration_h={constraints.max_total_duration_h}, "
                f"got {actual_h:.1f}"
            )
    return (len(reasons) == 0, reasons)
