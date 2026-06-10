"""
Tests for offer_scorer — pure unit, no network.

All offers are constructed in-test via the ``make_offer`` helper. Each test
focuses on ONE axis of the scoring logic (price, duration, transfers,
departure_time, cabin_match, carrier_rating, feasibility) so a regression
points at one component, not the whole pipeline.

We use real strategies from ``rules.yaml`` (express/economy/comfort) instead
of in-test fakes so the tests double as a contract check: if a strategy's
score_weights drift in YAML, the relevant test will go red.
"""
from __future__ import annotations

import pytest

from app.rules import rules
from app.rules.loader import StrategyConstraints, StrategyDef, TripProfile
from app.services.duffel_client import FlightOffer, FlightSegment, FlightSlice
from app.services.offer_scorer import (
    ScoredOffer,
    _INFEASIBLE_PENALTY,
    score_offers,
)


# ── Builders ──────────────────────────────────────────────────────────────────

def make_offer(
    *,
    offer_id: str = "off_x",
    price: float = 200.0,
    duration_min: int = 180,
    transfers: int = 0,
    departing_hour: int = 9,
    cabin: str = "economy",
    owner_iata: str = "LH",
) -> FlightOffer:
    """Construct a FlightOffer with one slice and ``transfers + 1`` segments.

    Times are synthetic — we only care about the departing_at hour for
    scoring. Keep all other fields minimal so they don't accidentally
    influence the test.
    """
    departing_at = f"2026-07-01T{departing_hour:02d}:00:00"
    per_seg_duration = max(30, duration_min // (transfers + 1))
    segments = [
        FlightSegment(
            origin_iata="AAA", destination_iata="BBB",
            departing_at=departing_at if i == 0 else f"2026-07-01T{(departing_hour + i + 1) % 24:02d}:00:00",
            arriving_at=f"2026-07-01T{(departing_hour + i + 2) % 24:02d}:00:00",
            duration_minutes=per_seg_duration,
            marketing_carrier_iata=owner_iata, marketing_carrier_name=owner_iata,
            flight_number=str(100 + i), aircraft="A320",
        )
        for i in range(transfers + 1)
    ]
    slice_ = FlightSlice(
        origin_iata="AAA", destination_iata="BBB",
        departing_at=departing_at,
        arriving_at=segments[-1].arriving_at,
        duration_minutes=duration_min,
        segments=segments,
    )
    return FlightOffer(
        offer_id=offer_id,
        total_amount=price,
        total_currency="EUR",
        total_duration_minutes=duration_min,
        expires_at="",
        owner_iata=owner_iata,
        owner_name=owner_iata,
        cabin_class=cabin,
        slices=[slice_],
    )


def _strategy(key: str) -> StrategyDef:
    s = rules.strategy(key)
    assert s is not None, f"strategies.yaml lost {key}"
    return s


def _profile(key: str = "solo") -> TripProfile:
    p = rules.trip_profiles.get(key)
    assert p is not None
    return p


# ── Edge cases ────────────────────────────────────────────────────────────────

def test_empty_input_returns_empty_list():
    assert score_offers([], _strategy("economy"), _profile()) == []


def test_single_offer_gets_nonzero_score():
    [r] = score_offers(
        [make_offer()], _strategy("economy"), _profile()
    )
    assert isinstance(r, ScoredOffer)
    # With a single offer every normalized component degenerates to 1.0,
    # so the composite collapses to sum(weights) ≈ 1.0.
    assert r.score == pytest.approx(1.0, abs=0.001)
    assert r.feasible is True


def test_identical_offers_get_identical_scores():
    """Two byte-for-byte identical offers must rank tied — confirms the
    degenerate-normalize branch doesn't introduce NaN or random tie-break."""
    a = make_offer(offer_id="a")
    b = make_offer(offer_id="b")
    results = score_offers([a, b], _strategy("economy"), _profile())
    assert results[0].score == results[1].score
    assert all(r.feasible for r in results)


# ── Strategy: economy favours price ───────────────────────────────────────────

def test_economy_picks_cheaper_offer():
    cheap = make_offer(offer_id="cheap", price=100.0, duration_min=240)
    expensive = make_offer(offer_id="expensive", price=300.0, duration_min=180)
    results = score_offers([expensive, cheap], _strategy("economy"), _profile())
    assert results[0].offer.offer_id == "cheap"
    # Price weight in economy.yaml is 0.70 — the cheaper offer should be
    # decisively ahead, not a marginal win.
    assert results[0].score - results[1].score > 0.3


# ── Strategy: express favours duration ────────────────────────────────────────

def test_express_picks_shorter_offer_over_cheaper():
    fast = make_offer(offer_id="fast", price=300.0, duration_min=180)
    slow_cheap = make_offer(offer_id="slow", price=100.0, duration_min=420)
    results = score_offers([slow_cheap, fast], _strategy("express"), _profile())
    assert results[0].offer.offer_id == "fast"


# ── Strategy: comfort + cabin_match ───────────────────────────────────────────

def test_comfort_cabin_match_rewards_target_cabin():
    """With strategy.cabin_class='business' (override applied below), the
    business cabin offer should outrank the economy one at the same price
    and duration. We override cabin_class on a copy because the YAML
    default is economy."""
    target = _strategy("comfort").model_copy(update={"cabin_class": "business"})
    economy_offer = make_offer(offer_id="eco", cabin="economy")
    business_offer = make_offer(offer_id="biz", cabin="business")
    results = score_offers([economy_offer, business_offer], target, _profile())
    assert results[0].offer.offer_id == "biz"


# ── Transfers component ──────────────────────────────────────────────────────

def test_express_prefers_direct_over_one_stop_at_same_price_and_duration():
    direct = make_offer(offer_id="direct", transfers=0)
    one_stop = make_offer(offer_id="stop", transfers=1)
    results = score_offers([one_stop, direct], _strategy("express"), _profile())
    assert results[0].offer.offer_id == "direct"


# ── Departure time component ─────────────────────────────────────────────────

def test_preferred_hour_offer_beats_dawn_offer():
    """Express weights departure_time=0.10. With one offer departing at
    9am (preferred) and another at 3am (way outside), the 9am offer
    should rank higher when other axes are tied."""
    morning = make_offer(offer_id="morning", departing_hour=9)
    dawn = make_offer(offer_id="dawn", departing_hour=3)
    results = score_offers(
        [dawn, morning], _strategy("express"), _profile(),
        preferred_departure_hours=(8, 9, 10),
    )
    assert results[0].offer.offer_id == "morning"


def test_unparseable_departing_at_does_not_crash():
    bad = make_offer()
    # Stomp the timestamp post-construction
    bad.slices[0].segments[0].departing_at = "garbage"
    # Should produce a result, not raise
    [r] = score_offers([bad], _strategy("economy"), _profile())
    assert isinstance(r.score, float)


# ── Carrier ratings ──────────────────────────────────────────────────────────

def test_carrier_rating_breaks_tie_in_comfort():
    """Comfort weights carrier_rating=0.15 — when other axes are tied,
    the higher-rated carrier should win."""
    great = make_offer(offer_id="great", owner_iata="QR")
    bad = make_offer(offer_id="bad", owner_iata="XX")
    results = score_offers(
        [bad, great], _strategy("comfort"), _profile(),
        carrier_ratings={"QR": 0.95, "XX": 0.10},
    )
    assert results[0].offer.offer_id == "great"


# ── Feasibility (hard constraints) ───────────────────────────────────────────

def test_max_transfers_violation_marks_infeasible_and_demotes():
    direct = make_offer(offer_id="direct", transfers=0, price=400.0)
    two_stop = make_offer(offer_id="two_stop", transfers=2, price=80.0)
    # Economy normally loves the cheap 2-stop, but its constraint is
    # max_transfers=3 — 2 fits, so this is still feasible.
    results = score_offers([direct, two_stop], _strategy("economy"), _profile())
    assert all(r.feasible for r in results)

    # Express has max_transfers=1 — the 2-stop becomes infeasible.
    results = score_offers([direct, two_stop], _strategy("express"), _profile())
    by_id = {r.offer.offer_id: r for r in results}
    assert by_id["two_stop"].feasible is False
    assert "max_transfers=1" in by_id["two_stop"].infeasibility_reasons[0]
    assert by_id["direct"].feasible is True
    # The penalty must drag the infeasible offer below the feasible one
    # even if its raw score would otherwise be higher.
    assert results[0].offer.offer_id == "direct"


def test_max_duration_constraint():
    short = make_offer(offer_id="short", duration_min=600)        # 10h
    too_long = make_offer(offer_id="too_long", duration_min=30 * 60)  # 30h
    # express has max_total_duration_h=24 — 30h trips it.
    results = score_offers([short, too_long], _strategy("express"), _profile())
    by_id = {r.offer.offer_id: r for r in results}
    assert by_id["too_long"].feasible is False
    assert "max_total_duration_h" in by_id["too_long"].infeasibility_reasons[0]


def test_infeasibility_penalty_value():
    """Sanity-check the multiplier: an infeasible offer's score is exactly
    raw_composite × _INFEASIBLE_PENALTY, not zero, not deleted."""
    a = make_offer(offer_id="ok", transfers=0)
    b = make_offer(offer_id="too_many", transfers=5)
    strategy_no_transfers = _strategy("express").model_copy(update={
        "constraints": StrategyConstraints(max_transfers=0)
    })
    results = score_offers([a, b], strategy_no_transfers, _profile())
    by_id = {r.offer.offer_id: r for r in results}
    assert by_id["too_many"].feasible is False
    # The penalty caps the infeasible score at <= _INFEASIBLE_PENALTY
    # (since the pre-penalty composite is in [0..1]).
    assert by_id["too_many"].score <= _INFEASIBLE_PENALTY + 1e-9


# ── Robustness ───────────────────────────────────────────────────────────────

def test_unknown_component_in_strategy_is_ignored():
    """If strategies.yaml grows a new component before offer_scorer.py
    learns about it, the scorer should keep working with the known ones —
    not crash, not silently zero the score."""
    weird = _strategy("economy").model_copy(update={
        "score_weights": {
            "price": 0.5,
            "duration": 0.3,
            "co2_emissions": 0.2,   # unknown to the scorer
        }
    })
    cheap = make_offer(offer_id="cheap", price=100.0)
    expensive = make_offer(offer_id="exp", price=400.0)
    results = score_offers([expensive, cheap], weird, _profile())
    # Known components still rank correctly
    assert results[0].offer.offer_id == "cheap"
    # And the score is non-trivial (would be 0 if all weights were dropped)
    assert results[0].score > 0


def test_all_unknown_components_returns_zero_scores():
    """Edge case complement to the previous test: ALL components unknown →
    we don't have a meaningful weight vector. Return offers in input order
    with score=0 instead of dividing by zero."""
    nothing_known = _strategy("economy").model_copy(update={
        "score_weights": {"co2_emissions": 0.7, "noise_level": 0.3}
    })
    offers = [make_offer(offer_id="a"), make_offer(offer_id="b")]
    results = score_offers(offers, nothing_known, _profile())
    assert len(results) == 2
    assert all(r.score == 0.0 for r in results)
    assert all(r.feasible for r in results)


def test_profile_overrides_shift_priority():
    """When a profile cares MORE about transfers than the strategy alone,
    a 1-stop offer should slip behind a slightly-more-expensive direct one."""
    a = make_offer(offer_id="cheap_with_stop", price=100.0, transfers=1)
    b = make_offer(offer_id="direct_pricier", price=130.0, transfers=0)
    # economy baseline: price=0.70, transfers=0.10 — cheap_with_stop wins.
    baseline = score_offers([a, b], _strategy("economy"), _profile())
    assert baseline[0].offer.offer_id == "cheap_with_stop"
    # Boost transfers ×8 — the effective transfers weight (0.10 × 8 = 0.80)
    # now outweighs price (0.70), so the direct flight should jump ahead.
    # Anything less than ×7 doesn't flip the order; that's a real property
    # of this scoring function (a family that wants 1 fewer transfer needs
    # to value it at least as much as price for the swap to happen).
    boosted = score_offers(
        [a, b], _strategy("economy"), _profile(),
        profile_overrides={"transfers": 8.0},
    )
    assert boosted[0].offer.offer_id == "direct_pricier"


# ── Output shape ─────────────────────────────────────────────────────────────

def test_results_sorted_descending_by_score():
    offers = [
        make_offer(offer_id=f"o{i}", price=100.0 * i, duration_min=300)
        for i in range(1, 6)
    ]
    results = score_offers(offers, _strategy("economy"), _profile())
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_components_only_contain_weighted_keys():
    """The .components dict should only contain entries that actually had
    positive weight — that's what makes debugging readable."""
    [r] = score_offers([make_offer()], _strategy("express"), _profile())
    expected = {k for k, v in _strategy("express").score_weights.items()
                if v > 0 and k in {"price", "duration", "transfers",
                                   "departure_time", "carrier_rating",
                                   "cabin_match"}}
    assert set(r.components) == expected


def test_raw_contains_all_known_components():
    """Raw values are kept for debugging/narration even when the strategy
    doesn't weight them — so an LLM can later say "this offer's transfers
    count was 2" even if transfers wasn't a weighted axis."""
    [r] = score_offers([make_offer(transfers=2)], _strategy("economy"), _profile())
    assert "price" in r.raw
    assert "duration" in r.raw
    assert "transfers" in r.raw
    assert r.raw["transfers"] == 2.0
    assert "departure_time" in r.raw
    assert "carrier_rating" in r.raw
    assert "cabin_match" in r.raw
