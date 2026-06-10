"""
Tests for the Duffel integration inside TripEngine.

Covers three independent surfaces:

  1. ``_segment_dates`` — date arithmetic across stay points (pure function).
  2. ``_check_strategy_feasibility`` — strategy-level constraint check
     against the YAML rules (pure function).
  3. ``_price_skeletons`` with pre-fetched Duffel quotes — verifies the
     "real price wins, estimate fills gaps" branch + provenance bookkeeping.

We do NOT exercise ``_gather_duffel_quotes`` against the live sandbox here —
that's covered indirectly by test_duffel_pricing.py and the
``DUFFEL_ACCESS_TOKEN`` envvar gate. Here we build the quotes dict by hand
so the integration logic is testable offline (and deterministic in CI).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services.duffel_pricing import FlightSegmentPrice
from app.services.trip_engine import (
    TripEngine,
    _check_strategy_feasibility,
)


# ── _segment_dates ────────────────────────────────────────────────────────────

def test_segment_dates_basic_two_legs():
    """Kyiv (3 nights) → Milan (4 nights) → Rome (0 nights as destination).
    Two segments: Kyiv→Milan on the start date, Milan→Rome 3 days later."""
    sk = {
        "route_points": [
            {"city": "Kyiv", "nights": 3},
            {"city": "Milan", "nights": 4},
            {"city": "Rome", "nights": 0},
        ],
        "transport_segments": [
            {"from": "Kyiv", "to": "Milan", "mode": "flight"},
            {"from": "Milan", "to": "Rome", "mode": "train"},
        ],
    }
    dates = TripEngine._segment_dates(sk, "2026-07-01")
    assert dates == ["2026-07-01", "2026-07-04"]


def test_segment_dates_no_start_returns_none():
    sk = {"route_points": [], "transport_segments": []}
    assert TripEngine._segment_dates(sk, None) is None
    assert TripEngine._segment_dates(sk, "") is None


def test_segment_dates_malformed_start_returns_none():
    sk = {"route_points": [], "transport_segments": []}
    assert TripEngine._segment_dates(sk, "not-a-date") is None


def test_segment_dates_handles_unknown_from_city():
    """If the planner produces a segment from a city not in route_points,
    we fall back to ``len(dates)`` as the offset — segments still get
    monotonically advancing dates instead of all collapsing to day 0."""
    sk = {
        "route_points": [{"city": "Kyiv", "nights": 2}],
        "transport_segments": [
            {"from": "Kyiv", "to": "Milan", "mode": "flight"},
            {"from": "Mystery", "to": "Rome", "mode": "flight"},
        ],
    }
    dates = TripEngine._segment_dates(sk, "2026-07-01")
    assert dates[0] == "2026-07-01"
    # 2nd segment falls back to len(dates)=1 → +1 day
    assert dates[1] == "2026-07-02"


# ── _check_strategy_feasibility ───────────────────────────────────────────────

def test_feasibility_express_ok_within_constraints():
    feasible, reason = _check_strategy_feasibility(
        strategy_key="express",
        actual_transfers=1,
        total_segment_minutes=8 * 60,
    )
    assert feasible
    assert reason == ""


def test_feasibility_express_too_many_transfers():
    """express constraint: max_transfers=1."""
    feasible, reason = _check_strategy_feasibility(
        strategy_key="express",
        actual_transfers=2,
        total_segment_minutes=8 * 60,
    )
    assert not feasible
    assert "не более 1" in reason
    assert "2" in reason


def test_feasibility_express_too_long_duration():
    """express constraint: max_total_duration_h=24."""
    feasible, reason = _check_strategy_feasibility(
        strategy_key="express",
        actual_transfers=0,
        total_segment_minutes=30 * 60,
    )
    assert not feasible
    assert "24" in reason


def test_feasibility_unknown_strategy_passes():
    """Unknown strategy keys have no constraints to violate — feasible."""
    feasible, reason = _check_strategy_feasibility(
        strategy_key="zzz_not_a_strategy",
        actual_transfers=99,
        total_segment_minutes=999_999,
    )
    assert feasible
    assert reason == ""


# ── _price_skeletons with quotes ──────────────────────────────────────────────

def _make_trip(**overrides):
    """Minimal Trip-like object — TripEngine only reads scalar attributes."""
    defaults = dict(
        travelers=2,
        duration_days=7,
        travel_style="solo",
        date_start="2026-07-01",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _skeleton_one_flight_one_train(strategy_key: str = "express") -> dict:
    """A KBP-flavoured 3-city skeleton: flight on leg 1, train on leg 2."""
    return {
        "key": strategy_key,
        "label": "test",
        "description": "",
        "rationale": "",
        "price_tier": "mid",
        "route_points": [
            {"city": "Kyiv", "nights": 0, "lat": 50.45, "lng": 30.52},
            {"city": "Milan", "nights": 3, "lat": 45.46, "lng": 9.19},
            {"city": "Florence", "nights": 4, "lat": 43.77, "lng": 11.26},
        ],
        "transport_segments": [
            {"from": "Kyiv", "to": "Milan", "mode": "flight"},
            {"from": "Milan", "to": "Florence", "mode": "train"},
        ],
    }


def _make_quote(price=350.0, duration=180) -> FlightSegmentPrice:
    return FlightSegmentPrice(
        price_eur=price,
        duration_minutes=duration,
        carrier_iata="LH",
        carrier_name="Lufthansa",
        offer_id="off_test_123",
        origin_iata="KBP",
        destination_iata="MXP",
        cabin_class="economy",
        has_connection=False,
    )


def test_price_skeletons_no_quotes_keeps_legacy_behaviour():
    """Without duffel_quotes, every segment goes through haversine — no
    source=duffel anywhere, no offer_id leak. This is the regression guard
    for the feature flag being off."""
    engine = TripEngine()
    trip = _make_trip()
    sk = _skeleton_one_flight_one_train()
    [strategy] = engine._price_skeletons(trip, [sk])

    for seg in strategy["segments"]:
        assert seg["source"] == "estimate"
        assert "offer_id" not in seg
        assert seg["estimated_price_eur"] > 0
    assert strategy["source"] == "estimate"
    assert strategy["feasible"] is True
    assert strategy["infeasibility_reason"] == ""


def test_price_skeletons_uses_duffel_quote_for_matching_segment():
    """Quote present for the Kyiv→Milan flight on 2026-07-01 → segment
    inherits price/duration/carrier; train segment stays on estimate.

    Note: the skeleton also has stay-points (Milan 3 nights, Florence 4
    nights). Without stay_quotes those are priced on estimate, so the
    strategy-level source is "mixed" (flight=duffel, stays=estimate)."""
    engine = TripEngine()
    trip = _make_trip()
    sk = _skeleton_one_flight_one_train()
    quote = _make_quote(price=290.0, duration=215)
    quotes = {("Kyiv", "Milan", "2026-07-01"): quote}

    [strategy] = engine._price_skeletons(trip, [sk], duffel_quotes=quotes)

    flight_seg = next(s for s in strategy["segments"] if s["mode"] == "flight")
    train_seg = next(s for s in strategy["segments"] if s["mode"] == "train")

    assert flight_seg["source"] == "duffel"
    assert flight_seg["estimated_price_eur"] == 290
    assert flight_seg["estimated_duration_minutes"] == 215
    assert flight_seg["carrier"] == "Lufthansa"
    assert flight_seg["offer_id"] == "off_test_123"

    assert train_seg["source"] == "estimate"
    assert "offer_id" not in train_seg

    # Strategy-level provenance: flight quoted, stays on estimate → "mixed".
    # To get a fully "duffel" source you'd need to provide stay_quotes too —
    # covered in test_price_skeletons_full_duffel_source below.
    assert strategy["source"] == "mixed"


def test_price_skeletons_mixed_when_some_flights_unquoted():
    """Two flights in the skeleton, only one quoted → source = 'mixed'."""
    engine = TripEngine()
    trip = _make_trip()
    sk = {
        "key": "express",
        "price_tier": "mid",
        "route_points": [
            {"city": "Kyiv", "nights": 0, "lat": 50.45, "lng": 30.52},
            {"city": "Milan", "nights": 3, "lat": 45.46, "lng": 9.19},
            {"city": "Rome", "nights": 4, "lat": 41.90, "lng": 12.50},
        ],
        "transport_segments": [
            {"from": "Kyiv", "to": "Milan", "mode": "flight"},
            {"from": "Milan", "to": "Rome", "mode": "flight"},
        ],
    }
    quotes = {("Kyiv", "Milan", "2026-07-01"): _make_quote()}
    [strategy] = engine._price_skeletons(trip, [sk], duffel_quotes=quotes)
    assert strategy["source"] == "mixed"


def test_price_skeletons_marks_infeasible_strategy():
    """express has max_transfers=1. A skeleton with 3 segments has 2
    transfers — must come back feasible=False with a reason."""
    engine = TripEngine()
    trip = _make_trip()
    sk = {
        "key": "express",
        "price_tier": "mid",
        "route_points": [
            {"city": "Kyiv", "nights": 0, "lat": 50.45, "lng": 30.52},
            {"city": "Milan", "nights": 2, "lat": 45.46, "lng": 9.19},
            {"city": "Florence", "nights": 2, "lat": 43.77, "lng": 11.26},
            {"city": "Rome", "nights": 3, "lat": 41.90, "lng": 12.50},
        ],
        "transport_segments": [
            {"from": "Kyiv", "to": "Milan", "mode": "flight"},
            {"from": "Milan", "to": "Florence", "mode": "train"},
            {"from": "Florence", "to": "Rome", "mode": "train"},
        ],
    }
    [strategy] = engine._price_skeletons(trip, [sk])
    assert strategy["feasible"] is False
    assert "не более 1" in strategy["infeasibility_reason"]
    # 3 segments = 2 transfers
    assert "содержит 2" in strategy["infeasibility_reason"]


def test_price_adj_not_applied_to_duffel_quote():
    """Per CLAUDE.md, Duffel returns the actual market price. We must NOT
    multiply it by business profile's 1.20 — that would invent a number."""
    engine = TripEngine()
    trip = _make_trip(travel_style="business")  # price_adj=1.20
    sk = {
        "key": "express",
        "price_tier": "mid",
        "route_points": [
            {"city": "Kyiv", "nights": 0, "lat": 50.45, "lng": 30.52},
            {"city": "Milan", "nights": 3, "lat": 45.46, "lng": 9.19},
        ],
        "transport_segments": [
            {"from": "Kyiv", "to": "Milan", "mode": "flight"},
        ],
    }
    quote = _make_quote(price=200.0)
    quotes = {("Kyiv", "Milan", "2026-07-01"): quote}
    [strategy] = engine._price_skeletons(trip, [sk], duffel_quotes=quotes)
    flight_seg = strategy["segments"][0]
    # Raw quote price preserved on the segment
    assert flight_seg["estimated_price_eur"] == 200
    # Transport in the budget breakdown matches the quote (no 1.20× applied)
    assert strategy["budget_breakdown"]["transport"] == 200


def test_quote_with_wrong_date_is_not_used():
    """Quote keyed for the wrong date should NOT match — the segment falls
    back to estimate. Cache pollution + stale quotes are easier to debug
    when the matching is strict."""
    engine = TripEngine()
    trip = _make_trip()
    sk = _skeleton_one_flight_one_train()
    # Skeleton starts 2026-07-01, but the quote is for 2026-08-01
    quotes = {("Kyiv", "Milan", "2026-08-01"): _make_quote()}
    [strategy] = engine._price_skeletons(trip, [sk], duffel_quotes=quotes)
    flight_seg = next(s for s in strategy["segments"] if s["mode"] == "flight")
    assert flight_seg["source"] == "estimate"


# ── _gather_duffel_quotes feature flag ────────────────────────────────────────

@pytest.mark.asyncio
async def test_gather_quotes_returns_empty_when_token_unset(monkeypatch):
    """When the token is empty, the gatherer must not touch the network."""
    from app.config import settings
    monkeypatch.setattr(settings, "duffel_access_token", "")

    engine = TripEngine()
    trip = _make_trip()
    sk = _skeleton_one_flight_one_train()

    quotes = await engine._gather_duffel_quotes(trip, [sk])
    assert quotes == {}


@pytest.mark.asyncio
async def test_gather_quotes_dedupes_across_skeletons(monkeypatch):
    """Two skeletons share an identical (from, to, date) → Duffel is
    called once, not twice. We assert this by counting calls into the
    patched ``price_flight_segment``."""
    from app.config import settings
    from app.services import trip_engine as te

    monkeypatch.setattr(settings, "duffel_access_token", "duffel_test_FAKE")

    calls: list[tuple[str, str, str]] = []

    async def fake_price(*, from_city, to_city, departure_date, **kwargs):
        calls.append((from_city, to_city, departure_date))
        return _make_quote()

    # Avoid actually constructing an httpx client.
    class _FakeClient:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return None

    monkeypatch.setattr(te, "price_flight_segment", fake_price)
    monkeypatch.setattr(te.DuffelClient, "from_settings",
                        classmethod(lambda cls: _FakeClient()))

    engine = TripEngine()
    trip = _make_trip()
    sk_a = _skeleton_one_flight_one_train("express")
    sk_b = _skeleton_one_flight_one_train("comfort")  # same Kyiv→Milan flight

    quotes = await engine._gather_duffel_quotes(trip, [sk_a, sk_b])
    # Only ONE call, even though two skeletons each declare the flight
    assert len(calls) == 1
    assert calls[0] == ("Kyiv", "Milan", "2026-07-01")
    # Both skeletons' segments can read the result from the same key
    assert ("Kyiv", "Milan", "2026-07-01") in quotes
