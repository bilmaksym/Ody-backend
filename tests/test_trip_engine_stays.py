"""
Tests for Stays integration inside TripEngine.

Covers two surfaces:
  1. ``_stay_date_ranges`` — date arithmetic across stay points (pure function).
  2. ``_price_skeletons`` with pre-fetched stay_quotes — verifies "real
     price wins, estimate fills gaps" branch for hotels, per-strategy
     differentiation, and provenance bookkeeping.

We do NOT exercise ``_gather_stay_quotes`` against the live sandbox —
that's already covered indirectly by test_stays_pricing.py.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services.stays_pricing import StayPrice
from app.services.trip_engine import TripEngine


# ── _stay_date_ranges ─────────────────────────────────────────────────────────

def test_stay_date_ranges_basic():
    sk = {
        "route_points": [
            {"city": "Kyiv", "nights": 0},      # origin — no stay quote
            {"city": "Milan", "nights": 3},     # stay 1: Jul 1..4
            {"city": "Rome", "nights": 4},      # stay 2: Jul 4..8
        ],
    }
    ranges = TripEngine._stay_date_ranges(sk, "2026-07-01")
    assert ranges == [
        ("2026-07-01", "2026-07-04", 1),
        ("2026-07-04", "2026-07-08", 2),
    ]


def test_stay_date_ranges_skips_zero_night_transit():
    sk = {
        "route_points": [
            {"city": "Kyiv", "nights": 0},
            {"city": "Istanbul", "nights": 0},  # transit, not a stay
            {"city": "Antalya", "nights": 5},
        ],
    }
    ranges = TripEngine._stay_date_ranges(sk, "2026-07-01")
    assert ranges == [("2026-07-01", "2026-07-06", 2)]


def test_stay_date_ranges_returns_none_without_start():
    sk = {"route_points": [{"city": "X", "nights": 2}]}
    assert TripEngine._stay_date_ranges(sk, None) is None
    assert TripEngine._stay_date_ranges(sk, "") is None
    assert TripEngine._stay_date_ranges(sk, "garbage") is None


# ── _price_skeletons stay-quote branch ────────────────────────────────────────

def _make_trip(**overrides):
    defaults = dict(
        travelers=2,
        duration_days=7,
        travel_style="solo",
        date_start="2026-07-01",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _skeleton_one_flight_two_stays(strategy_key: str = "express") -> dict:
    return {
        "key": strategy_key,
        "label": "test",
        "description": "",
        "rationale": "",
        "price_tier": "mid",
        "route_points": [
            {"city": "Kyiv", "nights": 0, "lat": 50.45, "lng": 30.52},
            {"city": "Milan", "nights": 3, "lat": 45.46, "lng": 9.19},
            {"city": "Rome", "nights": 4, "lat": 41.90, "lng": 12.50},
        ],
        "transport_segments": [
            {"from": "Kyiv", "to": "Milan", "mode": "flight"},
            {"from": "Milan", "to": "Rome", "mode": "train"},
        ],
    }


def _stay_quote(price=300.0, nights=3, name="Hotel Test") -> StayPrice:
    return StayPrice(
        total_price_eur=price,
        price_per_night_eur=round(price / nights, 2),
        nights=nights,
        accommodation_id="acc_test_123",
        hotel_name=name,
        rating=4.5,
        review_score=8.7,
        cheapest_rate_id="rate_xyz",
    )


def test_price_skeletons_no_stay_quotes_keeps_legacy_pricing():
    """Without stay_quotes, hotels follow the legacy per-tier × city-factor
    × nights × travelers estimate. Each stay-point still gets a
    hotel_source="estimate" marker for the UI."""
    engine = TripEngine()
    trip = _make_trip()
    sk = _skeleton_one_flight_two_stays()
    [strategy] = engine._price_skeletons(trip, [sk])

    stays = [p for p in strategy["route_points"] if p.get("nights", 0) > 0]
    assert len(stays) == 2
    for p in stays:
        assert p["hotel_source"] == "estimate"
        assert p["hotel_total_eur"] > 0
        assert "hotel_accommodation_id" not in p
    assert strategy["source"] == "estimate"


def test_price_skeletons_uses_stay_quote_when_provided():
    """Quote for Milan with the right (city, dates, travelers, tier) →
    that stay-point gets hotel info; Rome still on estimate."""
    engine = TripEngine()
    trip = _make_trip(travel_style="solo")
    sk = _skeleton_one_flight_two_stays(strategy_key="express")
    # express's hotel_tier_preference is "mid" — must match the quote key.
    quote = _stay_quote(price=540.0, nights=3, name="Best Western Milan")
    stay_quotes = {
        ("Milan", "2026-07-01", "2026-07-04", 2, "mid"): quote,
    }

    [strategy] = engine._price_skeletons(trip, [sk], stay_quotes=stay_quotes)

    milan = next(p for p in strategy["route_points"] if p.get("city") == "Milan")
    rome = next(p for p in strategy["route_points"] if p.get("city") == "Rome")

    assert milan["hotel_source"] == "duffel"
    assert milan["hotel_name"] == "Best Western Milan"
    assert milan["hotel_accommodation_id"] == "acc_test_123"
    assert milan["hotel_total_eur"] == 540
    assert milan["hotel_price_per_night"] == 180

    assert rome["hotel_source"] == "estimate"
    assert "hotel_accommodation_id" not in rome


def test_strategy_source_duffel_only_when_all_components_quoted():
    """Source = "duffel" requires BOTH flights and stays quoted."""
    engine = TripEngine()
    trip = _make_trip(travel_style="solo")
    sk = _skeleton_one_flight_two_stays(strategy_key="express")

    # Provide flight quote + both stay quotes
    flight_quotes = {
        ("Kyiv", "Milan", "2026-07-01"): _flight_quote(price=290.0),
    }
    stay_quotes = {
        ("Milan", "2026-07-01", "2026-07-04", 2, "mid"): _stay_quote(price=540, nights=3),
        ("Rome", "2026-07-04", "2026-07-08", 2, "mid"): _stay_quote(price=720, nights=4),
    }
    # But there's a TRAIN segment — non-flight, never quoted by Duffel.
    # That segment still counts as "no quote" in our source aggregation:
    # the strategy can't be "fully duffel" if any quotable component is missing.
    # Wait — train is non-flight, so it's NOT in flight_segments_count.
    # Re-reading the logic:
    #   quotable = flight_segments_count + stays_count
    #   flight_segments_count counts only mode=="flight"
    #   So 1 flight + 2 stays = 3 quotable; if all 3 quoted → "duffel".

    [strategy] = engine._price_skeletons(
        trip, [sk],
        duffel_quotes=flight_quotes,
        stay_quotes=stay_quotes,
    )
    assert strategy["source"] == "duffel"


def test_strategy_source_mixed_when_partial():
    """Flight quoted but only ONE of two stays quoted → mixed."""
    engine = TripEngine()
    trip = _make_trip()
    sk = _skeleton_one_flight_two_stays(strategy_key="express")
    flight_quotes = {("Kyiv", "Milan", "2026-07-01"): _flight_quote()}
    stay_quotes = {
        ("Milan", "2026-07-01", "2026-07-04", 2, "mid"): _stay_quote(),
        # Rome missing
    }
    [strategy] = engine._price_skeletons(
        trip, [sk],
        duffel_quotes=flight_quotes,
        stay_quotes=stay_quotes,
    )
    assert strategy["source"] == "mixed"


def test_stay_quote_keyed_by_strategy_hotel_tier():
    """Two strategies with same city but different tier_preference → they
    query different keys, get different hotels. This is how the same Milan
    stay shows €120/night for economy strategy and €280/night for comfort."""
    engine = TripEngine()
    trip = _make_trip()
    sk_eco = _skeleton_one_flight_two_stays(strategy_key="economy")
    sk_com = _skeleton_one_flight_two_stays(strategy_key="comfort")
    stay_quotes = {
        ("Milan", "2026-07-01", "2026-07-04", 2, "budget"): _stay_quote(
            price=240, nights=3, name="Hostel Milan",
        ),
        ("Milan", "2026-07-01", "2026-07-04", 2, "comfort"): _stay_quote(
            price=900, nights=3, name="Grand Milan Suite",
        ),
        ("Rome", "2026-07-04", "2026-07-08", 2, "budget"): _stay_quote(
            price=320, nights=4, name="Hostel Rome",
        ),
        ("Rome", "2026-07-04", "2026-07-08", 2, "comfort"): _stay_quote(
            price=1200, nights=4, name="Rome Palazzo",
        ),
    }
    priced = engine._price_skeletons(trip, [sk_eco, sk_com], stay_quotes=stay_quotes)
    eco = next(s for s in priced if s["id"] == "economy")
    com = next(s for s in priced if s["id"] == "comfort")

    eco_milan = next(p for p in eco["route_points"] if p.get("city") == "Milan")
    com_milan = next(p for p in com["route_points"] if p.get("city") == "Milan")
    assert eco_milan["hotel_name"] == "Hostel Milan"
    assert com_milan["hotel_name"] == "Grand Milan Suite"


def test_price_adj_not_applied_to_stay_quote():
    """Business profile has price_adj=1.20. When Duffel returns €540 for
    the stay, the budget_breakdown must still see €540, not €648."""
    engine = TripEngine()
    trip = _make_trip(travel_style="business")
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
    stay_quotes = {
        ("Milan", "2026-07-01", "2026-07-04", 2, "mid"): _stay_quote(price=540, nights=3),
    }
    [strategy] = engine._price_skeletons(trip, [sk], stay_quotes=stay_quotes)
    assert strategy["budget_breakdown"]["hotels"] == 540


def test_stay_quote_with_wrong_date_falls_through():
    """Quote keyed for Aug → stay searches Jul 1..4 → no match → estimate."""
    engine = TripEngine()
    trip = _make_trip()
    sk = _skeleton_one_flight_two_stays()
    stay_quotes = {
        ("Milan", "2026-08-01", "2026-08-04", 2, "mid"): _stay_quote(),
    }
    [strategy] = engine._price_skeletons(trip, [sk], stay_quotes=stay_quotes)
    milan = next(p for p in strategy["route_points"] if p.get("city") == "Milan")
    assert milan["hotel_source"] == "estimate"


# ── Helpers shared with test_trip_engine_duffel.py ────────────────────────────

def _flight_quote(price=350.0, duration=180):
    from app.services.duffel_pricing import FlightSegmentPrice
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
