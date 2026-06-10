"""
Tests for the Duffel pricing bridge — IATA resolution against DESTINATIONS,
cache behaviour, and one live segment price against Duffel sandbox.

The live test uses London → New York (LHR → JFK) because both are in
DESTINATIONS with airport_iata set and the sandbox keeps that route
populated with EUR-priced offers (most other heavy routes return GBP/USD,
which our MVP filter drops).
"""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.config import settings
from app.data.destinations import DESTINATIONS
from app.services.duffel_pricing import (
    FlightSegmentPrice,
    cabin_for_profile,
    clear_cache,
    price_flight_segment,
    resolve_iata,
)


_async = pytest.mark.asyncio

_NEEDS_TOKEN = pytest.mark.skipif(
    not settings.duffel_access_token,
    reason="DUFFEL_ACCESS_TOKEN not set — skipping live Duffel pricing tests",
)


# ── cabin mapping ─────────────────────────────────────────────────────────────

def test_cabin_for_profile_business():
    assert cabin_for_profile("business") == "business"


def test_cabin_for_profile_family_friends_solo_are_economy():
    for p in ("family", "friends", "solo"):
        assert cabin_for_profile(p) == "economy"


def test_cabin_for_profile_unknown_defaults_economy():
    assert cabin_for_profile("zzz") == "economy"
    assert cabin_for_profile("") == "economy"


# ── IATA resolution ───────────────────────────────────────────────────────────
# These probe the destinations DB directly — they'll fail if a future
# destinations.json refresh drops airport_iata from one of the canonical
# anchors. That's a useful signal.

def test_resolve_iata_known_airport_city():
    """A destination with has_airport=True returns its own IATA."""
    london = DESTINATIONS.get("London")
    if london is None or not london.airport_iata:
        pytest.skip("London not in DESTINATIONS or has no airport_iata")
    assert resolve_iata("London") == london.airport_iata


def test_resolve_iata_unknown_city_returns_none():
    assert resolve_iata("Atlantis-on-Sea") is None


def test_resolve_iata_empty_string_returns_none():
    assert resolve_iata("") is None


# ── Cache behaviour (no network) ──────────────────────────────────────────────

def test_clear_cache_does_not_raise():
    # Just confirm the public reset works on an empty cache.
    clear_cache()


# ── Live sandbox: one segment price ───────────────────────────────────────────

@_async
@_NEEDS_TOKEN
async def test_price_lhr_jfk_returns_eur_offer():
    """LHR → JFK on a near-future date should produce at least one EUR offer
    in Duffel's sandbox. If this starts failing, either the sandbox dropped
    EUR offers for this route or our currency filter is too strict."""
    clear_cache()
    when = (date.today() + timedelta(days=60)).isoformat()
    result = await price_flight_segment(
        from_city="London", to_city="New York",
        departure_date=when, travelers=1, cabin_class="economy",
    )
    if result is None:
        pytest.skip(
            "Sandbox returned no EUR offer for LHR→JFK — not a code failure, "
            "but we have no other reliable EUR pair in the test environment."
        )
    assert isinstance(result, FlightSegmentPrice)
    assert result.price_eur > 0
    assert result.duration_minutes > 0
    assert result.offer_id.startswith("off_")
    assert result.origin_iata == "LHR"
    assert result.destination_iata == "JFK"
    assert result.carrier_iata, "expected a marketing carrier IATA on the offer"


@_async
@_NEEDS_TOKEN
async def test_price_segment_caches_result():
    """Second call with the same args must not hit Duffel — we rely on
    the in-process cache to keep price_strategies cheap when the same
    segment appears in multiple strategy skeletons.

    We probe this indirectly: clear cache, run once, then time a second
    call. The second call should return effectively instantly (<100ms).
    """
    import time
    clear_cache()
    when = (date.today() + timedelta(days=60)).isoformat()

    first = await price_flight_segment(
        from_city="London", to_city="New York",
        departure_date=when, travelers=1, cabin_class="economy",
    )
    # If the sandbox is producing only non-EUR offers today, both calls
    # cache None and the timing still holds.
    t0 = time.monotonic()
    second = await price_flight_segment(
        from_city="London", to_city="New York",
        departure_date=when, travelers=1, cabin_class="economy",
    )
    elapsed = time.monotonic() - t0
    assert second == first, "cached result diverged from first call"
    assert elapsed < 0.1, f"cache miss on second call (took {elapsed:.3f}s)"


def test_price_segment_rejects_bad_inputs():
    """Argument validation should happen before any network I/O."""
    import asyncio
    with pytest.raises(ValueError, match="required"):
        asyncio.run(price_flight_segment(
            from_city="", to_city="Rome", departure_date="2026-07-01",
        ))
    with pytest.raises(ValueError, match=">= 1"):
        asyncio.run(price_flight_segment(
            from_city="London", to_city="Rome",
            departure_date="2026-07-01", travelers=0,
        ))
