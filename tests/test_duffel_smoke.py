"""
Smoke tests for the Duffel client wiring. These exercise the live Duffel
sandbox — fast and free, but require a real ``DUFFEL_ACCESS_TOKEN`` in the
environment (or .env). If the token is missing, the tests are skipped, not
failed: this keeps CI green for contributors who haven't set up Duffel yet.

The tests are minimal on purpose:
  - ``test_airlines_endpoint`` confirms auth + version header are correct
  - ``test_flight_search_known_pair`` confirms the offer-search round-trip
    works on a route that's known to have data in Duffel's test environment

We do NOT assert on specific prices, carriers, or counts — those vary
between sandbox refreshes and would make the test flaky.
"""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.config import settings
from app.services.duffel_client import (
    DuffelClient,
    DuffelError,
    FlightOffer,
    _iso_duration_to_minutes,
)


# Per-test asyncio mark (the file mixes sync unit tests and async live tests,
# so a file-level pytestmark would warn on every sync function).
_async = pytest.mark.asyncio

_NEEDS_TOKEN = pytest.mark.skipif(
    not settings.duffel_access_token,
    reason="DUFFEL_ACCESS_TOKEN not set — skipping live Duffel smoke tests",
)


# ── Pure-function unit tests (no network) ─────────────────────────────────────

def test_iso_duration_to_minutes_hours_and_minutes():
    assert _iso_duration_to_minutes("PT3H25M") == 3 * 60 + 25


def test_iso_duration_to_minutes_hours_only():
    assert _iso_duration_to_minutes("PT2H") == 120


def test_iso_duration_to_minutes_minutes_only():
    assert _iso_duration_to_minutes("PT45M") == 45


def test_iso_duration_to_minutes_invalid_returns_zero():
    assert _iso_duration_to_minutes("") == 0
    assert _iso_duration_to_minutes("garbage") == 0
    assert _iso_duration_to_minutes("PTfooH") == 0


def test_duffel_client_rejects_empty_token():
    with pytest.raises(ValueError, match="non-empty access token"):
        DuffelClient(access_token="")


# ── Live sandbox smoke tests ──────────────────────────────────────────────────

@_async
@_NEEDS_TOKEN
async def test_airlines_endpoint():
    """Cheapest end-to-end check: token + version + base URL are wired.

    Duffel's test environment always returns at least a few dozen airlines,
    so any positive count is fine here.
    """
    async with DuffelClient.from_settings() as client:
        airlines = await client.list_airlines(limit=5)
    assert isinstance(airlines, list)
    assert len(airlines) > 0
    # Every airline must have at least an id and a name.
    for a in airlines:
        assert a.get("id"), f"airline missing id: {a!r}"
        assert a.get("name"), f"airline missing name: {a!r}"


@_async
@_NEEDS_TOKEN
async def test_flight_search_known_pair():
    """LHR→JFK is a heavy-traffic test route that Duffel's sandbox keeps
    populated with mock offers from multiple carriers.

    We pick a date ~60 days out — far enough that test data is reliably
    present, close enough that the search isn't capped by airline schedules.
    """
    when = (date.today() + timedelta(days=60)).isoformat()
    async with DuffelClient.from_settings() as client:
        offers = await client.search_flight_offers(
            origin="LHR", destination="JFK",
            departure_date=when, adults=1, cabin_class="economy",
        )
    # Sandbox should produce *some* offers for LHR→JFK. If this returns 0,
    # either the token has been revoked or Duffel's sandbox is partially
    # down — both are useful signals.
    assert offers, "expected at least one offer for LHR→JFK in sandbox"
    cheapest = min(offers, key=lambda o: o.total_amount)
    assert isinstance(cheapest, FlightOffer)
    assert cheapest.offer_id.startswith("off_"), cheapest.offer_id
    assert cheapest.total_amount > 0
    assert cheapest.total_currency, "offer missing currency"
    assert cheapest.slices, "offer has no slices"
    # One-way request → exactly one slice with at least one segment.
    assert len(cheapest.slices) == 1
    assert cheapest.slices[0].segments, "slice has no segments"
    first_seg = cheapest.slices[0].segments[0]
    assert first_seg.origin_iata == "LHR"
    assert cheapest.slices[0].segments[-1].destination_iata == "JFK"


@_async
@_NEEDS_TOKEN
async def test_cheapest_offer_helper():
    """The convenience wrapper used by trip_engine should return None for an
    impossible route (or for routes without sandbox data), not raise."""
    when = (date.today() + timedelta(days=60)).isoformat()
    async with DuffelClient.from_settings() as client:
        # ZZZ is an invalid IATA — Duffel should reject this. We want to
        # confirm we surface that as a DuffelError, not a silent None.
        with pytest.raises(DuffelError):
            await client.cheapest_offer(
                origin="ZZZ", destination="JFK", departure_date=when,
            )
