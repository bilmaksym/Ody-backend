"""
Tests for the Duffel Stays pricing bridge — pure unit (no network for the
tier picking + coord resolution), and one optional live sandbox test that
exercises the full flow.

The live test skips when ``DUFFEL_ACCESS_TOKEN`` isn't set. Duffel's Stays
sandbox is much sparser than Flights — many cities return zero offers, and
the EUR filter further trims it — so the live test treats zero-offers as a
"skip", not a failure, since the bridge's contract is "return None when
nothing matches".
"""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.config import settings
from app.services.duffel_client import StayOffer
from app.services.stays_pricing import (
    StayPrice,
    _pick_by_tier,
    clear_cache,
    price_stay_for_city,
    resolve_coords,
)


_async = pytest.mark.asyncio

_NEEDS_TOKEN = pytest.mark.skipif(
    not settings.duffel_access_token,
    reason="DUFFEL_ACCESS_TOKEN not set — skipping live Duffel Stays tests",
)


# ── Pure tier picking (no network) ────────────────────────────────────────────

def _stay(amount: float, name: str = "Hotel") -> StayOffer:
    return StayOffer(
        accommodation_id=f"acc_{name}",
        name=name,
        rating=4.0,
        review_score=8.0,
        total_amount=amount,
        total_currency="EUR",
        cheapest_rate_id=f"rate_{name}",
    )


def test_pick_by_tier_budget_returns_cheapest():
    offers = [_stay(100, "A"), _stay(200, "B"), _stay(300, "C"), _stay(400, "D")]
    pick = _pick_by_tier(offers, "budget")
    assert pick.total_amount == 100


def test_pick_by_tier_premium_returns_most_expensive():
    offers = [_stay(100, "A"), _stay(200, "B"), _stay(300, "C"), _stay(400, "D")]
    pick = _pick_by_tier(offers, "premium")
    assert pick.total_amount == 400


def test_pick_by_tier_comfort_returns_75th_percentile():
    """4 offers → idx = int(4*0.75)=3 → last one (offer at €400)."""
    offers = [_stay(100, "A"), _stay(200, "B"), _stay(300, "C"), _stay(400, "D")]
    pick = _pick_by_tier(offers, "comfort")
    assert pick.total_amount == 400
    # 8 offers → idx 6 → €700
    offers8 = [_stay(100 * i) for i in range(1, 9)]
    assert _pick_by_tier(offers8, "comfort").total_amount == 700


def test_pick_by_tier_mid_returns_median():
    offers = [_stay(100, "A"), _stay(200, "B"), _stay(300, "C"), _stay(400, "D")]
    # n=4 → idx 4//2 = 2 → €300
    pick = _pick_by_tier(offers, "mid")
    assert pick.total_amount == 300


def test_pick_by_tier_unknown_falls_back_to_mid():
    offers = [_stay(100, "A"), _stay(200, "B"), _stay(300, "C")]
    pick = _pick_by_tier(offers, "zzz")
    assert pick.total_amount == 200  # n=3 → idx 1


def test_pick_by_tier_empty_returns_none():
    assert _pick_by_tier([], "budget") is None


def test_pick_is_stable_when_prices_tie():
    """When two offers tie on price the original order should win — keeps
    output deterministic across runs."""
    offers = [_stay(100, "First"), _stay(100, "Second")]
    pick = _pick_by_tier(offers, "budget")
    assert pick.accommodation_id == "acc_First"


# ── Coordinate resolution ─────────────────────────────────────────────────────

def test_resolve_coords_for_known_city():
    # London is in DESTINATIONS in our seed.
    coords = resolve_coords("London")
    if coords is None:
        pytest.skip("London missing from DESTINATIONS")
    lat, lng = coords
    # London is roughly (51.5, -0.1)
    assert 51 < lat < 52
    assert -1 < lng < 1


def test_resolve_coords_unknown_returns_none():
    assert resolve_coords("Atlantis-on-Sea") is None


def test_resolve_coords_empty_string_returns_none():
    assert resolve_coords("") is None


# ── Input validation ──────────────────────────────────────────────────────────

@_async
async def test_zero_nights_returns_none():
    """Same-day check-in/out → no stay → no quote needed."""
    out = await price_stay_for_city(
        city="London",
        check_in_date="2026-07-01",
        check_out_date="2026-07-01",
        travelers=1,
        hotel_tier_preference="mid",
    )
    assert out is None


@_async
async def test_negative_nights_returns_none():
    out = await price_stay_for_city(
        city="London",
        check_in_date="2026-07-05",
        check_out_date="2026-07-01",
        travelers=1,
    )
    assert out is None


def test_invalid_date_raises():
    """ValueError, not a silent None — invalid dates are a programmer bug,
    surface them loudly."""
    import asyncio
    with pytest.raises(ValueError, match="invalid date"):
        asyncio.run(price_stay_for_city(
            city="London",
            check_in_date="not-a-date",
            check_out_date="2026-07-05",
        ))


def test_empty_city_raises():
    import asyncio
    with pytest.raises(ValueError, match="city is required"):
        asyncio.run(price_stay_for_city(
            city="",
            check_in_date="2026-07-01",
            check_out_date="2026-07-05",
        ))


def test_zero_travelers_raises():
    import asyncio
    with pytest.raises(ValueError, match="travelers"):
        asyncio.run(price_stay_for_city(
            city="London",
            check_in_date="2026-07-01",
            check_out_date="2026-07-05",
            travelers=0,
        ))


# ── Unknown city falls through ────────────────────────────────────────────────

@_async
async def test_unknown_city_returns_none():
    """City not in DESTINATIONS → no coordinates → no Duffel call."""
    out = await price_stay_for_city(
        city="Atlantis-on-Sea",
        check_in_date="2026-07-01",
        check_out_date="2026-07-05",
        travelers=1,
    )
    assert out is None


# ── Live sandbox (optional) ───────────────────────────────────────────────────

@_async
@_NEEDS_TOKEN
async def test_live_stays_in_london_returns_eur_or_none():
    """London should have EUR offers in the Stays sandbox — but several
    things can make this test skip rather than pass:

      - HTTP 403: "Stays not enabled for your account". Duffel gates Stays
        behind a separate sales activation; the default test token only
        has Flights. The runtime path handles this gracefully (treats it
        as 'no quotes available'), so test it as a skip, not a failure.
      - No EUR offers: sandbox refresh, currency drift. Bridge returns
        None — same as "feature works but data sparse today".
    """
    from app.services.duffel_client import DuffelError

    clear_cache()
    when_in = (date.today() + timedelta(days=60)).isoformat()
    when_out = (date.today() + timedelta(days=63)).isoformat()

    try:
        out = await price_stay_for_city(
            city="London",
            check_in_date=when_in,
            check_out_date=when_out,
            travelers=2,
            hotel_tier_preference="mid",
        )
    except DuffelError as e:
        if e.status == 403:
            pytest.skip(
                "Stays not enabled on this Duffel account — request access "
                "via https://duffel.com/contact-us"
            )
        raise

    if out is None:
        pytest.skip("Sandbox returned no EUR offers for London — soft skip")
    assert isinstance(out, StayPrice)
    assert out.total_price_eur > 0
    assert out.price_per_night_eur > 0
    assert out.nights == 3
    assert out.accommodation_id
    assert out.hotel_name
