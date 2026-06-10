"""
Duffel Stays pricing bridge — turns "stay in city X from check-in to check-out"
into a real EUR per-night price using DuffelClient + the destinations DB.

Mirrors duffel_pricing.py for flights:
  - Resolves city → coordinates via DESTINATIONS
  - Calls Duffel
  - Picks ONE representative accommodation per city based on the strategy's
    ``hotel_tier_preference`` (budget → cheapest, premium → most expensive)
  - EUR-only filter (no FX table yet)
  - 5-minute in-process TTL cache by (city, check_in, check_out, travelers, tier)

Why pick one and not return all: trip_engine currently prices each
stay-point as a single number ("how much this stay costs"). Returning a
list would require either UI work to show alternatives (out of scope for
the integration step) or arbitrary tiebreaking in the engine. Picking the
tier-appropriate option keeps the same shape as the legacy estimate and
makes the strategy differences visible (budget strategy → cheapest hotel,
comfort strategy → top-quartile hotel).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

from app.data.destinations import DESTINATIONS
from app.services.duffel_client import DuffelClient, DuffelError, StayOffer

logger = logging.getLogger(__name__)


# ── Result type ───────────────────────────────────────────────────────────────

@dataclass(slots=True)
class StayPrice:
    """Outcome of pricing one stay-point.

    Mirrors what TripEngine writes back onto its route_point dicts plus the
    accommodation id so the booking phase can re-quote and book the same
    property.
    """
    total_price_eur: float
    price_per_night_eur: float
    nights: int
    accommodation_id: str
    hotel_name: str
    rating: float            # 0..5 stars, 0 if unknown
    review_score: float      # 0..10 reviews, 0 if unknown
    cheapest_rate_id: str


# ── Tier mapping ──────────────────────────────────────────────────────────────

# Default radius for a city search — generous enough to catch suburban
# accommodations on the edges of large metros, tight enough that "city X"
# doesn't bleed into "city Y" 60km away.
_DEFAULT_SEARCH_RADIUS_KM = 8.0


def _pick_by_tier(offers: list[StayOffer], tier: str) -> Optional[StayOffer]:
    """Choose one offer from the sample matching the strategy's tier.

    The picks are intentionally position-based rather than absolute-price
    based — that way each city gets its own price floor (Burgas comfort ≠
    Zurich comfort), driven entirely by what's actually on offer there.
    """
    if not offers:
        return None
    sorted_by_price = sorted(offers, key=lambda o: o.total_amount)
    n = len(sorted_by_price)
    if tier == "budget":
        return sorted_by_price[0]
    if tier == "premium":
        return sorted_by_price[-1]
    if tier == "comfort":
        # 75th percentile — better than median, not the most expensive
        idx = min(int(n * 0.75), n - 1)
        return sorted_by_price[idx]
    # mid (default for unknown tier): median
    return sorted_by_price[n // 2]


# ── Location resolution ───────────────────────────────────────────────────────

def resolve_coords(city: str) -> Optional[tuple[float, float]]:
    """Return ``(lat, lng)`` for ``city`` from the destinations DB.

    Unlike flight pricing we DON'T chase nearest_major_hub here — a hotel
    in Florence is fundamentally different from a hotel in Rome, even if
    they share an airport hub. If the city isn't in DESTINATIONS, we skip
    Duffel and fall through to the estimate.
    """
    if not city:
        return None
    dest = DESTINATIONS.get(city)
    if dest is None:
        return None
    return (dest.lat, dest.lng)


# ── Cache ─────────────────────────────────────────────────────────────────────
# Same TTL as flight cache. Stays prices drift slower than flight offers
# (no 30min expiry on the Duffel side) but keeping the same value is fine.

_CACHE_TTL_S = 300
_cache: dict[tuple, tuple[float, Optional[StayPrice]]] = {}


def _cache_get(key: tuple) -> tuple[bool, Optional[StayPrice]]:
    entry = _cache.get(key)
    if entry is None:
        return False, None
    expires_at, value = entry
    if expires_at < time.monotonic():
        _cache.pop(key, None)
        return False, None
    return True, value


def _cache_put(key: tuple, value: Optional[StayPrice]) -> None:
    _cache[key] = (time.monotonic() + _CACHE_TTL_S, value)


def clear_cache() -> None:
    """Reset the stays pricing cache. Tests use this; runtime doesn't."""
    _cache.clear()


# ── Main entry point ──────────────────────────────────────────────────────────

async def price_stay_for_city(
    city: str,
    check_in_date: str,
    check_out_date: str,
    travelers: int = 1,
    hotel_tier_preference: str = "mid",
    *,
    radius_km: float = _DEFAULT_SEARCH_RADIUS_KM,
    client: Optional[DuffelClient] = None,
) -> Optional[StayPrice]:
    """Price one stay-point via Duffel Stays.

    Returns ``None`` (and caches that) when:
      - ``city`` has no entry in DESTINATIONS
      - check-in ≥ check-out (zero or negative nights)
      - Duffel returns no accommodations for the location/dates
      - the picked offer is not in EUR (no FX yet)

    Raises:
      - ``ValueError`` for obviously bad inputs
      - ``DuffelError`` for API-level failures (rate limit, auth, etc.) —
        caller decides whether to fall back to the estimate or propagate.

    Args:
        city: City name as it appears in route_points (case-sensitive vs
            destinations canonical name + aliases).
        check_in_date, check_out_date: ISO dates "YYYY-MM-DD".
        travelers: adult guests (≥1). All in one room by default — Duffel
            Stays in test environment is picky about multi-room searches.
        hotel_tier_preference: budget | mid | comfort | premium. Drives
            the per-tier pick from the returned sample.
        radius_km: search radius around the city centre.
        client: pre-built DuffelClient to reuse across multiple stays.
            If omitted, builds and closes one per call.
    """
    if not city:
        raise ValueError("city is required")
    if travelers < 1:
        raise ValueError("travelers must be ≥ 1")

    # Compute nights — also our sanity gate for the date range.
    from datetime import date as _date
    try:
        ci = _date.fromisoformat(check_in_date)
        co = _date.fromisoformat(check_out_date)
    except ValueError as e:
        raise ValueError(f"invalid date in check_in/check_out: {e}") from e
    nights = (co - ci).days
    if nights <= 0:
        return None

    coords = resolve_coords(city)
    if coords is None:
        logger.info("price_stay_for_city: %r not in DESTINATIONS — skipping", city)
        return None
    lat, lng = coords

    cache_key = (city, check_in_date, check_out_date, travelers, hotel_tier_preference)
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached

    owns_client = client is None
    if owns_client:
        client = DuffelClient.from_settings()
        await client.__aenter__()

    try:
        offers = await client.search_stays(
            check_in_date=check_in_date,
            check_out_date=check_out_date,
            latitude=lat, longitude=lng,
            adults=travelers, rooms=1,
            radius_km=radius_km,
        )
    finally:
        if owns_client:
            await client.__aexit__(None, None, None)

    if not offers:
        _cache_put(cache_key, None)
        return None

    # EUR-only — same rationale as flight pricing. Bad FX > falling through.
    eur_offers = [o for o in offers if (o.total_currency or "").upper() == "EUR"]
    if not eur_offers:
        logger.info(
            "price_stay_for_city: %s: %d offers, 0 in EUR — falling through",
            city, len(offers),
        )
        _cache_put(cache_key, None)
        return None

    picked = _pick_by_tier(eur_offers, hotel_tier_preference)
    if picked is None:
        _cache_put(cache_key, None)
        return None

    result = StayPrice(
        total_price_eur=picked.total_amount,
        price_per_night_eur=round(picked.total_amount / nights, 2),
        nights=nights,
        accommodation_id=picked.accommodation_id,
        hotel_name=picked.name,
        rating=picked.rating,
        review_score=picked.review_score,
        cheapest_rate_id=picked.cheapest_rate_id,
    )
    _cache_put(cache_key, result)
    return result
