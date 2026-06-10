"""
Duffel pricing bridge — turns "city A → city B on date D" into a real EUR
price using DuffelClient + the destinations DB.

Why this is a separate module (not folded into trip_engine):
  TripEngine deals in cities, profiles, and human-readable strategy summaries.
  DuffelClient deals in IATA codes, offer envelopes, and ISO durations. The
  glue between them — IATA resolution from destinations.json, cabin class
  mapping by trip type, currency filtering, in-process cache — is its own
  concern and worth testing without dragging in the whole pricing pipeline.

How TripEngine will consume this (next step, not in this file yet):

    from app.services.duffel_pricing import price_flight_segment

    real = await price_flight_segment(
        from_city=seg["from"], to_city=seg["to"],
        departure_date=ctx["date_start"], travelers=trip.travelers,
        cabin_class=cabin_for_profile(profile),
    )
    if real is not None:
        seg["estimated_price_eur"] = real.price_eur
        seg["estimated_duration_minutes"] = real.duration_minutes
        seg["carrier"] = real.carrier_name
    else:
        # Fall through to the hardcoded €/km math.
        ...

Scope:
  - Flights only. Duffel doesn't sell train/bus/car/ferry segments — those
    keep using the per-km fallback in trip_engine.
  - One-way pricing per segment. Round-trip discounts aren't exposed at
    the segment level; we'd need to refactor trip_engine to call this once
    per slice instead.
  - EUR-only for now. Offers in other currencies are treated as "no result"
    rather than converted with a stale FX table.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

from app.data.destinations import DESTINATIONS
from app.services.duffel_client import DuffelClient, DuffelError, FlightOffer

logger = logging.getLogger(__name__)


# ── Cabin class mapping ───────────────────────────────────────────────────────
# Pulled out of trip_engine so the profile→cabin choice is reviewable in one
# place. Note: this is *desired* cabin — Duffel returns offers across cabins
# regardless of request, but the search constraint helps surface relevant ones.

_CABIN_BY_PROFILE: dict[str, str] = {
    "business": "business",
    "family": "economy",
    "friends": "economy",
    "solo": "economy",
}


def cabin_for_profile(profile_name: str) -> str:
    """Pick a Duffel cabin_class from a TRIP_PROFILES key. Defaults to
    economy for unknown profiles."""
    return _CABIN_BY_PROFILE.get(profile_name, "economy")


# ── IATA resolution ───────────────────────────────────────────────────────────

def resolve_iata(city: str, _depth: int = 0) -> Optional[str]:
    """Return the IATA airport code we'd fly into for ``city``.

    Lookup chain:
      1. The destination's own airport (when has_airport=True).
      2. Its nearest_major_hub destination, recursively (1 hop max — we
         don't want to chase a chain of hubs into a different country).

    Returns None when the city is unknown to DESTINATIONS or has no
    reachable airport. Callers should fall back to non-flight modes or to
    the hardcoded €/km estimate.
    """
    if not city:
        return None
    if _depth > 1:
        # One hub-hop is the contract — anything deeper is a bug in the data.
        logger.debug("resolve_iata: hub chain too deep starting at %s", city)
        return None

    dest = DESTINATIONS.get(city)
    if dest is None:
        logger.debug("resolve_iata: city %r not in DESTINATIONS", city)
        return None

    if dest.has_airport and dest.airport_iata:
        return dest.airport_iata

    if dest.nearest_major_hub:
        return resolve_iata(dest.nearest_major_hub, _depth=_depth + 1)

    return None


# ── Result type ───────────────────────────────────────────────────────────────

@dataclass(slots=True)
class FlightSegmentPrice:
    """Outcome of pricing a single flight segment. Mirrors the fields
    trip_engine writes back onto its segment dicts, plus the offer id so
    callers can later create an order from the same offer."""
    price_eur: float
    duration_minutes: int
    carrier_iata: str
    carrier_name: str
    offer_id: str
    origin_iata: str
    destination_iata: str
    cabin_class: str
    # Whether this offer involves a connection (max_connections>0). TripEngine
    # uses this to decide if it should bump the strategy's `transfers` count.
    has_connection: bool


# ── In-process cache ──────────────────────────────────────────────────────────
# Duffel offers expire after ~30 minutes anyway. A short TTL keeps repeat
# calls for the same segment within one price_strategies() pass cheap, without
# risking serving stale prices across user sessions.

_CACHE_TTL_S = 300  # 5 minutes
_cache: dict[tuple, tuple[float, Optional[FlightSegmentPrice]]] = {}


def _cache_get(key: tuple) -> tuple[bool, Optional[FlightSegmentPrice]]:
    """Return ``(hit, value)``. A cached miss is still a hit — we don't
    want to re-query Duffel for a known-no-result route."""
    entry = _cache.get(key)
    if entry is None:
        return False, None
    expires_at, value = entry
    if expires_at < time.monotonic():
        _cache.pop(key, None)
        return False, None
    return True, value


def _cache_put(key: tuple, value: Optional[FlightSegmentPrice]) -> None:
    _cache[key] = (time.monotonic() + _CACHE_TTL_S, value)


def clear_cache() -> None:
    """Reset the pricing cache. Use from tests; not needed in normal flow."""
    _cache.clear()


# ── Main entry point ──────────────────────────────────────────────────────────

async def price_flight_segment(
    from_city: str,
    to_city: str,
    departure_date: str,
    travelers: int = 1,
    cabin_class: str = "economy",
    *,
    max_connections: Optional[int] = None,
    client: Optional[DuffelClient] = None,
) -> Optional[FlightSegmentPrice]:
    """Price a single flight segment via Duffel.

    Returns ``None`` (and caches that) when:
      - either city has no resolvable IATA in DESTINATIONS
      - Duffel returns no offers for the route/date
      - the cheapest offer is not in EUR (we don't carry an FX table yet)

    Raises:
      - ``ValueError`` for obviously bad inputs (empty city, travelers<1)
      - ``DuffelError`` for API-level failures (rate limit, auth, etc.) —
        the caller decides whether to fall back to hardcoded pricing or
        propagate.

    Args:
        from_city, to_city: City names as they appear in route_points
            (e.g. "Kyiv", "Rome"). Lookup is case-sensitive against the
            destinations DB canonical name + aliases.
        departure_date: ISO date "YYYY-MM-DD".
        travelers: adult passengers (≥1).
        cabin_class: see DuffelClient.search_flight_offers.
        max_connections: forward to Duffel. ``0`` = direct only, matches
            the family profile's avoid_tight_connections preference.
        client: pre-built DuffelClient. If omitted, builds one from settings
            and closes it on exit. Pass an explicit client when pricing
            multiple segments in one batch to reuse the HTTP connection.
    """
    if not from_city or not to_city:
        raise ValueError("from_city and to_city are required")
    if travelers < 1:
        raise ValueError("travelers must be >= 1")

    origin_iata = resolve_iata(from_city)
    destination_iata = resolve_iata(to_city)
    if not origin_iata or not destination_iata:
        logger.info(
            "price_flight_segment: skipping %s→%s (iata: %s→%s)",
            from_city, to_city, origin_iata, destination_iata,
        )
        return None
    if origin_iata == destination_iata:
        # Same hub (e.g. two cities sharing nearest_major_hub) — no flight
        # makes sense, fall back to ground transport in trip_engine.
        return None

    cache_key = (origin_iata, destination_iata, departure_date,
                 travelers, cabin_class, max_connections)
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached

    owns_client = client is None
    if owns_client:
        client = DuffelClient.from_settings()
        await client.__aenter__()

    try:
        offer = await client.cheapest_offer(
            origin=origin_iata,
            destination=destination_iata,
            departure_date=departure_date,
            adults=travelers,
            cabin_class=cabin_class,
            max_connections=max_connections,
        )
    finally:
        if owns_client:
            await client.__aexit__(None, None, None)

    if offer is None:
        _cache_put(cache_key, None)
        return None

    # MVP: only accept EUR offers. We could add FX conversion via a fixed
    # daily table later, but bad rates inside a quoted price look worse
    # than falling through to the per-km estimate.
    if (offer.total_currency or "").upper() != "EUR":
        logger.info(
            "price_flight_segment: dropping non-EUR offer %s (%s %s) for %s→%s",
            offer.offer_id, offer.total_amount, offer.total_currency,
            origin_iata, destination_iata,
        )
        _cache_put(cache_key, None)
        return None

    result = _offer_to_segment_price(offer)
    _cache_put(cache_key, result)
    return result


def _offer_to_segment_price(offer: FlightOffer) -> FlightSegmentPrice:
    first_slice = offer.slices[0] if offer.slices else None
    first_seg = first_slice.segments[0] if first_slice and first_slice.segments else None
    last_seg = first_slice.segments[-1] if first_slice and first_slice.segments else None
    has_connection = bool(first_slice and len(first_slice.segments) > 1)
    return FlightSegmentPrice(
        price_eur=offer.total_amount,
        duration_minutes=offer.total_duration_minutes,
        carrier_iata=offer.owner_iata,
        carrier_name=offer.owner_name,
        offer_id=offer.offer_id,
        origin_iata=first_seg.origin_iata if first_seg else "",
        destination_iata=last_seg.destination_iata if last_seg else "",
        cabin_class=offer.cabin_class,
        has_connection=has_connection,
    )
