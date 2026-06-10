"""
Duffel API client — async HTTPX wrapper around the parts of the Duffel REST API
we actually use from ODY.

Why this exists:
  The TripEngine prices segments with hardcoded €/km tables (see
  ``trip_engine.PRICE_PER_KM``). That's fine for differentiated tradeoffs in
  the strategy preview but useless once we want to surface real bookable
  prices. Duffel gives us both flight offers and (later) stays through a
  single API.

Scope of this module (intentional, minimal):
  - Auth + versioning headers, error translation, retry on 429/5xx
  - Flight offer search (origin, destination, date → list of offers)
  - Single offer lookup (needed later for booking flow)
  - Convenience: ``cheapest_offer()`` for trip_engine integration

Not in this module (next iterations):
  - Stays (hotels) — separate schema, separate flow
  - Orders / payments — booking phase, requires production token
  - Caching — offers expire ~30min, we'll add an in-memory LRU when we wire
    this into ``trip_engine.price_strategies``

Background:
  Duffel docs — https://duffel.com/docs/api
  Auth — Bearer token, environment determined by token prefix
  (``duffel_test_*`` → sandbox, ``duffel_live_*`` → production).
  Version header (``Duffel-Version``) is required on every request.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


# ── Errors ────────────────────────────────────────────────────────────────────

class DuffelError(Exception):
    """Raised for any non-2xx response from Duffel.

    Carries the parsed error envelope so callers can branch on ``code`` if
    needed (e.g. ``offer_no_longer_available`` to refresh, ``rate_limited``
    to back off further).
    """

    def __init__(self, status: int, errors: list[dict], request_id: str = ""):
        self.status = status
        self.errors = errors
        self.request_id = request_id
        primary = errors[0] if errors else {"message": "unknown error"}
        super().__init__(
            f"Duffel {status}: {primary.get('message', '')} "
            f"(code={primary.get('code', '')}, request_id={request_id})"
        )


# ── Lightweight DTOs ──────────────────────────────────────────────────────────
# Duffel responses are deeply nested. We don't try to model the whole schema —
# only the fields TripEngine and the UI actually need. Everything else stays
# in ``raw`` for callers that want to dig in.

@dataclass(slots=True)
class FlightSegment:
    """One leg flown on a single aircraft (no stops)."""
    origin_iata: str
    destination_iata: str
    departing_at: str   # ISO8601 local time at origin
    arriving_at: str    # ISO8601 local time at destination
    duration_minutes: int
    marketing_carrier_iata: str
    marketing_carrier_name: str
    flight_number: str
    aircraft: str


@dataclass(slots=True)
class FlightSlice:
    """One direction of travel (e.g. KBP→MXP). May contain multiple segments
    if there are connections."""
    origin_iata: str
    destination_iata: str
    departing_at: str
    arriving_at: str
    duration_minutes: int
    segments: list[FlightSegment] = field(default_factory=list)


@dataclass(slots=True)
class FlightOffer:
    """An offer is a priced, bookable combination of slices. One-way offers
    have one slice; round-trips have two."""
    offer_id: str
    total_amount: float
    total_currency: str
    total_duration_minutes: int
    expires_at: str
    owner_iata: str            # airline that owns the offer
    owner_name: str
    cabin_class: str           # "economy" | "premium_economy" | "business" | "first"
    slices: list[FlightSlice] = field(default_factory=list)
    raw: dict = field(default_factory=dict)


@dataclass(slots=True)
class StayOffer:
    """A priced accommodation result from Duffel Stays search.

    Duffel returns a list of accommodations, each with one or more rate
    plans; we collapse to a single representative price (the cheapest rate)
    per accommodation so the bridge can treat each result as a single
    option to compare.
    """
    accommodation_id: str
    name: str
    rating: float                # 0..5 stars, 0 if unknown
    review_score: float          # 0..10 user reviews, 0 if unknown
    total_amount: float
    total_currency: str
    cheapest_rate_id: str
    photo_url: str = ""
    address: str = ""
    raw: dict = field(default_factory=dict)


# ── Helpers for parsing ───────────────────────────────────────────────────────

def _iso_duration_to_minutes(iso: str) -> int:
    """Convert ISO 8601 duration like ``PT3H25M`` to minutes.
    Duffel uses this format for all durations.
    Robust to missing H or M components; returns 0 on parse failure.
    """
    if not iso or not iso.startswith("PT"):
        return 0
    try:
        rest = iso[2:]
        hours = 0
        minutes = 0
        if "H" in rest:
            h_str, rest = rest.split("H", 1)
            hours = int(h_str)
        if "M" in rest:
            m_str, _ = rest.split("M", 1)
            minutes = int(m_str)
        return hours * 60 + minutes
    except (ValueError, IndexError):
        logger.warning("Failed to parse ISO duration %r — returning 0", iso)
        return 0


def _parse_segment(seg: dict) -> FlightSegment:
    origin = seg.get("origin") or {}
    destination = seg.get("destination") or {}
    carrier = seg.get("marketing_carrier") or {}
    aircraft = seg.get("aircraft") or {}
    return FlightSegment(
        origin_iata=origin.get("iata_code", ""),
        destination_iata=destination.get("iata_code", ""),
        departing_at=seg.get("departing_at", ""),
        arriving_at=seg.get("arriving_at", ""),
        duration_minutes=_iso_duration_to_minutes(seg.get("duration", "")),
        marketing_carrier_iata=carrier.get("iata_code", ""),
        marketing_carrier_name=carrier.get("name", ""),
        flight_number=seg.get("marketing_carrier_flight_number", ""),
        aircraft=aircraft.get("name", ""),
    )


def _parse_slice(sl: dict) -> FlightSlice:
    origin = sl.get("origin") or {}
    destination = sl.get("destination") or {}
    segments = [_parse_segment(s) for s in sl.get("segments", [])]
    return FlightSlice(
        origin_iata=origin.get("iata_code", ""),
        destination_iata=destination.get("iata_code", ""),
        departing_at=segments[0].departing_at if segments else "",
        arriving_at=segments[-1].arriving_at if segments else "",
        duration_minutes=_iso_duration_to_minutes(sl.get("duration", "")),
        segments=segments,
    )


def _parse_offer(offer: dict) -> FlightOffer:
    owner = offer.get("owner") or {}
    # Cabin class lives on each passenger entry; we take the first one as the
    # offer's representative cabin (Duffel always returns uniform cabins per
    # offer when you ask for a specific cabin_class in the request).
    passengers = offer.get("passengers") or []
    cabin = ""
    if passengers:
        cabin = (passengers[0].get("cabin_class") or "").lower()
    # Some offers return cabin at the slice level instead.
    if not cabin and offer.get("slices"):
        first_slice = offer["slices"][0]
        first_seg_passengers = (
            (first_slice.get("segments") or [{}])[0].get("passengers") or []
        )
        if first_seg_passengers:
            cabin = (first_seg_passengers[0].get("cabin_class") or "").lower()

    try:
        total_amount = float(offer.get("total_amount", "0"))
    except (TypeError, ValueError):
        total_amount = 0.0

    return FlightOffer(
        offer_id=offer.get("id", ""),
        total_amount=total_amount,
        total_currency=offer.get("total_currency", ""),
        total_duration_minutes=sum(
            _iso_duration_to_minutes(sl.get("duration", ""))
            for sl in offer.get("slices", [])
        ),
        expires_at=offer.get("expires_at", ""),
        owner_iata=owner.get("iata_code", ""),
        owner_name=owner.get("name", ""),
        cabin_class=cabin or "economy",
        slices=[_parse_slice(sl) for sl in offer.get("slices", [])],
        raw=offer,
    )


def _parse_stay_offer(entry: dict) -> Optional[StayOffer]:
    """Collapse one Duffel Stays accommodation entry to a single StayOffer.

    Each accommodation can carry multiple rate plans (e.g. flexible vs
    non-refundable); we take the cheapest one as the representative price.
    Returns None if the entry is structurally invalid — caller filters.

    Duffel's search response shape (as of 2026) wraps the accommodation
    object inside the result, but the exact nesting differs between API
    versions and even between regions; we accept several shapes here so a
    minor schema drift doesn't take the whole stays integration down.
    """
    if not isinstance(entry, dict):
        return None

    # Two shapes seen in the wild:
    #   {"accommodation": {...}, "cheapest_rate_total_amount": "...", ...}
    #   {"id": "...", "name": "...", "rates": [...], "rating": ...}
    acc = entry.get("accommodation") if isinstance(entry.get("accommodation"), dict) else entry
    accommodation_id = acc.get("id") or entry.get("id") or ""
    name = acc.get("name") or ""
    if not accommodation_id or not name:
        return None

    rating = _coerce_float(acc.get("rating"), default=0.0)
    review_score = _coerce_float(
        (acc.get("review_score") or {}).get("score")
        if isinstance(acc.get("review_score"), dict)
        else acc.get("review_score"),
        default=0.0,
    )

    # Cheapest rate — pre-collapsed by Duffel in the search response, OR we
    # find the minimum among the embedded rates.
    cheapest_amount = entry.get("cheapest_rate_total_amount")
    cheapest_currency = entry.get("cheapest_rate_total_currency") or ""
    cheapest_rate_id = entry.get("cheapest_rate_id") or ""

    if cheapest_amount is None:
        rates = acc.get("cheapest_rate") or acc.get("rates") or entry.get("rates") or []
        if isinstance(rates, dict):
            rates = [rates]
        best: Optional[dict] = None
        for r in rates:
            if not isinstance(r, dict):
                continue
            try:
                amt = float(r.get("total_amount") or 0)
            except (TypeError, ValueError):
                continue
            if amt <= 0:
                continue
            if best is None or amt < float(best.get("total_amount") or 0):
                best = r
        if best is None:
            return None
        cheapest_amount = best.get("total_amount")
        cheapest_currency = best.get("total_currency") or ""
        cheapest_rate_id = best.get("id") or cheapest_rate_id

    try:
        total_amount = float(cheapest_amount)
    except (TypeError, ValueError):
        return None
    if total_amount <= 0:
        return None

    photo_url = ""
    photos = acc.get("photos") or []
    if photos and isinstance(photos[0], dict):
        photo_url = photos[0].get("url") or ""

    location = acc.get("location") or {}
    address = ""
    if isinstance(location, dict):
        addr_obj = location.get("address") or {}
        if isinstance(addr_obj, dict):
            parts = [addr_obj.get("line_one"), addr_obj.get("city_name"), addr_obj.get("country_code")]
            address = ", ".join(p for p in parts if p)

    return StayOffer(
        accommodation_id=accommodation_id,
        name=name,
        rating=rating,
        review_score=review_score,
        total_amount=total_amount,
        total_currency=(cheapest_currency or "").upper(),
        cheapest_rate_id=cheapest_rate_id,
        photo_url=photo_url,
        address=address,
        raw=entry,
    )


def _coerce_float(v: Any, *, default: float = 0.0) -> float:
    """Defensive numeric coercion for fields Duffel sometimes returns as
    string, sometimes as number, sometimes omits entirely."""
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# ── Client ────────────────────────────────────────────────────────────────────

class DuffelClient:
    """Async client for Duffel's REST API.

    Usage:
        async with DuffelClient.from_settings() as client:
            offers = await client.search_flight_offers(
                origin="KBP", destination="MXP",
                departure_date="2026-07-01", adults=1,
            )

    The class is also safe to use without the context manager (one-shot calls),
    but the AsyncClient won't be reused between calls — fine for tests, wasteful
    for request handlers.
    """

    # Retry these HTTP statuses with exponential backoff. Everything else
    # raises DuffelError immediately — there's no value in retrying a 400.
    _RETRY_STATUSES = {429, 500, 502, 503, 504}
    _MAX_RETRIES = 3

    def __init__(
        self,
        access_token: str,
        base_url: str = "https://api.duffel.com",
        api_version: str = "v2",
        timeout_s: float = 30.0,
    ):
        if not access_token:
            raise ValueError(
                "DuffelClient requires a non-empty access token. Set "
                "DUFFEL_ACCESS_TOKEN in .env or pass explicitly."
            )
        self._access_token = access_token
        self._base_url = base_url.rstrip("/")
        self._api_version = api_version
        self._timeout_s = timeout_s
        self._client: Optional[httpx.AsyncClient] = None

    @classmethod
    def from_settings(cls) -> "DuffelClient":
        """Build a client from the global Settings object. Most callers want
        this — it keeps the token plumbing in one place."""
        return cls(
            access_token=settings.duffel_access_token,
            base_url=settings.duffel_api_base,
            api_version=settings.duffel_api_version,
            timeout_s=settings.duffel_timeout_s,
        )

    async def __aenter__(self) -> "DuffelClient":
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout_s,
            headers={
                "Authorization": f"Bearer {self._access_token}",
                "Duffel-Version": self._api_version,
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: Optional[dict] = None,
        params: Optional[dict] = None,
    ) -> dict:
        """Single HTTP request with retry-on-transient and error translation.

        Returns the unwrapped ``data`` payload from Duffel's envelope. Duffel
        wraps every successful response in ``{"data": ..., "meta": ...}``.
        """
        own_client = self._client is None
        client = self._client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout_s,
            headers={
                "Authorization": f"Bearer {self._access_token}",
                "Duffel-Version": self._api_version,
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        try:
            for attempt in range(self._MAX_RETRIES + 1):
                resp = await client.request(method, path, json=json, params=params)
                if resp.status_code < 300:
                    body = resp.json() if resp.content else {}
                    return body.get("data", body)
                if resp.status_code in self._RETRY_STATUSES and attempt < self._MAX_RETRIES:
                    backoff = min(2 ** attempt, 8)
                    logger.warning(
                        "Duffel %s %s → %d, retry in %.1fs (attempt %d/%d)",
                        method, path, resp.status_code, backoff,
                        attempt + 1, self._MAX_RETRIES,
                    )
                    await asyncio.sleep(backoff)
                    continue
                # Non-retryable, or out of retries — translate to DuffelError.
                request_id = resp.headers.get("x-request-id", "")
                try:
                    body = resp.json()
                    errors = body.get("errors") or []
                except ValueError:
                    errors = [{"message": resp.text[:300], "code": "non_json_response"}]
                raise DuffelError(resp.status_code, errors, request_id)
            # Unreachable: loop either returns or raises.
            raise RuntimeError("Duffel retry loop fell through — should not happen")
        finally:
            if own_client:
                await client.aclose()

    # ── Public methods ────────────────────────────────────────────────────────

    async def list_airlines(self, limit: int = 200) -> list[dict]:
        """List airlines available to this token. Cheap smoke-test endpoint —
        useful for verifying that the token + version are wired correctly
        without spending an offer-search slot.
        """
        data = await self._request("GET", "/air/airlines", params={"limit": limit})
        return data if isinstance(data, list) else []

    async def search_flight_offers(
        self,
        origin: str,
        destination: str,
        departure_date: str,
        adults: int = 1,
        cabin_class: str = "economy",
        return_date: Optional[str] = None,
        max_connections: Optional[int] = None,
    ) -> list[FlightOffer]:
        """Search for flight offers on a given route.

        Args:
            origin:        IATA code (e.g. "KBP" for Kyiv-Boryspil)
            destination:   IATA code (e.g. "MXP" for Milan-Malpensa)
            departure_date: ISO date "YYYY-MM-DD"
            adults:        Number of adult passengers (≥1)
            cabin_class:   "economy" | "premium_economy" | "business" | "first"
            return_date:   If set, makes the search round-trip (2 slices)
            max_connections: Cap on layovers. ``0`` = direct flights only.
                            Useful for "family" profile (avoid_tight_connections).

        Returns the offers sorted by Duffel default (cheapest first). Empty
        list if the route has no offers in the test environment — that's
        common for less-popular city pairs.
        """
        if adults < 1:
            raise ValueError("adults must be ≥ 1")
        if cabin_class not in {"economy", "premium_economy", "business", "first"}:
            raise ValueError(f"unsupported cabin_class: {cabin_class!r}")

        slices: list[dict] = [{
            "origin": origin.upper(),
            "destination": destination.upper(),
            "departure_date": departure_date,
        }]
        if return_date:
            slices.append({
                "origin": destination.upper(),
                "destination": origin.upper(),
                "departure_date": return_date,
            })

        payload: dict[str, Any] = {
            "data": {
                "slices": slices,
                "passengers": [{"type": "adult"} for _ in range(adults)],
                "cabin_class": cabin_class,
            }
        }
        if max_connections is not None:
            payload["data"]["max_connections"] = max_connections

        # ``return_offers=true`` makes Duffel run the offer request synchronously
        # and return the offers inline — saves us a second round trip.
        data = await self._request(
            "POST",
            "/air/offer_requests",
            json=payload,
            params={"return_offers": "true"},
        )

        raw_offers = data.get("offers") or []
        return [_parse_offer(o) for o in raw_offers]

    async def get_offer(self, offer_id: str) -> FlightOffer:
        """Fetch a single offer by id. Used during the booking phase to
        re-validate price/availability immediately before creating an order
        (offer prices can drift between search and book)."""
        if not offer_id:
            raise ValueError("offer_id is required")
        data = await self._request("GET", f"/air/offers/{offer_id}")
        return _parse_offer(data)

    async def search_stays(
        self,
        check_in_date: str,
        check_out_date: str,
        latitude: float,
        longitude: float,
        adults: int = 1,
        rooms: int = 1,
        radius_km: float = 5.0,
    ) -> list[StayOffer]:
        """Search accommodations around ``(latitude, longitude)`` for the
        given date range.

        Duffel's Stays API takes a geographic radius — we expose km here
        for readability. Returns a list of accommodations, each already
        collapsed to its cheapest rate. Empty list if Duffel has no
        accommodations in the test environment for this location (common
        for off-the-beaten-path coordinates).
        """
        if adults < 1:
            raise ValueError("adults must be ≥ 1")
        if rooms < 1:
            raise ValueError("rooms must be ≥ 1")
        if radius_km <= 0:
            raise ValueError("radius_km must be > 0")

        payload: dict[str, Any] = {
            "data": {
                "check_in_date": check_in_date,
                "check_out_date": check_out_date,
                "rooms": rooms,
                "guests": [{"type": "adult"} for _ in range(adults)],
                "location": {
                    "radius": int(round(radius_km)),
                    "geographic_coordinates": {
                        "latitude": float(latitude),
                        "longitude": float(longitude),
                    },
                },
            }
        }
        data = await self._request("POST", "/stays/search", json=payload)
        accommodations = data.get("results") or data.get("accommodations") or []
        return [_parse_stay_offer(a) for a in accommodations if _parse_stay_offer(a) is not None]

    async def cheapest_offer(
        self,
        origin: str,
        destination: str,
        departure_date: str,
        adults: int = 1,
        cabin_class: str = "economy",
        max_connections: Optional[int] = None,
    ) -> Optional[FlightOffer]:
        """Convenience wrapper: return only the cheapest offer (or None).

        This is what trip_engine.price_strategies will call per segment when
        we switch from hardcoded €/km to real prices. Returning the offer
        object (not just the price) lets us also surface carrier/duration
        in the strategy tradeoff narration.
        """
        offers = await self.search_flight_offers(
            origin=origin,
            destination=destination,
            departure_date=departure_date,
            adults=adults,
            cabin_class=cabin_class,
            max_connections=max_connections,
        )
        if not offers:
            return None
        return min(offers, key=lambda o: o.total_amount)
