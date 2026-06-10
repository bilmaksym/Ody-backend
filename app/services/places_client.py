"""
Google Places API (New) — async HTTPX wrapper around the parts we use.

Scope (intentional, minimal):
  - Text Search (POST /v1/places:searchText) — single endpoint that
    covers "what restaurants are good in Cairns" / "what to do in Lisbon"
    questions with one call.

What this module does NOT do:
  - Place Details (photos, opening hours, full address components) — that's
    a separate billable SKU; we don't need photos in MVP.
  - Nearby Search / Autocomplete — different SKUs again.
  - Multi-page pagination — Text Search caps at 20 results which is more
    than enough for our "top 3 picks per stop" use case.

Caching: 24h in-process LRU keyed by the normalized query string. Places
results drift slowly (a restaurant opening / closing); 24h is the right
order of magnitude for a session-long cache without growing unbounded.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


# ── Errors ────────────────────────────────────────────────────────────────────

class PlacesError(Exception):
    """Raised for non-2xx responses from Google Places."""

    def __init__(self, status: int, message: str = ""):
        self.status = status
        super().__init__(f"Places {status}: {message}")


# ── DTO ───────────────────────────────────────────────────────────────────────

@dataclass(slots=True)
class Place:
    """One result from Text Search, trimmed to the fields the UI uses.

    Field naming follows our internal convention (snake_case) — the raw
    Places response uses camelCase keys (displayName, formattedAddress).
    """
    place_id: str
    name: str
    address: str
    rating: float                 # 0..5
    review_count: int
    price_level: str              # PRICE_LEVEL_FREE | _INEXPENSIVE | _MODERATE | _EXPENSIVE | _VERY_EXPENSIVE | "" (unknown)
    google_maps_uri: str
    types: list[str] = field(default_factory=list)
    # Photo identifiers from Places API. Each name is opaque and must be
    # fed back to the Photos endpoint (places.googleapis.com/v1/{name}/media)
    # to retrieve actual image bytes. We keep all photo names so the UI
    # can later show a carousel, but our current usage picks photos[0].
    photo_names: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)


# ── Cache ─────────────────────────────────────────────────────────────────────
# 24h TTL. Cache key is the normalized query — case-insensitive whitespace-
# trimmed — plus the priceLevels filter so "budget restaurants in Cairns"
# at INEXPENSIVE doesn't poison a later "fine dining in Cairns" at EXPENSIVE.

_CACHE_TTL_S = 24 * 3600
_cache: dict[tuple, tuple[float, list[Place]]] = {}


def _cache_key(query: str, price_levels: tuple[str, ...] | None) -> tuple:
    return (query.strip().lower(), price_levels or ())


def _cache_get(key: tuple) -> Optional[list[Place]]:
    entry = _cache.get(key)
    if entry is None:
        return None
    expires, value = entry
    if expires < time.monotonic():
        _cache.pop(key, None)
        return None
    return value


def _cache_put(key: tuple, value: list[Place]) -> None:
    _cache[key] = (time.monotonic() + _CACHE_TTL_S, value)


def clear_cache() -> None:
    """Reset cache. Tests use this; production doesn't."""
    _cache.clear()


# ── Client ────────────────────────────────────────────────────────────────────

class PlacesClient:
    """Async client for Google Places API (New).

    Usage:
        async with PlacesClient.from_settings() as client:
            results = await client.search_text(
                "budget restaurants in Cairns",
                max_results=3,
                price_levels=["PRICE_LEVEL_INEXPENSIVE"],
            )
    """

    # We always request the same minimal field mask. Asking for fewer
    # fields would save bytes; asking for more (e.g. photos) bumps us to
    # a higher-priced SKU. This set is the "Essentials" tier.
    _FIELD_MASK = (
        "places.id,"
        "places.displayName,"
        "places.formattedAddress,"
        "places.rating,"
        "places.userRatingCount,"
        "places.priceLevel,"
        "places.googleMapsUri,"
        "places.types,"
        # places.photos returns names (opaque IDs); fetching actual image
        # bytes is a separate billable call ($7/1000) handled by the
        # /places-photo proxy endpoint on the backend.
        "places.photos"
    )

    _RETRY_STATUSES = {429, 500, 502, 503, 504}
    _MAX_RETRIES = 2

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://places.googleapis.com",
        timeout_s: float = 10.0,
    ):
        if not api_key:
            raise ValueError(
                "PlacesClient requires a non-empty api_key. Set "
                "GOOGLE_PLACES_API_KEY in .env or pass explicitly."
            )
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._client: Optional[httpx.AsyncClient] = None

    @classmethod
    def from_settings(cls) -> "PlacesClient":
        return cls(
            api_key=settings.google_places_api_key,
            base_url=settings.google_places_api_base,
            timeout_s=settings.google_places_timeout_s,
        )

    async def __aenter__(self) -> "PlacesClient":
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout_s,
            headers={
                "Content-Type": "application/json",
                "X-Goog-Api-Key": self._api_key,
                "X-Goog-FieldMask": self._FIELD_MASK,
            },
        )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def search_text(
        self,
        text_query: str,
        *,
        max_results: int = 5,
        price_levels: Optional[list[str]] = None,
        location_bias: Optional[dict] = None,
    ) -> list[Place]:
        """Run a Text Search. Returns up to ``max_results`` places.

        Args:
            text_query: free-text query, e.g. "fine dining in Lisbon"
            max_results: 1..20 (Places API hard cap is 20)
            price_levels: list of "PRICE_LEVEL_*" values to filter on.
                None means no filter (most permissive). Useful for
                separating budget vs comfort restaurant queries.
            location_bias: optional {"circle": {"center": {...}, "radius": m}}
                payload. Not used in MVP — the city name in the query is
                enough for our coarse "top picks in <city>" use case.

        Returns:
            List of Place objects. Empty list when the query has no
            results (legitimate — e.g. "fine dining in Васютинцы").

        Raises:
            PlacesError on non-2xx responses.
            ValueError on bad inputs.
        """
        text_query = (text_query or "").strip()
        if not text_query:
            raise ValueError("text_query is required")
        if not (1 <= max_results <= 20):
            raise ValueError("max_results must be 1..20")

        # Cache hit?
        key = _cache_key(text_query, tuple(price_levels or []))
        cached = _cache_get(key)
        if cached is not None:
            return cached[:max_results]

        payload: dict[str, Any] = {
            "textQuery": text_query,
            "maxResultCount": max_results,
        }
        if price_levels:
            payload["priceLevels"] = price_levels
        if location_bias:
            payload["locationBias"] = location_bias

        body = await self._request("POST", "/v1/places:searchText", json=payload)
        places = [_parse_place(p) for p in (body.get("places") or [])]
        _cache_put(key, places)
        return places

    async def _request(
        self, method: str, path: str, *, json: Optional[dict] = None
    ) -> dict:
        own = self._client is None
        client = self._client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout_s,
            headers={
                "Content-Type": "application/json",
                "X-Goog-Api-Key": self._api_key,
                "X-Goog-FieldMask": self._FIELD_MASK,
            },
        )
        try:
            for attempt in range(self._MAX_RETRIES + 1):
                resp = await client.request(method, path, json=json)
                if resp.status_code < 300:
                    return resp.json() if resp.content else {}
                if resp.status_code in self._RETRY_STATUSES and attempt < self._MAX_RETRIES:
                    backoff = min(2 ** attempt, 4)
                    logger.warning(
                        "Places %s %s → %d, retry in %.1fs",
                        method, path, resp.status_code, backoff,
                    )
                    await asyncio.sleep(backoff)
                    continue
                # Translate to PlacesError. Google returns errors as
                # ``{"error": {"code": 4XX, "message": "..."}}``.
                msg = ""
                try:
                    body = resp.json()
                    msg = (body.get("error") or {}).get("message", resp.text[:200])
                except ValueError:
                    msg = resp.text[:200]
                raise PlacesError(resp.status_code, msg)
            raise RuntimeError("Places retry loop fell through — should not happen")
        finally:
            if own:
                await client.aclose()


# ── Parsing ──────────────────────────────────────────────────────────────────

def _parse_place(entry: dict) -> Place:
    """Coerce one Places response entry to our Place DTO. Defensive about
    missing fields — Places sometimes omits things like priceLevel for
    venues without enough data."""
    display = entry.get("displayName") or {}
    name = display.get("text") if isinstance(display, dict) else str(display)
    photos_raw = entry.get("photos") or []
    photo_names = [p.get("name") for p in photos_raw if isinstance(p, dict) and p.get("name")]
    return Place(
        place_id=entry.get("id") or "",
        name=name or "",
        address=entry.get("formattedAddress") or "",
        rating=_safe_float(entry.get("rating"), 0.0),
        review_count=_safe_int(entry.get("userRatingCount"), 0),
        price_level=entry.get("priceLevel") or "",
        google_maps_uri=entry.get("googleMapsUri") or "",
        types=list(entry.get("types") or []),
        photo_names=photo_names,
        raw=entry,
    )


def _safe_float(v: Any, default: float) -> float:
    if v is None:
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _safe_int(v: Any, default: int) -> int:
    if v is None:
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default
