"""
Itinerary content enricher — populates real restaurants + activities per
stay-point using Google Places, plus per-city transport tips via Claude.

Flow (one endpoint, one call from frontend):
  enrich_trip(stay_points, strategy_hotel_tier)
    │
    ├─ asyncio.gather over all stays:
    │    enrich_stay(city) → Places search × 2 (restaurants + activities)
    │
    └─ add_transport_tips(stays) → one Claude call for ALL cities at once
                                    (cheaper than per-city tips)

Cache contract: caller persists each StayContent JSON into
``TripPoint.notes`` and reads it back on subsequent /itinerary requests.
We don't manage that here — keeps this module focused on "given
city + tier, produce content".

Style-aware query mapping: economy strategy gets "budget cheap eats",
comfort gets "fine dining" — the contrast that makes the three strategies
actually feel different even on the same destination.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional

from app.config import settings
from app.services.places_client import Place, PlacesClient, PlacesError

logger = logging.getLogger(__name__)


# ── Tier → query/filter mapping ─────────────────────────────────────────────
# hotel_tier_preference from strategies.yaml drives both the search phrase
# and the priceLevels filter. Keeping these as data-style dicts so adding a
# 5th tier ("ultra") is one entry, not new branches in code.

_RESTAURANT_PRESET: dict[str, tuple[str, list[str]]] = {
    # NOTE: PRICE_LEVEL_FREE is NOT supported by Places API (New) Text Search —
    # the API returns 400 "Search by FREE price_level is currently not supported".
    # We start budget at INEXPENSIVE.
    "budget":  ("budget cheap eats and street food",
                ["PRICE_LEVEL_INEXPENSIVE"]),
    "mid":     ("popular casual restaurants",
                ["PRICE_LEVEL_INEXPENSIVE", "PRICE_LEVEL_MODERATE"]),
    "comfort": ("top-rated restaurants",
                ["PRICE_LEVEL_MODERATE", "PRICE_LEVEL_EXPENSIVE"]),
    "premium": ("fine dining michelin recommended",
                ["PRICE_LEVEL_EXPENSIVE", "PRICE_LEVEL_VERY_EXPENSIVE"]),
}

_ACTIVITY_PRESET: dict[str, str] = {
    "budget":  "free attractions and walking spots",
    "mid":     "popular tourist attractions",
    "comfort": "top attractions and tours",
    "premium": "exclusive private tours and experiences",
}

# Hotel presets — for the placeholder "Where to stay" card. When Duffel
# Stays gets activated we'll replace this with real bookable inventory;
# until then the user at least sees a real local hotel with a photo.
#
# NOTE: no priceLevel filter — Google Places frequently leaves priceLevel
# unset for hotels (the field is more reliable for restaurants), and an
# aggressive filter drops 80%+ of results. The text query alone keeps
# the tier discipline (e.g. "5 star luxury hotels" doesn't return hostels).
_HOTEL_PRESET: dict[str, str] = {
    "budget":  "budget hostels and guesthouses",
    "mid":     "3 star hotels",
    "comfort": "4 star boutique hotels",
    "premium": "5 star luxury hotels",
}


# ── DTO ───────────────────────────────────────────────────────────────────────

@dataclass(slots=True)
class StayContent:
    """Per-stay content blob — what the Itinerary screen renders for one stop.

    Serialised to JSON and stored in TripPoint.notes. The shape is
    intentionally flat (no nested dataclasses besides Place) so JSON
    round-trip is straightforward.
    """
    city: str
    restaurants: list[Place] = field(default_factory=list)
    activities: list[Place] = field(default_factory=list)
    transport_tip: str = ""
    fetched_at: str = ""    # ISO8601 UTC
    # Single Place representing the city's most iconic landmark — used as
    # the round avatar in the stop-pill timeline and as a fallback photo
    # on the transport card. Empty list = nothing found.
    landmark: Place | None = None
    # Single Place representing one local hotel matching the strategy's
    # hotel_tier_preference. Used to give "Where to stay" a real photo +
    # name until Duffel Stays activation. None = no result.
    hotel_preview: Place | None = None


def stay_content_to_dict(sc: StayContent) -> dict:
    """JSON-serialisable representation of StayContent. Drops the raw
    Places response (saves bytes; the parsed fields are enough)."""
    return {
        "city": sc.city,
        "restaurants": [_place_to_dict(p) for p in sc.restaurants],
        "activities": [_place_to_dict(p) for p in sc.activities],
        "transport_tip": sc.transport_tip,
        "fetched_at": sc.fetched_at,
        "landmark": _place_to_dict(sc.landmark) if sc.landmark else None,
        "hotel_preview": _place_to_dict(sc.hotel_preview) if sc.hotel_preview else None,
    }


def stay_content_from_dict(data: dict) -> StayContent:
    """Reverse of ``stay_content_to_dict``. Used when reading the cached
    blob back from TripPoint.notes."""
    landmark_d = data.get("landmark")
    hotel_d = data.get("hotel_preview")
    return StayContent(
        city=data.get("city", ""),
        restaurants=[_place_from_dict(p) for p in data.get("restaurants") or []],
        activities=[_place_from_dict(p) for p in data.get("activities") or []],
        transport_tip=data.get("transport_tip", ""),
        fetched_at=data.get("fetched_at", ""),
        landmark=_place_from_dict(landmark_d) if isinstance(landmark_d, dict) else None,
        hotel_preview=_place_from_dict(hotel_d) if isinstance(hotel_d, dict) else None,
    )


def _place_to_dict(p: Place) -> dict:
    d = asdict(p)
    d.pop("raw", None)   # not needed in cache, just bytes
    return d


def _place_from_dict(d: dict) -> Place:
    return Place(
        place_id=d.get("place_id", ""),
        name=d.get("name", ""),
        address=d.get("address", ""),
        rating=float(d.get("rating") or 0),
        review_count=int(d.get("review_count") or 0),
        price_level=d.get("price_level", ""),
        google_maps_uri=d.get("google_maps_uri", ""),
        types=list(d.get("types") or []),
        photo_names=list(d.get("photo_names") or []),
    )


# ── Single-stop enrichment ───────────────────────────────────────────────────

async def enrich_stay(
    city: str,
    hotel_tier_preference: str,
    *,
    client: Optional[PlacesClient] = None,
) -> StayContent:
    """Search Google Places for restaurants + activities for one city.

    Returns a StayContent with the two lists filled (each up to 3 items)
    and ``transport_tip=""`` — tips are filled in a separate batch call.

    Raises:
        PlacesError on API failures. Caller wraps in try/except and
        falls back to placeholder content if needed.
    """
    if not city:
        raise ValueError("city is required")

    rq, rprices = _RESTAURANT_PRESET.get(
        hotel_tier_preference, _RESTAURANT_PRESET["mid"]
    )
    aq = _ACTIVITY_PRESET.get(hotel_tier_preference, _ACTIVITY_PRESET["mid"])
    hq = _HOTEL_PRESET.get(hotel_tier_preference, _HOTEL_PRESET["mid"])

    own = client is None
    if own:
        client = PlacesClient.from_settings()
        await client.__aenter__()

    try:
        # Four parallel searches per city — fills the stop pill avatar
        # (landmark), the "Where to stay" card (hotel_preview), and the
        # two horizontal carousels (restaurants + activities). All hit the
        # same Places API endpoint; running them in parallel keeps total
        # latency close to a single request.
        restaurants_task = client.search_text(
            f"{rq} in {city}",
            max_results=3,
            price_levels=rprices,
        )
        activities_task = client.search_text(
            f"{aq} in {city}",
            max_results=3,
        )
        landmark_task = client.search_text(
            f"iconic landmark in {city}",
            max_results=1,
        )
        hotel_task = client.search_text(
            f"{hq} in {city}",
            max_results=1,
        )
        restaurants, activities, landmark_list, hotel_list = await asyncio.gather(
            restaurants_task, activities_task, landmark_task, hotel_task,
            return_exceptions=False,
        )
    finally:
        if own:
            await client.__aexit__(None, None, None)

    return StayContent(
        city=city,
        restaurants=restaurants,
        activities=activities,
        transport_tip="",
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        landmark=landmark_list[0] if landmark_list else None,
        hotel_preview=hotel_list[0] if hotel_list else None,
    )


# ── Batch trip enrichment ────────────────────────────────────────────────────

async def enrich_trip(
    cities: list[str],
    hotel_tier_preference: str,
) -> dict[str, StayContent]:
    """Fetch StayContent for every city in parallel.

    Per-city failure (e.g. Places returns 0 results for a tiny village)
    doesn't fail the batch — that city just gets an empty StayContent.
    The endpoint can still render placeholder copy for it.
    """
    if not settings.google_places_api_key:
        logger.info("itinerary_enricher: GOOGLE_PLACES_API_KEY not set — skipping")
        return {}
    if not cities:
        return {}

    out: dict[str, StayContent] = {}
    try:
        async with PlacesClient.from_settings() as client:
            tasks = [enrich_stay(c, hotel_tier_preference, client=client) for c in cities]
            results = await asyncio.gather(*tasks, return_exceptions=True)
        for city, result in zip(cities, results):
            if isinstance(result, PlacesError):
                logger.warning("Places error for %s: %s", city, result)
                out[city] = StayContent(
                    city=city,
                    fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                )
            elif isinstance(result, Exception):
                logger.warning("Unexpected enrich_stay error for %s: %r", city, result)
                out[city] = StayContent(
                    city=city,
                    fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                )
            else:
                out[city] = result
    except Exception:
        logger.exception("Places batch enrichment failed — returning empty")
        return {}
    return out


# ── Transport tips via Claude (one batch call) ────────────────────────────────

_TRANSPORT_TIP_SYSTEM_PROMPT = """Ты — копирайтер ODY. Даёшь короткие практичные советы по местному транспорту в городе для туриста (до 80 символов).

Примеры:
- Лиссабон: «Метро + знаменитый трамвай 28. Карта Viva Viagem на сутки.»
- Бангкок: «Бери Grab или MRT/BTS. Тук-туки — только для опыта.»
- Сараево: «Старый город пешком; в горы — такси, гондола или car rental.»

Формат вывода — строго JSON: {"city1": "tip1", "city2": "tip2", ...}. БЕЗ markdown.
"""


async def add_transport_tips(stays: dict[str, StayContent]) -> dict[str, StayContent]:
    """Populate ``transport_tip`` for every StayContent in one Claude call.

    Best-effort: any failure (no client, timeout, parse error) leaves
    transport_tip="" on each stay and the frontend renders the slot empty.
    """
    if not stays:
        return stays
    from app.services.ai_orchestrator import AIOrchestrator  # lazy: avoid circular

    cities = list(stays.keys())
    user_prompt = (
        f"Города: {', '.join(cities)}.\n\n"
        f"Дай по одному совету на каждый. Верни JSON."
    )

    try:
        client = await AIOrchestrator._get_client()
    except Exception as e:
        logger.warning("transport tips: no Claude client (%s)", e)
        return stays

    try:
        full_text = ""
        async with asyncio.timeout(8.0):
            async with client.messages.stream(
                model=settings.anthropic_chat_model,
                max_tokens=600,
                system=_TRANSPORT_TIP_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            ) as stream:
                async for chunk in stream.text_stream:
                    full_text += chunk
    except asyncio.TimeoutError:
        logger.warning("transport tips: Claude timed out")
        return stays
    except Exception as e:
        logger.warning("transport tips: stream failed (%s)", e)
        return stays

    # Extract first {...} blob. Same defensive parser as narrator.
    cleaned = full_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
    start = cleaned.find("{")
    if start < 0:
        logger.warning("transport tips: no JSON in LLM output")
        return stays
    depth = 0
    end = -1
    for i in range(start, len(cleaned)):
        if cleaned[i] == "{":
            depth += 1
        elif cleaned[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end < 0:
        return stays
    try:
        tips_raw = json.loads(cleaned[start:end])
    except json.JSONDecodeError as e:
        logger.warning("transport tips: JSON parse failed (%s)", e)
        return stays

    if not isinstance(tips_raw, dict):
        return stays

    for city, tip in tips_raw.items():
        if not isinstance(tip, str):
            continue
        sc = stays.get(city)
        if sc:
            # Hard-cap length for UI safety.
            sc.transport_tip = tip.strip()[:120]
    return stays
