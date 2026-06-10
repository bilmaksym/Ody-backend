import json
import logging
from typing import Annotated, AsyncIterator

logger = logging.getLogger(__name__)

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.config import settings
from app.database import get_db
from app.models import Trip, TripPoint, TripSegment, TripStrategy
from app.schemas import (
    ItineraryResponse,
    OrchestratorResponse,
    StayContentRead,
    StrategiesResponse,
    StrategyRequest,
    TripCreate,
    TripRead,
    TripState,
    TripStatePatch,
)
from app.services.ai_orchestrator import AIOrchestrator
from app.services.discovery_schema import schema_payload
from app.services.trip_engine import TripEngine

router = APIRouter(prefix="/trips", tags=["trips"])


# ── Discovery schema (static, type-aware checklist for the frontend) ───────────

@router.get("/discovery-schema")
async def get_discovery_schema():
    """
    Return the per-travel-style discovery schema — list of fields, labels,
    placeholders, default options, ask order. The frontend renders the progress
    strip from this BEFORE the first orchestrator response, so the user sees
    what's coming instead of a blank screen during cold-start.
    """
    return schema_payload()

DB = Annotated[AsyncSession, Depends(get_db)]


def _load_trip_query():
    return (
        select(Trip)
        .options(
            selectinload(Trip.points),
            selectinload(Trip.segments),
            selectinload(Trip.strategies),
        )
    )


async def _get_trip_or_404(trip_id: str, db: AsyncSession) -> Trip:
    result = await db.execute(_load_trip_query().where(Trip.id == trip_id))
    trip = result.scalar_one_or_none()
    if not trip:
        raise HTTPException(status_code=404, detail="Trip not found")
    return trip


def _apply_patch(trip: Trip, patch: TripStatePatch) -> None:
    for field, value in patch.model_dump(exclude_none=True).items():
        if field in ("must_haves", "avoid") and value is not None:
            setattr(trip, field, json.dumps(value, ensure_ascii=False))
        else:
            setattr(trip, field, value)


# ── CRUD ───────────────────────────────────────────────────────────────────────

@router.post("", response_model=TripRead, status_code=201)
async def create_trip(body: TripCreate, db: DB):
    # Solo trips default to one traveler — the question "сколько человек" makes
    # no sense for a solo trip type, so we don't include it in REQUIRED_BY_TYPE["solo"].
    default_travelers = 1 if body.travel_style == "solo" else 0
    trip = Trip(
        user_id=body.user_id,
        origin_city=body.origin_city,
        origin_country=body.origin_country,
        travel_style=body.travel_style,
        travelers=default_travelers,
    )
    db.add(trip)
    await db.commit()
    await db.refresh(trip)
    result = await db.execute(_load_trip_query().where(Trip.id == trip.id))
    return result.scalar_one()


@router.get("/{trip_id}", response_model=TripRead)
async def get_trip(trip_id: str, db: DB):
    return await _get_trip_or_404(trip_id, db)


@router.patch("/{trip_id}", response_model=TripRead)
async def patch_trip(trip_id: str, body: TripStatePatch, db: DB):
    trip = await _get_trip_or_404(trip_id, db)
    _apply_patch(trip, body)
    await db.commit()
    result = await db.execute(_load_trip_query().where(Trip.id == trip.id))
    return result.scalar_one()


@router.delete("/{trip_id}", status_code=204)
async def delete_trip(trip_id: str, db: DB):
    trip = await _get_trip_or_404(trip_id, db)
    await db.delete(trip)
    await db.commit()


# ── Trip State (canonical object for AI / frontend) ────────────────────────────

@router.get("/{trip_id}/state", response_model=TripState)
async def get_trip_state(trip_id: str, db: DB):
    trip = await _get_trip_or_404(trip_id, db)
    return TripEngine.to_trip_state(trip)


# ── AI Orchestrator: process a text message ────────────────────────────────────

class MessageBody:
    def __init__(self, message: str):
        self.message = message


from pydantic import BaseModel


class TextMessage(BaseModel):
    message: str


class AddPointBody(BaseModel):
    """Payload for ``POST /trips/{id}/points``. Adds one stay-point to the
    trip route — currently always to the end of the itinerary.

    Future extensions (position-aware insertion, custom transport mode)
    are deferred until we have the UI for them. For now this matches the
    "Add a stop at the end" button in Itinerary.
    """
    city: str
    nights: int = 2
    country: str | None = None     # optional override; auto-resolved from DESTINATIONS if absent
    mode: str = "flight"            # transport mode for the segment from the previous point


class AddIdeaBody(BaseModel):
    """Payload for ``POST /trips/{id}/points/{city}/ideas`` — the user's
    own restaurant / activity / place to add to a stay's itinerary.

    Stored alongside Places results in TripPoint.notes JSON. Survives
    ?force=true cache invalidation because we re-merge user_ideas on
    every regenerate (see /itinerary endpoint).
    """
    name: str
    kind: str          # "restaurant" | "activity"
    note: str = ""


@router.post("/{trip_id}/message", response_model=OrchestratorResponse)
async def process_message(trip_id: str, body: TextMessage, db: DB):
    """
    Send a text message from the user. AI Orchestrator extracts intent,
    patches Trip State, and returns the next question or action.
    """
    trip = await _get_trip_or_404(trip_id, db)
    orchestrator = AIOrchestrator()
    trip_state = TripEngine.to_trip_state(trip)
    response = await orchestrator.process(body.message, trip_state)

    if response.trip_state_patch:
        _apply_patch(trip, response.trip_state_patch)
        await db.commit()

    return response


@router.post("/{trip_id}/chat")
async def chat_stream(trip_id: str, body: TextMessage, db: DB):
    """
    Streaming chat endpoint (SSE).
    Tries Claude SDK streaming first; falls back to rule-based synchronous response.
    Events: {"type":"text_delta","delta":"..."} | {"type":"done","response":{...},"text":"..."}
    """
    trip = await _get_trip_or_404(trip_id, db)
    orchestrator = AIOrchestrator()
    travel_style = trip.travel_style or "solo"

    async def generate() -> AsyncIterator[str]:
        trip_state = TripEngine.to_trip_state(trip)
        response_obj = None
        text_sent = False

        # Determine which field is currently pending (for fallback context)
        pending_field = orchestrator._next_missing_field(
            orchestrator._get_field_status(trip_state)
        )

        try:
            async for event in orchestrator.stream_chat(body.message, trip_state):
                if event["type"] == "text_delta":
                    text_sent = True
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                elif event["type"] == "prelim_patch":
                    # Forward the rule-based prelim extraction so the UI can
                    # fill the progress strip immediately, before Claude responds.
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                elif event["type"] == "done":
                    response_obj = event
        except Exception:
            pass  # fall through to rule-based below

        if response_obj is None:
            # Rule-based fallback — no streaming text, just immediate done
            resp = orchestrator._rule_based_fallback(
                body.message, trip_state, travel_style, pending_field=pending_field
            )
            # Attach the type-aware progress strip the same way process() and the
            # successful stream_chat path do. Without this the frontend renders an
            # empty progress strip whenever Claude is unavailable (the common case
            # in dev where ANTHROPIC_API_KEY is empty).
            resp = orchestrator._maybe_upgrade_intent(resp, trip_state)
            resp.progress = orchestrator._merged_progress(resp, trip_state)
            response_obj = {"type": "done", "response": resp.model_dump(), "text": ""}

        # Apply patch to DB
        patch_data = response_obj["response"].get("trip_state_patch")
        if patch_data:
            from app.schemas.trip import TripStatePatch
            patch = TripStatePatch(**{k: v for k, v in patch_data.items() if v is not None})
            _apply_patch(trip, patch)
            await db.commit()

        yield f"data: {json.dumps(response_obj, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Strategy generation ────────────────────────────────────────────────────────

@router.post("/{trip_id}/generate-strategies", response_model=StrategiesResponse)
async def generate_strategies(trip_id: str, db: DB):
    """
    Ask Trip Engine to generate 3 strategies (express / economy / comfort).
    Strategies are persisted and returned.
    """
    trip = await _get_trip_or_404(trip_id, db)

    engine = TripEngine()
    strategies_data = await engine.generate_strategies(trip)

    # Clear old strategies
    for old in list(trip.strategies):
        await db.delete(old)

    new_strategies = []
    for s in strategies_data:
        strategy = TripStrategy(
            trip_id=trip.id,
            strategy_key=s["id"],
            label=s["label"],
            description=s.get("description"),
            total_price_eur=s.get("total_price"),
            travel_time_hours=s.get("travel_time_hours"),
            transfers=s.get("transfers", 0),
            comfort_score=s.get("comfort_score", 3),
            snapshot=json.dumps(s, ensure_ascii=False),
        )
        db.add(strategy)
        new_strategies.append(strategy)

    await db.commit()

    return StrategiesResponse(
        trip_id=trip_id,
        strategies=new_strategies,
    )


@router.post("/{trip_id}/apply-strategy/{strategy_key}", response_model=TripRead)
async def apply_strategy(trip_id: str, strategy_key: str, db: DB):
    """User picks a strategy — apply its route/budget to the trip."""
    trip = await _get_trip_or_404(trip_id, db)

    strategy = next(
        (s for s in trip.strategies if s.strategy_key == strategy_key), None
    )
    if not strategy:
        raise HTTPException(status_code=404, detail="Strategy not found")

    if strategy.snapshot:
        snapshot = json.loads(strategy.snapshot)
        # Apply route points
        for old in list(trip.points):
            await db.delete(old)
        for old in list(trip.segments):
            await db.delete(old)

        for i, p in enumerate(snapshot.get("route_points", [])):
            point = TripPoint(
                trip_id=trip.id,
                position=i,
                city=p["city"],
                country=p.get("country"),
                point_type=p.get("type", "stay"),
                nights=p.get("nights", 0),
                lat=p.get("lat"),
                lng=p.get("lng"),
            )
            db.add(point)

    trip.selected_strategy_id = strategy.id
    trip.travel_style = strategy.strategy_key
    if strategy.total_price_eur:
        trip.budget_breakdown = json.dumps(
            {"transport": strategy.total_price_eur * 0.4,
             "hotels": strategy.total_price_eur * 0.35,
             "food": strategy.total_price_eur * 0.15,
             "activities": strategy.total_price_eur * 0.07,
             "buffer": strategy.total_price_eur * 0.03},
            ensure_ascii=False,
        )

    await db.commit()
    result = await db.execute(_load_trip_query().where(Trip.id == trip.id))
    return result.scalar_one()


# ── Add stop to existing trip ──────────────────────────────────────────────────

@router.post("/{trip_id}/points", response_model=TripRead)
async def add_point(trip_id: str, body: AddPointBody, db: DB):
    """Append a stay-point to the trip's route.

    Logic (intentional MVP minimum):
      - Position = max(existing positions) + 1 — always appended.
      - Coordinates resolved from DESTINATIONS by city name; left null
        when the city isn't in the curated DB (map shows other points;
        itinerary content still fetches via city name).
      - One new TripSegment created from the previous stay → new city
        with the requested mode.
      - Trip totals (budget, duration_days, selected_strategy snapshot)
        are NOT recomputed — the user's existing strategy snapshot still
        reflects the original route. Recomputing would require re-running
        the pricing engine, which is a separate larger step.
      - Itinerary cache for the new city is empty by default, so the next
        /itinerary call will fetch Places content for it.
    """
    from app.data.destinations import DESTINATIONS

    if body.nights < 0:
        raise HTTPException(status_code=400, detail="nights must be ≥ 0")
    city = (body.city or "").strip()
    if not city:
        raise HTTPException(status_code=400, detail="city is required")

    trip = await _get_trip_or_404(trip_id, db)
    logger.info("add_point: trip %s, %d existing points", trip.id, len(trip.points))

    # Resolve coords from DESTINATIONS when possible. Unknown cities still
    # get added — they just won't appear on the map (lat/lng null).
    dest = DESTINATIONS.get(city)
    lat = dest.lat if dest else None
    lng = dest.lng if dest else None
    country = body.country or (dest.country if dest else None)

    # Append: position = current max + 1. Empty trip → position 0.
    existing_positions = [p.position for p in trip.points]
    new_position = (max(existing_positions) + 1) if existing_positions else 0
    logger.info("add_point: %s @ position %d, coords=(%s,%s)", city, new_position, lat, lng)

    try:
        new_point = TripPoint(
            trip_id=trip.id,
            position=new_position,
            city=city,
            country=country,
            point_type="stay",
            nights=body.nights,
            lat=lat,
            lng=lng,
        )
        db.add(new_point)
        await db.flush()
        logger.info("add_point: new_point.id=%s after flush", new_point.id)

        previous = max(
            (p for p in trip.points if p.position < new_position),
            key=lambda p: p.position,
            default=None,
        )
        if previous is not None:
            segment = TripSegment(
                trip_id=trip.id,
                from_point_id=previous.id,
                to_point_id=new_point.id,
                mode=body.mode or "flight",
                estimated_duration_minutes=None,
                estimated_price_eur=None,
            )
            db.add(segment)
            logger.info("add_point: segment %s→%s mode=%s", previous.id, new_point.id, body.mode)

        await db.commit()
        logger.info("add_point: committed")
    except Exception:
        logger.exception("add_point failed for trip=%s city=%s", trip_id, city)
        await db.rollback()
        raise HTTPException(status_code=500, detail="failed to add point")

    result = await db.execute(_load_trip_query().where(Trip.id == trip.id))
    return result.scalar_one()


# ── User-added itinerary ideas ────────────────────────────────────────────────

@router.post("/{trip_id}/points/{city}/ideas", response_model=StayContentRead)
async def add_user_idea(
    trip_id: str,
    city: str,
    body: AddIdeaBody,
    db: DB,
):
    """Append a user-curated restaurant or activity to a stay-point.

    The idea is stored INSIDE ``TripPoint.notes`` next to Places results,
    in a dedicated ``user_ideas`` block. This way:
      - cache invalidation (?force=true or schema bump) only wipes the
        Places-fetched fields; user_ideas survive and re-merge into the
        rendered lists.
      - the frontend sees user-ideas with the same shape as Place entries
        (``types: ["user_added"]`` marker), so no UI fork.

    Returns the updated StayContent (just for this city) so the client
    can refresh the active stop without re-fetching the whole trip.
    """
    name = (body.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="name is required")
    if body.kind not in ("restaurant", "activity"):
        raise HTTPException(status_code=400, detail="kind must be restaurant|activity")

    trip = await _get_trip_or_404(trip_id, db)
    target_point = next((p for p in trip.points if p.city == city), None)
    if target_point is None:
        raise HTTPException(status_code=404, detail=f"city {city!r} not in trip")

    # Read existing notes blob (or initialise empty).
    blob: dict = {}
    if target_point.notes:
        try:
            parsed = json.loads(target_point.notes)
            if isinstance(parsed, dict):
                blob = parsed
        except json.JSONDecodeError:
            pass
    blob.setdefault("city", city)

    # user_ideas split by kind. We keep these as Place-shaped dicts so the
    # frontend renders them through the same RestaurantCard / ActivityCard
    # path. Empty rating / address — user gave free text only.
    ideas = blob.setdefault("user_ideas", {"restaurants": [], "activities": []})
    if not isinstance(ideas, dict):
        ideas = {"restaurants": [], "activities": []}
        blob["user_ideas"] = ideas
    ideas.setdefault("restaurants", [])
    ideas.setdefault("activities", [])

    new_idea = {
        "place_id": "",
        "name": name,
        "address": body.note.strip(),
        "rating": 0.0,
        "review_count": 0,
        "price_level": "",
        "google_maps_uri": "",
        "types": ["user_added"],
        "photo_names": [],
        "photo_url": "",
    }
    target_list = ideas["restaurants"] if body.kind == "restaurant" else ideas["activities"]
    target_list.append(new_idea)

    target_point.notes = json.dumps(blob, ensure_ascii=False)
    await db.commit()

    # Return the merged content the frontend should now render.
    merged = _merge_user_ideas_into_blob(blob)
    _attach_photo_urls(merged)
    return StayContentRead(**merged)


def _merge_user_ideas_into_blob(blob: dict) -> dict:
    """Produce a frontend-facing copy where user_ideas are concatenated
    into the main restaurants/activities lists. The original blob keeps
    user_ideas separate so we can re-merge on subsequent reads (or after
    Places re-fetch wipes the main lists).

    User ideas always render AFTER Places picks — keeps curated content
    on top, user's notes as additions.
    """
    out = dict(blob)   # shallow copy — we replace list values below
    ideas = blob.get("user_ideas") or {}
    if not isinstance(ideas, dict):
        return out
    user_rest = ideas.get("restaurants") or []
    user_acts = ideas.get("activities") or []
    if user_rest:
        out["restaurants"] = (out.get("restaurants") or []) + list(user_rest)
    if user_acts:
        out["activities"] = (out.get("activities") or []) + list(user_acts)
    return out


# ── Itinerary content (step 12) ────────────────────────────────────────────────

@router.get("/{trip_id}/itinerary", response_model=ItineraryResponse)
async def get_itinerary(
    trip_id: str,
    db: DB,
    force: bool = False,
):
    """Return per-stay restaurants + activities + transport tip.

    Cached in ``TripPoint.notes`` (JSON). First call hits Google Places +
    Claude; subsequent calls return cached blobs instantly. Pass
    ``?force=true`` to bypass cache (e.g. after the user changed the
    selected strategy and wants fresh content for the new style).
    """
    from app.rules import rules
    from app.services.itinerary_enricher import (
        add_transport_tips,
        enrich_trip,
        stay_content_to_dict,
    )

    trip = await _get_trip_or_404(trip_id, db)
    stays = [p for p in trip.points if p.nights > 0]
    if not stays:
        return ItineraryResponse(trip_id=trip_id, stays={})

    # Hotel tier preference comes from the selected strategy's YAML
    # config. When no strategy is selected we default to "mid" — gives
    # a reasonable middle ground for content style.
    selected = next(
        (s for s in trip.strategies if s.id == trip.selected_strategy_id),
        None,
    )
    strategy_def = rules.strategy(selected.strategy_key) if selected else None
    tier = strategy_def.hotel_tier_preference if strategy_def else "mid"

    # Cache read pass — collect cities that need fetching.
    #
    # Cache schema bumps: when we add a new top-level field to StayContent
    # (landmark, hotel_preview, …) existing blobs lack the field. We treat
    # them as stale and re-fetch instead of returning a partial response.
    # The "landmark" key acts as a version marker — added in step 14
    # alongside hotel_preview, so its presence means the blob is current.
    out: dict[str, dict] = {}
    cities_to_fetch: list[str] = []
    if not force:
        for p in stays:
            if p.notes:
                try:
                    cached = json.loads(p.notes)
                    if (
                        isinstance(cached, dict)
                        and cached.get("city") == p.city
                        and "landmark" in cached       # cache-schema marker
                    ):
                        out[p.city] = cached
                        continue
                except json.JSONDecodeError:
                    pass
            cities_to_fetch.append(p.city)
    else:
        cities_to_fetch = [p.city for p in stays]

    # Fetch missing cities from Places + Claude. Both are best-effort —
    # endpoint never 500s over an external API failure.
    if cities_to_fetch:
        fetched = await enrich_trip(cities_to_fetch, tier)
        if fetched:
            fetched = await add_transport_tips(fetched)
        # Persist into each TripPoint.notes. We preserve any pre-existing
        # user_ideas — these are user-curated content, not refreshable
        # Places data, and would otherwise be wiped on every re-fetch.
        for p in stays:
            if p.city in fetched:
                preserved_user_ideas = None
                if p.notes:
                    try:
                        existing = json.loads(p.notes)
                        if isinstance(existing, dict):
                            preserved_user_ideas = existing.get("user_ideas")
                    except json.JSONDecodeError:
                        pass
                sc = fetched[p.city]
                blob = stay_content_to_dict(sc)
                if preserved_user_ideas:
                    blob["user_ideas"] = preserved_user_ideas
                p.notes = json.dumps(blob, ensure_ascii=False)
                out[p.city] = blob
        await db.commit()

    # Coerce raw dicts into Pydantic for the response (strips unknown keys).
    # Also synthesize ``photo_url`` from the first photo_name + merge in
    # any user-added ideas (kept in a separate ``user_ideas`` block so
    # they survive Places cache rotation).
    response_stays: dict[str, StayContentRead] = {}
    for city, blob in out.items():
        try:
            merged = _merge_user_ideas_into_blob(blob)
            _attach_photo_urls(merged)
            response_stays[city] = StayContentRead(**merged)
        except Exception as e:
            # A bad cached blob shouldn't 500 the request — drop it.
            logger.warning("itinerary: bad cache for %s (%s) — skipping", city, e)
    return ItineraryResponse(trip_id=trip_id, stays=response_stays)


def _attach_photo_urls(stay_blob: dict) -> None:
    """Mutate ``stay_blob`` so every place dict carries ``photo_url`` —
    a frontend-ready URL to our /trips/places-photo proxy. Picks the first
    photo_name; places without photos get an empty string and the UI
    falls back to its gradient placeholder.

    Covers all Place-shaped fields: list collections (restaurants,
    activities) AND single optional fields (landmark, hotel_preview).

    Note the ``/trips/`` prefix: this endpoint lives in trips_router which
    is mounted under /trips by app.main. The URL produced here must match
    that mount path or the browser will 404.
    """
    def _set_url(place: dict | None, width: int = 400) -> None:
        if not isinstance(place, dict):
            return
        names = place.get("photo_names") or []
        place["photo_url"] = (
            f"/trips/places-photo/{names[0]}?w={width}" if names else ""
        )

    for key in ("restaurants", "activities"):
        for place in stay_blob.get(key) or []:
            _set_url(place, width=400)

    # Singletons get larger photos — they back hero blocks.
    _set_url(stay_blob.get("landmark"), width=200)        # round avatar
    _set_url(stay_blob.get("hotel_preview"), width=600)    # large card


@router.get("/places-photo/{photo_name:path}")
async def proxy_places_photo(photo_name: str, w: int = 400):
    """Proxy to Google Places Photos API — keeps our API key out of the
    browser. The frontend hits this with the opaque ``photo_name`` we
    surfaced via /itinerary; we forward to Google with the key, get back
    a signed CDN URL, and 302-redirect the caller to it.

    Why 302 and not stream the bytes:
      - Google returns a signed URL that the browser can fetch directly
        from CDN — no extra latency through our box.
      - Streaming would burn our bandwidth + memory per photo. With 302,
        we touch each photo exactly once (Google's signed URL is cacheable
        for hours).

    Cost note: each call to this endpoint = 1 billable Places Photos
    request ($7/1000). Frontend should set ``loading=lazy`` on <img> to
    avoid paying for off-screen photos.
    """
    from fastapi.responses import RedirectResponse
    import httpx

    if not settings.google_places_api_key:
        raise HTTPException(status_code=503, detail="Photos API not configured")

    # ``photo_name`` comes in as "places/CHIJ.../photos/AeYzG..." (slash-
    # separated). FastAPI ``:path`` converter keeps the full suffix.
    base = settings.google_places_api_base.rstrip("/")
    upstream = (
        f"{base}/v1/{photo_name}/media"
        f"?maxWidthPx={max(50, min(w, 1600))}"
        f"&key={settings.google_places_api_key}"
    )

    # follow_redirects=False so we see Google's 302 and forward it on
    # ourselves — saves a hop and lets the browser cache the signed URL.
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=False) as client:
            resp = await client.get(upstream)
    except Exception:
        logger.exception("places-photo: upstream request failed")
        raise HTTPException(status_code=502, detail="upstream error")

    if resp.status_code in (301, 302, 303, 307, 308):
        location = resp.headers.get("location")
        if location:
            # Browser will cache this redirect target on its own;
            # signed Google URLs are valid for several hours.
            return RedirectResponse(location, status_code=302)

    # Some Places photos return the bytes inline (no redirect) — pass
    # through as-is with a cache header so the browser keeps it.
    if resp.status_code == 200:
        from fastapi.responses import Response
        return Response(
            content=resp.content,
            media_type=resp.headers.get("content-type", "image/jpeg"),
            headers={"Cache-Control": "public, max-age=86400"},
        )

    logger.warning("places-photo: upstream %d for %s", resp.status_code, photo_name[:60])
    raise HTTPException(status_code=resp.status_code, detail="photo unavailable")


# ── Companion: today's plan ────────────────────────────────────────────────────

@router.get("/{trip_id}/today")
async def get_today(trip_id: str, db: DB):
    """Companion screen: today's context — plan, alerts, nearby."""
    trip = await _get_trip_or_404(trip_id, db)
    engine = TripEngine()
    return await engine.get_today(trip)
