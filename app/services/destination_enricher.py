"""
Self-extending DB: when the StrategyPlanner proposes a city that's not in
DESTINATIONS, this module asks Claude for the same structured editorial
record we use in `scripts/build_destinations.py`, validates it, and inserts
it into the in-memory cache.

The new entry persists to disk only on demand (`upsert(..., persist=True)`)
so speculative additions during a single failed run don't permanently bloat
the JSON. Real production code should persist after a successful trip; for
the demo we persist immediately so manual exploration grows the DB.
"""
from __future__ import annotations

import json
import logging
from datetime import date
from typing import Optional

from anthropic import APIError
from pydantic import ValidationError

from app.config import settings
from app.data.destination_schema import Destination
from app.data.destinations import DESTINATIONS

logger = logging.getLogger(__name__)


# Reuse the system prompt + sanitizer from the build script — single source
# of truth for "how a Destination record should look".
_ENRICH_SYSTEM_PROMPT = """You are a travel data curator. Output strict JSON only — no markdown, no preamble.

For the given city, produce ONE record with these exact fields:

{
  "name": "<canonical English name>",
  "aliases": ["<Russian variant>"],
  "country": "<canonical English country>",
  "country_code": "<ISO 3166-1 alpha-2 uppercase>",
  "region": "<sub-region or null>",
  "continent": "<Europe | Asia | Africa | North America | South America | Oceania | Middle East>",
  "lat": <float ±0.05°>,
  "lng": <float ±0.05°>,
  "tier": <1-5: 1=cheap, 5=premium>,
  "vibes": [<from CLOSED list: beach, city, nature, adventure, winter, wellness, nightlife, cultural, food, romantic, shopping, wildlife>],
  "best_months": [<integers 1-12>],
  "kid_friendly": <1-5>,
  "party_friendly": <1-5>,
  "has_airport": <bool>,
  "airport_iata": "<3-letter or null>",
  "nearest_major_hub": "<city name or null>",
  "region_hubs": [<2-4 hub city names>],
  "nearby": [{"name": "<city>", "minutes": <int>, "mode": "<flight|train|bus|car|ferry>"}],
  "one_liner": "<10-200 char>",
  "last_verified": "<YYYY-MM-DD>"
}

Output: {"destination": {...}}  — exactly that shape, no other keys.
"""


_VIBE_REMAP = {
    "diving": "adventure", "surfing": "adventure", "hiking": "adventure",
    "skiing": "winter", "snow": "winter",
    "safari": "wildlife", "spiritual": "cultural",
    "wine": "food", "music": "cultural",
    "gambling": "nightlife", "spa": "wellness",
}
_MODE_REMAP = {
    "cable car": "car", "metro": "train", "taxi": "car",
    "boat": "ferry", "speedboat": "ferry",
}
_ALLOWED_VIBES = {
    "beach", "city", "nature", "adventure", "winter",
    "wellness", "nightlife", "cultural", "food", "romantic",
    "shopping", "wildlife",
}
_ALLOWED_MODES = {"flight", "train", "bus", "car", "ferry"}


def _sanitize(rec: dict) -> dict:
    """Coerce synonym tokens to canonical literal sets — same as build script."""
    if isinstance(rec.get("vibes"), list):
        cleaned = []
        for v in rec["vibes"]:
            if isinstance(v, str):
                v_lower = v.lower().strip()
                if v_lower in _ALLOWED_VIBES:
                    cleaned.append(v_lower)
                elif v_lower in _VIBE_REMAP:
                    mapped = _VIBE_REMAP[v_lower]
                    if mapped not in cleaned:
                        cleaned.append(mapped)
        rec["vibes"] = cleaned or ["city"]
    if isinstance(rec.get("nearby"), list):
        for nb in rec["nearby"]:
            if isinstance(nb, dict) and isinstance(nb.get("mode"), str):
                m = nb["mode"].lower().strip()
                if m not in _ALLOWED_MODES:
                    nb["mode"] = _MODE_REMAP.get(m, "car")
    rec.setdefault("last_verified", date.today().isoformat())
    return rec


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        if t.endswith("```"):
            t = t.rsplit("```", 1)[0]
    return t.strip()


def _extract_json(text: str) -> Optional[str]:
    s = _strip_fences(text)
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


async def fetch_destination(name: str, country_hint: Optional[str] = None) -> Optional[Destination]:
    """
    Ask Claude for a structured Destination record for `name`. Returns None
    on any failure — caller falls back gracefully.
    """
    from app.services.ai_orchestrator import AIOrchestrator
    try:
        client = await AIOrchestrator._get_client()
    except Exception as e:
        logger.warning("destination_enricher: no Claude client (%s)", e)
        return None

    user_msg = f"City: {name!r}"
    if country_hint:
        user_msg += f", country hint: {country_hint!r}"
    user_msg += f"\nToday: {date.today().isoformat()}"

    try:
        resp = await client.messages.create(
            model=settings.anthropic_chat_model,
            max_tokens=1500,
            system=_ENRICH_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        text = "".join(b.text for b in resp.content if hasattr(b, "text"))
    except APIError as e:
        logger.warning("destination_enricher: API error for %r: %s", name, e)
        return None

    raw = _extract_json(text)
    if not raw:
        logger.warning("destination_enricher: no JSON for %r", name)
        return None

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.warning("destination_enricher: parse failed for %r: %s", name, e)
        return None

    rec = data.get("destination") if isinstance(data, dict) else None
    if not isinstance(rec, dict):
        logger.warning("destination_enricher: missing 'destination' key for %r", name)
        return None

    rec = _sanitize(rec)
    try:
        return Destination(**rec)
    except ValidationError as e:
        logger.warning("destination_enricher: validation failed for %r: %s", name, e)
        return None


async def ensure_in_db(name: str, country_hint: Optional[str] = None,
                       persist: bool = True) -> Optional[Destination]:
    """
    Look up `name` in DESTINATIONS; if missing, fetch via Claude and insert.
    Returns the Destination on success, None on fetch failure.
    """
    if dest := DESTINATIONS.get(name):
        return dest
    fetched = await fetch_destination(name, country_hint)
    if fetched is None:
        return None
    DESTINATIONS.upsert(fetched, persist=persist)
    logger.info("destination_enricher: added %r to DB", fetched.name)
    return fetched
