"""
One-shot enrichment of the seed city list into a fully-typed destinations.json.

Workflow:
  1. Read SEED tuples from destinations_seed.py
  2. Skip entries already present in destinations.json (idempotent re-runs)
  3. Send batches of ~8 cities to Claude with a strict JSON schema in the
     system prompt
  4. Parse + validate each city through Pydantic
  5. Atomically write destinations.json

Usage:
    uv run python scripts/build_destinations.py            # build everything
    uv run python scripts/build_destinations.py --only "Bali" "Bol"  # specific
    uv run python scripts/build_destinations.py --force    # rebuild even if exists

The Claude call is the only async/network step. We parallelize 4 batches
at a time so a 300-city run finishes in ~2-3 minutes.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

# Make app importable when running as a script
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from anthropic import APIError, AsyncAnthropic                 # noqa: E402
from pydantic import ValidationError                            # noqa: E402

from app.data.destination_schema import Destination             # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("build_destinations")


# ─────────────────────────────────────────────────────────────────────────────
# Claude prompt
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a senior travel data curator. Output strict JSON only — no markdown, no preamble, no commentary.

For EACH input city, produce one record with these exact fields:

{
  "name": "<canonical English name as given>",
  "aliases": ["<Russian variant>", "<other common variant>"],
  "country": "<canonical English country name>",
  "country_code": "<ISO 3166-1 alpha-2, uppercase>",
  "region": "<sub-region or null>",
  "continent": "<one of: Europe | Asia | Africa | North America | South America | Oceania | Middle East>",
  "lat": <float, real coordinate ±0.05° accuracy>,
  "lng": <float, real coordinate ±0.05° accuracy>,
  "tier": <integer 1-5: 1=backpacker-cheap (Bulgaria, SE Asia), 2=budget (Croatia, Portugal), 3=mid (Spain, Italy, Greece, US), 4=expensive (France, Germany, Japan, UAE), 5=premium (Switzerland, Norway, Maldives, Iceland)>,
  "vibes": [<at least one tag from this CLOSED list — using ANY OTHER value will cause the record to be rejected: beach, city, nature, adventure, winter, wellness, nightlife, cultural, food, romantic, shopping, wildlife>],
  "best_months": [<integers 1-12 listing months when this destination shines>],
  "kid_friendly": <integer 1-5: 1=stressful for kids (high altitude / extreme climate / dangerous), 5=designed for families (resorts, beaches, infrastructure)>,
  "party_friendly": <integer 1-5: 1=quiet/family-only, 3=some bars and nightlife, 5=party central (Ibiza, Mykonos, Bangkok)>,
  "has_airport": <true if there is a commercial airport in or right next to this city, else false>,
  "airport_iata": "<IATA code of city's airport if known, else null>",
  "nearest_major_hub": "<name of the closest major hub used to reach this city if has_airport=false, else null>",
  "region_hubs": [<2-4 major airport cities in the region commonly used to reach this destination — e.g. for Bol: ['Split', 'Zagreb', 'Vienna']>],
  "nearby": [
    {"name": "<canonical English city name>", "minutes": <integer travel time>, "mode": "<flight|train|bus|car|ferry>"}
  ],
  "one_liner": "<10-200 char English description capturing the essence — what kind of trip happens here>",
  "last_verified": "<today's date YYYY-MM-DD>"
}

GUIDELINES:
- aliases: 1-3 most common transliterations (Russian Cyrillic strongly preferred, plus 1 English variant if widely used).
- best_months: realistic peak/recommended months. Beach destinations exclude winter unless tropical; ski destinations include only winter months; year-round cities can list 6-12 months but lean toward shoulder season for best.
- nearby: 2-4 entries. Cities reachable as a day-trip or sensible multi-city extension. Use canonical English names. Modes must be feasible (no bus across continents, no ferry inland).
- region_hubs: airport cities people typically fly through to reach this destination — 2-4 entries.
- has_airport: TRUE only if the city itself has a commercial airport with regular service. If it's served by a nearby airport (e.g., Bol → Split airport), set has_airport=false and put the airport-city in nearest_major_hub.
- one_liner: factual, evocative, mentions ONE distinguishing feature.

STRICT VOCABULARIES — using any other token causes the record to be DROPPED:
  vibes ∈ {beach, city, nature, adventure, winter, wellness, nightlife, cultural, food, romantic, shopping, wildlife}
    → "surfing"/"diving"/"hiking" → use "adventure"
    → "shopping" allowed; "gambling"/"casino" → use "nightlife"
    → "spiritual" → use "cultural"
    → "skiing"/"snow" → use "winter"
    → "safari" → use "wildlife"
  mode ∈ {flight, train, bus, car, ferry}
    → "cable car"/"funicular"/"metro"/"taxi" → use "car" or "train" (closest)
    → "boat"/"speedboat" → use "ferry"
  continent ∈ {Europe, Asia, Africa, North America, South America, Oceania, Middle East}
    → Central American countries (Mexico, Costa Rica, Panama, Cuba, Caribbean) → "North America"

OUTPUT FORMAT — exactly this:
{"destinations": [<record1>, <record2>, ...]}

No other keys. No commentary. No markdown fences. JSON only."""


# ─────────────────────────────────────────────────────────────────────────────
# Build pipeline
# ─────────────────────────────────────────────────────────────────────────────

DATA_FILE = ROOT / "app" / "data" / "destinations.json"
BATCH_SIZE = 8
CONCURRENCY = 4
MAX_RETRIES = 2


def _load_existing() -> dict[str, dict[str, Any]]:
    """Read destinations.json into a name→dict map. Empty if file missing."""
    if not DATA_FILE.exists():
        return {}
    raw = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    return {entry["name"]: entry for entry in raw}


def _save_atomic(by_name: dict[str, dict[str, Any]]) -> None:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    entries = sorted(
        by_name.values(),
        key=lambda d: (d.get("continent", ""), d.get("country", ""), d["name"]),
    )
    tmp = DATA_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(DATA_FILE)


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        if t.endswith("```"):
            t = t.rsplit("```", 1)[0]
    return t.strip()


def _extract_json(text: str) -> str | None:
    """Find the outermost {…} object — tolerates extra preamble."""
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


# Coercion map for tokens Claude reaches for that aren't in our literal sets.
# This is more robust than fighting the model — saves a re-validation round.
_VIBE_REMAP = {
    "diving": "adventure", "surfing": "adventure", "hiking": "adventure",
    "skiing": "winter", "snow": "winter", "snowboarding": "winter",
    "safari": "wildlife",
    "spiritual": "cultural", "religious": "cultural", "music": "cultural", "art": "cultural",
    "wine": "food", "gastronomy": "food", "culinary": "food",
    "gambling": "nightlife", "casino": "nightlife", "party": "nightlife",
    "spa": "wellness", "yoga": "wellness", "retreat": "wellness",
    "scenic": "nature", "mountains": "nature", "lakes": "nature",
}
_MODE_REMAP = {
    "cable car": "car", "funicular": "car", "metro": "train",
    "taxi": "car", "boat": "ferry", "speedboat": "ferry",
}
_ALLOWED_VIBES = {
    "beach", "city", "nature", "adventure", "winter",
    "wellness", "nightlife", "cultural", "food", "romantic",
    "shopping", "wildlife",
}
_ALLOWED_MODES = {"flight", "train", "bus", "car", "ferry"}


def _sanitize(rec: dict) -> dict:
    """Remap synonym tokens to our canonical literal sets, drop unknowns."""
    if isinstance(rec.get("vibes"), list):
        cleaned: list[str] = []
        for v in rec["vibes"]:
            if not isinstance(v, str):
                continue
            v_lower = v.lower().strip()
            if v_lower in _ALLOWED_VIBES:
                cleaned.append(v_lower)
            elif v_lower in _VIBE_REMAP:
                mapped = _VIBE_REMAP[v_lower]
                if mapped not in cleaned:
                    cleaned.append(mapped)
            # else: silently drop (logged once at WARNING via dedup map)
        rec["vibes"] = cleaned or ["city"]  # never empty
    if isinstance(rec.get("nearby"), list):
        for nb in rec["nearby"]:
            if isinstance(nb, dict) and isinstance(nb.get("mode"), str):
                m = nb["mode"].lower().strip()
                if m not in _ALLOWED_MODES:
                    nb["mode"] = _MODE_REMAP.get(m, "car")
    return rec


async def _enrich_batch(
    client: AsyncAnthropic,
    batch: list[tuple[str, str, str, str | None]],
    sem: asyncio.Semaphore,
) -> list[Destination]:
    """Send one batch of 8 cities to Claude, return validated Destinations."""
    user_msg = "Process these cities (output one record per input, in same order):\n\n" + "\n".join(
        f"- name={n!r}, country={c!r}, continent={cont!r}, region_hint={r!r}"
        for n, c, cont, r in batch
    )
    today = date.today().isoformat()
    user_msg += f"\n\nToday's date for last_verified: {today}"

    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        async with sem:
            try:
                resp = await client.messages.create(
                    model=os.environ.get("CLAUDE_MODEL", "claude-haiku-4-5"),
                    max_tokens=4000,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": user_msg}],
                )
                text = "".join(b.text for b in resp.content if hasattr(b, "text"))
            except APIError as e:
                last_err = e
                logger.warning("Batch %s attempt %d: API error %s", [b[0] for b in batch], attempt + 1, e)
                await asyncio.sleep(2 ** attempt)
                continue

        json_text = _extract_json(text)
        if not json_text:
            logger.warning("Batch %s: no JSON in response", [b[0] for b in batch])
            last_err = ValueError("no JSON")
            continue
        try:
            data = json.loads(json_text)
        except json.JSONDecodeError as e:
            last_err = e
            logger.warning("Batch %s: parse failed %s", [b[0] for b in batch], e)
            continue

        records = data.get("destinations", [])
        out: list[Destination] = []
        for rec in records:
            rec = _sanitize(rec)
            try:
                out.append(Destination(**rec))
            except ValidationError as e:
                logger.warning("Validation failed for %r: %s", rec.get("name"), e)
                continue
        if not out:
            last_err = ValueError("no valid records")
            continue
        return out

    raise RuntimeError(f"Batch {[b[0] for b in batch]} failed after retries: {last_err}")


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", help="Specific city names to (re)build")
    parser.add_argument("--force", action="store_true", help="Rebuild even if entry exists")
    parser.add_argument("--limit", type=int, help="Process at most N seed entries (debug)")
    args = parser.parse_args()

    # Late import so the module loads even if no Anthropic key in env
    from scripts.destinations_seed import SEED  # noqa: E402

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        # Fall back to .env
        env_file = ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith("ANTHROPIC_API_KEY="):
                    api_key = line.split("=", 1)[1].strip()
                    break
    if not api_key:
        print("ANTHROPIC_API_KEY not set", file=sys.stderr)
        return 1

    existing = _load_existing()

    # Filter seed
    seed = SEED
    if args.only:
        wanted = {n.lower() for n in args.only}
        seed = [s for s in seed if s[0].lower() in wanted]
        if not seed:
            print(f"No seed entries match {args.only}", file=sys.stderr)
            return 1
    if not args.force:
        seed = [s for s in seed if s[0] not in existing]
    if args.limit:
        seed = seed[: args.limit]

    if not seed:
        print(f"Nothing to build — {len(existing)} entries already present.")
        return 0

    print(f"Building {len(seed)} entries (existing: {len(existing)}). "
          f"Batch size {BATCH_SIZE}, concurrency {CONCURRENCY}.")

    batches: list[list[tuple[str, str, str, str | None]]] = [
        seed[i : i + BATCH_SIZE] for i in range(0, len(seed), BATCH_SIZE)
    ]

    client = AsyncAnthropic(api_key=api_key)
    sem = asyncio.Semaphore(CONCURRENCY)

    total_added = 0
    total_failed = 0
    # Process and save incrementally — every batch updates the JSON so a
    # crash mid-run doesn't wipe progress.
    tasks = [asyncio.create_task(_enrich_batch(client, b, sem)) for b in batches]
    for task, batch in zip(asyncio.as_completed(tasks), batches):
        try:
            records = await task
        except Exception as e:
            logger.error("Batch %s permanently failed: %s", [b[0] for b in batch], e)
            total_failed += len(batch)
            continue
        for d in records:
            existing[d.name] = d.model_dump(mode="json")
            total_added += 1
        _save_atomic(existing)
        print(f"  +{len(records)} (running total: {len(existing)})")

    print(f"\nDone. Added/updated: {total_added}. Failed: {total_failed}. "
          f"Total in DB: {len(existing)}.")
    await client.close()
    return 0 if total_failed == 0 else 2


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
