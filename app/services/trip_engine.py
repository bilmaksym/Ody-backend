"""
Trip Engine — pricing + scheduling for the 3 strategy skeletons that the
StrategyPlanner (LLM) proposes. The split:

  StrategyPlanner (LLM):  picks cities, transport modes, philosophy of trip
  TripEngine (this):      computes distances, durations, prices, applies
                          per-trip-type adjustments (family rooms ×1.10,
                          friends apartment splits ×0.88, etc.)

The engine has no LLM calls. It does math: haversine for distances, per-km
rates per transport mode, per-night hotel rates by price tier, per-day
food/activity allowances. These are reasonable Europe-skewed estimates,
NOT real-time prices — for an MVP demo the goal is differentiated tradeoffs,
not airline-grade accuracy.

If the planner is unreachable (no API key, timeout, parse fail), we fall
back to the legacy hardcoded Ukraine→Italy template so the demo still works.
"""
import asyncio
import json
import logging
import math
from datetime import date, timedelta
from typing import Any, Optional

from app.config import settings
from app.data.destinations import DESTINATIONS
from app.models.trip import Trip
from app.rules import rules
from app.schemas.trip import TripState
from app.services.duffel_client import DuffelClient, DuffelError
from app.services.duffel_pricing import (
    FlightSegmentPrice,
    cabin_for_profile,
    price_flight_segment,
)
from app.services.stays_pricing import StayPrice, price_stay_for_city
from app.services.strategy_planner import StrategyPlanner

logger = logging.getLogger(__name__)

# Type aliases:
#   Flight quote key — (from_city, to_city, departure_date)
#   Stay quote key   — (city, check_in_date, check_out_date, travelers, hotel_tier)
# We dedupe across strategies on these tuples so the same flight/stay is
# priced once even if multiple strategies include it.
_QuoteKey = tuple[str, str, str]
_StayKey = tuple[str, str, str, int, str]


# ── Pricing constants ─────────────────────────────────────────────────────────
# Sourced from ``app/rules/fallback_pricing.yaml`` via the rule loader.
# We bind module-level UPPER_CASE aliases here so the rest of this file (and
# anything that historically reached into ``trip_engine.PRICE_PER_KM``) keeps
# working without a single call-site change. Edit the YAML, not this block.
#
# These are *fallback* numbers used when a real Duffel quote isn't available.

_fp = rules.fallback_pricing
PRICE_PER_KM:       dict[str, float] = _fp.price_per_km           # € per km per person
SPEED_KMH:          dict[str, float] = _fp.speed_kmh              # km/h door-to-door
MODE_OVERHEAD_MIN:  dict[str, int]   = _fp.mode_overhead_min      # security/boarding minutes
HOTEL_PER_NIGHT:    dict[str, float] = _fp.hotel_per_night        # € per night per person
COMFORT_BY_TIER:    dict[str, int]   = _fp.comfort_by_tier        # 1..5 narration score
DAILY_FOOD:         dict[str, float] = _fp.daily_food             # € per person per day
DAILY_ACTIVITIES:   dict[str, float] = _fp.daily_activities       # € per person per day


def haversine_km(p1: tuple, p2: tuple) -> float:
    """Great-circle distance between two (lat, lng) points in km."""
    lat1, lng1 = p1
    lat2, lng2 = p2
    if any(v is None for v in (lat1, lng1, lat2, lng2)):
        return 0.0
    rlat1, rlng1 = math.radians(lat1), math.radians(lng1)
    rlat2, rlng2 = math.radians(lat2), math.radians(lng2)
    a = (math.sin((rlat2 - rlat1) / 2) ** 2
         + math.cos(rlat1) * math.cos(rlat2) * math.sin((rlng2 - rlng1) / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(a))


def _fmt_hours(hours: float) -> str:
    """Format a duration in hours for UI strings — drop the decimal when
    the value is a whole number, keep one decimal otherwise."""
    if abs(hours - round(hours)) < 0.05:
        return f"{int(round(hours))}ч"
    return f"{hours:.1f}ч"


def _plural_transfers(n: int) -> str:
    """Russian plural for "пересадка" — used in description deltas."""
    if n == 1:
        return "пересадка"
    if 2 <= n <= 4:
        return "пересадки"
    return "пересадок"


def _check_strategy_feasibility(
    *,
    strategy_key: str,
    actual_transfers: int,
    total_segment_minutes: float,
) -> tuple[bool, str]:
    """Check the assembled strategy against ``strategies.yaml`` constraints.

    Returns ``(True, "")`` if all constraints pass; otherwise
    ``(False, reason)`` where ``reason`` is a single user-facing Russian
    sentence. Unknown strategy keys are treated as feasible (no constraints
    to violate).
    """
    strategy = rules.strategy(strategy_key)
    if strategy is None:
        return True, ""

    c = strategy.constraints
    if c.max_transfers is not None and actual_transfers > c.max_transfers:
        return False, (
            f"Эта стратегия предполагает не более {c.max_transfers} "
            f"пересадки, а маршрут содержит {actual_transfers}."
        )
    if c.max_total_duration_h is not None:
        actual_h = total_segment_minutes / 60.0
        if actual_h > c.max_total_duration_h:
            return False, (
                f"Эта стратегия предполагает дорогу до "
                f"{c.max_total_duration_h:g}ч, а маршрут занимает "
                f"{actual_h:.1f}ч."
            )
    return True, ""


# ── Travel profiles (rule-based, applied by trip type) ─────────────────────────
# Sourced from ``app/rules/trip_profiles.yaml`` via the rule loader.
# Loaded into TripState.context.preferences on trip creation. LLM reads these
# as context — it does not compute them. Edit the YAML, not this block.
#
# ``trip_profiles_legacy()`` returns the same dict-of-dicts shape the engine
# has always consumed, so existing ``.get("hotel", {})`` reads stay valid.

TRIP_PROFILES: dict[str, dict] = rules.trip_profiles_legacy()
DEFAULT_PROFILE = TRIP_PROFILES["solo"]


# ── Reference data ─────────────────────────────────────────────────────────────

# Approximate coordinates for common European cities
CITY_COORDS: dict[str, tuple[float, float]] = {
    "Kyiv": (50.450, 30.523),
    "Lviv": (49.843, 24.026),
    "Przemysl": (49.783, 22.767),
    "Krakow": (50.061, 19.937),
    "Warsaw": (52.229, 21.012),
    "Prague": (50.075, 14.437),
    "Vienna": (48.208, 16.373),
    "Milan": (45.464, 9.190),
    "Florence": (43.769, 11.256),
    "Rome": (41.902, 12.496),
    "Naples": (40.851, 14.268),
    "Amalfi": (40.634, 14.602),
    "Venice": (45.440, 12.315),
    "Barcelona": (41.385, 2.173),
    "Madrid": (40.416, -3.703),
    "Paris": (48.856, 2.352),
    "Amsterdam": (52.370, 4.895),
    "Berlin": (52.520, 13.405),
    "Zurich": (47.376, 8.541),
}

# Base route templates for common corridors (Ukraine → Italy)
# Each strategy differs in transport mix and price tier
UKRAINE_TO_ITALY_ROUTES = {
    "express": {
        "label": "Экспресс",
        "description": "Минимум пересадок, максимум времени в Италии",
        "comfort_score": 4,
        "transfers": 1,
        "travel_time_hours": 8.5,
        "price_multiplier": 1.4,
        "route_points": [
            {"city": "Kyiv", "country": "Ukraine", "type": "origin", "nights": 0},
            {"city": "Krakow", "country": "Poland", "type": "transit_airport", "nights": 0},
            {"city": "Milan", "country": "Italy", "type": "stay", "nights": 1},
            {"city": "Florence", "country": "Italy", "type": "stay", "nights": 2},
            {"city": "Rome", "country": "Italy", "type": "stay", "nights": 3},
        ],
        "segments": [
            {"from": "Kyiv", "to": "Krakow", "mode": "train", "duration_min": 540},
            {"from": "Krakow", "to": "Milan", "mode": "flight", "duration_min": 135},
            {"from": "Milan", "to": "Florence", "mode": "train", "duration_min": 105},
            {"from": "Florence", "to": "Rome", "mode": "train", "duration_min": 90},
        ],
    },
    "economy": {
        "label": "Экономный",
        "description": "Максимум Италии при минимальном бюджете",
        "comfort_score": 2,
        "transfers": 3,
        "travel_time_hours": 18.0,
        "price_multiplier": 0.65,
        "route_points": [
            {"city": "Kyiv", "country": "Ukraine", "type": "origin", "nights": 0},
            {"city": "Lviv", "country": "Ukraine", "type": "transit", "nights": 0},
            {"city": "Krakow", "country": "Poland", "type": "transit_airport", "nights": 0},
            {"city": "Milan", "country": "Italy", "type": "stay", "nights": 1},
            {"city": "Florence", "country": "Italy", "type": "stay", "nights": 3},
            {"city": "Rome", "country": "Italy", "type": "stay", "nights": 3},
        ],
        "segments": [
            {"from": "Kyiv", "to": "Lviv", "mode": "train", "duration_min": 360},
            {"from": "Lviv", "to": "Krakow", "mode": "bus", "duration_min": 210},
            {"from": "Krakow", "to": "Milan", "mode": "flight", "duration_min": 135},
            {"from": "Milan", "to": "Florence", "mode": "bus", "duration_min": 210},
            {"from": "Florence", "to": "Rome", "mode": "train", "duration_min": 90},
        ],
    },
    "comfort": {
        "label": "Комфорт",
        "description": "Неспешно, с удовольствием, без лишней суеты",
        "comfort_score": 5,
        "transfers": 1,
        "travel_time_hours": 7.0,
        "price_multiplier": 1.8,
        "route_points": [
            {"city": "Kyiv", "country": "Ukraine", "type": "origin", "nights": 0},
            {"city": "Warsaw", "country": "Poland", "type": "transit_airport", "nights": 0},
            {"city": "Milan", "country": "Italy", "type": "stay", "nights": 2},
            {"city": "Florence", "country": "Italy", "type": "stay", "nights": 3},
            {"city": "Rome", "country": "Italy", "type": "stay", "nights": 3},
        ],
        "segments": [
            {"from": "Kyiv", "to": "Warsaw", "mode": "train", "duration_min": 480},
            {"from": "Warsaw", "to": "Milan", "mode": "flight", "duration_min": 155},
            {"from": "Milan", "to": "Florence", "mode": "train", "duration_min": 105},
            {"from": "Florence", "to": "Rome", "mode": "train", "duration_min": 90},
        ],
    },
}

# Base price estimates (EUR per person) for Ukraine → Italy, 8 days
BASE_PRICES = {
    "express": {"transport": 380, "hotels": 520, "food": 280, "activities": 160, "buffer": 100},
    "economy": {"transport": 220, "hotels": 320, "food": 200, "activities": 100, "buffer": 60},
    "comfort": {"transport": 580, "hotels": 820, "food": 360, "activities": 220, "buffer": 140},
}


class TripEngine:
    """
    Deterministic trip logic. No LLM calls here — only calculations.
    """

    @staticmethod
    def to_trip_state(trip: Trip) -> TripState:
        """Convert ORM Trip → canonical TripState for AI and frontend."""
        must_haves = json.loads(trip.must_haves) if trip.must_haves else []
        avoid = json.loads(trip.avoid) if trip.avoid else []
        budget_breakdown = json.loads(trip.budget_breakdown) if trip.budget_breakdown else None

        profile = TRIP_PROFILES.get(trip.travel_style or "", DEFAULT_PROFILE)

        context = {
            "origin_city": trip.origin_city,
            "origin_country": trip.origin_country,
            "destination_country": trip.destination_country,
            "destination_city": trip.destination_city,
            # Flat keys used by rule-based fallback + intent upgrade check
            "date_start": trip.date_start,
            "date_end": trip.date_end,
            "duration_days": trip.duration_days,
            "travelers": trip.travelers,
            "budget_amount": trip.budget_amount,
            "budget_currency": trip.budget_currency,
            "style": trip.travel_style,
            "travel_style": trip.travel_style,
            "must_haves": must_haves,
            "avoid": avoid,
            # Discovery fields — see KNOWLEDGE_PROFILE in ai_orchestrator.py.
            "kids_ages": trip.kids_ages,
            "meeting_purpose": trip.meeting_purpose,
            "trip_driver": trip.trip_driver,
            "group_vibe": trip.group_vibe,
            "vibe": trip.vibe,
            "comfort_level": trip.comfort_level,
            "country_count": trip.country_count,
            # Travel profile — rule-based defaults applied by trip type.
            # LLM reads this as context; backend uses it for scoring and strategy adjustments.
            "preferences": {
                "hotel": profile["hotel"],
                "pace": profile["pace"],
                "transport": profile["transport"],
            },
        }

        route = {
            "points": [
                {
                    "id": p.id,
                    "city": p.city,
                    "country": p.country,
                    "type": p.point_type,
                    "nights": p.nights,
                    "lat": p.lat,
                    "lng": p.lng,
                }
                for p in trip.points
            ],
            "segments": [
                {
                    "from": s.from_point_id,
                    "to": s.to_point_id,
                    "mode": s.mode,
                    "duration_minutes": s.estimated_duration_minutes,
                    "price_eur": s.estimated_price_eur,
                }
                for s in trip.segments
            ],
        }

        return TripState(
            trip_id=trip.id,
            status=trip.status,
            context=context,
            route=route,
            budget_breakdown=budget_breakdown,
            selected_strategy_id=trip.selected_strategy_id,
        )

    async def generate_strategies(self, trip: Trip) -> list[dict[str, Any]]:
        """
        Generate strategies. Three-stage:
          1. StrategyPlanner (LLM) proposes N different city skeletons
             (N = entries in strategies.yaml) based on the user's
             vibe / destination / discovery answers.
          2. Duffel quotes the flight segments + stays in parallel — one
             call per unique (from, to, date)/(city, dates, tier) across
             all skeletons.
          3. _price_skeletons assembles the priced strategies, using the
             Duffel quote when available and the haversine/tier estimate
             when not.
          4. _assign_factual_descriptions writes one-line descriptions
             deterministically from tradeoffs — no LLM round-trip, no
             hallucinations. Metrics on the card already show price /
             duration / transfers; description carries the *delta vs
             baseline* so each card has a unique value-prop.

        On planner failure (network, parse, no API key) we fall back to the
        legacy Ukraine→Italy template so the demo never sees an empty screen.
        Duffel is best-effort: failure → all flights/stays use estimate
        pricing, strategy.source = "estimate".
        """
        trip_state = self.to_trip_state(trip)
        skeletons = await StrategyPlanner().plan(trip_state)
        if not skeletons:
            logger.info("StrategyPlanner unavailable — using legacy Italy template")
            return self._legacy_italy_strategies(trip)

        # Flights and stays are independent — fetch both in parallel to halve
        # the worst-case wait. Each gatherer is best-effort: failure returns
        # an empty dict, leaving all those segments/stays on the estimate path.
        duffel_quotes, stay_quotes = await asyncio.gather(
            self._gather_duffel_quotes(trip, skeletons),
            self._gather_stay_quotes(trip, skeletons),
        )
        priced = self._price_skeletons(
            trip, skeletons,
            duffel_quotes=duffel_quotes,
            stay_quotes=stay_quotes,
        )
        return self._assign_factual_descriptions(priced)

    # ─── Factual descriptions (deterministic, no LLM) ────────────────────────

    @staticmethod
    def _assign_factual_descriptions(
        priced: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Replace narrator output with short, tradeoff-based facts.

        Each strategy gets one line that highlights its unique value vs the
        YAML-marked baseline strategy. The card's metrics block already
        shows price / duration / transfers — duplicating those in prose
        would just bloat the card. The description here answers "why pick
        THIS over the baseline?" in one phrase.

        Rationale is cleared — narrator's "ты едешь один и..." copy added
        more noise than value. If we want it back later, do it in a
        separate Insights step.
        """
        baseline = rules.baseline_strategy()
        for s in priced:
            s["rationale"] = ""
            if s["id"] == baseline.key:
                # The baseline doesn't have a vs-itself delta — describe
                # what makes it the anchor instead.
                comfort = s.get("comfort_score") or 0
                if comfort:
                    s["description"] = f"Самый высокий комфорт — {comfort}/5"
                else:
                    s["description"] = "Базовый вариант комфорта"
                continue

            tradeoffs = s.get("tradeoffs") or {}
            saves_eur = int(tradeoffs.get("saves_vs_baseline_eur",
                                          tradeoffs.get("saves_vs_comfort_eur", 0)))
            saves_h = float(tradeoffs.get("saves_vs_baseline_hours",
                                           tradeoffs.get("saves_vs_comfort_hours", 0)))
            extra_transfers = int(tradeoffs.get("transfers_vs_baseline",
                                                 tradeoffs.get("transfers_vs_comfort", 0)))

            parts: list[str] = []
            # Money — show the bigger of "saves" or "extra" with a sign-aware verb.
            if saves_eur >= 50:
                parts.append(f"Сэкономишь €{saves_eur}")
            elif saves_eur <= -50:
                parts.append(f"Доплата €{abs(saves_eur)}")
            # Time — only mention if the swing is meaningful (≥ 0.5h).
            if saves_h >= 0.5:
                parts.append(f"быстрее на {_fmt_hours(saves_h)}")
            elif saves_h <= -0.5:
                parts.append(f"дольше на {_fmt_hours(abs(saves_h))}")
            # Transfers — only when different from baseline.
            if extra_transfers >= 1:
                parts.append(f"+{extra_transfers} {_plural_transfers(extra_transfers)}")
            elif extra_transfers <= -1:
                parts.append(f"-{abs(extra_transfers)} {_plural_transfers(abs(extra_transfers))}")

            s["description"] = ", ".join(parts).capitalize() if parts else ""
        return priced

    # ─── Duffel quote batching (NEW) ─────────────────────────────────────────

    @staticmethod
    def _segment_dates(skeleton: dict[str, Any], start_iso: Optional[str]) -> Optional[list[str]]:
        """Approximate departure date for each transport segment in a skeleton.

        Logic: depart trip.date_start, accumulate nights per stay point in
        the order they appear, and a segment from city X departs on
        start_date + (nights accumulated up to and through X).

        This is an approximation, not a flight schedule lookup — good enough
        for Duffel to return offers on a plausible date. Returns None if
        ``start_iso`` is missing or malformed (in which case Duffel pricing
        can't anchor and we fall back to estimates for the whole skeleton).
        """
        if not start_iso:
            return None
        try:
            start = date.fromisoformat(start_iso)
        except ValueError:
            logger.debug("trip.date_start unparseable (%r) — skipping Duffel quotes", start_iso)
            return None

        points = skeleton.get("route_points", [])
        segments = skeleton.get("transport_segments", [])

        # Earliest "depart from city X" date. We use the first appearance of
        # each city as the anchor (transit cities have 0 nights so the offset
        # matches the segment they immediately enter).
        cumulative_days_before_city: dict[str, int] = {}
        cumulative = 0
        for p in points:
            city = p.get("city", "")
            if city and city not in cumulative_days_before_city:
                cumulative_days_before_city[city] = cumulative
            cumulative += max(int(p.get("nights", 0) or 0), 0)

        dates: list[str] = []
        for seg in segments:
            from_city = seg.get("from", "")
            offset = cumulative_days_before_city.get(from_city, len(dates))
            dates.append((start + timedelta(days=offset)).isoformat())
        return dates

    async def _gather_duffel_quotes(
        self, trip: Trip, skeletons: list[dict[str, Any]]
    ) -> dict[_QuoteKey, Optional[FlightSegmentPrice]]:
        """Fetch real EUR prices for every unique flight segment across all
        skeletons. Returns ``{}`` (and skips the work) if Duffel isn't
        configured. Non-fatal: any per-segment failure is logged and the
        result for that key is None, which downstream treats as "use estimate".

        Why pre-fetch instead of in-line during pricing:
          - Lets us run all segments in parallel (asyncio.gather) instead of
            serializing 3 skeletons × 3 segments = up to 9 sequential 3-sec calls.
          - Lets us dedupe: if "Kyiv→Rome on 2026-07-01" appears in both the
            express and comfort skeletons, we ask Duffel once.
          - Keeps _price_skeletons sync — only this one new async step in the
            engine, no chain reaction through the rest of the API surface.
        """
        if not settings.duffel_access_token:
            return {}

        travelers = max(trip.travelers or 1, 1)
        profile_key = trip.travel_style or "solo"
        cabin = cabin_for_profile(profile_key)

        # Collect unique (from, to, date) keys + the max_connections the
        # strategy asks for (so e.g. express never gets a 2-stop offer).
        # When the same segment appears in multiple strategies with different
        # max_connections, we widen — we want all reasonable offers in the
        # batch and rely on per-strategy feasibility check at assembly time.
        unique_keys: dict[_QuoteKey, Optional[int]] = {}
        for sk in skeletons:
            dates = self._segment_dates(sk, trip.date_start)
            if dates is None:
                continue
            strategy_key = sk.get("key", "")
            strategy = rules.strategy(strategy_key)
            sk_max_conn: Optional[int] = (
                strategy.constraints.max_transfers
                if strategy and strategy.constraints.max_transfers is not None
                else None
            )
            for seg, dep_date in zip(sk.get("transport_segments", []), dates):
                if seg.get("mode") != "flight":
                    continue
                from_c = seg.get("from", "")
                to_c = seg.get("to", "")
                if not from_c or not to_c:
                    continue
                key: _QuoteKey = (from_c, to_c, dep_date)
                prev = unique_keys.get(key, "<unset>")
                if prev == "<unset>":
                    unique_keys[key] = sk_max_conn
                else:
                    # Widen if any strategy is more permissive
                    if prev is None or (sk_max_conn is not None and sk_max_conn > prev):
                        unique_keys[key] = sk_max_conn

        if not unique_keys:
            return {}

        # Share one DuffelClient across all calls — keeps the TCP connection
        # warm and avoids ``__aenter__`` overhead per segment.
        results: dict[_QuoteKey, Optional[FlightSegmentPrice]] = {}
        try:
            async with DuffelClient.from_settings() as client:
                tasks = [
                    price_flight_segment(
                        from_city=k[0], to_city=k[1], departure_date=k[2],
                        travelers=travelers, cabin_class=cabin,
                        max_connections=mc, client=client,
                    )
                    for k, mc in unique_keys.items()
                ]
                gathered = await asyncio.gather(*tasks, return_exceptions=True)
            for key, outcome in zip(unique_keys.keys(), gathered):
                if isinstance(outcome, DuffelError):
                    logger.warning("Duffel quote %s→%s on %s: %s",
                                   key[0], key[1], key[2], outcome)
                    results[key] = None
                elif isinstance(outcome, Exception):
                    logger.warning("Unexpected Duffel error for %s→%s on %s: %r",
                                   key[0], key[1], key[2], outcome)
                    results[key] = None
                else:
                    results[key] = outcome  # may itself be None (no EUR offer)
        except Exception:
            # Auth, DNS, anything that breaks the whole batch. Quotes stay
            # empty → every flight segment falls back to estimates. Log and
            # move on — never 500 the strategy endpoint over Duffel.
            logger.exception("Duffel batch quoting failed — falling back to estimates")
            return {}
        return results

    # ─── Stays quote batching (NEW) ──────────────────────────────────────────

    @staticmethod
    def _stay_date_ranges(
        skeleton: dict[str, Any], start_iso: Optional[str]
    ) -> Optional[list[tuple[str, str, int]]]:
        """For each stay-point with nights > 0, return ``(check_in, check_out,
        route_point_index)``. The index lets ``_price_skeletons`` find the
        right point to write back the hotel info on.

        Cumulative-nights logic: stay i's check-in is start + sum of nights
        of all preceding stay-points. transit points (nights=0) don't shift
        anything — they just don't produce a hotel quote.

        Returns ``None`` if start_iso is missing/malformed (no anchor → no
        Duffel pricing possible).
        """
        if not start_iso:
            return None
        try:
            start = date.fromisoformat(start_iso)
        except ValueError:
            return None

        points = skeleton.get("route_points", [])
        cumulative = 0
        out: list[tuple[str, str, int]] = []
        for idx, p in enumerate(points):
            nights = max(int(p.get("nights", 0) or 0), 0)
            if nights <= 0:
                continue
            check_in = (start + timedelta(days=cumulative)).isoformat()
            check_out = (start + timedelta(days=cumulative + nights)).isoformat()
            out.append((check_in, check_out, idx))
            cumulative += nights
        return out

    async def _gather_stay_quotes(
        self, trip: Trip, skeletons: list[dict[str, Any]]
    ) -> dict[_StayKey, Optional[StayPrice]]:
        """Fetch real EUR prices for every unique (city, dates, tier) across
        all skeletons. Same best-effort contract as ``_gather_duffel_quotes``:
        no token → empty dict; any per-stay error → that key maps to None;
        whole-batch error → empty dict, all stays use estimate fallback.

        The tier comes from the strategy's hotel_tier_preference, so the same
        city appearing in economy and comfort skeletons gets quoted TWICE
        with different tiers — and ends up with different hotels (the budget
        and 75th-percentile picks). That's intentional — without it the two
        strategies would carry the same hotel price.
        """
        if not settings.duffel_access_token:
            return {}

        travelers = max(trip.travelers or 1, 1)

        unique_keys: dict[_StayKey, None] = {}
        for sk in skeletons:
            ranges = self._stay_date_ranges(sk, trip.date_start)
            if ranges is None:
                continue
            strategy = rules.strategy(sk.get("key", ""))
            tier = (
                strategy.hotel_tier_preference if strategy
                else sk.get("price_tier", "mid")
            )
            points = sk.get("route_points", [])
            for check_in, check_out, idx in ranges:
                city = points[idx].get("city", "") if idx < len(points) else ""
                if not city:
                    continue
                key: _StayKey = (city, check_in, check_out, travelers, tier)
                unique_keys.setdefault(key, None)

        if not unique_keys:
            return {}

        results: dict[_StayKey, Optional[StayPrice]] = {}
        try:
            async with DuffelClient.from_settings() as client:
                tasks = [
                    price_stay_for_city(
                        city=k[0], check_in_date=k[1], check_out_date=k[2],
                        travelers=k[3], hotel_tier_preference=k[4],
                        client=client,
                    )
                    for k in unique_keys
                ]
                gathered = await asyncio.gather(*tasks, return_exceptions=True)
            for key, outcome in zip(unique_keys.keys(), gathered):
                if isinstance(outcome, DuffelError):
                    logger.warning("Duffel Stays quote %s on %s..%s tier=%s: %s",
                                   key[0], key[1], key[2], key[4], outcome)
                    results[key] = None
                elif isinstance(outcome, Exception):
                    logger.warning("Unexpected Stays error for %s on %s..%s: %r",
                                   key[0], key[1], key[2], outcome)
                    results[key] = None
                else:
                    results[key] = outcome  # may itself be None
        except Exception:
            logger.exception("Duffel Stays batch failed — falling back to estimates")
            return {}
        return results

    # ─── Pricing engine ───────────────────────────────────────────────────

    def _price_skeletons(
        self,
        trip: Trip,
        skeletons: list[dict[str, Any]],
        duffel_quotes: Optional[dict[_QuoteKey, Optional[FlightSegmentPrice]]] = None,
        stay_quotes: Optional[dict[_StayKey, Optional[StayPrice]]] = None,
    ) -> list[dict[str, Any]]:
        """Assemble priced strategies from skeletons.

        ``duffel_quotes`` (when supplied) overrides per-km estimates for
        flight segments. ``stay_quotes`` (when supplied) overrides the
        per-night tier estimates for stay-points. Anything not covered by
        a quote — non-flight modes, unknown cities, Duffel returned None —
        keeps the legacy haversine + tier-factor pricing.
        """
        duffel_quotes = duffel_quotes or {}
        stay_quotes = stay_quotes or {}
        # Precompute segment_date AND stay_date_range per skeleton so the
        # inner loops can look up quotes by the same key the gatherer used.
        segment_dates_by_sk_idx: dict[int, Optional[list[str]]] = {
            i: self._segment_dates(sk, trip.date_start)
            for i, sk in enumerate(skeletons)
        }
        stay_ranges_by_sk_idx: dict[int, Optional[list[tuple[str, str, int]]]] = {
            i: self._stay_date_ranges(sk, trip.date_start)
            for i, sk in enumerate(skeletons)
        }

        travelers = max(trip.travelers or 1, 1)
        duration = trip.duration_days or sum(
            sum(p.get("nights", 0) for p in sk.get("route_points", []))
            for sk in skeletons[:1]
        ) or 7
        profile = TRIP_PROFILES.get(trip.travel_style or "", DEFAULT_PROFILE)
        price_adj = profile.get("price_adj", 1.0)
        comfort_floor = profile.get("comfort_floor", 2)
        max_transfers = profile["pace"].get("max_transfers_total", 4)
        labels_override = profile.get("strategy_labels", {})

        priced: list[dict[str, Any]] = []
        for sk_idx, sk in enumerate(skeletons):
            key = sk.get("key", "express")
            tier = sk.get("price_tier", "mid")
            points = sk.get("route_points", [])
            segments = sk.get("transport_segments", [])
            seg_dates = segment_dates_by_sk_idx.get(sk_idx) or []

            # Look up coordinates for every city the planner mentions —
            # both stay points and transport endpoints. Priority order:
            #   1. coords on the route_point itself (planner provided)
            #   2. DESTINATIONS DB (curated, 313 cities — handles aliases)
            #   3. legacy CITY_COORDS (small Europe set, kept for fallback)
            # If all three miss, we leave (None, None) and segment haversine
            # returns 0 — the validator catches this in self-extension flow.
            coord_by_city: dict[str, tuple[Optional[float], Optional[float]]] = {}

            def _resolve(city: str) -> tuple[Optional[float], Optional[float]]:
                if not city:
                    return (None, None)
                if c := DESTINATIONS.coords(city):
                    return c
                return CITY_COORDS.get(city, (None, None))

            for p in points:
                lat, lng = p.get("lat"), p.get("lng")
                if lat is None or lng is None:
                    lat, lng = _resolve(p.get("city", ""))
                    p["lat"], p["lng"] = lat, lng
                coord_by_city[p.get("city", "")] = (lat, lng)
            for seg in segments:
                for endpoint in (seg.get("from", ""), seg.get("to", "")):
                    if endpoint and endpoint not in coord_by_city:
                        coord_by_city[endpoint] = _resolve(endpoint)

            # Compute per-segment metrics. Two paths:
            #   - Duffel quote available: take its price + duration verbatim.
            #     ``price_adj`` is NOT applied — Duffel returns the actual
            #     market price; per-trip-type adjustment is a model-only thing.
            #   - No quote (non-flight mode, no offer, Duffel disabled):
            #     haversine × per-km tables as before; ``price_adj`` applies
            #     to the aggregate at the end.
            transport_cost = 0.0
            transport_cost_duffel = 0.0      # tracked separately to skip price_adj
            total_segment_minutes = 0.0
            flight_segments_count = 0
            flight_segments_with_quote = 0
            for seg_idx, seg in enumerate(segments):
                mode = seg.get("mode", "train")
                from_city = seg.get("from", "")
                to_city = seg.get("to", "")
                dep_date = seg_dates[seg_idx] if seg_idx < len(seg_dates) else ""

                quote: Optional[FlightSegmentPrice] = None
                if mode == "flight":
                    flight_segments_count += 1
                    quote = duffel_quotes.get((from_city, to_city, dep_date))

                if quote is not None:
                    seg["estimated_price_eur"] = round(quote.price_eur)
                    seg["estimated_duration_minutes"] = quote.duration_minutes
                    seg["source"] = "duffel"
                    seg["offer_id"] = quote.offer_id
                    seg["carrier"] = quote.carrier_name
                    seg["carrier_iata"] = quote.carrier_iata
                    transport_cost_duffel += quote.price_eur
                    total_segment_minutes += quote.duration_minutes
                    flight_segments_with_quote += 1
                else:
                    from_c = coord_by_city.get(from_city, (None, None))
                    to_c = coord_by_city.get(to_city, (None, None))
                    km = haversine_km(from_c, to_c)
                    speed = SPEED_KMH.get(mode, 100)
                    price_km = PRICE_PER_KM.get(mode, 0.10)
                    overhead = MODE_OVERHEAD_MIN.get(mode, 10)
                    seg_min = (km / speed) * 60 + overhead
                    seg_price = km * price_km * travelers
                    seg["estimated_duration_minutes"] = round(seg_min)
                    seg["estimated_price_eur"] = round(seg_price)
                    seg["source"] = "estimate"
                    transport_cost += seg_price
                    total_segment_minutes += seg_min

            # Hotel cost: per-stay-point now (was per-strategy aggregate).
            # Two paths per stay:
            #   - Duffel Stays quote available → take its total_amount as-is.
            #     ``price_adj`` is NOT applied (real market price).
            #   - No quote → legacy per-tier × city-factor × nights × travelers
            #     estimate; ``price_adj`` applies at aggregate time.
            #
            # The tier comes from the *strategy*, not the per-skeleton
            # ``price_tier`` field, so two strategies that both visit the
            # same city get different hotels (budget → cheapest pick,
            # comfort → 75th-percentile pick). That's how the strategies
            # are made distinguishable at the hotel axis.
            strategy_def = rules.strategy(key)
            stay_tier_pref = (
                strategy_def.hotel_tier_preference if strategy_def else tier
            )
            base_per_night = HOTEL_PER_NIGHT.get(tier, 110)
            stay_ranges = stay_ranges_by_sk_idx.get(sk_idx) or []
            ranges_by_point_idx = {idx: (ci, co) for ci, co, idx in stay_ranges}

            hotel_cost = 0.0            # estimate-priced — price_adj applies
            hotel_cost_duffel = 0.0     # real-priced — no adjustment
            stays_count = 0
            stays_with_quote = 0
            for p_idx, p in enumerate(points):
                nights = max(int(p.get("nights", 0) or 0), 0)
                if nights <= 0:
                    continue
                stays_count += 1
                city = p.get("city", "")
                quote: Optional[StayPrice] = None
                range_tuple = ranges_by_point_idx.get(p_idx)
                if range_tuple and city:
                    check_in, check_out = range_tuple
                    quote_key: _StayKey = (
                        city, check_in, check_out, travelers, stay_tier_pref,
                    )
                    quote = stay_quotes.get(quote_key)

                if quote is not None:
                    hotel_cost_duffel += quote.total_price_eur
                    p["hotel_name"] = quote.hotel_name
                    p["hotel_rating"] = quote.rating
                    p["hotel_review_score"] = quote.review_score
                    p["hotel_source"] = "duffel"
                    p["hotel_accommodation_id"] = quote.accommodation_id
                    p["hotel_price_per_night"] = round(quote.price_per_night_eur)
                    p["hotel_total_eur"] = round(quote.total_price_eur)
                    stays_with_quote += 1
                else:
                    city_dest = DESTINATIONS.get(city)
                    city_tier = city_dest.tier if city_dest else 3
                    # Tier 1=0.6×, 2=0.85×, 3=1.0×, 4=1.4×, 5=2.0×
                    factor = {1: 0.6, 2: 0.85, 3: 1.0, 4: 1.4, 5: 2.0}.get(city_tier, 1.0)
                    per_night = base_per_night * factor
                    stay_cost = per_night * nights * travelers
                    hotel_cost += stay_cost
                    p["hotel_source"] = "estimate"
                    p["hotel_price_per_night"] = round(per_night)
                    p["hotel_total_eur"] = round(stay_cost)

            total_nights = sum(p.get("nights", 0) for p in points)

            # Daily costs scale with duration (not just stay nights — covers
            # transit days too)
            # Daily food/activities scale with duration AND with the
            # strategy's experience_profile ratios. The ratios are the
            # main mechanism that gives single-city trips (Kyiv→Barcelona)
            # contrast: economy spends €15/day on food, comfort €40/day
            # for the same Barcelona — that's the experience profile.
            exp = strategy_def.experience_profile if strategy_def else None
            food_ratio = exp.daily_food_ratio if exp else 1.0
            activities_ratio = exp.daily_activities_ratio if exp else 1.0
            food_cost = DAILY_FOOD.get(tier, 50) * duration * travelers * food_ratio
            activities_cost = DAILY_ACTIVITIES.get(tier, 30) * duration * travelers * activities_ratio

            # Apply per-trip-type adjustment (family rooms cost more, friends
            # apartments cost less per head, etc.) to the *estimate-priced*
            # portion only. Duffel-quoted segments and stays are already at
            # market rates — multiplying them by 1.20 because the trip is
            # "business" would lie about the actual cost.
            transport_cost *= price_adj
            hotel_cost *= price_adj
            transport_cost_total = transport_cost + transport_cost_duffel
            hotel_cost_total = hotel_cost + hotel_cost_duffel
            buffer = (transport_cost_total + hotel_cost_total + food_cost + activities_cost) * 0.05

            total = round(transport_cost_total + hotel_cost_total + food_cost + activities_cost + buffer)

            actual_transfers = max(0, len(segments) - 1)
            # Display value: clipped by profile cap (UI uses this).
            transfers = min(actual_transfers, max_transfers)
            comfort_score = max(COMFORT_BY_TIER.get(tier, 3), comfort_floor)

            # Feasibility check vs the strategy's hard constraint (independent
            # of the profile cap above). If violated, the strategy isn't
            # removed — surfaced with feasible=False + a reason. CLAUDE.md:
            # "backend проверяет реальность", не маскирует её.
            feasible, infeasibility_reason = _check_strategy_feasibility(
                strategy_key=key,
                actual_transfers=actual_transfers,
                total_segment_minutes=total_segment_minutes,
            )

            # Provenance: did this strategy use real prices, estimates, or a mix?
            # Counts flights AND stays together — a strategy is fully "duffel"
            # only if both transport and accommodation came from Duffel.
            quotable = flight_segments_count + stays_count
            with_quote = flight_segments_with_quote + stays_with_quote
            if quotable == 0:
                source = "estimate"
            elif with_quote == quotable:
                source = "duffel"
            elif with_quote == 0:
                source = "estimate"
            else:
                source = "mixed"

            priced.append({
                "id": key,
                "label": labels_override.get(key, sk.get("label", "Маршрут")),
                "description": sk.get("description", ""),
                "rationale": sk.get("rationale", ""),
                "price_tier": tier,
                "total_price": total,
                "travel_time_hours": round(total_segment_minutes / 60, 1),
                "transfers": transfers,
                "comfort_score": comfort_score,
                "route_points": points,
                "segments": segments,
                "budget_breakdown": {
                    "transport": round(transport_cost_total),
                    "hotels": round(hotel_cost_total),
                    "food": round(food_cost),
                    "activities": round(activities_cost),
                    "buffer": round(buffer),
                },
                # New fields (step 4). Existing frontend ignores unknown keys.
                "feasible": feasible,
                "infeasibility_reason": infeasibility_reason,
                "source": source,
                # Priority sub-badge from strategies.yaml (step 7) — shown
                # on the strategy card so the user sees what THIS variant
                # optimises for (budget / time / comfort).
                "priority_label": (strategy_def.priority_label_ru
                                   if strategy_def else ""),
                # In-city experience profile (step 10). Three short labels
                # rendered on the card so users see how the SAME city is
                # lived differently per strategy. Empty strings render
                # nothing on the frontend.
                "experience": (
                    {
                        "accommodation_style": exp.accommodation_style_ru,
                        "food_style": exp.food_style_ru,
                        "activity_style": exp.activity_style_ru,
                        "pace": exp.pace_ru,
                    }
                    if exp else {}
                ),
            })

        # Sort by YAML order in strategies.yaml — adding a 4th strategy
        # entry pushes it into the sorted output without any code change.
        priced.sort(key=lambda s: rules.strategy_index(s["id"]))
        return self._attach_tradeoffs(priced)

    @staticmethod
    def _attach_tradeoffs(strategies: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Compute deltas vs the baseline strategy. LLM narrates these later.

        The baseline is whichever strategy has ``baseline: true`` in
        strategies.yaml — by default that's "comfort", but renaming or
        replacing the baseline is a one-line YAML edit. Tradeoffs are
        always relative to a single anchor so cross-strategy comparisons
        on the UI ("saves €X, adds Y hours") are meaningful.
        """
        baseline_key = rules.baseline_strategy().key
        baseline = next((s for s in strategies if s["id"] == baseline_key), None)
        if baseline is None:
            # The planner returned strategies but not the baseline one.
            # Skip tradeoffs rather than anchor against the wrong baseline.
            return strategies
        for s in strategies:
            s["tradeoffs"] = {
                "saves_vs_baseline_eur": round(baseline["total_price"] - s["total_price"]),
                "saves_vs_baseline_hours": round(
                    baseline["travel_time_hours"] - s["travel_time_hours"], 1
                ),
                "transfers_vs_baseline": s["transfers"] - baseline["transfers"],
                "comfort_delta": round(
                    (s["comfort_score"] - baseline["comfort_score"]) / 5, 2
                ),
                # Legacy keys kept for backward-compat with the existing UI
                # that still reads "saves_vs_comfort_eur". Will drop once
                # the frontend reads the new names.
                "saves_vs_comfort_eur": round(baseline["total_price"] - s["total_price"]),
                "saves_vs_comfort_hours": round(
                    baseline["travel_time_hours"] - s["travel_time_hours"], 1
                ),
                "transfers_vs_comfort": s["transfers"] - baseline["transfers"],
            }
        return strategies

    # ─── Legacy fallback (no LLM) ────────────────────────────────────────

    def _legacy_italy_strategies(self, trip: Trip) -> list[dict[str, Any]]:
        """Hardcoded Ukraine→Italy template — only used when planner fails."""
        travelers = trip.travelers or 1
        duration = trip.duration_days or 8
        day_ratio = duration / 8.0
        profile = TRIP_PROFILES.get(trip.travel_style or "", DEFAULT_PROFILE)
        price_adj = profile.get("price_adj", 1.0)
        comfort_floor = profile.get("comfort_floor", 2)
        max_transfers = profile["pace"].get("max_transfers_total", 4)
        labels = profile.get("strategy_labels", {})

        strategies = []
        for key, template in UKRAINE_TO_ITALY_ROUTES.items():
            base = BASE_PRICES[key]
            total = sum(
                round(v * travelers * day_ratio * template["price_multiplier"] * price_adj)
                for v in base.values()
            )
            effective_transfers = min(template["transfers"], max_transfers)
            effective_comfort = max(template["comfort_score"], comfort_floor)
            points_with_coords = []
            for p in template["route_points"]:
                coords = CITY_COORDS.get(p["city"], (None, None))
                points_with_coords.append({**p, "lat": coords[0], "lng": coords[1]})
            # Legacy fallback uses hardcoded prices end-to-end — no Duffel.
            # Mark provenance explicitly so the UI can distinguish.
            legacy_segments = [{**s, "source": "estimate"} for s in template["segments"]]
            strategies.append({
                "id": key,
                "label": labels.get(key, template["label"]),
                "description": template["description"],
                "rationale": "",
                "price_tier": {"economy": "budget", "express": "mid", "comfort": "comfort"}.get(key, "mid"),
                "total_price": total,
                "travel_time_hours": template["travel_time_hours"],
                "transfers": effective_transfers,
                "comfort_score": effective_comfort,
                "route_points": points_with_coords,
                "segments": legacy_segments,
                "budget_breakdown": {
                    k: round(v * travelers * day_ratio * template["price_multiplier"] * price_adj)
                    for k, v in base.items()
                },
                "feasible": True,
                "infeasibility_reason": "",
                "source": "estimate",
            })
        # Same data-driven sort as _price_skeletons — see comment there.
        strategies.sort(key=lambda s: rules.strategy_index(s["id"]))
        return self._attach_tradeoffs(strategies)

    async def get_today(self, trip: Trip) -> dict[str, Any]:
        """Return today's companion context."""
        today_str = date.today().isoformat()

        # Find current location
        current_point = None
        if trip.date_start and trip.points:
            try:
                start = date.fromisoformat(trip.date_start)
                days_in = (date.today() - start).days
                accumulated = 0
                for point in trip.points:
                    if point.point_type in ("stay", "destination"):
                        if accumulated <= days_in < accumulated + max(point.nights, 1):
                            current_point = point
                            break
                        accumulated += max(point.nights, 1)
            except ValueError:
                pass

        city = current_point.city if current_point else (
            trip.destination_city or trip.destination_country or "Unknown"
        )

        return {
            "trip_id": trip.id,
            "date": today_str,
            "location": {
                "city": city,
                "country": current_point.country if current_point else None,
                "lat": current_point.lat if current_point else None,
                "lng": current_point.lng if current_point else None,
            },
            "day_plan": _sample_day_plan(city),
            "alerts": [],
            "budget_today": {
                "planned": 120,
                "currency": trip.budget_currency,
            },
        }


# ── Sample data helpers (replace with real integrations in MVP 2) ──────────────

def _sample_day_plan(city: str) -> list[dict[str, Any]]:
    plans = {
        "Rome": [
            {"time": "09:00", "title": "Colosseo", "type": "attraction", "duration_min": 120},
            {"time": "12:00", "title": "Обед в Testaccio", "type": "restaurant", "duration_min": 90},
            {"time": "15:00", "title": "Vatican Museums", "type": "attraction", "duration_min": 180},
            {"time": "19:30", "title": "Ужин — Trastevere", "type": "restaurant", "duration_min": 90},
        ],
        "Florence": [
            {"time": "09:00", "title": "Uffizi Gallery", "type": "attraction", "duration_min": 150},
            {"time": "13:00", "title": "Mercato Centrale", "type": "restaurant", "duration_min": 60},
            {"time": "15:00", "title": "Ponte Vecchio", "type": "attraction", "duration_min": 60},
            {"time": "17:00", "title": "Piazzale Michelangelo", "type": "attraction", "duration_min": 90},
        ],
        "Milan": [
            {"time": "10:00", "title": "Duomo di Milano", "type": "attraction", "duration_min": 90},
            {"time": "13:00", "title": "Lunch — Brera district", "type": "restaurant", "duration_min": 75},
            {"time": "15:00", "title": "Pinacoteca di Brera", "type": "attraction", "duration_min": 120},
        ],
    }
    return plans.get(city, [
        {"time": "10:00", "title": f"Explore {city}", "type": "attraction", "duration_min": 120},
    ])
