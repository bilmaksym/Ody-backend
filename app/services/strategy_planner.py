"""
StrategyPlanner — LLM proposes 3 *meaningfully different* trip skeletons.

Why this exists: the previous engine had a single hardcoded Ukraine→Italy
template. Whoever picked Turkey or Bali got the same Italy route, just with
adjusted multipliers. That made all "3 strategies" feel like price tiers
rather than actual choices.

This module asks Claude to propose three skeletons — `express`, `economy`,
`comfort` — that differ in cities, transport mix, pacing, and philosophy.
The planner does NOT compute prices, durations, or distances; that's the
TripEngine's job (deterministic, math from coordinates). Claude only knows
geography and what kind of trip suits the user's discovery answers.
"""
import json
import logging
from typing import Any, Optional

from app.config import settings
from app.data.destinations import DESTINATIONS
from app.data.destination_schema import Destination, Vibe
from app.rules import rules
from app.rules.loader import DestinationFilter, StrategyDef
from app.schemas.trip import TripState

logger = logging.getLogger(__name__)


# Map user-facing vibe labels (from discovery_schema) to canonical
# destination vibe tokens. The destinations DB tags by activity types,
# the discovery flow asks in plain Russian — this is the bridge.
VIBE_TO_DB_VIBES: dict[str, list[str]] = {
    "Пляж и море":      ["beach"],
    "Город и культура": ["city", "cultural"],
    "Природа и горы":   ["nature", "adventure"],
    "Активный отдых":   ["adventure"],
    "Микс":             [],   # no constraint — let other filters narrow
}


def _budget_to_max_tier(per_person_per_day_eur: float) -> int:
    """Cost tier the user's budget can comfortably support."""
    if per_person_per_day_eur <= 0:
        return 5  # no constraint
    if per_person_per_day_eur < 70:   return 1   # backpacker
    if per_person_per_day_eur < 130:  return 2   # budget
    if per_person_per_day_eur < 220:  return 3   # mid
    if per_person_per_day_eur < 380:  return 4   # expensive
    return 5                                      # premium


def _apply_strategy_filter(
    pool: list[Destination], dest_filter: DestinationFilter
) -> list[Destination]:
    """Narrow a candidate pool by a strategy's ``destination_filter``.

    Returns the subset that matches all active criteria. ``max_destinations``
    is NOT applied here — it's a planner hint (how many stays to propose),
    not a hard ceiling on the menu size; we want the planner to see a few
    options to choose from even when it's expected to pick only 1-2.

    Returns the input unchanged when the filter is empty (default state).
    """
    out = pool
    if dest_filter.min_tier is not None:
        out = [d for d in out if d.tier >= dest_filter.min_tier]
    if dest_filter.max_tier is not None:
        out = [d for d in out if d.tier <= dest_filter.max_tier]
    if dest_filter.has_airport_required:
        out = [d for d in out if d.has_airport]
    return out


def _per_strategy_menus(
    trip_state: TripState,
    *,
    base_pool_limit: int = 24,
    per_strategy_limit: int = 8,
) -> dict[str, list[Destination]]:
    """Build a separate candidate menu for each strategy from strategies.yaml.

    Flow:
      1. Start from one base pool (``_candidates_for``) — already filtered
         by user context (vibe, budget, country, kid/party flags).
      2. For each strategy, apply its ``destination_filter`` on top.
      3. If a strategy ends up with < 3 candidates (filter too restrictive
         for the user's pool), relax by re-adding the unfiltered pool —
         showing the user a less-on-brand choice is better than no choice.

    The pool size doubles vs the old single-menu approach (24 vs 12). That
    costs a few hundred extra tokens in the prompt — well worth the menu
    contrast that makes the three strategies actually different.
    """
    base_pool = _candidates_for(trip_state, limit=base_pool_limit)
    out: dict[str, list[Destination]] = {}
    for sd in rules.strategies:
        narrowed = _apply_strategy_filter(base_pool, sd.destination_filter)
        if len(narrowed) < 3:
            # Filter too tight for what the user's pool offers — pad with
            # the unfiltered base so the planner has SOMETHING to chew on.
            # We append rather than overwrite so the in-brand options stay
            # at the front.
            seen = {d.name for d in narrowed}
            for d in base_pool:
                if d.name not in seen:
                    narrowed.append(d)
                    seen.add(d.name)
                if len(narrowed) >= per_strategy_limit:
                    break
            logger.info(
                "strategy_planner: %s filter produced <3 candidates from a "
                "pool of %d — relaxed by appending base pool",
                sd.key, len(base_pool),
            )
        out[sd.key] = narrowed[:per_strategy_limit]
    return out


def _candidates_for(trip_state: TripState, limit: int = 12) -> list[Destination]:
    """
    Pre-filter the destinations DB into a candidate menu the planner can
    pick from. Filters are gradually relaxed if too few matches: vibe →
    drop, kid_friendly → drop, budget → relax.

    Returns a few options across tiers so the planner can build genuinely
    different strategies (cheapest hits tier 1-2, comfort hits tier 3-4).
    """
    ctx = trip_state.context
    travel_style = ctx.get("travel_style") or "solo"
    vibe = ctx.get("vibe") or ""
    travelers = ctx.get("travelers") or 1
    duration = ctx.get("duration_days") or 7
    budget = ctx.get("budget_amount") or 0
    destination_country = ctx.get("destination_country")
    group_vibe = ctx.get("group_vibe") or ""
    kids_ages = ctx.get("kids_ages") or ""

    # Per-person, per-day budget — drives max_tier
    per_day = (budget / max(travelers, 1) / max(duration, 1)) if budget > 0 else 0
    max_tier = _budget_to_max_tier(per_day)

    # Map discovery vibe → DB vibe tokens
    vibes_filter: Optional[list[str]] = VIBE_TO_DB_VIBES.get(vibe) or None

    # Per-style bias
    kid_min = 4 if travel_style == "family" and kids_ages else None
    party_min = 4 if travel_style == "friends" and "вечеринк" in group_vibe.lower() else None

    base_filters = dict(
        vibes=vibes_filter,
        max_tier=max_tier,
        kid_friendly_min=kid_min,
        party_friendly_min=party_min,
        country=destination_country,
    )

    # Try strict, then progressively relax until we have at least 6 options
    for relax in (
        {},
        {"kid_friendly_min": None},
        {"party_friendly_min": None},
        {"max_tier": min(max_tier + 1, 5)},
        {"vibes": None},
        {"max_tier": 5, "vibes": None, "kid_friendly_min": None, "party_friendly_min": None},
    ):
        candidates = DESTINATIONS.find(**{**base_filters, **relax}, limit=limit * 2)
        if len(candidates) >= 6:
            base_filters.update(relax)
            break

    return candidates[:limit]


def _format_candidate(d: Destination) -> str:
    """One-line catalog entry for the LLM menu."""
    nearby = ", ".join(n.name for n in d.nearby[:3]) or "—"
    return (
        f"  {d.name} ({d.country}) [tier {d.tier}, "
        f"vibes: {','.join(d.vibes[:3])}, kid {d.kid_friendly}/5, party {d.party_friendly}/5, "
        f"airport: {'yes' if d.has_airport else 'via ' + (d.nearest_major_hub or '?')}, "
        f"nearby: {nearby}, best: {d.best_months}] "
        f"— {d.one_liner}"
    )


def _build_system_prompt() -> str:
    """Compose the planner's system prompt from ``rules.strategies``.

    Sections that hardcoded the 3 strategy keys (the list of variants,
    the JSON example, the price_tier mapping) are now generated from the
    YAML — so adding a 4th strategy in strategies.yaml is enough; this
    prompt updates itself on next process restart.

    Sections that describe *trip mechanics* (route_points, transport_segments,
    travel_style biases, MENU rules) stay as literal text — they don't
    depend on the strategy list.
    """
    strategies = rules.strategies
    n = len(strategies)

    # Each strategy line carries its planner_hint AND its hard constraints
    # from strategies.yaml. The engine later validates against the same
    # constraints — if we don't surface them to the planner here, it has no
    # way to avoid producing routes that get flagged as infeasible (and the
    # user sees a "this violates its own rule" warning on every card).
    def _strategy_line(s) -> str:
        head = f'- "{s.key}" — {s.planner_hint.strip() or s.label_ru}'
        limits: list[str] = []
        max_t = s.constraints.max_transfers
        if max_t is not None:
            # 0 = direct only (no transfers), 1 = up to one transfer, etc.
            if max_t == 0:
                limits.append("только прямой рейс, БЕЗ пересадок")
            elif max_t == 1:
                limits.append("не более 1 пересадки (т.е. максимум 2 stay-точки + origin)")
            else:
                limits.append(f"не более {max_t} пересадок")
        if s.constraints.max_total_duration_h is not None:
            limits.append(f"общее время в пути ≤ {s.constraints.max_total_duration_h:g}ч")
        if s.constraints.direct_flights_preferred:
            limits.append("предпочитай прямые рейсы")
        if limits:
            head += f"\n    ЖЁСТКИЕ ОГРАНИЧЕНИЯ: {'; '.join(limits)}"
        return head

    strategy_lines = "\n".join(_strategy_line(s) for s in strategies)

    # price_tier mapping line, e.g. "- express ~ mid"
    tier_lines = "\n".join(
        f"- {s.key} ~ {s.hotel_tier_preference}" for s in strategies
    )

    # Single JSON example using the first strategy as a concrete template;
    # we tell the LLM to produce one entry per strategy below it.
    example_key = strategies[0].key

    return f"""Ты — travel route planner для приложения ODY.

ЗАДАЧА: на основе TRIP STATE и предоставленного MENU кандидатов-направлений предложи {n} РАЗНЫЕ стратегии маршрута. Стратегии должны быть РЕАЛЬНО разными — разные города И разная философия.

{n} СТРАТЕГИИ (ключи фиксированы — используй ровно эти):
{strategy_lines}

КРИТИЧНО: каждая стратегия имеет ЖЁСТКИЕ ОГРАНИЧЕНИЯ — выше, в строке самой стратегии. Маршрут, который их нарушает, будет помечен на UI красной плашкой "недоступно" — это плохой UX, постарайся НЕ нарушать. Лучше предложи меньше городов и больший stay в одном, чем гонку с тремя пересадками для express.

ВАЖНО: используй прежде всего города из MENU — они курированы, верифицированы (координаты, сезон, vibe) и подходят пользователю по фильтру. Если ОЧЕНЬ нужно предложить что-то вне menu — можно, но обоснуй в rationale.

УЧИТЫВАЙ:
- destination_country: если ЗАДАНО — все города в этой стране (menu уже отфильтровано).
- country_count: "Одна страна" → все 1-2 города в одной; "2-3 страны" → multi-country в верхних стратегиях.
- duration_days → суммарное число ночей в "stay" точках ≈ duration_days.
- travel_style:
  - family → тёплые семейные курорты (kid_friendly ≥ 4 в menu); спокойный темп.
  - business → город встречи + 0 transit.
  - solo → можно аутентичное; меньше travelers→дешевле hotels.
  - friends → group_vibe определяет nightlife; party_friendly важен для "вечеринок".
- date_start → учитывай best_months из menu; не предлагай beach зимой если destination в North.
- origin_city → start every transport chain здесь. Routing уважает has_airport и nearest_major_hub.

Используй ТОЧНО те имена городов, которые в MENU (canonical English: "Split", "Bali", "Rio de Janeiro"). Координаты бери из menu (они верифицированы) или укажи свои если предлагаешь city вне menu.

ФОРМАТ ВЫВОДА — строго JSON, БЕЗ markdown-обёртки, без преамбулы. Выводи РОВНО {n} элемент(ов) в массиве "strategies" — по одному на каждый ключ из списка выше, в том же порядке:

{{
  "strategies": [
    {{
      "key": "{example_key}",
      "label": "Краткое название (3-5 слов)",
      "description": "1 предложение для UI карточки (≤80 символов)",
      "rationale": "2-3 предложения почему именно этот маршрут для этого пользователя",
      "route_points": [
        {{"city": "Kyiv", "country": "Ukraine", "type": "origin", "nights": 0, "lat": 50.45, "lng": 30.52}},
        {{"city": "Istanbul", "country": "Turkey", "type": "stay", "nights": 3, "lat": 41.01, "lng": 28.98}},
        {{"city": "Antalya", "country": "Turkey", "type": "stay", "nights": 4, "lat": 36.90, "lng": 30.71}}
      ],
      "transport_segments": [
        {{"from": "Kyiv", "to": "Istanbul", "mode": "flight"}},
        {{"from": "Istanbul", "to": "Antalya", "mode": "flight"}}
      ],
      "price_tier": "mid"
    }}
    // ... ещё по одному элементу для каждого оставшегося ключа из списка стратегий выше
  ]
}}

ПРАВИЛА route_points:
- ПЕРВЫЙ всегда type="origin" с nights=0 (это origin_city из TripState).
- "stay" точки имеют nights > 0; их сумма ≈ duration_days.
- "transit" точки могут быть с nights=0 (пересадки).
- lat/lng — реальные координаты с точностью 0.01°.

ПРАВИЛА transport_segments:
- от origin до последней stay-точки, по порядку.
- mode: flight (>500км или быстрее), train, bus, car, ferry.
- НЕ повторяй города; from/to должны существовать в route_points.

price_tier: budget | mid | comfort | premium. По умолчанию для каждой стратегии:
{tier_lines}
(но если comfort_level=премиум — поднимай).

ВАЖНО: верни СТРОГО JSON. Никаких пояснений до или после. Никаких markdown.
"""


class StrategyPlanner:
    """Claude proposes 3 trip skeletons; TripEngine prices them."""

    async def plan(self, trip_state: TripState) -> Optional[list[dict[str, Any]]]:
        """
        Returns a list of strategy skeletons or None if the LLM call fails.
        On None, the engine falls back to its static template.

        Validation: every city the planner mentions is checked against the
        destinations DB. Unknown cities are fetched-and-cached on the fly
        (self-extending DB). Cities that fail to resolve get logged but
        don't block the strategy — the engine handles missing coords
        gracefully (haversine = 0 → the segment just gets a zero distance
        which is rare and not worth blocking the user).
        """
        # Lazy import to avoid circular dep with ai_orchestrator
        from app.services.ai_orchestrator import AIOrchestrator

        try:
            client = await AIOrchestrator._get_client()
        except Exception as e:
            logger.warning("StrategyPlanner: no Claude client (%s)", e)
            return None

        prompt = self._build_prompt(trip_state)
        try:
            full_text = ""
            async with client.messages.stream(
                model=settings.anthropic_chat_model,
                max_tokens=2500,
                system=_build_system_prompt(),
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                async for chunk in stream.text_stream:
                    full_text += chunk
        except Exception as e:
            logger.warning("StrategyPlanner: Claude stream failed (%s)", e)
            return None

        skeletons = self._parse(full_text)
        if skeletons:
            await self._enrich_unknown_cities(skeletons)
        return skeletons

    @staticmethod
    async def _enrich_unknown_cities(skeletons: list[dict[str, Any]]) -> None:
        """
        Walk every city in route_points + segments. For each not in DB, try
        to fetch via destination_enricher and add to DESTINATIONS. Best-effort:
        failures are logged, not raised.
        """
        from app.services.destination_enricher import ensure_in_db
        seen: set[str] = set()
        for sk in skeletons:
            for p in sk.get("route_points", []):
                name = p.get("city", "")
                if name and name not in seen and name not in DESTINATIONS:
                    seen.add(name)
            for seg in sk.get("transport_segments", []):
                for k in ("from", "to"):
                    name = seg.get(k, "")
                    if name and name not in seen and name not in DESTINATIONS:
                        seen.add(name)
        if not seen:
            return
        logger.info("StrategyPlanner: %d cities not in DB, enriching: %s", len(seen), sorted(seen))
        # Sequentially to avoid hammering the API; small lists in practice
        for name in seen:
            try:
                await ensure_in_db(name)
            except Exception as e:
                logger.warning("Enrich failed for %r: %s", name, e)

    def _build_prompt(self, trip_state: TripState) -> str:
        ctx = trip_state.context
        # Compact key=value brief — only filled fields
        keys = [
            "travel_style", "vibe", "duration_days",
            "budget_amount", "budget_currency", "travelers",
            "destination_country", "destination_city", "country_count",
            "kids_ages", "comfort_level", "meeting_purpose", "group_vibe",
            "date_start", "origin_city", "origin_country",
            "must_haves", "avoid",
        ]
        state_lines = [f"  {k}: {ctx[k]!r}" for k in keys if ctx.get(k)]

        # Per-strategy MENUs — different candidate pools per strategy so the
        # LLM can't "use the same 3 cities for all 3 variants". Each section
        # tells the planner which destinations are appropriate for THAT
        # strategy (cheap-only for economy, hub-only for express, premium-only
        # for comfort). The planner is told to draw from the named pool.
        menus = _per_strategy_menus(trip_state)
        if menus and any(menus.values()):
            sections: list[str] = []
            for sd in rules.strategies:
                pool = menus.get(sd.key) or []
                if not pool:
                    continue
                hint_parts: list[str] = []
                f = sd.destination_filter
                if f.max_tier is not None:
                    hint_parts.append(f"tier ≤ {f.max_tier}")
                if f.min_tier is not None:
                    hint_parts.append(f"tier ≥ {f.min_tier}")
                if f.has_airport_required:
                    hint_parts.append("только города с собственным аэропортом")
                if f.max_destinations is not None:
                    hint_parts.append(f"не более {f.max_destinations} stay-точек")
                if f.same_country_bonus:
                    hint_parts.append("предпочтительно в одной стране")
                hint = "; ".join(hint_parts) or "без особых ограничений"
                section_header = (
                    f"\n=== MENU for \"{sd.key}\" ({hint}) — выбирай ИЗ ЭТОГО пула: ==="
                )
                section_body = "\n".join(_format_candidate(d) for d in pool)
                sections.append(f"{section_header}\n{section_body}")
            menu_block = (
                "\n\nMENU PER STRATEGY (each strategy gets its own pool — "
                "DO NOT pick a city for one strategy from another strategy's "
                "pool; the pools are curated to make the 3 options actually "
                "different, not the same trip relabelled):\n"
                + "\n".join(sections)
            )
        else:
            menu_block = (
                "\n\n(No menu — propose destinations using your own knowledge.)"
            )

        return (
            "TRIP STATE (что знаем о пользователе):\n"
            + "\n".join(state_lines)
            + menu_block
            + "\n\nПредложи стратегии в JSON-формате как описано в system. "
              "ВАЖНО: маршрут для каждой стратегии должен быть РЕАЛЬНО другим "
              "(разные города из разных пулов выше) — не три варианта одного "
              "и того же маршрута."
        )

    @staticmethod
    def _strip_fences(text: str) -> str:
        t = text.strip()
        if t.startswith("```"):
            # Drop opening fence (with optional language tag)
            t = t.split("\n", 1)[1] if "\n" in t else t
            if t.endswith("```"):
                t = t.rsplit("```", 1)[0]
        return t.strip()

    @staticmethod
    def _extract_json_object(text: str) -> Optional[str]:
        """
        Find the outermost {...} block. Tolerates extra preamble/postamble
        from a chatty model — we just want the first balanced JSON object.
        """
        start = text.find("{")
        if start < 0:
            return None
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        return None

    def _parse(self, raw: str) -> Optional[list[dict[str, Any]]]:
        if not raw:
            return None
        cleaned = self._strip_fences(raw)
        candidate = self._extract_json_object(cleaned) or cleaned
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as e:
            logger.warning("StrategyPlanner: JSON parse failed: %s\nRaw: %r", e, candidate[:400])
            return None

        strategies = data.get("strategies") if isinstance(data, dict) else None
        if not isinstance(strategies, list) or not strategies:
            logger.warning("StrategyPlanner: missing strategies array")
            return None

        # Light validation: must have key, label, route_points (non-empty)
        validated = []
        for s in strategies:
            if not isinstance(s, dict):
                continue
            if not s.get("key") or not s.get("route_points"):
                continue
            validated.append(s)

        if len(validated) < 1:
            logger.warning("StrategyPlanner: no valid strategies after filter")
            return None

        return validated
