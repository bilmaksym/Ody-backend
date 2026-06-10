"""
Strategy narrator — rewrites description + rationale per strategy AFTER
pricing, so the copy can quote real numbers instead of being invented
up-front by the planner before any prices existed.

Pipeline position:

  StrategyPlanner (LLM) — picks cities + invents a vague description
        ↓
  Duffel quoting + assembly (deterministic) — real prices, durations, transfers
        ↓
  Narrator (THIS module, LLM) — rewrites description/rationale grounded
        ↓                       in the post-pricing numbers
  API response

Why a separate phase instead of asking the planner to write descriptions
last: the planner runs BEFORE Duffel, so it doesn't know if the cheap
strategy actually ended up at €420 or €890. Telling the user "saves €230"
when in reality it saves €1100 is worse than no number at all.

Hard guarantee on graceful degradation: any failure path (LLM unreachable,
JSON parse error, missing strategy id, schema violation) returns the input
list unchanged. We never break the trip because the narration LLM is down.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from app.config import settings
from app.schemas.trip import TripState

logger = logging.getLogger(__name__)


_NARRATOR_SYSTEM_PROMPT = """Ты — копирайтер для приложения ODY (travel planner).

ЗАДАЧА: переписать description и rationale для каждой стратегии маршрута, опираясь ТОЛЬКО на переданные в STRATEGY DATA числа и города. Числа уже реальные (цены из Duffel, время посчитано по маршруту) — твоя задача рассказать про них живым языком.

ЖЁСТКИЕ ПРАВИЛА:
1. НЕ выдумывай цифры. Если в данных нет какого-то числа — не пиши его.
2. НЕ предлагай города, которых нет в "cities" стратегии.
3. НЕ обещай условий, которых нет в данных (например, "бесплатный завтрак", "трансфер от аэропорта").
4. Если стратегия "feasible": false — упомяни ограничение из infeasibility_reason мягко, не пугая.
5. description — РОВНО ОДНО предложение, ≤80 символов, для UI-карточки. Без вводных слов "Это стратегия для...".
6. rationale — 2-3 предложения, почему именно этот маршрут подойдёт ИМЕННО ЭТОМУ пользователю (учитывай travel_style, kids_ages, vibe).
7. Используй конкретику из tradeoffs: "сэкономишь €230", "+4 часа в пути", "+1 пересадка".
8. Тон: дружелюбный, разговорный, как друг советует — не формальный.

ФОРМАТ ВЫВОДА — строго JSON, БЕЗ markdown-обёртки, без преамбулы:

{
  "narrations": [
    {"id": "economy", "description": "...", "rationale": "..."},
    {"id": "express", "description": "...", "rationale": "..."}
  ]
}

Один элемент на каждую стратегию из STRATEGY DATA. id должен СТРОГО совпадать с переданным.

ВАЖНО: верни СТРОГО JSON. Никаких пояснений до или после. Никакого markdown.
"""

# UI carousels can clip beyond ~80 chars. Soft target in the prompt + hard
# truncation here gives us defense in depth.
_DESCRIPTION_MAX_CHARS = 80


async def narrate_strategies(
    trip_state: TripState,
    priced: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rewrite description + rationale for each priced strategy.

    Returns:
        New list with edited fields. Original ``priced`` is not mutated
        (the caller may keep a snapshot for diff or audit).
    """
    if not settings.narration_enabled:
        return priced
    if not priced:
        return priced

    # Lazy import to avoid circular dep with ai_orchestrator at module load.
    from app.services.ai_orchestrator import AIOrchestrator

    try:
        client = await AIOrchestrator._get_client()
    except Exception as e:
        logger.warning("narrator: no Claude client (%s) — keeping original copy", e)
        return priced

    user_prompt = _build_user_prompt(trip_state, priced)

    try:
        full_text = ""
        async with asyncio.timeout(settings.narration_timeout_s):
            async with client.messages.stream(
                model=settings.anthropic_chat_model,
                max_tokens=1500,
                system=_NARRATOR_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            ) as stream:
                async for chunk in stream.text_stream:
                    full_text += chunk
    except asyncio.TimeoutError:
        logger.warning(
            "narrator: Claude exceeded %.1fs — keeping original copy",
            settings.narration_timeout_s,
        )
        return priced
    except Exception as e:
        logger.warning("narrator: Claude stream failed (%s) — keeping original copy", e)
        return priced

    edits = _parse_response(full_text)
    if not edits:
        return priced

    return _apply_edits(priced, edits)


# ── Prompt construction ──────────────────────────────────────────────────────

def _build_user_prompt(trip_state: TripState, priced: list[dict[str, Any]]) -> str:
    """Compact JSON brief for the narrator.

    We strip out everything that's not pricing/route information — the
    narrator doesn't need raw segment objects with offer_ids, but it does
    need to know who the user is so rationale can reference, say, kids_ages.
    """
    ctx = trip_state.context or {}
    payload = {
        "user": {
            "travel_style": ctx.get("travel_style"),
            "travelers": ctx.get("travelers"),
            "duration_days": ctx.get("duration_days"),
            "vibe": ctx.get("vibe"),
            "kids_ages": ctx.get("kids_ages"),
            "origin_city": ctx.get("origin_city"),
            "must_haves": ctx.get("must_haves") or [],
            "avoid": ctx.get("avoid") or [],
        },
        "strategies": [_strategy_brief(s) for s in priced],
    }
    return (
        "STRATEGY DATA — переписать description и rationale для каждой "
        "стратегии. ОПИРАЙСЯ ТОЛЬКО на эти числа и города:\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + "\n\nВерни JSON в формате из system. Один элемент на каждую "
          "стратегию выше, id должен совпадать."
    )


def _strategy_brief(s: dict[str, Any]) -> dict[str, Any]:
    """Narrator-friendly slice of a priced strategy. We deliberately omit
    raw segments + offer_ids — they'd just bloat tokens without giving
    the LLM anything actionable."""
    cities = [
        p.get("city") for p in s.get("route_points", [])
        if p.get("nights", 0) > 0 and p.get("city")
    ]
    return {
        "id": s.get("id"),
        "label": s.get("label"),
        "total_price_eur": s.get("total_price"),
        "travel_time_hours": s.get("travel_time_hours"),
        "transfers": s.get("transfers"),
        "comfort_score": s.get("comfort_score"),
        "price_tier": s.get("price_tier"),
        "cities": cities,
        "tradeoffs": s.get("tradeoffs", {}),
        "feasible": s.get("feasible", True),
        "infeasibility_reason": s.get("infeasibility_reason", ""),
        "source": s.get("source", "estimate"),
    }


# ── Response parsing ──────────────────────────────────────────────────────────

def _parse_response(raw: str) -> dict[str, dict[str, str]]:
    """Extract ``{id: {description, rationale}}`` from the LLM output.

    Returns an empty dict on any structural failure — caller treats that
    as "skip the rewrite" and keeps the original copy. We don't raise:
    narration is opt-in glamour, not a correctness requirement.
    """
    if not raw:
        return {}
    cleaned = _strip_fences(raw)
    json_blob = _extract_json_object(cleaned) or cleaned
    try:
        data = json.loads(json_blob)
    except json.JSONDecodeError as e:
        logger.warning("narrator: JSON parse failed: %s\nraw=%r", e, json_blob[:300])
        return {}

    items = data.get("narrations") if isinstance(data, dict) else None
    if not isinstance(items, list):
        logger.warning("narrator: expected {'narrations': [...]}, got %r", type(data).__name__)
        return {}

    out: dict[str, dict[str, str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        sid = item.get("id")
        if not isinstance(sid, str) or not sid:
            continue
        description = item.get("description") or ""
        rationale = item.get("rationale") or ""
        if not isinstance(description, str) or not isinstance(rationale, str):
            continue
        out[sid] = {
            "description": description.strip(),
            "rationale": rationale.strip(),
        }
    return out


def _strip_fences(text: str) -> str:
    """LLMs occasionally wrap JSON in ```json ... ```. Peel that off."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        if t.endswith("```"):
            t = t.rsplit("```", 1)[0]
    return t.strip()


def _extract_json_object(text: str) -> str:
    """Locate the outermost balanced ``{...}`` so we tolerate preamble or
    postamble from a chatty model."""
    start = text.find("{")
    if start < 0:
        return ""
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return ""


# ── Edit application ─────────────────────────────────────────────────────────

def _apply_edits(
    priced: list[dict[str, Any]],
    edits: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    """Return a new list with edited description/rationale. Strategies the
    narrator didn't cover keep their original copy."""
    out: list[dict[str, Any]] = []
    for s in priced:
        sid = s.get("id")
        edit = edits.get(sid) if sid else None
        if not edit:
            out.append(s)
            continue
        new_s = dict(s)
        description = edit.get("description") or ""
        rationale = edit.get("rationale") or ""
        if description:
            new_s["description"] = _truncate(description, _DESCRIPTION_MAX_CHARS)
        if rationale:
            new_s["rationale"] = rationale
        out.append(new_s)
    return out


def _truncate(text: str, max_chars: int) -> str:
    """Hard cap on description length — UI cards clip beyond ~80 chars.

    If we can break at a word boundary, do that and add an ellipsis. If
    there's no space in the first ``max_chars`` (e.g. a single very long
    word, or a glued sentence), hard-cut without ellipsis so we don't
    overshoot the limit.
    """
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    if " " not in head:
        # No word boundary to break on — hard cut, no ellipsis (would push
        # us over max_chars).
        return head
    cut = head.rsplit(" ", 1)[0].rstrip(",.;:")
    if not cut:
        return head
    return cut + "…"
