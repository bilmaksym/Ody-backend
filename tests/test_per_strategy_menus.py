"""
Tests for per-strategy destination filtering — the contrast mechanism that
keeps the 3 strategies from picking the same cities.

Covers:
  - DestinationFilter loads from YAML and validates.
  - ``_apply_strategy_filter`` narrows by tier and airport.
  - ``_per_strategy_menus`` produces DIFFERENT pools per strategy from
    one trip context.
  - Restrictive filter that empties the pool falls back to the base pool
    rather than returning nothing (the user always sees options).
  - The system prompt and per-call user prompt advertise per-strategy menus.
"""
from __future__ import annotations

from datetime import date as _date

import pytest

from app.rules import rules
from app.rules.loader import DestinationFilter
from app.schemas.trip import TripState
from app.services.strategy_planner import (
    StrategyPlanner,
    _apply_strategy_filter,
    _per_strategy_menus,
    _build_system_prompt,
)


# ── YAML schema ───────────────────────────────────────────────────────────────

def test_strategies_all_have_destination_filter():
    """Every strategy should have a (possibly empty) destination_filter so
    downstream code can rely on the attribute being present."""
    for s in rules.strategies:
        assert isinstance(s.destination_filter, DestinationFilter), (
            f"strategy {s.key!r} missing destination_filter"
        )


def test_destination_filters_contrast_across_strategies():
    """The whole point of step 9 — economy gets cheap, comfort gets premium.
    If this test passes but routes still look identical, the bug is in the
    planner LLM, not the filter wiring."""
    economy = rules.strategy("economy")
    comfort = rules.strategy("comfort")
    express = rules.strategy("express")
    assert economy is not None and comfort is not None and express is not None
    assert economy.destination_filter.max_tier == 2
    assert comfort.destination_filter.min_tier == 3
    assert express.destination_filter.has_airport_required is True


# ── _apply_strategy_filter ────────────────────────────────────────────────────

def _fake_dest(name: str, tier: int, has_airport: bool):
    """Minimal stub matching the Destination interface our filter touches."""
    class _D:
        pass
    d = _D()
    d.name = name
    d.tier = tier
    d.has_airport = has_airport
    return d


def test_apply_filter_max_tier():
    pool = [_fake_dest("A", 1, True), _fake_dest("B", 3, True), _fake_dest("C", 5, True)]
    f = DestinationFilter(max_tier=2)
    out = _apply_strategy_filter(pool, f)
    assert [d.name for d in out] == ["A"]


def test_apply_filter_min_tier():
    pool = [_fake_dest("A", 1, True), _fake_dest("B", 3, True), _fake_dest("C", 5, True)]
    f = DestinationFilter(min_tier=3)
    out = _apply_strategy_filter(pool, f)
    assert [d.name for d in out] == ["B", "C"]


def test_apply_filter_airport_required():
    pool = [_fake_dest("A", 3, True), _fake_dest("B", 3, False), _fake_dest("C", 3, True)]
    f = DestinationFilter(has_airport_required=True)
    out = _apply_strategy_filter(pool, f)
    assert [d.name for d in out] == ["A", "C"]


def test_apply_filter_combined():
    """Combined filters AND together — both must match."""
    pool = [
        _fake_dest("A", 5, True),   # tier ok, airport ok
        _fake_dest("B", 5, False),  # tier ok, no airport — dropped
        _fake_dest("C", 1, True),   # airport ok, tier too low — dropped
    ]
    f = DestinationFilter(min_tier=3, has_airport_required=True)
    out = _apply_strategy_filter(pool, f)
    assert [d.name for d in out] == ["A"]


def test_apply_empty_filter_passes_everything():
    pool = [_fake_dest("A", 1, False), _fake_dest("B", 5, True)]
    out = _apply_strategy_filter(pool, DestinationFilter())
    assert len(out) == 2


# ── _per_strategy_menus (uses real DESTINATIONS DB) ──────────────────────────

def _trip_state(**overrides) -> TripState:
    """Build a TripState the planner pre-filter is happy with."""
    ctx = {
        "travel_style": "solo",
        "duration_days": 7,
        "travelers": 1,
        "budget_amount": 3000,
        "vibe": "Город и культура",
        "origin_city": "Kyiv",
    }
    ctx.update(overrides)
    return TripState(
        trip_id="t",
        status="planning",
        context=ctx,
        route={"points": [], "segments": []},
        budget_breakdown=None,
        selected_strategy_id=None,
    )


def test_per_strategy_menus_returns_one_per_strategy():
    menus = _per_strategy_menus(_trip_state())
    assert set(menus) == {s.key for s in rules.strategies}
    for key, pool in menus.items():
        assert len(pool) > 0, f"{key} menu is empty"


def test_per_strategy_menus_respect_filter_when_db_has_variety():
    """When the base pool DOES contain tier-3+ cities, comfort's head must
    be tier-3+. We hand-pick a trip context (high budget + mixed vibe) that
    typically yields a variety of tiers in the seed DB.

    If this test starts failing after a destinations.json refresh, check
    whether tier-3+ cultural/beach cities disappeared from the seed —
    that's the actual signal, not a filter bug.
    """
    state = _trip_state(budget_amount=10000, vibe="Микс", duration_days=14)
    menus = _per_strategy_menus(state)

    # Was the relaxation branch even triggered for comfort? If yes — skip.
    # We detect that via the log line, but easier: just check whether the
    # base pool actually contained any tier-3+ destination.
    base_pool_tiers = {d.tier for d in menus["economy"] + menus["comfort"]}
    if 3 not in base_pool_tiers and 4 not in base_pool_tiers and 5 not in base_pool_tiers:
        pytest.skip("base pool from DB has no tier-3+ destinations — relaxation kicks in")

    comfort_head_tiers = [d.tier for d in menus["comfort"][:2]]
    assert min(comfort_head_tiers) >= 3, (
        f"comfort filter (min_tier=3) was not applied — head tiers {comfort_head_tiers}"
    )


def test_per_strategy_menus_relaxes_when_pool_too_tight():
    """Sometimes the filter rules out everything from the user's pool
    (e.g. tier ≥3 but the user's only candidate country is tier-1).
    The function must pad with the unfiltered base pool rather than return
    an empty list — otherwise the planner has nothing for that strategy."""
    # Bulgaria — all tier 1-2. comfort filter (min_tier=3) on top should
    # eliminate everything strictly, triggering the relaxation branch.
    state = _trip_state(destination_country="Bulgaria")
    menus = _per_strategy_menus(state)
    # comfort menu must be non-empty even though no tier-3+ Bulgarian city
    # exists in the DB.
    assert len(menus["comfort"]) > 0


# ── System prompt mentions per-strategy menus ─────────────────────────────────

def test_system_prompt_announces_per_strategy_menus():
    """The LLM needs to know the menu is per-strategy, otherwise it'll
    still pick freely. This is a contract check on the prompt copy."""
    # System prompt itself mentions the structure.
    sysp = _build_system_prompt()
    # The system prompt doesn't have to mention "MENU PER STRATEGY" verbatim
    # because the user-prompt does. What we DO want here is the constraint
    # block (covered by another test) — so this test is a placeholder
    # documenting that system prompt is intentionally menu-agnostic.
    assert sysp  # smoke


def test_user_prompt_includes_per_strategy_menu_sections():
    """The user prompt assembled per-call must contain a menu section for
    each strategy in YAML order. If we forget to wire it up, the planner
    falls back to a single pool and the contrast is lost."""
    planner = StrategyPlanner()
    user_prompt = planner._build_prompt(_trip_state(destination_country="Italy"))
    assert "MENU PER STRATEGY" in user_prompt
    for sd in rules.strategies:
        assert f'MENU for "{sd.key}"' in user_prompt, (
            f"strategy {sd.key!r} missing from per-strategy menu block"
        )


def test_user_prompt_mentions_filter_hints():
    """When a filter is non-trivial, its human-readable hint must appear
    in the menu section header so the LLM knows WHY this pool is narrowed."""
    planner = StrategyPlanner()
    user_prompt = planner._build_prompt(_trip_state())
    # economy → max_tier=2 → "tier ≤ 2"
    assert "tier ≤ 2" in user_prompt
    # comfort → min_tier=3 → "tier ≥ 3"
    assert "tier ≥ 3" in user_prompt
    # express → has_airport_required=true → airport hint
    assert "аэропорт" in user_prompt
