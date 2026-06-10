"""
Tests for per-strategy experience profile (step 10) — the mechanism that
differentiates strategies on a fixed single-city trip.

What's tested:
  - YAML loads experience_profile blocks into typed ExperienceProfile.
  - Each YAML strategy has non-empty copy strings (regression guard).
  - Daily food/activities cost in _price_skeletons is multiplied by the
    strategy's ratios — same destination yields different totals.
  - Experience copy is propagated into snapshot for the frontend.
"""
from __future__ import annotations

from types import SimpleNamespace

from app.rules import rules
from app.rules.loader import ExperienceProfile
from app.services.trip_engine import TripEngine


# ── YAML schema ───────────────────────────────────────────────────────────────

def test_strategies_have_experience_profile():
    for s in rules.strategies:
        assert isinstance(s.experience_profile, ExperienceProfile)


def test_experience_profile_copy_strings_present():
    """Each strategy must define non-empty copy for at least one of the
    three rows the UI renders. Otherwise the experience block is invisible."""
    for s in rules.strategies:
        exp = s.experience_profile
        non_empty = bool(exp.accommodation_style_ru or exp.food_style_ru or exp.activity_style_ru)
        assert non_empty, f"strategy {s.key!r} has empty experience_profile copy"


def test_experience_ratios_contrast_across_strategies():
    """The ratios must actually differentiate strategies. If economy and
    comfort both use 1.0, the daily costs are identical and the user sees
    no $-difference on a fixed-city trip."""
    economy = rules.strategy("economy")
    comfort = rules.strategy("comfort")
    assert economy.experience_profile.daily_food_ratio < 1.0   # spending less
    assert comfort.experience_profile.daily_food_ratio > 1.0   # spending more
    # And the gap should be meaningful (not 0.99 vs 1.01).
    food_gap = comfort.experience_profile.daily_food_ratio - economy.experience_profile.daily_food_ratio
    assert food_gap >= 0.5, f"comfort vs economy food ratio gap too small: {food_gap}"


# ── _price_skeletons applies ratios ──────────────────────────────────────────

def _trip():
    return SimpleNamespace(
        travelers=2, duration_days=7, travel_style="solo", date_start="2026-07-01",
    )


def _skeleton(key: str) -> dict:
    """Identical destination across strategies — Kyiv → Barcelona-like trip
    with a single stay. Picks up the strategy's experience profile and
    nothing else."""
    return {
        "key": key,
        "label": "test",
        "price_tier": "mid",
        "route_points": [
            {"city": "Kyiv", "nights": 0, "lat": 50.45, "lng": 30.52},
            {"city": "Barcelona", "nights": 7, "lat": 41.38, "lng": 2.17},
        ],
        "transport_segments": [
            {"from": "Kyiv", "to": "Barcelona", "mode": "flight"},
        ],
    }


def test_food_activities_differ_by_strategy_on_same_route():
    """The whole point of step 10. Three strategies with the SAME single-
    destination skeleton → three different food + activities costs in the
    budget breakdown."""
    engine = TripEngine()
    trip = _trip()
    skeletons = [_skeleton("economy"), _skeleton("express"), _skeleton("comfort")]
    priced = engine._price_skeletons(trip, skeletons)
    by_id = {s["id"]: s for s in priced}

    eco_food = by_id["economy"]["budget_breakdown"]["food"]
    exp_food = by_id["express"]["budget_breakdown"]["food"]
    com_food = by_id["comfort"]["budget_breakdown"]["food"]
    assert eco_food < exp_food < com_food, (
        f"food costs not monotonic by strategy: {eco_food} / {exp_food} / {com_food}"
    )

    eco_act = by_id["economy"]["budget_breakdown"]["activities"]
    com_act = by_id["comfort"]["budget_breakdown"]["activities"]
    assert eco_act < com_act, f"activities: eco {eco_act} ≥ comfort {com_act}"


def test_experience_copy_propagated_to_snapshot():
    """Frontend reads s.snapshot.experience.* for the three-row card block.
    Make sure the engine actually puts those strings there."""
    engine = TripEngine()
    trip = _trip()
    priced = engine._price_skeletons(trip, [_skeleton("comfort")])
    [comfort] = priced
    exp = comfort.get("experience") or {}
    assert exp.get("accommodation_style"), "accommodation_style missing on snapshot"
    assert exp.get("food_style"), "food_style missing on snapshot"
    assert exp.get("activity_style"), "activity_style missing on snapshot"


def test_food_total_uses_exact_ratio():
    """Sanity-check the math: economy ratio 0.6 → exactly 60% of base."""
    engine = TripEngine()
    trip = _trip()
    [eco] = engine._price_skeletons(trip, [_skeleton("economy")])
    # base: DAILY_FOOD["mid"]=50, duration=7, travelers=2 → 700 base
    # economy ratio is 0.6 → 420
    expected_food = round(50 * 7 * 2 * 0.6)
    assert eco["budget_breakdown"]["food"] == expected_food, (
        f"economy food: expected {expected_food}, got {eco['budget_breakdown']['food']}"
    )
