"""
Tests for app/rules/loader.py — Pydantic validation, file parsing, and a
byte-for-byte comparison between the loaded data and the literals that used
to live in ``trip_engine.py``.

The byte-for-byte checks are the heart of step 1 ("rules loader without
behaviour change"). If anything in this test fails after a YAML edit, the
edit changed real behaviour somewhere — that's a useful early warning.
"""
from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest

from app.rules import rules
from app.rules.loader import (
    FallbackPricing,
    RuleBook,
    StrategyDef,
    TripProfile,
)


# ── Strategies ────────────────────────────────────────────────────────────────

def test_strategies_loaded_three_unique_keys_in_ui_order():
    """Order in strategies.yaml is the UI display order. Economy first
    (cheapest, simplest call to action) → express → comfort (most premium)."""
    keys = [s.key for s in rules.strategies]
    assert keys == ["economy", "express", "comfort"], (
        "strategies.yaml order is the UI order. If you reorder/rename, also "
        "check baseline=true placement and the planner prompt regen test."
    )
    assert len(set(keys)) == len(keys)


def test_strategy_indices_match_yaml_order():
    """strategy_index() is used by TripEngine to sort priced results.
    It must return the YAML position so adding a 4th strategy in YAML
    sorts it correctly without any code change."""
    assert rules.strategy_index("economy") == 0
    assert rules.strategy_index("express") == 1
    assert rules.strategy_index("comfort") == 2
    # Unknown keys sort to the end (max + 1 isn't required — anything ≥ len).
    assert rules.strategy_index("does-not-exist") == 3


def test_baseline_strategy_is_comfort():
    """Tradeoffs ("saves vs ...") anchor on this. Must be uniquely defined."""
    b = rules.baseline_strategy()
    assert b.key == "comfort"
    baselines = [s.key for s in rules.strategies if s.baseline]
    assert baselines == ["comfort"], f"Expected exactly one baseline, got {baselines}"


def test_strategy_planner_hint_is_present_for_all():
    """The LLM prompt is generated from these. An empty hint means the
    planner gets only the key + label — usable but worse."""
    for s in rules.strategies:
        assert s.planner_hint, f"Strategy {s.key!r} missing planner_hint in YAML"


def test_strategy_express_weights_sum_to_one():
    """Score weights are interpreted as a probability-like distribution;
    drift away from sum=1 makes per-strategy comparisons confusing."""
    s = rules.strategy("express")
    assert s is not None
    total = sum(s.score_weights.values())
    assert abs(total - 1.0) < 0.01, f"express weights sum {total} ≠ 1.0"


def test_strategy_objectives_are_known():
    valid = {"minimize_total_price", "minimize_total_duration",
             "maximize_comfort", "balanced"}
    for s in rules.strategies:
        assert s.objective in valid, f"unknown objective {s.objective!r} for {s.key}"


def test_strategy_lookup_unknown_returns_none():
    assert rules.strategy("does-not-exist") is None


# ── Trip profiles — byte-for-byte vs old literals ─────────────────────────────

def test_all_four_profiles_present():
    assert set(rules.trip_profiles) == {"family", "business", "friends", "solo"}


def test_family_profile_matches_legacy_literal():
    """The legacy_dict view must reproduce the old TRIP_PROFILES['family']
    literal exactly — that's the contract for ``not changing behaviour``."""
    legacy = rules.trip_profiles_legacy()["family"]
    assert legacy["price_adj"] == 1.10
    assert legacy["comfort_floor"] == 3
    assert legacy["strategy_labels"] == {
        "economy": "Семейный эконом",
        "express": "Оптимальный",
        "comfort": "Семейный комфорт",
    }
    assert legacy["hotel"]["family_rooms"] is True
    assert legacy["hotel"]["safety_weight"] == "high"
    assert legacy["hotel"]["scoring"] == {
        "family_room": 20, "breakfast": 10, "kitchenette": 8,
        "rating_above_8_5": 15, "near_transport": 8,
        "nightlife_area": -12, "shared_bathroom": -25,
    }
    assert legacy["pace"]["max_transfers_total"] == 2
    assert legacy["pace"]["max_transfers_per_day"] == 1
    assert legacy["pace"]["avoid_late_arrivals"] is True
    assert legacy["transport"]["prefer_direct_routes"] is True


def test_business_profile_matches_legacy_literal():
    legacy = rules.trip_profiles_legacy()["business"]
    assert legacy["price_adj"] == 1.20
    assert legacy["comfort_floor"] == 3
    assert legacy["pace"]["max_transfers_total"] == 1
    assert legacy["hotel"]["scoring"]["near_business_district"] == 20
    assert legacy["hotel"]["scoring"]["unstable_wifi"] == -30


def test_friends_profile_matches_legacy_literal():
    legacy = rules.trip_profiles_legacy()["friends"]
    assert legacy["price_adj"] == 0.88
    assert legacy["comfort_floor"] == 2
    assert legacy["pace"]["max_transfers_total"] == 3
    assert legacy["hotel"]["apartment_preferred"] is True
    assert legacy["transport"]["group_discount"] is True


def test_solo_profile_matches_legacy_literal():
    legacy = rules.trip_profiles_legacy()["solo"]
    assert legacy["price_adj"] == 0.80
    assert legacy["comfort_floor"] == 2
    assert legacy["pace"]["max_transfers_total"] == 4
    assert legacy["hotel"]["boutique_preferred"] is True
    assert legacy["hotel"]["safety_weight"] == "medium"


# ── Fallback pricing — byte-for-byte vs old literals ──────────────────────────

def test_fallback_pricing_matches_legacy_literals():
    fp = rules.fallback_pricing
    assert fp.price_per_km == {
        "flight": 0.15, "train": 0.12, "bus": 0.06, "car": 0.10, "ferry": 0.08,
    }
    assert fp.speed_kmh == {
        "flight": 600, "train": 110, "bus": 70, "car": 80, "ferry": 30,
    }
    assert fp.mode_overhead_min == {
        "flight": 90, "train": 15, "bus": 10, "car": 5, "ferry": 30,
    }
    assert fp.hotel_per_night == {
        "budget": 60, "mid": 110, "comfort": 200, "premium": 400,
    }
    assert fp.comfort_by_tier == {
        "budget": 2, "mid": 3, "comfort": 4, "premium": 5,
    }
    assert fp.daily_food == {
        "budget": 25, "mid": 50, "comfort": 80, "premium": 150,
    }
    assert fp.daily_activities == {
        "budget": 15, "mid": 30, "comfort": 60, "premium": 120,
    }


def test_trip_engine_constants_alias_the_rules():
    """The module-level UPPER_CASE constants in trip_engine must mirror the
    loader's data. If someone accidentally reverts to inline literals, the
    values would drift and this catches it.

    Note: equality (==) not identity (is). Other tests use ``rules.reload()``
    on the singleton which produces a fresh dict; ``trip_engine`` only
    binds the alias once at import time, so identity is brittle. Equality
    is what the contract actually needs."""
    from app.services import trip_engine
    fp = rules.fallback_pricing
    assert trip_engine.PRICE_PER_KM == fp.price_per_km
    assert trip_engine.SPEED_KMH == fp.speed_kmh
    assert trip_engine.HOTEL_PER_NIGHT == fp.hotel_per_night
    assert trip_engine.COMFORT_BY_TIER == fp.comfort_by_tier


def test_trip_engine_trip_profiles_match_loader():
    from app.services import trip_engine
    assert set(trip_engine.TRIP_PROFILES) == {"family", "business", "friends", "solo"}
    assert trip_engine.TRIP_PROFILES["family"]["price_adj"] == 1.10
    assert trip_engine.DEFAULT_PROFILE is trip_engine.TRIP_PROFILES["solo"]


# ── Loader internals ──────────────────────────────────────────────────────────

def test_reload_picks_up_disk_changes(tmp_path: Path):
    """``RuleBook.reload()`` is meant for tests; verify it actually drops
    the cached_property values so the next access re-reads disk."""
    # Build a minimal stand-alone rules dir.
    (tmp_path / "strategies.yaml").write_text("[]", encoding="utf-8")
    (tmp_path / "trip_profiles.yaml").write_text("{}", encoding="utf-8")
    (tmp_path / "fallback_pricing.yaml").write_text(dedent("""
        price_per_km: {flight: 0.1}
        speed_kmh: {flight: 500}
        mode_overhead_min: {flight: 60}
        hotel_per_night: {budget: 50}
        comfort_by_tier: {budget: 1}
        daily_food: {budget: 10}
        daily_activities: {budget: 5}
    """).strip(), encoding="utf-8")

    rb = RuleBook(rules_dir=tmp_path)
    assert rb.fallback_pricing.price_per_km == {"flight": 0.1}

    # Mutate disk, reload, observe.
    (tmp_path / "fallback_pricing.yaml").write_text(dedent("""
        price_per_km: {flight: 0.99}
        speed_kmh: {flight: 500}
        mode_overhead_min: {flight: 60}
        hotel_per_night: {budget: 50}
        comfort_by_tier: {budget: 1}
        daily_food: {budget: 10}
        daily_activities: {budget: 5}
    """).strip(), encoding="utf-8")

    rb.reload()
    assert rb.fallback_pricing.price_per_km == {"flight": 0.99}


def test_duplicate_strategy_keys_rejected(tmp_path: Path):
    (tmp_path / "strategies.yaml").write_text(dedent("""
        - key: dup
          label_ru: "A"
          objective: balanced
        - key: dup
          label_ru: "B"
          objective: balanced
    """).strip(), encoding="utf-8")
    rb = RuleBook(rules_dir=tmp_path)
    with pytest.raises(ValueError, match="Duplicate strategy keys"):
        _ = rb.strategies


def test_missing_file_raises_clearly(tmp_path: Path):
    rb = RuleBook(rules_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="Rules file missing"):
        _ = rb.strategies


def test_typed_models_expose_attributes():
    """A spot check that the Pydantic layer actually gives us typed access
    (not just dict access) — useful when the caller wants the IDE to help."""
    family = rules.trip_profiles["family"]
    assert isinstance(family, TripProfile)
    assert family.price_adj == 1.10
    expr = rules.strategy("express")
    assert isinstance(expr, StrategyDef)
    assert expr.cabin_class == "economy"
    assert isinstance(rules.fallback_pricing, FallbackPricing)
