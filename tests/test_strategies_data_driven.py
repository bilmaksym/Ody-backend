"""
End-to-end test that ``strategies.yaml`` is the single source of truth.

The proof: drop a 4-strategy YAML into a temp rules dir, point the global
RuleBook at it, and verify that:

  1. ``rules.strategies`` exposes all four entries in YAML order.
  2. ``_build_system_prompt`` (StrategyPlanner) names every strategy.
  3. ``TripEngine._price_skeletons`` happily processes four skeletons,
     sorted into YAML order, with the YAML-marked baseline picked up
     correctly in tradeoffs.

If any of these go red, someone re-introduced a hardcoded list of
strategy keys somewhere. That's the regression we're guarding against.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest


_REAL_RULES_DIR = Path(__file__).resolve().parent.parent / "app" / "rules"


@pytest.fixture
def with_temp_rules(tmp_path):
    """Point the global RuleBook at a copy of the real YAMLs in tmp_path.

    Tests can then overwrite individual files (e.g. strategies.yaml) and
    call ``rules.reload()`` to pick up the change. On exit the singleton
    is restored to the original dir and reloaded so other tests are
    untouched.
    """
    for name in ("strategies.yaml", "trip_profiles.yaml", "fallback_pricing.yaml"):
        shutil.copy(_REAL_RULES_DIR / name, tmp_path / name)

    from app.rules import rules as rb  # singleton
    original_dir = rb._dir
    rb._dir = tmp_path
    rb.reload()
    yield tmp_path
    rb._dir = original_dir
    rb.reload()


FOUR_STRATEGIES_YAML = dedent("""
- key: economy
  label_ru: "Эконом"
  planner_hint: "Самая дешёвая опция; bus/train; tier 1-2 cities."
  baseline: false
  objective: minimize_total_price
  constraints: {max_transfers: 3}
  preferred_modes: [bus, train, flight]
  acceptable_modes: [flight, train, bus, ferry]
  cabin_class: economy
  hotel_tier_preference: budget
  score_weights: {price: 0.70, duration: 0.15, transfers: 0.10, departure_time: 0.05}

- key: adventure
  label_ru: "Авантюра"
  planner_hint: "Нестандартный маршрут; ferries и поезда; tier 2-3 unusual stops."
  baseline: false
  objective: balanced
  constraints: {max_transfers: 4}
  preferred_modes: [train, ferry, bus]
  acceptable_modes: [flight, train, bus, ferry, car]
  cabin_class: economy
  hotel_tier_preference: mid
  score_weights: {price: 0.30, transfers: 0.30, duration: 0.20, departure_time: 0.20}

- key: express
  label_ru: "Экспресс"
  planner_hint: "Максимум впечатлений за меньшее время; flight."
  baseline: false
  objective: minimize_total_duration
  constraints: {max_transfers: 1, max_total_duration_h: 24}
  preferred_modes: [flight, train]
  acceptable_modes: [flight, train, bus]
  cabin_class: economy
  hotel_tier_preference: mid
  score_weights: {price: 0.20, duration: 0.55, transfers: 0.15, departure_time: 0.10}

- key: comfort
  label_ru: "Комфорт"
  planner_hint: "Медленный темп; 1-2 базы; tier 3-5."
  baseline: true
  objective: maximize_comfort
  constraints: {max_transfers: 1}
  preferred_modes: [flight, train]
  acceptable_modes: [flight, train]
  cabin_class: economy
  hotel_tier_preference: comfort
  score_weights: {price: 0.20, duration: 0.25, transfers: 0.10, cabin_match: 0.20, carrier_rating: 0.15, departure_time: 0.10}
""").strip()


def test_rules_loader_picks_up_four_strategies(with_temp_rules):
    (with_temp_rules / "strategies.yaml").write_text(FOUR_STRATEGIES_YAML, encoding="utf-8")
    from app.rules import rules
    rules.reload()

    keys = [s.key for s in rules.strategies]
    assert keys == ["economy", "adventure", "express", "comfort"]
    assert rules.strategy_index("adventure") == 1
    assert rules.baseline_strategy().key == "comfort"


def test_strategy_planner_prompt_lists_every_strategy(with_temp_rules):
    """The system prompt must enumerate every strategy in YAML — not just
    the first three. The LLM needs all the keys to produce all the variants."""
    (with_temp_rules / "strategies.yaml").write_text(FOUR_STRATEGIES_YAML, encoding="utf-8")
    from app.rules import rules
    rules.reload()

    from app.services.strategy_planner import _build_system_prompt
    prompt = _build_system_prompt()

    for key in ("economy", "adventure", "express", "comfort"):
        assert f'"{key}"' in prompt, f"Prompt missing strategy key {key!r}"
    # The planner_hint copy must flow through too — that's how the LLM
    # learns what each new key means.
    assert "Авантюра" in prompt or "Нестандартный маршрут" in prompt
    # And the count line should say "4" not "3"
    assert "4 СТРАТЕГИИ" in prompt or "4 РАЗНЫЕ" in prompt


def test_strategy_planner_prompt_includes_constraints():
    """Each strategy with a max_transfers / max_total_duration_h constraint
    must surface that as a hard limit in the prompt — otherwise the LLM
    builds routes that the engine later flags as infeasible."""
    from app.services.strategy_planner import _build_system_prompt
    prompt = _build_system_prompt()

    # express in production YAML has max_transfers=1 and max_total_duration_h=24
    assert "ЖЁСТКИЕ ОГРАНИЧЕНИЯ" in prompt
    assert "не более 1 пересадки" in prompt
    assert "≤ 24ч" in prompt
    # economy has max_transfers=3
    assert "не более 3 пересадок" in prompt


def test_trip_engine_processes_four_skeletons_in_yaml_order(with_temp_rules):
    """Adding a 4th strategy in YAML must produce 4 priced results,
    sorted by YAML position, with no code change to trip_engine."""
    (with_temp_rules / "strategies.yaml").write_text(FOUR_STRATEGIES_YAML, encoding="utf-8")
    from app.rules import rules
    rules.reload()

    from app.services.trip_engine import TripEngine

    trip = SimpleNamespace(
        travelers=1,
        duration_days=5,
        travel_style="solo",
        date_start="2026-07-01",
    )
    # Build skeletons in a deliberately shuffled order to prove that the
    # engine sorts by YAML position, not by input order.
    skeleton_template = {
        "price_tier": "mid",
        "route_points": [
            {"city": "Kyiv", "nights": 0, "lat": 50.45, "lng": 30.52},
            {"city": "Rome", "nights": 5, "lat": 41.90, "lng": 12.50},
        ],
        "transport_segments": [
            {"from": "Kyiv", "to": "Rome", "mode": "flight"},
        ],
    }
    skeletons = [
        {"key": "comfort", **skeleton_template},
        {"key": "adventure", **skeleton_template},
        {"key": "economy", **skeleton_template},
        {"key": "express", **skeleton_template},
    ]
    priced = TripEngine()._price_skeletons(trip, skeletons)
    assert [p["id"] for p in priced] == ["economy", "adventure", "express", "comfort"]


def test_tradeoffs_anchor_on_yaml_marked_baseline(with_temp_rules):
    """Move baseline=true to a different strategy and verify tradeoffs
    re-anchor accordingly — the engine never had a hardcoded 'comfort'."""
    yaml_with_economy_baseline = FOUR_STRATEGIES_YAML.replace(
        # original "comfort" with baseline=true
        'key: comfort\n  label_ru: "Комфорт"\n  planner_hint: "Медленный темп; 1-2 базы; tier 3-5."\n  baseline: true',
        # rewrite comfort baseline=false
        'key: comfort\n  label_ru: "Комфорт"\n  planner_hint: "Медленный темп; 1-2 базы; tier 3-5."\n  baseline: false',
    ).replace(
        # rewrite economy baseline=true
        'key: economy\n  label_ru: "Эконом"\n  planner_hint: "Самая дешёвая опция; bus/train; tier 1-2 cities."\n  baseline: false',
        'key: economy\n  label_ru: "Эконом"\n  planner_hint: "Самая дешёвая опция; bus/train; tier 1-2 cities."\n  baseline: true',
    )
    (with_temp_rules / "strategies.yaml").write_text(yaml_with_economy_baseline, encoding="utf-8")
    from app.rules import rules
    rules.reload()

    assert rules.baseline_strategy().key == "economy"

    from app.services.trip_engine import TripEngine
    trip = SimpleNamespace(
        travelers=1, duration_days=5, travel_style="solo", date_start="2026-07-01"
    )
    skeleton_template = {
        "price_tier": "mid",
        "route_points": [
            {"city": "Kyiv", "nights": 0, "lat": 50.45, "lng": 30.52},
            {"city": "Rome", "nights": 5, "lat": 41.90, "lng": 12.50},
        ],
        "transport_segments": [{"from": "Kyiv", "to": "Rome", "mode": "flight"}],
    }
    skeletons = [
        {"key": "economy", **skeleton_template},
        {"key": "comfort", **skeleton_template},
    ]
    priced = TripEngine()._price_skeletons(trip, skeletons)
    economy_row = next(p for p in priced if p["id"] == "economy")
    # When economy is the baseline, it saves 0 vs itself.
    assert economy_row["tradeoffs"]["saves_vs_baseline_eur"] == 0


def test_two_baselines_in_yaml_rejected_at_load(with_temp_rules):
    """Defensive: the loader must yell if YAML breaks the single-baseline
    invariant. Otherwise tradeoffs become ambiguous."""
    broken = FOUR_STRATEGIES_YAML.replace(
        'key: economy\n  label_ru: "Эконом"\n  planner_hint: "Самая дешёвая опция; bus/train; tier 1-2 cities."\n  baseline: false',
        'key: economy\n  label_ru: "Эконом"\n  planner_hint: "Самая дешёвая опция; bus/train; tier 1-2 cities."\n  baseline: true',
    )
    # Now both economy and comfort are baseline=true.
    (with_temp_rules / "strategies.yaml").write_text(broken, encoding="utf-8")
    from app.rules import rules
    rules.reload()

    with pytest.raises(ValueError, match="exactly one strategy with baseline"):
        _ = rules.strategies
