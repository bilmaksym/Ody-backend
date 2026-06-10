"""
Rules loader — parses the YAML data files into typed Pydantic models and
exposes a process-wide ``rules`` singleton.

Why Pydantic and not just ``yaml.safe_load`` dicts:
  - We get validation for free. A typo in ``trip_profiles.yaml`` like
    ``price_ajd: 1.10`` would silently turn into "no price adjustment" with
    raw dicts; Pydantic catches the extra/missing field at import time.
  - Type stubs flow into IDEs and reviewers. ``profile.price_adj`` beats
    ``profile["price_adj"]`` for catching renames.
  - Future versioning (e.g. ``schema_version: 2``) plugs in here.

We tolerate ``extra="allow"`` on profile sub-blocks (hotel/pace/transport)
because new preference signals get added often as discovery_schema grows,
and we don't want a 3-line YAML edit to require a 5-line model edit.

Test usage: call ``RuleBook.reload()`` between tests if you want to verify
loader behaviour against a temporary file.
"""
from __future__ import annotations

import logging
from functools import cached_property
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

_RULES_DIR = Path(__file__).parent


# ── Sub-models for trip_profiles.yaml ─────────────────────────────────────────

class HotelPrefs(BaseModel):
    """Preference signals + scoring deltas for hotel selection.
    ``extra="allow"`` so new keys in YAML don't require a model edit."""
    model_config = ConfigDict(extra="allow")
    scoring: dict[str, int] = Field(default_factory=dict)


class PacePrefs(BaseModel):
    model_config = ConfigDict(extra="allow")
    max_transfers_total: Optional[int] = None
    max_transfers_per_day: Optional[int] = None


class TransportPrefs(BaseModel):
    model_config = ConfigDict(extra="allow")


class TripProfile(BaseModel):
    """One trip-type profile (family/business/friends/solo/...)."""
    model_config = ConfigDict(extra="forbid")
    hotel: HotelPrefs = Field(default_factory=HotelPrefs)
    pace: PacePrefs = Field(default_factory=PacePrefs)
    transport: TransportPrefs = Field(default_factory=TransportPrefs)
    strategy_labels: dict[str, str] = Field(default_factory=dict)
    price_adj: float = 1.0
    comfort_floor: int = 2

    def as_legacy_dict(self) -> dict[str, Any]:
        """Render as the dict shape TripEngine has used for years.

        Existing code paths (``TRIP_PROFILES.get(...)`` then poking nested
        keys) keep working unchanged after the refactor — we just feed
        them this dict instead of a literal at module scope.
        """
        return {
            "hotel": self.hotel.model_dump(),
            "pace": self.pace.model_dump(),
            "transport": self.transport.model_dump(),
            "strategy_labels": dict(self.strategy_labels),
            "price_adj": self.price_adj,
            "comfort_floor": self.comfort_floor,
        }


# ── Sub-models for strategies.yaml ────────────────────────────────────────────

class StrategyConstraints(BaseModel):
    model_config = ConfigDict(extra="allow")
    max_transfers: Optional[int] = None
    max_total_duration_h: Optional[float] = None
    direct_flights_preferred: bool = False


class ExperienceProfile(BaseModel):
    """Per-strategy stylistic and budget shape of the in-city experience.

    Solves a real product problem: when the user has a hard destination
    request (e.g. "Kyiv → Barcelona"), per-strategy city filtering can't
    differentiate — every strategy targets the same city. The contrast
    must come from how the trip is LIVED in that city, not where it goes.

    Two kinds of fields:
      - `*_ru` strings: short human-readable labels for the UI. Same text
        regardless of destination, intentionally — generic enough to read
        for both Barcelona and Bangkok.
      - `daily_*_ratio` floats: multipliers applied on top of the
        per-tier base rates in fallback_pricing.yaml. Lets economy spend
        €15/day on food while comfort spends €40/day on the same trip.

    extra="allow" so future axes (sustainability_ratio, sleep_quality,
    cultural_depth, ...) can be added in YAML without touching this model.
    """
    model_config = ConfigDict(extra="allow")
    # Human-readable copy for the UI card. Empty string → frontend hides
    # that row. Keep these short — they render in a compact list.
    accommodation_style_ru: str = ""
    food_style_ru: str = ""
    activity_style_ru: str = ""
    pace_ru: str = ""
    # Cost multipliers — applied on top of DAILY_FOOD/DAILY_ACTIVITIES
    # tier rates. 1.0 = base, <1 = save, >1 = splurge. Strategies with
    # different multipliers produce visibly different total prices even
    # when the route is identical.
    daily_food_ratio: float = 1.0
    daily_activities_ratio: float = 1.0


class DestinationFilter(BaseModel):
    """Per-strategy filter applied to the curated destinations pool BEFORE
    the planner LLM sees it.

    The purpose is contrast — without this each strategy receives the same
    menu of 12 cities and the LLM, being asked to "make 3 different
    options", often produces overlapping routes (same cities, different
    transfer counts). By narrowing the pool per strategy, each one gets a
    distinct pool: economy from tier 1-2, comfort from tier 3-5, etc.

    All fields are optional — an empty filter means "use the full pool".
    extra="allow" so YAML can introduce new filter dimensions (e.g.
    ``vibe_match`` for an adventure strategy) without touching this model.
    """
    model_config = ConfigDict(extra="allow")
    # Inclusive bounds on Destination.tier (1=backpacker .. 5=premium).
    min_tier: Optional[int] = None
    max_tier: Optional[int] = None
    # When True, only destinations with their own airport survive (rules out
    # cities reachable only via nearest_major_hub — useful for express).
    has_airport_required: bool = False
    # Soft cap on how many stay-points the planner should propose for this
    # strategy. Used in the prompt copy, not enforced server-side.
    max_destinations: Optional[int] = None
    # Hint copy injected into the prompt — purely human-readable nudge.
    same_country_bonus: bool = False
    prefer_hubs: bool = False


class StrategyDef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str
    label_ru: str
    # Short label used as a "priority" sub-badge on the strategy card —
    # tells the user at a glance what THIS variant optimises for (budget,
    # time, comfort). Editable in YAML; adding a 4th strategy with its own
    # priority label requires zero code changes.
    priority_label_ru: str = ""
    objective: str
    # One-sentence description fed to the StrategyPlanner LLM so it knows
    # what "express" / "economy" / "comfort" mean WITHOUT the description
    # being burned into Python code. Empty string is allowed — the planner
    # will still get the key/label but with thinner guidance.
    planner_hint: str = ""
    # The single strategy tradeoffs are computed relative to ("saves vs
    # comfort"). Exactly one entry should be the baseline; the loader
    # enforces this at parse time.
    baseline: bool = False
    constraints: StrategyConstraints = Field(default_factory=StrategyConstraints)
    preferred_modes: list[str] = Field(default_factory=list)
    acceptable_modes: list[str] = Field(default_factory=list)
    cabin_class: str = "economy"
    hotel_tier_preference: str = "mid"
    score_weights: dict[str, float] = Field(default_factory=dict)
    # Per-strategy filter on the candidate destinations pool. Empty by
    # default — old YAML without this field keeps the prior "one menu for
    # all" behaviour (pool unchanged per strategy).
    destination_filter: DestinationFilter = Field(default_factory=DestinationFilter)
    # Per-strategy in-city experience profile — same destination, different
    # accommodation/food/activities feel and budget. The piece that
    # differentiates strategies for hard-fixed single-city trips.
    experience_profile: ExperienceProfile = Field(default_factory=ExperienceProfile)


# ── Sub-model for fallback_pricing.yaml ───────────────────────────────────────

class FallbackPricing(BaseModel):
    """Number tables consumed by TripEngine when a real quote isn't available.

    We keep the field names lower-snake-case to match the YAML keys; existing
    code in trip_engine.py reads these as UPPER_CASE module-level aliases
    (set up below at import time), so no call sites change.
    """
    model_config = ConfigDict(extra="forbid")
    price_per_km: dict[str, float]
    speed_kmh: dict[str, float]
    mode_overhead_min: dict[str, int]
    hotel_per_night: dict[str, float]
    comfort_by_tier: dict[str, int]
    daily_food: dict[str, float]
    daily_activities: dict[str, float]


# ── Top-level loader ──────────────────────────────────────────────────────────

class RuleBook:
    """Process-wide singleton that owns the parsed rule data.

    Files are loaded eagerly on first attribute access (lazy via cached_property)
    so import order doesn't matter. Call ``reload()`` to force a re-read —
    used by tests, not in normal runtime.
    """

    def __init__(self, rules_dir: Path = _RULES_DIR):
        self._dir = rules_dir

    def _load_yaml(self, name: str) -> Any:
        path = self._dir / name
        if not path.exists():
            raise FileNotFoundError(
                f"Rules file missing: {path}. Make sure the rules/ package "
                "ships its YAML data alongside the Python code."
            )
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    @cached_property
    def strategies(self) -> list[StrategyDef]:
        raw = self._load_yaml("strategies.yaml")
        if not isinstance(raw, list):
            raise ValueError("strategies.yaml must be a YAML list")
        out = [StrategyDef(**entry) for entry in raw]
        keys = [s.key for s in out]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate strategy keys in strategies.yaml: {keys}")
        baselines = [s.key for s in out if s.baseline]
        if len(baselines) != 1:
            raise ValueError(
                f"strategies.yaml must mark exactly one strategy with "
                f"baseline=true; got {len(baselines)}: {baselines}. "
                "Tradeoffs (saves_vs_*, comfort_delta) need a single anchor."
            )
        return out

    @cached_property
    def trip_profiles(self) -> dict[str, TripProfile]:
        raw = self._load_yaml("trip_profiles.yaml")
        if not isinstance(raw, dict):
            raise ValueError("trip_profiles.yaml must be a mapping")
        return {key: TripProfile(**val) for key, val in raw.items()}

    @cached_property
    def fallback_pricing(self) -> FallbackPricing:
        raw = self._load_yaml("fallback_pricing.yaml")
        return FallbackPricing(**raw)

    # ── Convenience helpers consumed by TripEngine ────────────────────────────

    def strategy(self, key: str) -> Optional[StrategyDef]:
        """Look up one strategy by key. Returns None for unknown keys —
        callers decide whether to default or to error."""
        for s in self.strategies:
            if s.key == key:
                return s
        return None

    def strategy_index(self, key: str) -> int:
        """Position in ``strategies.yaml`` (used for stable sort in API
        responses + UI). Unknown keys sort to the end."""
        for i, s in enumerate(self.strategies):
            if s.key == key:
                return i
        return len(self.strategies)  # unknown → after the last known

    def baseline_strategy(self) -> StrategyDef:
        """The strategy tradeoffs are computed relative to. Guaranteed
        non-None because ``strategies`` raises if 0 or >1 baselines."""
        for s in self.strategies:
            if s.baseline:
                return s
        # Unreachable — strategies loader enforces exactly-one. The fallback
        # keeps the type checker happy and gives a sane answer if someone
        # bypasses the loader.
        return self.strategies[-1]

    def trip_profiles_legacy(self) -> dict[str, dict[str, Any]]:
        """Materialize all profiles in the dict-of-dicts shape TripEngine
        originally consumed (and still does). This is the single integration
        point between the typed loader and the legacy code path."""
        return {key: p.as_legacy_dict() for key, p in self.trip_profiles.items()}

    def reload(self) -> None:
        """Drop all cached_property values so the next access re-reads disk.
        Tests use this; production code does not need it."""
        for attr in ("strategies", "trip_profiles", "fallback_pricing"):
            self.__dict__.pop(attr, None)


# ── Process-wide singleton ────────────────────────────────────────────────────
# Imported as ``from app.rules import rules``. Cheap to create — actual file
# reads happen on first access via cached_property.

rules = RuleBook()
