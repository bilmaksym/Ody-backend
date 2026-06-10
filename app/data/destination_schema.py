"""
Schema for the destinations database.

This module defines the canonical shape used by every consumer:
  - StrategyPlanner uses `vibes`, `tier`, `kid_friendly`, `party_friendly`,
    `best_months`, `has_airport`, `nearby` to filter the candidate menu.
  - TripEngine uses `lat`/`lng` for haversine distances and `tier` to scale
    pricing constants per city (Burgas tier=1 vs Zurich tier=5).
  - Validator uses `name` + `aliases` for lookups, `has_airport` to gate
    "direct flight" segments, `nearby` to validate "ferry to X" claims.
  - Itinerary screen uses `region`, `one_liner`, `nearby` for context.

Connectivity is intentionally NOT pre-baked from a single origin like Kyiv —
the user can start from any city. Instead each destination carries
origin-independent facts (`has_airport`, `airport_iata`, `nearest_major_hub`,
`region_hubs`) and the LLM + engine work out the route at planning time.
"""
from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


# Vibes match what the discovery_schema collects from the user's `vibe` field.
# Extra tags (cultural, food, romantic) are sub-flavours — useful for
# narrowing the menu when the user's vibe is "Город и культура" but they
# also said "хочу попробовать кухню".
Vibe = Literal[
    "beach", "city", "nature", "adventure", "winter",
    "wellness", "nightlife", "cultural", "food", "romantic",
    "shopping", "wildlife",
]

Continent = Literal[
    "Europe", "Asia", "Africa", "North America",
    "South America", "Oceania", "Middle East",
]

TransportMode = Literal["flight", "train", "bus", "car", "ferry"]


class NearbyCity(BaseModel):
    """A reachable city for day-trips or multi-city tours."""
    model_config = ConfigDict(extra="forbid")
    name: str
    minutes: int = Field(ge=10, le=2400)  # 10 min to 40h sanity range
    mode: TransportMode


class Destination(BaseModel):
    """One entry in the destinations DB. All consumers read this shape."""
    model_config = ConfigDict(extra="forbid")

    # ─── Identity ────────────────────────────────────────────────────────
    name: str                                 # canonical English: "Split"
    aliases: list[str] = Field(default_factory=list)  # ["Сплит", "Splitan"]
    country: str                              # canonical English: "Croatia"
    country_code: str = Field(min_length=2, max_length=2)  # ISO 3166-1: "HR"
    region: Optional[str] = None              # sub-region: "Dalmatia", "Tuscany"
    continent: Continent

    # ─── Geo ─────────────────────────────────────────────────────────────
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)

    # ─── Cost / classification ───────────────────────────────────────────
    # 1 = backpacker-cheap (Bulgaria, Albania, SE Asia)
    # 2 = budget-friendly (Croatia, Portugal, Mexico)
    # 3 = mid-range (Italy, Spain, Greece, mainland US)
    # 4 = expensive (France, Germany, Japan, UAE)
    # 5 = premium (Switzerland, Norway, Maldives, Iceland)
    tier: Literal[1, 2, 3, 4, 5]

    vibes: list[Vibe] = Field(min_length=1)
    best_months: list[int] = Field(min_length=1)

    # ─── Suitability scales (1=very poor / 5=ideal) ──────────────────────
    # 1 = stressful or dangerous for kids; long flights, harsh climate, no
    #     family infra. 5 = designed for families: pools, beaches, easy pace.
    kid_friendly: Literal[1, 2, 3, 4, 5]
    # 1 = quiet / family-only; 3 = some bars and life;
    # 5 = party central (Ibiza, Mykonos, Bangkok).
    party_friendly: Literal[1, 2, 3, 4, 5]

    # ─── Connectivity (origin-independent) ───────────────────────────────
    has_airport: bool                         # commercial airport on-site
    airport_iata: Optional[str] = Field(default=None, min_length=3, max_length=4)
    # When has_airport=False, route flights via this city instead.
    nearest_major_hub: Optional[str] = None
    # Major regional hubs that typically serve this destination — useful
    # context for the planner when computing flights from arbitrary origins.
    region_hubs: list[str] = Field(default_factory=list)

    # ─── Multi-city trip planning ────────────────────────────────────────
    nearby: list[NearbyCity] = Field(default_factory=list)

    # ─── Editorial ───────────────────────────────────────────────────────
    one_liner: str = Field(min_length=10, max_length=200)

    # ─── Metadata ────────────────────────────────────────────────────────
    last_verified: date

    # ─── Validators ──────────────────────────────────────────────────────

    @field_validator("country_code")
    @classmethod
    def _upper_country_code(cls, v: str) -> str:
        return v.upper()

    @field_validator("airport_iata")
    @classmethod
    def _upper_iata(cls, v: Optional[str]) -> Optional[str]:
        return v.upper() if v else None

    @field_validator("best_months")
    @classmethod
    def _months_in_range(cls, v: list[int]) -> list[int]:
        for m in v:
            if not 1 <= m <= 12:
                raise ValueError(f"month {m} not in 1..12")
        return sorted(set(v))

    @field_validator("aliases")
    @classmethod
    def _dedupe_aliases(cls, v: list[str]) -> list[str]:
        seen, out = set(), []
        for a in v:
            if a and a.lower() not in seen:
                seen.add(a.lower())
                out.append(a)
        return out
