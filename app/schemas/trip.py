import json
from typing import Any, Optional

from pydantic import BaseModel, field_validator, model_validator


# ── Point & Segment ────────────────────────────────────────────────────────────

class TripPointRead(BaseModel):
    id: str
    position: int
    city: str
    country: Optional[str] = None
    point_type: str
    nights: int
    lat: Optional[float] = None
    lng: Optional[float] = None
    notes: Optional[str] = None

    model_config = {"from_attributes": True}


class TripSegmentRead(BaseModel):
    id: str
    from_point_id: str
    to_point_id: str
    mode: str
    estimated_duration_minutes: Optional[int] = None
    estimated_price_eur: Optional[float] = None

    model_config = {"from_attributes": True}


# ── Strategy ───────────────────────────────────────────────────────────────────

class TripStrategyRead(BaseModel):
    id: str
    strategy_key: str
    label: str
    description: Optional[str] = None
    total_price_eur: Optional[float] = None
    travel_time_hours: Optional[float] = None
    transfers: int
    comfort_score: int
    snapshot: Optional[dict[str, Any]] = None
    tradeoffs: Optional[dict[str, Any]] = None

    model_config = {"from_attributes": True}

    @field_validator("snapshot", mode="before")
    @classmethod
    def parse_snapshot(cls, v: Any) -> Any:
        if isinstance(v, str):
            return json.loads(v)
        return v

    @model_validator(mode="after")
    def extract_tradeoffs_from_snapshot(self) -> "TripStrategyRead":
        if self.tradeoffs is None and self.snapshot:
            self.tradeoffs = self.snapshot.get("tradeoffs")
        return self


# ── Trip ───────────────────────────────────────────────────────────────────────

class BudgetBreakdown(BaseModel):
    transport: float = 0
    hotels: float = 0
    food: float = 0
    activities: float = 0
    buffer: float = 0


class TripRead(BaseModel):
    id: str
    user_id: Optional[str] = None
    status: str

    origin_city: Optional[str] = None
    origin_country: Optional[str] = None
    destination_country: Optional[str] = None
    destination_city: Optional[str] = None

    date_start: Optional[str] = None
    date_end: Optional[str] = None
    flexibility_days: int
    duration_days: Optional[int] = None

    travelers: int
    budget_amount: Optional[float] = None
    budget_currency: str

    travel_style: Optional[str] = None
    must_haves: Optional[list[str]] = None
    avoid: Optional[list[str]] = None

    # Discovery fields — see KNOWLEDGE_PROFILE in app/services/ai_orchestrator.py
    kids_ages: Optional[str] = None        # family
    meeting_purpose: Optional[str] = None  # business
    trip_driver: Optional[str] = None      # solo
    group_vibe: Optional[str] = None       # friends
    vibe: Optional[str] = None             # family — beach/city/nature/mix
    comfort_level: Optional[str] = None    # solo — backpacker/mid/comfort/premium
    country_count: Optional[str] = None    # one / multi / continent

    selected_strategy_id: Optional[str] = None
    budget_breakdown: Optional[BudgetBreakdown] = None

    points: list[TripPointRead] = []
    segments: list[TripSegmentRead] = []
    strategies: list[TripStrategyRead] = []

    model_config = {"from_attributes": True}

    @field_validator("must_haves", "avoid", mode="before")
    @classmethod
    def parse_json_list(cls, v: Any) -> Any:
        if isinstance(v, str):
            return json.loads(v)
        return v

    @field_validator("budget_breakdown", mode="before")
    @classmethod
    def parse_budget_breakdown(cls, v: Any) -> Any:
        if isinstance(v, str):
            return json.loads(v)
        return v


# ── TripState (canonical Trip State object sent to AI and frontend) ─────────────

class TripState(BaseModel):
    """Canonical Trip State — every screen is a view of this object."""
    trip_id: str
    status: str
    context: dict[str, Any]
    route: dict[str, Any]
    budget_breakdown: Optional[dict[str, Any]] = None
    selected_strategy_id: Optional[str] = None


# ── Input / Patch schemas ──────────────────────────────────────────────────────

class TripCreate(BaseModel):
    user_id: Optional[str] = None
    origin_city: Optional[str] = None
    origin_country: Optional[str] = None
    travel_style: Optional[str] = None


class TripStatePatch(BaseModel):
    """Partial update to trip — comes from AI Orchestrator or frontend."""
    origin_city: Optional[str] = None
    origin_country: Optional[str] = None
    destination_country: Optional[str] = None
    destination_city: Optional[str] = None
    date_start: Optional[str] = None
    date_end: Optional[str] = None
    flexibility_days: Optional[int] = None
    duration_days: Optional[int] = None
    travelers: Optional[int] = None
    budget_amount: Optional[float] = None
    budget_currency: Optional[str] = None
    travel_style: Optional[str] = None
    must_haves: Optional[list[str]] = None
    avoid: Optional[list[str]] = None
    kids_ages: Optional[str] = None
    meeting_purpose: Optional[str] = None
    trip_driver: Optional[str] = None
    group_vibe: Optional[str] = None
    vibe: Optional[str] = None
    comfort_level: Optional[str] = None
    country_count: Optional[str] = None
    status: Optional[str] = None


# ── Strategy generation ────────────────────────────────────────────────────────

class StrategyRequest(BaseModel):
    """Request to Trip Engine to generate strategies."""
    trip_id: str


class StrategiesResponse(BaseModel):
    trip_id: str
    strategies: list[TripStrategyRead]


# ── Itinerary content (step 12) ────────────────────────────────────────────────

class PlaceRead(BaseModel):
    """One Place — restaurant or activity — sourced from Google Places.
    Same shape returned for both lists in StayContentRead."""
    place_id: str
    name: str
    address: str = ""
    rating: float = 0.0
    review_count: int = 0
    price_level: str = ""        # PRICE_LEVEL_*
    google_maps_uri: str = ""
    types: list[str] = []
    # URL pointing at our /places-photo proxy. Frontend uses it as a
    # background-image. Empty string when Places didn't return any photos
    # for this place (frontend falls back to the existing gradient).
    photo_url: str = ""


class StayContentRead(BaseModel):
    """Itinerary content for ONE stay-point in a trip."""
    city: str
    restaurants: list[PlaceRead] = []
    activities: list[PlaceRead] = []
    transport_tip: str = ""
    fetched_at: str = ""
    # Optional Places for hero visuals — landmark backs the city avatar in
    # the timeline, hotel_preview gives "Where to stay" a real photo + name
    # until Duffel Stays activates. Either may be null when Places returned
    # no result for that targeted query.
    landmark: PlaceRead | None = None
    hotel_preview: PlaceRead | None = None


class ItineraryResponse(BaseModel):
    """Bulk response — itinerary content for every stay-point in the trip,
    keyed by city name (matches TripPoint.city)."""
    trip_id: str
    stays: dict[str, StayContentRead] = {}


# ── AI Orchestrator output ─────────────────────────────────────────────────────

class MissingField(BaseModel):
    field: str
    reason: str


class NextQuestion(BaseModel):
    text: str
    options: Optional[list[str]] = None


class ProgressField(BaseModel):
    """One slot in the clarifying progress strip — backend is the single source of truth."""
    field: str
    label: str
    placeholder: Optional[str] = None
    value: Optional[str] = None
    filled: bool = False


class OrchestratorResponse(BaseModel):
    """Structured response from AI Orchestrator — never raw prose to frontend."""
    intent: str  # update_trip_context | ask_clarification | generate_strategies | ready
    trip_state_patch: Optional[TripStatePatch] = None
    missing_fields: list[MissingField] = []
    next_question: Optional[NextQuestion] = None
    commentary: Optional[str] = None  # human-readable explanation of reasoning
    progress: list[ProgressField] = []  # type-aware checklist for the frontend
