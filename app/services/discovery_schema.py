"""
Discovery Schema — single source of truth for what we need to know about a
trip to produce a quality recommendation.

Fields are split into two tiers:
  - required: blocks `generate_strategies`. Without these the trip engine
    can't produce differentiated options (e.g. without `duration_days` we
    can't price; without `kids_ages` we can't pick family-friendly tier).
  - shaping:  improves recommendation quality but doesn't block. The LLM
    asks about these when the conversation naturally surfaces them, OR
    after all required slots are filled. They appear in the discovery
    brief so the LLM knows they exist; they DON'T appear in the progress
    strip (which is sized to "what does the user have to answer").

Per trip type we declare:
  - the field list (each with importance + priority)
  - destination_strategy (`user_first` for business; `after_discovery` for
    family/solo/friends — system suggests the country once preferences are clear)
  - tone of voice for that audience
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Optional

DEFAULT_TRAVEL_STYLE = "solo"
TravelStyle = Literal["family", "business", "solo", "friends"]
DestinationStrategy = Literal["user_first", "after_discovery"]
FieldKind = Literal["str", "int", "float", "list[int]"]
FieldImportance = Literal["required", "shaping", "optional"]


@dataclass(frozen=True)
class FieldDef:
    name: str
    label: str
    placeholder: str
    kind: FieldKind
    priority: int                   # 1 = ask first, higher = later
    importance: FieldImportance
    extract_hint: str
    ask_template: str
    fallback_options: list[str]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TripTypeProfile:
    travel_style: TravelStyle
    fields: tuple[FieldDef, ...]
    destination_strategy: DestinationStrategy
    tone: str
    intro_phrase: str

    def required_field_names(self) -> list[str]:
        return [f.name for f in self.fields if f.importance == "required"]

    def shaping_field_names(self) -> list[str]:
        return [f.name for f in self.fields if f.importance == "shaping"]


# ─────────────────────────────────────────────────────────────────────────────
# Reusable field building blocks
# ─────────────────────────────────────────────────────────────────────────────

def _destination(priority: int, ask: str, options: list[str]) -> FieldDef:
    return FieldDef(
        name="destination_country",
        label="Куда",
        placeholder="Направление?",
        kind="str",
        priority=priority,
        importance="required",
        extract_hint="country/city name (Italy, Bali, Dubai). Continents (Africa/Asia) ARE NOT countries — store in must_haves instead.",
        ask_template=ask,
        fallback_options=options,
        reason="Specific country — drives entire route and pricing",
    )


def _duration(priority: int) -> FieldDef:
    return FieldDef(
        name="duration_days",
        label="Срок",
        placeholder="Сколько дней?",
        kind="int",
        priority=priority,
        importance="required",
        extract_hint='"2 weeks" / "10 days" / "месяц" → integer days.',
        ask_template="На сколько дней планируете поездку?",
        fallback_options=["5 дней", "8 дней", "10 дней", "2 недели"],
        reason="Days available — drives number of cities, transport mode, pacing",
    )


def _budget(priority: int) -> FieldDef:
    return FieldDef(
        name="budget_amount",
        label="Бюджет",
        placeholder="Сумма?",
        kind="float",
        priority=priority,
        importance="required",
        extract_hint='"до 2000" / "5к" / "3 тыс EUR" / range "2-4k" → upper bound in EUR.',
        ask_template="Примерный бюджет (EUR)?",
        fallback_options=["до 1500", "1500–3000", "3000–5000", "без ограничений"],
        reason="Total budget — required to differentiate the 3 strategies",
    )


# Universal trip vibe — what KIND of experience the user wants. Same
# vocabulary across all trip types so the strategy generator has one input
# to pivot on (beach destinations vs city breaks vs nature itineraries vs
# adventure routes), instead of translating "исследовать"/"чилл"/"пляж" from
# 3 different per-type fields. Required for family/solo/friends; shaping for
# business (a business trip vibe is "leisure extension" — useful but not
# blocking, since the work itself is the trip).
def _vibe(priority: int, importance: FieldImportance = "required") -> FieldDef:
    return FieldDef(
        name="vibe",
        label="Тип отдыха",
        placeholder="Какой отдых?",
        kind="str",
        priority=priority,
        importance=importance,
        extract_hint='"пляж/море" / "город/культура" / "природа/горы" / "активный/приключения" / "микс".',
        ask_template="Какой отдых хочется?",
        fallback_options=[
            "Пляж и море",
            "Город и культура",
            "Природа и горы",
            "Активный отдых",
            "Микс",
        ],
        reason="Trip character — drives destination shape (beach city vs cultural city vs mountain region)",
    )


# date_start is shaping — when known, the engine uses real seasonal pricing;
# when unknown, the engine falls back to median seasonal estimates.
def _date_start(priority: int) -> FieldDef:
    return FieldDef(
        name="date_start",
        label="Когда",
        placeholder="Когда едете?",
        kind="str",
        priority=priority,
        importance="shaping",
        extract_hint='"в августе" / "летом" / "10-20 марта" / "начало июля 2027".',
        ask_template="Когда планируете поехать?",
        fallback_options=["В этом месяце", "Через месяц", "Лето", "Не определились"],
        reason="Enables seasonal pricing and real availability checks",
    )


# Travelers — required for business/friends (actual group affects everything),
# shaping for family/solo (derivable: family ≈ adults+kids_ages count; solo = 1).
def _travelers_required(priority: int, ask: str, options: list[str], reason: str) -> FieldDef:
    return FieldDef(
        name="travelers",
        label="Кто едет",
        placeholder="Сколько человек?",
        kind="int",
        priority=priority,
        importance="required",
        extract_hint='"вдвоём" / "нас 4" / "командой 5" → integer.',
        ask_template=ask,
        fallback_options=options,
        reason=reason,
    )


def _travelers_shaping(priority: int) -> FieldDef:
    return FieldDef(
        name="travelers",
        label="Кто едет",
        placeholder="Сколько человек?",
        kind="int",
        priority=priority,
        importance="shaping",
        extract_hint='Total head count. Often derivable: family = adults + kids_ages count; business solo = 1.',
        ask_template="Сколько ВСЕГО человек едет?",
        fallback_options=["1", "2", "3", "4", "5+"],
        reason="Group size for hotel rooms — usually inferable from other fields",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4 Trip Type Profiles
# ─────────────────────────────────────────────────────────────────────────────

PROFILES: dict[str, TripTypeProfile] = {
    "family": TripTypeProfile(
        travel_style="family",
        destination_strategy="after_discovery",
        tone="тёплый, заботливый о детях, предлагает паузы и неспешный темп",
        intro_phrase="Расскажите про поездку — кто едет, что любите, чего хочется?",
        fields=(
            FieldDef(
                name="kids_ages",
                label="Дети",
                placeholder="Возраст детей?",
                kind="str",
                priority=1,
                importance="required",
                extract_hint='"2 детей 5 и 9" / "ребёнок 3 года" / "подросток" / "без детей".',
                ask_template="Сколько детей и какого возраста?",
                fallback_options=["1 ребёнок 0–3", "1 ребёнок 4–10", "2 детей 4–10", "Подросток(и)", "Без детей"],
                reason="Number/ages of kids — biggest single driver of family-trip recommendations",
            ),
            _vibe(priority=2),
            _duration(priority=3),
            FieldDef(
                name="country_count",
                label="Страны",
                placeholder="Сколько стран?",
                kind="str",
                priority=5,
                importance="required",
                extract_hint='"одна страна" / "2-3 страны" / "тур по"',
                ask_template="Одна страна и спокойный отдых, или мини-тур?",
                fallback_options=["Одна страна", "2-3 соседние страны", "Открыты к предложению"],
                reason="One country (slow) vs multi-country tour — defines route shape",
            ),
            _travelers_shaping(priority=6),
            _budget(priority=7),
            _date_start(priority=8),
            _destination(
                priority=9,
                ask="Куда хотите поехать с семьёй?",
                options=["Италия", "Испания", "Хорватия", "Греция", "Черногория"],
            ),
        ),
    ),

    "business": TripTypeProfile(
        travel_style="business",
        destination_strategy="user_first",
        tone="деловой, краткий, фокус на расписании и удобстве",
        intro_phrase="Куда командировка и зачем — переговоры, конференция, клиент?",
        fields=(
            _destination(
                priority=1,
                ask="Куда командировка?",
                options=["Германия", "Франция", "Италия", "Нидерланды", "Польша"],
            ),
            # Vibe is shaping for business — captures whether the trip is
            # pure work or has a leisure extension (city walking, weekend
            # nature break, etc). Refines hotel area but doesn't block.
            _vibe(priority=2, importance="shaping"),
            _duration(priority=3),
            # Meeting purpose — refines hotel district (business / convention)
            # but not strictly needed to build the skeleton.
            FieldDef(
                name="meeting_purpose",
                label="Встреча",
                placeholder="Цель?",
                kind="str",
                priority=4,
                importance="shaping",
                extract_hint='"переговоры" / "конференция" / "тренинг" / "клиент".',
                ask_template="Что за встреча?",
                fallback_options=["Переговоры", "Конференция", "Тренинг", "Визит к клиенту"],
                reason="Refines hotel-district scoring — not strictly required to build a trip",
            ),
            _budget(priority=5),
            # Travelers shaping for business — usually 1 (solo trip) by default.
            _travelers_shaping(priority=6),
            _date_start(priority=8),
        ),
    ),

    "solo": TripTypeProfile(
        travel_style="solo",
        destination_strategy="after_discovery",
        tone="любопытный, исследовательский, спрашивает про must-see",
        intro_phrase="Какой формат хочется — пляж, культура, природа или активный отдых?",
        fields=(
            # Vibe replaces the old per-type `trip_driver` field — same
            # information ("why is this trip happening") but in the universal
            # vocabulary that the strategy generator can pivot on.
            _vibe(priority=1),
            FieldDef(
                name="comfort_level",
                label="Комфорт",
                placeholder="Уровень?",
                kind="str",
                priority=3,
                importance="required",
                extract_hint='"бэкпекинг" / "средне" / "комфорт" / "премиум".',
                ask_template="Уровень комфорта?",
                fallback_options=["Бэкпекинг", "Средне", "Комфорт", "Премиум"],
                reason="Hotel tier and transport class",
            ),
            _duration(priority=4),
            FieldDef(
                name="country_count",
                label="Страны",
                placeholder="Сколько стран?",
                kind="str",
                priority=5,
                importance="required",
                extract_hint='"одна страна" / "регион" / "континент" / "open".',
                ask_template="Одна страна или несколько / континент?",
                fallback_options=["Одна страна", "Регион / 2-3 страны", "Открыт к предложению"],
                reason="Single-country vs multi-country tour — route shape",
            ),
            _budget(priority=7),
            _date_start(priority=8),
            _destination(
                priority=9,
                ask="Куда хотите поехать?",
                options=["Италия", "Испания", "Португалия", "Греция", "Хорватия"],
            ),
        ),
    ),

    "friends": TripTypeProfile(
        travel_style="friends",
        destination_strategy="after_discovery",
        tone="энергичный, социальный, предлагает что делать вместе",
        intro_phrase="Что хочется с друзьями — пляж, город, природа, активный отдых?",
        fields=(
            _travelers_required(
                priority=1,
                ask="Сколько вас едет?",
                options=["2", "3–4", "5–6", "7+"],
                reason="Group size — drives apartment vs hotels, group discounts",
            ),
            _vibe(priority=2),
            _duration(priority=3),
            # group_vibe captures the social-pace axis (party vs chill) —
            # different concept from vibe (where-character). Demoted to shaping:
            # if user explicitly mentions "вечеринки" or "чилл" we capture it,
            # but it's not blocking — most groups are happy with a "Микс" tone
            # by default.
            FieldDef(
                name="group_vibe",
                label="Настрой",
                placeholder="Какой настрой?",
                kind="str",
                priority=4,
                importance="shaping",
                extract_hint='"вечеринки" / "чилл" / "активный" / "микс" — социальный настрой группы.',
                ask_template="Какой настрой у поездки?",
                fallback_options=["Вечеринки", "Чилл", "Активно вместе", "Микс"],
                reason="Social-pace axis — separate from where-character (vibe)",
            ),
            FieldDef(
                name="country_count",
                label="Страны",
                placeholder="Сколько стран?",
                kind="str",
                priority=5,
                importance="required",
                extract_hint='"одна страна" / "тур по" / "open".',
                ask_template="Одна страна или несколько?",
                fallback_options=["Одна страна", "2-3 страны", "Открыты к идеям"],
                reason="Single-country vs multi-country — route shape",
            ),
            _budget(priority=7),
            _date_start(priority=8),
            _destination(
                priority=9,
                ask="Куда летите с друзьями?",
                options=["Италия", "Испания", "Португалия", "Хорватия", "Греция"],
            ),
        ),
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Free-text discovery fields
# ─────────────────────────────────────────────────────────────────────────────

DISCOVERY_STR_FIELDS: frozenset[str] = frozenset({
    "kids_ages", "meeting_purpose", "trip_driver", "group_vibe",
    "vibe", "comfort_level", "country_count",
})


# ─────────────────────────────────────────────────────────────────────────────
# Helper API
# ─────────────────────────────────────────────────────────────────────────────

def get_profile(travel_style: Optional[str]) -> TripTypeProfile:
    return PROFILES.get(travel_style or DEFAULT_TRAVEL_STYLE, PROFILES[DEFAULT_TRAVEL_STYLE])


def required_fields_for(travel_style: Optional[str]) -> list[str]:
    """Required field names in priority order — these block generate_strategies."""
    profile = get_profile(travel_style)
    return [f.name for f in sorted(profile.fields, key=lambda x: x.priority)
            if f.importance == "required"]


def shaping_fields_for(travel_style: Optional[str]) -> list[str]:
    """Shaping field names in priority order — nice-to-have, never block."""
    profile = get_profile(travel_style)
    return [f.name for f in sorted(profile.fields, key=lambda x: x.priority)
            if f.importance == "shaping"]


def field_def(travel_style: Optional[str], field_name: str) -> Optional[FieldDef]:
    profile = get_profile(travel_style)
    for f in profile.fields:
        if f.name == field_name:
            return f
    return None


def value_for_field(field_name: str, ctx: dict) -> Optional[str]:
    if field_name == "destination_country":
        return ctx.get("destination_country") or ctx.get("destination_city") or None
    if field_name == "duration_days":
        v = ctx.get("duration_days")
        return f"{int(v)} дн" if v else None
    if field_name == "travelers":
        v = ctx.get("travelers")
        return f"{int(v)} чел" if v and int(v) > 0 else None
    if field_name == "budget_amount":
        v = ctx.get("budget_amount")
        cur = ctx.get("budget_currency", "EUR")
        return f"{int(v)} {cur}" if v and float(v) > 0 else None
    if field_name == "date_start":
        v = ctx.get("date_start")
        return v if v else None
    if field_name in DISCOVERY_STR_FIELDS:
        v = ctx.get(field_name)
        return v if v else None
    return None


def field_status(travel_style: Optional[str], ctx: dict) -> dict[str, Optional[str]]:
    """Map of REQUIRED field → current value (or None)."""
    return {f: value_for_field(f, ctx) for f in required_fields_for(travel_style)}


def shaping_status(travel_style: Optional[str], ctx: dict) -> dict[str, Optional[str]]:
    """Map of SHAPING field → current value (or None)."""
    return {f: value_for_field(f, ctx) for f in shaping_fields_for(travel_style)}


def next_missing_field(travel_style: Optional[str], ctx: dict) -> Optional[str]:
    """First REQUIRED field (by priority) that has no value yet."""
    profile = get_profile(travel_style)
    for f in sorted(profile.fields, key=lambda x: x.priority):
        if f.importance != "required":
            continue
        if not value_for_field(f.name, ctx):
            return f.name
    return None


def progress_payload(travel_style: Optional[str], ctx: dict) -> list[dict]:
    """
    Type-aware progress strip — REQUIRED fields only. Shaping fields don't
    appear here so the strip stays "what the user must answer", not "all the
    things ODY might learn about them".
    """
    profile = get_profile(travel_style)
    out: list[dict] = []
    for f in sorted(profile.fields, key=lambda x: x.priority):
        if f.importance != "required":
            continue
        val = value_for_field(f.name, ctx)
        out.append({
            "field": f.name,
            "label": f.label,
            "placeholder": f.placeholder,
            "value": val,
            "filled": val is not None,
        })
    return out


def schema_payload() -> dict[str, Any]:
    """Full discovery schema for the API."""
    return {
        "default_travel_style": DEFAULT_TRAVEL_STYLE,
        "profiles": {
            style: {
                "travel_style": p.travel_style,
                "destination_strategy": p.destination_strategy,
                "tone": p.tone,
                "intro_phrase": p.intro_phrase,
                "fields": [f.to_dict() for f in sorted(p.fields, key=lambda x: x.priority)],
            }
            for style, p in PROFILES.items()
        },
    }
