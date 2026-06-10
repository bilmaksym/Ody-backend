# ODY — Architecture Principles

## Core Split: LLM vs Backend

**LLM отвечает за смысл. Код отвечает за реальность. Пользователь отвечает за решение.**

```
LLM может предлагать.
Backend должен проверять.
Пользователь должен подтверждать.
```

---

## Decision Layer Map

### Code / Rules / API (deterministic)
- Trip type → default preference profile
- Trip State (canonical, stored in DB)
- Route points and segments
- Prices and budget calculations
- Hotel / transport scoring (weighted)
- Bookings and payments
- Documents, visa rules (verified sources)
- Timers, check-in, notifications
- Geolocation and map rendering
- All recalculations on route changes
- Audit log

### LLM (reasoning + language)
- Understanding free text and voice
- Extracting preferences and intent
- Formulating clarifying questions
- Explaining options and trade-offs
- Personalizing language
- Summaries and recaps
- Conversational companion

### Hybrid (LLM proposes, backend validates)
- Strategy generation (backend computes, LLM narrates)
- Hotel selection (backend scores, LLM explains)
- Restaurants and activities
- Day plan
- Plan B on disruptions
- Preference learning

---

## Per-Screen Responsibility

| Screen | Code | LLM |
|--------|------|-----|
| Trip type | Applies preference profile | Explains what will be considered |
| Voice input | Saves to Trip State | Extracts intent, normalizes |
| Clarifying | Determines missing_fields, priority | Formulates the question |
| 3 strategies | Calculates routes, prices, scores | Explains tradeoffs per strategy |
| Map | Points, segments, recalculation | Explains changes |
| Point details | Searches + ranks hotels/transport | Personalizes and explains |
| Confirmation | Prices, availability, payment | Friendly summary |
| Departure prep | Rule-based checklists | Adapts to user |
| T-24h | Timers, check-in triggers | Friendly text |
| Companion | Plan, geo, restaurants, transport | Daily brief + recommendations |
| Recap | Facts, spend, distance | Story + insights |

---

## Travel Profiles (Rule-Based, Applied by Trip Type)

Loaded by backend on trip creation, passed into `TripState.context.preferences`.
LLM reads these weights as context — it does not compute them.

```json
{
  "family": {
    "hotel": {
      "family_rooms": true, "breakfast_preferred": true,
      "kitchenette_bonus": true, "high_noise_risk_penalty": true,
      "safety_weight": "high"
    },
    "pace": { "max_transfers_per_day": 1, "avoid_late_arrivals": true },
    "transport": { "prefer_direct_routes": true, "avoid_tight_connections": true }
  },
  "business": {
    "hotel": { "near_business_district": true, "desk_in_room": true, "unstable_wifi_penalty": "high" },
    "pace": { "tight_schedule": true, "airport_transfer_preferred": true }
  },
  "friends": {
    "hotel": { "apartment_preferred": true, "central_location": true, "nightlife_nearby": true },
    "pace": { "flexible": true, "group_activities": true }
  },
  "solo": {
    "hotel": { "boutique_preferred": true, "social_areas": true },
    "pace": { "fully_flexible": true, "local_experience": true }
  }
}
```

---

## Hotel Scoring Model (per trip type)

Scoring is deterministic. LLM only explains the result.

```
family:   family_room +20, breakfast +10, kitchenette +8,
          rating>8.5 +15, near_transport +8,
          nightlife_area -12, shared_bathroom -25

business: near_business_district +20, desk_in_room +10,
          early_breakfast +8, airport_transfer +10,
          unstable_wifi -30

friends:  apartment +15, central_location +15,
          nightlife_nearby +8, multiple_beds +12,
          strict_quiet_policy -8

solo:     boutique +10, social_common_areas +10,
          safety +8, local_neighborhood +8
```

---

## Strategy Tradeoffs Object

Backend computes deltas. LLM narrates them. Never the reverse.

```json
{
  "strategy": "economy",
  "price_eur": 1840,
  "travel_hours": 19,
  "transfers": 4,
  "comfort_score": 0.55,
  "tradeoffs": {
    "saves_vs_comfort_eur": 420,
    "adds_travel_hours": 6,
    "extra_transfers": 1,
    "comfort_delta": -0.35
  }
}
```

---

## Preference Engine (Future)

User choices accumulate into weighted profile. Weights decay over time to avoid drift.

```json
{
  "user_preferences": {
    "hotel": { "comfort_weight": 0.8, "price_weight": 0.6, "location_weight": 0.9 },
    "transport": { "direct_route_weight": 0.9, "avoid_night_transfers": 0.8 },
    "activities": { "nature_weight": 0.7, "local_food_weight": 0.9 }
  },
  "preference_decay": "6_months"
}
```

Flow: LLM discovers preference → code encodes as weight → backend uses weight in ranking.

---

## Plan B (Disruption Handling)

Requires `TripSegment` dependency graph (not yet built).
When segment N is delayed: code evaluates which downstream segments are still within tolerance,
finds alternatives via API, computes budget delta.
LLM explains the situation and presents options.
User decides.

---

## Key Rules for Development

1. LLM never calculates prices, distances, or availability — always calls backend/API
2. Trip State lives in DB, not in conversation history
3. Tradeoffs are computed, then narrated — never narrated from imagination
4. Preference profile is static per trip type by default; personalizes over time via Preference Engine
5. Safety-critical data (visas, documents) comes from verified sources with `last_checked` timestamp
6. On any disruption: system finds options first, LLM explains second, user confirms third
