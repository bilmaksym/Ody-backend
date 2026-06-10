"""
Tool definitions registered with Grok Voice Agent.
Each tool corresponds to a backend operation Grok can call mid-conversation.

Planning tools: extract context, ask questions, trigger strategy generation.
Companion tools: today's plan, nearby places, alerts.
"""
from typing import Any

# ── Tool schemas (OpenAI Realtime / Grok compatible format) ────────────────────

PLANNING_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "update_trip_context",
        "description": (
            "Update the trip with information extracted from the user's voice message. "
            "Call this whenever you learn a new fact about the trip."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "destination_country": {"type": "string", "description": "Country the user wants to visit"},
                "destination_city": {"type": "string", "description": "Specific city if mentioned"},
                "origin_city": {"type": "string", "description": "User's departure city"},
                "date_start": {"type": "string", "description": "Departure date YYYY-MM-DD"},
                "date_end": {"type": "string", "description": "Return date YYYY-MM-DD"},
                "duration_days": {"type": "integer", "description": "Trip duration in days"},
                "flexibility_days": {"type": "integer", "description": "Date flexibility in days"},
                "travelers": {"type": "integer", "description": "Number of travelers"},
                "budget_amount": {"type": "number", "description": "Total budget"},
                "budget_currency": {"type": "string", "description": "Currency (default EUR)"},
                "travel_style": {
                    "type": "string",
                    "enum": ["economy", "balanced", "comfort"],
                    "description": "Travel style preference",
                },
                "must_haves": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Things the user definitely wants (sea, architecture, etc.)",
                },
                "avoid": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Things the user wants to avoid",
                },
            },
        },
    },
    {
        "type": "function",
        "name": "get_missing_fields",
        "description": "Check which required fields are still missing to generate trip strategies.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "generate_strategies",
        "description": (
            "Trigger generation of 3 trip strategies (economy, express, comfort). "
            "Call this when you have: destination, duration, travelers, and budget."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
]

COMPANION_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "get_today_plan",
        "description": "Get today's plan for the trip — schedule, activities, meals.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "get_nearby_restaurants",
        "description": "Get restaurant recommendations near the current location.",
        "parameters": {
            "type": "object",
            "properties": {
                "cuisine": {"type": "string", "description": "Preferred cuisine type"},
                "budget": {"type": "string", "enum": ["cheap", "medium", "upscale"]},
            },
        },
    },
    {
        "type": "function",
        "name": "get_transport_options",
        "description": "Get transport options to reach a destination from current location.",
        "parameters": {
            "type": "object",
            "properties": {
                "destination": {"type": "string", "description": "Where the user wants to go"},
            },
            "required": ["destination"],
        },
    },
    {
        "type": "function",
        "name": "get_alerts",
        "description": "Get active alerts for the trip — flight delays, weather, closures.",
        "parameters": {"type": "object", "properties": {}},
    },
]


def get_tools_for_screen(screen: str) -> list[dict[str, Any]]:
    """Return the appropriate tool set based on which screen is active."""
    if screen in ("companion", "departure"):
        return COMPANION_TOOLS
    return PLANNING_TOOLS
