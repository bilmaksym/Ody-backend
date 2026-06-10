"""
VoiceSession — proxies audio between the iPhone client and Grok Voice Agent API.

Architecture:
  iPhone WebSocket ←→ VoiceSession (backend) ←→ Grok wss://api.x.ai/v1/realtime

The session:
  1. Opens a WebSocket to Grok with the trip's tool set.
  2. Forwards audio frames from the client to Grok.
  3. Intercepts tool_call events from Grok, executes them against Trip Engine / DB.
  4. Returns tool results to Grok so it can continue reasoning.
  5. Streams audio responses back to the client.
"""
import asyncio
import json
import logging
from typing import Any, Callable, Coroutine

import websockets
from websockets.asyncio.client import ClientConnection

from app.config import settings
from app.tools.trip_tools import get_tools_for_screen

logger = logging.getLogger(__name__)

# Base instructions per screen (extended with travel_style context at runtime)
_BASE_VOICE = {
    "voice": (
        "You are ODY, a friendly travel planning assistant. "
        "Listen carefully to the user's travel plans. "
        "Extract destination, dates, budget, and travelers. "
        "Ask ONE clarifying question at a time if something is missing. "
        "When you have enough information, tell the user you're ready to build strategies. "
        "Speak naturally in the same language the user uses (Russian or Ukrainian)."
    ),
    "clarifying": (
        "You are ODY. Continue gathering trip details. "
        "Ask about must-haves, things to avoid, and travel preferences. "
        "Keep responses short and conversational."
    ),
    "companion": (
        "You are ODY, the user's travel companion. "
        "You know their itinerary and can help with real-time decisions. "
        "Answer questions about today's plan, nearby places, and transport. "
        "Be concise — the user is on the go."
    ),
    "departure": (
        "You are ODY helping the user prepare for departure. "
        "Help with checklist items, documents, and logistics. "
        "Keep answers short and actionable."
    ),
}

# Kind-specific voice addendums
_STYLE_VOICE: dict[str, dict[str, str]] = {
    "family": {
        "voice": (
            " This is a FAMILY vacation. "
            "Ask about the children's ages — it affects everything: hotel choice, pace, activities. "
            "Suggest family-friendly options: beach resorts, apartments over hotel rooms, "
            "restaurants with children's menus. Avoid rushing — families need slower pace."
        ),
        "clarifying": (
            " Family trip context: ask about kids' ages if not known, "
            "preferred pace (relaxed/active), must-have amenities (pool, beach, playground). "
            "Flag anything child-unfriendly proactively."
        ),
        "companion": (
            " Family trip in progress. Note kid-friendly restaurants, rest stops, "
            "and nearby playgrounds when answering. Keep safety in mind."
        ),
        "departure": (
            " Family departure checklist: kids' documents, snacks, entertainment for travel, "
            "car seats if needed, medical kit. Be thorough."
        ),
    },
    "business": {
        "voice": (
            " This is a BUSINESS TRIP. "
            "Ask what the meeting format is: negotiations, conference, training, or client visit. "
            "Prioritize: central location, quiet hotels, proximity to business district. "
            "The traveler likely needs reliable Wi-Fi, early breakfast, and fast check-in."
        ),
        "clarifying": (
            " Business context: ask about meeting locations, required check-in/out times, "
            "company policy on hotel class. Note any visa or document requirements."
        ),
        "companion": (
            " Business trip companion. Help with: directions to meeting venues, "
            "nearby business lunch spots, taxi/metro to airport. Be efficient and brief."
        ),
        "departure": (
            " Business departure: confirm meeting documents, business cards, laptop/charger, "
            "company credit card, hotel invoice for expense report."
        ),
    },
    "friends": {
        "voice": (
            " This is a GROUP TRIP with friends. "
            "Ask about group size if not confirmed — it drives pricing significantly. "
            "Think: apartments over hotels for groups, group activities like wine tours or boat trips, "
            "balance between sightseeing and downtime. Nightlife options may be relevant."
        ),
        "clarifying": (
            " Friends group context: ask about group vibe (party/culture/relax), "
            "any dietary restrictions across the group, preferred accommodation style."
        ),
        "companion": (
            " Group travel companion. Suggest places good for groups: "
            "restaurants that take large bookings, group tour options, shared transport."
        ),
        "departure": (
            " Group departure: coordinate who has shared bookings/tickets, "
            "remind about group check-in slots, luggage plan."
        ),
    },
    "solo": {
        "voice": (
            " This is a SOLO trip. "
            "Ask what drives this trip: relaxation, exploration, culture, or adventure? "
            "Suggest: boutique hotels, hostels with social areas, local experiences over tourist traps. "
            "Solo traveler has total flexibility — lean into that."
        ),
        "clarifying": (
            " Solo trip: ask about comfort level (hostel vs private room), "
            "interests (food/art/nature/nightlife), openness to meeting other travelers."
        ),
        "companion": (
            " Solo traveler on the go. Suggest: safe neighborhoods, solo-friendly restaurants "
            "(bar seating, good for one), walking routes. Be a knowledgeable local friend."
        ),
        "departure": (
            " Solo departure: double-check passport, travel insurance, "
            "emergency contacts set, offline maps downloaded."
        ),
    },
}


def build_voice_instructions(screen: str, travel_style: str) -> str:
    base = _BASE_VOICE.get(screen, _BASE_VOICE["voice"])
    addendum = _STYLE_VOICE.get(travel_style, {}).get(screen, "")
    return base + addendum


class VoiceSession:
    """
    Manages a single voice session between one client and Grok.
    Instantiated per WebSocket connection.
    """

    def __init__(
        self,
        trip_id: str,
        screen: str,
        tool_executor: Callable[[str, dict, str], Coroutine[Any, Any, Any]],
        travel_style: str = "solo",
    ):
        self.trip_id = trip_id
        self.screen = screen
        self.travel_style = travel_style
        self._tool_executor = tool_executor
        self._grok_ws: ClientConnection | None = None

    async def run(
        self,
        client_ws,  # FastAPI WebSocket
    ) -> None:
        grok_url = f"{settings.xai_realtime_url}?model={settings.xai_voice_model}"
        headers = {"Authorization": f"Bearer {settings.xai_api_key}"}

        try:
            async with websockets.connect(grok_url, additional_headers=headers) as grok_ws:
                self._grok_ws = grok_ws
                await self._configure_session(grok_ws)

                await asyncio.gather(
                    self._client_to_grok(client_ws, grok_ws),
                    self._grok_to_client(client_ws, grok_ws),
                )
        except websockets.exceptions.ConnectionClosed:
            logger.info("Grok connection closed for trip %s", self.trip_id)
        except Exception as e:
            logger.error("VoiceSession error for trip %s: %s", self.trip_id, e)
            try:
                await client_ws.send_json({"type": "error", "message": str(e)})
            except Exception:
                pass

    async def _configure_session(self, grok_ws: ClientConnection) -> None:
        """Send session.update to configure Grok with tools and instructions."""
        instructions = build_voice_instructions(self.screen, self.travel_style)
        tools = get_tools_for_screen(self.screen)

        config = {
            "type": "session.update",
            "session": {
                "instructions": instructions,
                "tools": tools,
                "tool_choice": "auto",
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "voice": "alloy",
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.5,
                    "silence_duration_ms": 700,
                },
            },
        }
        await grok_ws.send(json.dumps(config))

    async def _client_to_grok(self, client_ws, grok_ws: ClientConnection) -> None:
        """Forward messages from iPhone client → Grok."""
        async for message in client_ws.iter_text():
            try:
                event = json.loads(message)
                # Intercept trip_id injection so client doesn't need to track it
                if event.get("type") == "input_audio_buffer.append":
                    await grok_ws.send(message)
                elif event.get("type") in (
                    "input_audio_buffer.commit",
                    "response.create",
                    "conversation.item.create",
                ):
                    await grok_ws.send(message)
                # Silently drop unknown event types from client
            except json.JSONDecodeError:
                pass

    async def _grok_to_client(self, client_ws, grok_ws: ClientConnection) -> None:
        """Forward messages Grok → client, intercepting tool calls."""
        async for raw in grok_ws:
            try:
                event = json.loads(raw)
                event_type = event.get("type", "")

                if event_type == "response.function_call_arguments.done":
                    # Grok wants to call a tool — execute it and return result
                    asyncio.create_task(
                        self._handle_tool_call(grok_ws, client_ws, event)
                    )
                else:
                    # Forward everything else (audio, transcripts, etc.) to client
                    await client_ws.send_text(raw)

            except json.JSONDecodeError:
                await client_ws.send_text(raw)

    async def _handle_tool_call(
        self, grok_ws: ClientConnection, client_ws, event: dict
    ) -> None:
        """Execute a tool call and send the result back to Grok."""
        call_id = event.get("call_id", "")
        tool_name = event.get("name", "")
        try:
            args = json.loads(event.get("arguments", "{}"))
        except json.JSONDecodeError:
            args = {}

        logger.info("Tool call: %s(%s) for trip %s", tool_name, args, self.trip_id)

        # Notify client that a tool is being executed
        await client_ws.send_json({
            "type": "tool_call",
            "tool": tool_name,
            "args": args,
        })

        try:
            result = await self._tool_executor(tool_name, args, self.trip_id)
        except Exception as e:
            result = {"error": str(e)}

        # Return result to Grok
        tool_result_event = {
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": json.dumps(result, ensure_ascii=False),
            },
        }
        await grok_ws.send(json.dumps(tool_result_event))

        # Tell Grok to continue responding
        await grok_ws.send(json.dumps({"type": "response.create"}))
