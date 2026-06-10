"""
Voice API endpoints:
  POST /voice/session/{trip_id}/token  — ephemeral token for client-side auth
  WS   /voice/ws/{trip_id}             — WebSocket proxy to Grok Voice Agent
"""
import json
import logging
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlalchemy import select

from app.config import settings
from app.database import get_db
from app.models import Trip
from app.schemas.trip import TripStatePatch
from app.services.trip_engine import TripEngine
from app.services.voice_session import VoiceSession

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/voice", tags=["voice"])


# ── Ephemeral token ────────────────────────────────────────────────────────────

class TokenResponse(BaseModel):
    client_secret: str
    expires_at: int


@router.post("/session/{trip_id}/token", response_model=TokenResponse)
async def create_ephemeral_token(trip_id: str):
    """
    Generate a short-lived token for the client to connect directly to Grok.
    The client uses this token instead of exposing the real API key.
    """
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            settings.xai_ephemeral_token_url,
            headers={"Authorization": f"Bearer {settings.xai_api_key}"},
            json={"model": settings.xai_voice_model, "trip_id": trip_id},
            timeout=10.0,
        )
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail="Failed to create ephemeral token")
    data = resp.json()
    return TokenResponse(
        client_secret=data.get("client_secret", {}).get("value", ""),
        expires_at=data.get("expires_at", 0),
    )


# ── Tool executor (called by VoiceSession when Grok fires a tool call) ─────────

async def execute_tool(
    tool_name: str,
    args: dict[str, Any],
    trip_id: str,
    db: AsyncSession,
) -> Any:
    """
    Dispatch Grok tool calls to Trip Engine / DB operations.
    This is the boundary where AI tool calls become real backend actions.
    """
    result = await db.execute(
        select(Trip)
        .options(selectinload(Trip.points), selectinload(Trip.segments), selectinload(Trip.strategies))
        .where(Trip.id == trip_id)
    )
    trip = result.scalar_one_or_none()
    if not trip:
        return {"error": "Trip not found"}

    engine = TripEngine()

    if tool_name == "update_trip_context":
        patch = TripStatePatch(**{k: v for k, v in args.items() if hasattr(TripStatePatch, k)})
        _apply_patch(trip, patch)
        await db.commit()
        return {"status": "updated", "fields": list(args.keys())}

    elif tool_name == "get_missing_fields":
        state = TripEngine.to_trip_state(trip)
        ctx = state.context
        required = ["destination_country", "duration_days", "travelers", "budget_amount"]
        missing = [f for f in required if not ctx.get(f)]
        return {"missing_fields": missing, "ready": len(missing) == 0}

    elif tool_name == "generate_strategies":
        strategies = await engine.generate_strategies(trip)
        return {
            "strategies": [
                {
                    "id": s["id"],
                    "label": s["label"],
                    "description": s["description"],
                    "total_price_eur": s["total_price"],
                    "travel_time_hours": s["travel_time_hours"],
                    "transfers": s["transfers"],
                }
                for s in strategies
            ]
        }

    elif tool_name == "get_today_plan":
        return await engine.get_today(trip)

    elif tool_name == "get_nearby_restaurants":
        city = trip.destination_city or "Rome"
        return {
            "city": city,
            "restaurants": [
                {"name": "Da Enzo al 29", "cuisine": "Roman", "price": "€€", "distance_m": 400},
                {"name": "Flavio al Velavevodetto", "cuisine": "Roman", "price": "€€", "distance_m": 650},
                {"name": "Roscioli", "cuisine": "Italian deli", "price": "€€€", "distance_m": 800},
            ],
        }

    elif tool_name == "get_transport_options":
        dest = args.get("destination", "")
        return {
            "destination": dest,
            "options": [
                {"mode": "metro", "duration_min": 20, "price_eur": 1.5},
                {"mode": "taxi", "duration_min": 12, "price_eur": 14},
                {"mode": "walk", "duration_min": 35, "price_eur": 0},
            ],
        }

    elif tool_name == "get_alerts":
        return {"alerts": []}

    return {"error": f"Unknown tool: {tool_name}"}


def _apply_patch(trip: Trip, patch: TripStatePatch) -> None:
    import json as _json
    for field, value in patch.model_dump(exclude_none=True).items():
        if field in ("must_haves", "avoid") and value is not None:
            setattr(trip, field, _json.dumps(value, ensure_ascii=False))
        else:
            setattr(trip, field, value)


# ── WebSocket proxy ────────────────────────────────────────────────────────────

@router.websocket("/ws/{trip_id}")
async def voice_websocket(
    websocket: WebSocket,
    trip_id: str,
    screen: str = Query(default="voice"),
    db: AsyncSession = Depends(get_db),
):
    """
    Main voice WebSocket.
    Client connects here; session proxies to Grok and handles tool calls.
    """
    await websocket.accept()

    # Load travel_style from trip so Grok gets kind-specific instructions
    trip_result = await db.execute(select(Trip).where(Trip.id == trip_id))
    trip_obj = trip_result.scalar_one_or_none()
    travel_style = (trip_obj.travel_style or "solo") if trip_obj else "solo"

    async def tool_executor(tool_name: str, args: dict, tid: str) -> Any:
        return await execute_tool(tool_name, args, tid, db)

    session = VoiceSession(
        trip_id=trip_id,
        screen=screen,
        tool_executor=tool_executor,
        travel_style=travel_style,
    )

    try:
        await session.run(websocket)
    except WebSocketDisconnect:
        logger.info("Client disconnected from voice session trip=%s", trip_id)
    except Exception as e:
        logger.error("Voice WS error trip=%s: %s", trip_id, e)
        try:
            await websocket.close(code=1011)
        except Exception:
            pass
