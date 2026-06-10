import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import init_db
from app.api.trips import router as trips_router
from app.api.voice import router as voice_router
from app.services.ai_orchestrator import AIOrchestrator

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ODY Backend",
    description="Travel Operating System — Trip State, AI Orchestrator, Voice Agent",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(trips_router)
app.include_router(voice_router)


@app.on_event("startup")
async def startup():
    await init_db()
    # No LLM warmup needed — we talk to Grok over raw httpx, which has no
    # cold-start tax (vs the ~28K-token Claude Code SDK preload that the
    # previous orchestrator paid on every fresh subprocess).


@app.on_event("shutdown")
async def shutdown():
    await AIOrchestrator.shutdown()


@app.get("/health")
async def health():
    return {"status": "ok", "env": settings.app_env}
