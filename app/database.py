from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import settings

engine = create_async_engine(settings.database_url, echo=settings.app_env == "development")
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


async def get_db() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        yield session


# Lightweight runtime migrations for SQLite: create_all() creates new tables but
# does not alter existing ones, so additive columns must be added manually.
# Each entry is (table_name, column_name, sql_type). Idempotent: skips if column already exists.
_ADDITIVE_MIGRATIONS: list[tuple[str, str, str]] = [
    ("trips", "kids_ages", "TEXT"),
    ("trips", "meeting_purpose", "TEXT"),
    ("trips", "trip_driver", "TEXT"),
    ("trips", "group_vibe", "TEXT"),
    ("trips", "vibe", "TEXT"),
    ("trips", "comfort_level", "TEXT"),
    ("trips", "country_count", "TEXT"),
]


async def _apply_additive_migrations(conn) -> None:
    for table, column, sql_type in _ADDITIVE_MIGRATIONS:
        info = await conn.execute(text(f"PRAGMA table_info({table})"))
        existing = {row[1] for row in info.fetchall()}
        if column not in existing:
            await conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}"))


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await _apply_additive_migrations(conn)
