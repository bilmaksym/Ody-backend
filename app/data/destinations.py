"""
DestinationsDB — singleton lookup over destinations.json.

Loaded once on import. All consumers go through this module instead of
poking at the JSON directly:

    from app.data.destinations import DESTINATIONS

    DESTINATIONS.get("Split")                       # canonical or alias-aware
    DESTINATIONS.coords("Bol")                      # (lat, lng) | None
    DESTINATIONS.find(vibes=["beach"], max_tier=3, kid_friendly_min=4)

Self-extending: when a planner proposes a city not in the DB, callers can
use `DESTINATIONS.upsert(dest)` to add it. Persistence is opt-in via
`DESTINATIONS.save()` so the in-memory cache can grow without committing
every speculative entry.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import date
from pathlib import Path
from typing import Iterable, Optional

from pydantic import ValidationError

from app.data.destination_schema import Destination, Vibe

logger = logging.getLogger(__name__)

# JSON file lives next to this module so the package ships with its data.
_DATA_FILE = Path(__file__).parent / "destinations.json"


class DestinationsDB:
    """In-memory store + index over destinations.json. Thread-safe."""

    def __init__(self, path: Path = _DATA_FILE):
        self._path = path
        self._lock = threading.RLock()
        self._by_name: dict[str, Destination] = {}      # canonical name → dest
        self._by_alias: dict[str, str] = {}             # lowercased alias → canonical name
        self._load()

    # ─── Loading / saving ────────────────────────────────────────────────

    def _load(self) -> None:
        if not self._path.exists():
            logger.warning("Destinations DB file not found at %s — starting empty", self._path)
            return
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"{self._path} must be a JSON array of destinations")
        loaded, errors = 0, 0
        with self._lock:
            for entry in raw:
                try:
                    dest = Destination(**entry)
                except ValidationError as e:
                    errors += 1
                    logger.warning("Bad destination entry %r: %s", entry.get("name"), e)
                    continue
                self._index(dest)
                loaded += 1
        logger.info("DestinationsDB: loaded %d entries (%d errors)", loaded, errors)

    def save(self) -> None:
        """Write current state back to JSON. Atomic: temp + rename."""
        with self._lock:
            entries = sorted(
                (d.model_dump(mode="json") for d in self._by_name.values()),
                key=lambda d: (d["continent"], d["country"], d["name"]),
            )
            tmp = self._path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self._path)
        logger.info("DestinationsDB: saved %d entries to %s", len(entries), self._path)

    def _index(self, dest: Destination) -> None:
        canonical = dest.name
        self._by_name[canonical] = dest
        self._by_alias[canonical.lower()] = canonical
        for alias in dest.aliases:
            self._by_alias[alias.lower()] = canonical

    # ─── Read API ────────────────────────────────────────────────────────

    def get(self, name: str) -> Optional[Destination]:
        """Lookup by canonical name OR alias (case-insensitive)."""
        if not name:
            return None
        with self._lock:
            canonical = self._by_alias.get(name.strip().lower())
            return self._by_name.get(canonical) if canonical else None

    def coords(self, name: str) -> Optional[tuple[float, float]]:
        d = self.get(name)
        return (d.lat, d.lng) if d else None

    def all(self) -> list[Destination]:
        with self._lock:
            return list(self._by_name.values())

    def __contains__(self, name: str) -> bool:
        return self.get(name) is not None

    def __len__(self) -> int:
        return len(self._by_name)

    # ─── Filter / query ──────────────────────────────────────────────────

    def find(
        self,
        *,
        vibes: Optional[Iterable[Vibe]] = None,
        max_tier: Optional[int] = None,
        min_tier: Optional[int] = None,
        kid_friendly_min: Optional[int] = None,
        party_friendly_min: Optional[int] = None,
        country: Optional[str] = None,
        continent: Optional[str] = None,
        month: Optional[int] = None,
        exclude: Optional[Iterable[str]] = None,
        require_airport: Optional[bool] = None,
        limit: Optional[int] = None,
    ) -> list[Destination]:
        """
        Filter destinations by typical planner constraints. None = no filter.
        Returns matches in priority-aware order: tier ascending (cheaper first
        when filtered by max_tier) then kid_friendly desc when family-relevant.
        """
        excluded = {e.lower() for e in (exclude or [])}
        wanted_vibes = set(vibes) if vibes else None

        out: list[Destination] = []
        with self._lock:
            for d in self._by_name.values():
                if d.name.lower() in excluded:
                    continue
                if country and d.country.lower() != country.lower():
                    continue
                if continent and d.continent != continent:
                    continue
                if max_tier is not None and d.tier > max_tier:
                    continue
                if min_tier is not None and d.tier < min_tier:
                    continue
                if kid_friendly_min is not None and d.kid_friendly < kid_friendly_min:
                    continue
                if party_friendly_min is not None and d.party_friendly < party_friendly_min:
                    continue
                if require_airport is not None and d.has_airport != require_airport:
                    continue
                if month is not None and month not in d.best_months:
                    continue
                if wanted_vibes and not (set(d.vibes) & wanted_vibes):
                    continue
                out.append(d)

        out.sort(key=lambda d: (d.tier, -d.kid_friendly, d.name))
        return out[:limit] if limit else out

    # ─── Write / extend ──────────────────────────────────────────────────

    def upsert(self, dest: Destination, *, persist: bool = False) -> None:
        """Add or replace a destination. `persist=True` writes JSON immediately."""
        with self._lock:
            old = self._by_name.get(dest.name)
            if old:
                # Drop old aliases first
                for alias in [old.name, *old.aliases]:
                    self._by_alias.pop(alias.lower(), None)
            self._index(dest)
        if persist:
            self.save()


# Module-level singleton — import this everywhere.
DESTINATIONS = DestinationsDB()


# ─── Convenience for the migration period ───────────────────────────────
# trip_engine.py imports CITY_COORDS for haversine. Keep a compatibility
# shim that proxies into the DB so existing code keeps working until we
# explicitly route it through DESTINATIONS.coords().

def coords_or_none(name: str) -> tuple[Optional[float], Optional[float]]:
    c = DESTINATIONS.coords(name)
    return c if c else (None, None)
