"""
Sanity tests for the destinations DB. Run before commits to catch regressions
when adding new entries (manually or via build_destinations.py).

These check structure, not editorial accuracy — those are spot-checked by
humans during/after a build run.
"""
from __future__ import annotations

from collections import Counter

import pytest

from app.data.destination_schema import Destination
from app.data.destinations import DESTINATIONS


# ─── Coverage / volume ─────────────────────────────────────────────────────

def test_db_loaded():
    """At least 100 entries — a healthy seed run produces ~300."""
    assert len(DESTINATIONS) >= 100, (
        f"Expected ≥100 destinations, got {len(DESTINATIONS)}. Run "
        "`uv run python scripts/build_destinations.py` to (re)build the DB."
    )


def test_all_continents_covered():
    """Every continent should have at least 5 entries."""
    counts = Counter(d.continent for d in DESTINATIONS.all())
    expected_continents = {
        "Europe", "Asia", "Africa", "North America",
        "South America", "Oceania", "Middle East",
    }
    missing = expected_continents - set(counts)
    assert not missing, f"Missing continents: {missing}"
    thin = {c for c, n in counts.items() if n < 5}
    assert not thin, f"Continents with <5 entries: {thin} ({counts})"


# ─── Schema integrity ──────────────────────────────────────────────────────

def test_all_entries_validate():
    """Each in-memory entry must round-trip through Pydantic."""
    bad = []
    for d in DESTINATIONS.all():
        try:
            Destination(**d.model_dump(mode="json"))
        except Exception as e:
            bad.append((d.name, str(e)[:120]))
    assert not bad, f"Schema-invalid entries: {bad[:5]}"


def test_unique_names():
    """No duplicate canonical names (case-insensitive)."""
    seen: dict[str, str] = {}
    dups = []
    for d in DESTINATIONS.all():
        key = d.name.lower()
        if key in seen:
            dups.append((seen[key], d.name))
        seen[key] = d.name
    assert not dups, f"Duplicate names: {dups}"


# ─── Geo sanity ────────────────────────────────────────────────────────────

def test_coords_in_range():
    bad = [d.name for d in DESTINATIONS.all()
           if not (-90 <= d.lat <= 90 and -180 <= d.lng <= 180)]
    assert not bad, f"Out-of-range coords: {bad}"


def test_continent_coords_match():
    """Spot-check: lat range matches the named continent (very rough)."""
    # Allow generous bands — just catching catastrophic mistakes
    bands = {
        "Oceania": (-50, 5),
        "South America": (-60, 15),
        "Africa": (-40, 38),
        # Cyprus + Macaronesian islands (Madeira/Canaries) are politically
        # Europe but geographically near 28-35° N — accept those.
        "Europe": (27, 75),
        "Middle East": (10, 45),
    }
    failures = []
    for d in DESTINATIONS.all():
        band = bands.get(d.continent)
        if band and not (band[0] <= d.lat <= band[1]):
            failures.append((d.name, d.continent, d.lat))
    # Allow a small number of off-band entries (territories, etc.)
    assert len(failures) <= 3, f"Continent/lat mismatches: {failures[:5]}"


# ─── Lookup / aliases ──────────────────────────────────────────────────────

def test_lookup_canonical():
    d = DESTINATIONS.get("Bali")
    assert d is not None and d.name == "Bali"


def test_lookup_alias():
    """Russian alias should resolve when present."""
    d = DESTINATIONS.get("Бали")
    assert d is not None and d.name == "Bali"


def test_lookup_case_insensitive():
    assert DESTINATIONS.get("split") is not None
    assert DESTINATIONS.get("SPLIT") is not None


def test_lookup_missing():
    assert DESTINATIONS.get("NotARealCity12345") is None


# ─── Filter API ────────────────────────────────────────────────────────────

def test_filter_by_vibe():
    beaches = DESTINATIONS.find(vibes=["beach"])
    assert len(beaches) >= 20, f"Expected many beach destinations, got {len(beaches)}"
    for d in beaches:
        assert "beach" in d.vibes


def test_filter_by_tier():
    cheap = DESTINATIONS.find(max_tier=2)
    pricey = DESTINATIONS.find(min_tier=4)
    assert all(d.tier <= 2 for d in cheap)
    assert all(d.tier >= 4 for d in pricey)


def test_filter_by_country():
    italy = DESTINATIONS.find(country="Italy")
    assert len(italy) >= 5
    assert all(d.country == "Italy" for d in italy)


def test_filter_kid_friendly():
    family_safe = DESTINATIONS.find(kid_friendly_min=4)
    for d in family_safe:
        assert d.kid_friendly >= 4


# ─── Self-consistency ─────────────────────────────────────────────────────

def test_nearby_cities_use_canonical_names():
    """Each `nearby[].name` should be either in DB or look like a real city
    name (capitalised, ≥3 chars). We don't enforce in-DB because some
    nearby cities are useful but not in the curated set."""
    bad = []
    for d in DESTINATIONS.all():
        for nb in d.nearby:
            if not nb.name or len(nb.name) < 2 or not nb.name[0].isupper():
                bad.append((d.name, nb.name))
    assert not bad, f"Suspicious nearby names: {bad[:5]}"


def test_country_codes_are_iso():
    bad = [d.name for d in DESTINATIONS.all()
           if len(d.country_code) != 2 or not d.country_code.isalpha()
           or not d.country_code.isupper()]
    assert not bad, f"Bad country codes: {bad[:5]}"


def test_best_months_in_range():
    bad = []
    for d in DESTINATIONS.all():
        for m in d.best_months:
            if not 1 <= m <= 12:
                bad.append((d.name, m))
    assert not bad, f"Bad months: {bad[:5]}"


def test_at_least_one_vibe():
    bad = [d.name for d in DESTINATIONS.all() if not d.vibes]
    assert not bad, f"No-vibe entries: {bad[:5]}"


# ─── Suitability scales ────────────────────────────────────────────────────

def test_kid_party_scales():
    for d in DESTINATIONS.all():
        assert 1 <= d.kid_friendly <= 5, f"{d.name}: kid_friendly out of range"
        assert 1 <= d.party_friendly <= 5, f"{d.name}: party_friendly out of range"
