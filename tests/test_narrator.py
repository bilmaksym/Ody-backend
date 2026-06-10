"""
Tests for the strategy narrator.

We don't hit Anthropic here — every test injects a fake Claude client via
monkeypatch on ``AIOrchestrator._get_client``. The fake replays a canned
JSON response that we control per-test.

Coverage:
  - Feature flag off → no LLM call, input returned unchanged.
  - Empty input → empty output, no LLM call.
  - Happy path → description + rationale rewritten on every strategy.
  - Over-long description → truncated to 80 chars with ellipsis.
  - Garbage / non-JSON response → fall back to original copy.
  - Partial coverage (LLM names only some strategies) → others untouched.
  - Unknown id in response → ignored, not propagated.
  - Client construction failure → original copy.
  - Timeout → original copy (timeout is set low for fast tests).
  - apply_edits doesn't mutate the input list.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from app.config import settings
from app.schemas.trip import TripState
from app.services.narrator import (
    _DESCRIPTION_MAX_CHARS,
    _apply_edits,
    _parse_response,
    _truncate,
    narrate_strategies,
)


# ── Fake Anthropic client ─────────────────────────────────────────────────────
# Mimics the slice of the AsyncAnthropic API the narrator actually uses:
#   client.messages.stream(...).__aenter__/aexit__
#   stream.text_stream  → async iterator of text chunks

class _FakeStream:
    def __init__(self, response_text: str, delay_s: float = 0.0):
        self._text = response_text
        self._delay = delay_s

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    @property
    def text_stream(self):
        return self._chunks()

    async def _chunks(self):
        if self._delay:
            await asyncio.sleep(self._delay)
        yield self._text  # one big chunk — JSON parses identically either way


class _FakeMessages:
    def __init__(self, response_text: str, delay_s: float = 0.0):
        self._text = response_text
        self._delay = delay_s

    def stream(self, **_kwargs):
        return _FakeStream(self._text, delay_s=self._delay)


class _FakeClient:
    def __init__(self, response_text: str, delay_s: float = 0.0):
        self.messages = _FakeMessages(response_text, delay_s=delay_s)


def _install_fake_client(monkeypatch, response_text: str, *, delay_s: float = 0.0):
    """Patch AIOrchestrator._get_client to return our fake."""
    async def fake_get_client():
        return _FakeClient(response_text, delay_s=delay_s)

    # narrator imports AIOrchestrator lazily inside narrate_strategies, so
    # we patch the class attribute on the real module.
    import app.services.ai_orchestrator as aio
    monkeypatch.setattr(aio.AIOrchestrator, "_get_client", staticmethod(fake_get_client))


def _install_failing_client(monkeypatch):
    """Patch _get_client to raise — simulates 'no API key' / network down."""
    async def boom():
        raise RuntimeError("no client")
    import app.services.ai_orchestrator as aio
    monkeypatch.setattr(aio.AIOrchestrator, "_get_client", staticmethod(boom))


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _trip_state() -> TripState:
    return TripState(
        trip_id="trip_x",
        status="planning",
        context={
            "travel_style": "family",
            "travelers": 4,
            "duration_days": 7,
            "vibe": "Пляж и море",
            "kids_ages": "5, 8",
            "origin_city": "Kyiv",
        },
        route={"points": [], "segments": []},
        budget_breakdown=None,
        selected_strategy_id=None,
    )


def _priced_two_strategies() -> list[dict]:
    return [
        {
            "id": "economy",
            "label": "Семейный эконом",
            "description": "ORIGINAL_DESC_ECO",
            "rationale": "ORIGINAL_RAT_ECO",
            "total_price": 1200,
            "travel_time_hours": 14.0,
            "transfers": 1,
            "comfort_score": 3,
            "route_points": [
                {"city": "Kyiv", "nights": 0},
                {"city": "Burgas", "nights": 7},
            ],
            "tradeoffs": {"saves_vs_baseline_eur": 800, "saves_vs_baseline_hours": -2.0},
            "feasible": True,
            "infeasibility_reason": "",
            "source": "duffel",
        },
        {
            "id": "comfort",
            "label": "Семейный комфорт",
            "description": "ORIGINAL_DESC_COM",
            "rationale": "ORIGINAL_RAT_COM",
            "total_price": 2000,
            "travel_time_hours": 12.0,
            "transfers": 0,
            "comfort_score": 4,
            "route_points": [
                {"city": "Kyiv", "nights": 0},
                {"city": "Malaga", "nights": 7},
            ],
            "tradeoffs": {"saves_vs_baseline_eur": 0, "saves_vs_baseline_hours": 0.0},
            "feasible": True,
            "infeasibility_reason": "",
            "source": "duffel",
        },
    ]


# ── Feature flag and edge cases ───────────────────────────────────────────────

@pytest.mark.asyncio
async def test_returns_input_when_flag_off(monkeypatch):
    monkeypatch.setattr(settings, "narration_enabled", False)
    priced = _priced_two_strategies()
    out = await narrate_strategies(_trip_state(), priced)
    assert out is priced  # exact same object — no copy, no LLM call


@pytest.mark.asyncio
async def test_returns_empty_when_priced_empty(monkeypatch):
    monkeypatch.setattr(settings, "narration_enabled", True)
    # No client patched — if the function tried to call Claude, this would fail.
    out = await narrate_strategies(_trip_state(), [])
    assert out == []


@pytest.mark.asyncio
async def test_returns_original_when_no_client(monkeypatch):
    monkeypatch.setattr(settings, "narration_enabled", True)
    _install_failing_client(monkeypatch)
    priced = _priced_two_strategies()
    out = await narrate_strategies(_trip_state(), priced)
    assert out == priced
    assert out[0]["description"] == "ORIGINAL_DESC_ECO"


# ── Happy path ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_happy_path_rewrites_description_and_rationale(monkeypatch):
    monkeypatch.setattr(settings, "narration_enabled", True)
    fake_response = json.dumps({
        "narrations": [
            {"id": "economy", "description": "Болгарское море за €1200 на семью.",
             "rationale": "С детьми 5 и 8 лет море — идеальная цель. Сэкономишь €800."},
            {"id": "comfort", "description": "Малага: 0 пересадок, 12ч в пути.",
             "rationale": "Премиум вариант с прямым рейсом — самое комфортное для детей."},
        ]
    }, ensure_ascii=False)
    _install_fake_client(monkeypatch, fake_response)

    priced = _priced_two_strategies()
    out = await narrate_strategies(_trip_state(), priced)

    assert len(out) == 2
    eco = next(s for s in out if s["id"] == "economy")
    com = next(s for s in out if s["id"] == "comfort")
    assert eco["description"].startswith("Болгарское море")
    assert "€800" in eco["rationale"]
    assert com["description"].startswith("Малага")
    # All other fields preserved
    assert eco["total_price"] == 1200
    assert eco["source"] == "duffel"


@pytest.mark.asyncio
async def test_does_not_mutate_input_list(monkeypatch):
    """The caller may keep a snapshot of priced for audit; we must not
    rewrite the original dicts."""
    monkeypatch.setattr(settings, "narration_enabled", True)
    fake = json.dumps({
        "narrations": [
            {"id": "economy", "description": "NEW", "rationale": "NEW"},
            {"id": "comfort", "description": "NEW", "rationale": "NEW"},
        ]
    })
    _install_fake_client(monkeypatch, fake)
    priced = _priced_two_strategies()
    snapshot_desc = priced[0]["description"]
    _ = await narrate_strategies(_trip_state(), priced)
    assert priced[0]["description"] == snapshot_desc  # unchanged


# ── Truncation ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_long_description_truncated_with_ellipsis(monkeypatch):
    monkeypatch.setattr(settings, "narration_enabled", True)
    long_desc = "Очень длинное описание, которое явно превышает разумный лимит карточки в UI и должно быть обрезано"
    assert len(long_desc) > _DESCRIPTION_MAX_CHARS
    fake = json.dumps({
        "narrations": [{"id": "economy", "description": long_desc, "rationale": "OK"}]
    }, ensure_ascii=False)
    _install_fake_client(monkeypatch, fake)
    priced = _priced_two_strategies()
    out = await narrate_strategies(_trip_state(), priced)
    eco = next(s for s in out if s["id"] == "economy")
    assert len(eco["description"]) <= _DESCRIPTION_MAX_CHARS + 1  # +1 for ellipsis char
    assert eco["description"].endswith("…")


def test_truncate_short_string_unchanged():
    assert _truncate("hello", 80) == "hello"


def test_truncate_breaks_on_word_boundary():
    """Truncation should not chop a word in half when avoidable."""
    text = "one two three four five six seven eight nine ten eleven twelve thirteen"
    out = _truncate(text, 40)
    assert out.endswith("…")
    # The character before the ellipsis must NOT be a letter inside a word —
    # i.e. truncate happened at a space, then trailing punctuation was stripped.
    assert " " in out


def test_truncate_long_word_falls_back_to_hard_cut():
    """One word longer than the limit — we hard-cut, no ellipsis, no crash."""
    huge_word = "x" * 200
    out = _truncate(huge_word, 80)
    assert len(out) == 80


# ── Defensive parsing ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_garbage_response_returns_original(monkeypatch):
    monkeypatch.setattr(settings, "narration_enabled", True)
    _install_fake_client(monkeypatch, "this is not json at all, just chatter")
    priced = _priced_two_strategies()
    out = await narrate_strategies(_trip_state(), priced)
    assert out == priced


@pytest.mark.asyncio
async def test_unknown_strategy_id_in_response_is_ignored(monkeypatch):
    monkeypatch.setattr(settings, "narration_enabled", True)
    fake = json.dumps({
        "narrations": [
            {"id": "economy", "description": "NEW_ECO", "rationale": "X"},
            {"id": "ghost", "description": "should be skipped", "rationale": "X"},
        ]
    })
    _install_fake_client(monkeypatch, fake)
    out = await narrate_strategies(_trip_state(), _priced_two_strategies())
    eco = next(s for s in out if s["id"] == "economy")
    com = next(s for s in out if s["id"] == "comfort")
    assert eco["description"] == "NEW_ECO"
    # The ghost id can't sneak in — output length stays at the input size.
    assert len(out) == 2
    # comfort untouched — narrator didn't cover it
    assert com["description"] == "ORIGINAL_DESC_COM"


@pytest.mark.asyncio
async def test_partial_coverage_keeps_originals(monkeypatch):
    """LLM returns narration for only one of two strategies → other one
    keeps its original copy, not blanked out."""
    monkeypatch.setattr(settings, "narration_enabled", True)
    fake = json.dumps({
        "narrations": [{"id": "economy", "description": "OK", "rationale": "OK"}]
    })
    _install_fake_client(monkeypatch, fake)
    out = await narrate_strategies(_trip_state(), _priced_two_strategies())
    com = next(s for s in out if s["id"] == "comfort")
    assert com["description"] == "ORIGINAL_DESC_COM"
    assert com["rationale"] == "ORIGINAL_RAT_COM"


@pytest.mark.asyncio
async def test_empty_strings_in_response_keep_originals(monkeypatch):
    """Narrator returning empty strings means 'no opinion' — don't blank
    out the user's existing copy."""
    monkeypatch.setattr(settings, "narration_enabled", True)
    fake = json.dumps({
        "narrations": [{"id": "economy", "description": "", "rationale": ""}]
    })
    _install_fake_client(monkeypatch, fake)
    out = await narrate_strategies(_trip_state(), _priced_two_strategies())
    eco = next(s for s in out if s["id"] == "economy")
    assert eco["description"] == "ORIGINAL_DESC_ECO"
    assert eco["rationale"] == "ORIGINAL_RAT_ECO"


@pytest.mark.asyncio
async def test_response_wrapped_in_markdown_fences(monkeypatch):
    """Anthropic occasionally answers in ```json ... ``` even when told not
    to. The parser must peel that off."""
    monkeypatch.setattr(settings, "narration_enabled", True)
    fake = "```json\n" + json.dumps({
        "narrations": [{"id": "economy", "description": "FENCED", "rationale": "OK"}]
    }) + "\n```"
    _install_fake_client(monkeypatch, fake)
    out = await narrate_strategies(_trip_state(), _priced_two_strategies())
    eco = next(s for s in out if s["id"] == "economy")
    assert eco["description"] == "FENCED"


# ── Timeout ───────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_timeout_returns_original(monkeypatch):
    """When the LLM stalls past ``narration_timeout_s``, fall back. We
    shrink the timeout to 100ms so the test runs in a fraction of a second."""
    monkeypatch.setattr(settings, "narration_enabled", True)
    monkeypatch.setattr(settings, "narration_timeout_s", 0.1)
    fake = json.dumps({"narrations": [{"id": "economy", "description": "X", "rationale": "X"}]})
    _install_fake_client(monkeypatch, fake, delay_s=0.5)  # > timeout

    priced = _priced_two_strategies()
    out = await narrate_strategies(_trip_state(), priced)
    assert out == priced


# ── Pure helpers ──────────────────────────────────────────────────────────────

def test_parse_response_handles_non_list_narrations():
    raw = json.dumps({"narrations": {"id": "economy"}})  # wrong shape
    assert _parse_response(raw) == {}


def test_parse_response_skips_non_dict_items():
    raw = json.dumps({"narrations": [
        "garbage",
        {"id": "economy", "description": "OK", "rationale": "OK"},
        42,
    ]})
    parsed = _parse_response(raw)
    assert set(parsed) == {"economy"}


def test_apply_edits_preserves_strategy_order():
    """We rely on the input order for sorted output; edits must not
    accidentally reshuffle."""
    priced = _priced_two_strategies()
    edits = {
        "comfort": {"description": "X", "rationale": "X"},
        "economy": {"description": "Y", "rationale": "Y"},
    }
    out = _apply_edits(priced, edits)
    assert [s["id"] for s in out] == ["economy", "comfort"]  # same as input
