"""
AI Orchestrator — discovery agent.

Job: understand what kind of trip the user wants (preferences + constraints) so
the next stage can propose destinations and strategies *based on that profile*.
Not a slot-fill bot — the LLM drives the conversation, decides what's most
important to ask next, and extracts whatever the user already revealed.

LLM split across the app:
  - Text discovery (this module): Claude Haiku 4.5 via the *plain* Anthropic
    Messages API. We deliberately avoid claude-agent-sdk because it preloads
    ~28K tokens of Claude Code base prompt per cold subprocess; the direct
    API has none of that baggage and runs in sub-second.
  - Voice agent: Grok via xAI realtime endpoint (see voice_session.py).

Schema (which fields each trip type needs) lives in
``app/services/discovery_schema.py``. Rule-based extraction from free text
lives in ``app/services/extractor.py``. This module is just the conductor —
it talks to Claude, falls back to rules when the API is slow/unreachable,
and emits the canonical OrchestratorResponse the API/UI consumes.
"""
import asyncio
import json
import logging
from typing import Any, AsyncIterator, Optional

from anthropic import APIError, APITimeoutError, AsyncAnthropic

from app.config import settings
from app.schemas.trip import (
    MissingField,
    NextQuestion,
    OrchestratorResponse,
    TripState,
    TripStatePatch,
)
from app.services.discovery_schema import (
    DEFAULT_TRAVEL_STYLE,
    field_def,
    field_status,
    get_profile,
    next_missing_field,
    progress_payload,
    required_fields_for,
    shaping_fields_for,
    value_for_field,
)
from app.services.extractor import extract_fields

logger = logging.getLogger(__name__)


# Required fields that — taken together — are enough to start drafting strategies
# even if some softer slots are still empty. When the rule-based extractor catches
# all of these from one user message, we skip the LLM round-trip entirely.
_HARD_CORE_FIELDS = ("destination_country", "duration_days", "budget_amount")


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT — discovery-first
# ─────────────────────────────────────────────────────────────────────────────

DISCOVERY_SYSTEM_PROMPT = """Ты — ODY, travel-discovery агент. Говоришь по-русски.

ЗАДАЧА: понять что человек хочет от поездки (preferences + constraints), чтобы потом предложить страну/маршрут под него. НЕ слот-машина — ведёшь короткий живой диалог.

ДВА ТИПА ПОЛЕЙ:
- REQUIRED (в SLOTS) — без них стратегии не построить. Сначала закрывай эти. После того как ВСЕ ✅ — intent=generate_strategies.
- SHAPING (в SHAPING) — улучшают качество, но не блокируют. Спрашивай если контекст естественно подсказывает (например пользователь сказал "летом" — date_start уже виден; или "вдвоём" — travelers ясно). Можно проигнорировать если очевидно из других полей (travelers для family обычно = взрослые + дети из kids_ages).

ПРИНЦИПЫ:
- Учитывай TRIP TYPE из брифа. Это первое что пользователь выбрал — НИКОГДА не путай типы. Семейные поездки ≠ командировки ≠ соло ≠ с друзьями.
- Спрашивай ТОЛЬКО о полях что отмечены как ❌. Поля с ✅ НЕ переспрашивай.
- Извлекай ВСЁ что человек сказал в ОДНОМ сообщении (например "хочу в Африку, 2 недели, 2000" — это три факта).
- Спрашивай по ОДНОМУ. Biggest gap из брифа — это default следующий вопрос. Но если контекст очевидно подсказывает другой логичный шаг (юзер сам начал говорить про даты — спроси про даты, а не про страны) — следуй контексту.
- Если destination_strategy="after_discovery" — страну НЕ спрашивай первой. Собери preferences, страну предложи сам на последнем шаге.
- Если destination_strategy="user_first" (business) — спросить страну/город нормально и часто это первое.
- Континенты ("Африка", "Европа", "Азия") — НЕ страны. Не заполняй destination_country, спроси конкретику. Континент клади в must_haves.

ФОРМАТ ОТВЕТА — строго:
PART 1: ОДНА короткая фраза по-русски (≤90 символов). Только тёплая реакция на услышанное в ТОНЕ типа поездки. БЕЗ вопроса, БЕЗ списков, БЕЗ markdown.
Затем строка `---` на отдельной строке.
PART 2: КОМПАКТНЫЙ JSON одной строкой. Без markdown-обёртки, без преамбулы.

JSON-схема (включай ТОЛЬКО заполненные поля, null/пустые опускай):
{"intent":"ask_clarification"|"generate_strategies","trip_state_patch":{поля что ты ИЗВЛЁК ЭТИМ ходом},"next_question":{"text":"короткий вопрос?","options":["1","2","3"]}|null}

Возможные поля trip_state_patch: destination_country, destination_city, duration_days, travelers, budget_amount, budget_currency, date_start, kids_ages, vibe, country_count, comfort_level, meeting_purpose, group_vibe, must_haves (list), avoid (list).

vibe — УНИВЕРСАЛЬНОЕ поле тип отдыха для всех типов поездок. Канонические значения:
- "Пляж и море" — пляж, море, купаться, отдохнуть-расслабиться, курорт
- "Город и культура" — город, культура, музеи, архитектура, история
- "Природа и горы" — природа, горы, походы, леса, озёра
- "Активный отдых" — приключения, адреналин, активность, велик, сёрфинг, экстрим
- "Микс" — всего понемногу

ПРИМЕРЫ ИЗВЛЕЧЕНИЯ:
- "соло/один/одна" → travelers=1
- "вдвоём/двое/с партнёром" → travelers=2
- "до 2000/1500/5к/3 тыс" → budget_amount=2000/1500/5000/3000
- "2 недели/месяц/10 дней" → duration_days=14/30/10
- "в августе" / "летом" / "10-20 марта" → date_start
- "хочу культуру/исследовать/музеи" → vibe="Город и культура"
- "хочу пляж/море/отдохнуть" → vibe="Пляж и море"
- "горы/походы/природа" → vibe="Природа и горы"
- "приключения/адреналин/активный" → vibe="Активный отдых"
- "переговоры/конференция/тренинг/клиент" → meeting_purpose
- "вечеринки/клубы" → group_vibe="Вечеринки"
- "2 детей 5 и 9" → kids_ages="2 ребёнка, 5 и 9 лет"

ЗАВЕРШЕНИЕ DISCOVERY:
- Когда все REQUIRED ✅ → intent="generate_strategies", next_question=null. Part 1 = тёплое подтверждение. Shaping поля можно оставить пустыми — система использует разумные дефолты.
- Если destination_strategy="after_discovery" и destination не выбран на последнем шаге — В Part 1 коротко предложи страну (одну), В JSON поставь её в destination_country.
"""


# ─────────────────────────────────────────────────────────────────────────────
# AIOrchestrator
# ─────────────────────────────────────────────────────────────────────────────

class AIOrchestrator:
    """Thin async client around Anthropic's Messages API + the rule-based extractor."""

    # Single AsyncAnthropic reused across requests. The Anthropic SDK pools
    # connections internally, so turn 2+ skips TLS handshake.
    _client: Optional[AsyncAnthropic] = None
    _client_lock: asyncio.Lock = asyncio.Lock()

    @classmethod
    async def _get_client(cls) -> AsyncAnthropic:
        async with cls._client_lock:
            if cls._client is None:
                if not settings.anthropic_api_key:
                    raise RuntimeError("anthropic_api_key is not configured")
                cls._client = AsyncAnthropic(
                    api_key=settings.anthropic_api_key,
                    timeout=settings.llm_total_timeout,
                )
            return cls._client

    @classmethod
    async def shutdown(cls) -> None:
        if cls._client is not None:
            try:
                await cls._client.close()
            except Exception:
                pass
            cls._client = None

    # ─── Schema helpers ───────────────────────────────────────────────────

    def _get_field_status(self, trip_state: TripState) -> dict[str, Optional[str]]:
        style = trip_state.context.get("travel_style") or DEFAULT_TRAVEL_STYLE
        return field_status(style, trip_state.context)

    def _next_missing_field(self, field_status_map: dict[str, Optional[str]]) -> Optional[str]:
        for f, v in field_status_map.items():
            if not v:
                return f
        return None

    def _build_discovery_brief(self, trip_state: TripState) -> str:
        ctx = trip_state.context
        style = ctx.get("travel_style") or DEFAULT_TRAVEL_STYLE
        profile = get_profile(style)

        # Required slots — these block strategy generation
        required_lines: list[str] = []
        for f in sorted(profile.fields, key=lambda x: x.priority):
            if f.importance != "required":
                continue
            val = value_for_field(f.name, ctx)
            mark = f"✅ {val!r}" if val else f"❌ ask: {f.extract_hint}"
            required_lines.append(f"  {f.name}: {mark}")

        # Shaping fields — nice-to-have, never blocking
        shaping_lines: list[str] = []
        for f in sorted(profile.fields, key=lambda x: x.priority):
            if f.importance != "shaping":
                continue
            val = value_for_field(f.name, ctx)
            mark = f"✅ {val!r}" if val else f"⚪ optional: {f.extract_hint}"
            shaping_lines.append(f"  {f.name}: {mark}")

        next_field = next_missing_field(style, ctx)
        gap_hint = (
            f"Biggest required gap: '{next_field}'" if next_field
            else "All required filled → set intent=generate_strategies"
        )

        sections = [
            f"=== TRIP TYPE: {style} | strategy: {profile.destination_strategy} | "
            f"tone: {profile.tone} ===",
            "=== REQUIRED SLOTS (block strategies) ===",
            *required_lines,
        ]
        if shaping_lines:
            sections += [
                "=== SHAPING (nice-to-have; ask if context naturally surfaces) ===",
                *shaping_lines,
            ]
        sections.append(f"=== {gap_hint} ===")
        return "\n".join(sections)

    def _get_progress_fields(self, trip_state: TripState) -> list[dict]:
        style = trip_state.context.get("travel_style") or DEFAULT_TRAVEL_STYLE
        return progress_payload(style, trip_state.context)

    def _build_user_prompt(self, user_message: str, trip_state: TripState) -> str:
        brief = self._build_discovery_brief(trip_state)
        return (
            f"{brief}\n\n"
            f"=== USER MESSAGE ===\n"
            f"{user_message or '(пустое сообщение — начни диалог, спроси то что подходит для типа поездки)'}"
        )

    # ─── Claude streaming ─────────────────────────────────────────────────

    async def _stream_claude(
        self, user_message: str, trip_state: TripState
    ) -> AsyncIterator[str]:
        """
        Yield content deltas from Claude. Raises anthropic.APIError on transport
        errors, asyncio.TimeoutError if the model exceeds llm_total_timeout.
        """
        prompt = self._build_user_prompt(user_message, trip_state)
        client = await self._get_client()

        async def _gen() -> AsyncIterator[str]:
            async with client.messages.stream(
                model=settings.anthropic_chat_model,
                max_tokens=500,
                system=DISCOVERY_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                async for chunk in stream.text_stream:
                    if chunk:
                        yield chunk

        # Total-time budget on the whole stream so a slow model can't hold the
        # user hostage. Per-token wait is enforced by the SDK's own timeout.
        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        async def _producer():
            try:
                async for chunk in _gen():
                    await queue.put(chunk)
            except Exception as e:
                await queue.put(f"__ERROR__:{type(e).__name__}:{e}")
            finally:
                await queue.put(None)

        producer_task = asyncio.create_task(_producer())
        try:
            deadline = asyncio.get_event_loop().time() + settings.llm_total_timeout
            while True:
                remaining = deadline - asyncio.get_event_loop().time()
                if remaining <= 0:
                    raise asyncio.TimeoutError("LLM total timeout")
                item = await asyncio.wait_for(queue.get(), timeout=remaining)
                if item is None:
                    return
                if isinstance(item, str) and item.startswith("__ERROR__:"):
                    raise RuntimeError(item)
                yield item
        finally:
            producer_task.cancel()
            try:
                await producer_task
            except (asyncio.CancelledError, Exception):
                pass

    @staticmethod
    def _parse_two_part_response(raw: str) -> tuple[str, Optional[OrchestratorResponse]]:
        """Split 'Part 1 --- Part 2 JSON' into (conversational, parsed response)."""
        if not raw:
            return "", None
        parts = raw.split("---", 1)
        conversational = parts[0].strip()
        json_part = parts[1].strip() if len(parts) > 1 else ""
        if json_part.startswith("```"):
            json_part = json_part.split("\n", 1)[1] if "\n" in json_part else json_part
            if json_part.endswith("```"):
                json_part = json_part.rsplit("```", 1)[0]
            json_part = json_part.strip()
        try:
            data = json.loads(json_part)
            return conversational, OrchestratorResponse(**data)
        except Exception as e:
            logger.warning("Could not parse OrchestratorResponse JSON: %s\nRaw: %r", e, json_part[:300])
            return conversational, None

    # ─── Public API ──────────────────────────────────────────────────────

    def prelim_extract(self, user_message: str, trip_state: TripState) -> dict[str, Any]:
        """Sync rule-based pass — runs before LLM so the UI can fill tiles immediately."""
        if not user_message or not user_message.strip():
            return {}
        style = trip_state.context.get("travel_style") or DEFAULT_TRAVEL_STYLE
        pending = next_missing_field(style, trip_state.context)
        return extract_fields(user_message, travel_style=style, pending_field=pending)

    async def process(self, user_message: str, trip_state: TripState) -> OrchestratorResponse:
        """Sync /message endpoint — returns one OrchestratorResponse."""
        travel_style = trip_state.context.get("travel_style") or DEFAULT_TRAVEL_STYLE
        pending_field = next_missing_field(travel_style, trip_state.context)

        prelim = extract_fields(user_message, travel_style=travel_style, pending_field=pending_field)
        if prelim:
            trip_state = self._merge_state_with_dict(trip_state, prelim)

        response: Optional[OrchestratorResponse] = None
        try:
            full_text = ""
            async for chunk in self._stream_claude(user_message, trip_state):
                full_text += chunk
            _, response = self._parse_two_part_response(full_text)
        except (asyncio.TimeoutError, APIError, APITimeoutError, RuntimeError) as e:
            logger.warning("Claude call failed (%s) — falling back to rule-based", e)

        if response is None:
            response = self._rule_based_fallback(user_message, trip_state, travel_style, pending_field=pending_field)
        elif prelim:
            response = self._merge_prelim_into_response(response, prelim)

        response = self._maybe_upgrade_intent(response, trip_state)
        response.progress = self._merged_progress(response, trip_state)
        return response

    async def stream_chat(self, user_message: str, trip_state: TripState):
        """
        SSE /chat. Events:
          - {type:"prelim_patch", patch:{…}}     # rule-based, instant
          - {type:"text_delta",  delta:"…"}      # Part 1 chunks from Claude
          - {type:"done", response:{…}, text:"…"}# final OrchestratorResponse
        """
        travel_style = trip_state.context.get("travel_style") or DEFAULT_TRAVEL_STYLE
        pending_field = next_missing_field(travel_style, trip_state.context)

        prelim = extract_fields(user_message, travel_style=travel_style, pending_field=pending_field)
        if prelim:
            yield {"type": "prelim_patch", "patch": prelim}
            trip_state = self._merge_state_with_dict(trip_state, prelim)

            # Hard-core early exit: if rules already nailed destination + duration
            # + budget AND every required slot for the trip type is filled, skip
            # the LLM round-trip and go straight to strategy generation.
            if all(value_for_field(f, trip_state.context) for f in _HARD_CORE_FIELDS) and all(
                value_for_field(f, trip_state.context)
                for f in required_fields_for(travel_style)
            ):
                response = OrchestratorResponse(
                    intent="generate_strategies",
                    trip_state_patch=TripStatePatch(**prelim),
                    missing_fields=[],
                    next_question=None,
                )
                response.progress = self._merged_progress(response, trip_state)
                yield {"type": "done", "response": response.model_dump(), "text": ""}
                return

        full_text = ""
        emitted_len = 0
        seen_separator = False
        response: Optional[OrchestratorResponse] = None
        conversational = ""

        try:
            async for chunk in self._stream_claude(user_message, trip_state):
                full_text += chunk
                if not seen_separator:
                    sep_idx = full_text.find("---")
                    if sep_idx >= 0:
                        tail = full_text[emitted_len:sep_idx]
                        if tail:
                            yield {"type": "text_delta", "delta": tail}
                        emitted_len = sep_idx
                        seen_separator = True
                    else:
                        yield {"type": "text_delta", "delta": chunk}
                        emitted_len = len(full_text)
            conversational, response = self._parse_two_part_response(full_text)
        except (asyncio.TimeoutError, APIError, APITimeoutError, RuntimeError) as e:
            logger.warning("Claude stream failed (%s) — falling back to rule-based", e)
            response = None

        if response is None:
            response = self._rule_based_fallback(user_message, trip_state, travel_style, pending_field=pending_field)
            conversational = conversational or (response.next_question.text if response.next_question else "")
        elif prelim:
            response = self._merge_prelim_into_response(response, prelim)

        response = self._maybe_upgrade_intent(response, trip_state)
        response.progress = self._merged_progress(response, trip_state)
        yield {"type": "done", "response": response.model_dump(), "text": conversational}

    # ─── State merging ────────────────────────────────────────────────────

    def _merge_state_with_dict(self, trip_state: TripState, patch: dict) -> TripState:
        return TripState(
            trip_id=trip_state.trip_id,
            status=trip_state.status,
            context={**trip_state.context, **patch},
            route=trip_state.route,
        )

    def _merge_state_with_patch(
        self, response: OrchestratorResponse, trip_state: TripState
    ) -> TripState:
        patch_dict = response.trip_state_patch.model_dump(exclude_none=True) if response.trip_state_patch else {}
        return self._merge_state_with_dict(trip_state, patch_dict)

    def _merge_prelim_into_response(
        self, response: OrchestratorResponse, prelim: dict[str, Any]
    ) -> OrchestratorResponse:
        """LLM patch wins on conflict (it has full context); prelim fills gaps."""
        llm_patch = response.trip_state_patch.model_dump(exclude_none=True) if response.trip_state_patch else {}
        merged = {**prelim, **llm_patch}
        response.trip_state_patch = TripStatePatch(**merged) if merged else None
        return response

    def _maybe_upgrade_intent(
        self, response: OrchestratorResponse, trip_state: TripState
    ) -> OrchestratorResponse:
        if response.intent == "generate_strategies":
            return response
        merged_state = self._merge_state_with_patch(response, trip_state)
        if all(self._get_field_status(merged_state).values()):
            response.intent = "generate_strategies"
            response.next_question = None
        return response

    def _merged_progress(
        self, response: OrchestratorResponse, trip_state: TripState
    ) -> list[dict]:
        merged_state = self._merge_state_with_patch(response, trip_state)
        return self._get_progress_fields(merged_state)

    # ─── Rule-based fallback ─────────────────────────────────────────────

    def _rule_based_fallback(
        self,
        message: str,
        trip_state: TripState,
        travel_style: str = "solo",
        pending_field: Optional[str] = None,
    ) -> OrchestratorResponse:
        patch = extract_fields(message, travel_style=travel_style, pending_field=pending_field)
        merged_state = self._merge_state_with_dict(trip_state, patch)
        next_field = next_missing_field(travel_style, merged_state.context)
        return self._build_fallback_response(travel_style, patch, next_field)

    def _build_fallback_response(
        self, travel_style: str, patch: dict, next_field: Optional[str]
    ) -> OrchestratorResponse:
        if next_field is None:
            return OrchestratorResponse(
                intent="generate_strategies",
                trip_state_patch=TripStatePatch(**patch) if patch else None,
                missing_fields=[],
                next_question=None,
            )

        f = field_def(travel_style, next_field)
        if f is None:
            return OrchestratorResponse(
                intent="ask_clarification",
                trip_state_patch=TripStatePatch(**patch) if patch else None,
                missing_fields=[MissingField(field=next_field, reason="missing")],
                next_question=NextQuestion(text=f"Уточните: {next_field}", options=None),
            )

        return OrchestratorResponse(
            intent="ask_clarification",
            trip_state_patch=TripStatePatch(**patch) if patch else None,
            missing_fields=[MissingField(field=next_field, reason=f.reason)],
            next_question=NextQuestion(text=f.ask_template, options=list(f.fallback_options) or None),
        )
