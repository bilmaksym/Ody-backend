from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_settings.sources import PydanticBaseSettingsSource


class _IgnoreEmptyEnv:
    """Wraps an env source so empty-string values are dropped.

    Why: Pydantic Settings normally lets runtime env variables override .env.
    But some launchers (Claude Desktop, certain CI runners) pre-set sensitive
    variables to "" in subprocesses as a leak-prevention measure — and that
    empty value silently wins over our real key in .env. Filtering empties
    here means an explicit empty env var is treated as "unset" rather than
    "explicitly blank", which is what you almost always want for credentials.

    A non-empty env var still wins over .env, so production overrides via
    real env vars (Docker, K8s) keep working.
    """

    def __init__(self, wrapped: PydanticBaseSettingsSource):
        self._wrapped = wrapped

    def __call__(self) -> dict:
        data = self._wrapped()
        return {k: v for k, v in data.items() if v != ""}

    def __repr__(self) -> str:
        return f"_IgnoreEmptyEnv({self._wrapped!r})"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        # Same priority order as Pydantic default (init > env > dotenv > secrets),
        # but env_settings is filtered to drop empty strings — see
        # ``_IgnoreEmptyEnv`` for the rationale.
        return (
            init_settings,
            _IgnoreEmptyEnv(env_settings),
            dotenv_settings,
            file_secret_settings,
        )

    app_env: str = "development"
    secret_key: str = "dev-secret-key"
    cors_origins: str = "http://localhost:5190,http://localhost:5173"

    database_url: str = "sqlite+aiosqlite:///./ody.db"

    # Anthropic — direct API used by the discovery orchestrator. This is NOT
    # claude-agent-sdk (which masks Claude Code OAuth and preloads ~28K tokens
    # of base prompt per cold subprocess). The plain HTTPS API has no such
    # baggage — first-token latency is sub-second, same as any other model.
    anthropic_api_key: str = ""
    anthropic_chat_model: str = "claude-haiku-4-5"

    xai_api_key: str = ""

    # Grok Voice Agent API — voice-only; text discovery goes through Claude.
    xai_realtime_url: str = "wss://api.x.ai/v1/realtime"
    xai_voice_model: str = "grok-voice-think-fast-1.0"
    xai_ephemeral_token_url: str = "https://api.x.ai/v1/realtime/client_secrets"

    # Hard cap for first-token wait. If the LLM is slow we fall back to the
    # rule-based extractor instead of making the user stare at a spinner.
    llm_first_token_timeout: float = 5.0
    llm_total_timeout: float = 12.0

    # Duffel — flights + stays. Replaces hardcoded €/km in trip_engine once
    # wired in. Test mode key (duffel_test_...) is free and unlimited for
    # sandbox use; live access is gated by a Services Agreement.
    # API base is the same for test and live — env is determined by the token.
    duffel_access_token: str = ""
    duffel_api_base: str = "https://api.duffel.com"
    duffel_api_version: str = "v2"
    # Per-request timeout for Duffel calls. Offer searches can be slow on
    # the airline side (≥3s p95), keep this above httpx default.
    duffel_timeout_s: float = 30.0

    # Narration — when True, generated strategies have their description and
    # rationale rewritten by Claude AFTER pricing (so the copy can quote the
    # real numbers instead of being invented up-front). Disable to save
    # tokens or speed up generate_strategies in tests.
    narration_enabled: bool = True
    narration_timeout_s: float = 8.0

    # Google Places API (New) — used by itinerary_enricher to populate
    # real restaurants / activities per stay-point. Empty key disables the
    # feature; itinerary endpoint falls back to placeholder content.
    google_places_api_key: str = ""
    google_places_api_base: str = "https://places.googleapis.com"
    google_places_timeout_s: float = 10.0

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",")]


settings = Settings()
