"""
config.py: Application configuration validated using Pydantic Settings.
Loads environment variables from .env with strict type validation.

Review fixes applied (2026-10-24):
  [1.1] DATABASE_URL computed from individual parts via @computed_field
  [1.2] require_gemini_key() helper for fail-fast API key validation
  [1.3] Lazy singleton via get_settings() instead of module-level instantiation
"""

from functools import lru_cache
from typing import Optional
from pydantic import Field, computed_field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    EvidenceFlow AI centralized configuration schema.
    Enforces type checking and provides sensible defaults for local development.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore any unmapped extra variables in .env without throwing errors
    )

    # --- Gemini LLM Settings ---
    GEMINI_API_KEY: str = Field(
        default="",
        description="Google AI Studio Gemini API Key",
    )
    GEMINI_MODEL: str = Field(
        default="gemini-3.5-flash-lite",
        description="Default Gemini model family for agent nodes",
    )
    GEMINI_EMBEDDING_MODEL: str = Field(
        default="text-embedding-004",
        description="Gemini embedding model name (D2-2: configurable to avoid silent breakage on deprecation)",
    )
    LLM_TIMEOUT_SECONDS: float = Field(
        default=30.0,
        ge=0.05,
        description="Per-attempt timeout in seconds for Gemini generate_content calls",
    )
    LLM_MAX_RETRIES: int = Field(
        default=2,
        ge=0,
        description="Number of retry attempts after an initial transient Gemini failure",
    )
    LLM_RETRY_BACKOFF_SECONDS: float = Field(
        default=2.0,
        ge=0.0,
        description="Base exponential backoff delay in seconds between Gemini retries",
    )
    LLM_CIRCUIT_BREAKER_THRESHOLD: int = Field(
        default=3,
        ge=1,
        description="Consecutive failed Gemini requests before opening the circuit breaker",
    )
    LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS: float = Field(
        default=60.0,
        ge=0.1,
        description="Cooldown period in seconds while the Gemini circuit breaker short-circuits to fallback",
    )

    # --- PostgreSQL Settings (Checkpointer, Step Ledger & Audit Trail) ---
    POSTGRES_USER: str = Field(
        default="evidenceflow",
        description="PostgreSQL admin/owner username (used for migrations and schema setup)",
    )
    POSTGRES_PASSWORD: str = Field(
        default="evidenceflow_dev_secret",
        description="PostgreSQL admin/owner password",
    )
    POSTGRES_APP_USER: str = Field(
        default="evidenceflow_app",
        description="Limited runtime PostgreSQL username without UPDATE/DELETE/TRUNCATE on audit tables",
    )
    POSTGRES_APP_PASSWORD: str = Field(
        default="evidenceflow_app_secret",
        description="Limited runtime PostgreSQL password",
    )
    POSTGRES_DB: str = Field(
        default="evidenceflow_db",
        description="PostgreSQL database name",
    )
    POSTGRES_HOST: str = Field(
        default="127.0.0.1",
        description="PostgreSQL host",
    )
    POSTGRES_PORT: int = Field(
        default=5432,
        description="PostgreSQL port",
    )

    # [Fix 1.1] DATABASE_URL is now computed from individual parts, never drifts
    @computed_field
    @property
    def DATABASE_URL(self) -> str:
        """SQLAlchemy connection string computed from individual Postgres fields."""
        return (
            f"postgresql+psycopg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    # --- Embedding Provider Settings ---
    EMBEDDING_PROVIDER: str = Field(
        default="fastembed",
        description="Embedding provider: 'fastembed' (local 384-dim, 0 API key) or 'gemini' (768-dim, requires GEMINI_API_KEY)",
    )

    # --- Qdrant Vector Store Settings (Dense + Sparse Hybrid) ---
    QDRANT_HOST: str = Field(
        default="127.0.0.1",
        description="Qdrant host",
    )
    QDRANT_PORT: int = Field(
        default=6333,
        description="Qdrant HTTP REST API port",
    )
    QDRANT_GRPC_PORT: int = Field(
        default=6334,
        description="Qdrant gRPC port for high-throughput vector queries",
    )
    QDRANT_API_KEY: str = Field(
        default="",
        description="Optional Qdrant API key for authenticated vector store access",
    )

    @computed_field
    @property
    def QDRANT_COLLECTION(self) -> str:
        """Dynamic collection name per embedding provider to prevent vector dimension mismatches."""
        return f"evidenceflow_passages_{self.EMBEDDING_PROVIDER}"

    # --- Neo4j Graph Database Settings (Conversational Memory & Contradictions) ---
    NEO4J_URI: str = Field(
        default="bolt://127.0.0.1:7687",
        description="Neo4j Bolt binary protocol URI",
    )
    NEO4J_USER: str = Field(
        default="neo4j",
        description="Neo4j username",
    )
    NEO4J_PASSWORD: str = Field(
        default="evidenceflow_graph_secret",
        description="Neo4j password",
    )

    # --- Redis Settings (Scoped Cache vs. Isolated Non-Evicting Security Store) ---
    REDIS_URL: str = Field(
        default="redis://127.0.0.1:6379/0",
        description="Redis connection URL for ScopedCacheManager (allkeys-lru)",
    )
    REDIS_PASSWORD: str = Field(
        default="evidenceflow_redis_secret",
        description="Redis password used when connecting to the cache Redis instance",
    )
    REDIS_CACHE_PREFIX: str = Field(
        default="evidenceflow:cache",
        description="Key prefix used in Redis for ScopedCacheManager",
    )
    REDIS_ENABLED: bool = Field(
        default=True,
        description="Enable Redis backing for ScopedCacheManager",
    )
    REDIS_SECURITY_URL: str = Field(
        default="redis://127.0.0.1:6380/0",
        description="Dedicated non-evicting Redis URL (noeviction) for rate limits and thread ownership",
    )
    REDIS_SECURITY_PASSWORD: str = Field(
        default="evidenceflow_redis_security_secret",
        description="Redis password for the isolated security Redis instance",
    )
    THREAD_OWNERSHIP_TTL_SECONDS: int = Field(
        default=604800,
        ge=60,
        description="Expiration TTL (seconds) for per-user thread-ownership keys in Redis",
    )

    # --- FastAPI Authentication & Rate Limiting Settings ---
    API_KEY: str = Field(
        default="",
        description="Single API key for FastAPI authentication when API_KEYS_JSON is unset",
    )
    API_KEYS_JSON: str = Field(
        default="",
        description="JSON map of API key -> {user_id, roles} for per-user FastAPI auth and rate limiting",
    )
    API_RATE_LIMIT_REQUESTS: int = Field(
        default=60,
        ge=1,
        description="Max API requests permitted per user within API_RATE_LIMIT_WINDOW_SECONDS",
    )
    API_RATE_LIMIT_WINDOW_SECONDS: int = Field(
        default=60,
        ge=1,
        description="Sliding-window duration in seconds for FastAPI per-user rate limiting",
    )

    # --- Application Runtime Settings ---
    APP_ENV: str = Field(
        default="development",
        description="Runtime environment: development, test, or production",
    )
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Logging verbosity level",
    )
    LOG_FORMAT: str = Field(
        default="json",
        description="Log formatter: 'json' (structured JSON) or 'text'",
    )
    LOG_QUERY_TEXT: Optional[bool] = Field(
        default=None,
        description="Whether logs may include query snippets; defaults to False in production and True in development/test",
    )
    DAILY_LLM_BUDGET_USD: float = Field(
        default=5.0,
        ge=0.0,
        description="Maximum daily USD spend allowed for LLM calls across API requests (0 disables cap)",
    )
    ALERT_WEBHOOK_URL: str = Field(
        default="",
        description="Optional webhook URL (Slack/Discord/HTTP) for error, health, quota, circuit-breaker, and budget alerts",
    )
    SENTRY_DSN: str = Field(
        default="",
        description="Optional Sentry DSN for error and monitoring alerts",
    )
    ALERT_COOLDOWN_SECONDS: int = Field(
        default=300,
        ge=0,
        description="Minimum seconds between repeated alerts of the same event type (0 disables deduplication)",
    )
    GEMINI_INPUT_USD_PER_1M: float = Field(
        default=0.30,
        ge=0.0,
        description="Configured Gemini input token pricing per 1M tokens in USD (gemini-3.5-flash-lite list rate)",
    )
    GEMINI_OUTPUT_USD_PER_1M: float = Field(
        default=2.50,
        ge=0.0,
        description="Configured Gemini output token pricing per 1M tokens in USD (gemini-3.5-flash-lite list rate)",
    )

    @field_validator("LOG_QUERY_TEXT", mode="before")
    @classmethod
    def _empty_log_query_text_to_none(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def should_log_query_text(self) -> bool:
        """Returns False in production unless explicitly enabled; defaults to True in dev/test."""
        if self.LOG_QUERY_TEXT is not None:
            return bool(self.LOG_QUERY_TEXT)
        env = str(self.APP_ENV or "development").strip().lower()
        return env not in {"production", "prod"}

    RETRIEVAL_LIMIT: int = Field(
        default=5,
        description="Max passages returned per retrieval query (D3-14: config-driven, not hardcoded in node)",
    )
    RETRIEVAL_MODE: str = Field(
        default="hybrid",
        description="Retrieval pipeline mode: 'hybrid' (Qdrant native dense+sparse + cross-encoder reranker) or 'dense' (legacy dense+BM25 RRF)",
    )
    ENABLE_RERANKER: bool = Field(
        default=True,
        description="Enable FastEmbed cross-encoder reranking when RETRIEVAL_MODE='hybrid'",
    )
    SPARSE_EMBEDDING_MODEL: str = Field(
        default="Qdrant/bm25",
        description="FastEmbed SparseTextEmbedding model used for Qdrant native sparse vectors",
    )
    RERANKER_MODEL: str = Field(
        default="Xenova/ms-marco-MiniLM-L-6-v2",
        description="FastEmbed TextCrossEncoder model used for passage reranking",
    )
    HYBRID_PREFETCH_LIMIT: int = Field(
        default=20,
        ge=1,
        description="Candidate limit per dense/sparse branch in Qdrant native hybrid prefetch",
    )
    FASTEMBED_THREADS: int = Field(
        default=4,
        ge=0,
        description="ONNX Runtime intra-op threads for FastEmbed dense, sparse, and cross-encoder models (0 = auto)",
    )
    RERANKER_CANDIDATE_POOL: int = Field(
        default=6,
        ge=1,
        description="Candidate passages evaluated by cross-encoder reranker when RETRIEVAL_MODE='hybrid'",
    )
    RERANKER_SKIP_MARGIN: float = Field(
        default=0.15,
        ge=0.0,
        description="Minimum RRF lead over #2 candidate required to fast-skip cross-encoder reranking",
    )
    RERANKER_SKIP_MIN_SCORE: float = Field(
        default=0.65,
        ge=0.0,
        description="Minimum hybrid RRF top score required to fast-skip cross-encoder reranking",
    )
    RETRIEVAL_SCORE_THRESHOLD: float = Field(
        default=0.35,
        description="Calibrated confidence cutoff for hybrid cross-encoder sigmoid scores (tuned on 200-case tuning split)",
    )
    RETRIEVAL_DENSE_SCORE_THRESHOLD: float = Field(
        default=0.60,
        description="Legacy cosine similarity cutoff used when RETRIEVAL_MODE='dense'",
    )
    RETRIEVAL_TRIM_TAIL: bool = Field(
        default=False,
        description="Filter sub-threshold tail passages after Guardrail Check 2; default False passes all RETRIEVAL_LIMIT passages",
    )
    ENABLE_STRUCTURED_FAST_PATH: bool = Field(
        default=False,
        description="Feature flag enabling reviewed structured fact fast path for exact_fact and comparison intents",
    )
    DEMO_MODE: bool = Field(
        default=False,
        description="Enable public demo UI hardening (hides cache/memory toggles and keeps API keys strictly server-side)",
    )
    DEMO_DAILY_QUERY_CAP: int = Field(
        default=150,
        ge=0,
        description="Daily cap on live Gemini queries when DEMO_MODE=true (0 disables); cached answers remain available after cap",
    )
    DEMO_DAILY_GEMINI_CALL_CAP: int = Field(
        default=200,
        ge=0,
        description="Daily cap on live Gemini API calls (including multi-node calls and retries) when DEMO_MODE=true (0 disables); cached answers remain available after cap",
    )
    DEMO_LLM_TIMEOUT_SECONDS: float = Field(
        default=20.0,
        ge=0.05,
        description="Overridable per-attempt Gemini timeout in seconds when DEMO_MODE=true",
    )
    DEMO_LLM_MAX_RETRIES: int = Field(
        default=1,
        ge=0,
        description="Overridable retry attempts after an initial transient Gemini failure when DEMO_MODE=true",
    )
    DEMO_REQUEST_GEMINI_DEADLINE_SECONDS: float = Field(
        default=20.0,
        ge=0.05,
        description="Single shared wall-clock deadline (seconds) across all Gemini calls in one request when DEMO_MODE=true",
    )
    DEMO_FALLBACK_POLICY: str = Field(
        default="abstain",
        description="Fallback behavior when Gemini fails or hits the deadline in DEMO_MODE=true: 'abstain' or 'fallback_answer'",
    )

    @field_validator("DEMO_FALLBACK_POLICY", mode="before")
    @classmethod
    def _validate_demo_fallback_policy(cls, value):
        clean = str(value or "abstain").strip().lower()
        if clean not in {"abstain", "fallback_answer"}:
            raise ValueError(
                f"Invalid DEMO_FALLBACK_POLICY={value!r}. Expected 'abstain' or 'fallback_answer'."
            )
        return clean

    # --- MCP Transport & Authentication Settings ---
    MCP_TRANSPORT: str = Field(
        default="stdio",
        description="MCP transport mode: 'stdio' (trusted local) or non-local ('sse', 'streamable-http')",
    )
    MCP_AUTH_ENABLED: Optional[bool] = Field(
        default=None,
        description="Explicitly enable/disable MCP token auth; auto-enabled when transport is non-local or APP_ENV=production",
    )
    MCP_AUTH_SECRET: str = Field(
        default="",
        description="HMAC-SHA256 signing secret (>= 16 chars) for non-local/production MCP bearer tokens",
    )
    MCP_AUTH_TOKENS_JSON: str = Field(
        default="",
        description="Optional JSON map of static MCP bearer tokens to {principal_id, roles, allowed_threads}",
    )

    # [Fix 1.2] Fail-fast helper for LLM-dependent code paths
    def require_gemini_key(self) -> str:
        """Validates and returns the Gemini API key, raising immediately if not set."""
        if not self.GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY is required but not set. "
                "Add it to your .env file: GEMINI_API_KEY=your_key_here"
            )
        return self.GEMINI_API_KEY

    @model_validator(mode="after")
    def validate_production_secrets(self) -> "Settings":
        """Refuses to start when running in production with local-dev placeholder passwords."""
        if str(self.APP_ENV).lower() in ("production", "prod"):
            dev_placeholders = {
                "evidenceflow_dev_secret",
                "evidenceflow_app_secret",
                "evidenceflow_graph_secret",
                "changeme",
                "password",
            }
            if self.POSTGRES_PASSWORD in dev_placeholders:
                raise ValueError("Security Violation: POSTGRES_PASSWORD contains local-dev placeholder in production environment.")
            if self.POSTGRES_APP_PASSWORD in dev_placeholders:
                raise ValueError("Security Violation: POSTGRES_APP_PASSWORD contains local-dev placeholder in production environment.")
            if self.NEO4J_PASSWORD in dev_placeholders:
                raise ValueError("Security Violation: NEO4J_PASSWORD contains local-dev placeholder in production environment.")

        # Enforce MCP authentication credentials when non-local transport or explicit auth is active
        transport = (self.MCP_TRANSPORT or "stdio").strip().lower()
        is_prod = str(self.APP_ENV).lower() in ("production", "prod")
        if self.MCP_AUTH_ENABLED is True or transport != "stdio" or is_prod:
            secret = (self.MCP_AUTH_SECRET or "").strip()
            has_tokens = bool((self.MCP_AUTH_TOKENS_JSON or "").strip())
            placeholder_mcp = {
                "changeme",
                "secret",
                "password",
                "test-secret",
                "evidenceflow-dev-mcp-secret",
                "your_mcp_secret_here",
            }
            if (len(secret) < 16 or secret.lower() in placeholder_mcp) and not has_tokens:
                raise ValueError(
                    "Security Violation: Non-local or production MCP requires a non-placeholder "
                    "MCP_AUTH_SECRET (>= 16 chars) or MCP_AUTH_TOKENS_JSON."
                )

        if is_prod:
            redis_placeholders = {
                "",
                "evidenceflow_redis_secret",
                "evidenceflow_redis_security_secret",
                "changeme",
                "password",
                "secret",
            }
            if self.REDIS_ENABLED and (self.REDIS_PASSWORD or "").strip().lower() in redis_placeholders:
                raise ValueError(
                    "Security Violation: REDIS_PASSWORD contains local-dev placeholder or is empty in production environment."
                )
            if (self.REDIS_SECURITY_PASSWORD or "").strip().lower() in redis_placeholders:
                raise ValueError(
                    "Security Violation: REDIS_SECURITY_PASSWORD contains local-dev placeholder or is empty in production environment."
                )

            qdrant_placeholders = {
                "changeme",
                "password",
                "secret",
                "evidenceflow_qdrant_secret",
                "your_qdrant_api_key_here",
            }
            qdrant_key = (self.QDRANT_API_KEY or "").strip()
            if qdrant_key and (qdrant_key.lower() in qdrant_placeholders or len(qdrant_key) < 16):
                raise ValueError(
                    "Security Violation: QDRANT_API_KEY contains a placeholder or weak value in production environment."
                )

            api_placeholders = {
                "changeme",
                "your_api_key_here",
                "dev-api-key",
                "test-api-key",
                "secret",
                "password",
            }
            single_api_key = (self.API_KEY or "").strip()
            if single_api_key and (
                single_api_key.lower() in api_placeholders or len(single_api_key) < 16
            ):
                raise ValueError(
                    "Security Violation: API_KEY contains a placeholder or weak value in production environment."
                )

            raw_api_json = (self.API_KEYS_JSON or "").strip()
            if raw_api_json:
                import json as _json

                try:
                    parsed_keys = _json.loads(raw_api_json)
                except Exception:
                    parsed_keys = {}
                if isinstance(parsed_keys, dict):
                    for k in parsed_keys.keys():
                        clean_k = str(k).strip()
                        if clean_k.lower() in api_placeholders or len(clean_k) < 16:
                            raise ValueError(
                                "Security Violation: API_KEYS_JSON contains a placeholder or weak API key in production environment."
                            )
        return self


# [Fix 1.3] Lazy singleton — .env file I/O only happens on first call, not at import time
@lru_cache
def get_settings() -> Settings:
    """Returns a cached Settings instance. Call this instead of importing a global."""
    return Settings()


# Backward-compatibility alias
settings: Settings = get_settings()
