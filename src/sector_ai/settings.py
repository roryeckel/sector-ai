"""Application settings, loaded from the environment.

There is no configuration file. Values come from environment variables, an
optional ``.env`` file next to the process, or the CLI flags in
:mod:`sector_ai.__main__` (which win over both). ``SECTOR_AI_`` is the prefix
and ``__`` separates nested names, so ``SECTOR_AI_SYSTEM_PROMPTS__SVG``
overrides the SVG prompt. ``TELEGRAM_BOT_TOKEN`` and ``OLLAMA_URL`` are
accepted bare as well, because that is what container users expect to set.

Two backends are supported: Ollama's native API (the default) and any
OpenAI-compatible ``/v1`` endpoint. Set ``SECTOR_AI_LLM_PROVIDER=openai`` and
point ``SECTOR_AI_OPENAI_BASE_URL`` at a server such as Ollama, LM Studio,
vLLM or OpenRouter.
"""

import json
import re
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from .prompts import (
    BASIC_POLL_SYSTEM_PROMPT,
    CHARACTERIZER_SYSTEM_PROMPT,
    CODE_SYSTEM_PROMPT,
    COMPACTION_SYSTEM_PROMPT,
    DECIDE_AUTOREPLY_SYSTEM_PROMPT,
    DECIDE_SYSTEM_PROMPT,
    DEFAULT_SYSTEM_PROMPT,
    EMOJI_SYSTEM_PROMPT,
    HTML_SYSTEM_PROMPT,
    STICKER_VISION_SYSTEM_PROMPT,
    SUMMARIZATION_SYSTEM_PROMPT,
    SVG_SYSTEM_PROMPT,
    TOPIC_POLL_SYSTEM_PROMPT,
    VISION_SYSTEM_PROMPT,
)

LOG_LEVELS = ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG")
LLM_PROVIDERS = ("ollama", "openai")
MIN_INTERACTION_TTL_SEC = 60
MAX_GENERATED_PIXELS = 4096 * 4096
#: Response formats accepted by OpenAI's ``/audio/speech`` endpoint. Telegram
#: can take ``opus`` and ``mp3`` directly; other formats need ffmpeg.
SPEECH_FORMATS = ("opus", "mp3", "aac", "flac", "wav", "pcm")
PROMPT_CACHE_MODES = ("auto", "off", "openai", "openrouter")
PROMPT_CACHE_RETENTION = ("", "in_memory", "24h")
# The bot uses Chat Completions, where OpenAI accepts only "30m" (12h is
# Responses-only and is rejected). "1h" is OpenRouter's Anthropic-style cache.
PROMPT_CACHE_TTL = ("", "30m", "1h")


def _split_list(value: object) -> object:
    """Accept a comma/space separated string or a JSON list for list-valued settings."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [part for part in text.replace(",", " ").split() if part]


class SystemPrompts(BaseModel):
    default: str = DEFAULT_SYSTEM_PROMPT
    summarization: str = SUMMARIZATION_SYSTEM_PROMPT
    compaction: str = COMPACTION_SYSTEM_PROMPT
    emoji: str = EMOJI_SYSTEM_PROMPT
    basic_poll: str = BASIC_POLL_SYSTEM_PROMPT
    topic_poll: str = TOPIC_POLL_SYSTEM_PROMPT
    characterizer: str = CHARACTERIZER_SYSTEM_PROMPT
    code: str = CODE_SYSTEM_PROMPT
    html: str = HTML_SYSTEM_PROMPT
    svg: str = SVG_SYSTEM_PROMPT
    decide: str = DECIDE_SYSTEM_PROMPT
    decide_autoreply: str = DECIDE_AUTOREPLY_SYSTEM_PROMPT
    vision: str = VISION_SYSTEM_PROMPT
    sticker_vision: str = STICKER_VISION_SYSTEM_PROMPT


GenerationSurface = Literal["chat", "compaction", "code", "svg", "html"]
GenerationReasoning = Literal["default", "on", "off", "minimal", "low", "medium", "high", "xhigh"]


class GenerationControls(BaseModel):
    """Optional overrides for one kind of model request."""

    model_config = ConfigDict(extra="forbid")

    reasoning: GenerationReasoning | None = None
    max_output_tokens: int | None = Field(default=None, ge=0)
    timeout: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class GenerationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chat: GenerationControls = Field(default_factory=GenerationControls)
    compaction: GenerationControls = Field(default_factory=GenerationControls)
    code: GenerationControls = Field(default_factory=GenerationControls)
    svg: GenerationControls = Field(default_factory=GenerationControls)
    html: GenerationControls = Field(default_factory=GenerationControls)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SECTOR_AI_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # CLI overrides are passed by field name, which pydantic otherwise
        # rejects for fields that carry a validation alias.
        validate_by_name=True,
    )

    telegram_bot_token: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("TELEGRAM_BOT_TOKEN", "SECTOR_AI_TELEGRAM_BOT_TOKEN"),
    )
    database_url: SecretStr = SecretStr("")
    default_model: str = "llama3.2-vision:11b-instruct-fp16"
    # Photos join the normal transcript. When the default model reads images
    # they are sent inline; otherwise an optional vision model describes them,
    # and without one the transcript only records a placeholder.
    default_model_vision: bool = True
    vision_model: str = ""
    # Largest Telegram photo rendition to use (longest side, in pixels).
    image_max_side: int = Field(default=1280, ge=90, le=10000)
    # Photos from earlier messages kept attached after a compaction.
    image_history_limit: int = Field(default=4, ge=0, le=100)
    # Safety cap on attached photos per request (0 = no cap). Exceeding it
    # detaches older photos down to image_history_limit in one step.
    image_max_attached: int = Field(default=32, ge=0, le=1000)
    # Pixels per image token for local estimates; 28 is conservative for Qwen-VL.
    image_patch_px: int = Field(default=28, ge=8, le=128)
    # Outbound raster generation is independent of vision, SVG and the chat
    # endpoint. Only ComfyUI reads a workflow; only OpenAI takes a model ID.
    image_generation_provider: Literal["", "comfyui", "openai"] = ""
    image_generation_base_url: str = ""
    image_generation_api_key: SecretStr = SecretStr("")
    image_generation_workflow: str = ""
    image_generation_model: str = ""
    image_generation_response_format: Literal["", "b64_json"] = ""
    image_generation_size: str = ""
    image_generation_timeout: float = Field(default=180.0, gt=0, le=3600)
    image_generation_max_concurrent: int = Field(default=1, ge=1, le=32)
    # Editing sends a user's image to the selected server. Require separate opt-in.
    image_edit_workflow: str = ""
    image_edit_strength: float = Field(default=0.5, ge=0.05, le=0.95)
    image_edit_openai_enabled: bool = False

    # Telegram sends GIFs as short MP4s; they are sampled into still frames.
    # 0 keeps only the still thumbnail, because the model cannot read video.
    gif_max_frames: int = Field(default=8, ge=0, le=32)
    gif_frame_side: int = Field(default=480, ge=90, le=2000)
    gif_max_bytes: int = Field(default=15 * 1024 * 1024, ge=1024)
    gif_timeout: float = Field(default=20.0, gt=0, le=120)
    # System ffmpeg, or an absolute path. Missing ffmpeg falls back to stills.
    ffmpeg_path: str = "ffmpeg"
    # Inbound documents (PDF, DOCX and text-like files) join the transcript as
    # extracted text. Oversized files keep a marker without their text. The
    # upper bound is the Bot API getFile limit anyway, and the DOCX body cap
    # derives from this number.
    document_max_bytes: int = Field(default=20 * 1024 * 1024, ge=1024, le=20 * 1024 * 1024)
    # PDF pages read per document; the marker says when a file was cut short.
    document_max_pages: int = Field(default=50, ge=1, le=10000)
    # Extracted characters kept per document, before truncation is recorded.
    document_max_chars: int = Field(default=20000, ge=1000, le=1000000)
    # Inbound voice/audio transcription. This endpoint is independent of the
    # main chat LLM: it is never derived from SECTOR_AI_OPENAI_BASE_URL, its
    # key, or the main model. An empty base URL disables transcription; the
    # message is then recorded with a "transcription unavailable" marker only.
    transcription_base_url: str = ""
    transcription_api_key: SecretStr = SecretStr("")
    transcription_model: str = ""
    transcription_timeout: float = Field(default=60.0, gt=0, le=600)
    # Caps on what is sent for transcription; larger files keep the marker only.
    transcription_max_duration: float = Field(default=600.0, gt=0, le=36000)
    transcription_max_bytes: int = Field(default=20 * 1024 * 1024, ge=1024)
    # Outbound speech (text-to-speech). Like transcription, this endpoint is
    # independent of the main chat LLM and of transcription: it is never derived
    # from SECTOR_AI_OPENAI_BASE_URL, its key, the main model, or
    # SECTOR_AI_TRANSCRIPTION_*. An empty base URL disables speech: the
    # send_voice tool is not exposed and /speak explains how to configure it.
    speech_base_url: str = ""
    speech_api_key: SecretStr = SecretStr("")
    # Required once a base URL is set; e.g. tts-1, gpt-4o-mini-tts or kokoro.
    speech_model: str = ""
    # Provider-specific voice name, e.g. alloy, nova or af_heart.
    speech_voice: str = "alloy"
    # One of SPEECH_FORMATS. Telegram sends opus and mp3 directly; the others
    # are converted to OGG/Opus with ffmpeg when it is available.
    speech_format: str = "opus"
    speech_timeout: float = Field(default=60.0, gt=0, le=600)
    # Longest text one request may speak, in characters.
    speech_max_chars: int = Field(default=2000, ge=1, le=4096)
    # Optional style instructions for models that support them. Empty keeps the
    # field out entirely, so servers that reject unknown fields still work.
    speech_instructions: str = ""
    # Seconds to wait for the rest of an album before answering it as one turn.
    album_wait: float = Field(default=1.5, ge=0, le=30)
    # How many times a newer message that combines with it (or an edit) may
    # restart a turn that has not sent anything yet. 0 disables debouncing.
    debounce_max_restarts: int = Field(default=3, ge=0, le=20)
    # Reaction observation. Telegram delivers user reaction changes only in
    # chats where the bot is an administrator, and never for reactions set by
    # bots. Anonymous reaction-count snapshots are grouped and delayed by
    # Telegram; both kinds are recorded as silent context events.
    observe_reactions: bool = True
    observe_reaction_counts: bool = True
    default_svg_size: int = Field(default=250, ge=16, le=2048)
    # External SVG tools. Empty uses the current Python environment or PATH.
    usvg_path: str = ""
    resvg_path: str = ""

    admin_usernames: Annotated[list[str], NoDecode] = ["ex0dus"]
    # Telegram user IDs, for admins whose account has no username and to keep
    # access when a username changes. Both allowlists are checked.
    admin_user_ids: Annotated[list[int], NoDecode] = []

    streaming_cursor: str = "🦙"
    streaming_interval_sec: float = Field(default=0.7, ge=0)
    streaming_chunk_size: int = Field(default=150, ge=0)
    # Native live drafts are private-chat only and are replaced by the final
    # message. Groups keep edit streaming, paced below Telegram's edit limits.
    streaming_drafts: bool = True
    # Safety floors for preview edits. Telegram shares edit and send limits, so
    # a faster preview would spend the chat's message budget and earn 429s.
    streaming_private_min_interval_sec: float = Field(default=1.0, ge=0)
    streaming_group_min_interval_sec: float = Field(default=4.0, ge=0)
    # Live drafts have their own per-peer limits (20/5s and 40/30s).
    streaming_draft_interval_sec: float = Field(default=2.0, ge=0)
    # Render model markdown as Telegram entities (bold, code, lists, quotes).
    markdown: bool = True
    # Inline action buttons under agent replies. The model decides when to offer
    # them with offer_actions; False removes the tool and any buttons entirely.
    reply_buttons: bool = True
    # At the cap the registry evicts spent keyboards first, then the oldest live one.
    interaction_ttl_sec: int = Field(default=86400, ge=MIN_INTERACTION_TTL_SEC, le=172800)
    interaction_max: int = Field(default=512, ge=1, le=10000)
    # Per-chat, per-user cooldown between button presses; 0 disables it.
    interaction_cooldown_sec: float = Field(default=2.0, ge=0, le=60)

    # Skills are named instruction bundles persisted per user or group. Pending
    # approval drafts are stored separately and never active until confirmed.
    # False disables the feature completely (commands, imports, approval cards,
    # model tools and catalog) without deleting saved skills or pending drafts.
    skills_enabled: bool = True
    skills_max_per_scope: int = Field(default=20, ge=1, le=100)
    skill_description_max_chars: int = Field(default=240, ge=40, le=500)
    skill_body_max_chars: int = Field(default=3000, ge=100, le=3300)
    skill_proposal_ttl_sec: int = Field(default=86400, ge=MIN_INTERACTION_TTL_SEC, le=172800)
    skill_proposal_max: int = Field(default=128, ge=1, le=2000)

    ollama_url: str = Field(
        default="http://localhost:11434",
        validation_alias=AliasChoices("OLLAMA_URL", "SECTOR_AI_OLLAMA_URL"),
    )
    llm_provider: str = "ollama"
    openai_base_url: str = "http://localhost:11434/v1"
    openai_api_key: SecretStr = SecretStr("")
    # Some compatible endpoints silently ignore max_completion_tokens.
    openai_output_token_parameter: Literal["max_completion_tokens", "max_tokens"] = "max_completion_tokens"

    llm_timeout: float = Field(
        default=200.0,
        gt=0,
        validation_alias=AliasChoices("SECTOR_AI_LLM_TIMEOUT", "SECTOR_AI_OLLAMA_TIMEOUT"),
    )
    llm_headers: dict[str, str] = Field(
        default={},
        validation_alias=AliasChoices("SECTOR_AI_LLM_HEADERS", "SECTOR_AI_OLLAMA_HEADERS"),
    )
    llm_disallowed_models: Annotated[list[str], NoDecode] = Field(
        default=[],
        validation_alias=AliasChoices("SECTOR_AI_LLM_DISALLOWED_MODELS", "SECTOR_AI_OLLAMA_DISALLOWED_MODELS"),
    )

    # Prompt caching is backend-specific. "auto" applies controls only for
    # endpoints that are known to accept them; self-hosted compatible servers
    # keep their own prefix cache and are never sent vendor-only fields.
    prompt_cache_mode: str = "auto"
    prompt_cache_key_prefix: str = "sector-ai"
    prompt_cache_retention: str = ""
    prompt_cache_ttl: str = ""
    # Ask OpenAI-compatible endpoints to include token usage in stream chunks.
    # Off by default because older local servers reject stream_options.
    stream_usage: bool = False

    # A single bounded tool-calling agent. Explicit commands remain available
    # when autonomous tools are disabled or unsupported by the selected model.
    agent_tools_enabled: bool = True
    # Tool names the model is never offered, built-in or MCP, e.g.
    # "inspect_source". Explicit commands such as /svg keep working.
    disabled_tools: Annotated[list[str], NoDecode] = []
    agent_max_tool_calls: int = Field(default=6, ge=1, le=30)
    agent_max_iterations: int = Field(default=8, ge=1, le=40)
    agent_timeout: float = Field(default=240.0, gt=0)
    tool_timeout: float = Field(default=90.0, gt=0)
    tool_result_max_chars: int = Field(default=16000, ge=1024, le=100000)
    # Artifact delivery is bounded separately from the ordinary prompt excerpt.
    code_max_source_chars: int = Field(default=64000, ge=1, le=100000)
    svg_max_source_chars: int = Field(default=32000, ge=1, le=100000)
    html_max_source_chars: int = Field(default=64000, ge=1, le=100000)
    # Zero disables source retention altogether; positive values cap only the excerpt.
    artifact_history_max_chars: int = Field(default=4096, ge=0, le=16000)
    # The send_file tool delivers generated CSV/TSV/JSON/Markdown/text; this
    # caps the content one call may carry, in characters.
    send_file_max_chars: int = Field(default=50000, ge=1024, le=1000000)
    mcp_config: str = ""
    autoreply_history_messages: int = Field(default=8, ge=0, le=50)
    autoreply_context_tokens: int = Field(default=1536, ge=256, le=8192)

    # Context compaction. A zero context_length means auto-detect from the
    # server, falling back to a conservative default when it advertises none.
    context_length: int = Field(default=0, ge=0)
    compaction_enabled: bool = True
    compaction_threshold: float = Field(default=0.75, gt=0, le=1)
    compaction_keep_messages: int = Field(default=8, ge=1)
    #: 0 means no hard message cap: the token guardrail and compaction decide.
    compaction_max_messages: int = Field(default=500, ge=0)
    compaction_summary_max_chars: int = Field(default=4000, ge=200)
    compaction_disable_reasoning: bool = False
    compaction_max_output_tokens: int = Field(default=0, ge=0)

    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    system_prompts: SystemPrompts = Field(default_factory=SystemPrompts)

    log_level: str = "INFO"
    log_prompts: bool = True

    def generation_for(self, surface: GenerationSurface) -> GenerationControls:
        controls = getattr(self.generation, surface)
        if surface != "compaction":
            return controls
        # Retain the earlier flat settings for any field not set in the profile.
        legacy = {}
        if controls.reasoning is None and self.compaction_disable_reasoning:
            legacy["reasoning"] = "off"
        if controls.max_output_tokens is None and self.compaction_max_output_tokens:
            legacy["max_output_tokens"] = self.compaction_max_output_tokens
        return controls.model_copy(update=legacy) if legacy else controls

    @field_validator("admin_usernames", "llm_disallowed_models", mode="before")
    @classmethod
    def _list_fields(cls, value: object) -> object:
        return _split_list(value)

    @field_validator("disabled_tools", mode="before")
    @classmethod
    def _tool_names(cls, value: object) -> object:
        items = _split_list(value)
        if not isinstance(items, (list, tuple)):
            return items
        names = []
        for item in items:
            if not isinstance(item, str):
                raise ValueError(f"must be a tool name, got {item!r}")
            name = item.strip()
            if name and name not in names:
                names.append(name)
        return names

    @field_validator("admin_user_ids", mode="before")
    @classmethod
    def _user_id_fields(cls, value: object) -> object:
        items = _split_list(value)
        if not isinstance(items, (list, tuple)):
            return items
        identifiers = []
        for item in items:
            if isinstance(item, bool) or not isinstance(item, (int, str)):
                raise ValueError(f"must be a Telegram user ID, got {item!r}")
            try:
                identifier = int(str(item).strip())
            except ValueError:
                raise ValueError(f"must be a Telegram user ID, got {item!r}") from None
            if identifier <= 0:
                raise ValueError(f"must be a positive Telegram user ID, got {identifier}")
            identifiers.append(identifier)
        return identifiers

    @field_validator("llm_provider")
    @classmethod
    def _llm_provider(cls, value: str) -> str:
        provider = value.strip().lower()
        if not provider:
            return "ollama"
        if provider not in LLM_PROVIDERS:
            raise ValueError(f"must be one of {', '.join(LLM_PROVIDERS)}")
        return provider

    @field_validator("log_level")
    @classmethod
    def _log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in LOG_LEVELS:
            raise ValueError(f"must be one of {', '.join(LOG_LEVELS)}")
        return level

    @field_validator("prompt_cache_mode")
    @classmethod
    def _prompt_cache_mode(cls, value: str) -> str:
        mode = value.strip().lower()
        if mode not in PROMPT_CACHE_MODES:
            raise ValueError(f"must be one of {', '.join(PROMPT_CACHE_MODES)}")
        return mode

    @field_validator("prompt_cache_retention")
    @classmethod
    def _prompt_cache_retention(cls, value: str) -> str:
        retention = value.strip()
        if retention not in PROMPT_CACHE_RETENTION:
            raise ValueError(f"must be empty or one of {', '.join(PROMPT_CACHE_RETENTION[1:])}")
        return retention

    @field_validator("prompt_cache_ttl")
    @classmethod
    def _prompt_cache_ttl(cls, value: str) -> str:
        ttl = value.strip()
        if ttl not in PROMPT_CACHE_TTL:
            raise ValueError(f"must be empty or one of {', '.join(PROMPT_CACHE_TTL[1:])}")
        return ttl

    @property
    def image_edit_enabled(self) -> bool:
        return bool(self.image_edit_workflow or self.image_edit_openai_enabled)

    @field_validator("image_generation_provider", "image_generation_response_format", mode="before")
    @classmethod
    def _image_generation_option(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator(
        "image_generation_base_url", "image_generation_workflow", "image_generation_model", "image_edit_workflow"
    )
    @classmethod
    def _image_generation_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("image_generation_size")
    @classmethod
    def _image_generation_size(cls, value: str) -> str:
        size = value.strip().lower()
        if size:
            if not re.fullmatch(r"[1-9][0-9]{0,4}x[1-9][0-9]{0,4}", size):
                raise ValueError("SECTOR_AI_IMAGE_GENERATION_SIZE must be WIDTHxHEIGHT, e.g. 1024x1024")
            width, height = map(int, size.split("x"))
            if width * height > MAX_GENERATED_PIXELS:
                raise ValueError(f"SECTOR_AI_IMAGE_GENERATION_SIZE must be at most {MAX_GENERATED_PIXELS} pixels")
        return size

    @model_validator(mode="after")
    def _image_generation(self) -> "Settings":
        if self.image_edit_workflow and self.image_generation_provider != "comfyui":
            raise ValueError("SECTOR_AI_IMAGE_EDIT_WORKFLOW requires the ComfyUI provider")
        if self.image_edit_openai_enabled and self.image_generation_provider != "openai":
            raise ValueError("SECTOR_AI_IMAGE_EDIT_OPENAI_ENABLED requires the OpenAI provider")
        if not self.image_generation_provider:
            return self
        url = self.image_generation_base_url
        try:
            parsed = urlsplit(url)
            valid = (
                parsed.scheme in {"http", "https"}
                and parsed.hostname
                and parsed.port != 0
                and parsed.username is None
                and not re.search(r"[\s\\?#]", url)
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError(
                "SECTOR_AI_IMAGE_GENERATION_BASE_URL must be an HTTP(S) base URL without credentials or query"
            )
        if self.image_generation_provider == "comfyui":
            if self.image_generation_model or self.image_generation_response_format:
                raise ValueError("SECTOR_AI_IMAGE_GENERATION_MODEL and RESPONSE_FORMAT are only for OpenAI")
            if not self.image_generation_workflow:
                raise ValueError("SECTOR_AI_IMAGE_GENERATION_WORKFLOW is required for ComfyUI")
        else:
            if self.image_generation_workflow:
                raise ValueError("SECTOR_AI_IMAGE_GENERATION_WORKFLOW is only for ComfyUI")
            if not self.image_generation_model:
                raise ValueError("SECTOR_AI_IMAGE_GENERATION_MODEL is required for OpenAI")
        return self

    @field_validator("speech_format")
    @classmethod
    def _speech_format(cls, value: str) -> str:
        audio_format = value.strip().lower()
        if not audio_format:
            return "opus"
        if audio_format not in SPEECH_FORMATS:
            raise ValueError(f"must be one of {', '.join(SPEECH_FORMATS)}")
        return audio_format

    @field_validator("speech_voice")
    @classmethod
    def _speech_voice(cls, value: str) -> str:
        return value.strip() or "alloy"

    @model_validator(mode="after")
    def _require_speech_model(self) -> "Settings":
        # A configured endpoint without a model would fail on every request;
        # refuse to start instead, unlike an empty endpoint, which disables
        # speech deliberately.
        if self.speech_base_url.strip() and not self.speech_model.strip():
            raise ValueError("SECTOR_AI_SPEECH_MODEL must be set when SECTOR_AI_SPEECH_BASE_URL is configured")
        return self

    @model_validator(mode="after")
    def _native_ollama_reasoning_levels(self) -> "Settings":
        if self.llm_provider == "ollama":
            for surface, controls in self.generation:
                if controls.reasoning in {"minimal", "xhigh"}:
                    raise ValueError(
                        f"SECTOR_AI_GENERATION__{surface.upper()}__REASONING={controls.reasoning} "
                        "is not a native Ollama reasoning level; use low, medium, or high"
                    )
        return self

    @model_validator(mode="after")
    def _bounded_photo_memory(self) -> "Settings":
        # Only native mode keeps pixels: describe mode replaces them with text
        # and off mode stores a marker, so neither can grow without a cap.
        if self.image_max_attached == 0 and not self.compaction_enabled and self.default_model_vision:
            raise ValueError(
                "SECTOR_AI_IMAGE_MAX_ATTACHED=0 (no cap) needs compaction enabled in native photo mode; "
                "otherwise attached photos are never released"
            )
        if self.compaction_max_messages == 0 and not self.compaction_enabled:
            raise ValueError(
                "SECTOR_AI_COMPACTION_MAX_MESSAGES=0 (no cap) needs compaction enabled; "
                "otherwise history is never released"
            )
        return self

    @model_validator(mode="after")
    def _require_token(self) -> "Settings":
        if not self.telegram_bot_token.get_secret_value().strip():
            raise ValueError("TELEGRAM_BOT_TOKEN (or SECTOR_AI_TELEGRAM_BOT_TOKEN) must be set")
        return self
