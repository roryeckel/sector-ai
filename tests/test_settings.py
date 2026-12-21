"""Tests for the environment-driven settings.

``_env_file=None`` is passed wherever a test is not specifically about
``.env`` files so a developer's local configuration cannot leak in.
"""

import pytest
from pydantic import ValidationError

from sector_ai.prompts import DEFAULT_SYSTEM_PROMPT, SVG_SYSTEM_PROMPT, VISION_SYSTEM_PROMPT
from sector_ai.settings import Settings

TOKEN = "123:test-token"


def env_only(**env):
    """Build settings from the environment alone (plus the given token)."""
    return Settings(_env_file=None, telegram_bot_token=env.pop("telegram_bot_token", TOKEN), **env)


def test_defaults_match_the_shipped_configuration(make_settings):
    settings = make_settings()

    assert settings.default_model == "llama3.2-vision:11b-instruct-fp16"
    assert settings.vision_model == ""
    assert settings.default_model_vision is True
    assert settings.image_max_side == 1280
    assert settings.image_history_limit == 4
    assert settings.image_max_attached == 32
    assert settings.image_patch_px == 28
    assert settings.album_wait == 1.5
    assert settings.default_svg_size == 250
    assert settings.admin_usernames == ["ex0dus"]
    assert settings.admin_user_ids == []
    assert settings.streaming_cursor == "🦙"
    assert settings.streaming_interval_sec == 0.7
    assert settings.streaming_chunk_size == 150
    assert settings.ollama_url == "http://localhost:11434"
    assert settings.llm_provider == "ollama"
    assert settings.openai_base_url == "http://localhost:11434/v1"
    assert settings.openai_api_key.get_secret_value() == ""
    assert settings.openai_output_token_parameter == "max_completion_tokens"
    assert settings.llm_timeout == 200.0
    assert settings.llm_headers == {}
    assert settings.llm_disallowed_models == []
    assert settings.log_level == "INFO"
    assert settings.log_prompts is True
    assert settings.speech_base_url == ""
    assert settings.speech_api_key.get_secret_value() == ""
    assert settings.speech_model == ""
    assert settings.speech_voice == "alloy"
    assert settings.speech_format == "opus"
    assert settings.speech_timeout == 60.0
    assert settings.speech_max_chars == 2000
    assert settings.speech_instructions == ""
    assert settings.system_prompts.default == DEFAULT_SYSTEM_PROMPT
    assert settings.system_prompts.svg == SVG_SYSTEM_PROMPT
    assert settings.system_prompts.vision == VISION_SYSTEM_PROMPT


def test_streaming_defaults_match_the_shipped_configuration():
    settings = env_only()

    assert settings.streaming_drafts is True
    assert settings.streaming_private_min_interval_sec == 1.0
    assert settings.streaming_group_min_interval_sec == 4.0
    assert settings.streaming_draft_interval_sec == 2.0
    assert settings.reply_buttons is True
    assert settings.interaction_ttl_sec == 86400
    assert settings.interaction_max == 512
    assert settings.interaction_cooldown_sec == 2.0


def test_skills_are_enabled_by_default_and_can_be_disabled(monkeypatch):
    monkeypatch.delenv("SECTOR_AI_SKILLS_ENABLED", raising=False)
    assert env_only().skills_enabled is True

    monkeypatch.setenv("SECTOR_AI_SKILLS_ENABLED", "false")

    assert env_only().skills_enabled is False


def test_streaming_transport_can_be_configured(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_STREAMING_DRAFTS", "false")
    monkeypatch.setenv("SECTOR_AI_STREAMING_PRIVATE_MIN_INTERVAL_SEC", "2.5")
    monkeypatch.setenv("SECTOR_AI_STREAMING_GROUP_MIN_INTERVAL_SEC", "6")
    monkeypatch.setenv("SECTOR_AI_STREAMING_DRAFT_INTERVAL_SEC", "3")

    settings = env_only()

    assert settings.streaming_drafts is False
    assert settings.streaming_private_min_interval_sec == 2.5
    assert settings.streaming_group_min_interval_sec == 6.0
    assert settings.streaming_draft_interval_sec == 3.0


def test_generation_overrides_load_from_nested_environment_variables(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_LLM_PROVIDER", "openai")
    monkeypatch.setenv("SECTOR_AI_GENERATION__CHAT__REASONING", "low")
    monkeypatch.setenv("SECTOR_AI_GENERATION__CHAT__TIMEOUT", "12.5")
    monkeypatch.setenv("SECTOR_AI_GENERATION__SVG__REASONING", "xhigh")
    monkeypatch.setenv("SECTOR_AI_GENERATION__SVG__MAX_OUTPUT_TOKENS", "4096")

    settings = env_only()

    assert settings.generation_for("chat").reasoning == "low"
    assert settings.generation_for("chat").timeout == 12.5
    assert settings.generation_for("chat").max_output_tokens is None
    assert settings.generation_for("svg").max_output_tokens == 4096
    assert settings.generation_for("svg").reasoning == "xhigh"
    assert settings.generation_for("html").timeout is None


def test_compaction_profiles_override_legacy_values_per_field(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_COMPACTION_DISABLE_REASONING", "true")
    monkeypatch.setenv("SECTOR_AI_COMPACTION_MAX_OUTPUT_TOKENS", "1536")
    monkeypatch.setenv("SECTOR_AI_GENERATION__COMPACTION__REASONING", "default")
    monkeypatch.setenv("SECTOR_AI_GENERATION__COMPACTION__TIMEOUT", "45")

    controls = env_only().generation_for("compaction")
    assert (controls.reasoning, controls.max_output_tokens, controls.timeout) == ("default", 1536, 45)

    monkeypatch.setenv("SECTOR_AI_GENERATION__COMPACTION__MAX_OUTPUT_TOKENS", "0")
    assert env_only().generation_for("compaction").max_output_tokens == 0


def test_openai_output_token_parameter_loads_from_environment(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_OPENAI_OUTPUT_TOKEN_PARAMETER", "max_tokens")

    assert env_only().openai_output_token_parameter == "max_tokens"


@pytest.mark.parametrize(
    "generation",
    [
        {"poll": {"timeout": 2}},
        {"svg": {"max_output_tokens": -1}},
        {"chat": {"reasoning": "maybe"}},
        {"code": {"timeout": 0}},
        {"compaction": {"timeout": float("inf")}},
    ],
)
def test_invalid_generation_settings_are_rejected(generation):
    with pytest.raises(ValidationError):
        env_only(generation=generation)


def test_native_ollama_rejects_reasoning_levels_outside_its_protocol():
    with pytest.raises(ValidationError, match="SECTOR_AI_GENERATION__SVG__REASONING=xhigh"):
        env_only(llm_provider="ollama", generation={"svg": {"reasoning": "xhigh"}})


def test_token_is_secret_and_hidden_from_repr(make_settings):
    settings = make_settings()

    assert settings.telegram_bot_token.get_secret_value() == "123:test-token"
    assert "123:test-token" not in repr(settings)


def test_bare_token_variable_is_accepted(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "111:bare")
    monkeypatch.delenv("SECTOR_AI_TELEGRAM_BOT_TOKEN", raising=False)

    assert Settings(_env_file=None).telegram_bot_token.get_secret_value() == "111:bare"


def test_prefixed_token_variable_is_accepted(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setenv("SECTOR_AI_TELEGRAM_BOT_TOKEN", "222:prefixed")

    assert Settings(_env_file=None).telegram_bot_token.get_secret_value() == "222:prefixed"


def test_missing_token_is_rejected(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("SECTOR_AI_TELEGRAM_BOT_TOKEN", raising=False)

    with pytest.raises(ValidationError, match="TELEGRAM_BOT_TOKEN"):
        Settings(_env_file=None)


def test_empty_token_is_rejected(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "   ")

    with pytest.raises(ValidationError, match="TELEGRAM_BOT_TOKEN"):
        Settings(_env_file=None)


def test_prefixed_variables_override_defaults(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_DEFAULT_MODEL", "env-model")
    monkeypatch.setenv("SECTOR_AI_STREAMING_INTERVAL_SEC", "2.5")
    monkeypatch.setenv("SECTOR_AI_LLM_TIMEOUT", "12.5")

    settings = env_only()

    assert settings.default_model == "env-model"
    assert settings.streaming_interval_sec == 2.5
    assert settings.llm_timeout == 12.5


def test_bare_ollama_url_is_accepted(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434")

    assert env_only().ollama_url == "http://ollama:11434"


def test_init_values_beat_the_environment(monkeypatch):
    """The CLI passes values as init kwargs and must win over the environment."""
    monkeypatch.setenv("SECTOR_AI_DEFAULT_MODEL", "env-model")

    settings = env_only(default_model="cli-model")

    assert settings.default_model == "cli-model"


def test_admin_usernames_accepts_comma_separated(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_ADMIN_USERNAMES", "alice, bob ,carol")

    assert env_only().admin_usernames == ["alice", "bob", "carol"]


def test_admin_usernames_accepts_json_list(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_ADMIN_USERNAMES", '["alice", "bob"]')

    assert env_only().admin_usernames == ["alice", "bob"]


def test_admin_usernames_accepts_empty_string(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_ADMIN_USERNAMES", "")

    assert env_only().admin_usernames == []


def test_admin_usernames_accepts_an_init_list(make_settings):
    assert make_settings(admin_usernames=["solo"]).admin_usernames == ["solo"]


def test_admin_usernames_rejects_broken_json(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_ADMIN_USERNAMES", '["alice"')

    with pytest.raises(ValidationError):
        env_only()


def test_admin_user_ids_accepts_comma_separated(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_ADMIN_USER_IDS", "111, 222 ,333")

    assert env_only().admin_user_ids == [111, 222, 333]


def test_admin_user_ids_accepts_json_list(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_ADMIN_USER_IDS", "[111, 222]")

    assert env_only().admin_user_ids == [111, 222]


def test_admin_user_ids_accepts_empty_string(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_ADMIN_USER_IDS", "")

    assert env_only().admin_user_ids == []


def test_admin_user_ids_accepts_an_init_list(make_settings):
    assert make_settings(admin_user_ids=[111]).admin_user_ids == [111]


def test_admin_user_ids_rejects_non_numeric(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_ADMIN_USER_IDS", "111,manoli")

    with pytest.raises(ValidationError):
        env_only()


def test_admin_user_ids_rejects_negative(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_ADMIN_USER_IDS", "-5")

    with pytest.raises(ValidationError):
        env_only()


def test_disallowed_models_accepts_comma_separated(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_LLM_DISALLOWED_MODELS", "big:latest,huge:latest")

    assert env_only().llm_disallowed_models == ["big:latest", "huge:latest"]


def test_old_ollama_names_still_work(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_OLLAMA_TIMEOUT", "12")
    monkeypatch.setenv("SECTOR_AI_OLLAMA_HEADERS", '{"X-Test": "yes"}')
    monkeypatch.setenv("SECTOR_AI_OLLAMA_DISALLOWED_MODELS", "big:latest")

    settings = env_only()

    assert settings.llm_timeout == 12.0
    assert settings.llm_headers == {"X-Test": "yes"}
    assert settings.llm_disallowed_models == ["big:latest"]


def test_provider_defaults_to_ollama(make_settings):
    assert make_settings().llm_provider == "ollama"


def test_provider_accepts_openai(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_LLM_PROVIDER", "OpenAI")

    assert env_only().llm_provider == "openai"


def test_blank_provider_defaults_to_ollama(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_LLM_PROVIDER", "  ")

    assert env_only().llm_provider == "ollama"


def test_invalid_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_LLM_PROVIDER", "anthropic")

    with pytest.raises(ValidationError, match="must be one of"):
        env_only()


def test_openai_endpoint_and_key(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_OPENAI_BASE_URL", "http://lmstudio:1234/v1")
    monkeypatch.setenv("SECTOR_AI_OPENAI_API_KEY", "sk-test")

    settings = env_only()

    assert settings.openai_base_url == "http://lmstudio:1234/v1"
    assert settings.openai_api_key.get_secret_value() == "sk-test"


def test_nested_system_prompt_override(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_SYSTEM_PROMPTS__SVG", "draw only squares")

    settings = env_only()

    assert settings.system_prompts.svg == "draw only squares"
    assert settings.system_prompts.default == DEFAULT_SYSTEM_PROMPT


def test_headers_are_json(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_LLM_HEADERS", '{"Authorization": "Bearer x"}')

    assert env_only().llm_headers == {"Authorization": "Bearer x"}


def test_log_level_is_upper_cased(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_LOG_LEVEL", "debug")

    assert env_only().log_level == "DEBUG"


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("false", False)])
def test_log_prompts_reads_the_environment(monkeypatch, value, expected):
    monkeypatch.setenv("SECTOR_AI_LOG_PROMPTS", value)
    assert env_only().log_prompts is expected


def test_invalid_log_level_is_rejected(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_LOG_LEVEL", "LOUD")

    with pytest.raises(ValidationError, match="must be one of"):
        env_only()


@pytest.mark.parametrize(
    "overrides",
    [
        {"streaming_interval_sec": -1},
        {"streaming_chunk_size": -1},
        {"llm_timeout": 0},
        {"default_svg_size": 1},
        {"default_svg_size": 4096},
        {"interaction_ttl_sec": 59},
        {"interaction_ttl_sec": 604801},
        {"interaction_max": 0},
        {"interaction_max": 10001},
        {"interaction_cooldown_sec": -1},
        {"interaction_cooldown_sec": 61},
    ],
)
def test_out_of_range_values_are_rejected(make_settings, overrides):
    with pytest.raises(ValidationError):
        make_settings(**overrides)


def test_dotenv_file_is_read(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("SECTOR_AI_TELEGRAM_BOT_TOKEN", raising=False)
    (tmp_path / ".env").write_text("TELEGRAM_BOT_TOKEN=333:dotenv\nSECTOR_AI_DEFAULT_MODEL=dotenv-model\n")

    settings = Settings()

    assert settings.telegram_bot_token.get_secret_value() == "333:dotenv"
    assert settings.default_model == "dotenv-model"


def test_environment_beats_dotenv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("SECTOR_AI_DEFAULT_MODEL=dotenv-model\n")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("SECTOR_AI_DEFAULT_MODEL", "env-model")

    assert Settings().default_model == "env-model"


def test_unknown_variables_are_ignored(monkeypatch):
    monkeypatch.setenv("SECTOR_AI_NOT_A_SETTING", "whatever")

    assert env_only().default_model == "llama3.2-vision:11b-instruct-fp16"


def test_uncapped_photos_need_compaction_only_in_native_mode(make_settings):
    settings = make_settings(
        image_max_attached=0, compaction_enabled=False, default_model_vision=False, vision_model="eyes"
    )

    assert settings.image_max_attached == 0


def test_zero_message_cap_is_allowed_with_compaction(make_settings):
    settings = make_settings(compaction_max_messages=0)

    assert settings.compaction_max_messages == 0


def test_zero_message_cap_requires_compaction(make_settings):
    import pytest

    with pytest.raises(ValueError, match="COMPACTION_MAX_MESSAGES=0"):
        make_settings(compaction_max_messages=0, compaction_enabled=False)


def test_invalid_cache_settings_are_rejected_before_startup(make_settings):
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        make_settings(prompt_cache_mode="sometimes")
    with pytest.raises(ValidationError):
        make_settings(prompt_cache_retention="1h")


def test_speech_format_is_case_insensitive_and_validated(make_settings):
    import pytest
    from pydantic import ValidationError

    assert make_settings(speech_format="MP3").speech_format == "mp3"
    assert make_settings(speech_format="  ").speech_format == "opus"
    for audio_format in ("opus", "mp3", "aac", "flac", "wav", "pcm"):
        assert make_settings(speech_format=audio_format).speech_format == audio_format
    with pytest.raises(ValidationError, match="must be one of"):
        make_settings(speech_format="ogg")


def test_speech_voice_defaults_when_blank(make_settings):
    assert make_settings(speech_voice="  ").speech_voice == "alloy"
    assert make_settings(speech_voice="af_heart").speech_voice == "af_heart"


def test_speech_bounds_are_enforced(make_settings):
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        make_settings(speech_timeout=0)
    with pytest.raises(ValidationError):
        make_settings(speech_timeout=601)
    with pytest.raises(ValidationError):
        make_settings(speech_max_chars=0)
    with pytest.raises(ValidationError):
        make_settings(speech_max_chars=4097)


def test_speech_model_is_required_once_the_endpoint_is_configured(make_settings):
    import pytest
    from pydantic import ValidationError

    settings = make_settings(speech_base_url="https://speak.example/v1", speech_model="kokoro")
    assert settings.speech_model == "kokoro"
    with pytest.raises(ValidationError, match="SECTOR_AI_SPEECH_MODEL"):
        make_settings(speech_base_url="https://speak.example/v1")
    # An empty endpoint still disables speech without a model.
    assert make_settings(speech_base_url="", speech_model="").speech_model == ""
