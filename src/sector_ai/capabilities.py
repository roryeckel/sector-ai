"""Generation, validation and delivery shared by commands and autonomous tools."""

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from PIL import Image
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from telegram import Poll
from telegram.constants import FileSizeLimit, PollLimit
from telegram.error import (
    BadRequest,
    ChatMigrated,
    Conflict,
    Forbidden,
    InvalidToken,
    NetworkError,
    RetryAfter,
    TelegramError,
)

from .artifacts import (
    ARTIFACT_SOURCE,
    ArtifactSource,
    artifact_source_fields,
    html_filename,
    reply_artifact,
    retain_artifact,
    split_filename_header,
    unfence_code,
)
from .chat_events import record_poll_closed
from .chat_metadata import (
    instruction_messages,
    message_metadata,
    metadata_pair,
    render_prompt_message,
    strip_internal_envelope,
)
from .debounce import commit_before_external_effect, commit_durably
from .documents import flatten_name_text
from .errors import UserFacingError
from .gifs import find_ffmpeg
from .history import plain_history
from .image_editing import ImageHistory, ImageSource, resolve_image
from .image_generation import GeneratedImage, ImageGenerationError, image_generator
from .images import image_mode
from .interactions import reply_delivered, request_attach_to_delivered
from .interactions import set_pending_actions as stage_pending_actions
from .message_text import message_refused, message_text, output_was_truncated
from .poll_tracking import find_open_poll, track_delivered_poll
from .prompts import STICKER_ART_DIRECTION
from .reactions import reaction_tool
from .source import inspect_source_tool, source_root
from .speech import (
    VOICE_COMPATIBLE_FORMATS,
    SpeechAudio,
    SpeechError,
    convert_to_voice,
    pcm_to_wav,
    speech_enabled,
    speech_filename,
    synthesize,
)
from .stickers import MAX_STICKER_SIDE, describe_sticker, resolve_sticker, sticker_image, sticker_media_record
from .storage.hooks import persist
from .svg_render import SvgRendererUnavailable, render_svg_png, resolve_svg_tools, search_svg_fonts
from .svg_render import validate_svg as validate_svg
from .tools import EXTERNAL, NONE, TELEGRAM, AgentTool
from .usage import record_usage

logger = logging.getLogger(__name__)


class PollContent(BaseModel):
    """One Telegram poll or quiz: the content plus the settings it is sent with."""

    question: str = Field(min_length=1, max_length=PollLimit.MAX_QUESTION_LENGTH)
    options: list[str] = Field(min_length=PollLimit.MIN_OPTION_NUMBER, max_length=PollLimit.MAX_OPTION_NUMBER)
    quiz: bool = Field(default=False, description="True for a quiz poll with correct options")
    correct_option_ids: list[int] = Field(
        default_factory=list,
        max_length=PollLimit.MAX_OPTION_NUMBER,
        description="0-based indexes of the correct options; required for quiz mode",
    )
    allows_multiple_answers: bool = False
    explanation: str | None = Field(default=None, max_length=PollLimit.MAX_EXPLANATION_LENGTH)
    description: str | None = Field(default=None, max_length=PollLimit.MAX_DESCRIPTION_CHARACTERS)
    shuffle_options: bool = False
    open_period: int | None = Field(default=None, ge=PollLimit.MIN_OPEN_PERIOD, le=PollLimit.MAX_OPEN_PERIOD)
    close_date: datetime | None = None

    @field_validator("explanation")
    @classmethod
    def _limit_explanation_line_feeds(cls, value):
        if value and value.count("\n") > PollLimit.MAX_EXPLANATION_LINE_FEEDS:
            raise ValueError(f"Poll explanations allow at most {PollLimit.MAX_EXPLANATION_LINE_FEEDS} line feeds.")
        return value

    @field_validator("close_date")
    @classmethod
    def _normalize_close_date(cls, value, info):
        if value is None:
            return None
        value = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
        remaining = (value - datetime.now(UTC)).total_seconds()
        if bool(info.context and info.context.get("relaxed_time")):
            # Revalidation of already-validated content: the close time may
            # legitimately have drifted under the 5-second floor while the
            # poll was generated; only a past close is impossible.
            if remaining <= 0:
                raise ValueError("A poll close_date must still be in the future.")
        elif not PollLimit.MIN_OPEN_PERIOD <= remaining <= PollLimit.MAX_OPEN_PERIOD:
            raise ValueError("A poll close_date must be 5 seconds to 30 days in the future.")
        return value

    @model_validator(mode="after")
    def _validate_quiz_fields(self):
        ids = sorted(set(self.correct_option_ids))
        if ids != self.correct_option_ids:
            self.correct_option_ids = ids
        if any(not 0 <= identifier < len(self.options) for identifier in self.correct_option_ids):
            raise ValueError("Poll correct_option_ids must be indexes of the poll options.")
        if self.correct_option_ids and not self.quiz:
            self.quiz = True
        if self.quiz and not self.correct_option_ids:
            raise ValueError("A quiz poll needs at least one correct_option_id.")
        if self.explanation and not self.quiz:
            raise ValueError("A poll explanation requires quiz mode (correct_option_ids).")
        if len(self.correct_option_ids) > 1:
            # Several correct options are only votable when the poll allows
            # multiple answers (Bot API: allowed for quizzes).
            self.allows_multiple_answers = True
        if self.open_period is not None and self.close_date is not None:
            raise ValueError("A poll cannot have both open_period and close_date.")
        return self

    def validate_options(self):
        if any(not option.strip() or len(option) > PollLimit.MAX_OPTION_LENGTH for option in self.options):
            raise ValueError("Poll options must be nonempty and within Telegram's length limit.")
        return self

    def telegram_kwargs(self) -> dict:
        """The reply_poll keyword arguments this content implies; unset fields stay out."""
        kwargs = {}
        if self.quiz:
            kwargs["type"] = Poll.QUIZ
            kwargs["correct_option_ids"] = list(self.correct_option_ids)
        if self.allows_multiple_answers:
            kwargs["allows_multiple_answers"] = True
        if self.shuffle_options:
            kwargs["shuffle_options"] = True
        if self.description:
            kwargs["description"] = self.description
        if self.quiz and self.explanation:
            kwargs["explanation"] = self.explanation
        if self.open_period is not None:
            kwargs["open_period"] = self.open_period
        elif self.close_date is not None:
            kwargs["close_date"] = self.close_date
        return kwargs


class TopicContent(BaseModel):
    title: str = Field(
        description=f"A short title about the chat topics, at most {PollLimit.MAX_QUESTION_LENGTH} characters"
    )
    topics: list[str] = Field(
        description=(
            f"{PollLimit.MIN_OPTION_NUMBER} to {PollLimit.MAX_OPTION_NUMBER} short topics discussed in the chat, "
            f"each at most {PollLimit.MAX_OPTION_LENGTH} characters"
        )
    )

    def as_poll(self) -> "PollContent":
        """Fit Telegram's limits instead of failing on a long title or a busy chat."""
        topics = [topic.strip()[: PollLimit.MAX_OPTION_LENGTH] for topic in self.topics if topic.strip()]
        topics = list(dict.fromkeys(topics))[: PollLimit.MAX_OPTION_NUMBER]
        title = (self.title.strip() or "Topics")[: PollLimit.MAX_QUESTION_LENGTH]
        return PollContent(question=title, options=topics)


@dataclass
class GeneratedOutput:
    kind: str
    content: dict
    caption: str
    png: BytesIO | None = None


# A delivered result is already on screen. Say so in the receipt, so the next
# model step does not restate content the user can see. Reactions carry a
# similar note. Other tools' results are private and must be relayed instead.
#: The document's caption: none, the file name says enough. Never the request
#: itself: in the agent path that is written by the model and may hold raw HTML
#: or instructions.
HTML_CAPTION = ""
SVG_PNG_FILENAME = "Drawing.png"
PNG_FILENAMES = {"svg": SVG_PNG_FILENAME, "image": "Image.png"}

DELIVERY_NOTES = {
    "svg": "Delivered as an image in this chat; the user can already see it. Do not repeat or restate its content.",
    "image": "Delivered as a photo in this chat. The user can already see it; do not send it again.",
    "poll": "Delivered as a Telegram poll in this chat; its question and options are already visible. Do not repeat them.",
}

#: A quiz additionally carries an answer key the reply must not spoil. The
#: explanation clause applies only when one was actually sent.
QUIZ_DELIVERY_NOTE = (
    "Delivered as a Telegram quiz in this chat; its question and options are already visible. "
    "Do not repeat them and do not reveal the correct answers in your reply."
)
QUIZ_EXPLANATION_DELIVERY_NOTE = (
    "Delivered as a Telegram quiz in this chat; its question, options and explanation are already visible. "
    "Do not repeat them and do not reveal the correct answers in your reply."
)


def strip_fence(text: str) -> str:
    """Remove one Markdown code fence around the whole output, any language tag."""
    match = re.fullmatch(r"```[\w+-]*[^\S\n]*\n?(.*?)\n?```", text.strip(), re.DOTALL)
    return match.group(1).strip() if match else text.strip()


#: Optional create_poll controls. ``False`` is a meaningful override ("force
#: off"); only ``None`` and "" let the generator decide.
POLL_CONTROL_KEYS = (
    "quiz",
    "allows_multiple_answers",
    "shuffle_options",
    "open_period",
    "close_date",
    "description",
    "explanation",
)


def strip_controlled_poll_fields(source: str, controls: dict) -> str:
    """Drop generated fields an explicit control overrides, before strict parsing.

    The control's decision is final: a generated field that would be replaced
    (a conflicting schedule, an unforced quiz flag) must not fail validation
    before the merge has applied the override. Scheduling fields are stripped
    as a pair, because either control clears the other. The parser accepts a
    fenced payload on its own, wrapped in prose, or with the closing fence
    missing, so any fenced block is unwrapped, not just one covering the
    whole output.
    """
    candidates = [source.strip(), strip_fence(source)]
    # The parser also tolerates a fence with a missing closing marker.
    candidates.append(re.sub(r"^\s*```[\w+-]*[^\S\n]*\n?", "", source).strip(" \n\r\t`"))
    candidates.extend(
        match.group(1).strip() for match in re.finditer(r"```[\w+-]*[^\S\n]*\n?(.*?)\n?```", source, re.DOTALL)
    )
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, dict):
            keys = set(controls)
            if "open_period" in keys or "close_date" in keys:
                keys.update({"open_period", "close_date"})
            if controls.get("quiz") is False:
                # A forced regular poll must not inherit a generated answer key
                # or explanation, which would flip it back into quiz mode.
                keys.update({"correct_option_ids", "explanation"})
            for key in keys:
                data.pop(key, None)
            return json.dumps(data, ensure_ascii=False)
    return source


def parse_close_datetime(value) -> datetime:
    """Parse a close date from an aware/naive datetime, an ISO 8601 string
    (any case ``z``, optional whitespace, date-only) or Unix time; raises
    ``ValueError``, ``OverflowError``, ``OSError`` or ``TypeError``.

    Naive inputs mean UTC, matching the poll model's normalization.
    """
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    if type(value) in (int, float):
        return datetime.fromtimestamp(value, tz=UTC)
    text = str(value).strip()
    if text[-1:] in ("z", "Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        # A Unix timestamp in string form.
        parsed = datetime.fromtimestamp(float(text), tz=UTC)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def normalize_poll_controls(controls) -> dict | None:
    """Validate explicit poll settings before generation; failures are the caller's.

    A bad control would fail every repair attempt identically, so it is
    rejected up front with a precise message instead of costing model calls.
    An explicit ``false`` is kept: it overrides whatever the generator
    produced, just like ``true`` does.
    """
    if not isinstance(controls, dict):
        raise UserFacingError("Poll settings must be an object.")
    limits = {
        "description": PollLimit.MAX_DESCRIPTION_CHARACTERS,
        "explanation": PollLimit.MAX_EXPLANATION_LENGTH,
    }
    normalized = {}
    for key, value in controls.items():
        if key not in POLL_CONTROL_KEYS:
            # Silent drops would hide the caller's mistake; unknown names are
            # rejected even when the value is empty.
            raise UserFacingError(f"Unknown poll setting: {key}.")
        if value is None or value == "":
            continue
        if key == "open_period":
            if type(value) is not int or not PollLimit.MIN_OPEN_PERIOD <= value <= PollLimit.MAX_OPEN_PERIOD:
                raise UserFacingError(
                    "open_period must be a whole number of seconds between "
                    f"{PollLimit.MIN_OPEN_PERIOD} and {PollLimit.MAX_OPEN_PERIOD}."
                )
            normalized[key] = value
        elif key == "close_date":
            try:
                parsed = parse_close_datetime(value)
            except (TypeError, ValueError, OverflowError, OSError) as error:
                raise UserFacingError("close_date must be an ISO 8601 timestamp or Unix time.") from error
            # parse_close_datetime already returned an aware UTC datetime.
            remaining = (parsed - datetime.now(UTC)).total_seconds()
            if not PollLimit.MIN_OPEN_PERIOD <= remaining <= PollLimit.MAX_OPEN_PERIOD:
                raise UserFacingError("close_date must be 5 seconds to 30 days in the future.")
            # Keep it JSON-safe: the controls also appear in the generator's task input.
            normalized[key] = parsed.isoformat()
        elif key in ("quiz", "allows_multiple_answers", "shuffle_options"):
            if type(value) is not bool:
                raise UserFacingError(f"{key} must be true or false.")
            normalized[key] = value
        elif key in ("description", "explanation"):
            if not isinstance(value, str):
                raise UserFacingError(f"{key} must be text.")
            limit = limits[key]
            if len(value) > limit:
                raise UserFacingError(f"{key} must be at most {limit} characters.")
            if key == "explanation" and value.count("\n") > PollLimit.MAX_EXPLANATION_LINE_FEEDS:
                raise UserFacingError(
                    f"A poll explanation allows at most {PollLimit.MAX_EXPLANATION_LINE_FEEDS} line feeds."
                )
            normalized[key] = value
    if "open_period" in normalized and "close_date" in normalized:
        raise UserFacingError("A poll cannot have both open_period and close_date; pick one.")
    if "explanation" in normalized and normalized.get("quiz") is False:
        raise UserFacingError("An explanation cannot be combined with quiz: false.")
    if "explanation" in normalized and "quiz" not in normalized:
        # An explanation only exists in quiz mode; the generator still owes
        # the answer key, which the repair attempt can request.
        normalized["quiz"] = True
    return normalized or None


async def generate_output(
    kind: str,
    prompt: str,
    context,
    model,
    *,
    topic=False,
    poll_controls=None,
    svg_size=None,
    svg_transparent=False,
    artifact: ArtifactSource | None = None,
) -> GeneratedOutput:
    svg_tools = None
    if kind == "svg":
        try:
            svg_tools = resolve_svg_tools(usvg_path=context.settings.usvg_path, resvg_path=context.settings.resvg_path)
        except SvgRendererUnavailable as error:
            logger.error("Local SVG renderer is unavailable: %s", error)
            raise UserFacingError("The SVG renderer is not available on this bot.") from error
    if kind == "poll" and poll_controls:
        if topic:
            # Topic polls have no controls; refusing is clearer than silently
            # ignoring them (unreachable from the built-in commands).
            raise UserFacingError("Poll settings are not supported for topic-based polls.")
        # A control that cannot be satisfied is the caller's mistake, not the
        # generator's; it must not consume the repair attempt.
        poll_controls = normalize_poll_controls(poll_controls)
    variables = await context.get_system_template_dict()
    if kind == "poll":
        source_limit = context.settings.tool_result_max_chars // 2
    else:
        source_limit = getattr(context.settings, f"{kind}_max_source_chars")
        variables["MAX_LEN"] = source_limit
    # Generation is a text-only subrequest; never expose a tool-result role
    # without its call, or recursively bind tools to the generator itself.
    visible = context.project_history(context.chat_message_history)
    history = [render_prompt_message(message) for message in plain_history(visible)]
    shared = [render_prompt_message(message) for message in context.project_history(context.shared_chat_events())]
    # Explicit tool settings are part of the task input, so the generator sees
    # them whether or not its template interpolates the query.
    input_text = prompt
    if kind == "poll" and poll_controls:
        input_text = f"{prompt}\n\nRequired poll settings (honor them exactly): " + json.dumps(
            poll_controls, ensure_ascii=False
        )
    if kind == "poll":
        parser = PydanticOutputParser(pydantic_object=TopicContent if topic else PollContent)
        template = context.settings.system_prompts.topic_poll if topic else context.settings.system_prompts.basic_poll
        variables.update(query=input_text, format_instructions=parser.get_format_instructions())
    else:
        parser = None
        template = getattr(context.settings.system_prompts, kind)
        variables["input"] = prompt
    parser_input = "query" if kind == "poll" else "input"
    task_messages = instruction_messages(
        PromptTemplate.from_template(template),
        variables,
        input_key=parser_input,
        input_text=input_text,
    )
    if not any(isinstance(message, HumanMessage) for message in task_messages):
        # Custom or topic prompts may not interpolate the input placeholder.
        task_messages.append(HumanMessage(content=f"Generate the requested {kind}: {input_text}"))
    prefix = []
    remainder = task_messages
    if task_messages and isinstance(task_messages[0], SystemMessage):
        prefix.append(task_messages[0])
        remainder = task_messages[1:]
    static, dynamic = metadata_pair(context)
    if static is not None:
        prefix.append(static)
    if context.context_summary:
        prefix.append(SystemMessage(content=f"Summary of earlier conversation:\n{context.context_summary}"))
    retained = list(history)
    suffix = [*remainder]
    if dynamic is not None:
        suffix.insert(0, dynamic)
    budget = await context.get_context_budget()
    input_budget = context.generation_input_budget(kind, budget) if kind in {"svg", "html"} else budget
    trim_limit = min(budget * 0.65, input_budget)
    request_limit = min(budget * 0.8, input_budget)

    def estimate(messages):
        if kind == "poll":
            return context._estimate_token_count(messages)
        return context.generation_prompt_tokens(kind, messages)

    # Keep the task instructions, drop the oldest conversation context first.
    while retained and estimate([*prefix, *retained, *shared, *suffix]) > trim_limit:
        if len(retained) == 1 and input_budget == budget:
            break  # Keep the existing history policy when no cap was configured.
        retained.pop(0)
    messages = [*prefix, *retained, *shared, *suffix]
    if estimate(messages) > request_limit:
        raise UserFacingError("The generation request is too large for the model's context window.")
    workload = f"generate_{kind}" + ("_topic" if topic else "")
    request = context.generation_request(model, kind, workload=workload) if kind in {"svg", "html"} else None
    generator = request or context.bind_cache(
        model.bind(response_format={"type": "json_object"}) if topic else model, workload
    )
    # A poll's answer key can miss the options it just generated; one repair
    # attempt shows the model what failed. Topic generation keeps one attempt.
    attempts = 3 if kind == "svg" else 2 if kind == "poll" and not topic else 1
    for attempt in range(attempts):
        if attempt and kind == "svg" and estimate(messages) > request_limit:
            raise UserFacingError("The SVG repair no longer fits the model's context window.")
        # An expired control close date is the caller's problem, not the
        # generator's: it cannot be fixed by a repair attempt. Checked outside
        # the parse try, because UserFacingError is a ValueError subclass.
        if kind == "poll" and poll_controls and "close_date" in poll_controls:
            when = datetime.fromisoformat(poll_controls["close_date"])
            if (when.astimezone(UTC) - datetime.now(UTC)).total_seconds() <= 0:
                raise UserFacingError(
                    "The requested close time has already passed while generating; ask for a later close_date."
                )
        projection = (
            context.add_reply_artifact(messages, artifact, kind, limit=request_limit)
            if artifact is not None
            else messages
        )
        response = await generator.ainvoke(projection)
        record_usage(context, workload, response)
        if message_refused(response):
            raise UserFacingError(message_text(response) or "The model refused the request.")
        if request and output_was_truncated(response):
            raise UserFacingError(f"The generated {kind.upper()} hit its output limit. Try a smaller request.")
        text = message_text(response)
        filename = None
        if kind == "html":
            suggestion, text = split_filename_header(text)
            filename = html_filename(suggestion)
        # The poll parser handles its own fences (```json included).
        if kind == "poll":
            source = strip_internal_envelope(text).strip()
        else:
            source, _ = unfence_code(text)
            if kind == "svg":
                source = source.strip()
        if not source.strip():
            raise UserFacingError("The model returned an empty response.")
        if len(source) > source_limit:
            if kind == "poll":
                raise UserFacingError("Generated output exceeds the configured tool result size limit.")
            raise UserFacingError(
                f"Generated {kind.upper()} exceeds the configured {source_limit:,}-character source limit."
            )
        if kind == "poll":
            try:
                if poll_controls and not topic:
                    source = strip_controlled_poll_fields(source, poll_controls)
                parsed = parser.parse(source)
                if topic:
                    parsed = parsed.as_poll()
                elif poll_controls:
                    merged = parsed.model_dump()
                    # The two scheduling fields are mutually exclusive; an
                    # explicit control wins over whatever was generated.
                    if "open_period" in poll_controls:
                        merged["close_date"] = None
                    if "close_date" in poll_controls:
                        merged["open_period"] = None
                    if poll_controls.get("quiz") is False:
                        if merged["correct_option_ids"]:
                            # A generated quiz's multi-answer flag is derived
                            # from its answer key; it must not survive either.
                            merged["allows_multiple_answers"] = False
                        merged["correct_option_ids"] = []
                        merged["explanation"] = None
                    # The controls' own checks already ran in
                    # normalize_poll_controls; the close time must not fail
                    # here only because generation took a few seconds.
                    parsed = PollContent.model_validate({**merged, **poll_controls}, context={"relaxed_time": True})
                parsed.validate_options()
            except (OutputParserException, ValidationError, ValueError) as error:
                if attempt == attempts - 1:
                    raise UserFacingError(
                        "The generated poll is invalid. Rephrase the request and try again."
                    ) from error
                messages.append(AIMessage(content=source[:8000]))
                messages.append(
                    HumanMessage(
                        content=(
                            f"That poll is invalid: {error}. Return the corrected JSON only, "
                            "following the required format."
                        )
                    )
                )
                if context._estimate_token_count(messages) > budget * 0.8:
                    # The repair history grew past the window; fail cleanly
                    # instead of with a backend error on the next call.
                    raise UserFacingError("The poll repair no longer fits the model's context window.") from error
                continue
            return GeneratedOutput(kind, parsed.model_dump(mode="json"), prompt)
        if kind == "html":
            return GeneratedOutput(kind, {"html": source, "filename": filename}, HTML_CAPTION)
        try:
            png = await asyncio.to_thread(
                render_svg_png,
                source,
                svg_size or context.chat_svg_size,
                transparent=svg_transparent,
                tools=svg_tools,
            )
            return GeneratedOutput(kind, {"svg": source}, prompt, png)
        except SvgRendererUnavailable as error:
            logger.error("Local SVG renderer is unavailable: %s", error)
            raise UserFacingError("The SVG renderer is not available on this bot.") from error
        except Exception as error:
            if attempt == 2:
                raise UserFacingError("Failed to generate valid SVG snippet.") from error
            # Show what failed, so the correction has something to correct.
            messages.append(AIMessage(content=source[:8000]))
            messages.append(HumanMessage(content=f"That SVG is invalid: {error}. Return the corrected SVG only."))
    raise UserFacingError("Generation failed")


def telegram_references(message) -> dict:
    references = {}
    identifier = getattr(message, "message_id", None)
    if type(identifier) is int:
        references["message_id"] = identifier
    timestamp = message_metadata(message).get("sent_at")
    if timestamp:
        references["sent_at"] = timestamp
    poll_id = getattr(getattr(message, "poll", None), "id", None)
    if isinstance(poll_id, str):
        references["poll_id"] = poll_id
    document_id = getattr(getattr(message, "document", None), "file_id", None)
    if isinstance(document_id, str):
        references["file_id"] = document_id
    photos = getattr(message, "photo", None)
    if isinstance(photos, (list, tuple)) and photos:
        file_id = getattr(photos[-1], "file_id", None)
        if isinstance(file_id, str):
            references["file_id"] = file_id
    sticker = getattr(message, "sticker", None)
    sticker_id = getattr(sticker, "file_id", None)
    if isinstance(sticker_id, str):
        references["file_id"] = sticker_id
    return references


def delivery_note(kind: str, content: dict) -> str:
    """The receipt note for delivered output: quizzes must not spoil answers."""
    if kind == "poll":
        if content.get("quiz"):
            return QUIZ_EXPLANATION_DELIVERY_NOTE if content.get("explanation") else QUIZ_DELIVERY_NOTE
        return DELIVERY_NOTES["poll"]
    if kind == "html":
        filename = html_filename(content.get("filename"))
        return f"Delivered as the {filename} document in this chat. Do not repeat or restate its contents."
    return DELIVERY_NOTES[kind]


def _png_fits_photo(png: BytesIO) -> bool:
    if png.getbuffer().nbytes > FileSizeLimit.PHOTOSIZE_UPLOAD:
        return False
    with Image.open(png) as image:
        width, height = image.size
    png.seek(0)
    return width + height <= 10_000 and max(width, height) <= 20 * min(width, height)


def _checked_poll(content: dict) -> "PollContent":
    """A generated poll as Telegram would accept it, checked here: nothing is sent for one refused.

    Raises ``UserFacingError`` (a precise reason) or ``ValidationError``.
    """
    close_raw = content.get("close_date")
    if close_raw is not None:
        # Check before validation, so a close time that is already past fails
        # with the precise message, not a pydantic dump.
        try:
            when = parse_close_datetime(close_raw)
        except (TypeError, ValueError, OverflowError, OSError):
            when = None  # let the validator report the format problem
        if when is not None and (when - datetime.now(UTC)).total_seconds() <= 0:
            raise UserFacingError(
                "The requested close time has already passed. Ask for a later close_date or an open_period."
            )
    poll = PollContent.model_validate(content, context={"relaxed_time": True})
    poll.validate_options()
    if poll.close_date is not None:
        remaining = (poll.close_date - datetime.now(UTC)).total_seconds()
        if remaining < PollLimit.MIN_OPEN_PERIOD:
            # Telegram rejects a close time under its own 5-second floor; fail
            # precisely instead of burning the send.
            raise UserFacingError(
                "The requested close time is too soon to send. Ask for a later close_date or an open_period."
            )
        if remaining > PollLimit.MAX_OPEN_PERIOD:
            raise UserFacingError(
                "The requested close time is more than 30 days ahead. Use a close_date within 30 days or an open_period."
            )
    return poll


async def deliver_output(output: GeneratedOutput, update, context, *, history_text: str | None = None) -> dict:
    """One send attempt. A network error can mean Telegram accepted the send."""
    kind = output.kind
    receipt = (
        artifact_source_fields(kind, output.content[kind], context.settings)
        if kind in {"svg", "html"}
        else output.content
    )
    result = {"kind": kind, **receipt, "status": "delivery_pending"}
    if kind == "html":
        result["filename"] = html_filename(output.content.get("filename"))
    # The poll content that actually reached Telegram, for the receipt: the
    # validated model, not the caller's raw dict. Checked before anything is
    # committed: a poll refused here sends nothing.
    validated_poll = None
    if kind == "poll":
        try:
            validated_poll = _checked_poll(output.content)
        except ValidationError as error:
            # A validation failure is ours, not Telegram's; the raw pydantic
            # dump says nothing the model or user can act on.
            logger.warning("Telegram %s failed validation: %s", output.kind, error)
            result.update(
                status="delivery_failed", error="The generated content is invalid and could not be delivered."
            )
            return result
        except UserFacingError as error:
            result.update(status="delivery_failed", error=str(error))
            return result
        except Exception as error:
            logger.warning("Telegram %s delivery failed: %s", output.kind, error)
            result.update(status="delivery_failed", error=f"Could not deliver the generated {kind.upper()}.")
            return result
    # SVG has its own delivery contract when raster editing is disabled.
    track_image = kind == "image" or (kind == "svg" and context.settings.image_edit_enabled)
    if track_image:
        # A queued photo may predate the send even if it enters history later.
        # Save this before uploading: a crash can lose the acknowledgment and
        # compaction can drop the tool receipt. Direct commands have no tool receipt.
        previously_unconfirmed = context.conversation_data.get("unconfirmed_image_delivery")
        context.conversation_data["unconfirmed_image_delivery"] = True
        try:
            # Include the marker in the last cancellable save. No await
            # between winning the turn and starting the Telegram write.
            await commit_before_external_effect(context)
        except asyncio.CancelledError:
            if not previously_unconfirmed:
                context.conversation_data.pop("unconfirmed_image_delivery", None)
                await persist(context)
            raise
    else:
        await commit_durably(context)
    image_reference = None
    try:
        message = update.effective_message
        as_png_document = kind in PNG_FILENAMES and output.png is not None and not _png_fits_photo(output.png)
        # Pick the upload before the send. Never retry as a document after a
        # photo could already have been accepted.
        # The call ID is stored explicitly: the active one can be cleared first.
        context.conversation_data["side_effect_started"] = {
            "call_id": context.conversation_data.get("active_tool_call_id")
        }
        if kind in PNG_FILENAMES:
            if as_png_document:
                result["filename"] = PNG_FILENAMES[kind]
                sent = await message.reply_document(document=output.png, filename=result["filename"])
            else:
                sent = await message.reply_photo(photo=output.png)
            if track_image:
                image_reference = telegram_references(sent)
                if getattr(sent, "has_protected_content", None) is True:
                    image_reference["has_protected_content"] = True
                if image_reference.get("message_id", 0) <= 0 or not image_reference.get("file_id"):
                    raise TelegramError("Missing image delivery reference")
        elif output.kind == "html":
            sent = await message.reply_document(
                filename=result["filename"],
                caption=output.caption[:1024] or None,
                document=BytesIO(output.content["html"].encode("utf-8")),
            )
        else:
            sent = await message.reply_poll(
                validated_poll.question,
                validated_poll.options,
                is_anonymous=False,
                **validated_poll.telegram_kwargs(),
            )
    except asyncio.CancelledError:
        # Persist this before propagating a run-level timeout/cancellation.
        result.update(status="delivery_uncertain", error="Delivery was interrupted; do not automatically resend.")
        context.conversation_data["interrupted_delivery"] = {
            "tool_call_id": context.conversation_data.get("active_tool_call_id"),
            "result": result,
        }
        raise
    except (BadRequest, ChatMigrated, Conflict, Forbidden, InvalidToken, RetryAfter) as error:
        logger.warning("Telegram %s delivery failed: %s", output.kind, error)
        result.update(status="delivery_failed", error=f"Telegram rejected the generated {kind.upper()}.")
    except TelegramError as error:
        # Includes a lost connection and PTB's unreadable success response.
        logger.warning("Telegram %s delivery was uncertain (%s)", output.kind, type(error).__name__)
        result.update(status="delivery_uncertain", error="Telegram delivery is uncertain; do not automatically resend.")
    except ValidationError as error:
        # A validation failure is ours, not Telegram's; the raw pydantic dump
        # says nothing the model or user can act on.
        logger.warning("Telegram %s failed validation: %s", output.kind, error)
        result.update(status="delivery_failed", error="The generated content is invalid and could not be delivered.")
    except UserFacingError as error:
        result.update(status="delivery_failed", error=str(error))
    except Exception as error:
        if track_image and "side_effect_started" in context.conversation_data:
            # Missing result fields can also fail during deserialization after HTTP success.
            logger.warning("Telegram image delivery was uncertain (%s)", type(error).__name__)
            result.update(
                status="delivery_uncertain", error="Telegram delivery is uncertain; do not automatically resend."
            )
        else:
            logger.warning("Telegram %s delivery failed: %s", output.kind, error)
            result.update(status="delivery_failed", error=f"Could not deliver the generated {kind.upper()}.")
    else:
        # Telegram accepted it. Bookkeeping must never turn that into a
        # reported failure, which could make the model send it again.
        if validated_poll is not None:
            # Replace the seeded raw content entirely: values the validator
            # changed (an inferred quiz, a forced flag) must not survive.
            result = {
                "kind": output.kind,
                **validated_poll.model_dump(mode="json", exclude_defaults=True),
                "status": "delivered",
            }
            content = {"quiz": validated_poll.quiz, "explanation": validated_poll.explanation}
        else:
            content = output.content
        note = delivery_note(output.kind, content)
        if as_png_document:
            note = f"Delivered as the {result['filename']} document in this chat. Do not repeat or restate its content."
        result.update(status="delivered", note=note)
        try:
            if kind in {"svg", "html"}:
                artifact = retain_artifact(kind, content[kind], context.settings, sent)
                if artifact is not None:
                    result[ARTIFACT_SOURCE] = artifact
            if output.kind == "poll":
                track_delivered_poll(sent, update, context)
            context.remember_sent(sent)
            result["telegram"] = image_reference or telegram_references(sent)
            if image_reference and not history_text:
                context.observe_image_history(sent)
            if history_text:
                reference = result["telegram"] if kind == "image" else None
                if reference and reference.get("message_id"):
                    history_text += f" (message_id={reference['message_id']})"
                context.save_assistant_message(history_text, sent, image_reference=reference)
            if kind in PNG_FILENAMES and result["telegram"].get("message_id"):
                context.conversation_data.pop("unconfirmed_image_delivery", None)
        except Exception:
            logger.exception("Recording a delivered %s failed", output.kind)
    if track_image and result["status"] == "delivery_failed" and not previously_unconfirmed:
        context.conversation_data.pop("unconfirmed_image_delivery", None)
    # The outcome is known now (a cancellation skips this on purpose).
    context.conversation_data.pop("side_effect_started", None)
    return result


#: Extensions the send_file tool may deliver, with the MIME type each implies.
#: The model's text output is delivered as UTF-8 bytes; PDF and other binary
#: formats need a layout engine and are deliberately out of scope.
SEND_FILE_TYPES = {
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".json": "application/json",
    ".md": "text/markdown",
    ".txt": "text/plain",
}


def outbound_filename(name) -> str | None:
    """Flatten a generated file name to one safe path component, or None.

    Path separators, control characters and brackets cannot survive into the
    upload: the model's arguments are untrusted, and a crafted name must not
    forge captions or escape the multipart boundary. Truncating keeps the
    extension, so a long name stays deliverable as its claimed type.
    """
    if not isinstance(name, str):
        return None
    # NFKC before splitting: fullwidth slashes normalize to real separators
    # and must not survive as path components.
    cleaned = flatten_name_text(name)
    cleaned = cleaned.replace("\\", "/").replace("\u2215", "/").replace("\u2044", "/").split("/")[-1]
    cleaned = " ".join(cleaned.split()).strip(" .")
    if not cleaned or cleaned in {".", ".."}:
        return None
    if len(cleaned) > 128:
        stem, dot, suffix = cleaned.rpartition(".")
        if dot and suffix and len(suffix) < 127:
            cleaned = (stem[: 127 - len(suffix)].rstrip(" .") + "." + suffix)[:128]
        else:
            cleaned = cleaned[:128]
    return cleaned or None


def send_file_type(filename: str) -> str | None:
    """The MIME type implied by the file name's extension, if it is allowed."""
    lowered = filename.lower()
    for extension, mime_type in SEND_FILE_TYPES.items():
        if lowered.endswith(extension) and len(filename) > len(extension):
            return mime_type
    return None


def _reject_json_constant(name: str) -> None:
    """Reject NaN/Infinity, which ``json.loads`` accepts but JSON forbids."""
    raise ValueError(f"{name} is not standard JSON")


async def deliver_file(filename: str, mime_type: str, content: str, update, context) -> dict:
    """One send attempt for a generated text file.

    The delivery/uncertainty handling mirrors ``deliver_output``: from the
    moment the send starts, a timeout may mean Telegram accepted it, so the
    side-effect marker is set first and every outcome is recorded without
    letting bookkeeping turn a success into a reported failure.
    """
    result = {
        "kind": "file",
        "filename": filename,
        "mime_type": mime_type,
        "characters": len(content),
        "status": "delivery_pending",
    }
    await commit_durably(context)
    context.conversation_data["side_effect_started"] = {"call_id": context.conversation_data.get("active_tool_call_id")}
    try:
        sent = await reply_media(
            update.effective_message,
            "reply_document",
            filename=filename,
            document=BytesIO(content.encode("utf-8")),
        )
    except asyncio.CancelledError:
        # Persist this before propagating a run-level timeout/cancellation.
        result.update(status="delivery_uncertain", error="Delivery was interrupted; do not automatically resend.")
        context.conversation_data["interrupted_delivery"] = {
            "tool_call_id": context.conversation_data.get("active_tool_call_id"),
            "result": result,
        }
        raise
    except BadRequest as error:
        logger.warning("Telegram file delivery failed: %s", error)
        result.update(status="delivery_failed", error="Telegram rejected the generated file.")
    except NetworkError as error:
        logger.warning(
            "Telegram file delivery was uncertain: %s",
            error,
        )
        result.update(status="delivery_uncertain", error="Telegram delivery is uncertain; do not automatically resend.")
    except Exception as error:
        logger.warning("Telegram file delivery failed: %s", error)
        result.update(status="delivery_failed", error="Could not deliver the generated file.")
    else:
        # Telegram accepted it. Bookkeeping must never turn that into a
        # reported failure, which could make the model send it again.
        result["status"] = "delivered"
        result["note"] = f"Delivered as {filename} in this chat. Do not repeat or restate its contents."
        try:
            context.remember_sent(sent)
            result["telegram"] = telegram_references(sent)
        except Exception:
            logger.exception("Recording a delivered file failed")
    # The outcome is known now (a cancellation skips this on purpose).
    context.conversation_data.pop("side_effect_started", None)
    return result


def send_file_tool(update, context) -> AgentTool:
    """The send-file tool: deliver a generated text file to this chat."""

    async def invoke(arguments):
        filename = outbound_filename(arguments.get("filename"))
        if filename is None:
            return {"status": "error", "error": "filename must be a nonempty file name."}
        mime_type = send_file_type(filename)
        if mime_type is None:
            allowed = " ".join(sorted(SEND_FILE_TYPES))
            return {"status": "error", "error": f"filename must end with one of: {allowed}."}
        content = arguments.get("content")
        if not isinstance(content, str) or not content.strip():
            return {"status": "error", "error": "content must be nonempty text."}
        if len(content) > context.settings.send_file_max_chars:
            return {
                "status": "error",
                "error": f"content is longer than {context.settings.send_file_max_chars:,} characters.",
            }
        if "\x00" in content:
            return {"status": "error", "error": "content must not contain NUL characters."}
        try:
            content.encode("utf-8")
        except UnicodeEncodeError:
            # A lone surrogate passes length/NUL checks and would only fail
            # at send time, after the side-effect marker is set.
            return {"status": "error", "error": "content is not valid UTF-8 text."}
        if mime_type == "application/json":
            try:
                # Validation only: integers are not converted, so a valid
                # number longer than CPython's int/str digit limit passes.
                json.loads(content, parse_constant=_reject_json_constant, parse_int=lambda _digits: 0)
            except RecursionError:
                # Deeply nested JSON fits the character cap but cannot be
                # parsed; hand back a readable error, not a stack trace.
                return {"status": "error", "error": "content is not valid JSON: nested too deeply."}
            except ValueError as error:
                return {"status": "error", "error": f"content is not valid JSON: {error}."}
        return await deliver_file(filename, mime_type, content, update, context)

    return AgentTool(
        "send_file",
        (
            "Deliver a generated text file to this chat: CSV, TSV, JSON, Markdown or plain text. Provide the complete "
            "file content as UTF-8 text; JSON must be valid. The file is delivered, so do not repeat or restate its "
            "contents in your reply."
        ),
        {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 128,
                    "description": "File name including one of the extensions: .csv .tsv .json .md .txt",
                },
                "content": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": context.settings.send_file_max_chars,
                    "description": "The complete file content as UTF-8 text.",
                },
            },
            "required": ["filename", "content"],
            "additionalProperties": False,
        },
        invoke,
        context.settings.tool_timeout,
        marks_side_effects=True,
        effects=TELEGRAM,
    )


async def reply_media(message, method: str, **kwargs):
    """Call a PTB reply shortcut, retrying unquoted when the target is gone."""
    try:
        return await getattr(message, method)(**kwargs)
    except BadRequest as error:
        text = str(error).lower()
        if "replied not found" not in text and "reply message not found" not in text:
            raise
        logger.warning("Reply target was deleted; sending media without a reply")
        # PTB may have consumed these streams on the failed attempt.
        for value in kwargs.values():
            seek = getattr(value, "seek", None)
            if callable(seek):
                try:
                    seek(0)
                except Exception:
                    pass
        kwargs["do_quote"] = False
        return await getattr(message, method)(**kwargs)


async def deliver_voice(
    audio: SpeechAudio,
    text: str,
    update,
    context,
    *,
    history_text: str | None = None,
) -> dict:
    """One send attempt for synthesized speech, as a voice note when possible.

    The audio is generated before this call. The side-effect marker is set only
    immediately before the Telegram send; from that moment a timeout may mean
    Telegram accepted it. A non-voice format is converted to OGG/Opus with
    ffmpeg when available; without ffmpeg, or when conversion fails, the raw
    bytes are sent as an audio file rather than losing the reply.
    """
    settings = context.settings
    audio_format = audio.format
    data = audio.data
    sent_as = "voice"
    if audio_format not in VOICE_COMPATIBLE_FORMATS:
        ffmpeg = find_ffmpeg(settings)
        if ffmpeg is not None:
            try:
                converted = await asyncio.to_thread(
                    convert_to_voice,
                    data,
                    audio_format,
                    ffmpeg,
                    timeout=min(float(getattr(settings, "speech_timeout", 60.0) or 60.0), 60.0),
                )
            except Exception as error:
                # ffmpeg's stderr can name paths; only the failure kind is logged.
                logger.warning("Voice conversion failed: %s", type(error).__name__)
            else:
                data, audio_format = converted, "opus"
        if audio_format == "pcm":
            # Raw PCM has no container; wrap it so the fallback is playable.
            data = pcm_to_wav(data)
            audio_format = "wav"
        if audio_format not in VOICE_COMPATIBLE_FORMATS:
            sent_as = "audio"
    result = {
        "kind": "voice",
        "text": text,
        "model": (getattr(settings, "speech_model", "") or "").strip(),
        "voice": (getattr(settings, "speech_voice", "") or "alloy").strip() or "alloy",
        "format": audio_format,
        "sent_as": sent_as,
        "status": "delivery_pending",
    }
    filename = speech_filename(audio_format)
    # From here a timeout may mean Telegram got it; before, nothing was sent.
    await commit_durably(context)
    context.conversation_data["side_effect_started"] = {"call_id": context.conversation_data.get("active_tool_call_id")}
    try:
        if sent_as == "voice":
            sent = await reply_media(update.effective_message, "reply_voice", voice=BytesIO(data), filename=filename)
        else:
            sent = await reply_media(update.effective_message, "reply_audio", audio=BytesIO(data), filename=filename)
    except asyncio.CancelledError:
        # Persist this before propagating a run-level timeout/cancellation.
        result.update(status="delivery_uncertain", error="Delivery was interrupted; do not automatically resend.")
        context.conversation_data["interrupted_delivery"] = {
            "tool_call_id": context.conversation_data.get("active_tool_call_id"),
            "result": result,
        }
        raise
    except BadRequest as error:
        logger.warning("Telegram %s delivery failed: %s", result["kind"], error)
        reason = (
            "Telegram does not allow voice messages in this chat."
            if str(error).casefold() == "voice_messages_forbidden"
            else "Telegram rejected the generated speech."
        )
        result.update(status="delivery_failed", error=reason)
    except NetworkError as error:
        logger.warning(
            "Telegram %s delivery was uncertain: %s",
            result["kind"],
            error,
        )
        result.update(status="delivery_uncertain", error="Telegram delivery is uncertain; do not automatically resend.")
    except Exception as error:
        logger.warning("Telegram %s delivery failed: %s", result["kind"], error)
        result.update(status="delivery_failed", error="Could not deliver the generated speech.")
    else:
        # Telegram accepted it. Bookkeeping must never turn that into a
        # reported failure, which could make the model send it again.
        result.update(
            status="delivered",
            note=(
                "Delivered as a voice note in this chat; the audio is already audible. Do not duplicate the spoken "
                "text as a normal message unless you also want the written version."
                if sent_as == "voice"
                else "Delivered as an audio file in this chat; the audio is already available. Do not duplicate the "
                "spoken text as a normal message unless you also want the written version."
            ),
        )
        try:
            context.remember_sent(sent)
            references = telegram_references(sent)
            result["telegram"] = references
            if type(references.get("message_id")) is int:
                result["message_id"] = references["message_id"]
            duration = _sent_audio_duration(sent)
            if duration is not None:
                result["duration"] = duration
            if history_text:
                context.save_assistant_message(history_text, sent)
        except Exception:
            logger.exception("Recording a delivered voice note failed")
    # The outcome is known now (a cancellation skips this on purpose).
    context.conversation_data.pop("side_effect_started", None)
    return result


def _sent_audio_duration(message) -> float | None:
    """The duration Telegram reported for the delivered voice/audio message."""
    for attribute in ("voice", "audio"):
        media = getattr(message, attribute, None)
        duration = getattr(media, "duration", None)
        if isinstance(duration, (int, float)) and not isinstance(duration, bool) and duration > 0:
            return round(float(duration), 1)
    return None


async def generate_and_deliver_image(prompt: str, update, context, *, command: bool = False) -> dict:
    try:
        async with image_generator(context.bot_data).generate(prompt) as image:
            return await _deliver_image(image, update, context, command)
    except ImageGenerationError as error:
        return {"status": "execution_uncertain" if error.uncertain else "error", "error": str(error)}


async def _deliver_image(image: GeneratedImage, update, context, command: bool, source_id: int | None = None) -> dict:
    content = {"width": image.width, "height": image.height}
    if source_id is not None:
        content["source_message_id"] = source_id
    output = GeneratedOutput("image", content, "", image.png)
    label = "Generated image" if source_id is None else f"Edit of message {source_id}"
    history_text = f"[{label} delivered: {image.width}x{image.height}]" if command else None
    return await deliver_output(output, update, context, history_text=history_text)


async def edit_and_deliver_image(
    prompt: str,
    update,
    context,
    *,
    source: ImageSource | None = None,
    strength: float | None = None,
    command: bool = False,
) -> dict:
    try:
        source = source or resolve_image(context, update)
        generator = image_generator(context.bot_data)
        async with generator.edit(
            prompt, lambda: source.download(context.bot), strength, check_access=source.check_access
        ) as image:
            return await _deliver_image(image, update, context, command, source.message_id)
    except ImageGenerationError as error:
        return {"status": "execution_uncertain" if error.uncertain else "error", "error": str(error)}


def edit_image_tool(update, context, *, image_outputs=None) -> AgentTool:
    # An implicit source belongs to the request. Sibling tool calls may add
    # receipts before the next variant runs; only an explicit ID selects one.
    history = ImageHistory.capture(context)
    try:
        implicit = resolve_image(context, update, history=history)
    except ImageGenerationError as error:
        implicit = str(error)

    async def invoke(arguments):
        source = implicit
        if arguments.get("message_id") is not None:
            try:
                source = resolve_image(
                    context, update, arguments["message_id"], image_outputs=image_outputs, history=history
                )
            except ImageGenerationError as error:
                return {"status": "error", "error": str(error)}
        if isinstance(source, str):
            return {"status": "error", "error": source}
        return await edit_and_deliver_image(
            arguments.get("prompt"),
            update,
            context,
            source=source,
            strength=arguments.get("strength"),
        )

    properties = {
        **PROMPT_ONLY_PARAMETERS["properties"],
        "message_id": {
            "type": "integer",
            "minimum": 1,
            "description": "Telegram image message in this topic. Omit for a reply, single attachment or simple "
            "follow-up. Use an ID for a specific earlier image or album member. "
            "To chain edits, use the message ID of the result you just delivered.",
        },
    }
    if image_generator(context.bot_data).supports_strength:
        properties["prompt"] = {
            **properties["prompt"],
            "description": (
                "Write a visual description of the finished scene. Lead with the new style or changed feature, "
                "then the subject and setting. Example: 'Watercolor painting on textured paper, broad washes, "
                "a red teapot on a pale blue table.' Omit editing instructions like 'transform this' or 'keep the same'."
            ),
        }
        properties["strength"] = {
            "type": "number",
            "minimum": 0.05,
            "maximum": 0.95,
            "description": "Higher values redraw more. Omit for the operator's tuned default.",
        }
    return AgentTool(
        "edit_image",
        "Transform one existing photo or image file and send the result here. Describe the desired final image. "
        "A reply to an image takes precedence. Ask if the source is unclear.",
        {**PROMPT_ONLY_PARAMETERS, "properties": properties},
        invoke,
        max(context.settings.tool_timeout, context.settings.image_generation_timeout + 30.0),
        effects=EXTERNAL,
    )


def generate_image_tool(update, context) -> AgentTool:
    async def invoke(arguments):
        return await generate_and_deliver_image(arguments.get("prompt"), update, context)

    return AgentTool(
        "generate_image",
        "Generate one raster image from a self-contained text prompt and send it to this chat. "
        "Use for photos, paintings and detailed illustrations. The tool cannot edit an existing image.",
        PROMPT_ONLY_PARAMETERS,
        invoke,
        max(context.settings.tool_timeout, context.settings.image_generation_timeout + 30.0),
        # Submission can queue GPU work or incur a charge even before the
        # Telegram send. A newer message must not restart that job.
        effects=EXTERNAL,
    )


def send_voice_tool(update, context) -> AgentTool:
    """The speak tool: synthesize text and deliver it as a Telegram voice note."""

    async def invoke(arguments):
        text = arguments.get("text")
        if not isinstance(text, str) or not text.strip():
            return {"status": "error", "error": "text must be nonempty."}
        if len(text) > context.settings.speech_max_chars:
            return {
                "status": "error",
                "error": f"text is longer than {context.settings.speech_max_chars:,} characters.",
            }
        if "\x00" in text:
            return {"status": "error", "error": "text must not contain NUL characters."}
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            return {"status": "error", "error": "text is not valid UTF-8 text."}
        try:
            audio = await synthesize(text, context.settings)
        except SpeechError as error:
            # Synthesis failed before any Telegram side effect; the detail is
            # already redacted and names neither the endpoint nor the key.
            return {"status": "error", "error": f"Speech synthesis failed ({error})."}
        return await deliver_voice(audio, text, update, context)

    tool_timeout = max(
        float(context.settings.tool_timeout),
        float(context.settings.speech_timeout) * 2 + 30.0,
    )
    return AgentTool(
        "send_voice",
        (
            "Speak this text as a Telegram voice note in this chat; the audio is delivered, so do not duplicate it "
            "as text unless you also want the written version."
        ),
        {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": context.settings.speech_max_chars,
                    "description": "The text to speak.",
                },
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        invoke,
        tool_timeout,
        marks_side_effects=True,
        effects=TELEGRAM,
    )


async def stop_tracked_poll(context, message_id=None, *, defer=False) -> dict:
    """Close one open poll this bot delivered in this conversation.

    Telegram offers no poll lookup, so the target is the registered origin of
    a poll this process actually sent (chat, topic and message ID); the newest
    open one is used unless a message ID is given. With ``defer`` the final
    snapshot is staged for the tool runner to flush after the tool result;
    callers outside a tool transaction record it immediately.
    """
    origin = find_open_poll(context, message_id)
    if origin is None:
        detail = (
            "No open poll with that message ID was found in this conversation."
            if message_id is not None
            else "No open poll was found in this conversation."
        )
        return {"status": "error", "error": detail}
    result = {
        "status": "delivery_pending",
        "message_id": origin.get("message_id"),
        "question": origin.get("question"),
    }
    # From here a timeout may mean Telegram already closed the poll; before,
    # nothing was changed.
    await commit_durably(context)
    context.conversation_data["side_effect_started"] = {"call_id": context.conversation_data.get("active_tool_call_id")}
    try:
        poll = await context.bot.stop_poll(chat_id=origin["chat_id"], message_id=origin["message_id"])
    except asyncio.CancelledError:
        # Persist this before propagating a run-level timeout/cancellation.
        result.update(
            status="delivery_uncertain", error="Closing the poll was interrupted; do not automatically retry."
        )
        context.conversation_data["interrupted_delivery"] = {
            "tool_call_id": context.conversation_data.get("active_tool_call_id"),
            "result": result,
        }
        raise
    except BadRequest as error:
        logger.warning("Telegram stopPoll failed: %s", error)
        known_closings = ("already been closed", "already closed")
        if any(phrase in str(error).lower() for phrase in known_closings):
            # Telegram says this poll can no longer be closed; keep selecting
            # later polls instead of re-targeting this one. No final_signature
            # is set, so Telegram's own closed update can still record it.
            origin["is_closed"] = True
            result.update(status="delivery_failed", error="The poll is already closed.")
        else:
            result.update(status="delivery_failed", error="Telegram refused to close the poll.")
    except NetworkError as error:
        logger.warning("Telegram stopPoll was uncertain: %s", error)
        result.update(status="delivery_uncertain", error="Closing the poll is uncertain; do not automatically retry.")
    except Exception as error:
        logger.warning("Telegram stopPoll failed: %s", error)
        result.update(status="delivery_failed", error="Could not close the poll.")
    else:
        if not getattr(poll, "is_closed", False):
            result.update(status="delivery_failed", error="Telegram did not confirm that the poll was closed.")
        else:
            # Inside a tool transaction the event must not land between this
            # tool's call and its result, so it is staged and flushed by the
            # tool runner; direct callers (a slash command) record at once.
            event = {}
            try:
                event = record_poll_closed(context, poll, origin, source="telegram_stop_poll", defer=defer) or {}
            except Exception:
                # Telegram confirmed the close; bookkeeping must not turn the
                # receipt into a failure or leave the side-effect marker set.
                logger.exception("Recording the closed poll failed")
            # In the deferred (tool) path the snapshot is only staged; the
            # slash command path records it right away.
            extras = {"snapshot_staged": bool(event)} if defer else {"snapshot_recorded": bool(event)}
            result.update(
                status="delivered",
                **extras,
                poll_id=event.get("poll_id") or getattr(poll, "id", None),
                type=event.get("type") or getattr(poll, "type", None),
                total_voter_count=event.get("total_voter_count", getattr(poll, "total_voter_count", 0)),
                options=event.get("options", []),
                note=(
                    "Poll closed; its final totals are now visible. Do not repeat the question or options. "
                    "You may finish without another message."
                ),
            )
    # The outcome is known now (a cancellation skips this on purpose).
    context.conversation_data.pop("side_effect_started", None)
    return result


def stop_poll_tool(update, context) -> AgentTool:
    """The stop-poll tool: close an open poll this bot posted here."""

    async def invoke(arguments):
        message_id = arguments.get("message_id")
        if message_id is not None and (type(message_id) is not int or message_id < 1):
            return {"status": "error", "error": "message_id must be a positive integer."}
        return await stop_tracked_poll(context, message_id, defer=True)

    return AgentTool(
        "stop_poll",
        (
            "Close an open poll this bot posted in this conversation: the newest open one, or a specific poll "
            "message ID. The receipt carries the final totals; do not repeat the question or options."
        ),
        {
            "type": "object",
            "properties": {
                "message_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "The poll message to close. Omit for the newest open poll.",
                },
            },
            "additionalProperties": False,
        },
        invoke,
        context.settings.tool_timeout,
        marks_side_effects=True,
        effects=TELEGRAM,
        # A no-message_id call means "the newest open poll", which changes
        # after each close: the per-turn result cache must not serve it.
        cacheable=False,
    )


PROMPT_ONLY_PARAMETERS = {
    "type": "object",
    "properties": {"prompt": {"type": "string", "minLength": 1, "maxLength": 16000}},
    "required": ["prompt"],
    "additionalProperties": False,
}

POLL_TOOL_PARAMETERS = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string", "minLength": 1, "maxLength": 16000},
        "quiz": {"type": "boolean", "description": "True makes the poll a quiz with correct_option_ids."},
        "allows_multiple_answers": {"type": "boolean", "description": "True allows several answers per voter."},
        "shuffle_options": {"type": "boolean", "description": "True shows the options in random order."},
        "open_period": {
            "type": "integer",
            "minimum": PollLimit.MIN_OPEN_PERIOD,
            "maximum": PollLimit.MAX_OPEN_PERIOD,
            "description": "Seconds the poll stays open. Not with close_date.",
        },
        "close_date": {
            # A plain string: unions in tool schemas can trip strict
            # OpenAI-compatible providers; numeric strings are accepted too.
            "type": "string",
            "description": "ISO 8601 close time (or Unix seconds as a string). Not with open_period.",
        },
        "description": {"type": "string", "maxLength": 1024},
        "explanation": {"type": "string", "maxLength": 200, "description": "Quiz only."},
    },
    "required": ["prompt"],
    "additionalProperties": False,
}

SEND_STICKER_TOOL_PARAMETERS = {
    "type": "object",
    "properties": {
        "message_id": {
            "type": "integer",
            "minimum": 1,
            "description": "Telegram message ID of a sticker already seen in this conversation.",
        },
    },
    "required": ["message_id"],
    "additionalProperties": False,
}

GENERATE_STICKER_TOOL_PARAMETERS = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string", "minLength": 1, "maxLength": 16000},
        "emoji": {
            "type": "string",
            "maxLength": 16,
            "description": "Optional emoji for the delivered sticker.",
        },
    },
    "required": ["prompt"],
    "additionalProperties": False,
}


def sticker_emoji(value) -> tuple[str | None, str | None]:
    """Validate the optional emoji a generated sticker is sent with."""
    if value is None or value == "":
        return None, None
    if not isinstance(value, str):
        return None, "emoji must be one emoji character."
    cleaned = value.strip()
    if not cleaned:
        return None, None
    if len(cleaned) > 16 or any(ord(character) < 32 for character in cleaned):
        return None, "emoji must be one short emoji without control characters."
    return cleaned, None


async def deliver_sticker(
    context,
    update,
    sticker,
    *,
    emoji=None,
    set_name=None,
    sticker_type=None,
    source_message_id=None,
    source=None,
) -> dict:
    """One sticker send attempt; uncertainty rules match the other artifacts."""
    result = {"kind": "sticker", "status": "delivery_pending"}
    if source_message_id is not None:
        result["source_message_id"] = source_message_id
    if isinstance(sticker, str) and sticker:
        result["file_id"] = sticker
    if emoji:
        result["emoji"] = emoji
    if set_name:
        result["set_name"] = set_name
    if sticker_type:
        result["sticker_type"] = sticker_type
    if source:
        result.update(artifact_source_fields("source", source, context.settings))
    # From here a timeout may mean Telegram got it; before, nothing was sent.
    await commit_durably(context)
    context.conversation_data["side_effect_started"] = {"call_id": context.conversation_data.get("active_tool_call_id")}
    try:
        sent = await reply_media(update.effective_message, "reply_sticker", sticker=sticker, emoji=emoji or None)
    except asyncio.CancelledError:
        # Persist this before propagating a run-level timeout/cancellation.
        result.update(status="delivery_uncertain", error="Delivery was interrupted; do not automatically resend.")
        context.conversation_data["interrupted_delivery"] = {
            "tool_call_id": context.conversation_data.get("active_tool_call_id"),
            "result": result,
        }
        raise
    except BadRequest as error:
        logger.warning("Telegram sticker delivery failed: %s", error)
        result.update(status="delivery_failed", error="Telegram rejected the sticker.")
    except NetworkError as error:
        logger.warning(
            "Telegram sticker delivery was uncertain: %s",
            error,
        )
        result.update(status="delivery_uncertain", error="Sticker delivery is uncertain; do not automatically resend.")
    except Exception as error:
        logger.warning("Telegram sticker delivery failed: %s", error)
        result.update(status="delivery_failed", error="Could not deliver the sticker.")
    else:
        # Telegram accepted it. Bookkeeping must never turn that into a
        # reported failure, which could make the model send it again.
        result.update(
            status="delivered",
            note=(
                "Delivered as a sticker in this chat; the sticker is already visible. "
                "Do not repeat, describe or re-render it in your reply."
            ),
        )
        try:
            sent_sticker = getattr(sent, "sticker", None)
            sent_record = sticker_media_record(sent_sticker) if sent_sticker is not None else None
            if sent_record:
                for key in ("file_id", "emoji", "set_name", "sticker_type"):
                    if sent_record.get(key):
                        result[key] = sent_record[key]
            context.remember_sent(sent)
            references = telegram_references(sent)
            result["telegram"] = references
            if type(references.get("message_id")) is int:
                result["message_id"] = references["message_id"]
        except Exception:
            logger.exception("Recording a delivered sticker failed")
    # The outcome is known now (a cancellation skips this on purpose).
    context.conversation_data.pop("side_effect_started", None)
    return result


def send_sticker_tool(update, context) -> AgentTool:
    """The send-sticker tool: replay one sticker observed in this conversation."""

    async def invoke(arguments):
        message_id = arguments.get("message_id")
        if type(message_id) is not int or message_id < 1:
            return {"status": "error", "error": "message_id must be a positive integer."}
        record, error = resolve_sticker(context, update, message_id)
        if error:
            return {"status": "error", "error": error}
        file_id = record.get("file_id")
        if not isinstance(file_id, str) or not file_id:
            return {"status": "error", "error": "That sticker cannot be re-sent; Telegram did not retain a file ID."}
        return await deliver_sticker(
            context,
            update,
            file_id,
            emoji=record.get("emoji"),
            set_name=record.get("set_name"),
            sticker_type=record.get("sticker_type") or "static",
            source_message_id=message_id,
        )

    return AgentTool(
        "send_sticker",
        (
            "Re-send a sticker already seen in this conversation by its Telegram message ID. Arbitrary "
            "file IDs and stickers from another chat are refused. It is delivered and already visible; do "
            "not repeat or describe it."
        ),
        SEND_STICKER_TOOL_PARAMETERS,
        invoke,
        context.settings.tool_timeout,
        marks_side_effects=True,
        effects=TELEGRAM,
    )


def generate_sticker_tool(update, context, model) -> AgentTool:
    """The generate-sticker tool: SVG generation delivered as a static sticker."""

    async def invoke(arguments):
        prompt = arguments.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return {"status": "error", "error": "prompt must be nonempty text."}
        emoji, emoji_error = sticker_emoji(arguments.get("emoji"))
        if emoji_error:
            return {"status": "error", "error": emoji_error}
        try:
            output = await generate_output(
                "svg",
                STICKER_ART_DIRECTION + prompt.strip(),
                context,
                model,
                svg_size=MAX_STICKER_SIDE,
                svg_transparent=True,
            )
        except UserFacingError as error:
            return {"status": "error", "error": str(error)}
        except Exception as error:
            logger.warning("Sticker generation failed: %s", error)
            return {"status": "error", "error": "Sticker generation failed; nothing was sent."}
        try:
            rendered = await asyncio.to_thread(sticker_image, output.png)
        except Exception as error:
            # Validation happened before any send: a bad render or encoding is
            # an ordinary error, not an uncertain delivery.
            logger.warning("Could not render a sticker: %s", error)
            return {
                "status": "error",
                "error": "The sticker could not be rendered as a 512 px image under 512 KB; nothing was sent.",
            }
        source = output.content.get("svg")
        return await deliver_sticker(
            context,
            update,
            rendered,
            emoji=emoji,
            sticker_type="static",
            source=source if isinstance(source, str) else None,
        )

    return AgentTool(
        "generate_sticker",
        (
            "Generate and send a static sticker: one centered subject, thick outlines, flat colors, "
            "transparent background, no text. It is delivered and already visible; do not repeat or "
            "regenerate it."
        ),
        GENERATE_STICKER_TOOL_PARAMETERS,
        invoke,
        context.settings.tool_timeout,
        marks_side_effects=True,
        effects=TELEGRAM,
    )


def describe_sticker_tool(update, context, model) -> AgentTool:
    """The describe-sticker tool: on-demand artwork analysis, no automatic download."""

    async def invoke(arguments):
        message_id = arguments.get("message_id")
        if type(message_id) is not int or message_id < 1:
            return {"status": "error", "error": "message_id must be a positive integer."}
        record, error = resolve_sticker(context, update, message_id)
        if error:
            return {"status": "error", "error": error}
        result = await describe_sticker(record, context, model)
        if result.get("status") == "success":
            result["message_id"] = message_id
        return result

    return AgentTool(
        "describe_sticker",
        (
            "Look at a sticker already seen in this conversation, selected by its Telegram message ID, and describe "
            "its artwork. Use when someone asks what a sticker shows or asks you to react to its content. Only that "
            "sticker is downloaded: static stickers are read directly, video stickers are sampled like GIFs, and "
            "animated stickers use their still preview. The result is a description, not the image."
        ),
        {
            "type": "object",
            "properties": {
                "message_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Telegram message ID of a sticker already seen in this conversation.",
                },
            },
            "required": ["message_id"],
            "additionalProperties": False,
        },
        invoke,
        context.settings.tool_timeout,
        effects=NONE,
    )


def search_svg_fonts_tool(context) -> AgentTool:
    """Read the font families and styles available to the local SVG renderer."""

    async def invoke(arguments):
        query = arguments.get("query", "")
        if not isinstance(query, str) or len(query) > 100:
            return {"status": "error", "error": "query must be text of at most 100 characters."}
        try:
            return await asyncio.to_thread(search_svg_fonts, query, usvg_path=context.settings.usvg_path)
        except SvgRendererUnavailable as error:
            logger.warning("Local SVG font inventory is unavailable: %s", error)
            return {"status": "error", "error": "The SVG font inventory is not available on this bot."}

    return AgentTool(
        "search_svg_fonts",
        "Find usable local SVG font families and styles by name, when typography matters. "
        "Pass a chosen family name in the generate_svg prompt. No lookup is needed for ordinary drawings.",
        {
            "type": "object",
            "properties": {"query": {"type": "string", "maxLength": 100, "description": "Family name or fragment."}},
            "additionalProperties": False,
        },
        invoke,
        context.settings.tool_timeout,
        effects=NONE,
    )


def offer_actions_tool(update, context) -> AgentTool:
    """Stage an inline keyboard for the reply the model is about to write."""

    async def invoke(arguments):
        raw_buttons = arguments.get("buttons")
        try:
            actions = stage_pending_actions(context, raw_buttons)
        except ValueError as error:
            return {"status": "error", "error": str(error)}
        if reply_delivered(context):
            # The text this response already sent is the reply; the agent puts
            # the buttons on it once this tool batch finishes.
            request_attach_to_delivered(context)
            return {
                "status": "success",
                "buttons": [action.label for action in actions],
                "note": (
                    "These buttons are attached to the message you just wrote. End your turn now unless you "
                    "have something new to say; do not mention or list the buttons."
                ),
            }
        return {
            "status": "success",
            "buttons": [action.label for action in actions],
            "note": (
                "These buttons will be attached to your next final text reply. "
                "Do not send another message just to show them."
            ),
        }

    return AgentTool(
        "offer_actions",
        "Stage follow-up buttons for your reply: the text this response already wrote, or else your next final "
        "text reply. Each button needs a label (1-30) and, unless "
        "it deletes the reply, a prompt (1-500) saying exactly what pressing it should ask for. An optional row (1-4) "
        "puts buttons on the same line exactly as given; omit it and the bot sizes the rows to the labels and follows "
        "the rows you named.",
        {
            "type": "object",
            "properties": {
                "buttons": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 4,
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string", "minLength": 1, "maxLength": 30},
                            "action": {"type": "string", "enum": ["ask", "delete"]},
                            "prompt": {"type": "string", "minLength": 1, "maxLength": 500},
                            "row": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 4,
                                "description": "Optional 1-based row; buttons with the same row share a line.",
                            },
                        },
                        "required": ["label", "action"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["buttons"],
            "additionalProperties": False,
        },
        invoke,
        context.settings.tool_timeout,
        cacheable=False,
        effects=NONE,
    )


def builtin_tools(update, context, model, *, topic=False, image_outputs=None) -> list[AgentTool]:
    tools = []
    artifact = reply_artifact(context.chat_message_history, update.effective_message)
    for name, kind, description, parameters in [
        (
            "generate_svg",
            "svg",
            "Generate an SVG illustration and send its rendered PNG to this chat. The image is delivered, so do not "
            "repeat or restate it in your reply. For a direct reply to an artifact, describe the edits; the generator "
            "can use the retained source without you copying it into the tool call.",
            PROMPT_ONLY_PARAMETERS,
        ),
        (
            "generate_html",
            "html",
            "Generate an HTML page and send it as a document to this chat. The page is delivered, so do not repeat "
            "or restate its contents in your reply. For a direct reply to an artifact, describe the edits; the "
            "generator can use the retained source without you copying it into the tool call.",
            PROMPT_ONLY_PARAMETERS,
        ),
        (
            "create_poll",
            "poll",
            "Generate a poll or quiz question and options from a prompt, and post it as a non-anonymous Telegram "
            "poll to this chat. Set quiz to true when the request asks for a quiz. The poll is delivered, so do not "
            "repeat its question or options in your reply.",
            POLL_TOOL_PARAMETERS,
        ),
    ]:

        async def invoke(arguments, output_kind=kind):
            controls = None
            if output_kind == "poll":
                controls = {}
                for key in POLL_CONTROL_KEYS:
                    value = arguments.get(key)
                    # Only None and "" let the generator decide; an explicit
                    # False is a meaningful override and is validated (like
                    # everything else) by normalize_poll_controls.
                    if value is None or value == "":
                        continue
                    controls[key] = value
                controls = controls or None
            output = await generate_output(
                output_kind,
                arguments["prompt"],
                context,
                model,
                topic=topic and output_kind == "poll",
                poll_controls=controls,
                artifact=artifact if output_kind != "poll" else None,
            )
            return await deliver_output(output, update, context)

        tools.append(
            AgentTool(
                name,
                description,
                parameters,
                invoke,
                context.settings.tool_timeout,
                marks_side_effects=True,
                effects=TELEGRAM,
            )
        )
    tools.append(stop_poll_tool(update, context))
    tools.append(reaction_tool(update, context))
    tools.append(send_file_tool(update, context))
    tools.append(send_sticker_tool(update, context))
    tools.append(generate_sticker_tool(update, context, model))
    tools.append(search_svg_fonts_tool(context))
    root = source_root()
    if root is not None:
        tools.append(inspect_source_tool(context, root))
    if image_mode(context.settings) != "off":
        tools.append(describe_sticker_tool(update, context, model))
    if context.settings.image_generation_provider and not getattr(
        update.effective_message, "is_automatic_forward", None
    ):
        tools.append(generate_image_tool(update, context))
        if context.settings.image_edit_enabled:
            tools.append(edit_image_tool(update, context, image_outputs=image_outputs))
    if speech_enabled(context.settings):
        tools.append(send_voice_tool(update, context))
    if context.settings.reply_buttons:
        tools.append(offer_actions_tool(update, context))
    return tools
