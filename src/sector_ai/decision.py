import logging
import re
from types import SimpleNamespace

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from telegram import Update

from .chat_metadata import instruction_messages, strip_internal_envelope, with_context
from .history import record_content_command
from .logging_utils import log_prompt
from .message_text import message_text
from .sector_context import SectorContext
from .typing_indicator import typing
from .usage import record_usage

logger = logging.getLogger(__name__)


class Decision(BaseModel):
    result: bool = Field(
        description="True if the decision is in agreeance or opinion is positive/good, otherwise False"
    )


class EngagementDecision(BaseModel):
    result: bool = Field(
        description="True if the bot should respond to the final incoming message; False to stay silent."
    )


#: A reasoning model sometimes wraps the object in prose or returns a bare
#: boolean instead of the requested object. Recover the value instead of
#: silently dropping the user's message.
_RESULT_BOOLEAN = re.compile(r'"result"\s*:\s*(true|false)', re.IGNORECASE)


def _fallback_decision(text: str):
    """Best-effort recovery when the parser cannot read the whole answer."""
    match = _RESULT_BOOLEAN.search(text)
    if match:
        return SimpleNamespace(result=match.group(1).lower() == "true")
    stripped = text.strip().lower()
    if stripped in {"true", "false"}:
        return SimpleNamespace(result=stripped == "true")
    return None


async def make_decision(prompt: str, context: SectorContext, partial_variables=None, *, update=None) -> bool | str:
    partial_variables = partial_variables or {}
    system_template_dict = await context.get_system_template_dict()
    parser = PydanticOutputParser(pydantic_object=EngagementDecision if update is not None else Decision)
    template = PromptTemplate(
        template=(prompt + "\n{format_instructions}") if partial_variables else context.settings.system_prompts.decide,
        input_variables=["input", *system_template_dict.keys(), *partial_variables.keys()],
        partial_variables={"format_instructions": parser.get_format_instructions(), **partial_variables},
    )
    log_prompt(logger, context.settings, "Decide", prompt)
    values = {"input": prompt, **system_template_dict, **partial_variables}
    if update is not None:
        from .engagement import engagement_messages

        messages = await engagement_messages(update, context, template.format(**values))
        workload = "engage"
    else:
        messages = with_context(
            instruction_messages(template, values, input_key="input", input_text=prompt),
            context,
        )
        workload = "decide"

    async def attempt(prompt_messages):
        response = await context.bind_cache(context.bot_llm, workload).ainvoke(prompt_messages)
        record_usage(context, workload, response)
        raw = message_text(response)
        cleaned = strip_internal_envelope(raw)
        try:
            return parser.invoke(response.model_copy(update={"content": cleaned}))
        except OutputParserException:
            # Reasoning backends occasionally leave the object inside prose,
            # or answer with just `true` / `false`. Recover that value rather
            # than dropping the message; a plain prose answer still fails and
            # is handled by the strict retry below.
            recovered = _fallback_decision(cleaned) or _fallback_decision(raw)
            if recovered is None:
                raise
            return recovered

    try:
        try:
            decision = await attempt(messages)
        except OutputParserException:
            # A chat model occasionally answers the decision prompt in prose.
            # One strict retry is much cheaper than a silently ignored message.
            # Keep the real incoming message last so the decision target does
            # not become the retry instruction.
            reminder = (
                "Return only one JSON object that matches the schema in the instructions, with no prose or markdown."
            )
            retry_messages = list(messages)
            if retry_messages and isinstance(retry_messages[0], SystemMessage):
                retry_messages[0] = retry_messages[0].model_copy(
                    update={"content": retry_messages[0].content + "\n\n" + reminder}
                )
            else:
                retry_messages.insert(0, SystemMessage(content=reminder))
            decision = await attempt(retry_messages)
        logger.info(f"Decision: {decision.result}")
        return decision.result
    except OutputParserException as e:
        logger.error(
            "Decision Error: model did not return a valid JSON decision (%d characters)", len(e.llm_output or "")
        )
        return e.llm_output


@record_content_command
async def decide_cmd(update: Update, context: SectorContext) -> None:
    decide_prompt = update.message.text.split(maxsplit=1)
    if len(decide_prompt) <= 1:
        await update.message.reply_text("No prompt provided.")
        return
    decide_prompt = decide_prompt[-1]
    async with typing(update.message):
        decision = await make_decision(decide_prompt, context)
        sent = await update.message.reply_text(str(decision))
    context.save_assistant_message(str(decision), sent)
