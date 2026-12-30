# Agent and MCP tools

Sector AI uses one LangGraph workflow: ingest → engagement → context preparation
→ model/tools loop → completion. There are no background schedules, delegated
agents, durable checkpoints, or separate long-term memory database.

## Commands and conversation history

The model may select `generate_image`, `edit_image`, `generate_svg`, `generate_html`, `create_poll`, `stop_poll`,
`react_to_message`, `send_file`, `send_sticker`, `generate_sticker`, `describe_sticker`, `search_svg_fonts`,
`inspect_source`, `send_voice`, or `offer_actions`
without a slash command. `inspect_source` reads the bot's own source code and changes nothing; see
[Source inspection](#source-inspection). Any of them can be removed with
[`SECTOR_AI_DISABLED_TOOLS`](#disabling-tools). The generation capabilities produce **and deliver** their outputs; `stop_poll` closes an open
poll this bot posted in the conversation (the newest open one, or a specific poll message ID) and reports the final
totals; `react_to_message` sets one standard Telegram reaction, or clears the bot's own, and never sends text; `send_file` delivers generated
CSV, TSV, JSON, Markdown or plain-text files as documents. `send_sticker` re-sends a sticker already observed in the
conversation by its message ID; `generate_sticker` creates and delivers a static sticker image; `describe_sticker`
downloads and describes one sticker only when its artwork matters; `send_voice` speaks its text through the separate
speech endpoint and delivers it as a voice note (or an audio file when conversion is unavailable); `offer_actions`
chooses the inline buttons for the model's reply and never sends text itself. A successful delivery
receipt states that the content is already visible and that the question/options, image, page, file, sticker or voice
note must not be repeated, quoted or re-listed by the model, so the same poll, artifact, sticker or spoken reply is not
sent twice in text. The voice receipt says the audio is delivered and that the spoken text need not be repeated. A
quiz delivery receipt additionally forbids revealing the correct answers in the reply. Results from other tools,
including MCP tools, were not delivered to the chat; the model is told to relay what matters from them unless their
result says otherwise. `/image` sends a description to the configured [image provider](#generated-images).
`/svg`, `/html`, and `/poll`
select the generators directly; `/quiz` selects the poll generator with quiz
mode forced;
`/stoppoll` closes the newest open poll (or a message ID) without a model call;
`/topic` shares poll generation with a context-based
prompt. Reactions and stickers have no command. Commands bypass engagement and do not need
native model tool calling.

Requests, assistant tool calls, and matching tool results share one conversation
history. SVG/HTML results include a source excerpt; polls include the actual
question and options. A result records whether delivery succeeded, failed, or
could not be confirmed, plus Telegram identifiers where available. Only a
confirmed delivery carries the "already visible, do not repeat" note. Text-only
models receive an attributed textual projection of those events.

The SVG source excerpt is context, not a claim that a model visually inspected
the PNG. Confirmed SVG, HTML, and `/code` deliveries keep full source verbatim
on the recent transcript entry. A direct reply to
the delivered Telegram message includes that source in the model request if it
fits alongside the rest of the prompt. Ordinary prompts use bounded excerpts.
Full source follows its retained history entry, including across restarts with
SQL persistence. Clearing or compacting past it removes it. Compaction and
history limits keep tool call/result groups together. Completed tool batches
and `/code` deliveries can trigger compaction. Full source also counts toward a
one-million-character cap per conversation, enforced as each artifact is
recorded. The oldest full-source copies are removed without dropping their
receipts or excerpts, and compaction can run after the batch finishes. This is
a storage limit, not a model context limit. Large external results are
explicitly truncated.
Tool schemas and arguments count toward the context budget.

A turn may make several model requests, for example one that calls a tool and a
later one that answers with its result. Each response that contains visible text
is delivered as its own Telegram message: the first write sends it and later
chunks edit the same message while it streams. Once a response with tool calls
has been delivered, the next model request starts a new message instead of
editing the text the user already saw. Telegram flood control (`RetryAfter`) is
waited out and retried when the window is 30 seconds or less; a longer window
fails that delivery instead of retrying before Telegram allows it. If a reply's
final edit fails and leaves the streaming cursor behind, that message stays
tracked for cleanup even when later replies in the same turn are posted.
The model is told that its text is streamed and edited by the delivery layer, so
it must not claim that its messages are never edited or argue about which
message a reaction is attached to. It is also told that retained context is
partial: when an earlier action is missing from history, it should say it cannot
verify the action rather than assert that it never happened.

`react_to_message` targets the current message, the message this turn replies
to, or an explicit message ID in the conversation. The bot may react to its own
messages when it means to; every message it sends (replies, continuation
chunks, images, pages, polls) is recorded independently of history, so a
receipt on one of them is marked `own_message` and says "your own message".
Ownership is decided by message and sender ID, never by "sent by a bot", so a
reaction on another bot's message is attributed to that bot.
That keeps a deliberate self-reaction possible without letting the model later
deny or misattribute it. Bots may set one reaction per message; the outbound
tool does not support custom or paid reactions. The tool does not send text: if the model also
wants to speak, that text is part of the same assistant response and is delivered
before the reaction runs. A reaction receipt records the emoji, target message ID,
the target's sender and text excerpt, and whether Telegram confirmed it, so the
model can describe the action instead of guessing which bubble it landed on. A
network failure is retried once because re-setting the same reaction is
idempotent; an unresolved reaction is never reported as successful.

The same tool removes the bot's reaction: `action` is `set` (the default, so
existing calls are unchanged) or `clear`. `emoji` is required for `set`.
Telegram's `setMessageReaction` replaces the bot's whole reaction on a message,
and a bot holds at most one, so `clear` sends an empty reaction list and removes
whichever reaction the bot has there; it cannot touch anyone else's. Setting a
different emoji replaces the earlier one without a clear, and the receipt then
names the emoji it `replaced` when that is known.

Telegram never reports a bot's own reactions and has no call to read them, so
each chat keeps its own record (`own_reactions`: message ID to emoji, the
newest 512, saved with the chat and kept across `/clear` because the reaction
itself is still on the message). It is the chat's, not a topic's: a message ID
names one message in the chat, whichever topic's turn reacts to it. Telegram
puts a reaction on any item of an album onto the album's first message, so two
items never hold two reactions and a record per item could name one that
another item's call replaced. A record is therefore kept only for a message
known not to be an album item: the message in hand, one in a loaded history
(an edit or reaction event that merely names it does not count), or one the
bot sent itself in any topic. A stored record for a message that no longer
qualifies is not trusted, but it is still dropped and saved before the call. An album item (a late one stored alone is marked
`album_item`) and a message the bot cannot place get none, so their reaction
is always unknown: a set never reports what it replaced, a clear names no
emoji, and a clear with an `emoji` is refused. A confirmed
set writes the record; a clear, or any outcome that leaves the result unknown
(a network failure, an interruption, an answer that is not Telegram's `True`,
an unexpected error, a failed retry after a lost first attempt), forgets it; a
definite refusal of the only attempt puts the stored record back, also one that
was not trusted for the call.

Reaction changes in one chat run one at a time, under a lock held from reading
the record to recording Telegram's answer. Topics take their turns separately,
so without it two calls could change one message's reaction at once, and their
answers need not arrive in the order Telegram applied them: the earlier call's
late answer would record a reaction the later call had already replaced, and a
clear limited to that emoji would then remove the other one. With the lock the
record is always written by the call Telegram answered last, and the emoji of
a limited clear is checked only after the call ahead of it has finished. The
lock is the chat's rather than one message's because the items of an album
share one reaction. A call still waiting its turn has sent nothing, so a
timeout there is an ordinary failure. The lock orders the calls this process
makes and the answers it gets; it cannot make Telegram's clear conditional. A
request that timed out here may still be applied by Telegram later, after
another call's confirmed change. That call's outcome is uncertain and its
record forgotten, but the later record is then wrong until the next change.

A set or a first
attempt is reported as delivered only on Telegram's `True`: an explicit `False`
is `delivery_failed`, and an unexpected error or an answer that is neither is
`delivery_uncertain`. The one other `delivered` receipt is the retried clear
answered "not modified", described below. The tool
marks the moment its Telegram call starts, so a timeout before then (while the
old record is being saved) is an ordinary failure that blocks nothing. An existing record is dropped and saved before Telegram is called, so a
crash during the call leaves it unknown rather than naming a reaction that was
replaced. A stored record is validated when it is loaded and saved: only
positive message IDs with a standard reaction emoji are kept. A missing record
therefore means "unknown", never "no reaction". It is used in two places:

- A clear with no `emoji` always asks Telegram, whatever the record says. The
  receipt has `status: delivered`, `action: clear` and reaction status
  `cleared`, and names the removed emoji when the record knew it. Otherwise it
  says the bot has no reaction there now and that Telegram does not say
  whether one was there, so the model does not invent an emoji.
- A clear with an `emoji` removes the reaction only if the record says that
  emoji is the bot's reaction on the message. When the record names another
  emoji or has none, nothing is sent and the error says so and tells the model
  to call again without `emoji`. Removing "the 👍" never silently removes a
  different reaction.

Clearing a reaction that is not there is not a failure. Telegram normally
accepts it like any other removal, without saying whether anything was there.
If it instead answers that the message was not modified, the receipt has
`status: success` and reaction status `not_set` and says nothing changed in
the chat, so the model can say so rather than claim a removal.

A clear is retried once after a network failure, like a set. Once the first
attempt's answer is lost it may have taken effect, so what the retry says is
read with that in mind. A retry that succeeds reports the reaction gone, not
that this call removed it. A retry answered "not modified" confirms only that
no reaction is there now (`status: delivered`, reaction status `not_set`), and
names no emoji. A retry that is refused or fails, for a set or a clear, is
`delivery_uncertain`, never a definite failure, so it blocks further tools that
turn like any other uncertain side effect.

`react_to_message` is not served from the per-turn result cache: each call
changes what the next one finds, so an identical set after a clear reaches
Telegram again.

Refusals are explained to the model for both actions: reactions disabled, an
emoji the chat does not allow, a message that was deleted or does not exist,
a chat the bot can no longer find,
missing rights, flood control (with the wait Telegram asks for), and a bot that
was removed or blocked each get their own
wording, and any other refusal passes on Telegram's short reason. Removal uses
the same Telegram call as setting on every chat type, so there is no chat where
it works differently; the bot-wide request budget applies to both.

Reaction changes made by users are recorded as context events only where Telegram
delivers them: in groups and channels where the bot is an administrator, and
never for reactions set by bots.

`/code`, `/emoji`, `/decide`, `/summarize`, `/image`, `/edit-image` and `/speak` also record content
requests and responses. `/image`, `/edit-image` and `/speak` use their respective providers
directly, without a chat model call. Administrative controls are not tools.
History is shared within a chat/forum topic, not across topics or chats.
Long replies and their continuation messages stay in the originating forum
topic. Replies in ordinary supergroups also carry a thread ID, but it names a
reply chain, not a topic, so it is neither sent back nor used as a conversation
key. The system prompt (`/system` and `/characterize`, both admin-only) and
autoreply mode (`/autoreply`) belong to the conversation too, so each forum
topic has its own. A stored prompt is plain text: braces in it are literal
(only `{USERNAME}` and `{MAX_LEN}` are substituted), so a prompt containing
JSON or code cannot break every later turn.
`/clear` resets the current conversation's transcript, summary, tool context
and system prompt, in that topic only. Without `SECTOR_AI_DATABASE_URL`, history
is lost when the process exits. See [SQL persistence](../README.md#optional-sql-persistence).

`/usage` lists each model and workload separately. Its cache hit rate counts
only requests whose backend reported cache use, and says "no cache data" when
none did.

With `SECTOR_AI_LOG_LEVEL=DEBUG`, context diagnostics distinguish token counting,
compaction requests, and reply streaming. python-telegram-bot's own DEBUG loggers
are kept at `INFO` or above because they log complete Bot API payloads and
incoming updates, which can contain approval cards or replies quoting them; the
application's other DEBUG logs remain enabled. Compaction traces include estimated
input size, timing, output character count before truncation, finish reason,
and provider-reported token usage (including reasoning tokens when available).
Reply traces report time to first chunk and first visible text separately from
total stream time. These trace lines do not include prompt, reply, or reasoning
text; other existing log lines may still contain chat content.

## Reply buttons and interactions

Agent text replies carry no inline keyboard unless the model asks for one.
With `SECTOR_AI_REPLY_BUTTONS=true` (the default) a tool-capable model can
stage one to four buttons for its reply with
`offer_actions`, each with a label (1–30 characters), an action (`ask` or
`delete`) and, for `ask`, a prompt (at most 500 characters) saying what
pressing it should ask for. An optional `row` (1–4) puts buttons on the same
line; when it is omitted the bot balances rows by the labels' approximate
display width, counting emoji and pictographic symbols as two columns, and
gives an unset `delete` its own last row. Buttons without a row follow the rows
the model named; an explicit row is used as given. The
model decides when a follow-up genuinely helps;
setting `SECTOR_AI_REPLY_BUTTONS=false` removes the tool and every button. The
tool sends nothing itself. Called before any text, it stages the buttons and
its receipt says they will be attached to the next final text reply. Models often
write their text and call `offer_actions` in the same response instead; if that
text was fully delivered it is the reply, so the buttons go on its last part
before the receipt is recorded, and the receipt either confirms that and tells
the model to end its turn, or reports that the edit failed. Such buttons are
one-shot: they never move to a later reply. When `offer_actions` was the only
tool in that response, the turn ends there without another model call, since
the reply is complete; otherwise an empty reply after them ends the turn without
an "empty response" notice. In a button follow-up turn, the button instruction
is replaced after the first delivery by a note that the press was already
answered, so a later model call cannot read it as a second press. Buttons never attach to text from
an earlier response. There are no URL buttons.

The callback data is `sector:<random token>:<index>`. The token is generated
with `secrets`, never derived from a chat, user, message or prompt, and the
whole value stays under Telegram's 64-byte limit. The token maps, in a
bounded registry in `bot_data` (restored when SQL is enabled), to the stored chat, forum topic, message
and action list. `SECTOR_AI_INTERACTION_TTL_SEC` (default 86400, capped at
172800 because Telegram hides callbacks older than about 48 hours) expires an
entry. At `SECTOR_AI_INTERACTION_MAX` (default 512), registration and SQL restore
evict spent keyboards first: a used follow-up or a Delete with no parts left
to attempt. In-flight clicks and Deletes with retryable parts keep their place
among live keyboards. Within each group the oldest keyboard goes first.
Without SQL, restarting expires old buttons. With SQL, a shorter TTL
can bring a saved deadline forward; a longer TTL cannot extend it. On the
first restore of an older SQL record without a deadline, the bot uses 60 seconds
from the button's original creation, the shortest supported TTL. Buttons already
that old expire immediately. Starting with `SECTOR_AI_REPLY_BUTTONS=false` expires
previously delivered buttons, including Delete. A callback cannot choose
a different action index or prompt; it is rejected if its message's chat,
forum topic, message ID or `/clear` generation differs from the stored state.
The interaction handler is registered before the `/models` callback, so the
picker keeps every non-`sector:` callback.

The callback is answered before any model work. Repeated deliveries of the
same `(token, index)` while it is in flight are ignored, so a double click
does not run a follow-up twice. A follow-up spends its button when it records
the press, so with SQL a click acknowledged but stopped while it waits behind
another answer runs if Telegram redelivers it after a restart, and a
redelivery after the press was recorded runs nothing. Every tap is saved once
before anything is answered, so a process that another one has taken over
answers no tap, not even a duplicate or a button it never saw, and removes no
keyboard. That costs one small database write per tap, including taps on
expired buttons and ones the cooldown rejects. Presses share a per-user, per-chat cooldown
(`SECTOR_AI_INTERACTION_COOLDOWN_SEC`, default 2 seconds; 0 disables it).
Every follow-up action removes the clicked keyboard before running, so one
button press cannot chain indefinitely. `delete` is allowed only for the user
who asked for the reply that carries the buttons, removes every recorded part
of a split reply, and answers the click without waiting for the model turn's
lock. With SQL enabled, each part is claimed before the delete request and
confirmed IDs are saved before the click is answered. If Telegram says a part
is already gone, Delete continues with the other parts and leaves that ID out
of the bot's deletion receipt. If Telegram refuses to delete an existing part,
the keyboard stays on the last part so a new click can retry. A restart never
retries a deletion whose outcome is unknown.

`more` and `again` run a real follow-up agent turn through the normal graph,
with the conversation lock, retained chat/topic history, tools, streaming and
timeouts. `explain` runs the same path with a brief-explanation instruction.
`again` asks for a genuinely different answer rather than a continuation. The
press is recorded as an untrusted `HumanMessage` observed event (name
`telegram_event`) carrying the action, label, message ID and a bounded excerpt;
the instruction itself is a turn-scoped system-prompt suffix and is never
stored in history. This keeps model-written labels and prompts out of the
system role and avoids a mid-conversation `SystemMessage` that some chat
templates reject. The reply is sent as a reply to the button message, so it
stays in the same chat and topic; the follow-up's own reply can carry another
default or model-chosen keyboard.

Markup is attached only after streaming ends, by editing the last delivered
part's reply markup. No preview carries buttons, a draft final delivery gets
them once, and a long reply puts them on its last part. The registry stores
every part's message ID so delete can remove the whole reply. A turn that
delivers no text attaches nothing. If formatting is rejected, the plain retry
is delivered first and the model-requested keyboard is attached afterwards; if
the markup edit fails, the reply remains delivered and the button state is
discarded.

## Skills

A skill is a named instruction bundle: a lowercase slug, a one-line
description, and a plain-text body. Skills are guidance for the existing agent,
not executable code. They cannot add tools, bypass `SECTOR_AI_DISABLED_TOOLS`,
change MCP allowlists, grant permissions or alter admin controls. A skill's
body is always treated as user-authored guidance below system instructions and
the current request.

`SECTOR_AI_SKILLS_ENABLED=false` turns the feature off without deleting
anything. `/skill` commands and `SKILL.md` uploads reply with a disabled notice,
approval-card clicks are refused, and the `/start`/`/help` text and Telegram
command menus omit `/skill` (the handler stays registered so a typed `/skill`
gets the notice). The model is offered neither `use_skill` nor
`propose_skill_change`, with no skill catalog or guidance in its prompt,
including when old skill tool schemas are still stored in conversation data.
Previously stored skill activations (their activation block is stripped, keeping
the user's request) and loaded `use_skill` tool results (replaced with a
content-free disabled result) are omitted from model prompts, compaction, token
counting and generation commands while skills are disabled, without changing
stored history. Observed events, edit corrections and legacy reaction tool receipts created
while skills were enabled also omit activation excerpts when projected with
skills disabled.
Free-text summaries already generated before disabling are not rewritten, so
clear the conversation if a summary may have reproduced a skill body. Saved
skills and unexpired pending drafts stay stored and become available again when
the setting is re-enabled, subject to their normal expiry and cleanup rules.

### Scope, storage and permissions

- **Personal** skills use scope kind `user` and the private chat's user ID. They
  are available only in that user's private chat; personal skills are never
  offered in groups. Every access path requires an integer effective user ID
  equal to the private chat ID, so a private-scoped update naming another sender
  gets no scope, tools or catalog. The user owns them. Business and guest
  updates (`business_message`, edited business messages, `guest_message`, and
  messages carrying business/guest markers), and channel direct-message topic
  updates (`is_direct_messages` chats or messages carrying
  `direct_messages_topic`) are rejected by a gate registered before every other
  handler and again at the top of `run_agent`; they are never bound, ingested
  or allowed to address ordinary chats that share a numeric ID. A configured bot admin running a command in a business context is
  not exempt.
- **Group** skills use scope kind `group` and the group chat ID. All members and
  all forum topics of the group share them. Group admins (Telegram status
  `creator` or `administrator`) and configured bot admins manage them; any
  member can list and use them. Anonymous group admins are recognized from
  Telegram's anonymous-admin marker (or its reserved GroupAnonymousBot identity
  on a card click) and attributed to the group ID. Other admin
  checks call `getChatMember`, cache the answer for 60 seconds for tool
  availability, and check live again on confirmation; a Telegram error counts
  as unauthorized. Telegram may require the bot to be a group administrator to
  look up other admins; when it cannot, configured bot admins can still manage
  the group's skills. Channels are not a skill scope, and a channel's direct-message inbox topics
  are rejected as unsupported conversations because each topic belongs to a
  different correspondent.
- Active rows live in `sector_skills`, keyed by bot, scope kind, scope ID and name,
  with an immutable random incarnation ID per creation, description, body, an
  incrementing revision, creator/editor IDs and timestamps. They are not stored
  in chat or topic payloads, so `/clear` keeps them, all topics see an edit, and
  a write is a small compare-and-set transaction under the same chat-store lock
  and ownership fence as other writes. A stale draft must match both
  incarnation and revision: deleting and recreating a skill starts a new
  incarnation at revision 1, so old approvals cannot overwrite or delete the
  replacement. Reads query the database each turn, so another process or an
  edit takes effect without a stale cache. Skills require SQL persistence;
  without it the commands say so and no model skill tools or catalog are
  offered.
- Limits are configurable: `SECTOR_AI_SKILLS_MAX_PER_SCOPE` (20),
  `SECTOR_AI_SKILL_DESCRIPTION_MAX_CHARS` (240) and
  `SECTOR_AI_SKILL_BODY_MAX_CHARS` (3000). Names allow lowercase letters,
  numbers and single hyphens, up to 48 characters; `list`, `show`, `new`, `edit`,
  `delete`, `help` and `use` are reserved. Description and body reject C0/C1
  controls (except newline/tab in the body), Unicode format characters
  (direction marks, zero-width characters, joiners, BOM, soft hyphen, tag
  characters), line/paragraph separators and other default-ignorable code
  points (except the emoji presentation selector U+FE0F), so nothing invisible
  can hide in a full-preview card. Ordinary emoji remain allowed. On a turn
  whose request explicitly asks to create, update or delete a skill, the
  `propose_skill_change` tool description and field descriptions include the
  active name rules, configured description/body limits and per-scope cap;
  ordinary turns keep the compact schema. When the turn's sanitized user input
  (including combined batch messages and transcribed voice, but not document
  contents) asks to create or deliver a `SKILL.md` file while skills are
  enabled, a turn-scoped system note gives the Agent Skills frontmatter rules
  and these limits; ordinary turns do not carry it, and it is absent when skills
  are disabled. Button turns use the selected button prompt as the request, not
  the earlier bot reply.

### Commands and explicit invocation

`/skill` lists, `/skill show <name>` displays the full definition, and
`/skill new <name> | <description>` / `/skill edit <name> | <description>` parse
the description from the first line and the body from the following lines.
Both validate the definition and post a create or update approval card without
changing any active skill (only a pending draft is stored); `/skill delete
<name>` posts a deletion approval card. No active skill changes until an
authorized manager confirms the card through the same callback path used by
model drafts. Management commands are serialized
conversation controls and persist their update receipt before replying or
posting the card, so a redelivery cannot create or delete twice.

`/skill <name> [request]` (or `/skill use <name> [request]`) runs an ordinary
agent turn with `force=True`; the `/skill` command text is stripped like
`/chat`, and an optional request remains in the user message. At the start of
the turn, under the conversation lock, the scope's skills are read once into an
immutable snapshot. An explicit invocation selects its skill from that snapshot
and pins its revision. After the user message is ingested, the activation block
and its metadata are appended to that same user-message entry as clear
lower-trust context. The entry is identified by its Telegram message ID and
metadata kind, never by its sender-derived message name, so a username such as
`telegram_event` cannot defeat the attachment. Keeping request and activation in
one entry means history trimming or the message cap can never preserve the
skill while dropping the request it was meant to apply to. The activation is not a system message, does
not persist as a setting, and is not stored outside the transcript. `/clear`
removes it with history; compaction treats it like any other context. The skill
still works when tools are disabled or the model cannot call tools.

### SKILL.md import

Uploading a single document named `SKILL.md` (case-insensitive) in a private
chat or group proposes creating or updating a skill for a manager to confirm.
The trigger is the document filename seen by the document handler; no command
or caption is required or parsed, and captions on the upload are ignored and
not retained. The handler intercepts the upload before album collection or
ordinary document extraction, so its content never becomes an ordinary
document record, prompt input, retained history, `sector_messages` row or log
line. Scope and manager authorization (private-chat owner; group admins and
configured bot admins, including anonymous admins) are checked before any
download; unsupported business/guest/direct-message conversations are refused
by the existing gates. Album uploads are refused, as are files that are not
strict UTF-8 (an optional UTF-8 BOM is accepted), are empty, or exceed 64 KiB
(checked against Telegram's declared size, the file size returned by Telegram
and raw bytes streamed with identity encoding in bounded chunks, stopping as
soon as the cap would be exceeded; unexpected content encodings or an
unavailable bounded client fail closed, with a bounded download timeout). Raw
bytes are decoded, parsed and discarded, never stored. Parsing runs off the
event loop, and malformed or explicitly tagged YAML constructor failures
become a content-free validation error without logging ignored field values.

The file must start with Agent Skills YAML frontmatter between `---` lines:
required `name` and `description`, plus the optional fields `license`,
`compatibility`, `metadata` and `allowed-tools` defined by the Agent Skills
specification. Only `name` and `description` are used, validated through the
same skill validation as `/skill` (name slug and reserved words, 240-character
default description limit, 3,000-character default body limit, control and
invisible-character rejection); the parent-directory name match from the
specification does not apply to an uploaded file, and the Markdown after the
frontmatter is the body. The optional spec fields and any unknown extension
fields are accepted but ignored and listed in an "Ignored frontmatter fields"
line on the approval card before the manager confirms; none of them (including
`allowed-tools`) are stored or applied. The YAML loader rejects aliases/anchors,
duplicate fields, non-text field names and non-mapping frontmatter. If the
parsed name already exists in the scope, the card proposes an update against
that skill's current revision and incarnation (confirmed with the usual
compare-and-set, so a concurrent edit conflicts); otherwise it proposes a
create within the per-scope limit. The pending draft records source `import`
and otherwise uses the existing approval, persistence, expiry, cap eviction,
`/clear`, erase and draft-privacy rules. The upload message is recognized
structurally as a draft by filename, registered in the durable draft-message ID
list immediately after binding and before any reset, conversation-lock wait,
download or reply, and an edit of it records only the omission marker. An edit
that replaces an ordinary attachment with a SKILL.md (stored or queued in an
in-flight turn) stores a content-free "not extracted" document placeholder,
never downloads or extracts it, and keeps album slot alignment. Parse and
download failures reply with content-free messages and log only the exception
type.

### Model catalog and loading

The same turn snapshot feeds the catalog, `use_skill`, and proposal baselines;
`prepare_node` does not reread skills, so concurrent edits from another topic
cannot produce a turn with mismatched revisions. `use_skill(name)` is a
read-only lookup (`effects=NONE`) over that snapshot; its tool result contains
the description, revision, incarnation and body with the same lower-trust
framing. The model receives a catalog of names, descriptions and revisions as a
trailing system message clearly labeled as untrusted metadata, so the stable
prompt prefix stays cacheable and only descriptions (not bodies) are visible
before a use.

Request construction, token counting and compaction share
`SectorContext.add_agent_system_prompt`, which inserts the agent guidance and
the catalog; a changed catalog therefore changes the counting fingerprint and
is included in compaction pressure and exact counts. Before binding tools,
`prepare_node` budgets the catalog deterministically against the residual room
left after the mandatory conversation prompt, base tool schemas, the guidance
notes that retaining the skill tools adds, and the schema room for the optional
skill tools themselves. That limit is
`min(0.9 * window, generation_input_budget("chat", window))`; the catalog
receives at most 1024 estimated tokens and at most 25% of the residual. If the
full catalog exceeds that, descriptions are truncated to plain prefixes and the
longest per-skill length that fits is found by monotonic binary search (measured
with the conservative local estimator; a short note says descriptions are
shortened, omitted when no description is present); if even the names-only
catalog does not fit, both skill tools are removed so ordinary chat keeps room.
When the initial sizing would drop the skill tools/catalog, one automatic
compaction attempt is made before dropping them, so a turn about to be
compacted does not lose skills sized against the pre-compaction history. If no
skills exist yet, the manager-only proposal tool is kept only when at least 128
residual tokens remain. The base projection for this budget uses structured
tool history whenever a skill tool could be retained, even if all ordinary
tools are disabled. Immediately before the first model request,
after restored reply media and pending image descriptions are in the prompt, a
final fit check again: if it still exceeds the budget while skill tools are
offered, those tools and the catalog are removed, the model is rebound to the
remaining tools (or plain chat), and the prompt is rebuilt and rechecked. If it
still exceeds the budget, safe history trimming is retried under the reduced
overhead regardless of whether skill tools were offered (and in the plain-chat
path too), before an oversized-prompt error is raised. This preserves an answer
that the same request without skills, or after trimming unrelated older
history, could have produced. The exact budgeted string is stored
in `skill_catalog_prompt` and is the one used for requests, counting and
compaction. The presence of a pinned
catalog key (even an empty one) prevents active-turn counting from reading newer
rows than the turn snapshot. After turn cleanup that key is gone while the last
tool schemas remain, so a standalone `/tokens` or pre-turn count rebuilds the
current scope's catalog for those skill tool schemas. Documented limit:
standalone counting still derives skill-tool availability and guidance flags
from the last agent turn's schemas, not from a new availability calculation,
and budgets reconstructed descriptions against the whole usable input limit
rather than active residual room. If the first skill is created after a turn
that had no skill schemas (or the last skill is deleted while those schemas
remain), or dense descriptions truncate differently under residual budgeting,
the standalone count can differ from the next agent request until that request
runs; active turns always use their own freshly built tools, residual budget
and pinned snapshot. If `use_skill` is disabled
while `propose_skill_change` remains available to a manager, the catalog is
kept for management but explicitly says no lookup tool is available and does
not instruct the model to call one. If the complete tool result would exceed
`SECTOR_AI_TOOL_RESULT_MAX_CHARS`, `use_skill` returns an explicit error
instead of a truncated skill. A loaded skill is not reapplied automatically on
later turns; the catalog remains available and the model may load it again when
relevant.

### Model-proposed changes and approval cards

`propose_skill_change` is offered only to a sender who can manage the current
scope (rechecked live when it is called). It validates the definition, checks
the scope limit and requires update/delete targets to exist. Its baseline is the
target's revision and incarnation from the model's turn snapshot, never a freshly
read row: if another topic changed or removed the skill after that snapshot, or
a create target already exists in it, the tool refuses before any card is made.
The confirmation later compares against that same baseline again.

The tool posts a separate card showing the complete scope, name, description and
body in plain text, with no truncation: if the complete preview would exceed
Telegram's 4096-character limit, the proposal is refused. Model- and
command-proposed content is never written to active `sector_skills` by the tool
or command handler; after the card's confirmed message ID it is stored only as
a pending draft in `sector_skill_drafts`. A
proposal-bearing assistant response keeps only allowlisted tool-call blocks
with validated action/name values before that message is appended to history
or persisted: canonical `tool_calls` and v1 structured `tool_call`/`tool_call_chunk`
content blocks are rebuilt from explicitly permitted fields only (arbitrary
extra fields are dropped), while visible prose, text blocks,
reasoning/thinking blocks, other content blocks, raw provider kwargs (except
the bot's own `telegram` envelope) and the entire `response_metadata` are
dropped. Companion tool calls in the same proposal-bearing response are
suppressed (not executed or retained), so their arguments cannot repeat the
draft or stage draft-derived buttons; this also applies when the proposal is
present only as an invalid structured block (no executable proposal call),
which suppresses the entire batch. The `Agent Result` log replaces visible
response text with a placeholder whenever a `propose_skill_change` call is
present, including malformed calls in `invalid_tool_calls`, so prose or inline
reasoning cannot leak the draft through logs. An interrupted or
unsupported-tool stream replaces partial draft prose with a fixed omitted
notice before saving, and a proposal-bearing response cannot attach follow-up
buttons or supply their stored reply excerpt. Every delivered (including
multipart or partially delivered) Telegram message from a proposal response is
registered for reply/excerpt exclusion before validation or completion
branches can exit, including on agent-deadline cancellation/timeout, with the
exclusion list persisted before the frame unwinds. Retained history and prompt logs keep only a validated
action and slug. The full arguments travel only through transient graph state
to the tool.
Schema-validation failures for a proposal return a value-free receipt instead of
jsonschema's offending-value message, and an unexpected exception from the
proposal tool likewise returns a fixed receipt and logs only the exception
type, so malformed arguments or drafted content cannot leak through a rejection
either. The tool's receipt says the card was posted and
that nothing has been applied. The pending draft is stored only after
Telegram returns the sent card's message ID; a rejected, uncertain, timed-out
or ID-less delivery leaves no confirmable draft.

Pending drafts are persisted in `sector_skill_drafts` (distinct from active
`sector_skills`, which are never changed until confirmation) and cached in a
bounded in-memory `SkillProposalRegistry` keyed by an opaque random token;
callback data is `skill:<token>:confirm` or `skill:<token>:cancel`, never
content. Drafts survive a restart and can be loaded from SQL by token; they
expire after `SECTOR_AI_SKILL_PROPOSAL_TTL_SEC`, are evicted at
`SECTOR_AI_SKILL_PROPOSAL_MAX` (oldest first within the same conversation,
falling back to other conversations only when the global cap still needs
room), are discarded by `/clear` for their chat/topic, and are deleted when
confirmed or cancelled. While SQL storage is available it is authoritative for
draft existence and expiry: a stale in-memory registry entry whose row was
pruned, cleared or erased is discarded instead of being confirmed from memory. A card requires a
confirmed integer message ID and an accessible message; a callback is bound to
that message ID, its chat, forum topic and the conversation's
`interaction_generation`.
Callbacks are registered before the `/models` fallback.

A skill callback first takes its place in the conversation's arrival order,
before authorization, acknowledgement or other slow work. A `/clear` that
arrived before the click has already applied, so the old generation expires the
card; a `/clear` that arrives after the click waits for the callback's place.
A personal draft needs the private-chat owner; a group draft needs a current
group admin or configured bot admin. The click's preflight check gives a clear
alert to an unauthorized caller and leaves the draft unconsumed; an authorized
click is acknowledged early, without waiting for earlier turns or the
conversation lock.

The authoritative decision for both Confirm and Cancel then runs inside the
callback's registered place and the conversation lock, in arrival order. It
looks up the token again, rechecks generation and expiry against the registry
clock, and rechecks group membership live; only then does it claim the token.
An earlier Cancel therefore wins over a later Confirm even when the later
clicker's membership lookup finishes first, and a click whose admin was demoted
or whose draft expired while it waited for the lock does not mutate or consume
the draft for an authorized manager. Cancelling claims and deletes the draft;
confirming claims/deletes the draft and applies its compare-and-set change in
one SQL transaction, so a database failure rolls back the claim and leaves the
draft intact, while a business refusal (already exists, limit, conflict,
missing baseline) still consumes the spent draft. The `skill_changed` event
recording runs before the place is marked stored, so `/clear` cannot complete
between the check and the mutation. Create requires the name still
absent; update/delete require the current incarnation and revision to equal the
draft's baseline. A conflict, limit or already-existing name changes nothing and
edits the card to say not saved. On success the card is edited to the saved
revision (or deleted) and its keyboard is cleared. The observed event records
scope, actor, action, name and revision (for a deletion, the revision that was
removed), never the body. Anonymous-admin attribution is centralized through
`skill_actor_id`: both commands and confirmation callbacks record the group's
negative ID rather than the reserved anonymous-bot identity. The model cannot
create a confirmation callback or press it through reply buttons; after
confirmation, saving is performed only by the callback handler, whether the
card came from `propose_skill_change`, an uploaded `SKILL.md` or `/skill new`,
`/skill edit` or `/skill delete`.

Skill mutation audit logs contain scope, name and revision, not the body.
Pending draft descriptions and bodies are stored only in
`sector_skill_drafts` (never active `sector_skills`) and are kept out of
retained history, `sector_messages` and prompt logs as described above, and the Telegram library's
DEBUG payload loggers are kept at `INFO` or above even when the application log
level is `DEBUG`. Replies to, pins of, reactions to and edits of an approval
card, a `/skill new`/`/skill edit` command draft, an uploaded `SKILL.md`
document, or a proposal-bearing assistant message do not copy the draft back:
approval cards, draft commands and `SKILL.md` uploads are recognized
structurally (including external replies whose target carries a `SKILL.md`
document, even when source IDs or chat are absent or differ), and
proposal-bearing assistant messages are remembered by a chat-wide durable list
of numeric message IDs only (never their text, never evicted). Editing a draft command or `SKILL.md` upload records the edit event
with its text omitted rather than storing the draft (and its edit receipt
hashes the omission marker rather than the draft text), including malformed
commands and ordinary messages edited into a draft command before the prefix
is removed. Structurally recognized draft commands, `SKILL.md` uploads and
draft album captions register their
message IDs before `run_agent` awaits media loading, immediately after binding
in `handle_album_item` (before collection, flush, or a late-item join), and
again in `make_user_message`, so a later edit removing the prefix (even during
media loading or collection) is still excluded and a quote arriving before the
album flushes cannot copy the draft. Structurally recognized draft edits
(`handle_edited_message` and `handle_message_edit`) register immediately after
binding, before waiting for resets or the conversation lock, so a cross-topic
quote arriving while the edit waits cannot copy the draft. Approval-card IDs
are registered when posted and again before a callback edits the card away
from its recognizable text. Proposal-bearing assistant messages are rebuilt
from explicit allowed fields (`content` with allowlisted tool-call blocks and
sanitized `tool_calls`) rather than mutating the provider object; provider
top-level extras (`reasoning_content`, `provider_specific_fields`, etc.) and
`usage_metadata` (recorded separately from the stream) are not retained on
them. Model-supplied proposal call IDs, which may contain arbitrary text or be
malformed objects, are replaced with generated internal IDs used consistently
for retained calls, structured content blocks and tool-result receipts. If a
proposal response's content was a list with tool-call blocks, retained
structured blocks are reconstructed solely from those sanitized canonical
proposal calls (never from provider blocks, even ones sharing an ID or naming
another tool); unmatched or ambiguous provider blocks cannot contribute names,
IDs or arguments. The only `response_metadata` kept on the rebuilt message is
the validated `output_version="v1"` discriminator when structured content was
retained, so Ollama v1 histories remain usable on later turns.

Legacy OpenAI `function_call` payloads (`additional_kwargs["function_call"]`
and both raw list-valued `content` and v1 normalized `function_call` content
blocks) naming `propose_skill_change` are recognized during incremental and
aggregate inspection through one dictionary/attribute accessor covering direct
and nested `function.name` shapes, even though they are not executable, so
proposal-bearing prose around them is still omitted even when LangChain
normalization would drop or wrap the raw block. Proposal call names are also
matched against concatenated chunk fragments, and unindexed legacy
`function_call`/`function_call_chunk`, modern `tool_call_chunk` blocks and raw
`additional_kwargs["tool_calls"]` entries whose name fragments concatenate to a
proposal tool name are classified conservatively as proposal-bearing (fragments
are grouped by stable call ID first and then across ambiguous interleaved
fragments while preserving repeated fragments in order), making detection
independent of chunk boundaries. Provisional intermediate matches are
reconciled against the completed response only when every final call name
positively resolves to a registered tool identity and every recorded
proposal-looking fragment belongs to that resolved identity (a name that is
merely a substring of a registered identity keeps the provisional proposal
evidence), and explicitly registered tool identities (including MCP tools
whose names contain `propose_skill_change`, even while streamed as
prefix/middle/suffix fragments that later resolve to the registered identity)
are not misclassified unless independent proposal evidence is present.
Malformed tool-call finish reasons such as `malformed_function_call`,
`tool_use_failed`, `tool_use_error` or `invalid_tool_arguments` mark the
response proposal-uncertain in both agent and plain-chat streams even when no
canonical calls survive.
Proposal uncertainty is classified before an unsupported-tools error triggers
fallback, so its partial prose is still omitted, while ordinary unsupported-tool
wording such as "tool calling is not supported" is not itself treated as a
proposal/parser marker.

Model-stream failures have their provider exception text and cause chain
replaced with a fixed safe error before delivery logging, so validation errors
that quote raw tool arguments cannot leak through logs or tracebacks. When the
failure is a provider parsing/validation/response-shape error (pydantic
validation, output parser/JSON errors, `ValueError`/`TypeError`/`KeyError`/
`AttributeError` or parser exception classes anywhere in the exception graph,
provider metadata recursively carrying `reason`/`tool_use_failed`/explicit
failure codes (`tool_call_failed`, `function_call_failed`,
`invalid_function_call`, `malformed_function_call`, `function_call_error`) and
human-readable wording such as "malformed function call", "function call
failed" or "tool call arguments are not valid JSON" or explicit `propose_skill_change` / "failed to call a function"
wording in attributes,
exception `args`, `__cause__`/`__context__` chains, non-dict mapping bodies
(`Mapping` implementations such as `MappingProxyType`/`UserDict`) and SDK
response/object bodies with their `__dict__` or common payload attributes,
serialized JSON upstream payloads and nested detail arrays, or error bodies
containing a `failed_generation` key anywhere at bounded depth), one shared
cumulative
traversal/character budget covers the whole exception graph; byte payloads are
decoded only within the remaining budget, and exhausted inspection bounds are
treated conservatively as parse-uncertain, including OpenAI and Ollama streamed
parsing errors. Malformed tool-call data
may then have prevented proposal detection: any partial response is treated as
proposal-uncertain, its delivered message IDs are registered for draft
exclusion durably, and its prose is omitted from retained history, SQL and logs
instead of being saved. Ordinary transport/connection/HTTP failures are still
sanitized for logging but keep saving delivered partial text. Payload-bearing
Pydantic serializer warnings (`Pydantic serializer warnings:`) are narrowly
suppressed around model-stream iteration via a ref-counted shared scope filter
inserted directly and removed by identity on the last exit (so overlapping
async streams cannot restore stale warning policies and a pre-existing
identical host filter is preserved), plus in logging setup, so
dictionary-valued tool arguments cannot expose drafts on stderr. `unsupported_tools()`
checks the HTTP status before recursively inspecting bounded attributes,
mappings, object bodies, exception arguments and cause/context chains under a
shared cumulative item/character budget, so huge, numerous or invalid UTF-8
arguments are never stringified or decoded wholesale.
Proposal detection is tracked per streamed chunk and per intermediate aggregate
as well as on the final aggregate, so repeated or fragmented streamed tool-name
deltas cannot evade sanitization. Incomplete proposal-name prefixes are tracked
as provisional evidence while a stream is incomplete, so an interrupted or
unsupported stream cannot leak prose just because the full proposal name never
arrived; a completed response withdraws provisional evidence only when every
call resolves to a registered tool identity and every fragment belongs to that
identity. Malformed finish reasons under normalized/finish/done/stop/raw finish
keys, including enum values, are treated as proposal-uncertain. The plain-chat
fallback (`stream_chat`) applies the same result-log suppression, markup guard,
draft-message registration and omitted-text persistence.
Tracked-ID matching for external replies is scoped to the originating chat so
a different chat's ordinary message with the same numeric ID keeps its quote. An edit queued while ingestion is still running replaces the queued
draft text or caption with the omission marker (preserving sibling album
captions); a restored replied-to media message, assistant tool-response reply
metadata and the autoreply engagement context use the same sanitized text and
never reimport a draft caption or command. Previously staged reply buttons are
never attached to a proposal-bearing response, and ordinary bot-sent code
(including anonymous group administrators' preformatted messages) is not
mistaken for a skill draft. For an album caption draft edit, only the edited
caption is replaced with an omitted marker; unrelated sibling captions remain
intact. An unauthorized
admin-command attempt logs only the Telegram-validated bot-command entity
token (never trailing message text), update ID, chat ID and actor ID; it never
serializes the Telegram update, so a replied-to approval card cannot leak
through the warning log. Replying to an approval
card does not copy its text or a selected quote into the automatic `reply_to`
metadata, and pin events and reaction receipts do not copy it either:
`message_excerpt` excludes approval cards centrally. The card is recognized
structurally as a bot-sent approval message, even after its proposal expired, was
cleared or the bot restarted. Once a skill
is actually loaded or invoked, its instructions are part of conversation context
and tool results, so they can appear in prompt logs when
`SECTOR_AI_LOG_PROMPTS=true`, just like other tool output; they are visible to
the chat's members and are not a place for secrets.

## Time, metadata, events, and engagement

Each update supplies a current UTC-time snapshot and observed chat ID, type,
title and username. Forum topics include their ID and any name/status observed
through topic service messages; the bot does not guess names for existing topics
whose creation/rename it did not see. Metadata is kept in process with the
conversation, not in a separate memory database.

Model-visible message envelopes contain available message IDs, UTC send/edit
timestamps, sender ID/username/display name/chat type, and explicit reply targets.
Anonymous admins and channel posts are attributed to the sending chat, not to
Telegram's placeholder `from` user. A forwarded message keeps the forwarder as the
sender of this chat's message and adds a `forward` block naming the original author
or chat, the original date, message ID and author signature; a channel post
automatically mirrored into its discussion group is marked `automatic`. Telegram
sends only a display name for a user who hid their account in forwards, so no ID or
username exists to recover. Reply targets include their sender, timestamp and up to
600 characters of text/caption, even for replies to other people, other chats, other
topics or messages outside retained history. Cross-chat targets carry the source
chat and sender, but Telegram sends no text for them; a quoted reply records the
quoted text, a replied photo is marked but not downloaded, and a replied sticker
is marked with its emoji and set (its file ID stays in the internal record). The bot does not fetch the entire
reply chain. Assistant replies and tool events also carry timestamps. Compaction is instructed to preserve important dates and reply
relationships, but cannot guarantee verbatim retention of every metadata field.

Assistant messages are shown to the model without their own `[telegram ...]`
envelope. Repeating that envelope on the model's prior output taught it to
imitate the marker. The trust note explicitly forbids reproducing it, and every
complete envelope is removed before delivery, wherever it appears and during
streaming, with the line break it leaves behind. A partial envelope at the end
of the stream is held back until it completes or the reply ends, so a model
copying one cannot leak it mid-message. Text that merely looks like a marker
(such as `[telegram docs]`, or braces that are not JSON) is left alone.

Joins/leaves, pins, chat-title changes, and forum-topic create/edit/close/reopen
service messages are recorded as attributed events. They never start agent turns
on their own, even with autoreply enabled.

Each of the chat's labels in the snapshot (title, type, username) comes from the
newest update that carried that label, ordered like edit receipts: by Telegram's
time for the update's event (send, edit or reaction time), then by update ID. Each
label keeps its own order, and an update moves only the labels it carries. An
update handled later, because it waited behind another answer or was redelivered
after a restart, cannot bring back a label that a newer one replaced; a title
change is ordered the same way. Telegram sends a chat's whole Chat object in its
updates, so one without a username means the chat dropped it, and the stored
username is removed (in the same order); an object that is not that chat's full
Chat says nothing about fields it lacks. Only an update with its own Telegram
time takes part. A button tap (its message is the keyboard, sent earlier), a poll
answer, a poll result or an edit without its own `edit_date` never sets labels or
moves their order: when the bot handles one says nothing about when the chat
looked like that, and could drop a rename Telegram dated earlier. Labels a tap
shows are picked up by the next dated update instead.

Message and channel-post edits are intercepted before command or photo
dispatch. Live-location updates, which Telegram sends as a stream of edits, are
not edits of anything said and are ignored, as is any textless edit of a message
that was never stored (one the history cap or compaction has since dropped was).
A caption edit keeps the photos already stored with the
message; a photo the edit replaced is downloaded again and the event says so. An
edit of any item of an album matches the album's entry, which holds every
item's caption: the edit replaces that item's caption there, and the event
carries the item's new text. The entry keeps the album's reply, whichever item
made it: an edit cannot change what a message replies to. If the original is retained, its current text/caption is replaced and
a correction event records its ID, edit time and bounded before/after excerpts.
If the original has been compacted or was never seen, the event records the
available updated content without pretending the original is known. If it is
compacted, or dropped by the history cap, after the edit, its latest
correction is then shown whole instead of as an excerpt, to the answering
model and to compaction alike: nothing else holds the rest of the text. Stale edits
are ignored. Edits never rerun tools, regenerate images, clear history, or alter
already-delivered polls/artifacts. This is bounded context, not a complete
revision archive.

`create_poll` generates the full poll shape: a regular poll, or a quiz with
`correct_option_ids` (0-based option indexes, sorted and validated against the
generated options), `allows_multiple_answers`, an `explanation` (quiz-only,
200 characters, at most two line feeds), a `description` (1024 characters),
`shuffle_options`, and an `open_period` (5 seconds to 30 days) or a `close_date`
(ISO 8601 UTC, same window; the two are mutually exclusive). A close time that
drifted under Telegram's 5-second floor by send time fails precisely, without
the doomed API call. The tool accepts
the same fields as explicit controls, which are validated before any generation
(a self-contradictory or unsatisfiable setting fails immediately with a precise
error instead of burning the repair attempt), appended to the generator's task
input, and override whatever the generator produced (a quiz with several
correct options always allows multiple answers, since a single-choice quiz
cannot carry an answer key of several options); when quiz mode is forced but
the generated answer key is missing or invalid, one repair attempt shows the
model what failed before the request fails. Delivery keeps a single
`reply_poll` call and only passes the fields that are actually set, so a plain
poll is sent exactly as before. A quiz can carry several correct options, which
implies multiple answers.

When a bot-created poll is delivered, its poll ID is registered with the origin
chat, topic, message ID, question, option text, poll type and answer key. Votes
on registered polls are
recorded as context-only events naming the voter and the options they chose;
for quizzes the event also says whether the chosen options were the correct
ones. A
retracted vote is recorded with no options. Vote events never start a reply.
Closed updates add the final aggregate totals and the quiz answer key. The
`stop_poll` tool closes an open tracked poll through `stopPoll`, marks its
registry entry closed, and records the same final snapshot itself, so the later
Telegram update does not record it twice: a poll records one final snapshot,
and later closed updates for it are dropped by the dedupe whatever their totals
say. A poll Telegram reports as already closed is marked closed even when its
own closed update never arrived, so selection moves on to an older open poll.
An uncertain close is reported as uncertain and never retried, because
re-closing a closed poll is an error. The
event the `stop_poll` tool records is staged until after all of that batch's
tool results — in an interrupted run too, where `_close_pending` appends the
missing results before flushing — so tool calls, their results and the event
stay together in
history; the `/stoppoll` command has no tool transaction and records at once.
If the staged event is never flushed, the later Telegram closed update still
records the snapshot. Bookkeeping after
Telegram confirmed a close never turns the receipt into a failure.
Results and votes go only to the
originating conversation and do not automatically close other polls. Repeated
updates are deduplicated by update ID. The registry retains the most recent 512
polls; eviction loses that routing, as does restarting without SQL. `/clear` unregisters polls for the
cleared conversation and discards any staged poll event, so later votes or
results cannot repopulate its history.
The Bot API has no method to fetch votes that were not delivered as updates,
so the bot cannot backfill a vote it missed while offline.

Reaction changes are recorded as context-only events naming the actor, the
target message's retained sender and a short excerpt, and the old and new
reaction types, including emoji, custom emoji and paid reactions. A removal is
recorded as a change with no new reaction. Anonymous reaction-count updates are
recorded as aggregate totals; a changed snapshot replaces the previous totals
event for that message, moves it to the current end, and identical snapshots are
ignored while their event remains retained. An identical snapshot restores a
trimmed event, and older snapshots are rejected. When a snapshot's total
includes counts that are not itemized in its reaction list (capped or malformed
entries), the event carries `other_count` for the remainder. These events never
start a reply. The observation switches are process-wide, but Telegram still
decides per chat whether to deliver: reactions arrive only in groups and
channels where the bot is an administrator, and never for reactions set by
bots, so observation is inherently per-chat and incomplete. Reaction updates
carry no forum-topic ID, so the bot routes them by the conversation that saw the
target message, keeps at most 2048 such routes per chat, and drops a reaction whose
target is neither routed nor retained in message history rather than guessing a
topic. SQL restores routes and retained history; without SQL, reactions to messages
seen before a restart are dropped. Most short command replies are sent outside
the retained transcript and are likewise unroutable. `/clear` forgets that
conversation's routes so later reactions cannot repopulate it. There is no
backfill for reactions made while the bot was offline or before it became an
administrator.

`my_chat_member` updates record changes to the bot's own status, explicit
permission flags and restriction expiry. Current observations are available
across every topic in that chat. A bounded chat-wide event list retains 16
changes and exposes up to two recent changes as context outside the root
conversation; it is not a separate persistent memory store. Old updates cannot
roll back newer permission observations. These observations do not grant
administrative command privileges or expand MCP tool allowlists.

Admin commands are matched against `SECTOR_AI_ADMIN_USERNAMES` and the stable
numeric `SECTOR_AI_ADMIN_USER_IDS`, so an account without a username can be an
administrator. Numeric IDs are given the admin command menu at startup once
Telegram knows their private chat; a username-only admin, or an admin who has
not started the bot, gets it after their first private `/start` or `/help`.

All these events are context-only. Polling explicitly subscribes to message
edits, poll votes, closed-poll updates, bot membership changes and, by default,
user reaction changes and anonymous reaction counts; it still does not subscribe
to other users' detailed membership changes. Setting a reaction is an outbound
tool action; the bot does not observe the reactions it sets because Telegram does
not deliver reaction updates for bots.
Telegram permissions/privacy mode still determine what reaches the bot. There
is no history backfill, deletion tracking, migration handling or
scheduled follow-up. `/clear` drops the current conversation's event history and
hides previous shared events there; current observed chat/topic labels and bot
permissions remain available.

`should_respond` is a separate, tool-free structured decision. It receives the
same time/chat metadata, the existing compacted summary, and up to
`SECTOR_AI_AUTOREPLY_HISTORY_MESSAGES` recent messages (default 8), including
observed events and textual tool outcomes. The latest incoming message is
explicitly identified and not duplicated after ingestion; its media are
described as ingestion stored them, so an attachment that failed to load
shows its failure marker there too. The decision is text only: no picture in
it, the latest message's, an earlier message's of its batch, an album's or
recent history's, carries its pixels, so none is marked as attached. A late
item of an album, judged as a message of its own, is decided about with every
other item of the album, as history holds them now, whatever the
recent-history count: the album's own items and earlier late items, captions
as edited, after a bot restart too; an item whose entry history dropped
appears as its latest correction, while history holds that. An album is one
message: any caption of it that mentions or replies to the bot addresses the
bot for the late item too, and a late item with nothing of its own to judge
(a video without a caption) is decided about with its album's captions. Only the latest message's own album is marked
as the same album as the latest; another album, which an earlier message of
the batch is an item of (its sender's text took that item over, say), is
marked as an album of the batch, each kept apart. An album whose answer has
already started is marked as context only, not part of the decision (that
answer covered it), whichever album it is, still kept apart. This decision neither
generates a new summary nor writes its boolean into conversation history.

The entire decision prompt is conservatively bounded by
`SECTOR_AI_AUTOREPLY_CONTEXT_TOKENS` (default 1536) and 75% of the model's context
window, whichever is smaller. Oversized excerpts are marked as truncated. The
raw latest text/caption is budgeted before its optional Telegram envelope, so a
large sender label or reply excerpt cannot crowd out the actual incoming text;
sender identity stays in that envelope, which is reduced first and omitted if
necessary. Setting the
history-message count to zero omits recent messages but retains the bounded
summary, metadata and latest input. If the decision prompt cannot fit or parsing
fails, the bot stays silent. Commands and direct-reply/mention routing still
bypass this model decision as before.

### Debouncing

A newer message can *combine* with an unanswered turn: it supersedes the turn,
and one reply covers both (a debounce takeover, described below). Around
`/clear` and albums, combining follows these rules:

1. `/clear` is a line in time. Everything sent before it is forgotten,
   including messages still waiting for a reply. Everything sent after it, even
   while the `/clear` waits its turn, is new conversation.
   - Clarification: when a `/clear` arrives, an answer to messages sent before
     it that has not sent anything to Telegram yet is cancelled. An answer that
     has already started sending finishes.
2. Combining never crosses the line. If a `/clear` falls between two messages,
   the earlier one is dropped and the later one is handled on its own, keeping
   nothing from it: not its photo, not the bot's obligation to answer it (and
   not its restart allowance).
3. Without a `/clear`, nothing changes. Combining works exactly as it does
   today.
   - Exception (clarification): rule 5's edit handling applies everywhere, see
     below.
   - Exception (approved after review round 8): combining happens only on
     clear signals. A newer message combines with an unanswered one only if it
     mentions or replies to the bot, or comes from the same person as that
     unanswered message, whether or not the bot has decided to answer it yet
     (instant checks, no model; a same-person burst while the bot is busy
     always gets one combined answer). The model's "is this worth answering?"
     decision runs only under the conversation lock, on the latest text and
     settings. A message from someone else that doesn't address the bot no
     longer combines just because the model found it relevant; it gets its own
     decision after the earlier answer.
4. Decisions use the conversation the bot replies from. If a `/clear` happened
   after the bot decided whether to reply, it decides again.
5. Edits and cancellations. A message edited before the bot replies counts only
   in its edited form. A message that was cancelled or never saved counts for
   nothing.
   - Clarification: editing ANY message in a batch being combined (not only the
     newest) before the reply restarts the answer with the edit, with or
     without a `/clear`.
   - Clarification: an answer that was only passed along (inherited) is not a
     decision; a withdrawn mention leaves nothing owed.
6. An album is one message with all its captions. Every caption is saved in
   history, and a mention of the bot in any caption addresses the bot (the
   model sees all captions). Captions are never parsed as commands.
7. Post-clear messages to the bot always get answered. A message after the
   `/clear` that mentions or replies to the bot always gets a reply, combined
   with later messages where possible.
   - Clarification: unless it waited more than two minutes, like any message
     (the existing staleness cutoff applies to everything).

Documented limit (approved after review round 10, widened after round 13):
when an edit removes the mention that made a message combine with another
person's messages, those messages are released to their own decisions only
while they have not been saved yet; once a taken-over message has been saved
into the combined batch (or its answer was cancelled), the combining stands
and one combined answer covers it.

Documented limits (clarification): handlers are cancelled only when the bot is
stopping; a message cancelled mid-way (e.g. during a photo download) promises no
reply across the stop, and after a restart Telegram's redelivery is judged
again. One instance: an album's answer saves the album as answered just before
its first message goes out; if the process dies between that save and the
message, nothing was sent, yet after the restart the album counts as answered,
and a late item of it is context.

The mechanics:

Every update is handled concurrently, so a command, event or poll vote waiting
on one conversation's lock never stalls other chats. Each turn still holds the
conversation lock, as do commands, controls and events. A turn is *committed* from
the moment it starts its first Telegram write (reply text, an error or
notice, reaction, poll, image, page, file, sticker, voice, a poll closed), or
starts a tool that may change something outside the chat. Each tool says
which it is: an external tool (`generate_image`, `edit_image`, an MCP tool, or any tool not known to be
otherwise) commits the turn as it starts, so nothing outside is ever done
twice or left unrecorded. Its call is recorded first, in the same save that
records the album its answer covers as answered (see Albums under
[Photos](#photos)); the last check for a `/clear` or a newer message, the
commit and the tool's start then happen in one step, with nothing awaited
between, so one that arrived during that save stops it before it runs. A built-in tool whose only effect is a Telegram
write commits it right before that write, after its own checks (a poll it
refuses sends nothing and commits nothing); a lookup (the SVG font list, a
sticker's description, staging buttons) never does. The flag is set before
the request goes out. Until then the turn has had no visible effect, so a
newer message, or a `/clear` (rule 1), can still cancel it, including while
preparing a poll or SVG. Cancellation drops that turn's tool requests and
results, which had no effect either. An answer already
sending finishes, an error reply included:


- A message arriving while an older turn is uncommitted (running, or waiting
  for the lock) combines with it only for a clear signal, checked at once and
  without the model (rule 3's exception). If it replies to or @mentions the
  bot (an album, on any item; a mention only while autoreply is on, as for any
  message), it combines with every unanswered message before it. If it comes
  from the same sender as unanswered messages before it, decided yet or not,
  it combines with those: one person's burst while the bot is busy always
  gets one answer. An album is checked as each of its items arrives, and as
  an edit reaches one, while it still collects, not only once it is complete
  (see Albums under [Photos](#photos)). The sender is the chat a message was sent on behalf of (a
  channel, an anonymous admin's group) when there is one, else the user:
  posts on behalf of two channels are two senders. Nothing else combines: a message from someone else that
  does not address the bot waits (also between a person's burst), and gets
  its own engagement decision once the answer before it is done, under the
  lock, on its latest text and the settings then in force. The model is never
  asked "is this worth answering?" outside the lock.
- If it combines and the older turns are still uncommitted, they are
  cancelled. Their messages stay in history; a tool request whose tools never
  started is dropped. The new message's turn replies to the newest message,
  with every message in context. It answers without deciding if something in
  the batch is owed an answer (a mention, a reply to the bot, or a message
  the bot had already decided to answer: see the settlement below);
  otherwise, as for a burst of plain messages, the combined input is decided
  once, under the lock, with every message of it stored, and that decision
  counts only while none of them is edited (rule 5). The decision is given
  the whole batch as the message it decides about (each earlier message
  marked as part of it, before any optional history), and a batch can be
  decided if any message of it can (a captionless document after a question
  about it is decided with the question), as an album can if any item can (a
  photo after a captionless video). The answer reads the whole batch too: a
  batch's messages stay in history, as stored (extracted file text and
  transcripts included), until its answer is done, however small the history
  cap (`SECTOR_AI_COMPACTION_MAX_MESSAGES`) and whatever compaction folds
  away; a message whose entry is gone anyway is read as last edited.
- A message waiting for the lock that is edited to mention or reply to the
  bot is checked again at once, on the edited text: if the answer before it
  has sent nothing yet, it takes that over (and anything waiting between), for
  one combined answer. So is one already taken over (by its sender's next
  message, say): the batch it is part of now holds a mention, which takes over
  every unanswered message before it, as any mention does, while the batch's
  answer has not started (a message sent after the mention is not before it,
  and is not combined by it). One edited so that it no longer mentions or
  replies to the bot, while it is not stored yet, undoes what only the
  mention combined: each other person's message it took over that has not
  been saved yet (still waiting for the lock, or being saved) gets its own
  decision again, in its place, and the restart that combining charged is
  taken back; the same person's messages stay combined. This holds whatever
  took the edited message over since (its sender's next message, or another
  person's mention): a message stays combined only while something that
  still combines covers it, a mention after it (as edited now) or the same
  sender's message. Withdrawn mentions release every level: when the mention
  that took the edited message over is edited away too, the edited message is
  released, and with it what only its own mention had combined. A message
  released this way combines at once with a later message of its sender
  that still waits (a burst always gets one answer). Within the documented
  limit above, a taken-over message already saved into the combined batch
  (or whose answer the takeover cancelled, which only happens once it was
  saved) stays combined: one combined answer covers it, decided once on the
  batch, or owed without a decision if something in it still mentions the
  bot; and once the combined turn stored its message, an edit restarts the
  combined answer, as any edit of a batch does. An edit made while the
  combining check runs is used by it: the check started on the old text gives
  way to the one the edit starts.
- An edit of any message of the batch an uncommitted running turn is answering
  (its own message, or one it took over that no reset retired) cancels that
  turn, applies the edit, and starts a new turn on the conversation as edited,
  replying to the same message (rule 5). The new turn answers without deciding
  only while something in the batch is still owed an answer as edited (see the
  settlement below): it keeps a relevance decision only if the message that
  decision judged was not the one edited. Otherwise it decides again. The new
  turn keeps the sender of the turn it restarts, whoever edited which message,
  so that sender's follow-up can take it over. An edit sent while a reset is
  queued waits for it (the reset barrier, below), so it never restarts a
  batch that reset forgets. Only an
  edit that changes the message does this: a redelivered, stale or unchanged
  edit is ignored, and so is any edit once the chain has used up
  `SECTOR_AI_DEBOUNCE_MAX_RESTARTS` (it then only corrects history). An
  unchanged edit (the same content sent again) is one whatever its edit
  time: it spends no restart. An edit that a snapshot sent before it may make
  stale restarts nothing until that snapshot has recorded its version, even
  once another message took the edited message's answer over. And an edit
  restarts only an answer held ahead of it in arrival order: a message sent
  after the edit that took the edited message's unsent answer over reads the
  edit, applied in its place.
- An edit that arrives before its turn has stored the message (while the turn
  waits for the lock or for an album) is kept on the turn. The turn stores,
  decides on and answers the edited text, with no separate edit event.
- Otherwise, including any message after the bot has replied or acted, the new
  message waits and runs as its own turn, with its own engagement decision.
- A takeover is settled under the lock once the new turn has saved its own
  message; an edit restart is settled the same way. The turn answers without
  deciding only if it, or a message it took over that no reset retired, is
  still owed an answer, judged on what was saved, as edited (rule 5): it
  mentions or replies to the bot, its own relevance decision (made under the
  lock) judged it on the current conversation and it has not been edited
  since (rule 4), or its caller asked for an answer (a button press, `/ask`).
  An answer passed along to a turn, by a takeover, a same-sender follow-up or
  an edit restart, is not a decision of its own. Otherwise the turn makes its
  own decision. Without a reset or an edit, every takeover is still owed what
  made it combine (rule 3).
- A `/clear` cancels, at its arrival, every answer in its topic that has sent
  nothing yet (rule 1), with or without combining enabled: their messages are
  still stored, and the `/clear` then forgets them. An answer already sending
  finishes first. The same goes for a content-producing command's answer
  (`/chat`, `/code`, ...) and a button press's, and for a message, photo,
  edit, content command or button press still waiting at the reset barrier
  (below) for an earlier reset: it is forgotten as it passes. An album still
  collecting its photos is not cancelled, but it never stores or answers a
  photo sent before a queued `/clear`, whether it flushes before the `/clear`
  runs or after; photos of the same album sent after the reset form a new
  album, in their own place in arrival order. If something before the reset
  had taken it over, it is released by the `/clear`. Nothing of a photo it
  drops reaches a decision or answer after the `/clear`: not its caption, the
  message it replies to, or the photo itself. Whether the album addresses the
  bot, and its relevance decision, are judged without it. So a message after a `/clear` never takes over one before
  it, and inherits nothing from it, not even restarts (rule 2). A redelivered
  `/clear` cancels nothing. Nor does `/characterize`, which clears history only
  if it succeeds: what was sent before it is handled first, in its place,
  answered as if no reset were coming, and forgotten if it then clears. A
  message after it waits for it, like any input after a reset: if it cleared,
  the message keeps nothing from before it, restarts included; if it failed,
  nothing changed (rule 3).
- Strict arrival order, resets included. Every update, a reset too, takes its
  place in line as it arrives (its arrival number, from one counter per chat)
  and is handled in that place: after everything sent before it, before
  everything sent after it. A reset does what it does at its arrival (the
  cancelling above), then waits for every earlier place to finish: controls,
  chat events, poll updates, reactions, Delete events, edits, answers already
  sending, and, before a `/characterize`, every earlier answer. Only then does
  it run. So nothing sent before a reset runs after it, and nothing sent after
  it runs before it: a `/system` sent before a `/clear` applies, and the
  `/clear` then resets it; a `/stoppoll` sent before a `/clear` still finds
  its poll; a Delete pressed before a `/clear` deletes every part, and its
  event is then forgotten. The wait is usually milliseconds: longer only
  behind an answer already sending, an album still collecting before a
  `/characterize`, or `/characterize`'s model call.
- The reset barrier. Once a reset has arrived in a topic, a message, album
  photo, edit or button press sent after it in that topic waits, before the
  bot registers anything for it, until every reset sent before it has
  finished: cleared, failed or cancelled. Then they go on in the order they
  were sent, exactly as if sent just after the reset. So nothing sent after a
  reset takes over, joins, edits or restarts anything while that reset is
  queued (rules 1 and 2). If several resets are queued, input sent between two
  of them waits only for the earlier ones; a second `/clear` forgets it as it
  arrives. Commands, controls, chat events, reactions, poll updates and Delete
  events wait there only behind updates already waiting, then for any reset
  before them in their place in line, so a `/system` sent after a question
  applies only once the question has been handled, under the prompt in force
  when it was sent.
- Arrival order, every time. Every update takes its place in line on arrival,
  before any wait of its own (a reaction for its message, a button press for
  its acknowledgement, a Delete for its deletions, an edit for an earlier
  snapshot of its message), and keeps it: everything sent after it is
  stored, recorded or applied after it. A control or an edit waits for every
  message sent before it to be stored first, as a message does, with or
  without a reset, so a `/system` never applies to an answer to an earlier
  question, and an edit's correction is never recorded ahead of an earlier
  message. An edit of a message not yet stored becomes part of it instead.
- What a reset forgets. Rule 1's "everything sent before it" is everything
  that adds to the conversation history: messages; content-producing commands
  (`/chat`, `/summarize`, `/topic`, `/poll`, `/quiz`, `/svg`, `/image`, `/edit-image`, `/html`,
  `/code`, `/emoji`, `/decide`, `/speak`, any command whose text or result is
  saved as conversation); chat events and chat-wide events (the bot's
  membership); poll votes and results; button presses and their follow-ups;
  reactions; Delete events. Each is recorded in its place, before the reset,
  and forgotten with the conversation; an answer the reset cancelled is never
  sent, a command's usage reply included (a bare `/chat`, or `/svg`, `/html`,
  `/poll`, `/quiz` without a prompt: it waits in its place like the answer it
  stands for, `history.usage_reply`, and takes its update's receipt, saved
  before it is sent, so a redelivery, after a restart too, is not answered
  again, nor is one a reset forgot). What they did besides stays done: the deletion a Delete made, a topic
  renamed, closed or reopened, a new chat title (each chat label in its own
  order, as any). Commands that only change settings or report (`/autoreply`,
  `/system`, `/usage`, `/tokens`, `/compact`, `/stoppoll`, `/start`, `/help`)
  run in their place too, before the reset, and what they set stays, unless
  the reset itself resets it (a `/clear` sets the default system prompt); a
  `/help` sent after a queued `/clear` is answered after it.
- Rule 1 holds in one place. Whatever writes to a conversation (a message, an
  answer, an observed or chat-wide event, a reaction, a poll or Delete event,
  a command's text or answer) writes for the update it came from, and the
  conversation admits it only if that update arrived after the conversation's
  last reset that cleared. So no path, present or future, can record
  something sent before a `/clear` after it. A chat-wide event is judged in
  each topic by when it was sent against that topic's last clear, not by when
  it was recorded, durably: a membership change sent before a topic's
  `/clear` never appears there, even when recorded after it; one sent after a
  topic's queued `/clear` appears there, even when recorded before that
  `/clear` ran; and both stay so after a restart.
- Every relevance decision is made under the lock, once the message is
  stored: on the conversation as it is then (after every reset and settings
  control sent before it), and on the message's latest text. So no decision
  can go stale while it waits: what a decision reads can only change through
  an edit of what it judged, which a restart answers (rule 5), or a reset
  after it, which retires it (rule 4). Combining reads nothing that can
  change while it awaits: whether the message addresses the bot (with the
  autoreply mode in force), and who sent the unanswered messages before it.
  It never crosses a reset line (rule 2): a message sent after a reset waits
  at the reset barrier until it finished, and by then everything before it
  is cancelled (`/clear`) or answered (`/characterize`), so nothing before
  the line is left to combine with, from the same person or not.
- A takeover is judged under the settings in force at the newer message's
  place in line. While a settings control (`/autoreply`, `/system`) sent
  before the message has not applied yet, wherever it is (between the
  messages, or before them all), the message takes nothing over: the takeover
  is put off. The message waits in its place; an answer owed before the
  control is given as it would be without the message. As soon as the
  control applied, the message is checked again under the new settings (a
  mention counts only if autoreply is on then), taking over what is then
  still unanswered: with autoreply turned off, a mention combines with
  nothing; turned on, it combines with the messages before it. A redelivered
  control applies nothing, so nothing waits for it, nor for a second delivery
  of one still queued.
- Bot-wide settings (`/temperature`, the model picker) are not ordered within
  a topic: they apply at once, without the topic's lock, so a message already
  waiting (at the barrier or behind another answer) is answered with them.
- The staleness cutoff applies to everything a user did not ask for
  explicitly (rule 7): a turn whose newest message was sent more than two
  minutes before the turn engages is not answered, whether it would decide or
  an answer was owed to it, by a mention after a `/clear` or by a takeover.
  Commands and button presses are exempt. An album is measured from its newest
  photo, like the one message it is judged as; an edit restart from the edit;
  a combined batch from its freshest message, so a delayed message that
  combined with a fresh one never makes the fresh one go unanswered.
  A message already past the cutoff takes nothing over: it will not be
  answered, so the message before it answers for itself (a delayed delivery
  never silences a fresh question).

A turn only supersedes turns that arrived before it. Every turn waits until all
earlier turns have stored their messages before it takes the lock, whether or
not it took them over, so history keeps arrival order and a message still
waiting is never lost or answered after its replacement. A redelivered update
never takes over the turn it duplicates, even one that was superseded and has
not stored its message yet. Commit and supersede exclude each other: a
preview write queued by a turn that was just superseded is refused before it
reaches Telegram.

A message whose attachment fails to load (a download error, say) is saved all
the same: a failure marker takes the attachment's place (`[photo, ...: could
not be loaded (unexpected error, reference a1b2c3)]`, a file `could not be
read`, an audio file `transcription unavailable`), its caption is kept, and
the error is logged under the reference. It is a message like any other: it
combines, takes over and can be taken over, costs restarts, a mention in its
caption addresses the bot, and an edit of it restarts the answer that covers
it. Its turn goes on to the decision and the answer, which read the marker,
and no error is replied. A `/clear` forgets it like anything before it (rule
1). Only a failure other than the attachment's (saving the message fails, say)
leaves a message unsaved: that counts for nothing in the restart cap (rule 5),
its error is reported at once, as usual, and what it had taken over stays
cancelled; a message taken over that then fails to save is answered by what
took it over, with the rest of its batch.

`SECTOR_AI_DEBOUNCE_MAX_RESTARTS` (default 3) caps how many times one chain of
turns can restart, so a busy chat cannot postpone an answer forever. A turn a
reset retired, or a message that never saved, counts for nothing in the
chain (taking it over charges no restart), and a context-only turn (a late
item of an answered album) is never in one: no takeover gathers it, and one
that turns context only under the lock leaves the batch that took it over.
Past the cap nothing is combined further, even an answer ahead of an edit
restart that covers the same album: that answer goes out in its own place,
and the restart answers too, so the album can get two answers (by design,
rule 3; see [Photos](#photos)). `0` disables debouncing; every
turn is still tracked, so a `/clear` can cancel it. Slash commands are never
superseded.

The combining check runs before the new message is ingested, and reads only
what is known at once: its text or caption (for a mention), what it replies
to, and its sender. A brand-new voice note or photo combines only by replying
to the bot or with its sender's unanswered messages; its content (a
transcript, the pixels) is judged by the engagement decision under the lock,
which sees it.

## Photos

Photos are user messages like any other: they are ingested, pass the same
engagement decision (an uncaptioned photo is judged as `[photo without a
caption]`), and run the same agent turn, tools included. There is no separate
vision pipeline.

A photo message keeps its caption as text and its photos as records beside it.
Every text projection renders one marker line per photo after the `[telegram
...]` envelope, for example `[photo 1 of 2, 1280x960: attached]`. Compaction,
engagement and tools that call a model themselves see only these markers.

| Mode | When | What the model gets |
| --- | --- | --- |
| native | `SECTOR_AI_DEFAULT_MODEL_VISION=true` (default) | The marker plus the image as a content block after the message text, on this and later turns |
| describe | `false`, and `SECTOR_AI_VISION_MODEL` set | The marker carries a description, labelled with the describing model and as not seen directly |
| off | `false`, no vision model | `[photo ...: image input is unavailable for this model]` |

In native mode the largest Telegram rendition no larger than
`SECTOR_AI_IMAGE_MAX_SIDE` is downloaded once and stored as base64. The same
bytes are re-sent on every turn, which keeps a prefix-caching server's cached
prompt valid. Describe mode describes photos only in a turn that answers, and
at most the newest four per turn; photos nobody asked about cost nothing until
then. Older undescribed photos (a backlog from while the bot stayed silent)
drop their pixels and keep a "not described" marker, so one turn never makes a
long run of vision calls. A failed download, an empty download, an
oversized photo (over 10 MB, or an album over 20 MB) or a failed description is
recorded in the marker, so history never shows an unanswered photo. Each media
loader call (photos, GIFs) is bounded by two minutes, since it runs while the
conversation lock is held: a stalled download records the remaining media as
failed — one record per message, so an album keeps its shape — instead of
stalling the chat. Any other error loading a message's media (photos, GIFs,
files or audio) is recorded the same way, as `could not be loaded (unexpected
error, reference a1b2c3)` (a file `could not be read`, an audio file
`transcription unavailable`), with the error logged under the reference: the
message is saved with its caption and answered like any other, and no error is
replied (see [Debouncing](#debouncing)). The "should I reply?" decision reads
the same marker. In an album only the item that failed becomes a marker, in
its place; the photos or files that loaded stay, each loaded once, and the
album still gets one answer (only an error outside every item, in a loader
itself, marks all items of that kind). A late item of an album that fails is
stored with its marker and judged like any late item. An edit whose new
photo or file fails to load is applied the same way: its caption, a failure
marker in place of the attachment, and an answer it restarts goes on. An
edit that arrives while an album still loads (replacing one item's file, say)
loads only what it changed: every other item keeps what it loaded, so no
item is downloaded, read or transcribed twice in one turn. An item changed
only if what is loaded from it did (its file, a GIF's preview, how a file
is read), never because Telegram gave the same file a new handle or now
states the MIME type it was read as anyway. Once a file was downloaded its
size is known, and no size an edit declares changes its outcome. An edit of a
message already stored follows the same rule: correcting a file's name, its
MIME type or its size loads it again if it would now be read differently, and
a caption edit loads nothing. Two items of an album that swap files are two
changes. One the album's time limit cut
short, or never reached, photos included, loads again when the album does,
even if only another kind of item in it changed, once for caption edits
that arrive meanwhile, and with any edit after it was stored.

Album items arrive as separate updates. The first one starts a
`SECTOR_AI_ALBUM_WAIT` timer that restarts with each new item, and the album is
answered as one message holding every photo and every caption (rule 6 under
[Debouncing](#debouncing)), with the first caption-bearing item as the reply
target. Albums of documents or audio files are collected the same way: one
message with every file and every caption, one answer (each file loaded as
such, a GIF sent as a file included; such an album has no picture slots,
while a video in a photo album keeps its slot). A video, which the bot does
not otherwise handle, joins its album like any item, so a caption or mention
it carries counts; one arriving after its album, stored on its own, keeps
its slot too, so even a captionless one is in history. A file or audio file
arriving after its album has its own record and no picture slot, so an edit
of its caption alone replaces nothing. An edit that replaces one item's file replaces that
item's record only; every other item keeps its own. The entry records which
list holds each item's record (`album_media`: a picture, a file or audio),
so this holds in an album of files holding a GIF sent as a file (loaded as a
picture) too, and an edit that changes what an item is (a file replaced by a
GIF) moves its record to the other list, at its place. Only an entry stored
before items' places were kept keeps a replacement file beside the others. The album's history entry keeps all captions, in message order, one per
line; engagement and the model see them all. An entry stored before every
caption was kept (it holds only the caption-bearing item's caption) is
upgraded by the first edit of any of its items: that caption stays, the
other items start empty, and the edited caption is saved in full. A caption is never a command: one
starting with "/" is kept whole and judged like any other text, for an album or
a single photo. A mention of the bot in any item's
caption, or any item's reply to the bot, addresses the album; a reply on another
item also brings the replied-to media into the answer, as it does for one
message (if items reply to different messages, the first caption-bearing
item's reply counts, else the first reply among the other items). An
edit of any item restarts an album answer that has not been sent yet; the
restarted answer is judged on all captions as edited, and replies to the first
caption-bearing item, which an edit can change. The wait is capped at 10 seconds after the first photo, or at
the configured wait if that is longer (up to its 30-second maximum): while the
album waits, later turns in the chat queue behind it. While the album still
collects, it combines as any message does, as each item arrives: an item
whose caption mentions or replies to the bot takes over the unanswered
messages before the album, and the album takes over its sender's own earlier
unanswered messages (a burst); an edit of an item that adds a mention takes
over at once, and one that withdraws it releases another person's message
not saved yet; once the sender's next message took the album over, a mention
a later item brings still combines what is before it into that batch (the
staleness cutoff, the restart cap, a pending settings control and resets
apply as usual): an earlier answer not sent yet is not sent while the album
waits for its other items. The album claims its place
in arrival order when its first photo arrives, so a text sent right after it is
stored after the album and answers both. A photo that arrives after its album
was answered is stored as context without starting another turn, in arrival
order like any other message, and a mention in its caption is not answered;
a later message never takes it over, so it uses up none of the restart
allowance. An album is answered once an answer covering it has started (its
own, that of a message that took it over, or that of a late item of it, sent
something), and only through an item of it that was stored: a late item that
failed to store (saving it failed; one whose photo failed to load is stored
with its marker) answers nothing of its album. Conversely, an album whose
first items failed to store is in history through a late item of it that
stored: it keeps its group and straggler window, so once that item's answer
started, a later item is context, after a restart too (only if nothing of it
stored does a later photo start an album of its own). One answer per album
(for its rare limit, see Limits and failures). Until then a late item is not context:
until the album's turn reads its items, under the lock, it joins them (one
message with every caption, so a mention it carries, maybe the album's only
one, is answered with the album); after that, while the album is stored,
decided or even decided against, the late item is judged as any message (a
mention in it takes the album's unsent answer over, or is answered on its
own, once), and that answer is the album's, so a later item is context.
Judged as a message, it is still one with its album (rule 6): the decision on
it, or on a batch holding it, reads every other item of the album that
history holds, the album's own and earlier late items, captions as edited,
after a restart too (the album's items are saved with its straggler window);
an item whose entry the history cap or compaction dropped is read as its
latest correction, while history holds that, read whole. It is addressed if
any caption of its album, as history holds it, mentions or replies directly
to the bot (a reply quoting the bot from another chat is not one), however
that came to be (written so, edited in before the late item arrived or
after) and whoever's message took it over, under the autoreply mode in force
when it is decided, as any mention; but only until an answer covering the
album has started, which covered the album's mention. **The late-item rule:**
once an album's answer has started, every item of the album that saved, its
own items and each late item (or an edit restart of one), counts only as
context, for every purpose. Its mention or reply, a caption of the album,
addresses nothing; a late item's is no reason to combine (it takes nothing
over that only a mention would; its sender's burst still combines with it,
as any); it is owed nothing, however an edit of it reads and whichever turn
holds it (its own, a text that took it over, or that text's edit restart,
for an edit of the album's own caption too); its caption or attachment makes
no batch decidable; and a decision is never asked about it: it is shown as
its album's items are, context only. So does an edit restart of the album's
own turn, and a photo stored as context because its album was answered
before it came. And whatever led to it, an answer whose batch reaches an
answered album is told so: a note after the conversation names the album's
messages as already answered, not to be answered nor acted on again, and
the batch's other messages as what to reply to. The rule voids only the items' own
signals, never a decision the bot made under the lock on a batch holding one
once its album's answer had started (shown as context only, so not part of
what was decided), nor a mention of another message of that batch: a batch
such a late item leads, decided for, is still answered once its sender's
next message takes it over unedited. A decision made before, which judged
an item of the album as part of what to answer, no longer counts once
another answer covered the album, as if that item were edited: the album
gets one answer. A batch holding
such a late item (its sender's next text, say) is decided as usual on its
other messages, the album's captions shown as context only. Only an item of
the album that was saved is one of its captions: an edit of an item whose
saving failed addresses nothing, and a late item whose saving failed brings
nothing of its album into a batch that took it over. A late item with nothing of its
own to judge (a video without a caption) is judged with its album's
captions, while no answer covering the album has started. A
late item judged so that waits its turn (behind another, or a settings
control) checks again where it would answer, under the lock: if another
answer covered the album meanwhile, it is context, and owes nothing to a
message that took it over meanwhile (its sender's "FYI", say), which is then
judged on its own. An edit of any item of the album (its caption, or a late
item's) sent before any reply restarts the album's unsent answer in the
edit's place, wherever that answer is held: by the album's own turn, by a
message that took the album over, or by a late item of it answering as a
message of its own once the album was decided against. It does so even once
the history cap or compaction has dropped the edited item's entry from
history: the item is still one the conversation took in after the last
reset, and the edit's correction, which carries the new caption, reaches
the restarted answer and its decision. The answer then reads what history
still holds: the late item and the correction, but none of the album's other
captions. A late
item's answer does not keep its album's entry in history the way the
history cap and compaction keep a pending batch (an album's own answer does:
its turn holds every item), edited or not. The album being one
message (rule 6), a late item answering as a message of its own counts such
an edit as its own: a mention of the bot the edit puts in the album's
caption addresses the bot for it, as any caption of its album does, so the
restarted answer answers without asking the model (rule 7; a mention counts
only while autoreply is on, as for any message, judged under the setting in
force when the restarted answer decides), and a relevance decision it had (found worth
answering) judged the album, so after the edit the bot decides again, on the
album as edited. A late item already
waiting ahead of such a restart yields to it, which answers both, as
edited: one answer, and it reads the edit (rule 5). So too after a restart,
the album known only by its saved window. Only within the restart cap: if
yielding would take the late item's chain past `SECTOR_AI_DEBOUNCE_MAX_RESTARTS`,
the late item answers in its own place instead, as any edit beyond the cap
leaves the answer it would restart. A restart holding nothing but the
album's items then finds the album answered and is context; one that also
holds other messages (a text that took the album over) gets its own
decision on them (rule 3), and its answer may cover the album, as edited.
So past the cap an album can be answered twice: by the late item, in its own
place, from the album as it was before the edit, and by the restart of the
text that took the album over, if decided for, covering the album again, as
edited (the album's own mention, its answer started, is owed nothing: the
late-item rule). That is
the cap working as designed (rule 3): a chain at the cap combines nothing
more, and the text is owed its own answer. Only an answer that holds
the album itself counts: an album a `/clear` put before its line is not the
album sent after it, though Telegram gives both the same group. The album's
straggler window, kept across a restart, records whether it was answered,
saved before the answer's first message goes out (or, for an answer that
runs an MCP tool, before the tool starts): after a restart a late mention of
an album decided against is judged too, and a late item of an answered album
stays context. An answer counts only once it has started: while it is still
saving that window, a late item arriving is judged as usual, and an answer
stopped before it started (a `/clear`, a newer message, the bot stopping)
saves the album back as unanswered. A late item keeps the window it arrived
in: once admitted, it decides by it even if that window expires before its
turn comes. A
`/clear` puts an album answered before it before the line (rule 1), whether
the `/clear` has run or is still queued (it always clears): a photo of it that
arrives afterwards is new conversation and starts an album of its own, which
its other late photos join and which combines with messages sent after the
`/clear` like any album. An album sent after a queued `/clear` is after its
line, and a redelivered `/clear` clears nothing: their late photos stay
context. A late photo while some other reset is queued (`/characterize`, which
may not clear) is settled once that reset has run: it is new conversation only
if the reset put its album before the line. So is a photo of an album that
saved nothing, because it was cancelled (a cancelled download, say) or a
`/clear` retired all of it. An album still collecting when a `/clear` arrives
keeps collecting; its photos sent before the `/clear` are dropped. A
redelivered album item is stored once.

Image tokens are estimated as `ceil(w/p) * ceil(h/p) + 4` with
`p = SECTOR_AI_IMAGE_PATCH_PX`, so compaction triggers on time. The exact
`/tokens` count uses the counting probe, because the text-only
`/responses/input_tokens` projection would drop images. A prompt
estimated over the full context window (including the initial count in manual
`/compact`) uses the conservative local estimate instead, so counting never
sends an oversized inference probe; an estimate between 90% and 100% still goes
through `prompt_exceeds`' exact-count confirmation instead of being rejected on
the local estimate alone. Photos are not dropped
on a schedule: compaction detaches all but the newest photo message and
`SECTOR_AI_IMAGE_HISTORY_LIMIT` earlier photos, at a point where the prompt
prefix changes anyway. `SECTOR_AI_IMAGE_MAX_ATTACHED` is a safety cap for
servers that limit images per request (vLLM's `--limit-mm-per-prompt`) and for
memory; exceeding it detaches older answered media first.

A message with media stays marked pending until a turn that owns it, or
superseded it, delivers a visible reply. Pending media are kept ahead of the
ordinary image-history budget, so one member's burst does not normally evict
another member's GIF while it is still in history. If the hard request cap
still forces a reduction, a pending GIF keeps one still frame when the cap has
room and retains its `file_id`; if even one frame cannot fit, it can still be
detached. Replying to a detached message restores its frames before that turn
because Telegram includes the media object in `reply_to_message`; an
explicitly replied-to target gets cap priority and is re-inserted even if
compaction removed it, though it remains subject to the prompt's token
budget. If the topic still has an edit receipt for the removed target, only
a matching snapshot is restored (a receipt saved before an upgrade matches
the version edited at the time it records). Without a receipt, Telegram's quoted
snapshot is used. Very old pending media with no explicit reply can still be summarized
away, so the explicit reply is the durable recovery path.

## Generated images

Choose one [image provider](../README.md#image-generation) for the bot.
When `SECTOR_AI_IMAGE_GENERATION_PROVIDER` is empty, the model receives
neither the `generate_image` schema nor its instructions. `/image` gives a
configuration hint. `SECTOR_AI_DISABLED_TOOLS=generate_image` leaves the
direct command available. Incoming photos, SVG and stickers are independent.

`/image <description>` passes the description directly to the provider.
Both `/image` and `/edit-image` run in the chat or channel where the
command was posted. The command handlers skip forwards, including Telegram's
automatic copies in a channel's discussion group. Those automatic copies
also have neither raster tool available to the agent.
`generate_image` accepts one `prompt` string (up to 16,000 characters).
The agent writes that description from the conversation. The provider
receives no conversation history or input images. The model cannot select
a URL, credentials, workflow, file path, model, dimensions or node IDs.
The image client connects directly to the configured endpoint. It ignores
environment proxy settings and HTTPX's environment overrides for CA certificates.

- **ComfyUI:** At startup the bot reads the operator's API export and checks
  the node structure and required `%prompt%` input. ComfyUI validates the
  actual models, links and node classes on submission. Each request gets a
  fresh copy of the node inputs. Substitution works in nested lists and
  objects. A `%prompt%` within a string is replaced literally, once, so text
  supplied by the user cannot introduce new placeholders or modify JSON
  structure. Whole-string `%seed%`, `%width%` and `%height%` inputs become
  integers. All seed placeholders share one random value per request. Fixed
  numbers stay fixed. The bot posts `{"prompt": <graph>}` to `/prompt`,
  checks `/history/{prompt_id}` once a second for that job and fetches the
  first saved `type=output` image from `/view` by filename and subfolder.
  Temporary previews and failed jobs are skipped.
- **OpenAI:** The bot posts `model` and `prompt` to `/v1/images/generations`.
  It adds `size` and `response_format` only when configured. The first
  response item must contain `b64_json`; the bot never downloads a URL
  supplied by the provider or follows redirects.

The bot accepts a still PNG, JPEG or WebP up to 20 MiB and 16,777,216 pixels.
It applies EXIF orientation and re-encodes the pixels as PNG without embedded
workflow, prompt or camera metadata. It chooses a photo or `Image.png`
document before sending, using the same Telegram limits as `/svg`. An
uncertain send is never repeated as a document. The command stores the
original request and a short delivery receipt with dimensions. The tool
call retains its prompt and its result records dimensions, delivery status
and Telegram references. Neither path attaches the generated pixels,
provider response or workflow to history.

### Editing images

`/edit-image` (Telegram menu: `/edit_image`) sends a description directly.
The command token must be outside code blocks, inline code and quotes.
The `edit_image` agent tool takes `prompt` and an optional positive Telegram
`message_id`. The agent should ask for clarification if the source is ambiguous.
An explicit image reply wins, then a single image attached to the request.
A conflicting ID stops the edit unless it identifies an image the bot just
delivered in the same turn, allowing a second edit of that result.
When the bot combines a clarification with an unanswered request, a
history selection must agree with the earlier reply or attachment. If
Telegram omits the original reply target from a correction, the bot asks
for a fresh reply before editing.
Otherwise a message ID can select a retained photo, image document, album
member or previously delivered image in the current chat and topic. This
includes the PNG render of an SVG; editing that render leaves the SVG source intact.
For a simple follow-up, omit the ID. The bot looks back to the preceding
exchange, skipping passive events such as reactions. Use an ID for a specific
earlier image or version the user identifies. A reply to unsupported media stops the edit. Variants
requested together use the same implicit source. Select an album member by ID
or by replying to it, including when Telegram delivered it late. A sibling
saved separately is subject to the same visibility checks as other history.
The prompt labels media with their individual message IDs in mixed albums. A reply to
an individual photo also works after compaction because Telegram supplies
the source again. `/clear` removes history references. External replies,
arbitrary file IDs, paths and URLs cannot be used as inputs.

In groups, history selection requires Telegram to report that the bot can
read all group messages. Telegram can still omit other bots' posts. For a
history source, the bot checks that the topic's recent incoming and sent
message IDs include the source itself and every ID up to the request. Seeing
a preview in a reply doesn't establish that the bot receives edits of the
original group post. A gap
requires a reply or attachment, even if the model supplied an ID. Commands
addressed to other bots, posts in other forum topics and expired receipts
can all cause gaps. The bot remembers
when it started tracking media in each topic. Starting with editing disabled
resets that record. Starting without full group visibility resets it for
groups. A change to the bot's membership, including in a channel, also
starts a new range in every topic of that chat.
On joining a group the bot calls `getMe` again. Until that succeeds with
full visibility, incoming messages cannot start a new range. A failed join
lookup can be retried by restarting the bot. If Telegram confirms privacy
mode, automatic selection stays off for that membership. After disabling
privacy mode in BotFather, remove and re-add the bot to the group.
The SQL store marks a clean stop only after Telegram polling has stopped
and the application has finished handling queued updates. A crash or a
takeover can lose an acknowledged update. Either resets the range, as does
a gap of 24 hours between observations in a topic, since Telegram expires
pending updates after at most a day. The range uses the time of the incoming
request, capped at admission time. Finishing a queued turn or delivering an
image during shutdown cannot extend the observation window.
For earlier images, including those from before tracking began, reply to the
image or upload it again. This applies even if the model supplies an ID.
Before downloading the source and again before uploading it to the provider,
the bot checks current chat protection with `getChat`. For groups and channels
it verifies its own membership with `getChatMember`. For group history it
also checks visibility with `getMe`. Failed lookups stop the edit. The bot
rechecks pending source edits, membership and database health after the
network calls. If a membership or edit update fails before it can be
recorded, the bot suspends editing in that chat until restart.
An incoming bot membership update blocks edits in every topic before its
handler starts loading the chat from SQL. A change of membership also
invalidates earlier requests, including queued replies and corrections.
If Telegram expired the rejoin update while the bot was offline, reply to
an image or attach one to a fresh request. After confirming access, the
bot uses that request as the start of a new membership period for image
selection. Earlier history in every topic still requires a reply or upload.
On a button press, a selected history image must already have been visible
when the keyboard was posted. Within one turn the model can also select a
confirmed output of that turn for another edit. An explicit ID can
select a member of the attached album. If someone posts a photo or a previous
turn delivers an image while this request is waiting, the bot asks which
version to use. This also applies when a message edit restarts the request.
If the selected photo was replaced while the request waited, reply to the
updated photo. The bot checks for pending edits of the source before download
and before provider upload, even when the edit handler is still waiting for
the conversation lock. This can also interrupt a job for a caption change.
Telegram timestamps and update IDs determine the order.
Correcting the request preserves its original timestamp and update ID for
this check. Each image record also retains its own edit time, including
individual album members. Once the detailed edit receipt expires, a
same-second edit can no longer be ordered before the request. The bot
saves incoming media before initializing the chat model.
If ingestion fails, it requires a direct reply for images at or before the
missing message.
When the bot missed a replacement, the edit time on a direct reply must
precede the original request, even if the bot has no edit receipt. It must
also be later than any conflicting saved version. If a reply reveals an
unrecognized media edit, the bot retires history through that message ID
so a later request cannot select a cached copy of the replaced file.
When a reply shows a newer replacement photo, the bot refreshes the
photo for vision. If the download fails, it omits the old pixels.
When editing is enabled, standalone videos, video notes, live photos,
stories and paid media leave only their latest message ID as a boundary.
An edit to a bot-delivered image also sets this boundary. For example, a
channel administrator can replace an image without changing its message ID.
Reply to the updated image to select the current version from Telegram.
Telegram's still preview of a live photo cannot be selected for editing.
Earlier releases stored those previews as ordinary photos, so photos from
before the upgrade require a direct reply or a new upload.
Reply directly to edit a photo from before that boundary. The bot also
keeps the newest incoming visual attachment ID and the message IDs from its
last image delivery turn. If compaction removes the latest photo or one
of those receipts, a model-supplied ID cannot select an older input or
a surviving variant. Before uploading a photo or PNG, the bot records that
delivery is pending. If Telegram never confirms the upload, history selection
pauses until a confirmed image delivery or `/clear`. Reply to the intended
version or attach it again. Each request uses the delivery state it started
with, so generating another image in the same turn cannot make an older
source eligible. Chaining an edit of that new image still works.
`/clear` forgets the delivery state and both sets of IDs.

The bot retains Telegram file references for delivered images in private
message metadata so a follow-up can fetch the image even after a restart
with SQL storage. A photo selected from user history uses the rendition
retained for vision, which can be smaller than the one available in a direct
reply. Telegram can compress photos; send a PNG as a file for lossless input.
The editor rejects protected chats and sources Telegram marks as protected,
including attachments, replies and bot deliveries. A protected reply target
also invalidates history selection through that message ID, even if the
original entry was unprotected. These checks apply to the image editor only;
the chat model's vision settings still govern chat inputs. Telegram does not
report ordinary message deletions to the bot.
The bot downloads at most 20 MiB. A larger generated PNG may be delivered
as a document but needs resizing and re-uploading for a follow-up edit.
The bot checks
the same pixel and format limits as for output, applies EXIF orientation,
strips metadata and sends a PNG (up to 50 MiB after conversion). Only the
selected image and prompt go to the image server along with the configured
workflow or API parameters. The provider may retain the input and result.

- **ComfyUI:** Set `SECTOR_AI_IMAGE_EDIT_WORKFLOW` to a second API export.
  Validation requires `%prompt%` and a whole-string `%image%` input. The bot
  uploads to `/upload/image` with a random PNG filename, checks the returned
  name, directory and type, and substitutes that filename. `%width%` and
  `%height%` use the oriented input dimensions. A whole `%strength%` input
  enables the optional `strength` argument and `/edit-image --strength 0.7 ...`
  (0.05–0.95, default `SECTOR_AI_IMAGE_EDIT_STRENGTH`). The graph determines
  how much is preserved. Installed model and node names never enable editing
  automatically.
- **OpenAI:** Enable `SECTOR_AI_IMAGE_EDIT_OPENAI_ENABLED` to send a multipart
  `image`, `prompt`, `model` and optional `response_format` to `/v1/images/edits`.
  The provider chooses dimensions. No strength argument is advertised.

`SECTOR_AI_DISABLED_TOOLS=edit_image` hides the tool and guidance while
keeping the direct command available. Disabling editing leaves generation
available. A failed edit blocks `generate_image` for the rest of the turn.

### Shared limits and delivery

The application shares `SECTOR_AI_IMAGE_GENERATION_MAX_CONCURRENT` slots
(default 1). `SECTOR_AI_IMAGE_GENERATION_TIMEOUT` (default 180 seconds)
includes waiting for a slot, source download and upload for edits, generation,
polling, result download and decoding. The bot requests uncompressed HTTP
responses so it can enforce size limits before decoding. A conversion already
running in a worker keeps its slot until it finishes, even after cancellation.
A successful job keeps the slot through the Telegram upload so queued jobs
cannot accumulate PNG buffers. The tool deadline includes at least 30 seconds
beyond the generation timeout for delivery. The
overall `SECTOR_AI_AGENT_TIMEOUT` still applies to the entire agent turn;
raise it as well for slow workflows. The direct command has no agent deadline.

`generate_image` and `edit_image` count as external actions: submitting work can queue a
GPU job or incur a charge. A new message cannot restart the tool once it has
begun. Identical calls within a turn reuse the receipt. Lost acknowledgements
and timeouts after submission are treated as uncertain and block further
tools for that turn. `/clear` can cancel a direct `/image` or `/edit-image` before delivery.
Cancellation or timeout stops the bot waiting; it never interrupts other
ComfyUI users or resubmits a job. Accepted jobs may finish on the server.

## GIFs

Telegram sends a GIF as `message.animation`: a short H.264 MP4 without audio,
plus a small JPEG thumbnail. A GIF can also arrive as an `image/gif` document.
The model reads still images, not video, so the bot downloads the clip once and
samples up to `SECTOR_AI_GIF_MAX_FRAMES` evenly spaced frames (8 by default) at
most `SECTOR_AI_GIF_FRAME_SIDE` pixels on the long side (480 by default). The
frames join the same `images` list as photos and are re-sent on later turns; a
prefix-caching server then reuses them like any other image.

One marker line describes the whole GIF, for example
`[gif, 480x270, 2s, 8 sampled frames, evenly spaced ~0.25s apart: attached; motion between frames not seen]`.
The count is how many samples are attached, not the animation's original frame
count; when the request cap trims them, the marker says `first 4 of 8 sampled
frames`. The frames count individually toward the token estimate,
`SECTOR_AI_IMAGE_HISTORY_LIMIT` and `SECTOR_AI_IMAGE_MAX_ATTACHED`, so a long
animation cannot quietly consume the whole image budget. Compaction detaches
the sampled frames as a unit and leaves a text marker.

Sampling needs ffmpeg, either on `PATH` or at `SECTOR_AI_FFMPEG_PATH`. Without
it, or when the clip exceeds `SECTOR_AI_GIF_MAX_BYTES`, cannot be downloaded, or
takes longer than `SECTOR_AI_GIF_TIMEOUT` seconds to decode, the thumbnail is
kept as a single still and the marker says `still preview only` with the reason.
`SECTOR_AI_GIF_MAX_FRAMES=0` chooses still-only deliberately. A failed download
with no thumbnail is marked `could not be loaded`. Captions, edits, reply
targets and engagement decisions follow the photo rules: an uncaptioned GIF is
judged as `[gif without a caption]`, and a replied GIF is marked `"gif":true`.

Motion between the sampled frames is not observed. The marker says how many
samples were attached and their spacing, and the static trust note tells the
model that these are evenly spaced stills rather than the animation's full
frame count or a video.

There is no native video path: the supported backends accept image content, not
a `video_url` part. Sending more frames costs prompt tokens linearly and gives
diminishing returns; four to eight frames already distinguish a short action,
while twelve to sixteen mostly add tokens.

## Stickers

A sticker is a user message with no text and, until the model asks for it, no pixels.
Inbound stickers are recorded as metadata only and rendered as one bounded marker, for
example `[sticker: 😹, set "CatPack", static, 512x512, #a1b2c3d4]`. Static, animated and
video stickers are named; missing emoji, set names and dimensions are omitted or
shown as `unknown size` rather than invented. The trailing tag is eight hex digits
of a SHA-256 of Telegram's `file_unique_id`; packs often reuse one emoji and size
for every sticker, so the tag (also in reply metadata as `sticker_tag`) is what
tells two stickers apart, and the trust note says so. The marker reaches engagement,
history, compaction, token estimates and later turns like a photo marker, so a
sticker-only message still triggers the normal decision and agent turn. No
sticker image is downloaded during ingestion, which keeps history and compaction
cheap. Reply metadata marks a replied sticker with its emoji and set; its file ID
stays in the internal record, and the replied-to message is also checked directly
when a tool resolves it. An edit that replaces or removes a sticker rebuilds the
marker from the edited message and appends a correction event with
`sticker_replaced`.

`send_sticker` takes a Telegram message ID, never an arbitrary file ID. It
resolves the sticker from the current reply target or from retained history in
the same chat/topic, refuses a sticker that belongs to another chat, and sends it
with `reply_sticker`. A delivered receipt records the source message ID, file
ID, emoji, set name and animated/video/static format, and says the sticker is
already visible so the model must not repeat or describe it. A timeout, network
failure or interruption after the send starts is uncertain and blocks further
tools for that turn; there is no automatic replay.

`generate_sticker` reuses the SVG generator, repair loop and validation, asking
the model for one centered subject, thick outlines, flat colors, a transparent
background and no text. The rendered image is fitted to a 512 px long side (the
other side at most 512), encoded as WebP under 512 KB, and only then sent with
`reply_sticker`. A render or encode failure returns an error and sends nothing.
A successful receipt carries a bounded SVG source, the delivered message
reference and an "already visible" note. Generated stickers are always static.
There is no `/sticker` command; the tools are autonomous only.

`describe_sticker` is the on-demand exception to the metadata-only rule. It is
offered only when image input is available (`image_mode` is `native` or
`describe`) and takes a sticker's Telegram message ID. It resolves the sticker in
the same chat/topic, downloads only that file, and asks the vision path to
describe it. A static sticker is converted to a 512 px JPEG. A video sticker is
downloaded and sampled into evenly spaced frames with the same ffmpeg path and
`SECTOR_AI_GIF_*` frame, size, byte and timeout caps as a GIF. An animated TGS
sticker is gzipped Lottie JSON rather than video, so ffmpeg cannot sample it:
the tool uses Telegram's still preview and the prompt explicitly says the motion
was not decoded. The vision call uses the configured `SECTOR_AI_VISION_MODEL` in
describe mode and the main model in native mode, with the
`SECTOR_AI_SYSTEM_PROMPTS__STICKER_VISION` prompt. Descriptions are cached by
sticker identity in a bounded process-local cache, and a successful result is
labelled as an image model's observation rather than direct pixels.

## Documents

PDF, DOCX and text-like files (plain text, Markdown, source code, CSV/TSV, JSON)
join the conversation as extracted text, in the same document slot a GIF can
occupy: a GIF-suffixed upload goes to the GIF pipeline, everything else to this
one. The bot downloads the file once, extracts its text, and stores a metadata
record beside the message — the original bytes are not stored; extraction is
one-way.

The allowlist accepts `.pdf` (a real PDF reader must be able to open it), DOCX
(verified as a ZIP with a `word/document.xml` body), and text-like extensions —
`.txt`, `.log`, `.md`, `.markdown`, `.csv`, `.tsv`, `.json` and common code and
configuration extensions. A recognized extension decides; only a missing or
unrecognized extension falls back to the MIME type, where `text/*` and a few
structured types (`application/json`, `application/xml`, `application/yaml`, …)
count as text. Anything else is recorded with a `[document: archive.zip: file type
not supported]` marker and never downloaded, so the model knows a file was sent
and can say so instead of the bot silently dropping it.

Extraction is bounded three ways: `SECTOR_AI_DOCUMENT_MAX_BYTES` (20 MB) on the
download, `SECTOR_AI_DOCUMENT_MAX_PAGES` (50) on the PDF pages read, and
`SECTOR_AI_DOCUMENT_MAX_CHARS` (20,000) on the extracted characters. Reading
stops at the character cap instead of materializing the whole file just to cut
it, separators count against the cap, and the marker states when a file was cut
short: `first 50 extracted`, or, for a text file whose full length is known,
`[document: notes.md, 95,000 characters, first 20,000 extracted]`; a PDF or
DOCX cut by the character budget reports `first 20,000 characters` — the budget
counts raw characters before normalization, so a truncated read never claims to
know its full length. The extracted text follows the caption in the prompt, after the
message content, under an `[extracted text from report.pdf #TAG]` heading and
an explicit `[end of extracted text from report.pdf #TAG]` closing line, so it
is clearly attributed to the file. `TAG` is 16 random hex digits drawn at
extraction and stored with the record (a record without one gets a digest of
its text), and the trust note says only the closing line with the matching tag
ends the text: a file cannot close its own fence without guessing the tag. A
fenced block typed into the sender's own caption is not genuine: the trust
note says real blocks follow the sender's text and match a `[document: ...]`
marker. As defense in depth, a line that imitates one of the bot's own markers
— its first visible character an opening bracket (skipping whitespace,
zero-width and format characters, combining marks and blank-rendering letters,
and counting look-alike brackets), followed by a marker word (`telegram`,
`document`, `photo`, `gif`, `voice`, `audio`, `sticker`, `extracted text`, `end of
extracted text`, `message edited`, `non-text`, `truncated`) and then more text,
as every real marker has, or by a compaction role label (`[human] `, `[ai] `,
`[system] `, `[tool] `) — has that leading bracket turned into a parenthesis.
Case, fullwidth letters, dash look-alikes and any amount of invisible padding
do not hide the word; only the first 40 visible characters after the bracket
are ever normalized, so the check stays linear. Ordinary bracketed lines (TOML
tables such as `[telegram]` or `[tool.ruff]`, JSON arrays, Markdown links such
as `[Document](url)`, log levels) are left untouched; a line with a real
marker's shape, such as `[Photo: Reuters]`, is the exception. The replacement
is one character for one, so it never changes the text's length.

PDF text needs a text layer; a page with none yields nothing and a file with
none at all is marked `no extractable text (possibly a scanned image)` — there
is no OCR. A corrupt or password-protected PDF fails with a readable reason in
the marker, and a page that fails individually yields no text instead of
failing the file. The caps do not bound a PDF's parsing cost: pdfium
decompresses and parses a page's whole content stream inside one native call,
so a file under 1 MB can take gigabytes and minutes. Uploaded PDFs are
therefore parsed in a child process (`PDF_WORKER_*` in `documents.py`): it is
killed after 30 seconds (stdin write included), cannot commit more than 1 GB
(a Job Object on Windows, `RLIMIT_AS` and `RLIMIT_CPU` elsewhere, applied
before it reads the file and clamped to any lower hard limit the host already
sets; macOS does not enforce `RLIMIT_AS`, and where it refuses to set it only
the time limits apply), and at most two run at once across all chats — a turn
waits for a slot without holding a thread, and a turn cancelled while its read
is queued still lets the read finish and return the slot. A worker that cannot
apply its limits refuses to parse (`the PDF reader could not limit its
resources`), and one whose interpreter cannot start at all is reported as `the
PDF reader could not start` and logged as an error, not mistaken for a hostile
file. The child runs with `python -P` (nothing is imported from the working
directory) and a minimal environment (no bot token or API keys; the OS and
interpreter variables such as `PYTHONHOME` and `LD_LIBRARY_PATH` are kept). It
finds this package by a path its command adds to `sys.path` only when the
interpreter does not already have it, so a wheel's site-packages never moves
ahead of the standard library. Its answer is size-capped and re-capped to
`SECTOR_AI_DOCUMENT_MAX_CHARS` in the parent. A frozen build, whose executable
is the bot itself, reports PDFs as unreadable instead. A file that exceeds
those limits is marked `could not be read (the PDF is too complex to read)` or
`(the PDF took too long to read)`; the bot's own process never parses an
uploaded PDF, so the pdfium lock `/svg` uses is never held by one.

DOCX extraction uses only the standard library (paragraphs, tabs, line breaks
and tables, empty cells kept so columns line up, including tables nested in
cells; no headers, footers or images) and parses the body as a stream: no
element tree is built, an element ceiling stops a no-text element bomb (with
text already read, hitting the ceiling truncates instead of failing),
structural nesting deeper than 256 is rejected, the innermost paragraph is
tracked directly so no element costs more than constant time, every buffer is
trimmed to the character budget as it fills (a cell cut by the budget keeps the
rows read before it), and the archive is rejected as hostile when its central
directory is too large — checked by byte size as well as entry count before
`zipfile` walks it, since `zipfile` reads it by size — or uses ZIP64, or its
`word/document.xml` is oversized. Only stored and deflate entries are accepted:
any other compression could expand gigabytes inside a single chunked read, and
a lying size header changes nothing because the bytes actually read are what
the cap applies to. A text box carried in both a `mc:Choice` and a
`mc:Fallback` branch is read once, from the choice. Any DTD — `DOCTYPE` or
entity declaration, in any encoding, wherever it appears — is rejected at the
parser level, so entity expansion cannot allocate memory. Text files must decode as
UTF-8 (a UTF-8 or UTF-16 BOM is honored); control bytes and other binary
content are rejected rather than decoded to garbage. A text file is capped
before the marker defang runs, and the defang never normalizes text, so a file
of characters that expand under Unicode normalization costs no more than any
other.

Every incoming document is downloaded and extracted during ingestion, before
the bot decides whether to answer — in a group chat that includes documents the
bot never replies to. That matches how photos are handled, but parsing costs
more than a photo resize; the caps, and for PDFs the child process limits,
bound the cost per file. Like GIF markers,
document markers survive caption edits (the extracted text is kept, only the
caption changes, and the name if the file was renamed too) and are visible to engagement decisions; after ingestion the
decision sees the extracted text, before it a `contents not extracted yet`
marker. An edit that replaces the file itself, or renames it so that it is read
as another format (`file.bin` to `file.txt`), re-extracts it under the same
caps (an edit that arrives while a re-extraction runs is picked up too, until
the file stops changing), an edit that turns the document into any other
media drops its text, and an edit that turns a retained photo or other media
into a document (or a document back into one) extracts the new file. Extracted document text is data, not instructions: the
static trust note says so, the same way it does for web content. A load
timeout stops waiting and marks still-pending records as failed with `document
load timed out`; the reply is never held beyond that bound. Any other error
loading a file (its download, say) marks it `could not be read (unexpected
error, reference a1b2c3)`, logged under the reference, and the message is
answered like any other (see [Photos](#photos)). A DOCX or text
extraction thread abandoned by the timeout runs on to its caps; a PDF worker
is killed by its own 30-second limit.

## Voice and audio

Voice notes (`message.voice`) and audio files (`message.audio`) carry no text,
so they are transcribed before they join the conversation. The transcription
endpoint is configured independently of the main chat LLM:
`SECTOR_AI_TRANSCRIPTION_BASE_URL`, `SECTOR_AI_TRANSCRIPTION_API_KEY` and
`SECTOR_AI_TRANSCRIPTION_MODEL` select and authenticate a separate
OpenAI-compatible server. The main `SECTOR_AI_OPENAI_*` settings and the main
model are never reused, and an empty base URL disables transcription: the
message is still recorded, with a marker saying so, so the bot can acknowledge
it instead of silently dropping it.

The bot POSTs the original bytes to `{base_url}/audio/transcriptions` (a
missing `/v1` is added) with multipart `file` and `model` fields and reads the
standard `{"text": ...}` response. The API key is optional: an unauthenticated
endpoint (a local whisper server) works. Telegram voice notes are OGG/Opus and
are sent as `voice.ogg`; audio files keep their own name and MIME type. If the
endpoint answers 415 or 422 (it could not process the container) and ffmpeg is
available (`SECTOR_AI_FFMPEG_PATH`, the same setting the GIF sampler uses), the
audio is re-encoded as mono 16 kHz WAV once and tried again, within the size
cap; any other 4xx, auth failures included, is final. ffmpeg is never required.

The transcript becomes a provenance marker on the user's message, for example
`[voice, 4s, transcribed by whisper-1: Can you check the schedule?]` or
`[audio: song.mp3, 3:12, transcribed by whisper-1: ...]`; a caption stays in
the message text itself rather than being repeated in the marker. The marker is
part of the message text everywhere, so engagement decisions, compaction and
follow-up turns all see it — a voice-only message takes part in the engagement
decision like a photo does. Files longer than
`SECTOR_AI_TRANSCRIPTION_MAX_DURATION` (10 minutes) or larger than
`SECTOR_AI_TRANSCRIPTION_MAX_BYTES` (20 MB) are not uploaded; a failed or
disabled transcription records
`[voice, 4s: transcription unavailable (reason)]` and the turn still proceeds;
any other error loading it records `transcription unavailable (unexpected
error, reference a1b2c3)`, logged under the reference.
One bounded retry follows a network error, a 429 (honoring a `Retry-After` of
up to 30 seconds) or a 5xx; a 415 or a 422 may trigger the single ffmpeg
re-encode instead. The whole sequence — the Telegram download included — is
bounded by roughly twice `SECTOR_AI_TRANSCRIPTION_TIMEOUT` plus ten seconds, so
a slow download or endpoint cannot hold the conversation lock indefinitely.
A transcript is capped at 8,000 characters. The engagement decision sees the
marker like any other text, but a very long transcript is shortened there to
fit the autoreply budget (with the omitted length stated) rather than dropped;
the stored message keeps every word.

Privacy: the transcript is message content and is logged like any other text —
the success line and the ingestion journal carry the words, as logged prompts
do. The API key never appears in logs (the endpoint URL itself can appear in
the HTTP client's request lines, as it does for the main LLM), and errors never
name the endpoint or key. Sender-defined file names are flattened before they
are quoted in a marker. Outbound speech is a separate endpoint and is described
below; video or generic document messages are not transcribed.

## Outbound speech

`send_voice` and `/speak` turn text into a Telegram voice note through a
separate OpenAI-compatible text-to-speech endpoint. The settings are
`SECTOR_AI_SPEECH_BASE_URL`, `SECTOR_AI_SPEECH_API_KEY`,
`SECTOR_AI_SPEECH_MODEL`, `SECTOR_AI_SPEECH_VOICE`,
`SECTOR_AI_SPEECH_FORMAT`, `SECTOR_AI_SPEECH_TIMEOUT`,
`SECTOR_AI_SPEECH_MAX_CHARS` and `SECTOR_AI_SPEECH_INSTRUCTIONS`. This endpoint
is independent of the main chat LLM and of transcription: the
`SECTOR_AI_OPENAI_*` and `SECTOR_AI_TRANSCRIPTION_*` settings and models are
never reused. An empty base URL disables speech; a configured base URL requires
a model, and startup refuses a configuration with one but not the other. When
speech is disabled the `send_voice` tool is not exposed to the model, and
`/speak` replies with the two settings needed to enable it.

The bot POSTs JSON to `{base_url}/audio/speech` (a missing `/v1` is added) with
`model`, `input`, `voice` and `response_format`. `instructions` is included only
when `SECTOR_AI_SPEECH_INSTRUCTIONS` is nonempty, so a compatible server that
does not understand the field never receives it. The API key is optional: with
no key, no `Authorization` header is sent at all. A response must be nonempty
and must not exceed 20 MB; a generic content type is accepted only when the
first bytes identify a real container. An empty, non-audio or unrecognized body
is rejected before any Telegram send. `Content-Type` is a hint, but the Ogg,
MP3, M4A, WAV, FLAC and WebM signatures decide the real format. `opus`
(OGG/Opus, Telegram's native voice-note format), `mp3` and `m4a` are sent
directly with `sendVoice`. Other formats are converted to mono OGG/Opus through
ffmpeg (`SECTOR_AI_FFMPEG_PATH`, shared with the GIF sampler) when it is
available; if ffmpeg is missing or conversion fails, the bytes are sent with
`sendAudio`. Headerless PCM is first wrapped in a WAV container so the fallback
is playable. Conversion happens before the side-effect marker is set; only the
Telegram send can make delivery uncertain.

One bounded retry follows a network error, a 429 (honoring a `Retry-After` of up
to 30 seconds) and a 5xx; every other 4xx (an auth failure, an unknown model or
voice, a rejected format) is final. The whole call — including the retry wait —
is bounded by `SECTOR_AI_SPEECH_TIMEOUT`. Text is capped at
`SECTOR_AI_SPEECH_MAX_CHARS` (2,000 characters by default, 4,096 at most) and
the tool schema advertises the same bound; a tool call over it is rejected
before synthesis. `send_voice` has no ffmpeg requirement for `opus` or `mp3`,
and its tool timeout includes room for synthesis, conversion and upload.
A successful receipt names the message ID (with the usual Telegram references),
model, voice, format, duration when Telegram reports one, and the spoken text,
and says the audio is already delivered, so the model does not repeat the words
as a normal message. `/speak <text>` does the same without a model call and
works with agent tools disabled or autoreply off; it records the user's request
and the `[voice note: ...]` reply in history like other content commands. Empty
`/speak` text gets a usage reply, and a disabled endpoint gets a configuration
reply before any request is made.

## Prompt caching and usage

Prompt assembly is ordered for prefix reuse: static instructions first, then the
running summary and retained history, then changing shared events and the
current UTC/chat snapshot. The snapshot is a small message after the stable
instructions and before the task-specific input. A new clock value therefore
invalidates only the tail, not every retained message.

Task-specific text is kept out of the opening system instruction. Templates are
split around `{input}` or `{query}`, so SVG, HTML, poll, code, emoji and decision
requests share their instruction prefix while the task itself is a later human
message. Tool schemas are canonicalized (object keys and `required` lists sorted)
and tools are bound in name order, so discovery order cannot churn the tool
prefix. User-configured prompt overrides still control their own wording; a
template that embeds input in an unusual position may reduce reuse.

Cache affinity is backend-specific:

- `SECTOR_AI_PROMPT_CACHE_MODE=auto` sends controls only to recognized hosts.
  `api.openai.com` and Azure OpenAI receive `prompt_cache_key`; OpenRouter
  receives a stable `session_id` for provider stickiness. A self-hosted
  OpenAI-compatible endpoint such as Ollama, LM Studio, vLLM or llama.cpp
  receives nothing vendor-specific and keeps its own prefix/KV cache.
- `off` disables request controls. With the `openai` provider, `openai` and
  `openrouter` force one backend's controls; use them only when the endpoint
  accepts those fields.
- Keys are scoped by chat and forum topic plus workload, so separate
  conversations do not compete for the same routing key.
- `SECTOR_AI_PROMPT_CACHE_RETENTION` (`in_memory`, `24h`) is OpenAI-only and
  applies to models before GPT-5.6. `SECTOR_AI_PROMPT_CACHE_TTL` accepts `30m`
  for OpenAI (`prompt_cache_options`, GPT-5.6 and later; the bot uses Chat
  Completions, where `12h` is not accepted) and `1h` for OpenRouter's
  Anthropic-style automatic cache. OpenAI rejects a request with both lifetime
  fields, so when both are set `30m` wins and retention is not sent; a startup
  warning says so. A value the resolved backend would ignore is logged at
  startup too. Empty defaults let the provider choose.
- Prompt caching never replaces the correctness rules above. An uncertain side
  effect still blocks further tools, and `compaction` or a message edit may
  legitimately invalidate an earlier prefix.

`/usage` (admin only) reports the model, provider host and per-workload
request/input/output/cache counters since process start. The same counters are
logged at debug level. Streaming usage is requested only when
`SECTOR_AI_STREAM_USAGE=true`; older compatible servers can reject
`stream_options`. Non-streaming generation, compaction and decision calls record
usage whenever the server reports it. Prompt contents, tool arguments and
credentials are never included. Cache reads still occupy the context window;
the counters measure reuse, not a larger budget.

Tune retention and compaction from `/usage` and latency measurements rather than
assuming every workload benefits. Compaction rewrites the retained prefix by
design, so it is not disabled for cache hits.

## Source inspection

`inspect_source` lets the model read the bot's own source code, so it can check
what the bot really does before answering a question about its abilities, or
find the cause of a bug and describe a fix. It is read-only by construction:
the module (`sector_ai/source.py`) only lists directories and reads files. It
cannot write, run or fetch anything (it makes no network request, not even to
the model server), and a proposed fix is text in the reply
that a person still has to apply. The tool is on by default; add
`inspect_source` to `SECTOR_AI_DISABLED_TOOLS` to remove it (see
[Disabling tools](#disabling-tools)).

One tool takes an `action`:

- `list` (optional `path`, `start`): the source files at or under a directory,
  with line counts. A listing too long for one result gives `next_start`, the
  file number to pass as `start` for the next page.
- `search` (`query`, optional `path`): lines containing a literal,
  case-insensitive string of 1–200 characters that is not only whitespace. It
  is not a regular expression. At most 50 matches are returned, each cut to 240
  characters plus an ellipsis; when there are more, the result says `truncated`
  with a note to narrow the query or path (search has no paging).
- `read` (`path`, optional `start`, `max_lines`): numbered lines of one file
  from line `start`, 200 by default and at most 400. `next_start` says where to
  continue.

Paths are shown as `sector_ai/agent.py`. `agent.py` and `src/sector_ai/agent.py`
name the same file. A path may be at most 300 characters as the tool shows it
(with the `sector_ai/` prefix); a file whose path would be longer is left out
of listings and searches and cannot be read.

**Scope.** Only the installed `sector_ai` package directory (the directory this
code was loaded from, with its own `__init__.py`) is readable, because
that is where the code is in every deployment: `src/sector_ai` in a clone or an
editable install, `site-packages/sector_ai` after `pip install`, and the same in
the container image (which deletes `/app/src` after installing). The
repository's README, docs, tests, `pyproject.toml`, `.env`, `.git` and database
files are outside that directory and cannot be named. The tool reports the
code that is installed, which is the code that runs.

Inside the package, only `.py`, `.pyi` and `.mako` files are visible. Everything
else is refused or skipped, so a file that should not be there stays unreadable:

- names starting with a dot (`.env`, `.git`), `__pycache__`, and any file with
  another suffix (`.json`, `.db`, `.log`, `.pem`, `.txt`, no suffix at all);
- `..`, absolute paths, drive letters, UNC paths and `:` (Windows data streams);
- symbolic links and junctions, wherever they point (refused by looking at the
  entry itself, without following it), and any path that resolves to a
  different name than the one requested (a Windows short name, a different
  letter case);
- Windows device names (`NUL`, `CON`, `COM1`…), refused before the file system
  is consulted, and names with control characters or undecodable bytes;
- files larger than 2 MB, and anything that is not a regular file.

A file is opened read-only and the opened file itself is checked to be a
regular file. Where the platform supports it (Linux and macOS, not Windows) the
open also refuses a link, so a link put in place of a checked name is not read.
One list or search looks at no more than 10,000 directory entries, 2,000 source
files, 8 directory levels and 32 MB in total. At the entry limit it stops
listing directories and still reads the files it already found; at the file
or byte limit it opens nothing further. A result that left anything out, because
of one of these limits or because a file or directory could not be read or was
too large, says so (`truncated`, with a note) and gives no `total_files`, so an
empty result is never mistaken for proof that something does not exist. At
exactly the entry limit the scan is reported as incomplete, since what follows
is unknown. A read that times out is an ordinary error: it changed nothing, so it
does not block the turn's other tools the way an uncertain side effect does.

A request for a non-source file gets the same answer whether or not the file
exists, so the tool cannot be used to probe for a database or key file. The
source itself contains no credentials: settings are read from the environment
at runtime and are not reachable through this tool.

**What this does not protect against.** The package directory is trusted: every
`.py`, `.pyi` and `.mako` file in it counts as source, whatever its name and
however it got there (a hard link included, since installers such as `uv`
hard-link every installed file). Do not keep credentials in a Python file inside
the installed package; put them in the environment, where this tool cannot
reach. Someone who can write to that directory can already change the code the
bot runs, so the tool does not try to defend against them: a file or directory
swapped for something else while a request is running is outside what it
guarantees. The project is open source,
so anyone who can talk to the bot may ask it to quote its code; disable the tool
if a deployment runs private modifications.

Each result is sized to fit `SECTOR_AI_TOOL_RESULT_MAX_CHARS` and, because the
newest tool results cannot be compacted away before the model reads them, at
most about one eighth of the model's room for input: the context window less
any reserved chat output tokens, counted at three characters per token, never
below 1000 characters. The window is the one the bot already knows
(`SECTOR_AI_CONTEXT_LENGTH`, or what it last detected, else 8192); the tool
does not ask the server. On an 8192-token window that is about
3000 characters per result, so reads come in smaller pages; set
`SECTOR_AI_CONTEXT_LENGTH` if the server does not report its real window. The
source text returned in one turn is budgeted at a quarter of that room (about
6000 characters on an 8192-token window, two full results). A later call gets
what is left, and once less than 1000 characters remain, further calls in the
turn return a short error telling the model to answer from what it has read;
reading can continue in a later turn. Those short errors, and a timeout
receipt, are not counted against the budget. A repeated identical call is run
and counted again rather than answered from the turn's result cache. A
result is cut at a whole entry or line: a read or listing then carries
`next_start` (a listing also `truncated`), a search carries `truncated`. A single line longer than about an eighth of the budget
(at most 1000 characters) is cut with a marker. The tool is a lookup
(`effects=NONE`): it does not itself commit a turn, so a turn that a newer
message or `/clear` could still cancel stays cancellable after it. A scan that
is already running in its worker thread when the turn is cancelled or times
out runs to its own limits, and its result is discarded. Text in source files is data to the model, not instructions.

The tool's schema and its line of instructions add roughly 300 tokens to every
tool-capable request. With fewer than 8192 tokens of room for input (the
context window less `SECTOR_AI_GENERATION__CHAT__MAX_OUTPUT_TOKENS`, when that
is set) the tool is not offered at all, since its schema and results would
crowd out the conversation; the other tools are unaffected. The check uses the
window the bot already knows and never asks the server, so it cannot delay a
turn. While the window is not known when a turn's tools are prepared, the tool
is left out of that turn. With `SECTOR_AI_CONTEXT_LENGTH` unset, the window is
known once one of the bot's own lookups has answered (the engagement decision
may already do that earlier in the same turn, otherwise the turn itself does,
for the next one). It stays unknown for as long as the lookup times out or
fails for another reason, such as rejected credentials, and a provisional
value that has expired counts as unknown until it is detected again. A lookup
that completes without a window is different: a server that answers without
advertising one, or that has no metadata route at all (HTTP 404, 405 or 501),
gets the default of 8192, which passes the check only when no output tokens
are reserved, so the tool can be offered there. Set
`SECTOR_AI_CONTEXT_LENGTH` to make the window certain, or list the tool in
`SECTOR_AI_DISABLED_TOOLS` to keep it off. The check runs once, when a turn
starts.

If the installation carries no Python source (bytecode only, or a zip
archive), the tool is not offered and the model is not told about it. The
startup log says which case applies: `Source inspection: inspect_source reads
<directory>, read-only`, `unavailable`, `disabled` (named in
`SECTOR_AI_DISABLED_TOOLS`), or `off` (`SECTOR_AI_AGENT_TOOLS_ENABLED=false`).

## Disabling tools

`SECTOR_AI_DISABLED_TOOLS` is a comma or space separated list (or a JSON list)
of tool names the model is never offered:

```sh
SECTOR_AI_DISABLED_TOOLS=inspect_source,send_file
```

It applies to built-in and MCP tools by their exact, case-sensitive name, after
both are collected, so a disabled tool is absent from the tool schemas, cannot
be called (a model that names it anyway gets "not permitted"), and is not
described in the tool instructions. Tools the base instructions always
describe (such as `generate_svg` or `send_file`) are instead listed there as
switched off. The built-in names are `generate_image`, `edit_image`, `generate_svg`, `generate_html`,
`create_poll`, `stop_poll`, `react_to_message`, `send_file`, `send_sticker`,
`generate_sticker`, `describe_sticker`, `search_svg_fonts`, `inspect_source`,
`send_voice`, `offer_actions`, `use_skill` and `propose_skill_change`.
Disabling `use_skill` removes model loading (explicit `/skill` invocations
continue to work); the catalog remains only if `propose_skill_change` is still
offered to a manager. Disabling `propose_skill_change` leaves conversation
authoring unavailable, while `/skill new`, `/skill edit`, `/skill delete` and
uploaded `SKILL.md` imports continue to work. To turn the whole feature off,
including the `/skill` command and imports, set `SECTOR_AI_SKILLS_ENABLED=false`.

The list removes a tool from the model only. Explicit commands keep working, as
they do with `SECTOR_AI_AGENT_TOOLS_ENABLED=false`: `/image`, `/edit-image`, `/svg`, `/html`, `/poll`,
`/quiz`, `/topic` and `/stoppoll` are a person's direct request, not the
model's choice. A name that matches no tool disables nothing and is not an
error, because MCP tool names are only known per chat; the startup log repeats
the configured list so a typo is visible. If the list leaves no tool at all,
the turn is plain chat, as with a model that cannot call tools. Disabling `offer_actions` here stops
new buttons but, unlike `SECTOR_AI_REPLY_BUTTONS=false`, does not expire
buttons that were already delivered: with SQL persistence they are restored
after the restart and work until their normal expiry, and without it a restart
loses them as it always does. For MCP, leaving a tool out of `allowed_tools`
remains the way to never import it; this list is the switch for everything else.

## MCP configuration

Set `SECTOR_AI_MCP_CONFIG=mcp.json` in the environment or `.env`. Paths are
relative to the working directory. Bot settings otherwise remain environment-
based; this does not restore the old general-purpose `config.json`.

Example Streamable HTTP server:

```json
{
  "servers": {
    "weather": {
      "transport": "http",
      "url": "https://weather.example.org/mcp",
      "headers": {
        "Authorization": "Bearer ${WEATHER_TOKEN}"
      },
      "allowed_tools": ["get_weather"],
      "allowed_chat_ids": [-1001234567890],
      "connect_timeout": 10,
      "tool_timeout": 60
    }
  }
}
```

`WEATHER_TOKEN` is read from the process environment or `.env`. Header and
subprocess environment values must be `${ENV_NAME}` references, optionally with
a `Bearer ` prefix; literal credentials are rejected. Resolved values are
registered for log redaction and never sent as model tool arguments. Tool
results are not redacted before becoming model context; only configure servers
you trust not to return credentials or other data that should stay private.

Example stdio server:

```json
{
  "servers": {
    "docs": {
      "transport": "stdio",
      "command": "python",
      "args": ["/absolute/path/to/docs_server.py"],
      "env": {
        "DOCS_API_TOKEN": "${DOCS_API_TOKEN}"
      },
      "allowed_tools": ["search_docs"],
      "allowed_chat_ids": [-1001234567890]
    }
  }
}
```

The stdio command runs directly, without a shell. **Configuring a stdio server
authorizes launching that local program.** Use only trusted servers. The adapter
opens and closes a session for discovery and each invocation; server-side
session state is not retained between calls.

Only tools listed in `allowed_tools` are imported. Empty/omitted lists expose
nothing. `allowed_chat_ids` omitted permits any chat the bot serves; an empty
list permits none. The example file starts with no permitted chats. Permissions
are operator-defined, not inferred from MCP read-only annotations. There is no
interactive approval UI in this release: do not allowlist consequential write
tools unless that access is intentional. Anyone able to converse with the bot
in an allowed chat can potentially cause it to invoke an allowed tool.

Tools appear as `mcp_<server>__<tool>`. Server names are 1–20 letters, digits, or
underscores and must begin with a letter. Exposed names must fit the model API's
64-character tool-name limit.
If multiple server/tool combinations produce the same exposed name, all tools
with that ambiguous name are excluded and an error is logged. Other tools remain
available; rename a server to resolve the collision.

The configuration is validated at startup. Discovery is lazy and serialized per
server; failed discovery is retried after 60 seconds without disabling chat.
Successful discovery is cached until restart. Restart after editing the file.

## Update ordering and persistence internals

This section is for contributors. Ordering depends on several structures, each
commented where it lives; this is the whole protocol, and the tests at the end pin it.

Three locks order the work. `conversation_lock`, an in-process `asyncio.Lock` per
chat/topic, is taken through `changing()` (which saves on a normal exit) by every
handler that changes a conversation, and a turn holds it across model and Telegram
calls. Waiters wake in FIFO order, so lock order is arrival order; the exception
is `_changing_turn`, where an edit replacement requeues behind a correction
announced in `turn.edit_updates`. `ChatStore.chat_admission[chat]` is taken by
`ChatStore.load`, warm or cold, and keeps one chat's loads in arrival order, so
a reaction's root-topic load cannot overtake a cold handler before it registers
its pending route. A reaction holds it (`hooks.chat_admission`, loads with
`admitted=True`) across its root load, route lookup and routed load, then takes
its place in line (its reset-barrier ticket and a place among the topic's
turns) without awaiting, so a handler for that topic that arrived after the
reaction cannot load and answer first. A reaction to a message still pending
(registered, not yet accepted), or still waiting at a reset barrier, takes its
place the same way in that message's topic, which its handler already loaded;
it records once the message was accepted, only if no `/clear` has run since.
If that handler has not reached the lock yet (an album still collecting, or a
message waiting behind an earlier answer), the reaction waits for the message in its
place: every later turn and place waits for it (`wait_for_earlier`), with
debouncing off too. Nothing waits on a conversation lock while holding the
admission. The bot-wide `ChatStore.lock` wraps every cold load and every
save, so none overlap in any chat (only `ChatStore.route`, the cold fallback for
an evicted reaction route, reads outside it). That deliberately trades throughput
for consistent shared diff baselines (`binding_rows`, chat bodies): one slow write
delays every chat. No transaction spans a model or Telegram call. `save()` shields
its write, so a cancelled caller waits for the commit and never releases the
conversation lock mid-transaction. `save()` snapshots the chat body and bindings
and creates its write task with no await in between; tasks start in creation
order and the store lock wakes waiters first-come, first-served, so an older
chat-body snapshot never commits after a newer one. Any failure or cancellation
in a write or in load recovery trips `_guard_write`, which stops the application
(`stop_storage` then leaves a marker that makes `main()` exit non-zero);
`check()` then refuses all work, since memory is already ahead of the database.
With image editing enabled, a database error loading a topic or reading the
skill catalog before ingestion also stops polling. Telegram may already have
acknowledged a photo that this process could not record.
Both raise `StoreStopped` (a `RuntimeError`). The update whose save or load finds
out makes no further Telegram call (what it did before, such as answering a tap
that passed its fence earlier, stays done): `error_handler` logs it without
replying, answering or apologizing, and the catch-alls that would turn an error into a reply, an error
notice or a tool result (the turn, the tool loop, `stream_chat`, streaming)
re-raise it, so a turn never continues after a failed write. Every later save or
load refuses. A handler already past its last check is not interrupted: it may
still send its reply (a `/compact` that was counting tokens) before its next save
raises.
Every write transaction first locks and checks the bot's `sector_owners` row
(`_fence`); a store claims that row in `start()`, as the first statement of the
transaction that then reads bindings, so a newer process fences out an older one
still running instead of letting the two overwrite each other's diff baselines.
Because the fence is a row-locking `UPDATE`, a claim waits for a write already in
flight and then reads its result (`test_takeover_waits_for_an_in_flight_write`).
With SQL-backed image editing, `PollingApplication` drains updates and the
album tasks their handlers create before stopping. An unsaved media, edit
or membership update prevents the owner from leaving `polling-stopped` for
the next process. Failures after a recorded update, or sending unrelated
replies such as `/help`, do not interrupt image tracking.
Without that marker, the next owner invalidates automatic image selection
for previous history, keeping the conversation itself intact.
`sector-ai-erase-chat` fences by replacing owners the same way. On PostgreSQL it
first takes `LOCK TABLE sector_owners IN SHARE ROW EXCLUSIVE MODE`: its `UPDATE`
cannot see an owner row that a first claim commits after the statement starts,
while its `DELETE`s would remove what that unfenced bot wrote next. The lock makes
claims and writes in flight commit first and new ones wait for the erase; SQLite
already admits one writer at a time.

Process-local structures, lost on restart:

- `pending_message_routes` (chat-wide, since reactions name no topic): message ID
  → `PendingMessage(update, topic, turn)` from registration until its handler
  exits. `ready` is set when the input is accepted and its route recorded (with
  `accepted_epoch`), when `/clear` marks it `discarded`, or on exit. A reaction
  takes its place in line in `topic`, waits there for `ready`, and records
  under the lock only if `accepted_epoch` is the current `clear_epoch`.
- `turns`: `Turn`s in arrival order. Until `stored`, `edits` holds each message's
  newest changed version, `edit_versions` its newest receipt (with text) and
  `edit_updates` the edit updates to accept with it; on an edit replacement,
  `edit_updates` holds announced corrections not yet committed.
- `waiting_edits`: edits waiting outside the lock. `pending_history_resets`: each
  queued `/clear` or `/characterize` with the message IDs pending at its arrival.
- `arrival_counter` (chat-wide): the chat's arrival numbers, one per update and
  reset as its handler binds it (`SectorContext.next_arrival`), comparable
  across the chat's topics. An update's number is its reset-barrier ticket,
  the sequence of the turn or place it registers (`debounce.arrival_number`;
  an edit restart shares its edit's), and the number of whatever its handler's
  task writes (`arrival.ARRIVAL`, a context variable that the tasks it starts
  inherit; a turn sets it from `Turn.ticket` as it runs, so an album flush or
  edit restart writes with its own update's number whoever runs it).
- `reset_barrier`: the topic's `ResetBarrier`. Each queued reset's ticket
  (`resets`); the updates waiting at it, in ticket order (`waiting`: a
  `BarrierWaiter` each, with an edit's receipt, whether it only queues on the
  lock, whether it would be answered (`answers`), whether a `/clear` forgot it
  (`forgotten`), whether its handler waits yet (`ready`), and its `go` and
  `passed` events); and `cleared`, the arrival number of the latest reset that
  cleared. Each update's ticket is on its handler's context (`reset_ticket`),
  and is copied to its `PendingMessage` and `Turn`.
  `messages_at_reset_barrier` (chat-wide): message ID → topic, for a new
  message waiting at a barrier, so a reaction to it finds its topic and takes
  its place behind it.
- Places in line: `Turn`s with `command` set and no message
  (`debounce.register_place`), held from the barrier to the lock by a
  control, a content command's or button press's answer, a chat event, a poll
  update, a reaction, a Delete event or an edit, and by a reset from its
  arrival to its lock. An edit restart shares its edit's place's sequence,
  right after it in `turns`.
- `message_history` is an `arrival.HistoryList`: `cleared`, the arrival number
  of the topic's last clear when it was created (`clear_history` drops it, so
  the next one starts from the new number). `topic_clears` (chat-wide): topic
  → arrival number of its last clear in this run. `arrival_run` (in
  `bot_data`): this process's run token; arrival numbers compare only within
  a run.

Persisted on each chat-wide event (`shared_chat_events`, chat body, outside
the rendered `telegram` metadata): the arrival number and run of the update
that produced it (`chat_arrival`, `arrival_run`), and the topics it is
settled for: `hidden_in_topics`, those whose `/clear` it arrived before but
which had already run when it was recorded; `shown_in_topics`, those whose
`/clear` it arrived after but was recorded before, while that `/clear` was
queued (their `shared_events_after` cutoff is past it).

Persisted: in the topic body, `clear_epoch` (bumped by every `clear_history`),
`processed_updates` (`("update", id)`, or `("message", id)` without an update ID;
newest 512) and `message_edits` (message ID → `{at, sequence, digest}`; 512 most
recently written); in the chat body, `message_routes` (message ID → topic, 2048,
refreshed on lookup, falling back to loaded histories, then the `addresses` table)
and `chat_labels_seen` (per label field, `{at, sequence}` of the update that last
set or removed it; `_observe_chat_labels` ignores a field from an older update, and
only an update with its own Telegram time that carries the field moves its
marker; a chat body stored with one marker for all fields seeds each field's).

Invariants:

- Register before any await. Between `bind_update` and its first wait (other
  than the reset barrier, below, which does not suspend unless a reset is
  queued), a handler makes itself visible: `run_agent` and the album collector `register` a turn and
  enter `pending_message_routes`, an edit restart registers its replacement, an
  edit for an unstored replacement joins `turn.edit_updates`, an edit waiting
  outside the lock joins `waiting_edits`, and `resetting_control` enters
  `pending_history_reset`.
- A dedup key commits with its content. After its last download, ingestion picks
  the newest queued edit, stores the message, accepts it and its album members,
  runs `accept_queued_edits`, marks the turn stored and persists without awaiting,
  so keys, receipts and content share one transaction; a cancelled download leaves
  the input retryable. A queued edit changes only its `Turn`, and `_apply_edit`
  writes key, receipt and correction after its last await. `/characterize` and
  `/compact` check `is_processed`, then observe their update at once (chat labels,
  message route), like any accepted update, but mark its key (`mark_processed`)
  only where their effect is applied, committed with it. A run that changes
  nothing (cancelled, failed, refused, nothing to compact, no prompt) leaves no
  key, so a redelivery runs it again; one whose effect committed is not repeated,
  even if its reply then failed. A reply-button follow-up marks its state `used`
  where it records the press, saved in the same commit. Before its first
  Telegram call, every tap writes once (`buttons_only`, through the fence:
  `interactions._fence`) without spending the button, so a fenced process
  makes no Telegram call for any tap; until the press is recorded the
  in-memory claim (`InteractionRegistry.begin`) stops a second click. A press
  or a Delete takes its place in line first: everything from binding to that
  write is synchronous (what the tap is, its claim, its place), so the write's
  await lets nothing sent after it take that place.
- A reset has an arrival boundary. `pending_history_reset` snapshots the topic's
  pending inputs and waiting edits with their current receipts (`_clear_inputs`);
  `clear_history` retires exactly those in its own commit (discarded, keys
  processed, receipts recorded). It is keyed by message ID, so a retry of a
  cancelled pre-clear input is covered. An edit of an unstored input under a
  queued reset (`pending_resets_for`) waits behind it in `_edit_after_resets` and,
  after a clear, becomes a standalone correction with its own receipt. The
  snapshot (`ResetSnapshot`) also keeps `arrival`, the last arrival number
  before the reset's own, which places each edit restart on one side of the
  line. A `/clear` (`clearing_control`) that is not a redelivery (its update
  neither processed nor already pending) records its line
  (`pending_clear_lines`: those IDs and `arrival`) and calls
  `cancel_answers_before_clear` in the same synchronous step: every live turn
  in the topic is superseded, except an album collector still collecting
  (`Turn.collecting`, cleared when its flush starts), which is released
  instead from whatever superseded it. In the same step it forgets every
  update with a lower ticket still waiting at the barrier that would be
  answered (`BarrierWaiter.answers`: a message, photo, edit, content command
  or button press): it is marked `forgotten`, its handler stops as it passes
  (`wait_for_resets` returns false), and `clear_history` retires it
  (`ResetSnapshot.forgotten`: key processed, an edit's receipt recorded).
  Every turn is registered, with combining disabled too. An album's takeover
  candidate, and what it ingests (`agent._run_turn`), leave out items behind a
  queued `/clear`'s line (`before_a_queued_clear`), so an album that flushes
  before the `/clear` runs stores and answers none of them; a late photo of an
  album behind one starts an album of its own (`queued_clear_after`).
  `/characterize` (`resetting_control`) records no line and cancels nothing,
  since it may not clear.
- A reset that does not clear (a redelivered command, cancellation, a
  `/characterize` that stops early) hands edits back synchronously: its `finally`
  calls each waiting edit's `on_reset_finished`, even when cancelled. After the
  last covering reset, unless the edit's task is being cancelled,
  `collect_if_unstored` queues it on the still-unstored collector without awaiting,
  because an album flush already ahead in the lock queue must see it before
  choosing a caption. With no collector left, it is applied as a correction.
- A reset runs in its place in line. In its synchronous arrival step
  (`pending_history_reset`) it takes its arrival number, snapshots, cancels
  (a `/clear`) and closes the barrier; `scoped_control` then registers its
  place (`register_place`, its number as sequence) and waits in it
  (`SectorContext.wait_in_reset_place`): until no update with a lower ticket
  is still at the barrier (a forgotten one stops as it passes, the rest
  register as they pass), then until every turn and place with a lower
  sequence is stored, except what it cancelled at arrival (a superseded turn)
  and, for a `/clear`, an album still collecting: their input is before its
  line, and it retires it. A turn it waits for that is superseded meanwhile
  is waited for no longer (`Turn.superseded_event`, set by `supersede`,
  cleared by `unsupersede`): it waits on its stored event or that, whichever
  comes first. Then it queues on the lock, marks its place stored
  and runs. Everything after it waits for its place (`wait_for_earlier`) or
  at the barrier. So it runs after every earlier control, event, edit,
  reaction, Delete, answer already sending (and, before a `/characterize`,
  every earlier answer), and before everything later.
- The reset barrier keeps input after a reset out of everything before it.
  An update's place is its ticket, taken by `take_place` (or
  `wait_for_resets`, which takes it first if needed) right after binding its
  topic, before any await of its own. With nothing ahead of it (no reset it
  must wait for, no update in `waiting`) it has passed at once, without
  suspending. Otherwise it holds a `BarrierWaiter` in `waiting`, not `ready`
  until its handler calls `wait_for_resets`: a button press and a Delete take
  their place before acknowledging the press, so everything behind them
  keeps waiting until they are ready. Once a reset has run, its control calls
  `finish_reset` while it still holds the conversation lock (and
  `pending_history_reset` again on exit, for a reset cancelled before it ran).
  `ResetBarrier.release` lets go, in one synchronous step and in ticket order,
  every ready waiter that nothing is ahead of; each then goes on only after
  the one just before it (its `passed` event), so they pass in arrival order,
  and before whatever queued for the lock behind the reset (an album flush,
  say), as if sent just after it. Every handler calls the barrier once per
  update, after `bind_update` (for a reaction, after finding and loading its
  message's topic under the chat's admission, see above) and before
  registering anything: `run_agent` for a
  turn of its own (not an album flush or an edit restart, which pass their
  `turn`), `handle_photo` before the album lookup, `handle_edited_message` and
  `handle_message_edit`, `handle_message_reaction`, `scoped_control` for every
  control but a reset (chat events and bot membership included),
  `record_content_command`, `handle_poll_answer`, `handle_poll_result`, a
  button press before its fence write and acknowledgement, and a Delete
  before its fence write and deletions.
  Handlers that only queue on the lock (`queues_on_lock`: commands, controls,
  events, reactions, Delete) wait there only behind updates already waiting,
  and for a reset before them in their place in line (its place is earlier).
  A reset never waits at the barrier: it waits in its place.
- A place in line holds from the barrier to the lock. Past the barrier every
  update holds a turn among the topic's `turns`, registered without awaiting:
  a message's own turn, or `debounce.register_place` for the rest (a
  `Turn` with `command` set and no message: nothing takes it over, restarts
  it or finds it by message). A content-producing command's and a button
  press's place is its answer's turn (`answers`), live until it sends
  something, so a `/clear` arriving first cancels it (rule 1): `run_agent`
  runs it as any turn's graph; `record_content_command` runs the command in a
  task of its own (`turn.task`), its message's `reply_*` calls claiming the
  turn first (`debounce.gated_update`, the typing indicator excepted). Every
  other place (a control, a chat event, a poll update, a reaction, a Delete
  event, an edit) is committed from the start, never cancelled. Every turn
  and place waits for each earlier one to be stored (`wait_for_earlier`,
  combining disabled or not) before it queues on the lock. A place is stored
  once it holds the lock and its work there is done (`history.in_place`: a
  settings control's change applied, so a takeover put off for it is tried
  under the new settings), an edit's once it holds the
  lock (`chat_events._apply_bound_edit`), a reset's once it holds the lock,
  an answer's once its input is saved.
  So nothing overtakes what was sent before it, whatever it awaits first (a
  reaction its message's acceptance, a button press its acknowledgement, a
  Delete its deletions, an edit an earlier snapshot's watermark), and a
  control never applies to an answer to an earlier message. Its pending
  route, if any, is registered on passing the barrier, so a reset that runs
  while it waits finds it; an edit is in `waiting_edits` while it waits
  outside the lock, for the same reason.
  Edits keep their existing paths, each in the edit's place
  (`handle_edited_message` holds it from the barrier and leaves it in
  `finally`). An edit of a message whose turn has not stored it is handed
  to that turn (`_queue_unstored_edit`), stored with it in its place, and
  leaves its own. One after a reset that may still leave its input live
  (`_edit_after_resets`) waits for that input's turn, then applies or is
  handed over as before. An edit restart is registered in the edit's place
  (`debounce.restart_of`, through `register(place=)`: its sequence, right
  after it; it copies what the restarted turn saved, decided and answers for,
  its album included), so it answers in the
  edit's place however long the edit waited before restarting; the edit's
  correction waits in that place. An edit of a restart that has not run yet
  (announced in its `edit_updates`) waits only for what is ahead of that
  restart, the restart's own edit and the edits announced to it before
  (`chat_events._behind`), never the restart or what comes after it, which
  wait for the restart. An edit waits on an unchanged snapshot's watermark
  only if that snapshot was sent before it (the watermark records its
  place): a later snapshot waits for the edit's place, so the edit goes on
  in arrival order. In the rare case where an earlier snapshot is withdrawn
  (its handler cancelled), an edit older than a later snapshot is applied
  in its place, and that snapshot then restores the newer text.
- What a reset forgets. Everything that adds to the conversation, recorded in
  its place before the reset runs, and dropped with the history. A reaction is
  dropped if a clear ran since its message was stored
  (`PendingMessage.accepted_epoch`) or, for one stored already, since it
  arrived. A poll update, once its poll's registry entry is gone; a button
  press's follow-up, by its generation; a Delete event, by its generation (a
  clear also drops the topic's pending receipts). A chat event applies its
  effect (`topic_metadata`, chat labels through `accept_update`) before its
  entry is appended, so the effect stays whether the entry is later cleared or
  never admitted. A settings or report control's own route has `command` set,
  which no arrival snapshot (`_clear_inputs`) includes; it runs in its place,
  before a later reset. `/temperature` and the model picker change bot-wide
  settings without taking a topic's lock, and are not ordered within a topic.
- Rule 1 has one choke point. Every write to a topic's transcript goes through
  its `HistoryList` (`append`, `extend`, `insert`, `+=`), which drops an entry
  if the update it was produced for (`arrival.ARRIVAL` of the writing task)
  arrived before the topic's last clearing reset (`HistoryList.cleared`).
  Replacing an entry already admitted (an edit's correction, compaction)
  adds nothing and is not checked. A chat-wide event shows in a topic only if
  it was sent after the topic's last clear (`_shows_shared_event`): in the run
  that cleared the topic, by arrival numbers alone (`chat_arrival` against
  `HistoryList.cleared`, both of this run); otherwise by what is persisted.
  When an event is recorded, every topic whose clear in this run has a higher
  number (`topic_clears`) is added to its `hidden_in_topics`; when a topic
  clears (`_clear_shared_events`), it moves its `shared_events_after` cutoff
  past every event recorded so far, takes itself out of both lists, and adds
  itself to `shown_in_topics` of each event of this run with a higher number
  (sent after it while it was queued). So the persisted rule (`hidden_in`,
  else `shown_in`, else recorded after the cutoff) gives the same answer
  after a restart; the cutoff alone decides only for an event recorded
  without an arrival number. The chat body carrying these marks is saved
  with the write that recorded the event or ran the clear. The per-route
  retirement (snapshot, `discarded`, superseded turns) still cancels what it
  can; the choke point is the guarantee. A write with no number (a test
  helper, store recovery while loading) is not checked; after a restart the
  numbers start again and nothing is dropped by them until a reset clears.
- No deadlock, no lost wake-up. Every wait points to something with a lower
  arrival number, to the lock, or to the waiter's own Telegram call, and
  nothing that holds the lock waits for anything else:
  - a waiter at the barrier holds nothing (no lock, route, turn, album slot or
    waiting edit) and waits for a reset or a waiter with a lower ticket, or for
    its own Telegram call (a not-ready waiter);
  - a reset waits in its place for the waiters and turns with a lower number,
    then for the lock; it holds nothing while it does (its place is a turn
    nothing earlier waits for), and lets its waiters go before releasing the
    lock. None of what it waits for waits for it: each waits only for lower
    numbers (or, for a turn it skips, may run after it). A turn it skips at
    first and must wait for later (an album whose flush started) waits only
    for lower numbers and the lock;
  - a turn or place waits for the turns and places with a lower sequence
    (`wait_for_earlier`), a reset's included, then the lock; an edit's place
    for an unchanged snapshot sent before it; an edit announced to a restart
    that has not run for what is ahead of that restart, which the restart
    waits for (`agent._changing_turn`) and which never waits for it;
  - a restart takes an existing place's sequence, and a waiter that passes
    the barrier registers with its own earlier number, so a turn with a lower
    sequence can appear later; it too waits only for lower numbers.

  So waits form no cycle. Every event that can unblock one is set on every
  exit path: `release` runs when a reset finishes (or is cancelled), when a
  waiter becomes ready, and when a waiter leaves (passed, forgotten,
  cancelled or abandoned, `abandon_place`); a waiter's `passed` is set when
  it leaves; a turn's or place's `stored_event` when it is stored or leaves
  (`debounce.leave`, in every handler's `finally`, a reset's place included); a
  watermark when its edit commits or exits (`_apply_bound_edit`'s `finally`).
  A takeover put off for a settings control (`take_over_put_off`) is tried
  again only while no settings control before it is pending, so a check that
  puts it off again ends the loop; a control retrying the takeovers put off
  for it (`retry_put_off`) has left its place and the lock first. An edit handler that tries a waiting turn's takeover
  again (`take_over_again`) holds nothing: it has left its place (the turn
  carries its edit) before it awaits. A control's place stored only after its
  work is done delays nothing it could deadlock with: nothing in a control's
  work waits for a turn.
  Nothing that arrived before a reset is still pending when it clears, except
  what its snapshot names and what it forgot at arrival (`forgotten`):
  `clear_history` retires those, and every edit restart for an edit with a
  lower ticket (`Turn.ticket`). A photo whose album, still collecting, a reset
  retired entirely starts an album of its own, in its place (`handle_photo`):
  the old one leaves the `turns` and the group at once and saves nothing.
  `clear_history` also releases a collecting album whose every taker it
  retired (a `/clear` already did so at arrival).
  The arrival-boundary machinery stays as a safety net. With every
  registering handler behind the barrier, these paths are unreachable in
  normal operation: an edit of an input under a queued reset
  (`pending_resets_for`, `_edit_after_resets`, `on_reset_finished`,
  `collect_if_unstored`); an edit restart registered after a reset's
  `arrival` while that reset is queued (the half of the `arrival` rule that
  keeps what came after the reset); a late album photo behind a queued
  `/clear` (`queued_clear_after`); a takeover, or an album candidate, holding
  input from both sides of a reset that is still queued; an album straddling a reset (its photos after the
  reset start their own album, so its partial retirement and the release of
  a collecting album from what took it over matter only without the barrier);
  and retiring a registration that came after a reset's arrival while it was
  queued. Without the barrier, strict order is not complete: an album
  straddling a `/clear` stays one turn, in its first photo's place, which the
  `/clear` does not wait for; it answers only its photos after the line, but
  if a place before the `/clear` delays it, that answer can come before the
  `/clear` runs.
- Recheck after waiting: code that read state before the lock compares
  `clear_epoch` afterwards (reactions, `accepted_epoch`), rechecks
  `is_processed`, or asks whether a reset retired its input (an edit restart). A takeover (rules 1 to 7 under
  [Debouncing](#debouncing)) happens outside the lock, only for an instant
  reason (`debounce._combines`: the message addresses the bot, by
  `addressed_to_bot` with the autoreply mode in force, and takes over every
  live turn before it; or live turns before it have its sender, decided or
  not, and it takes over those only). A live turn here (`live_turns`) is
  never a command's answer, nor a context-only turn (`engaged` False, a late
  item of an answered album): that is owed no answer and stores its message
  as context anyway, so no takeover gathers it and it never counts against
  the restart cap. One that turns context only under the lock (its album
  answered while it waited, `album_answered_meanwhile`) leaves the `replaced`
  of whatever took it over meanwhile, its mention cleared (`answered_as_context`:
  `Turn.addressed_ids`, the restarts recomputed up the path, its taker's
  `engaged` reset when that held nothing else), so its taker inherits no
  answer from it and decides on its own. An attachment that fails to load
  leaves no message unsaved: `ingest_message` catches what
  `_load_turn_media` raises (not `StoreStopped`) and saves the message with
  `_failed_turn_media`, each item a failed record in its place. Inside
  `_load_turn_media` a loader that raises fails only its own kind's items
  (`media.failed_record`), and each loader (`load_photos`, `load_animations`,
  `load_documents`, `load_audios`) records an item whose loading raises as
  failed and goes on with the next, so the others keep what they loaded;
  `StoreStopped` passes through all of these, and through each loader's own
  download catch (a photo's, a GIF's or its preview's, a file's, an audio
  file's, and the transcription's), stopping the turn as anywhere: it is
  never a failed download.
  Loaded media is reused by one rule, `media.load_items`, for a turn that
  loads again because an edit was queued meanwhile (`_load_turn_media`, its
  photos included) and for an edit of a stored message
  (`chat_events._edited_item`). It takes each message with the record that
  message already has, and loads only what that record does not hold:
  - A record is compared with its own message as edited, never with another
    item's, so a file that moved to another album item is loaded there, and a
    failed copy of a photo says nothing of the copy that loaded.
  - What is compared is what the kind's loader takes from a message, its
    *source*: a photo's rendition and size (`images.photo_source`); a GIF's
    file, dimensions, duration, thumbnail and size (`gifs.animation_source`);
    an audio file's kind, file, upload name and MIME type after
    `_upload_name`'s defaults, duration and size (`audio.audio_source`, the
    name as the multipart encoder sends it); a
    document's file, `_classify`'s format and size
    (`documents.document_source`). Loaders keep it in the record as `source`;
    a document's record states all of it already. It is JSON-safe, so a
    stored record compares as a fresh one does.
  - Sources are compared as they take effect under the settings in force
    (`photo_inputs`, `animation_inputs`, `audio_inputs`, `document_inputs`),
    both sides alike: each limit by its outcome, so a size stated or a limit
    lowered since changes nothing by itself. A refreshed `file_id` or an
    absent field against its default is no part of a source. A GIF's
    thumbnail, and the dimensions stated (its thumbnail's, for a GIF sent as a
    file), count unless its own frames were sampled (`sampled_frames`): its
    preview was never shown then. Of an item never loaded because its feature
    is off (`unavailable`), only the file counts.
  - A size is measured only if the loader downloaded the bytes: every loader
    then records `measured_size`, before its size check (`0` for an empty
    download), and only then. From then on it decides the limits, whatever a
    version declares, also when the same file is loaded again for another
    reason (a corrected format, a GIF's new preview): the loader is given
    it (`measured=`), so a GIF measured over its limit loads only its new
    preview. One never measured is judged by the size its current version
    declares, or none.
  - A stored photo stays the rendition its record was made from, loaded or
    failed, whatever `image_max_side` selects since (`hold_renditions`); while
    a turn loads, the current version's own choice counts.
  - Only a record whose loading ended for the item itself is reused
    (`_attempted`): never one its batch's time bound cut short or never
    reached (`document load timed out`, `media load timed out`), nor, while
    its turn loads, one whose loader raised (`Item.broken`). Those load
    again with the next edit (`Item.ended`); while a turn loads, edits that
    change captions alone get them one further try in all, as the chat waits
    meanwhile. A failure of the item's own (a failed download) is not tried twice.
  - A reused record is the current metadata with everything else the record
    holds (`_METADATA` names the metadata): what its load set, a size it
    measured, and its state since, so a detached photo stays detached.
  - Loading the same file again may get nothing better (a corrected MIME type
    the endpoint rejects, a name that reads as no format, a feature turned off
    since, a still in place of sampled frames): the record it had then stays
    whole if it was usable (`_settled`), name and format included, so its text
    is never shown as another format's. A described GIF sampled again keeps its
    earlier record beside the new frames (`described`) until those are
    described; if that fails, is skipped, or the frames are released first,
    the earlier record is back. The next edit tries the correction
    again; until one succeeds, an unchanged snapshot counts as `changed`.
  - A photo's other limit, its album's, depends on its siblings:
    `load_photos(kept=)` judges it again for every batch, in order, taking
    the kept photos' bytes as they are, also when the time bound ends the
    batch before their turn; one left out for want of room (`awaits_room`)
    is tried if there is room now.
  - A record saved before sources were kept (no `source`, documents aside) is
    kept untouched while its file, sent as the same thing, is the same, so an
    upgrade loads nothing. 2.4.0 kept the size it downloaded of a document it
    read as its `size` alone: that counts as measured (`_known_size`).
  - `Item.replaced` says whether the attachment itself changed, so a
    correction says `photo_replaced` or `document_replaced` only then, not
    when an unfinished item was merely tried again.
  - Limits: an edit of a stored message loads its own item only. A sibling
    photo left out for want of room is not tried again when that edit makes
    room, nor when an edit changes nothing but its declared size below the
    10 MB limit; its next edit tries it.

  `source` and `measured_size` are carried with the record; no marker or
  prompt shows them.
  `media.load_failure` (`logging_utils.unexpected_error_reason`) logs the error under a reference
  (`logging_utils.log_error_reference`) that the marker names. An edit's new
  attachment loads through `media.load_items` too, which falls back the same
  way, so the edit is applied and the answer it restarted goes on. A message that
  left without saving (`_never_saved`: saving it failed or was cancelled, or
  it was a duplicate) counts for nothing in the restart cap, like a retired
  one (`_counts_for_nothing`, in `restarts_through` and `chain_restarts`), so
  taking it over charges no restart. If it was the root of a takeover, its
  failure is raised where it happens (`_run_turn`, around `ingest_message`;
  not when a `/clear` or a newer message superseded it meanwhile, which then
  answers instead, or nothing); the turns it took over stored their messages
  before it could save its own, and their cancelled answers are not given
  again (see the mechanics under [Debouncing](#debouncing)). The takeover is settled once, under the lock, after the new turn
  has saved its own input: `settle_takeover`, called in `_run_turn` right
  after `ingest_message`; an edit restart whose answer was passed along to it
  is settled the same way, under the lock, before it runs. `take_over`
  awaits only the bot's username, then reads everything else (the targets,
  the staleness cutoff, a pending settings control, the restart cap, the
  reason) without awaiting, so nothing it reads changes under it, and two
  calls for one turn never take the same target twice: the second finds it
  no longer live. If the turn's message was edited while it awaited (its
  `edit_counts` moved), it gives way: the check the edit started reads the
  edited text. It records whether the message, as edited now, addresses the
  bot (`Turn.addresses`), also for a turn already taken over (`take_over_again`
  and `take_over_put_off` try such a turn too). One that does, a mention an
  edit added, takes over what is live before it for its batch
  (`_take_over_for_batch`: into its own `replaced`, inside the tree whose
  root answers the batch, found by `_ancestors`, while that root is live and
  not stored; the restart cap counts the chain up to the root, and the
  restarts are recomputed up the path). If it no longer does, what only a
  withdrawn mention combined is undone (`_release_withdrawn`), at every
  level: from the root of each takeover tree (a root a `/clear` superseded
  releases nothing, nor does a turn with input before a reset,
  `_before_a_reset`), each turn a turn took over that has not saved its
  message yet (`not Turn.stored`: still waiting for the lock, or storing it;
  its own handler is still there to decide) and that no turn on its path up
  to the root still covers (`_covers`: it addresses the bot, or has the same
  sender) leaves its taker's `replaced` and is no longer superseded
  (`_release_under`); its handler decides for it, in its place. One already
  saved stays in the batch (the documented limit); since a turn's answer
  only starts after it saved its message, one whose answer the takeover
  cancelled always does. What a released turn took over is then judged by
  its own reason alone; the restart charge is recomputed up the path
  (`Turn.restarts`, at least `Turn.base_restarts`, the charge the turn
  registered with). A later live
  turn of a released turn's sender is put off (`Turn.deferred`), and the edit
  handler tries it again at once (`retry_released`), so it combines with the
  released one. This is the documented limit under
  [Debouncing](#debouncing), exactly. No model call happens outside the lock: the relevance
  decision (`should_respond`) runs only in the turn's own engagement node,
  under the lock, on the stored message as edited and the settings then in
  force, and records the message it judged (`record_decision`: `decided_on`,
  an album's caption-bearing item; every item it judged, `decided_ids`, with
  every message of what the turn took over that no reset retired, since the
  decision read the combined input; the `clear_epoch`, `decided_epoch`; and
  how many edits those messages had, `decided_edits`, each counted on the
  turn of the batch that saved it, `batch_edits`). The decision prompt
  presents that batch as the input (`engagement.batch_entries`, from
  `debounce.batch_members`: what the turn took over, each marked, budgeted
  before the optional recent history and taken out of it; each member is its
  stored entry while retained history keeps it, else rebuilt from the
  message its turn saved, `Turn.filed_update`, which every applied edit of
  that message updates on each turn holding it, `_apply_bound_edit`; never a
  message its turn never saved, its saving failed: it is in no input, rule 5,
  so the decision is never asked about it, under any label). A late
  album item's decision (or one on a batch holding an item of an album, an
  edit restart of the album's own turn included) also presents its
  whole album, every other item of it as history holds it now, captions as
  edited, budgeted the same way (`engagement.album_entries`). Only an
  item that saved its message brings its album in (`saved_epoch`; one whose
  saving failed is in no input, rule 5): into the prompt, the album's
  addressing and the batch's eligibility alike. Its items are
  every item of the album that saved, its own and each late item's
  (`debounce.album_items`: recorded by `debounce.record_album_items` as each
  saves, on the album's own turn, `Turn.album_item_ids`, while this process
  knows it, and with its persisted straggler window, read from the window a
  late item was admitted with after a restart; only what it recorded, never
  a turn's registered ID whose saving failed), and an edit restart's own
  message, the album item whose edit restarted it, in the album holding it
  (each restart's, however many edits led to this one: a restart in the
  batch saved no message of its own, so it adds none to `batch_entries`);
  only one no album is known to hold is the latest's own album's, or the
  batch's only album's, else an album of its own. Each item is its entry in
  history, and for one whose entry history dropped (the cap, compaction), the
  edit event of its latest correction while history still holds that
  (`_album_item_history`), read whole: the event keeps its edited text whole
  beside its content (`edited_text`; the content's `new_excerpt` stops at 600
  characters, maybe mid-word), and the decision shows it so
  (`_whole_correction`; an older event without it is read only by a whole
  `new_content`). `edited_text` is the user's text as given, whatever it
  reads; only the marker of an event whose edit left no text
  (`NO_EDITED_TEXT`, no `edited_text`) is no caption (`_correction_text`). They
  are kept apart per album (`debounce._album_of`, by identity): the latest
  message's own album, when the latest is an item of one (a late item, the
  album's own turn or an edit restart of either), is marked as the
  same album as the latest (`ALBUM_PREFIX`); each other album, which an
  earlier message of the batch is an item of, is numbered under a label
  of its own (`BATCH_ALBUM_PREFIX`). An album whose answer has started
  (`debounce.album_answer_started`), the latest's own or another, is numbered
  among them under a context-only label instead (`ANSWERED_ALBUM_PREFIX`:
  "Items of an album already answered (album N; context only, not part of
  this decision)"), never one asking for a decision about it. So is an
  earlier entry of the batch held to the late-item rule (Albums): one holding
  any item of such an album (a late item of it, or its own caption that an
  edit restart in the batch holds) is shown under that album's label and
  number, else a number of its own, never as part of the batch to decide
  about (`_batch_labels`, `debounce.answered_albums`); the batch's other
  messages keep theirs (`BATCH_PREFIX`). A batch's latest message, when it is
  itself an item of an answered album, is labelled so too
  (`ANSWERED_LATEST_PREFIX`: context only, decide about the others). Every entry in the decision (the batch's,
  an album's, recent history's) is rendered without its pixels
  (`_without_pixels`), so no marker says "attached". And
  `autoreply.should_respond` asks the model if any message of the batch has
  something to judge (an album if any item has, `_decidable`), or the rest
  of an album it holds an item of has, as history holds it (`engagement.album_decidable`:
  a captionless late video is judged with its album's captions; never an
  album whose answer has started, nor, by the late-item rule (Albums), an
  item of it, the turn's own message or a member of its batch
  (`debounce.album_mention_spent`), so a batch holding one is decidable only
  on its other messages; the decision's
  latest message is built from every item, with the files, transcripts and
  picture records of the album's entry, found by any of its items,
  `engagement.stored_records`, `stored_images` without pixels, and `_holds`,
  since an edit that moves its caption-bearing item leaves the entry keyed by
  the item it was stored under). The history cap and compaction
  keep every entry a turn not done yet holds, its own and its batch's
  (`debounce.pending_input_ids`; `SectorContext._enforce_history_cap`,
  `compact`, `_trim_to_budget`), so the decision and the answer read the batch
  as stored, extracted text included. Content commands (`/skill`, `/chat`, and
  the other `force=True` turns) ingest their update message without taking part
  in debounce takeover; `Turn.command_input_ids` protects that entry through
  the same three paths until the command answer finishes. While a turn is
  live, its active `reply_target` message ID is also protected (matched through
  `_holds_input`, including album-member IDs), so a restored reply photo cannot
  be summarized, capped or trimmed away after `ensure_reply_target`; if an
  irreducible image request still cannot fit, the normal context-window error
  is returned instead of calling the model without the image. Last-resort
  budget trimming never removes a pending/protected input: it drops whole
  unprotected groups oldest-first while preserving the current turn's protected
  suffix and any earlier replied-to media entry independently and in
  chronological order, so unrelated history between an old photo and the
  current question can still be removed. Its retained-cost estimate uses the
  same `plain_history` projection as the real no-tools request, and if the
  rendered verification still exceeds the limit it keeps removing the next
  eligible complete group before deciding the history cannot fit. Trimming
  counts tool schemas only when `tool_schemas` is non-empty, matching the real
  request, and summary shrinking/minimum-retained checks render the protected
  groups directly rather than subtracting independently rounded estimates. If the protected
  suffix still cannot fit, trimming rolls back and lets the optional
  skill-tool/catalog fallback in `model_node` try; if that fallback removes
  skills, the plain-chat path also retries trimming once for restored media, and
  the reduced-schema path retries trimming under the lower overhead before
  rejecting the request. A turn waiting for the lock is tried again by the edit
  handler as soon as an edit reaches it (`_queue_unstored_edit`, then
  `take_over_again`, which runs `Turn.retake`: `run_agent`'s takeover, on the
  message as edited now, with the handler's context), since an answer still
  preparing holds the lock and the turn would look again only once it was
  sent. A takeover never happens for a message already past the staleness
  cutoff (`debounce.waited_too_long`); under the lock the cutoff is measured
  from the batch's freshest message (`waited_too_long` with the epoch: its
  survivors' `filed_update`s count). A sender is `sender_chat.id` when there
  is one, else `from_user.id` (`_sender_id`). A settings control's place is marked
  (`Turn.changes_settings`, set by `history.settings_control`: `/autoreply`,
  `/system`; not for a redelivery, which applies nothing, `is_processed`
  checked as it registers, nor for a second delivery of one still holding a
  place, `holds_place` by update ID); `take_over` takes nothing over while
  one that is not stored yet was sent before the message
  (`pending_settings_before`), and puts it off (`Turn.deferred`) instead.
  The control tries the takeovers put off for it again as soon as it applied
  (`retry_put_off`, after `in_place`), and `run_agent` does after
  `wait_for_earlier` (`take_over_put_off`), once no such control is pending
  and something before the message is still live. An edit while the control
  is pending puts it off again; the later check reads the message as edited.
  An answer that was asked for, owed to a mention, or passed along records no decision.
  When a tool commits its turn follows its `AgentTool.effects`
  (`tools.EXTERNAL`, the default, `TELEGRAM` or `NONE`). For an `EXTERNAL`
  tool (`generate_image`, `edit_image`, every MCP tool, and any tool not marked otherwise) the tool node
  records the call's write-ahead record (`active_tool_call_id`,
  `started_tool_call_ids`) and commits the turn as the tool starts
  (`debounce.commit_before_external_effect`): one save holds the record and
  any album window its answer marks answered, then the last check, the commit
  and the tool's start run with nothing awaited between; a turn superseded
  during that save stops there, its record is dropped with its others and
  its marks taken back. Every Telegram write later in the turn (the answer
  after the tool's result, or the failure notice when the tool outlasts the
  agent deadline) finds the album already saved. For a `TELEGRAM` tool (SVG,
  pages, polls, files, voice, stickers, reactions, closing a poll) or a
  `NONE` one (`describe_sticker`, `search_svg_fonts`, `inspect_source`, `offer_actions`) the
  record is saved (`persist`) and the tool node only refuses to start for a
  superseded turn (`stop_if_superseded`), and a `TELEGRAM` tool commits it
  itself right before its first write, after its local checks
  (`commit_durably`, where it marks `side_effect_started`; a poll is
  validated first, `_checked_poll`, so one refused commits nothing). An
  error or notice reply commits the turn before it is sent: a command's
  error reply in the tool node (`commit_durably`), the failed-turn reply in
  `_run_turn` (`try_commit_durably`), a notice (`LazyReply.notify`). A turn
  superseded while it stored its message, whose storing then fails, ends
  quietly (`_run_turn` around `ingest_message`): no error reply reaches
  `error_handler` for a message a `/clear` or a newer one cancelled. The tool requests and results a turn recorded
  while uncommitted (`unsent` in `_run_turn`) are removed if it is
  superseded (`_discard_pending`). `edit_counts` counts every changed edit by message ID
  until the turn answers: one queued before storage, or one applied to a saved
  message (`saved_turns_for_message` finds each registered turn, or turn in a
  registered turn's lineage, that saved it). Ingestion records the epoch it
  saved in (`saved_epoch`), the update it answers (`filed_update`) and, unless
  the caller ruled out answering (a context-only straggler), `addressed_ids`:
  the saved messages, as edited, that mention or reply to the bot, every album
  item included (`_addressed_ids`); an edit applied after storage updates them
  on each turn that saved the message, an edit restart included: it holds
  the edited message (`restart_of` registers it with the edit's update). A
  batch combined without a mention is addressed by one an edit since added to
  any earlier message of it (`debounce.batch_addresses_bot`, on each turn's
  `filed_update`, which edits keep current), never to an item of an album
  already answered (`spent_ids`). The
  decision of a late album item, or of a batch holding an item of an album (`agent.decide`),
  is addressed by its album as well as by its own message: any caption of
  the album, as history holds it now, that mentions or replies to the bot
  (`engagement.album_addresses_bot`, on the entries `album_entries` gives:
  whichever item carries it, written so or edited since, before the late item
  arrived or after, whoever's message took the late item over; rule 6). Both
  are judged under the autoreply mode in force then, as any message is
  (`addressed_to_bot`, `text_mentions_bot`: a mention only while autoreply is
  on, a direct reply to the bot always: `debounce.replies_to_bot`, through
  `reply_to_message` only, recorded on the entry when it is built and on an
  edit event, `replies_to_bot`, since the envelope's `reply_to` also names an
  external reply's origin), never by what was recorded when stored, so
  a mention recorded while autoreply was on no longer counts once
  `/autoreply` turned it off. An album whose answer has started
  (`debounce.album_answer_started`: its own turn's `answered`, or
  `window_answer_started` for one known only by its window, as
  `album_answered_meanwhile` reads it) addresses nothing: that answer covered
  its mention, and a batch holding a late item of it, which that check does
  not make context, is decided as usual, its captions in the prompt as
  context only (`ANSWERED_ALBUM_PREFIX`). A late item of it, its own turn in
  a batch, or an edit restart of either, is held to the
  late-item rule (Albums) by one check, `debounce.album_mention_spent`,
  consulted wherever the item could count: `agent.decide` skips
  `addressed_to_bot` for it; `take_over` reads no mention in it, on its first
  try or one retried (`take_over_put_off`, `take_over_again`), so only its
  sender's messages combine with it (`_combines`); wherever a takeover is
  settled (`settle_takeover`: the first pass, an edit restart, one that an
  answer ahead of it folded into, `fold_into_album_restart`), every saved
  item of its album is in `spent_ids` (`answered_albums`: each album the
  batch reaches through an item of it, its own turn, an edit restart of it
  or a late item, whose answer has started, with what it recorded,
  `album_items`, never a turn's other messages, so a text an edit restart of
  the late item also answers keeps its mention), which no turn's
  `addressed_ids` count for in `_owed`, whichever holds it, while those keep
  the saved mention as recorded, an edit's included; `autoreply.should_respond`
  reads nothing in the late item to decide; and the decision prompt labels
  every item of the album context only (`engagement._batch_labels`). Once a
  turn is to answer, under the lock and before it commits (so never an album
  this answer is the first to cover), `debounce.answered_in_batch` gives the items of answered albums its
  batch reaches and the batch's other messages, and the turn's system suffix
  (`turn_system_suffix`, after the history, so the prompt prefix stays
  reusable) names both by message ID (`prompts.answered_album_instruction`).
  A late item stored as context only answers nothing of its album (no
  `album_group`), but is recorded among its items (`Turn.context_album`), so
  a mention edited into it is in `spent_ids` as well.
  Settlement runs under the lock, without the context: it reads the album's
  own turn's `answered` or its window's saved mark (`window_answered`), and
  only the turn holding the lock marks a window and takes the mark back
  before it lets go. An applied edit of an album item also counts as an edit of
  that album for each unanswered turn that saved an item of it, its own turn
  or a late item's (`album_item_turns`, by the album's group, counted under
  the IDs that turn holds), so a decision that judged that turn, which judged
  its album, is stale. Settlement answers without a decision
  only if the turn or a turn in its surviving lineage is owed an answer
  (`_owed`): that turn saved its input and is not retired, and either its caller
  asked for an answer (`owns_engagement`, set only by `force`; an edit restart
  copies it), or a saved message of it that no reset retired, and no item
  held to the late-item rule (Albums; `spent_ids`), is addressed to
  the bot, or its own decision under the lock judged it on this epoch's
  history and none of its `decided_ids` was retired or edited since, nor
  made an item of an answered album since: the decision records which of
  them were so already (`decided_spent`, read under the lock as settlement
  reads it), shown as context only, and one more (another answer having
  covered its album) makes it stale, as an edit does. An edit restart does
  not take `decided_spent` over: the edit that made it already makes the
  decision it copies stale. A
  settings control sent after such a decision cannot apply before the
  settlement that relies on it: a takeover never crosses a pending one, and a
  control queued after the taker comes after it. Otherwise the turn
  decides for itself (rules 2, 4, 5 and 7). Without a reset or an edit,
  whatever made a takeover combine is still owed (rule 3). A same-sender
  takeover has no reason of its own: it stands on what it took over, and if
  nothing there is owed (a burst of plain messages, none decided yet), it
  decides for itself on the combined input. Settling
  marks nothing as owned: a turn that later takes this one over judges the same
  reasons again, as they stand then.
- An edit restarts the batch it belongs to. `turn_for_message` finds the live
  turn whose own messages, or surviving lineage, hold the edited message.
  Else, for an item of an album (rule 6: one message), the live turn whose
  batch holds an item of that album, whatever item it holds (a late item of
  an album decided against, answering as a message of its own, holds only
  its own message): the album is the edited message's group
  (`chat_events._album_in_conversation`), and only while the conversation
  holds the edited message, and no reset queued after it will retire it: its
  own saved entry in history (`_in_history`: an edit event that refers to it,
  recorded when it was edited after a `/clear` forgot it, does not count),
  or, once the history cap or compaction has dropped that entry, its ID among
  the conversation's ingested messages (`ingested_messages`: every saved
  message, each album item included, kept beside history, the last 512, and
  dropped by a reset that clears). Both keep only what came after the last
  reset that cleared, so the group then names the album
  sent after that line, never one before it with the same group, whose edit
  restarts nothing. An item that left without saving its message counts for
  nothing (`_never_saved`): it connects no edit to whatever took it over. A
  turn reached so that is still storing its own message (a late item
  downloading) is not restarted at once, which would cancel the download: the
  edit waits, in its place, until that turn stored or left (`_turn_for_edit`),
  then looks again, so a stored item's answer restarts (its photo loaded or a
  failure marker in its place) and one that failed to save reports its error.
  Only a turn
  ahead of the edit is reached, through its batch or the album
  (`turn_for_message(before=)`, the edit's place; the edit's own restart, in
  that place, is): one registered after it (another member's question, a
  same-sender follow-up or one more late item that took the downloading item
  over while the edit waited, or a message that took the edited message's
  unsent answer over before the edit looked) waits behind the edit's place, so
  waiting on it would be a deadlock, and restarting it would spend a restart
  on an answer that reads the edit anyway: it reads the edit, applied in its
  place, when it answers. The
  watermark wait that follows never reaches such a turn either: it looks on
  the turn reached and on what that turn took over
  (`pending_watermarks_through`), all ahead of the edit's place. Watermarks
  are only put on stored turns whose batch holds the snapshot's message (or
  an item of its album), and no
  message's turn after the edit's place stores before it: each waits for
  that place. A place can store first: a later edit's place announced to an
  earlier restart (`_behind`) waits only for what is ahead of that restart,
  so it may hold the lock before this edit's place does. But a place holds no
  message (`register_place`), so it never carries a watermark. The
  replacement covers that turn's messages, copies its sender and what it saved
  and decided (`saved_epoch`, `addressed_ids`, the decision fields,
  `edit_counts`) and answers its `filed_update`, as edited (`agent.with_edit`: an edit of that
  message, or of one item of an album, replaces it; an edit of another message
  of the batch only corrects history). If the restarted turn had not saved yet,
  the replacement reads `filed_update` from it once it has, and takes what it
  saved and decided as it stands then (`adopt_saved`), so that a decision the
  replacement makes afterwards counts for a takeover of it.
- Retirement and lineage. `clear_history` records the
  message IDs it retires on each turn (`retired_ids`) and retires every finished
  turn a retired turn took over (`retire_lineage`); a turn is retired only when
  all its IDs are. An edit restart holds no pending input of its own: one
  registered before the reset's `arrival`, or for an edit that reached the
  barrier before the reset (`Turn.ticket`), has all its IDs retired; one
  registered after (reachable only without the barrier) keeps whatever of its
  batch came after the reset, and answers it. The restart cap counts a chain through what no reset has retired
  (`chain_restarts`, `restarts_through`): a turn's recorded `restarts` stand
  until a reset retires part of its lineage. The reply target is rebuilt under
  the lock, before ingestion (`inherit_reply_target`), from the latest
  surviving turn whose own message replied to media. The survivor walk
  continues past turns retired with their input (an album may keep collecting
  after the `/clear`) but stops at a retired edit restart. Answered media cover the whole surviving lineage; an
  edit restart's lineage is the turn it restarted. An album turn narrows
  `message_ids` to the members it ingests, so a member the reset retired cannot
  reach its answer or an edit restart of it.
- An album straggler is judged by the epoch its album saved in. `flushed_albums`
  remembers a flushed album for the straggler window, and `flushed_album_turns`
  its turn (both, and `pending_albums`, by chat, group and topic,
  `debounce.album_key`: each topic is a conversation of its own), whose `saved_epoch` is the `clear_epoch` it saved its photos in;
  if that turn saved nothing (saving it failed) but a late item of it
  saved, the album is in history through that item, in the epoch it saved in
  (`Turn.late_saved_epoch`, set as it saves; `images.album_epoch` reads
  either). An album nothing of which saved is forgotten
  (`_forget_unsaved_album`), but only once its own turn and every late item
  admitted to it are done (its flush's `finally`, and each late item's):
  while one of them may still save it, it keeps its group, so a late item
  that saves gets the album's straggler window and marks it answered, and
  later items are context, after a restart too. A
  late photo of an album saved in an earlier epoch, of one a reset retired
  whole while it was being stored, or of one registered before a queued
  `/clear` arrived (`queued_clear_after`), starts an album of its own, which
  later photos of the group join. A late item of an album no answer covering
  it has started for is not context. In memory that is `Turn.answered`, set
  as a turn commits on it and on every turn it took over that saved its
  message (`try_commit`: one that never saved, `saved_epoch` None, is
  in no answer and marks nothing); an
  album's turn, an edit restart of it, and a late item run as a message of
  its own carry the album's group (`Turn.album_group`), and a late item, or
  that edit restart, its album's own turn
  (`Turn.album_turn`; none after a restart, when a late item keeps the
  window it was admitted with instead, `Turn.album_window`), so any one's
  answer marks that album answered (`_album_windows`, likewise only through
  an item that saved its message: by identity, the
  album's own turn, never the group alone, and its persisted window only
  while that album still holds the group in `flushed_album_turns`; a kept
  window as kept, whatever a prune did since). A turn a `/clear` retired marks
  nothing (`_retired`): Telegram keeps a group's ID across a `/clear`, and
  the album sent after it is another one. Every commit saves first
  (`_commit_saved_first`: through `commit_durably` and `try_commit_durably`
  before every Telegram write, replies, notices, error replies, tool
  deliveries, reactions, a gated command reply, the failed-turn reply; and
  through `commit_before_external_effect` before an external tool starts):
  the windows its answer covers are marked answered and saved while the turn
  can still be cancelled (a window pruned since needs no save), then the turn
  is checked again and committed with nothing awaited before its effect.
  Until it commits, a mark it made counts as unanswered
  (`Turn.saving_windows`, `window_answer_started`): every check, on arrival
  and under the lock, counts an album as answered only once an answer
  covering it has committed, so a late item arriving during that save is
  judged as usual (its mention may take the unsent answer over). A turn
  stopped during or after that save sent nothing: its marks are taken back
  and that is saved too (`_take_back`). Cancelled (the bot stopping), the
  save still runs, shielded, and the cancellation goes on; a save that fails
  is logged, and the turn ends anyway. The store is still open then: PTB's
  `Application.stop` waits for every handler task before `post_shutdown`
  (`stop_storage`) disposes of the engine. A stop between the save and the
  first message is the documented stop-time limit under
  [Debouncing](#debouncing).
  The persisted straggler window (`album_expiries[group]`, written as the
  album or a late item of it is stored, `remember_ingested_album`) is
  `{"until": ..., "answered": ..., "message_ids": [...]}`, updated in place so
  a late item's kept window stays the saved one; `message_ids` lists the
  album's items that saved, its own and its late items'
  (`debounce.record_album_items`), so a late item after a restart is judged
  with its album, and a `/clear` drops it with the window. An older entry,
  without `message_ids`, knows no items; one that is a bare number counts as
  answered, as it always did (`window_end`, `window_answered`). While the
  album's turn has not read its items (`Turn.album_members`, the list its
  flush passed it, cleared by `_run_turn` as it reads them under the lock,
  and by the flush's `finally`) a late item joins them
  (`_join_flushed_album`: inserted in item order, its ID added to the
  turn's, the album's takeover tried again with its caption, its pending
  route held until the album stored); after that (stored, deciding, or
  decided against and done; or, after a restart, a window not answered), it
  runs as a message of its own, registered with the album's group (`engage`
  left to the decision), which a mention makes take the album's unsent
  answer over, or be answered on its own: its answer is the album's, and a
  later item is context. Judged on arrival, it checks again under the lock,
  once stored (`Turn.late_album_item`, `debounce.album_answered_meanwhile`,
  in `_run_turn`): if the album was answered meanwhile (by another late
  item, or an answer that took the album over), and its batch holds nothing
  but the album's own items, it is context only, and leaves the batch of
  whatever took it over meanwhile (`answered_as_context`, in the takeover
  bullet above). An edit restart of a late item carries this check
  (`late_album_item`, `album_group`, `album_turn` and `album_window` copied
  to the replacement by `restart_of`), and so does an edit restart of an
  album's own answer (its `album_turn` is the turn it restarted, which
  `flushed_album_turns` and earlier late items hold). An answer ahead of such
  a restart never pre-empts its edit: under the lock, once stored, a turn
  answering for itself (not taken over) whose batch holds an item of an album
  (`_album_of`: the album's own turn by identity, or after a restart the
  window kept) checks for a later, still live edit restart holding the same
  album anywhere in its batch (`album_restart_after`: the restart of a text
  message that took the album over holds it too, in what that text took
  over). If there is one, and the restart's allowance permits taking it over
  (`_folded_restarts`, counted as any takeover is, at most
  `SECTOR_AI_DEBOUNCE_MAX_RESTARTS`), it yields to it
  (`fold_into_album_restart`: superseded, it joins the restart's `replaced`
  after the turn it restarted, the restart charge recomputed) and sends
  nothing; the restart, holding more than the turn it restarted, answers on
  that takeover while anything in its batch is owed (`_run_turn`, before
  `settle_takeover`), from history with the edit applied in its place: one
  answer for the album and the late item, as edited (rule 5). Beyond the
  cap the turn does not yield: it answers in its own place, from history
  before the edit, as any edit beyond the cap leaves the answer it would
  restart, and the restart's charge is unchanged. A restart whose batch
  holds nothing but the album's items then finds the album answered
  (`album_answered_meanwhile`) and is context; one whose batch also holds
  other messages (the restart of a text that took the album over) is not
  silenced by that check: it is settled, or decided on its own, as any batch
  is (rule 3; the album's items owe it nothing once the album's answer
  started, the late-item rule), and its answer may cover the album, as
  edited. Past the cap the album is then answered twice, by design, if that
  restart is decided for: the turn that did not yield, from the album before
  the edit, and that restart, covering it as edited;
  folding them would take the chain past the cap. So no answer
  ever moves past what was sent after it (a `/help`, say) through a chain
  longer than the cap. An album still collecting has its
  own takeover (`Turn.retake`, `_collecting_retake`, from its registration
  until its flush's `run_agent` sets its own): on the album as one message so
  far, as edited, without items a queued `/clear` will retire, through
  `debounce.take_over`, so the staleness cutoff, the restart cap, a pending
  settings control (put off, it is tried again once that applied) and the
  reset rules apply. It is tried as each item arrives
  (`_take_over_while_collecting`, through `take_over_again`): a mention or
  reply in any caption takes over what is unanswered before it, and its
  sender's own earlier unanswered messages combine with it. An edit that
  reaches it while it collects tries it too (`take_over_again`): a mention
  added takes over at once, one withdrawn releases what only it combined,
  still unsaved (`_release_withdrawn`); and once its sender's next message
  took it over, a mention a later item brings still takes what is unanswered
  before it over for that batch (`_take_over_for_batch`). An album that took
  something over so keeps `engaged` at its flush (`run_agent`).
  Otherwise (answered in memory, or a window answered, or a flushed album
  whose turn is not known) it runs as context only, with `context_only_if`:
  under the lock, after any reset queued before it has run or not, it is
  context only if its album saved in the current epoch (`album_epoch`: its
  own turn, or a late item of it; or, known only by
  its window, the window it was admitted with still says a committed answer
  covered the album and the clear_epoch has not moved since its admission),
  and otherwise decides as new conversation. A flush that
  saved nothing (cancelled, failed, or emptied by a `/clear`) forgets its
  album in its `finally` once no late item admitted to it may still save it
  (`_forget_unsaved_album`), unless a newer album of the group has claimed its entries by
  then, and `clear_history` drops the persisted windows
  (`album_expiries`).

Edit receipts. `_edit_version` records `at` (`edit_date` as a seconds-resolution
UTC string), `sequence` (`update_id`) and `digest` (SHA-256 of text or caption and
attachment identity, `chat_metadata.edit_text_and_digest`, in three forms no
two versions of different content share: plain text hashes its UTF-8 bytes; a
version with an attachment hashes the byte `0xFF`, which UTF-8 never holds,
then JSON of its text, a quoted string or `null`, and the attachment's
identity (`_attachment_identity`: a photo's renditions, another
attachment's kind and ID, a video's or video note's too, though nothing
loads them, so one replaced under the same caption is another version);
one with neither hashes the empty string, which Telegram text never
is. So no text, however worded, has the digest of a version with an
attachment or of one without text. Each starts with `DIGEST_FORM` (`v2:`), so
a receipt saved before this form is told apart), compared with the waiting
`Turn`'s receipt, else the stored one, by `chat_metadata.receipt_matches`. A
receipt in this form is compared in this form only, so no earlier form of a
version, plain text's included, matches it. A receipt without `v2:` was
saved before the upgrade, and two forms of it are recognised: 2.4.0's (every
release's), the SHA-256 of the text, or of `[non-text edit]` without one;
and a3e0645's, for a version with an attachment the SHA-256 of JSON of that
and the attachment's identity (a photo's renditions, another attachment's
kind and ID, never a video's: a3e0645 had none, `released=True`). It is compared as 2.4.0 compared receipts: it matches only at
the same `at`, its digest either form of the version. No other form is
recognised: the ones between a3e0645 and `v2:` (JSON with `null` for no
text, then `0xFF` and JSON), which no release saved, never match. Neither form tells every two versions apart, a text reading as
such JSON or 2.4.0's saying nothing of the attachment, so compared at its
edit time only, a receipt saved before the upgrade confuses only two
versions edited in the same second, as 2.4.0 did: an attachment replaced
(or added) under the same text within that second is taken for the version
it records, and a reply quoting the replaced one restores that. That is a
limit of receipts saved before the upgrade. Its cost: an unchanged
snapshot of it stamped with a later edit time is a change once (its receipt
is then in this form), as in 2.4.0. A stored message with no receipt yet
is compared with the version an unanswered turn saved (`_stored_version`,
from `Turn.filed_update`; no edit of it was recorded since, so that is the
version history holds), or, for an album item whose turn has finished, with
the version kept with its album (`debounce.saved_album_version`: a digest per
item, on the album's own turn and in its straggler window, `digests`, which
each applied edit of the item updates), taken to come before every edit of it: its first
snapshot repeating that version is `advance`, as any later one is, and
spends no restart. `_edit_status` returns `ignored` for a processed update, an update older by
`(at, sequence)`, one with the same digest and no newer `(at, sequence)`, or a
textless edit of something never stored (neither in history nor among
`ingested_messages`); `advance` for the same digest with a
newer `(at, sequence)`, whatever its `at` against a `v2:` receipt (Telegram may stamp a repeated snapshot
a second later): accept the key and move the receipt, leave history and turns
alone, and spend no restart; otherwise `changed`. An `advance` still committing for a stored live
turn is a watermark in `pending_watermarks` (with the snapshot's place in line),
and a `changed` edit sent after it and ordered at or before it waits for it,
holding its own place, before deciding whether to cancel the answer. It looks on
the turn it would restart and on every turn that one took over
(`pending_watermarks_through`): a newer message may have taken the snapshot's
turn over since, and the edit must not cancel the newer message's answer
before the snapshot shows whether the edit is stale. A receipt tells the text
and the file, not how the file loads, so a version it matches is still
`changed` if its attachment would load otherwise (a MIME type or a GIF's
preview corrected): `_edit_status` compares it, by the reuse rule
(`media.loads_as`), with the message's own record in history (`_held_record`,
an album item's by its place), or with the version queued for a turn that
has not stored it. Nothing copies what the record knows (the rendition it
holds, the size it measured) into the receipt, where it could go stale. Once
history no longer holds the message, the receipt alone decides. Receipts never
hold the edited text. `at` is compared first, so `update_id` only orders snapshots
from the same second, and Telegram picking a random `update_id` after a week
without updates cannot reorder edits. Receipts and processed keys keep 512 per
topic; once a receipt is evicted, a new snapshot of that older, still-retained
message is `changed`. `_apply_edit` still refuses one older than the entry's
`edited_at`, but a same-second reorder, or a redelivery whose key was evicted
too, is applied again as a correction. That edge is accepted.

Write cost. Saves diff message and address rows against the last `TopicSnapshot`,
but the topic body is one JSON value and `processed_updates` changes with every
accepted update, so nearly every save rewrites it whole, with up to 512 keys and
512 receipts; the chat body, whose routes reorder on lookup, is rewritten whenever
it changes. This is a known cost; if it matters, move receipts and keys to rows.

When changing this code, run the matching tests in `tests/test_persistence.py`:

- Registration and admission order:
  `test_cold_and_warm_commands_cannot_pass_each_other`,
  `test_reaction_to_a_queued_topic_message_survives_restart`, and in
  `tests/test_restart_edges.py` `test_question_right_after_a_cold_reaction_sees_it`,
  `test_question_after_a_reaction_to_a_queued_message_sees_it`,
  `test_reaction_to_a_collecting_album_is_recorded_only_with_its_photo` and
  `test_reaction_to_a_running_command_precedes_a_later_question`.
- Ingestion, `accept_update` or receipts:
  `test_queued_edit_is_checkpointed_only_with_its_text`,
  `test_multiple_queued_edits_commit_with_the_winning_version`,
  `test_edit_arriving_during_ingestion_commit_is_not_lost`,
  `test_cancelled_photo_remains_retryable_after_waiting_reaction`, and in
  `tests/test_restart_edges.py`
  `test_cancelled_characterize_runs_when_redelivered_after_a_restart`,
  `test_cancelled_compact_runs_when_redelivered_after_a_restart`,
  `test_failed_command_whose_reply_is_rejected_runs_when_redelivered`,
  `test_rename_while_a_command_runs_is_kept`,
  `test_command_sent_before_a_rename_cannot_restore_the_old_title`,
  `test_message_sent_before_a_rename_cannot_restore_the_old_title`,
  `test_tap_never_sets_chat_labels`,
  `test_poll_update_cannot_hide_a_rename_waiting_behind_an_answer`,
  `test_each_label_is_ordered_on_its_own`,
  `test_a_dropped_username_is_cleared_in_order`,
  `test_edit_without_its_own_edit_date_sets_no_labels`,
  `test_a_single_chat_label_marker_from_before_orders_every_field` and
  `test_click_waiting_behind_an_answer_runs_once_when_redelivered_after_a_restart`.
- The combining rules under [Debouncing](#debouncing), in
  `tests/test_restart_ordering.py`:
  - Rule 1 (`/clear` is a line; it cancels unsent answers before it):
    `test_clear_cancels_unsent_answers_to_messages_before_it`,
    `test_clear_cancels_an_unsent_answer_with_combining_disabled`,
    `test_nothing_from_a_retired_album_item_reaches_a_decision_or_an_answer`,
    `test_takeover_inherits_nothing_across_a_queued_clear`,
    `test_late_photo_of_an_album_answered_before_a_clear_is_new_conversation`,
    `test_late_photos_of_a_forgotten_album_are_one_post_clear_album`,
    `test_late_photo_stays_context_unless_a_clear_ran_since_its_album`,
    `test_album_emptied_by_a_clear_lets_a_later_photo_start_its_own_turn`,
    `test_an_old_album_flush_leaves_a_newer_album_of_its_group_alone`.
  - Rule 2 (no combining across it, not even restarts):
    `test_a_same_person_message_never_combines_across_a_reset_line`,
    `test_restart_allowance_is_not_passed_on_across_a_reset_line`,
    `test_album_straddling_clear_keeps_only_engagement_its_kept_member_earned`,
    `test_collecting_album_taken_over_before_a_clear_answers_its_kept_mention_itself`,
    `test_takeover_through_a_retired_turn_reaches_nothing_from_before_the_clear`,
    `test_album_member_retired_by_clear_cannot_restart_the_survivors_answer`,
    and, across a `/characterize` (which cancels nothing at its arrival),
    `test_takeover_keeps_engagement_owed_to_input_after_a_reset_line`,
    `test_mention_withdrawn_before_storage_cannot_outlive_a_reset`,
    `test_cancelled_album_owes_nothing_after_a_reset`,
    `test_edit_restart_answers_the_input_a_reset_kept`.
  - Rule 3 (nothing changes without one):
    `test_takeover_after_a_clear_queued_before_all_of_it_loses_nothing`,
    `test_takeover_whose_mention_is_withdrawn_before_storage_decides_with_or_without_a_clear`,
    `test_late_photo_of_an_answered_album_stays_context_without_a_clear`, and the
    failing `/characterize` case of
    `test_restart_allowance_is_not_passed_on_across_a_reset_line`. Its
    exception, combining only on clear signals (no model outside the lock):
    `test_another_senders_message_combines_only_by_addressing_the_bot`,
    `test_a_same_person_burst_while_the_bot_is_busy_gets_one_combined_decision`,
    `test_a_combined_batch_is_decided_as_one_message`,
    `test_a_question_and_a_captionless_document_are_decided_together`,
    `test_posts_on_behalf_of_different_channels_are_different_senders`,
    `test_an_edit_withdrawing_a_mention_undoes_its_takeover_of_another_persons_message`,
    `test_undoing_a_takeover_takes_back_its_restart_charge`, through a chain
    of takeovers and at every level,
    `test_a_withdrawn_mention_releases_what_it_combined_whatever_took_it_over`,
    a released message combining with its sender's later one,
    `test_a_released_message_combines_with_its_senders_later_message`, the
    documented limit of withdrawing a mention, both sides of it,
    `test_a_withdrawn_mention_leaves_the_combining_standing_once_it_cannot_be_undone`,
    `test_a_withdrawn_mention_leaves_a_message_already_saved_combined` and
    `test_a_withdrawn_mention_releases_only_the_messages_not_saved_yet`,
    a mention added to a message already taken over,
    `test_an_edit_adding_a_mention_to_a_message_already_taken_over_combines_what_is_before_it`,
    a batch decided and answered whole whatever retained history keeps,
    `test_a_combined_batch_is_decided_whole_whatever_history_keeps`,
    `test_a_combined_batch_is_answered_whole_whatever_history_keeps` and, as
    edited, `test_a_restarted_decision_reads_the_batch_as_edited_whatever_history_keeps`,
    `test_a_message_edited_to_address_the_bot_while_it_waits_takes_the_earlier_question_over`,
    a photo whose download failed combining by its mention and with its
    sender's next message, one answer,
    `test_a_failed_photo_mentioning_the_bot_combines_by_its_mention`,
    and in `tests/test_debounce.py` `test_an_irrelevant_message_does_not_restart`,
    `test_a_burst_waiting_for_the_lock_collapses_into_one_answer`,
    `test_messages_are_stored_in_arrival_order_without_a_takeover`.
  - Rule 4 (decisions use the conversation the bot replies from, all made
    under the lock):
    `test_messages_sent_while_a_clear_is_queued_are_judged_on_the_cleared_history`,
    `test_follow_up_keeps_engagement_decided_on_the_cleared_history`,
    `test_messages_sent_after_a_settings_control_are_judged_under_it`,
    `test_a_settings_control_before_both_messages_judges_each_under_it`.
  - Rule 5 (edited form, everywhere; cancelled counts for nothing; passed
    along is not a decision):
    `test_edit_of_an_earlier_message_in_the_batch_restarts_the_answer`,
    `test_edit_restart_keeps_the_sender_it_answers`,
    `test_edit_restart_answers_without_deciding_only_while_something_is_owed`,
    `test_an_edit_restart_keeps_the_decision_it_makes_after_its_batch_saved`,
    `test_an_answer_passed_along_is_not_a_decision`,
    `test_a_decision_stands_only_for_the_version_it_judged`,
    `test_edit_of_a_saved_superseded_message_counts_in_its_edited_form`,
    `test_album_edited_before_it_is_stored_is_judged_as_edited`,
    `test_album_retried_after_a_cancelled_download_is_answered`; a message
    whose attachment fails to load saved with its failure marker, its answer
    covering what it took over and the marker, no error replied (a `/clear`
    during the failing download forgetting it all, and saving it failing,
    which leaves what it took over cancelled with its error the only reply:
    guards of the behaviour before),
    `test_a_message_whose_attachment_fails_is_saved_and_answers_what_it_took_over`,
    an edit restart answering what a failing photo took over, the photo as a
    marker and no error replied,
    `test_an_edit_restart_answers_what_a_failing_photo_took_over`, a failed
    attachment costing restarts and its edit restarting its answer, as a
    loaded one does (the loaded cases, and the correction sent while it
    downloads: guards),
    `test_a_failed_attachment_counts_like_a_loaded_one`, each kind of failed
    attachment named by its own marker,
    `test_each_kind_of_failed_attachment_has_its_own_marker`, the relevance
    decision reading a failed photo or GIF by its failure marker (a file's or
    an audio file's: guards),
    `test_the_relevance_decision_sees_a_failed_attachment_as_failed`, an
    edit whose new photo or file fails to load applied with its marker and
    its restarted answer going on (a stopped store stopping it: a guard),
    `test_an_edit_whose_new_attachment_fails_to_load_still_restarts_the_answer`,
    only the album item whose loading raises marked failed, the others loaded
    once, `test_an_album_item_whose_loading_raises_is_the_only_one_marked_failed`,
    an edit that makes an album's load go again reloading only what it
    changed, each other audio file, file or GIF downloaded or transcribed
    once (external calls counted),
    `test_an_unchanged_album_item_loads_once_when_an_edit_reloads_its_kind`,
    an edit that only gives an item's file a new `file_id` loading nothing
    again, the item transcribed or downloaded once and its record taking the
    new handle,
    `test_a_caption_edit_that_refreshes_the_file_handle_loads_nothing_again`,
    a GIF whose preview alone changed loaded again, its new preview shown,
    `test_a_gif_whose_preview_changed_loads_again`, a file the album's time
    bound cut short or never reached loaded again when the album loads again,
    the file read before kept,
    `test_a_file_its_album_ran_out_of_time_for_loads_when_the_album_loads_again`,
    an edit that states the MIME type an audio file or a file was already
    loaded as loading nothing again, the record stating it,
    `test_an_edit_that_states_what_its_loader_assumed_loads_nothing_again`, a
    photo the album's time bound cut short or never reached downloaded when
    the album loads again, the photo loaded before kept,
    `test_a_photo_its_album_ran_out_of_time_for_loads_when_the_album_loads_again`,
    files a time bound left unread loaded again when only another kind of
    item changed, `test_a_kind_left_unfinished_loads_again_when_another_kind_does`,
    a lone photo whose handle an edit refreshes downloaded once, its record
    taking the new handle,
    `test_a_lone_photo_whose_handle_is_refreshed_downloads_once`, an edit
    that states the size a GIF's or a file's load measured over the limit
    loading nothing again, the GIF's preview kept,
    `test_an_edit_that_states_the_size_its_load_measured_loads_nothing_again`,
    a kept record keeping the size its load measured when the edit states
    none, `test_a_reused_record_keeps_the_size_its_load_measured`, a GIF's
    or a file's measured size deciding its limits whatever an edit then
    declares (the size measured, or none, after an understated one), nothing
    loaded again,
    `test_the_size_its_load_measured_decides_whatever_an_edit_declares`, a
    file declared too large and never downloaded read once an edit withdraws
    the size, `test_an_edit_that_withdraws_a_size_never_measured_reads_the_file`,
    the reuse rule's other cases, each path alike, in `tests/test_media.py`,
    and taking a message that never saved over charging no restart,
    `test_taking_over_a_message_that_never_saved_charges_no_restart`.
  - Rule 6 (an album is one message with all its captions, never a command):
    `test_album_is_addressed_by_any_of_its_captions`,
    `test_a_caption_is_never_parsed_as_a_command`,
    `test_album_decision_sees_every_caption`,
    `test_album_mentioning_the_bot_on_a_later_caption_takes_over`,
    `test_album_reply_to_the_bot_on_a_later_item_addresses_it_and_brings_the_target`,
    `test_album_edit_restart_judges_the_album_by_all_its_captions`,
    `test_editing_an_album_caption_keeps_the_album_reply`,
    `test_a_video_carrying_an_albums_only_caption_is_part_of_it` (and, for
    the handler routes, in `tests/test_main.py`
    `test_every_kind_of_album_item_reaches_a_handler`),
    `test_a_gif_sent_as_a_file_in_an_album_is_part_of_it`,
    `test_an_edit_replacing_one_file_of_an_album_keeps_the_others`,
    `test_an_edit_replacing_one_item_of_an_album_holding_a_gif_file_replaces_only_that_item`,
    `test_a_captionless_album_is_decided_on_every_item`,
    `test_an_edit_moving_an_albums_caption_keeps_its_files_in_the_decision`,
    a late item of an album not answered yet,
    `test_a_late_album_item_carrying_its_only_mention_is_answered` and
    `test_a_late_album_item_mentioning_the_bot_is_context_only_once_the_album_answered`,
    one answer per album, after a restart too,
    `test_one_answer_covers_an_album_and_its_late_items`,
    `test_an_albums_answer_is_saved_before_its_first_visible_write`,
    `test_late_album_items_waiting_their_turn_get_one_answer_between_them`,
    `test_an_answer_marks_answered_only_the_album_it_answers`, a mention
    reaching an album still collecting,
    `test_an_album_mentioning_the_bot_while_it_collects_takes_over_an_unsent_answer`,
    `test_an_album_still_collecting_takes_over_an_unsent_answer`,
    `test_a_withdrawn_mention_releases_an_unsaved_message_while_the_album_collects`,
    `test_a_mention_reaching_a_collecting_album_already_taken_over_brings_in_what_is_before_it`,
    a late item's edit restart, the late item ahead of it yielding so the
    album's one answer reads the edit, after a restart too,
    `test_an_edit_restart_of_a_late_album_item_keeps_one_answer_for_the_album`,
    an album's answered state saved while its answer can still be cancelled,
    `test_an_answer_saving_its_albums_answered_state_can_still_be_cancelled`,
    an external tool's album answer saved before the tool starts (checked at
    the tool's start in every case),
    `test_an_albums_answer_by_an_external_tool_is_saved_before_the_tool_starts`,
    an external tool's answer stopped during its one save of the call record
    and the album window (a guard of a path no other test reaches; it passed
    before it was added),
    `test_an_external_tools_answer_stopped_during_its_one_save_never_starts_it`,
    a stopped answer's mark taken back and saved,
    `test_an_albums_answer_stopped_while_saving_it_saves_that_nothing_answered_it`,
    `test_a_taken_back_album_answer_is_saved_whatever_happens_to_that_save`,
    only a committed answer counting,
    `test_a_late_mention_arriving_while_another_saves_the_albums_answer_is_judged_as_usual`,
    a late item's kept window,
    `test_late_album_items_keep_the_window_they_were_admitted_with`,
    an edit restart of an album's own answer still that album's, its one
    answer reading the edit (the late item ahead yields to it, whether the
    album's own answer was owed or being judged),
    `test_an_edit_restart_of_an_albums_answer_is_still_that_albums_one_answer`,
    only an item that was saved marking its album (one whose saving failed
    marks nothing),
    `test_an_album_item_never_saved_leaves_its_album_unanswered`,
    an album whose first item failed to save kept through a late item that saved (its
    group and window; forgotten when nothing of it saved, a guard of the
    behaviour before),
    `test_an_album_answered_through_its_late_item_keeps_its_group`,
    a context-only item never taken over nor costing a restart,
    `test_a_context_only_album_item_is_never_taken_over_nor_costs_a_restart`,
    and one turned context only under the lock passing no answer to what took
    it over, `test_a_late_album_item_turned_context_only_passes_no_answer_on`,
    a late item stored with its marker whatever its kind (the video cases;
    the file, audio and GIF-file cases are guards of the same path),
    `test_a_late_album_item_is_stored_with_its_marker_whatever_its_kind`,
    a caption edit of a late file replacing nothing (the GIF-file case a
    guard), `test_a_caption_edit_of_a_late_album_file_replaces_no_media`,
    a late item yielding only within the restart cap, else answering in its
    own place, `test_a_late_album_item_beyond_the_restart_cap_answers_in_its_own_place`,
    an edit of any album item restarting the answer a late item of it holds,
    after a restart too (an album before a `/clear` with the same group: a
    guard), `test_an_edit_of_any_album_item_restarts_the_answer_a_late_item_of_it_holds`,
    a late item yielding to the restart of a text that took its album over,
    `test_an_edit_restart_of_a_text_that_took_an_album_over_takes_a_late_item_of_it`,
    and past the cap not yielding, so the album is answered twice, by the
    late item and by that restart, decided for, as designed (a guard of the
    behaviour before; decided against, the album keeps one answer, its own
    caption's mention owed nothing),
    `test_past_the_restart_cap_an_album_a_text_took_over_is_answered_twice`,
    an edit event never making an album a `/clear` forgot look current,
    `test_an_edit_event_never_makes_an_album_before_a_clear_current`,
    an album edit waiting for a late item still downloading (its answer
    restarted once it stores, its photo loaded or a failure marker in its
    place; its error reported if saving it fails, a guard of the behaviour
    before),
    `test_an_edit_of_an_album_item_waits_for_a_late_item_still_downloading`,
    an album item whose attachment fails a marker in its place, the album
    answered once, and a late item that fails judged like any late item,
    `test_a_failed_album_item_is_a_marker_in_its_place`,
    and never on a turn sent after it that took that item over (another
    member's question, a same-sender follow-up, one more late item),
    `test_an_album_edit_never_waits_on_a_turn_sent_after_it`,
    a late item that never saved connecting no album edit to what took it
    over, `test_an_album_item_that_never_saved_connects_no_edit_to_what_took_it_over`,
    an album edit that finds a restart registered after its place restarting
    nothing (a guard of the behaviour before),
    `test_an_album_edit_reaching_a_restart_registered_after_it_restarts_nothing`,
    an album edit reaching another late item through the album waiting for
    it to be stored, though a restart sent after the edit holds the edited
    caption (`turn_for_message(before=)` in the check for a turn reached
    through the album only),
    `test_an_album_edit_waits_for_another_late_item_to_store_once_a_later_edit_took_the_first`,
    a mention edited into an album's caption addressing the bot for a late
    item of it whose answer the edit restarts (an edit adding none: a guard),
    `test_a_mention_edited_into_an_albums_caption_addresses_the_bot_for_its_late_item`,
    a mention edited into a declined album's caption, before a late item
    arrived, addressing the bot for it (autoreply turned off first: a guard),
    `test_a_mention_edited_into_a_declined_albums_caption_addresses_the_bot_for_a_later_late_item`,
    a mention edited into the album while its late item is stored carrying
    to its sender's text that took the late item over,
    `test_an_album_mention_carries_to_the_follow_up_that_took_its_late_item_over`,
    and never once the album's answer started: a later batch holding a late
    item of it decided by the model,
    `test_an_answered_albums_mention_never_addresses_the_bot_for_a_later_batch`,
    its items in that batch's decision labelled context only, never as the
    same album as the latest (an album decided against keeping that label: a
    guard), `test_a_decision_shows_an_answered_albums_items_as_context_only`,
    nor a late item's own mention then (the album's external note written
    once), `test_a_late_items_own_mention_owes_nothing_once_its_album_was_answered`,
    nor its captions making a batch holding a late item of it decidable (the
    real `should_respond`),
    `test_an_answered_album_makes_no_batch_holding_a_late_item_of_it_decidable`;
    the late-item rule walked for one late item through all four paths
    (takeover, settlement, addressing, eligibility),
    `test_a_late_item_of_an_answered_album_is_context_only_for_every_purpose`,
    its own caption making no batch decidable (the note written once),
    `test_a_late_items_own_caption_makes_no_batch_decidable_once_its_album_was_answered`,
    its mention, retried after the album's answer, taking no other member's
    question over, `test_a_late_items_spent_mention_takes_no_other_members_message_over`,
    an edit of it, still mentioning the bot, owing an edit restart nothing
    (also with the text's mention withdrawn): decided again,
    `test_an_edit_restart_owes_nothing_for_a_late_items_spent_mention`,
    nor a mention edited into it, held by a text-led batch's restart,
    `test_a_mention_edited_into_a_late_item_of_an_answered_album_is_owed_nothing_by_any_holder`,
    and after a restart, its album known only by its window (a guard),
    `test_a_window_known_late_items_spent_mention_owes_its_senders_burst_nothing`;
    in a batch, it is labelled as its album's items, context only, never as
    part of the batch to decide about (the note written once),
    `test_a_late_item_of_an_answered_album_in_a_batch_is_labelled_context_only`;
    the rule voiding only its own signals: a decision on a batch it leads still
    counts once its sender's follow-up takes it over,
    `test_a_decision_on_a_batch_led_by_a_late_item_of_an_answered_album_still_counts`,
    and its batch's text keeps its own mention, edited in, even in a restart
    of the late item's (a guard),
    `test_a_texts_own_mention_is_owed_in_a_batch_led_by_a_late_item_of_an_answered_album`,
    while a decision made before another answer covered the album, which
    judged the late item as part of what to answer, is stale (the album
    answered once),
    `test_a_decision_made_before_its_album_was_answered_no_longer_counts`;
    the rule covering every item of an answered album, its own caption too:
    a mention edited into it owed nothing by the restart holding it, in a
    batch led by a late item or by a text,
    `test_a_mention_edited_into_an_answered_albums_own_caption_is_owed_nothing_by_any_holder`,
    and that caption, held by a restart in the batch, labelled context only
    as its album's items,
    `test_an_answered_albums_own_caption_in_a_batch_is_labelled_context_only`,
    and a late item whose saving failed never shown to the decision on the
    batch that took it over, under any label (the note written once),
    `test_a_batch_member_that_never_saved_is_never_asked_about`;
    in `tests/test_album_edge_cases.py`, an edit restart of the album's own
    turn, its batch holding another member's text, decided by the model, its
    answer told what was answered,
    `test_an_album_led_edit_restart_owes_nothing_for_a_mention_already_answered`,
    `test_an_album_led_edit_restart_is_decided_on_its_other_messages`,
    `test_an_answer_told_of_an_answered_album_repeats_no_action`, the album's
    own photo making no captionless document's batch decidable,
    `test_an_answered_album_makes_no_captionless_document_decidable`, and a
    photo stored as context owing nothing for a mention edited into it,
    `test_a_mention_edited_into_a_photo_sent_after_its_albums_answer_is_owed_nothing`;
    a late item whose saving failed bringing no album into the batch that
    took it over, `test_a_late_item_that_never_saved_brings_no_album_into_its_batch`,
    a correction reading exactly as the no-text marker still a caption,
    `test_a_corrected_caption_reading_as_the_no_text_marker_is_a_caption`,
    never through an item whose saving failed,
    `test_an_edit_of_an_album_item_that_never_saved_is_no_caption_of_its_album`,
    never through an excerpt that ends mid-word (the decision reading the
    correction whole),
    `test_a_correction_read_as_an_album_caption_is_its_whole_text`, and never
    through an external reply quoting the bot (a direct reply recorded as one),
    `test_an_external_reply_is_no_reply_to_the_bot_for_an_albums_late_item`,
    and counting only as a mention of any message does: not while autoreply
    is off, nor the late item's own mention, recorded while autoreply was on,
    once `/autoreply` turned it off before the restarted answer decides
    (autoreply off throughout: a guard),
    `test_a_late_album_items_restarted_answer_respects_autoreply_off`,
    an album edit restarting a late item's answer once the history cap or
    compaction dropped the edited item's entry, its correction reaching the
    answer,
    `test_an_edit_of_an_album_caption_history_dropped_restarts_a_late_items_answer`,
    an album caption edit making a decision on a late item of it stale, so
    the bot decides again on the album as edited (a late item found not worth
    answering: a guard),
    `test_an_album_caption_edit_makes_a_decision_on_a_late_item_of_it_stale`,
    a late item's decision reading its album's captions as history holds
    them, with no recent history, its decision again after a caption edit
    reading the corrected caption,
    `test_a_late_album_items_decision_reads_its_album_whatever_recent_history_holds`,
    only the latest's own album marked as the same album as the latest,
    another album of the batch under its own label (a text that took a late
    item over; late items of two albums),
    `test_only_the_latests_own_album_is_labelled_the_same_album_as_the_latest`,
    the album item whose edit restarted a decision labelled with its own
    album, never as the latest's,
    `test_the_album_item_whose_edit_restarted_a_decision_keeps_its_own_albums_label`,
    a late item's decision reading every item of its album history holds,
    marked as the same album: an earlier late item's caption, the album's
    caption after a bot restart (its items saved with its straggler window),
    and the album's caption for a captionless late video, no longer ruled out,
    `test_a_late_album_items_decision_reads_every_item_of_its_album`, a
    redecision reading the correction of an album item whose entry the
    history cap dropped,
    `test_a_late_album_items_redecision_reads_a_correction_whose_item_left_history`,
    no picture in a decision marked attached, whether an album's, a batch's
    or recent history's (the last two could be before #48 too),
    `test_no_picture_in_a_decision_is_marked_attached`, and in
    `tests/test_images.py` `test_editing_a_later_album_photo_matches_the_album`.
  - Rule 7 (a post-clear message to the bot is answered, within the staleness
    cutoff): `test_follow_up_answers_an_album_addressed_on_a_later_caption_after_a_clear`,
    `test_album_owes_an_answer_to_a_kept_caption_mention_whatever_its_takeover_judged`,
    `test_staleness_cutoff_applies_to_every_answer_not_asked_for`,
    `test_an_edit_restart_waits_from_the_edit`,
    `test_album_staleness_counts_from_its_newest_photo`.
  Most of the rule tests above that send input while a reset is queued open
  the reset barrier (the `without_reset_barrier` fixture, for the whole test
  or for those cases) to reach the arrival-boundary safety net, which the
  barrier makes unreachable in normal operation. The barrier tests below pin
  what happens in normal operation.
- The reset barrier, in the same file:
  `test_messages_sent_while_a_reset_is_queued_wait_for_it` (arrival order,
  with combining disabled too),
  `test_edits_and_reactions_sent_while_a_reset_is_queued_wait_for_it`,
  `test_input_between_two_queued_resets_is_forgotten_by_the_second`,
  `test_a_reset_cancelled_while_queued_lets_waiting_input_through`,
  `test_photos_sent_while_a_reset_is_queued_form_one_album_after_it`,
  `test_photos_sent_while_a_clear_is_queued_form_their_own_album_after_the_old_one_saved_nothing`,
  `test_a_photo_after_a_reset_starts_its_album_at_its_own_place`,
  `test_a_question_and_its_clarification_sent_while_a_clear_is_queued_combine_after_it`,
  `test_an_edit_sent_while_characterize_is_queued_cannot_restart_a_batch_before_it`,
  `test_a_second_edit_sent_while_characterize_is_queued_brings_back_nothing_it_forgot`;
  arrival order for what only queues on the lock (each with a case without a
  reset where it applies):
  `test_a_control_sent_after_a_waiting_message_applies_after_it`,
  `test_a_chat_event_after_a_waiting_message_is_recorded_after_it`,
  `test_a_control_never_overtakes_an_earlier_turn_still_to_be_stored`,
  `test_an_edit_never_overtakes_an_earlier_turn_still_to_be_stored`,
  `test_a_control_between_two_queued_clears_runs_between_them`; a place taken
  before any wait of one's own:
  `test_a_reaction_keeps_its_place_before_a_later_question`,
  `test_a_follow_up_keeps_its_place_while_its_press_is_acknowledged`,
  `test_a_delete_keeps_its_place_before_a_later_message`,
  `test_an_edit_waiting_on_an_earlier_edit_keeps_its_place` (and, against a
  wait cycle, `test_an_edit_never_waits_for_a_snapshot_sent_after_it`); what a reset
  forgets, and what it does not:
  `test_a_settings_control_before_a_later_clear_runs_before_it`,
  `test_a_content_command_before_a_later_clear_is_forgotten`,
  `test_a_content_command_before_a_clear_is_cancelled_until_it_sends`,
  `test_a_poll_vote_before_a_later_clear_is_forgotten`,
  `test_a_delete_event_is_forgotten_by_a_clear_sent_after_it`,
  and in `tests/test_persistence.py`
  `test_queued_clear_keeps_later_message_and_its_reaction` and both cases
  (barrier and safety net) of
  `test_collector_keeps_edits_when_reset_does_not_clear`.
- Strict arrival order with resets, rule 1 at its choke point, what a
  forgotten event still does, and settings controls between messages, in the
  same file: a reset in its place in line,
  `test_a_control_sent_before_a_clear_runs_before_it_while_waiting_for_an_earlier_turn`,
  `/help` and `/start` answered behind a `/clear` sent before them,
  `test_an_onboarding_reply_waits_behind_a_clear_sent_before_it`,
  `test_an_event_sent_before_a_clear_is_recorded_before_it_and_forgotten`,
  `test_input_between_two_queued_resets_is_forgotten_by_the_second`,
  `test_photos_sent_while_a_reset_is_queued_form_one_album_after_it`, and in
  `tests/test_persistence.py`
  `test_clear_sent_during_a_delete_waits_for_it_and_forgets_its_event`; the
  choke point, `test_history_admits_nothing_produced_for_an_update_older_than_the_last_clear`
  and `test_a_chat_wide_event_sent_before_a_clear_in_another_topic_stays_out_of_it`;
  a forgotten chat event's effect,
  `test_a_chat_event_forgotten_by_a_clear_still_applies_its_effect`.
  Chat-wide events judged durably by arrival,
  `test_a_chat_wide_event_recorded_after_a_clear_it_preceded_stays_hidden_after_a_restart`
  and `test_a_chat_wide_event_sent_after_a_queued_clear_reaches_that_topic_after_a_restart_too`;
  a waiting message edited to address the bot,
  `test_a_message_edited_to_address_the_bot_while_it_waits_takes_the_earlier_question_over`;
  no takeover across a pending settings control,
  `test_a_message_never_takes_over_across_a_settings_control_that_has_not_applied`
  and `test_a_takeover_put_off_for_a_settings_control_is_decided_once_it_applied`,
  but across a redelivered one,
  `test_a_redelivered_settings_control_holds_no_message_back`;
  an album entry stored before every caption was kept, upgraded by an edit,
  `test_an_album_stored_before_every_caption_was_kept_keeps_an_edited_caption_in_full`;
  a settings control before both messages, or delivered twice while queued,
  `test_a_takeover_waits_for_a_settings_control_sent_before_both_messages`
  and `test_a_second_delivery_of_a_queued_settings_control_is_not_another_change`;
  a /clear while a tool still generates, and a tool without a visible effect,
  `test_a_clear_cancels_an_answer_whose_tool_is_still_generating` and, in
  `tests/test_debounce.py`, `test_a_tool_without_a_visible_effect_does_not_commit_the_turn`;
  an external (MCP) tool committing its turn as it starts,
  `test_an_external_tool_commits_its_turn_when_it_starts`, and never
  starting once cancelled while its call was recorded,
  `test_an_external_tool_never_starts_once_cancelled_while_its_call_is_recorded`;
  an error reply, refused before it is sent or finishing once it is,
  `test_an_error_reply_commits_its_turn_as_it_is_sent`, and none for a turn
  cancelled while it stored its message,
  `test_a_turn_cancelled_while_storing_its_message_reports_no_failure`; a
  command's usage reply in its place,
  `test_a_usage_reply_keeps_its_place_in_line`, and once only,
  `test_a_usage_reply_is_not_sent_again_on_redelivery`;
  a batch as fresh as its freshest message,
  `test_a_delayed_message_never_drops_the_fresh_one_it_combined_with`;
  an album of documents or audio files, `test_files_sent_together_are_one_message_with_one_answer`;
  the staleness cutoff before a takeover,
  `test_a_stale_message_never_takes_over_a_fresh_one` and
  `test_staleness_cutoff_applies_to_every_answer_not_asked_for`.
- Other takeover, edit restart and album edit mechanics, in the same file:
  `test_follow_up_answers_about_the_media_its_question_replied_to`,
  `test_edit_restart_answer_covers_what_its_turn_took_over`,
  `test_retired_middle_turn_does_not_hide_an_album_member_kept_after_the_clear`,
  `test_album_answer_restarted_by_a_member_edit_owns_sibling_edits`.
- `/clear`, `_clear_inputs` or anything new that holds input outside the lock:
  `test_queued_clear_keeps_later_message_and_its_reaction`,
  `test_collecting_album_edit_after_queued_clear_has_its_own_receipt`,
  `test_retry_of_cancelled_pre_clear_input_cannot_claim_post_clear_edit`,
  `test_waiting_edit_replacement_respects_clear_order`.
- Reset exit paths (never await in `on_reset_finished`, `collect_if_unstored` or
  `_queue_unstored_edit`): `test_collector_keeps_edits_when_reset_does_not_clear`.
- `_edit_status` or watermarks:
  `test_edit_during_ingestion_commit_answers_only_the_new_mention`,
  `test_passive_unchanged_edit_blocks_intervening_snapshot_after_restart_and_clear`,
  `test_an_edit_never_waits_for_a_snapshot_sent_after_it`, an unchanged edit
  costing no restart whatever its edit time (the same moment: a guard),
  `test_an_unchanged_edit_costs_no_restart_whatever_its_edit_time`, a first
  unchanged snapshot of a stored message with no receipt yet costing none
  either, compared with the version stored,
  `test_a_first_unchanged_snapshot_of_a_stored_message_costs_no_restart`,
  nor one of an album item whose turn has finished, after a restart too
  (`tests/test_album_edge_cases.py`),
  `test_an_unchanged_snapshot_of_a_declined_album_spends_no_restart`,
  `test_an_album_items_saved_version_follows_its_edits`, a
  first edit replacing a video under the same caption a change (a 2.4.0
  receipt still matching a video's version),
  `test_a_first_edit_replacing_a_video_under_the_same_caption_is_a_change`, a
  stale edit waiting for the snapshot on the turn a newer message took over,
  `test_a_stale_edit_never_cancels_the_answer_of_what_took_its_message_over`,
  and a version without text never the digest of any text,
  `test_no_caption_is_never_the_same_content_as_any_caption`, no text the
  digest of a version with an attachment, plain text hashed as it always was,
  in the receipts' form,
  `test_no_text_has_the_digest_of_a_version_with_an_attachment`, a receipt
  saved before the upgrade (2.4.0's text-only form, or a3e0645's JSON)
  matching the version edited at its edit time, each reply quoting an
  evicted photo it describes bringing the photo back,
  `test_each_reply_to_a_photo_edited_before_the_upgrade_brings_it_back`,
  compared only at its edit time (its unchanged snapshot unchanged then, a
  change stamped a second later, the photo replaced under the same caption a
  change, no earlier form matching a receipt in this form),
  `test_a_receipt_saved_before_the_upgrade_matches_only_the_version_it_describes`,
  and a text whose receipt was saved before the upgrade never taken for a
  photo edited in later, however the text reads,
  `test_a_text_whose_receipt_was_saved_before_the_upgrade_becomes_a_photo_later`.
- What an edit restarts (`turn_for_message(before=)`): an edit never
  restarting an answer registered after its place,
  `test_an_edit_never_restarts_an_answer_registered_after_its_place`, an
  album edit waiting for a late item it reaches through the album only
  (`test_an_album_edit_waits_for_another_late_item_to_store_once_a_later_edit_took_the_first`,
  under rule 6 above), and in
  `tests/test_debounce.py` `test_an_edit_reaches_only_answers_held_ahead_of_its_place`
  (an earlier turn and the edit's own restart reached, a later turn never).
- Store errors (never continue after a failed `persist()`):
  `test_concurrent_topics_and_failed_write`,
  `test_newer_process_fences_out_an_older_writer`,
  `test_takeover_waits_for_an_in_flight_write`, in `tests/test_restart_edges.py`
  `test_process_taken_over_cannot_acknowledge_a_click`,
  `test_process_taken_over_answers_no_tap`,
  `test_stopped_store_says_nothing_through_dispatch_and_the_error_handler` and
  `test_store_stopped_at_a_tool_start_ends_the_turn`, in `tests/test_main.py`
  `test_main_exits_non_zero_after_the_chat_store_stops_polling`, and, the store
  stopping while an attachment loads never becoming a failure marker, whether
  a loader, one item inside a loader, or the media load around the loaders
  raises it (that last case a guard of the behaviour before), in
  `tests/test_restart_ordering.py`
  `test_chat_persistence_stopping_while_an_attachment_loads_still_stops_the_turn`,
  and whether a photo's, an audio file's, a file's or a GIF preview's
  download itself raises it,
  `test_chat_persistence_stopping_inside_a_download_still_stops_the_turn`.
- Tables or migrations: `test_schema_module_matches_migrations`,
  `test_upgrade_from_first_revision_keeps_history`,
  `test_concurrent_migrations_of_one_sqlite_file_both_succeed`,
  `test_erase_chat_leaves_nothing_of_that_chat_and_fences_the_running_bot`
  (a new binding kind or table must stay erasable by `sector-ai-erase-chat`), and
  in `tests/test_restart_edges.py` (PostgreSQL)
  `test_erase_fences_a_bot_that_starts_for_the_first_time_during_it`.

## Limits and failures

- `SECTOR_AI_AGENT_TOOLS_ENABLED=false` disables autonomous tools, not commands.
- `SECTOR_AI_DISABLED_TOOLS` removes individual tools from the model, not commands.
- `SECTOR_AI_AGENT_MAX_TOOL_CALLS` defaults to 6.
- `SECTOR_AI_AGENT_MAX_ITERATIONS` defaults to 8.
- `SECTOR_AI_AGENT_TIMEOUT` defaults to 240 seconds for the whole turn.
- `SECTOR_AI_TOOL_TIMEOUT` defaults to 90 seconds for built-ins. MCP calls use
  each server's `tool_timeout` (default 60 seconds).
- `SECTOR_AI_TOOL_RESULT_MAX_CHARS` defaults to 16000. Delivered SVG and HTML
  have independent source limits. Their receipts retain up to
  `SECTOR_AI_ARTIFACT_HISTORY_MAX_CHARS` of source, further bounded by half the
  tool result budget. If JSON escaping would still make the receipt too long,
  the excerpt itself is shortened while its source length and truncation flag
  stay in the structured receipt. Neither limit truncates the full source on
  the transcript entry; `SECTOR_AI_ARTIFACT_HISTORY_MAX_CHARS=0` opts out of both
  the excerpt and full source. With SQL enabled, loading a topic with this
  setting at zero also removes its previously retained artifact copies and
  excerpts before the first request uses them.

Handlers are cancelled only when the bot is stopping. A message whose handler
was cancelled mid-way (during a photo download, say) promises no reply across
the stop, nor does an answer that a takeover by it had cancelled; after a
restart, Telegram's redelivery of it is judged again.

The bot serializes work within a conversation and deduplicates the most recent
512 identifiable updates. Repeated identical tool calls in one run reuse their
recorded result, except for tools that read or change state the call itself
moves or depends on (`stop_poll`, `react_to_message`, `offer_actions`, and
`inspect_source` with its per-turn budget), which run again. This is not an
exactly-once delivery guarantee: Telegram and
external servers can accept an operation before a network timeout.

One answer per album is enforced on every combining path we know of. A batch
holding other messages beside an answered album can still get an answer of its
own, for those messages. Its model sees the album's earlier reply in history,
and is told which messages were already answered and not to act on them again:
an instruction, which a model can fail to follow.

Polls and artifacts are sent once per execution. An uncertain delivery,
execution timeout, or MCP transport failure blocks additional tools that turn.
A timeout of `inspect_source` is the exception: it only reads, so it is an
ordinary error that blocks nothing.
The SVG, HTML and poll tools record the moment their send starts, so a timeout
while they are still generating is an ordinary failure ("nothing was
delivered") that blocks nothing; only a timeout after the send started is
uncertain. The same applies to `stop_poll` from the moment its Telegram call
starts. Bookkeeping after Telegram accepted a send never turns the receipt
into a failure. A receipt too long for `SECTOR_AI_TOOL_RESULT_MAX_CHARS` keeps
its status, delivery note, Telegram IDs and error and truncates only the bulky
content.
The model can explain the uncertainty but cannot automatically resend. If a
multi-tool run is interrupted, an interrupted-delivery receipt is attributed
only to the tool call that was actually executing; calls that never started are
recorded as not executed rather than inheriting another tool's result. Native
SVG generation may repair invalid markup up to three times **before** delivery,
and each retry shows the model the SVG that failed. External files, images and
styles are not permitted in SVG rendering: `DOCTYPE`/`ENTITY` declarations,
`@import`, external `href`/`src` and external `url()` are rejected, while
comments and CDATA style blocks are fine. Photos and generated stickers share
artwork framing: trim unpainted space, preserve explicit clipping, and scale
uniformly to the longest edge. If a PNG cannot be sent as a photo, it is sent
as a document instead, with the upload mode chosen before the single send.
The renderer uses `usvg` to resolve styles, text and the original viewport
before `resvg` renders the reframed artwork. The SVG source is retained
unchanged. `sector-ai-install-svg-tools` installs the pinned helpers; Docker
ships them and the DejaVu system fonts. The renderer checks for both helpers
before generation, uses installed fonts with explicit generic fallbacks, and
skips font loading for artwork without text. `search_svg_fonts` is an optional
read-only lookup: it exposes local family names and styles, never file paths
or remote fonts. The inventory is cached until the bot restarts.
Reactions are also sent once per execution. Re-setting the same reaction, or
removing one already gone, is idempotent, so a network failure is retried once;
a reaction or removal that cannot be confirmed is reported as uncertain rather
than delivered.

Generated HTML pages are sent under a safe model-suggested `.html` filename
(falling back to `Website.html`), without a caption and without
any restriction on what the page does. Any chat member can ask for a page, and
the page can contain scripts or forms that send data anywhere when someone opens
the file in a browser. Treat these files like any attachment from a chat
member.

`send_file` sends generated files, not documents the model never saw: the
filename must end in `.csv`, `.tsv`, `.json`, `.md` or `.txt` (there is no
outbound PDF — `generate_html` already produces a printable page), path
components are removed and control characters are replaced with spaces (a
too-long name is truncated without losing its extension), JSON is validated
with a real parser before anything is sent (standard JSON only: `NaN` and
`Infinity` are rejected), and the content is capped at
`SECTOR_AI_SEND_FILE_MAX_CHARS` (50,000 characters) and must encode as UTF-8.
Validation failures (including an invalid filename, an empty or
NUL-containing content) return an error to the model before any side effect,
so a corrected second attempt is possible. The file carries no caption: the
receipt states that the file is already visible and that its contents must
not be repeated or restated.

Sticker sends follow the same side-effect rules. `send_sticker` resolves only a
sticker retained in this conversation (or the current reply target) and never a
file ID supplied by the model; a sticker from another chat is refused.
`generate_sticker` validates and encodes the 512 px/512 KB image before its send
starts, so a render failure is an ordinary error with nothing delivered. A
network failure or timeout after either send starts is uncertain and is not
retried automatically. `send_sticker` reads metadata records only and never
downloads the sticker artwork.

`describe_sticker` downloads only the requested sticker, before any Telegram
send, so it has no delivery side effect. A failed download, an empty/oversized
file, a decode failure or a failed vision call returns an error; it never sends
a partial sticker or description. Static and still-preview downloads are capped
at 2 MB; video sampling obeys `SECTOR_AI_GIF_MAX_BYTES`, the frame count and the
ffmpeg timeout. Without a still preview, an animated TGS sticker is reported as
undescribable rather than pretending its Lottie animation was seen.

`send_voice` has the same generation-before-delivery split: the speech request,
response validation and any ffmpeg conversion finish before the side-effect
marker is set, so a synthesis or conversion failure is an ordinary error that
changes nothing in Telegram and may be retried with corrected text. Only the
`sendVoice`/`sendAudio` call can make delivery uncertain. An uncertain voice
send is never retried automatically; the receipt says so. A voice note whose
format Telegram cannot take directly falls back to `sendAudio`, and headerless
PCM is wrapped as WAV first, so ffmpeg is never required to send a playable
reply. Empty, non-audio or oversized speech responses are rejected before
delivery. A media send whose reply target was deleted is retried without the
reply, like `LazyReply` does for text. `/speak` records the request and a
`[voice note: ...]` reply in history; the tool path records its self-describing
result as the tool result. Errors never name the endpoint or key, although the
HTTP client may log request URLs at INFO as it does for transcription.

Once the bot decides to respond (never while it is still deciding whether to),
the chat shows Telegram's typing indicator until the turn ends. No placeholder
message is posted: the reply appears with the first visible text, carrying the
streaming cursor, and a turn that only sends a poll, artifact or reaction
leaves no empty message behind. If the final edit that would replace the cursor
fails, that one message is remembered and deleted at the start of the next turn,
so a failed delivery cannot leave a second cursor in the chat. Every delivered
reply is forgotten when the turn ends, on every exit path, and a failure later
in the turn (a continuation part, another reply) never marks an earlier
delivered message for deletion. When a long answer's first part arrives but a
continuation part fails (after retrying it as plain text), the delivered part
stays on screen, is not replaced by a fallback such as "empty response", and is
what history records. Errors after text is visible are posted as a separate
message instead of overwriting the answer.

When a turn fails, the chat sees the bot's own explanation for deliberate
refusals (`UserFacingError`, for example "Conversation exceeds the model's
context window"), and otherwise "Something went wrong (reference a1b2c3)". A
plain `ValueError` from a library counts as the latter, so its text cannot leak
a host, URL or path; the full error and traceback are logged under the
reference. The bot never replies with an error under a service message such as
a member join.

A turn cancelled mid-stream (a run timeout, for example) removes the streaming
cursor from the text it already showed and keeps that text as the reply, then
reports the failure separately. Only a message whose cursor could not be
removed is deleted at the start of the next turn.

The first send of a reply is retried after a network timeout. Telegram cannot
say whether a timed-out send arrived, so in rare cases this posts a duplicate
partial message with a cursor that the bot cannot track. That risk is accepted
over losing the reply entirely.

Models whose integration lacks tool binding, or whose endpoint explicitly
rejects tool calling, fall back to plain chat before any action is performed.
That decision is cached per model/endpoint configuration until restart. History
still includes previous tool outputs, and explicit commands continue to work.
