# Agent and MCP tools

Sector AI uses one LangGraph workflow: ingest → engagement → context preparation
→ model/tools loop → completion. There are no background schedules, delegated
agents, durable checkpoints, or separate long-term memory database.

## Commands and conversation history

The model may select `generate_svg`, `generate_html`, `create_poll`, `stop_poll`,
or `react_to_message` without a slash command. The generation capabilities produce
**and deliver** their outputs; `stop_poll` closes an open poll this bot posted
in the conversation (the newest open one, or a specific poll message ID) and
reports the final totals; `react_to_message` sets one standard Telegram
reaction and never sends text. A successful delivery receipt states that the
content is already visible and that the question/options, image or page must not
be repeated, quoted or re-listed by the model, so the same poll or artifact is
not sent twice in text. A quiz delivery receipt additionally forbids revealing
the correct answers in the reply. Results from other tools, including MCP
tools, were not delivered to the chat; the model is told to relay what matters
from them unless their result says otherwise. `/svg`, `/html`, and `/poll`
select the generators directly; `/quiz` selects the poll generator with quiz
mode forced;
`/stoppoll` closes the newest open poll (or a message ID) without a model call;
`/topic` shares poll generation with a context-based
prompt. Reactions have no command. Commands bypass engagement and do not need
native model tool calling.

Requests, assistant tool calls, and matching tool results share one conversation
history. SVG/HTML results include generated source; polls include the actual
question and options. A result records whether delivery succeeded, failed, or
could not be confirmed, plus Telegram identifiers where available. Only a
confirmed delivery carries the "already visible, do not repeat" note. Text-only
models receive an attributed textual projection of those events.

The SVG source is context, not a claim that a model visually inspected the PNG.
There is no artifact database: follow-ups depend on the content still being in
recent history or its compacted summary. Compaction and history limits keep tool
call/result groups together. Large external results are explicitly truncated.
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
idempotent; an unresolved reaction is never reported as successful. Reaction
changes made by users are recorded as context events only where Telegram
delivers them: in groups and channels where the bot is an administrator, and
never for reactions set by bots.

`/code`, `/emoji`, `/decide`, and `/summarize` also record content requests and
responses, but are not autonomous tools. Administrative controls are not tools.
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
and system prompt, in that topic only. All history is lost when the process
exits, as before this uplift.

`/usage` lists each model and workload separately. Its cache hit rate counts
only requests whose backend reported cache use, and says "no cache data" when
none did.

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
quoted text, and a replied photo is marked but not downloaded. The bot does not
fetch the entire reply chain. Assistant replies and tool events also carry
timestamps. Compaction is instructed to preserve important dates and reply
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

Message and channel-post edits are intercepted before command or photo
dispatch. Live-location updates, which Telegram sends as a stream of edits, are
not edits of anything said and are ignored, as is any textless edit of a message
that was never stored. A caption edit keeps the photos already stored with the
message; a photo the edit replaced is downloaded again and the event says so. An
edit of any item of an album matches the album's entry; editing an item other
than the one holding the caption leaves the entry as is and the event carries
the item's new text. If the original is retained, its current text/caption is replaced and
a correction event records its ID, edit time and bounded before/after excerpts.
If the original has been compacted or was never seen, the event records the
available updated content without pretending the original is known. Stale edits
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
updates are deduplicated by update ID. The process-local registry retains the most recent 512
polls; restart/eviction loses that routing. `/clear` unregisters polls for the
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
topic. Routes and retained history are process-local, so reactions to messages
seen before a restart are dropped; most short command replies are sent outside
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
explicitly identified and not duplicated after ingestion. This decision neither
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

Every update is handled concurrently, so a command, event or poll vote waiting
on one conversation's lock never stalls other chats. Each turn still holds the
conversation lock, as do commands, controls and events. A turn is *committed* from
the moment it starts its first Telegram write (reply text, reaction, poll,
image, page) or its first tool execution. The flag is set before the request
goes out. Until then the turn has had no visible effect, so a newer message can
take it over:

- A message arriving while an older turn is uncommitted (running, or waiting
  for the lock) is checked for relevance. It is relevant if it replies to or
  @mentions the bot, comes from the same sender as an older turn that has
  already decided to answer, or the normal engagement decision says to respond.
  That decision reads history plus the new message, without writing to history.
- If it is relevant and the older turns are still uncommitted, they are
  cancelled. Their messages stay in history; a tool request whose tools never
  started is dropped. The new message's turn answers without deciding again,
  with every message in context, replying to the newest one.
- An edit of the message an uncommitted running turn is answering cancels that
  turn, applies the edit, and starts a new turn on the edited text. It reuses
  the original engagement decision if one was made. Only an edit that changes
  the message does this: a redelivered, stale or unchanged edit is ignored.
- An edit that arrives before its turn has stored the message (while the turn
  waits for the lock or for an album) is kept on the turn. The turn stores,
  decides on and answers the edited text, with no separate edit event.
- Otherwise, including any message after the bot has replied or acted, the new
  message waits and runs as its own turn, with its own engagement decision.

A turn only supersedes turns that arrived before it. Every turn waits until all
earlier turns have stored their messages before it takes the lock, whether or
not it took them over, so history keeps arrival order and a message still being
checked is never lost or answered after its replacement. A redelivered update
never takes over the turn it duplicates, even one that was superseded and has
not stored its message yet. Commit and supersede exclude each other: a
preview write queued by a turn that was just superseded is refused before it
reaches Telegram.

`SECTOR_AI_DEBOUNCE_MAX_RESTARTS` (default 3) caps how many times one chain of
turns can restart, so a busy chat cannot postpone an answer forever. `0`
disables debouncing. Slash commands are never superseded.

The supersede decision runs before the new message is ingested, so a brand-new
voice note is judged on its marker alone — `[voice, 4s: transcription
unavailable (not transcribed yet)]`, exactly as a photo is judged before it is
downloaded. That is the one place the words are not available: the note is
still transcribed and answered in its own turn, and the post-ingest engagement
decision does see the transcript; only the decision to merge it into an earlier
unanswered turn is blind to them.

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
stalling the chat.

Album items arrive as separate updates. The first one starts a
`SECTOR_AI_ALBUM_WAIT` timer that restarts with each new item, and the album is
answered as one message holding every photo, with the caption-bearing item as
the reply target. The wait is capped at 10 seconds after the first photo, or at
the configured wait if that is longer (up to its 30-second maximum): while the
album waits, later turns in the chat queue behind it. The album claims its place
in arrival order when its first photo arrives, so a text sent right after it is
stored after the album and answers both. A photo that arrives after its album
was answered is stored as context without starting another turn, in arrival
order like any other message. A redelivered album item is stored once.

Image tokens are estimated as `ceil(w/p) * ceil(h/p) + 4` with
`p = SECTOR_AI_IMAGE_PATCH_PX`, so compaction triggers on time. The exact
`/tokens` count uses the counting probe, because the text-only
`/responses/input_tokens` projection would drop images. Photos are not dropped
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
budget. Very old pending media with no explicit reply can still be summarized
away, so the explicit reply is the durable recovery path.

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
`[voice, 4s: transcription unavailable (reason)]` and the turn still proceeds.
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
are quoted in a marker. There is no outbound speech synthesis, and video or
generic document messages are not transcribed.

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
registered for redaction and never sent as model tool arguments.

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

## Limits and failures

- `SECTOR_AI_AGENT_TOOLS_ENABLED=false` disables autonomous tools, not commands.
- `SECTOR_AI_AGENT_MAX_TOOL_CALLS` defaults to 6.
- `SECTOR_AI_AGENT_MAX_ITERATIONS` defaults to 8.
- `SECTOR_AI_AGENT_TIMEOUT` defaults to 240 seconds for the whole turn.
- `SECTOR_AI_TOOL_TIMEOUT` defaults to 90 seconds for built-ins. MCP calls use
  each server's `tool_timeout` (default 60 seconds).
- `SECTOR_AI_TOOL_RESULT_MAX_CHARS` defaults to 16000. Native generated source
  is limited to half this size to leave room for result metadata/JSON escaping.

The bot serializes work within a conversation and deduplicates the most recent
512 identifiable updates. Repeated identical tool calls in one run reuse their
recorded result. This is not an exactly-once delivery guarantee: Telegram and
external servers can accept an operation before a network timeout.

Polls and artifacts are sent once per execution. An uncertain delivery,
execution timeout, or MCP transport failure blocks additional tools that turn.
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
comments and CDATA style blocks are fine.
Reactions are also sent once per execution. Re-setting the same reaction is
idempotent, so a network failure is retried once; a reaction that cannot be
confirmed is reported as uncertain rather than delivered.

Generated HTML pages are sent as `Website.html` without a caption and without
any restriction on what the page does. Any chat member can ask for a page, and
the page can contain scripts or forms that send data anywhere when someone opens
the file in a browser. Treat these files like any attachment from a chat
member.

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
