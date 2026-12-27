# Sector AI Telegram Bot

[![CI](https://github.com/roryeckel/sector-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/roryeckel/sector-ai/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/sector-ai.svg)](https://pypi.org/project/sector-ai/)
[![Docker](https://img.shields.io/github/v/release/roryeckel/sector-ai?label=ghcr.io&logo=docker&logoColor=white&color=2496ED)](https://github.com/roryeckel/sector-ai/pkgs/container/sector-ai)
[![License](https://img.shields.io/github/license/roryeckel/sector-ai.svg)](https://github.com/roryeckel/sector-ai/blob/master/LICENSE)

Sector AI is a Telegram bot that brings a chat model into your conversations. LangGraph orchestrates a single bounded agent over LangChain models. It can choose [image generation](#image-generation), SVG, HTML, generated files, stickers, poll (including quiz mode), reaction, poll closing, and explicitly configured MCP tools, while keeping the existing slash commands. Uploaded documents (PDF, DOCX and text-like files) join the conversation as extracted text. Stickers enter as metadata-only markers; an image-capable model can fetch one on demand to describe it.

## Backends

The bot runs on either of two backends. Both are first-class: streaming replies, photos, autoreply decisions, model switching and token counting all work the same.

- **Ollama** (default) — Ollama's native API.
- **OpenAI-compatible** — Chat Completions against any `/v1` endpoint: LM Studio, vLLM, llama.cpp, OpenRouter, OpenAI itself, or your own inference server.

No models are bundled. Point the bot at a server you already run and set `SECTOR_AI_DEFAULT_MODEL` to a model it serves. With a multimodal default model, photos are part of the conversation itself. With a text-only one, set `SECTOR_AI_DEFAULT_MODEL_VISION=false` and optionally `SECTOR_AI_VISION_MODEL` to have photos described; see [Photos](#photos).

### Ollama

Install [Ollama](https://ollama.com/download), then pull a model:

```sh
ollama pull <model>
```

`SECTOR_AI_LLM_PROVIDER` defaults to `ollama`, so nothing else needs enabling. Set `SECTOR_AI_DEFAULT_MODEL` to the model you pulled, or let an admin pick one at runtime with `/models`.

### OpenAI-compatible

Set the provider and point the bot at the server's `/v1` root:

```sh
SECTOR_AI_LLM_PROVIDER=openai
SECTOR_AI_OPENAI_BASE_URL=https://your-server.example/v1
SECTOR_AI_OPENAI_API_KEY=...
```

The URL must include `/v1`. Leave the key empty for a server that does not check one; the bot sends `dummy`. Use the server's own model names in `SECTOR_AI_DEFAULT_MODEL` (and `SECTOR_AI_VISION_MODEL`, if used), for example `vendor/model` on OpenRouter.

| Server | `SECTOR_AI_OPENAI_BASE_URL` |
| --- | --- |
| Ollama | `http://localhost:11434/v1` |
| LM Studio | `http://localhost:1234/v1` |
| vLLM | `http://localhost:8000/v1` |
| llama.cpp | `http://localhost:8080/v1` |
| OpenRouter | `https://openrouter.ai/api/v1` |
| OpenAI | `https://api.openai.com/v1` |

Ollama also has an OpenAI-compatible `/v1` route, so switching that server to the `openai` provider is only a URL and provider change.

### Context length

Context length is set on the server. For Ollama, use `OLLAMA_CONTEXT_LENGTH` in its environment or `PARAMETER num_ctx` in a Modelfile; for other servers use their equivalent, such as vLLM's `--max-model-len`.

The bot reads the window the server advertises, so `/tokens` can show a percentage and compaction knows when to run. It checks, in order: `SECTOR_AI_CONTEXT_LENGTH` when set above zero, then the model's own metadata (`/v1/models` `context_length` or `max_model_len`, Ollama's `/api/ps` or `/api/show`), then a conservative 8192. The lookup happens once per endpoint and model, not on every message.

### Context compaction

Instead of dropping the oldest messages at a fixed count, the bot keeps a short handoff: open commitments, decisions still in force, standing preferences, and actions not to repeat. When the next request would pass `SECTOR_AI_COMPACTION_THRESHOLD` of the context window, the oldest messages are folded into the handoff and only the most recent `SECTOR_AI_COMPACTION_KEEP_MESSAGES` stay verbatim. The handoff is sent as a second system message, so a custom system prompt keeps working.

Compaction uses the model server itself, so it works the same on every backend. OpenAI's native Responses compaction is not used: it returns an opaque item that is only valid on that API, and most compatible servers, including Ollama and most self-hosted ones, do not implement it.

If a summary hits its output limit, the bot retries with a smaller transcript chunk. All chunks must finish within the compaction deadline before the running summary and old messages are replaced. `/compact` (admin only) leaves history intact if that attempt fails. Automatic compaction can fall back to dropping old messages, but only if the next reply otherwise cannot fit.

`SECTOR_AI_COMPACTION_MAX_MESSAGES` still bounds history as a safety net. With a positive cap, the next answering turn compacts at 80% of it so messages are summarized before the cap can drop them. Messages still waiting for an answer (and the messages combined with them) are neither dropped nor summarized until that answer is done, so history can briefly exceed the cap. Set the cap to `0` to disable the message limit entirely and let the context window and compaction be the only guardrail; this requires compaction to stay enabled. A chat where the bot never answers does not run compaction, so with `0` its history grows until the next reply, and with a positive cap the safety cap remains the only passive bound.

### Per-surface generation settings

Set `SECTOR_AI_GENERATION__<SURFACE>__<SETTING>` in the environment or `.env`. Each surface
is independent: `CHAT` applies to both tool-enabled replies and plain chat, `COMPACTION`
applies to automatic summaries and `/compact`, `CODE` applies to `/code`, and `SVG` and
`HTML` apply to both commands and their corresponding agent tools. Generating a sticker
also uses `SVG` because it renders a generated SVG. Polls, engagement decisions, and
internal token probes are unchanged.

```dotenv
# Example for a reasoning-capable compatible backend:
SECTOR_AI_GENERATION__COMPACTION__REASONING=off
SECTOR_AI_GENERATION__COMPACTION__MAX_OUTPUT_TOKENS=4096
SECTOR_AI_GENERATION__COMPACTION__TIMEOUT=45
SECTOR_AI_GENERATION__CHAT__TIMEOUT=90
SECTOR_AI_GENERATION__SVG__MAX_OUTPUT_TOKENS=0
```

- `REASONING`: `default` sends no override. The OpenAI-compatible provider sends
  `reasoning_effort`; `on` maps to `medium` and `off` to `none`. Native Ollama
  sends `think` as a boolean or as `low`, `medium`, or `high`. Use only levels
  your endpoint and model support; an unsupported option can be rejected.
- `MAX_OUTPUT_TOKENS`: a positive per-request cap; `0` leaves the backend's limit
  unchanged. The bot reserves space for an explicit cap in the model's context
  window. It sends `num_predict` to native Ollama. For Chat Completions, the
  default is `max_completion_tokens`, with a retry using `max_tokens` if the
  endpoint rejects the parameter before producing output. For endpoints that
  silently ignore it, including Ollama's `/v1` endpoint, set
  `SECTOR_AI_OPENAI_OUTPUT_TOKEN_PARAMETER=max_tokens` to use `max_tokens` on the
  first request. Reasoning may count against the same cap, leaving no room
  for visible text. Code, SVG, and HTML generators do not send a result if the backend
  reports that it hit its output limit, whether the limit was configured in the bot or inherited.
- `TIMEOUT`: an optional wall-clock deadline in seconds for one model request,
  including a streamed reply. A compaction attempt shares a single deadline across
  its chunks and retries; without an override it uses `SECTOR_AI_LLM_TIMEOUT`.
  Other generator retries have independent request deadlines.
  This setting does not replace the shared transport timeout
  or extend the overall agent and tool timeouts.

Omitted settings preserve current behavior. The older
`SECTOR_AI_COMPACTION_DISABLE_REASONING` and `SECTOR_AI_COMPACTION_MAX_OUTPUT_TOKENS`
still apply unless the corresponding `COMPACTION` setting is provided. Use
`REASONING=default` or `MAX_OUTPUT_TOKENS=0` to explicitly clear a legacy override.
History thresholds and retained-message counts remain compaction-only.

Custom code and HTML prompts can request an optional first line of the form
`[[filename: example.ext]]`. The bot removes it before delivery and still accepts
source without a filename. It removes a complete outer Markdown fence without
rewriting its source, including text that resembles Telegram metadata.

### Message formatting

Model replies are rendered with Telegram formatting: bold and italic, inline and fenced code with the language label, links, block quotes, spoilers, and list markers. Headings become bold or underlined text and tables become monospace blocks, because Telegram has no heading, list or table entities.

Rendering uses Telegram message entities rather than `parse_mode`, so nothing is escaped and a half-written reply cannot break delivery. If Telegram rejects a formatted update, the same text is sent without formatting and the rest of that reply stays plain; formatting is never allowed to cost a message. Set `SECTOR_AI_MARKDOWN=false` to send raw text.

Replies longer than Telegram's 4096-character limit are split across messages at line breaks, with entities continuing across the split.

### Outbound rate limits

Every outgoing chat request shares a small PTB `BaseRateLimiter` budget of about 30 requests per second. New messages and edits share one request per second per chat and 20 per minute per group or channel (groups and channels share a negative chat ID, so both receive the group quota); Telegram counts edits against the same limits as messages. Live drafts and typing actions have their own documented budget of 20 calls per five seconds and 40 per thirty seconds per peer. Deletes, reactions and other chat-scoped calls are only subject to the bot-wide budget. `getUpdates` and other chat-less calls are untouched.

A streaming reply in a private chat uses Telegram's native live draft (`sendMessageDraft`) and posts the final answer as a normal message; drafts are private-chat only. Groups keep edit streaming, paced at `SECTOR_AI_STREAMING_GROUP_MIN_INTERVAL_SEC` (default 4s, 15 previews per minute) so a long answer leaves room for the group's new-message quota. When drafts are disabled or unavailable, private edits are paced at `SECTOR_AI_STREAMING_PRIVATE_MIN_INTERVAL_SEC` (default 1s). The effective interval is the larger of `SECTOR_AI_STREAMING_INTERVAL_SEC` and the chat's floor. A preview that hits flood control is skipped until Telegram's window expires; the final delivery waits and retries instead of dropping the answer on the first flood. Continuation parts and other new messages wait for a free slot. Calls that already retry network and flood-control errors keep that behavior.

## Features

### Photos

Photos are ordinary messages in the conversation. They go through the same autoreply decision and agent turn as text, so a caption can ask for an SVG, a poll or a reaction, and later messages can refer back to the photo.

- **Native** (default): the photo is attached to its message and the default model sees the pixels on that turn and later ones. The bot uses the largest Telegram rendition up to `SECTOR_AI_IMAGE_MAX_SIDE`, downloads it once, and re-sends identical bytes, so a prefix-caching server can reuse the cached prompt.
- **Describe**: with `SECTOR_AI_DEFAULT_MODEL_VISION=false` and `SECTOR_AI_VISION_MODEL` set, the vision model describes each photo the first time a reply needs it. The description replaces the photo in the user's message, labelled as coming from that model.
- **Off**: with neither, the conversation records `[photo …: image input is unavailable for this model]` so the model knows a photo was sent.

An album is collected until no new photo has arrived for `SECTOR_AI_ALBUM_WAIT` seconds, capped at 10 seconds after its first photo (or the configured wait, if longer), and answered as one turn. Albums of documents or audio files (a GIF sent as a file included) are collected the same way and answered once; a video in an album is one of its items, so its caption counts, though the bot does not otherwise handle videos. Editing an album to replace one file changes only that file, whatever else the album holds. An album is one message with all its captions: every caption is kept in history, so the model sees them all, and a mention of the bot in any caption, or any photo's reply to the bot, addresses the bot; a captionless album is judged on all its items, not only the first. A caption is never read as a command, even one starting with `/`. While an album is still being collected it combines like any message, as each item arrives: a caption that mentions the bot takes over an earlier answer not sent yet, an album takes over its sender's own earlier unanswered messages, and an edit that adds or removes a caption's mention counts at once. A photo that arrives late, before its album's answer has started, still joins it (or, once the album is being stored or decided, or was decided against, is judged as a message of its own, so its mention is answered; that answer is then the album's, and other late photos still waiting become context). Judged on its own, a late photo is still one message with its album: the reply decision reads every other item of the album still in history (its caption and earlier late photos' captions, as edited, even after a bot restart), a mention of the bot in any of them, or a direct reply to the bot (not a reply quoting the bot from another chat), addresses the bot for it whenever it was added and whoever's message took the photo over (a mention counting only while autoreply is on), but only until an answer covering the album has started, since that answer covered the mention; and a late item with nothing of its own to judge, such as a video without a caption, is judged with its album's captions. A photo that arrives after its album's answer started is kept as context without a reply, unless a `/clear` came in between: an album gets one answer, and this holds across a restart, even right after the answer's first message or once an MCP tool it runs has started. In rare cases, when an edit, the restart cap or a failed download coincides with an album being answered, an album can still get a second answer, whose model sees the album's earlier reply in history. An answer stopped before it started (by a `/clear`, a newer message, or the bot stopping) leaves the album unanswered, and a late photo is judged by the album's state when it arrived, even if the album's window expires while it waits. An edit sent before any reply counts in the album's one answer: an edit of any of its items restarts its unsent answer wherever that is held (even by a late photo answering on its own once the album was decided against: a mention the edit adds to the album's caption then addresses the bot for that late photo, and a decision made on the late photo is made again, on the album as edited; this holds even once the history cap or compaction has dropped the album's entry, whose new caption then reaches the answer through the edit's correction, though the album's other captions do not, since a late photo's answer does not keep its album's entry in history), and a late photo already waiting ahead of the restarted answer yields to it, which covers both and reads the edit, within the restart allowance (beyond it the late photo answers in its own place, as any edit beyond the cap leaves the answer it would restart). A late item kept as context never uses up the restart allowance, and owes nothing to a message that took it over (that message is judged on its own). A late video or file is kept in history even without a caption, and editing a late file's caption replaces nothing. A late item that failed to be stored never counts toward its album being answered; and when the album's first photo failed to be stored but a late item of it was, the album still gets one answer, its later photos are context. An album sent after a `/clear` is a new album, even when Telegram gives it the same group as one before it. Photos count toward the context window by size (about one token per `SECTOR_AI_IMAGE_PATCH_PX`² pixels), so compaction triggers on time. Media the bot has not answered yet is kept ahead of the ordinary image-history budget, so another member's photo does not evict a pending question while it is still in history. The hard request cap can still reduce it to a still, or detach it when even one frame does not fit. Compaction keeps `SECTOR_AI_IMAGE_HISTORY_LIMIT` earlier photos attached and turns older ones into text markers; the model's earlier replies about them remain. `SECTOR_AI_IMAGE_MAX_ATTACHED` caps attached photos per request, for servers that limit images per prompt. If the hard cap forces a pending GIF down, it keeps one still frame when the cap has room. An explicitly replied-to media message is re-inserted after compaction, subject to the same image and token limits. Tools that call a model themselves, such as `generate_svg`, see the photo marker and the conversation, not the pixels.

### Image generation

`/image a watercolor of a lighthouse at dusk` sends the description directly to an image server. In chat, the agent can use `generate_image` to write a self-contained prompt and deliver one image. Both work with a text-only chat model. `/svg`, generated stickers and incoming photos keep their existing settings.

Image generation is off by default. Choose **one** provider in `.env`. Each uses the dedicated image URL and optional bearer key. The bot never borrows chat credentials or falls back to another provider.

For a paid image server, set spending limits with the provider. The bot limits concurrent jobs but has no per-user spending quota.

**Editing is a separate opt-in.** It sends the selected photo or image file and your prompt to the configured provider. Use a server you trust with chat images. After you enable it, reply to a photo with `/edit-image a watercolor painting of this scene`, or ask in chat, “Make the cabin snowy.” The agent can select a previously uploaded, generated or edited image in the current topic. Reply to a specific version to remove ambiguity. For photos saved before this feature was installed, reply directly or resend the photo: older history cannot distinguish still photos from live-photo previews.

With SQL storage, automatic selection survives a normal restart. After a crash, 24 hours of inactivity in a topic, or a gap in the bot's access to messages, reply directly to an earlier image or send it again. Telegram keeps undelivered updates for at most 24 hours, so the bot may have missed a newer photo.

If Telegram didn't confirm delivery or the bot lost track of the latest photo or a generated version when shortening the conversation, reply to the version you want or attach it. The bot won't guess from the remaining photos.

If a channel administrator edits an image the bot posted, reply directly to select that image or an earlier one. Telegram can keep the message ID when the administrator replaces the picture.

The bot checks Telegram's current chat protection and, in groups and channels, its membership before downloading an image and again before sending it to the editor. A protected chat or image blocks editing. After the bot leaves and rejoins, send a new request. If the bot was offline and missed the rejoin, reply directly to the image or attach it again so the bot can verify access and resume tracking.

Group history selection requires privacy mode to be off. Even then, [Telegram can omit other bots' posts](https://core.telegram.org/bots/faq#what-messages-will-my-bot-get). The bot must have received or sent the original post and know about every message ID between the image and your request in this topic. If it only saw the image in a reply, or there's a gap, reply directly or attach the image. Activity in another forum topic can also cause a gap. If you change privacy mode in BotFather, remove and re-add the bot to the group before relying on automatic selection.

If Telegram delivered a large result as a document over 20 MiB, resize it and upload a smaller copy before editing it again.

#### ComfyUI on your desktop

1. Run a trusted text-to-image workflow in ComfyUI. Check that it saves the final picture (for example, with **Save Image**). Sector AI takes the first saved image and skips temporary previews.
2. Choose **File → Export (API)** and save the JSON as `workflows/default.json` relative to the directory where you launch Sector AI. The API export is a mapping of node IDs to nodes with `class_type` and `inputs`. The regular editor export has a different format.
3. In the exported file, replace the positive prompt text with `"%prompt%"`. You can keep fixed words around it, for example `"text": "Watercolor, %prompt%"`. To vary the seed each time, replace its number with `"%seed%"` **including the quotes**. You can do the same with `"%width%"` and `"%height%"`. Sector AI substitutes these whole values as integers. Leave other inputs as exported, including the checkpoint, sampler, negative prompt and any fixed dimensions.
4. Set the following values and restart the bot. Leave `SECTOR_AI_IMAGE_GENERATION_MODEL` and `SECTOR_AI_IMAGE_GENERATION_RESPONSE_FORMAT` unset.

```dotenv
SECTOR_AI_IMAGE_GENERATION_PROVIDER=comfyui
SECTOR_AI_IMAGE_GENERATION_BASE_URL=http://127.0.0.1:8188
SECTOR_AI_IMAGE_GENERATION_WORKFLOW=workflows/default.json
```

The bot reads the file once at startup. To change models or nodes, replace the export and restart. The workflow controls which models and custom nodes ComfyUI runs. Put `%prompt%` only in text inputs intended for chat participants. ComfyUI may retain job history and output files on its host.

To enable edits, export a separate working image-to-image workflow and set:

```dotenv
SECTOR_AI_IMAGE_EDIT_WORKFLOW=workflows/edit.json
SECTOR_AI_IMAGE_EDIT_STRENGTH=0.5
```

Use `"%image%"` as the entire uploaded filename input and `%prompt%` for the desired result. Optional `"%width%"` and `"%height%"` use the source dimensions after orientation correction. Use `"%strength%"` as a numeric input to expose adjustable denoising, or leave the workflow's fixed value in place. The workflow controls the output aspect ratio. The server can retain uploaded images in its input folder even after you clear the chat.

For example, an image-to-image workflow can load the image, scale it to the model's pixel budget, VAE-encode it, use the resulting latent in the sampler, then decode and save. Describe the **finished scene** for a text-to-image model used this way. Higher denoising can change the composition; a whole-image edit can affect areas you wanted to keep. Test strengths with your own model and sampler. The API exports live on disk and are sent with each request, so ComfyUI can restart with no browser window open.

**Docker:** Uncomment the read-only workflow mount under `sector-ai` in `compose.yaml`. Set the workflow path to `/app/workflows/default.json` and use a reachable URL such as `http://host.docker.internal:8188`. Inside a container `127.0.0.1` points to the container itself. A loopback-only desktop service may require a private proxy or a firewall-restricted listener. Keep unauthenticated ComfyUI off the public internet.

#### OpenAI-compatible Images API

Leave `SECTOR_AI_IMAGE_GENERATION_WORKFLOW` unset. Supply the image server's model ID:

```dotenv
SECTOR_AI_IMAGE_GENERATION_PROVIDER=openai
SECTOR_AI_IMAGE_GENERATION_BASE_URL=http://127.0.0.1:8000/v1
SECTOR_AI_IMAGE_GENERATION_MODEL=your-image-model
```

The bot posts to `/v1/images/generations` and accepts inline `data[0].b64_json`. For servers that otherwise return URLs, set `SECTOR_AI_IMAGE_GENERATION_RESPONSE_FORMAT=b64_json`. Leave it unset for models that return base64 by default and reject `response_format`. The bot never follows image URLs from a response.

Set `SECTOR_AI_IMAGE_EDIT_OPENAI_ENABLED=true` only if that model also supports multipart uploads to `/v1/images/edits`. The bot uses the same endpoint, key, model and inline result format. Edit size is left to the provider. Leave both ComfyUI workflow settings unset.

See [image delivery and timeouts](docs/agent.md#generated-images) for limits, cancellation and history.

### GIFs

Telegram delivers a GIF as a short MP4 (plus a still thumbnail); the model reads images, not video. The bot samples up to `SECTOR_AI_GIF_MAX_FRAMES` frames (8) at `SECTOR_AI_GIF_FRAME_SIDE` pixels (480) with ffmpeg and attaches them exactly like photos, so later turns and follow-ups can refer to the motion. One marker describes the whole GIF and makes the sampling explicit, e.g. `[gif, 480x270, 2s, 8 sampled frames, evenly spaced ~0.25s apart: attached; motion between frames not seen]`. The count is the number of attached samples, not the animation's original frame count; a trimmed request says how many of the samples it kept.

Sampling requires ffmpeg (`SECTOR_AI_FFMPEG_PATH`, or `ffmpeg` on `PATH`). Without it, or for a file over `SECTOR_AI_GIF_MAX_BYTES`, a failed download, an empty download or a decode timeout, the thumbnail is kept as one still and the marker says `still preview only`; `SECTOR_AI_GIF_MAX_FRAMES=0` selects still-only deliberately. Frames count individually toward the image history and request caps. A GIF document (`image/gif`) is handled the same way. Video messages are not sampled. Media downloads (photos and GIFs alike) are bounded per loader call — two minutes each — so a stalled download records the remaining media as failed (one record per message) instead of holding the conversation lock. Any other error loading a photo, GIF, file or audio file is recorded the same way, as `could not be loaded (unexpected error, reference a1b2c3)` (a file `could not be read`, audio `transcription unavailable`) with the error logged under that reference, and the message is still answered; in an album only the failed items become markers, each in its place, and the items that loaded keep what they loaded. The reply decision sees the same failure marker, and an edit whose new photo or file fails to load is applied the same way, so an answer it restarted still goes out.

### Stickers

Stickers join the conversation as cheap metadata, not as downloaded artwork. A sticker-only message goes through the same autoreply decision and agent turn as text, and its marker stays in history and compaction, for example `[sticker: 😹, set "CatPack", static, 512x512, #a1b2c3d4]`. Static, animated and video stickers are named, along with whatever emoji, set and dimensions Telegram reported; missing fields are omitted rather than invented. The trailing tag is a short hash of Telegram's unique file ID: many packs give every sticker the same emoji and size, so only the tag tells two stickers apart. A replied sticker is marked in the reply metadata with its emoji and set, and the internal record retains its file ID, so a follow-up can send or describe that exact sticker. No artwork is downloaded unless the model explicitly asks for a description.

`send_sticker` re-sends a sticker this conversation already saw, selected by its Telegram message ID. It takes no file ID from the model, refuses a sticker from another chat, and records a receipt with the source message, file ID, emoji, set and format. `generate_sticker` asks the SVG generator for one centered subject with thick outlines, flat colors, a transparent background and no text. It fits the artwork without square padding and sends a static WebP with a 512 px longest edge, under 512 KB. Rendering or encoding failures happen before any Telegram send, so nothing is delivered. A delivered sticker receipt says it is already visible and must not be repeated; an uncertain send is never retried automatically.

When the configured model can read images (native vision, or `SECTOR_AI_VISION_MODEL` in describe mode), the model can call `describe_sticker(message_id)` to inspect a sticker already seen here. Only the requested sticker is downloaded. Static stickers become a 512 px JPEG; video stickers are sampled into evenly spaced frames exactly like GIFs, using the `SECTOR_AI_GIF_*` caps and ffmpeg; animated TGS stickers are Lottie JSON, not video, so the bot uses Telegram's still preview and says the motion was not decoded. The result is a description from the vision path, not direct pixels in the main conversation. The tool is not offered when image input is off, and static/still downloads are capped at 2 MB. The sticker prompt is configurable with `SECTOR_AI_SYSTEM_PROMPTS__STICKER_VISION`.

### Documents

PDF, DOCX and text-like files (plain text, Markdown, source code, CSV/TSV, JSON) join the conversation as extracted text. The bot downloads the file, extracts its text, and stores a record beside the message; the marker describes the file and the extracted text follows the caption in the prompt:

```
[telegram {...}]
[document: report.pdf, 12 pages]
testuser: Summarize section 2.
[extracted text from report.pdf #3f9c2a7b1d4e6f80]
...extracted text...
[end of extracted text from report.pdf #3f9c2a7b1d4e6f80]
```

The fence lines carry a random tag drawn when the file is extracted, and only the closing line with the matching tag ends the text, so a file cannot close its own fence: it would have to guess the tag. As defense in depth, a line in the text that imitates one of the bot's own markers — its first visible character an opening bracket (look-alikes and invisible prefixes included) followed by a marker word such as `telegram`, `document`, `photo`, `gif`, `sticker`, `voice` or `end of extracted text` and then more text, as every real marker has (case, fullwidth letters, invisible padding and dash look-alikes included) — has that leading bracket turned into a parenthesis, so the text cannot pose as the `[telegram ...]` envelope or a media marker either. Ordinary bracketed lines (TOML tables such as `[telegram]` or `[tool.ruff]`, JSON arrays, Markdown links such as `[Document](url)`, log levels) are left exactly as they are; a line like `[Photo: Reuters]` that has a real marker's shape is the exception.

The allowlist covers `.pdf` (a real PDF reader must be able to open it), DOCX (verified as a ZIP with a `word/document.xml` body), and text-like extensions — `.txt`, `.log`, `.md`, `.csv`, `.tsv`, `.json`, code and configuration files; a recognized extension decides, and only a missing or unrecognized one falls back to the MIME type (`text/*` and a few structured types). Anything else is recorded with a `[document: archive.zip: file type not supported]` marker, so the model knows a file was sent and can say so; no download is attempted for it.

Caps: `SECTOR_AI_DOCUMENT_MAX_BYTES` (20 MB) on the download, `SECTOR_AI_DOCUMENT_MAX_PAGES` (50) on PDF pages, and `SECTOR_AI_DOCUMENT_MAX_CHARS` (20,000) on extracted characters; extraction stops at the character cap instead of materializing the whole file just to cut it, separators count against the cap, and the marker states when a file was cut short (`first 50 extracted`, or for a text file whose full length is known `[document: notes.md, 95,000 characters, first 20,000 extracted]`; a PDF or DOCX cut by the budget reports `first 20,000 characters`, since the budget counts raw characters before normalization). A PDF with no text layer is marked `no extractable text (possibly a scanned image)` — there is no OCR. A PDF's cost is not bounded by its size (a file under 1 MB can make the parser use gigabytes), so PDFs are parsed in a separate process that is killed after 30 seconds and capped at 1 GB of memory (a Job Object on Windows, `RLIMIT_AS` elsewhere, never above a lower limit the host already sets; macOS does not enforce `RLIMIT_AS`, so there only the time limits apply). The process gets a minimal environment (no bot token or API keys; interpreter variables such as `PYTHONHOME` and `LD_LIBRARY_PATH` are kept) and does not import from the working directory; a worker that cannot start is reported as `the PDF reader could not start` and logged as an error. Its answer is size-capped, at most two run at once, and a file that exceeds the limits is marked `could not be read (the PDF is too complex to read)`. A frozen/packaged build cannot launch the worker and reports PDFs as unreadable. DOCX extraction uses the standard library and parses the body as a stream — no element tree, an element ceiling against no-text element bombs (truncation, not failure, once text was read), a nesting-depth limit, every buffer trimmed to the character budget — and rejects hostile archives (an oversized or ZIP64 central directory, checked by byte size as well as entry count before `zipfile` walks it; oversized bodies; any compression other than stored or deflate, which could expand unboundedly inside one read) plus DTDs — any `DOCTYPE` or entity declaration, in any encoding — at the parser level, so entity expansion cannot allocate memory. Text files must decode as UTF-8 (a BOM may select UTF-8 or UTF-16); control bytes and other binary content are rejected rather than decoded to garbage. Every incoming document is downloaded and extracted during ingestion, even in group chats the bot stays silent in; the caps and the PDF process limits bound the per-file cost. The original bytes are not stored: extraction is one-way. Extracted text is treated as data, not instructions, in every prompt.

### Voice and audio

Voice notes (`message.voice`) and audio files (`message.audio`) are transcribed to text so they join the conversation like any other message. Transcription uses a **separate OpenAI-compatible endpoint, configured independently of the main chat LLM**: `SECTOR_AI_TRANSCRIPTION_BASE_URL`, `SECTOR_AI_TRANSCRIPTION_API_KEY` and `SECTOR_AI_TRANSCRIPTION_MODEL`. The main `SECTOR_AI_OPENAI_*` settings and model are never reused, and an empty base URL disables transcription entirely — the message is then recorded with a `[voice, 4s: transcription unavailable (…)]` marker so the bot still knows something was sent and can acknowledge it.

The bot POSTs the original bytes to `{base_url}/audio/transcriptions` (`/v1` is added when the base URL omits it) with multipart `file` and `model` fields through the OpenAI SDK, and reads the standard `{"text": …}` response. The API key is optional: an unauthenticated endpoint (a local whisper server) works, and no `Authorization` header is sent at all. Telegram voice notes are OGG/Opus and are sent as `voice.ogg`; audio files keep their own filename and MIME type. Clips longer than `SECTOR_AI_TRANSCRIPTION_MAX_DURATION` (10 minutes) or larger than `SECTOR_AI_TRANSCRIPTION_MAX_BYTES` (20 MB) are recorded without a transcript. If the endpoint answers 415 or 422 (the container was not understood) and ffmpeg is available (`SECTOR_AI_FFMPEG_PATH`, shared with the GIF sampler), the audio is re-encoded as WAV once and tried again — any other 4xx, auth failures included, is final; ffmpeg is never required. The SDK's own retries are disabled (`max_retries=0`) and replaced by ours: one retry on network errors, 429 (honoring a `Retry-After` of up to 30 seconds) and 5xx. The whole transcription is bounded by roughly twice `SECTOR_AI_TRANSCRIPTION_TIMEOUT`, so a slow endpoint cannot stall the conversation. Transcript text is logged like any other message content (the success line and the ingestion journal carry the words, as logged prompts do); the API key never appears in logs (the endpoint URL itself can appear in the HTTP client's request lines, as it does for the main LLM), and errors never name the endpoint or key. The transcription happens inside the message's turn, which is registered on arrival, so a text sent right after a voice note cannot overtake it. Voice notes also take part in the engagement decision: a voice-only message is answered when autoreply decides it should be, and the decision sees the transcript. (Whether a new message combines with an unanswered one is checked before ingestion, without the model: only whether it replies to or mentions the bot, and who sent it.)

### Voice replies

Outbound speech is the reverse direction and uses its **own** OpenAI-compatible text-to-speech endpoint, configured with `SECTOR_AI_SPEECH_*`. It is independent of the main chat LLM and of transcription: `SECTOR_AI_OPENAI_*` and `SECTOR_AI_TRANSCRIPTION_*` are never reused. An empty `SECTOR_AI_SPEECH_BASE_URL` disables speech: the `send_voice` tool is not offered to the model, and `/speak` answers with a configuration hint.

The bot POSTs JSON to `{base_url}/audio/speech` (`/v1` is added when missing) with `model`, `input`, `voice` and `response_format`. `instructions` is included only when `SECTOR_AI_SPEECH_INSTRUCTIONS` is set, so other compatible servers do not receive an unknown field they may reject. The API key is optional: with no key, no `Authorization` header is sent, so an unauthenticated local server (for example Kokoro or another OpenAI-compatible TTS server) works. Responses are capped at 20 MB. The first bytes are checked for a real container (Ogg, MP3, M4A, WAV, FLAC or WebM); a generic content type with no recognizable container is rejected rather than sent as the configured format.

`opus` (OGG/Opus, Telegram's native voice-note format), `mp3` and `m4a` are sent directly with `sendVoice`. WebM and other response formats are converted to OGG/Opus with ffmpeg when it is available (`SECTOR_AI_FFMPEG_PATH`, shared with the GIF sampler). If ffmpeg is missing or conversion fails, the bytes are delivered as an audio file rather than losing the reply; headerless PCM is wrapped in a playable WAV container first. The model can call `send_voice` when speech is enabled, and `/speak <text>` does the same without a model call, even when agent tools are disabled or autoreply is off. A delivery receipt records the message ID, model, voice, format, duration when Telegram reports one, and the spoken text; it says the audio was delivered, so the model must not duplicate it as text. The tool is only exposed when the endpoint is configured, and a media send whose reply target was deleted is retried without the reply.

| Variable | Default | Purpose |
| --- | --- | --- |
| `SECTOR_AI_SPEECH_BASE_URL` | *empty* | OpenAI-compatible text-to-speech endpoint, independent of the main LLM and transcription (`/v1` optional). Empty disables speech. |
| `SECTOR_AI_SPEECH_API_KEY` | *empty* | Key for the speech endpoint. Empty sends no `Authorization` header, for an unauthenticated local server. |
| `SECTOR_AI_SPEECH_MODEL` | *empty* | TTS model sent with each request, e.g. `tts-1`, `gpt-4o-mini-tts` or `kokoro`. Required when the base URL is set. |
| `SECTOR_AI_SPEECH_VOICE` | `alloy` | Provider-specific voice name, e.g. `alloy`, `nova` or `af_heart`. |
| `SECTOR_AI_SPEECH_FORMAT` | `opus` | Requested response format: `opus`, `mp3`, `aac`, `flac`, `wav` or `pcm`. |
| `SECTOR_AI_SPEECH_TIMEOUT` | `60.0` | Whole-request budget in seconds, retries included. |
| `SECTOR_AI_SPEECH_MAX_CHARS` | `2000` | Longest text one request may speak (max 4096). |
| `SECTOR_AI_SPEECH_INSTRUCTIONS` | *empty* | Optional style instructions for models that support them; omitted entirely when empty. |

One bounded retry follows a network error, a 429 (honoring a `Retry-After` of up to 30 seconds) and a 5xx; other 4xx answers are final. The whole request, including the retry wait, is bounded by `SECTOR_AI_SPEECH_TIMEOUT`; the `send_voice` tool's own timeout includes room for synthesis, conversion and upload. Errors never name the endpoint or key, although the HTTP client may log request URLs at INFO as it does for transcription.

### Agent and tool-aware history

#### Optional SQL persistence

Leave `SECTOR_AI_DATABASE_URL` empty for in-memory operation. To keep retained chat
state across restarts, set it in `.env` (or the environment) to `sqlite:///sector-ai.db`
for a local file, or `postgresql://user:password@host/database` for PostgreSQL.
Create the PostgreSQL database first. Run **`sector-ai-migrate`** before starting
the bot and again when upgrading it. The installed command runs the packaged
Alembic migrations using the same URL. Changing the URL selects a database; it
does not transfer data. Of libpq-style URL options, only `sslmode` is translated
for the asyncpg driver.

With Docker Compose, use `sqlite:////var/lib/sector-ai/sector-ai.db`. The compose
file's one-shot `migrate` service runs `sector-ai-migrate --if-configured` before
the bot starts, so `docker compose up -d` (or `docker compose pull && docker
compose up -d` to upgrade) migrates first; with no database URL it does nothing.
The named volume keeps the SQLite file across container replacements. A
configured database must be reachable and migrated; the bot does not silently
switch to memory.

The next turn sees retained messages, media, summaries, and chat/topic settings.
Edits, reactions, poll results, and still-valid reply buttons can be the first
update after restart. Existing compaction, `/clear`, media caps, and button
expiry still apply. The bot does not replay interrupted actions, resume draft
streams, or recover album items not yet ingested. A `/characterize` or `/compact`
that changed nothing (stopped, failed or refused), or a button click still
waiting behind another answer, runs if Telegram delivers it again after a
restart; one that took effect is not repeated. A tool call that was running
during a crash is reported to the model as uncertain, never retried. `/usage`
and live model overrides remain process-local.

Operating notes:

- **One process per bot token.** A newly started process takes over the
  database, and an older one still running stops at its next write instead of
  overwriting newer state (its log says another process took over). If two
  supervised deployments share a database, each restart takes over again, so
  they keep stopping each other; that log message means one must be removed.
- **Failures stop the bot.** If a database write fails, the bot stops rather
  than keep answering with state it could not save, exits with a non-zero
  status, and reloads the last committed state when it starts again. Whether a
  write failed or another process took over, the update that finds out gets no
  further Telegram call (no error notice, reply or button answer; a button it
  already answered stays answered), and every later save or load is refused. A
  reply another update was already about to send may still go out. A policy
  that restarts on failure brings it back: Compose's `unless-stopped`, Docker's
  `on-failure`, or systemd's `Restart=on-failure` or `always`.
- **What the database holds.** Everything the bot retains for a conversation:
  message text and edit corrections, extracted document text and voice
  transcripts, generated SVG/HTML/code source on recent entries, sender names,
  usernames and IDs, chat and topic titles, summaries, polls (including quiz
  answers), reply-button prompts, saved personal and group skills (description
  and instruction body, revision and editor IDs), pending skill approval drafts
  in a separate `sector_skill_drafts` table, and photos that are still
  attached (base64 JPEG). Unapproved skill draft descriptions and bodies are
  stripped from the retained tool-call record before saving (only action and
  name remain); the pending draft table is the only place they are kept until
  confirmation, cancellation, expiry or `/clear`. Uploaded `SKILL.md` file
  bytes are decoded, parsed and discarded; only the parsed draft definition is
  kept in `sector_skill_drafts` until confirmation. Compaction replaces older messages with a summary, deleting their
  photos, and among the messages it keeps detaches all but
  `SECTOR_AI_IMAGE_HISTORY_LIMIT` earlier photos (a kept newest photo message or
  media still awaiting an answer stays attached). Treat the database and its
  backups accordingly.
- **Erasing a chat.** `/clear` removes a topic's history, summary, polls and
  buttons and returns it to the default system prompt. It keeps settings such as
  autoreply, SHA-256 hashes of edited messages' text (enough to confirm a
  guessed short message), and the chat's record of which reaction the bot set on
  up to 512 messages (message ID and emoji, needed to remove one later) and saved skills; pending skill approval cards are
  discarded, and nothing is removed when the bot leaves a chat. To
  erase everything stored for a chat, run `sector-ai-erase-chat CHAT_ID` with the
  same database URL (`--bot-id` limits it to one bot). With Docker Compose:
  `docker compose run --rm --no-deps --entrypoint sector-ai-erase-chat sector-ai
  -1001234567890`. It removes that chat's own records, including that group's
  shared skills or, for a private chat ID, that user's personal skills; other
  chats' history, such as a group's forward of a channel post or a user's join
  event in another group, belongs to those chats and stays. A bot running on that database stops
  at its next write, since its memory still holds the chat, and reloads without
  it when restarted. A bot that starts while it runs waits for it to finish.
- **Backups.** For SQLite, use `sqlite3 sector-ai.db ".backup backup.db"` (or
  stop the bot) rather than copying a file that is being written. For PostgreSQL,
  use `pg_dump`.
- **Memory and throughput.** Persistence restores state after a restart; it does
  not unload idle chats, and each loaded topic also keeps an encoded copy used to
  detect changes, so memory use is higher than without it. Writes and topic
  loads for one bot run one at a time.
- **Known limits.** Handlers are cancelled only when the bot is stopping: a
  message cancelled mid-way (during a photo download, say) promises no reply
  across the stop, and Telegram's redelivery after the restart is judged again.

For schema changes in a checkout, update `src/sector_ai/storage/schema.py`,
generate and review an `alembic revision --autogenerate -m "..."` against a
migrated development database, and exercise the revision on both backends.
`tests/test_persistence.py::test_schema_module_matches_migrations` fails if the
two disagree. See [update ordering and persistence internals](docs/agent.md#update-ordering-and-persistence-internals) before
changing how handlers, edits, or `/clear` interact with storage.

Ask naturally for a drawing, page, poll, quiz, reaction, sticker, a description of a sticker, a generated file, a spoken reply, or a different set of reply buttons; a tool-capable model can choose the appropriate capability itself. `send_file` delivers generated CSV, TSV, JSON, Markdown or plain-text files as documents: the model provides the complete file content, the filename must use an allowed extension, JSON is validated before sending, and the delivery receipt tells the model the file is already visible so it does not repeat the contents. `send_sticker` re-sends a sticker already seen in the conversation, `generate_sticker` creates a static sticker through the SVG pipeline, `describe_sticker` describes one on demand, and `offer_actions` chooses the reply buttons described below. `send_voice` speaks text through the separate speech endpoint and delivers it as a voice note (or an audio file when conversion is unavailable); the receipt says the audio is delivered, so the model does not repeat the words. There is no outbound PDF: PDFs need a layout engine, and `generate_html` already produces a printable page. `/svg`, `/html`, `/poll`, `/quiz`, `/topic`, and `/speak` explicitly select the generation capabilities or speak directly, `/stoppoll` closes a poll directly, and all of them work even with autoreply disabled or a model that cannot call tools.

Generated content and reaction receipts enter the conversation history: exact poll questions/options (including quiz answer keys), reaction emoji and target, and delivery outcomes. Delivered SVG, HTML, and `/code` artifacts also keep their full source verbatim on the recent history entry. Ordinary prompts use a bounded excerpt; reply directly to a delivered artifact to use its full source when it fits the model's context. History is isolated by chat and forum topic. Once the entry is compacted away or cleared, its full source is no longer available. Long replies, including continuation chunks, stay in the originating forum topic.

The model also receives current UTC time, observed chat/topic labels, message timestamps and sender identities, and explicit reply targets with short excerpts. Assistant messages are shown without their own internal `[telegram ...]` envelope, and any leading envelope is stripped before delivery, including during streaming. Joins/leaves, pins, chat-title changes, and forum-topic changes enter history as observed events without triggering replies on their own. The tool-free autoreply decision uses bounded recent history and the existing summary instead of judging only the latest text. It budgets the raw incoming text/caption before optional metadata, so an oversized sender label or reply excerpt cannot hide the actual question.

Message edits update retained text and record a correction without rerunning commands or tools. Final totals for bot-created polls return to the chat/topic where the poll was posted: the first closed snapshot for a poll is kept and later closed updates for the same poll are ignored, and a poll whose close time has passed can no longer be closed with `/stoppoll`. The bot can set one standard reaction on the current or a past message, and remove its own reaction again. In chats where it is an administrator, it also records user reaction changes — including removals, custom emoji and paid reactions — as silent context events; anonymous reaction counts are recorded as evolving aggregate totals. Telegram never reports reactions set by bots. Reaction observation can be disabled globally; Telegram still decides delivery per chat. Reaction events are kept only when the target message can be routed to the conversation that saw it, using the bounded route map or retained message history. Bot membership and permission changes are shared chat-wide context, never authorization to use additional tools. These events stay silent until a later conversation turn uses them.

Tool calls, iterations, execution time, and output size are bounded. An uncertain side effect stops further tool execution for that turn; Telegram polls and artifacts are not blindly resent. Reactions and their removal are retried once on a network failure because repeating either is idempotent. If a run is interrupted, delivery uncertainty is attached only to the tool call that was executing, and unstarted calls are marked not executed. Set `SECTOR_AI_AGENT_TOOLS_ENABLED=false` to retain plain chat and explicit commands, or list individual tool names in `SECTOR_AI_DISABLED_TOOLS` to remove only those from the model.

A tool-capable model can also read the bot's own source code with `inspect_source` (list, search and read the installed `sector_ai` package), to check what the bot can actually do or to find a bug and propose a fix in its reply. The tool is strictly read-only and confined to the package's source files: it cannot change or run anything, and `.env`, credentials, databases, logs, chat data and `.git` are out of reach. It is on by default wherever the model has at least 8192 tokens of room for input; set `SECTOR_AI_DISABLED_TOOLS=inspect_source` to turn it off. See [source inspection](docs/agent.md#source-inspection).

Prompt assembly keeps static instructions and retained history before the changing UTC/chat snapshot, so a new message does not invalidate the reusable prefix. Recognized OpenAI and OpenRouter endpoints receive request-local cache affinity; self-hosted compatible servers keep their own prefix cache and are never sent vendor-only fields. `/usage` reports token and cache counters by workload. See [prompt caching](docs/agent.md#prompt-caching-and-usage).

MCP is opt-in through a separate JSON file, with explicit tool allowlists and optional chat restrictions. See [agent configuration and behavior](docs/agent.md) and [`mcp.example.json`](mcp.example.json).

This project uses the `python-telegram-bot` library, with various command handlers and message handlers to manage different interactions. At startup the bot also registers its command menu with Telegram: everyone sees the public commands, and each numeric ID in `SECTOR_AI_ADMIN_USER_IDS` sees the admin commands in their private chat once Telegram knows that chat. The same pass sets the bot's description and short description, and resets the menu button to the command list. A username-only admin, or an admin who has not started the bot yet, gets the admin menu after their first private `/start` or `/help`, because the bot learns their numeric ID from that update. A failed profile update is logged without stopping polling; the next restart retries it, and a failed admin menu is repaired on that admin's next private `/start` or `/help`.

### Reply buttons

Agent text replies carry no buttons unless the model asks for them. A tool-capable model calls `offer_actions` before or alongside its reply to stage one to four buttons, each with a label chosen for the conversation and a prompt saying what pressing it should ask for; a button whose action is `delete` removes the reply instead and is always labelled **Delete**. Rows are balanced by default to fit the labels' approximate width, and a button may set `row` (1–4) to choose its line; buttons without a row follow the named rows. A delete button sits on its own last row unless the model groups it. The tool never sends a message itself, and `SECTOR_AI_REPLY_BUTTONS=false` removes the tool and all buttons. Button labels are capped at 30 characters and prompts at 500; prompts are single-line, and URL buttons are not supported.

Callback data is a random token plus an action index, never a chat or prompt. The registry expires entries after `SECTOR_AI_INTERACTION_TTL_SEC` (default one day, capped at two days because Telegram turns older callback messages into inaccessible placeholders). At `SECTOR_AI_INTERACTION_MAX` (default 512), it evicts spent keyboards before live ones, oldest first in each group. A click is answered before any slow work, checked against the stored chat, topic and message, generation-checked against `/clear`, and deduplicated while it runs. Presses are rate-limited per user and chat by `SECTOR_AI_INTERACTION_COOLDOWN_SEC` (default 2 seconds). A follow-up button runs a real agent turn with tools and streaming, doing what that button's prompt asks. The clicked row is removed before the turn runs, so a button cannot start an endless chain. The press is recorded as an observed, untrusted event, while its instruction lives only in that turn's system prompt. **Delete** is limited to the person who asked, removes every part of a split reply, and records the deletion as an observed event. The row is attached only after streaming ends, on the last delivered part; a turn that sends no text attaches nothing.

### Skills

A skill is a named, reusable procedure: a one-line description of what it does and when to use it, plus a plain-text body of instructions. Skills guide the agent with the tools already available in the chat; they are not executable code and cannot add tools, bypass `SECTOR_AI_DISABLED_TOOLS`, change MCP allowlists or grant permissions. They are stored in SQL and outlive `/clear`; without `SECTOR_AI_DATABASE_URL` the commands explain that persistence is unavailable and the model is offered no skill tools. Set `SECTOR_AI_SKILLS_ENABLED=false` to turn the whole feature off: `/skill`, `SKILL.md` uploads and approval-card clicks reply that skills are disabled, the command is omitted from `/help` and the Telegram menus, and the model receives no skill tools, catalog or guidance; saved skills and unexpired pending drafts stay in the database and return when it is enabled again (pending drafts still expire normally). Previously stored skill activations and loaded skill results are omitted from model prompts and compaction while it is off, without changing stored history.

- **Personal skills** belong to one user and work only in their private chat with the bot. Every skill access path requires an integer sender ID equal to the private chat ID; a private-scoped update with another sender is refused. Business, guest and channel direct-message topic updates (including the supergroup representing a channel's direct-message inbox) are rejected before any handler binds or ingests them, since Telegram treats those namespaces separately even when a chat ID matches.
- **Group skills** belong to one group chat and are shared by all its members and forum topics. Group admins and configured bot admins can create, edit and delete them; any member can list and use them. Group admin status is checked with Telegram (`getChatMember`), briefly cached for tool availability and checked live again when a draft is confirmed; an API failure counts as not authorized. Telegram may require the bot to be a group administrator to verify other admins; where it cannot, configured bot admins can still manage skills.
- **Commands:** `/skill` lists the scope's skills, `/skill show <name>` shows one, and `/skill <name> [request]` runs an ordinary agent turn with that skill's instructions loaded as lower-trust context. The activation is appended to the same user-message entry as the request, so history trimming can never keep the skill while dropping what it was asked to do. `/skill new <name> | <description>` and `/skill edit <name> | <description>` take the instructions from the following lines, and `/skill delete <name>` removes a skill; all three post an approval card and change no active skill until an authorized manager confirms it. Names are lowercase slugs (1–48 characters, single hyphens) and a few command words are reserved. Descriptions and bodies reject invisible formatting controls (including direction marks, zero-width characters, tag characters, line separators and other default-ignorable code points except the emoji presentation selector) so a confirmation preview cannot hide text.
- **SKILL.md import:** uploading a single document named `SKILL.md` (case-insensitive) in a private chat or group proposes a create or update for a manager to confirm (when asked to create a `SKILL.md` file, the model is instructed to use the same format and limits); no command or caption is required, and captions are ignored and not retained. It uses the Agent Skills YAML frontmatter format: required `name` and `description`, plus optional `license`, `compatibility`, `metadata` and `allowed-tools` fields. Only `name` and `description` are used (validated with the same rules and limits as `/skill`, and the body is the Markdown after the frontmatter); optional and unknown frontmatter fields are ignored and listed on the approval card, and none—including `allowed-tools`—are stored or applied. The file must be strict UTF-8 (optional BOM) and at most 64 KB (checked against the declared/server size and enforced while streaming the download); album uploads are refused. If a skill with that name already exists, the card proposes an update against its current revision/incarnation; otherwise it proposes a create within the per-scope limit. Pending imports live only in `sector_skill_drafts` until confirmed, and the raw file bytes are discarded rather than stored.
- **Model use:** one immutable snapshot of the scope's skills is pinned for the whole turn. The model receives only a compact catalog of names, descriptions and revisions; the read-only `use_skill(name)` tool loads the body from that same snapshot when a description is relevant, and the full body enters history as a tool result. Loading a skill applies it to that task, not permanently. A skill body is always framed as user-authored guidance and never as a system instruction. If `use_skill` is disabled, the catalog does not instruct the model to call it. The catalog is budgeted deterministically from residual input room after the mandatory conversation prompt, base tool schemas and the optional skill-tool schemas: at most 1024 estimated tokens and at most 25% of that residual. When the full catalog does not fit, descriptions are truncated to the longest length that fits; if even names-only does not fit, both skill tools and the catalog are omitted for the turn so ordinary chat keeps room. This is enforced against the smaller of the normal 90% prompt line and the output-cap-adjusted input budget. Before the model request, a final fit check drops the optional skill tools and catalog and rebuilds the prompt with the remaining tools if restored reply media, image descriptions, or other final prompt work would otherwise push a skills-enabled request over; if the rebuilt prompt still exceeds the budget, it retries safe history trimming in both tool-enabled and plain-chat paths before refusing, so an ordinary request that fits after trimming still succeeds. The same budgeted string feeds requests, counting and compaction. Prompt counting and compaction use the same guidance and catalog; a standalone `/tokens` after a turn rebuilds the current catalog for the scope, since no turn snapshot is pinned. Standalone counting still derives skill-tool availability from the last agent turn's schemas and budgets against the whole usable input limit rather than residual room, so creating the first skill after a turn without them (or deleting the last skill), or truncating dense descriptions, can make that count differ from the next request until the next turn runs.
- **Model-authored changes:** for an authorized manager the model can call `propose_skill_change` for create, update or delete; when the request explicitly asks to create, update or delete a skill, that turn's tool schema includes the active name rules, description/body limits and per-scope cap. When a request asks for a `SKILL.md` file while skills are enabled, a turn-scoped note states the Agent Skills frontmatter format and those limits too. Command changes use the same approval-card and confirmation path. That tool does not activate or change a skill: it stores a pending draft separately (in `sector_skill_drafts`, never in active `sector_skills`) and posts an approval card showing the exact scope, action and content, with Save/Delete and Discard/Cancel buttons. Update and delete drafts are based on the target's revision and immutable incarnation ID from the model's turn snapshot; creation or a change after that snapshot is refused before a card is made. Only a manager's click writes. Each click takes a place in the conversation's arrival order before any slow work; an earlier Cancel or Confirm always wins over a later one. The authoritative token claim, live authorization and expiry recheck, compare-and-set write (same incarnation and revision) and event recording all run under that place and the conversation lock, so a `/clear` after the click waits for it while a `/clear` before the click invalidates the card. A stale draft cannot overwrite or delete a newer edit or a recreated skill with a new incarnation. Pending drafts survive a server restart and remain confirmable by their card; they expire after `SECTOR_AI_SKILL_PROPOSAL_TTL_SEC`, are discarded on `/clear`, are evicted at the cap (preferring the same conversation's oldest drafts before falling back to other conversations), and are removed when confirmed or cancelled. The draft claim/deletion and the compare-and-set active-skill change commit in one transaction, so a database failure leaves the draft intact. Only a confirmation writes to `sector_skills`. A card is recorded only after Telegram confirms its message ID, so an uncertain delivery cannot be confirmed by another message.
- **Draft privacy:** a pending draft's description and body live only in the dedicated pending-draft table (never in active `sector_skills` or the catalog) and never enter retained history, `sector_messages`, prompt logs or application logs before confirmation. A proposal-bearing assistant response keeps only allowlisted tool-call blocks with the validated action and skill name: canonical `tool_calls` and v1 structured `tool_call`/`tool_call_chunk` blocks are rebuilt from permitted fields only, while visible prose, text blocks, reasoning/thinking blocks, other content blocks, provider `additional_kwargs` (except the bot's own `telegram` envelope) and the entire `response_metadata` are dropped. Companion tool calls in a proposal-bearing response are suppressed rather than executed or retained, so their arguments cannot repeat the draft or stage draft-derived buttons. Interrupted or unsupported-tool streams (including agent-deadline cancellation and timeout) replace partial draft prose with a fixed omitted notice before saving, every delivered part (including multipart and partial messages) is registered for reply exclusion durably, and a proposal-bearing response never supplies follow-up buttons or their stored reply excerpt. A proposal indication that survives only as an invalid structured block still suppresses companion tool calls and cannot execute or retain them. The `Agent Result` log replaces the response text with a placeholder whenever a `propose_skill_change` call is present. Schema-validation receipts for a proposal are value-free, and unexpected proposal-tool failures return a fixed receipt and log only the exception type, so malformed arguments or draft content cannot leak through an error either. Replying to, pinning, reacting to or editing an approval card, a `/skill new`/`/skill edit` command draft, an uploaded `SKILL.md` document, or a proposal-bearing assistant message does not copy its text (including external replies quoting an uploaded `SKILL.md` without usable source IDs): these messages are recognized structurally or by a chat-wide durable list of message IDs (IDs only, never evicted), and a draft-command edit event records only that its text was omitted. Structurally recognized draft commands, uploaded `SKILL.md` documents and draft album captions register their message IDs before ingestion awaits media and as soon as an album item is accepted after binding (so edits, quotes and late-item joins during collection stay excluded); structurally recognized edits register immediately after binding, before reset or conversation-lock waits; approval-card IDs are also registered when posted and before their card is edited. Proposal-bearing assistant messages are rebuilt from explicit safe fields only, so provider top-level extras such as reasoning fields, arbitrary usage-metadata fields and model-supplied tool-call IDs cannot retain draft text; proposal call IDs are generated internally and matched across retained calls, structured blocks (reconstructed only from sanitized canonical proposal calls, never from provider blocks) and receipts, while only the validated `output_version="v1"` discriminator needed for Ollama v1 history is kept. Legacy OpenAI `function_call` payloads (both `additional_kwargs` and raw/normalized list content blocks, including nested object/dictionary `function.name` shapes) are recognized as proposal-bearing even when not executable. Provider stream parsing/validation/response-shape errors (including OpenAI `tool_use_failed`, explicit failure codes (`tool_call_failed`, `function_call_failed`, `invalid_function_call`, `malformed_function_call`, `function_call_error`) and human-readable "malformed function call"/"function call failed"/invalid tool-argument JSON wording, "failed to call a function" or explicit `propose_skill_change` failures in attributes, exception arguments or chained causes/contexts, parser exception classes wrapped inside generic errors, non-dict mapping error bodies, bodies structurally carrying `failed_generation` or `reason` at any inspected depth including serialized upstream payloads, and streamed Ollama tool-parsing errors; inspection uses shared cumulative traversal/character budgets, bounds byte decoding, and treats exhaustion conservatively) discard the original exception text and traceback, and conservatively exclude any partial prose from history, logs and replies (registering delivered message IDs as drafts), while ordinary transport failures keep their existing behavior. Payload-bearing Pydantic serializer warnings are narrowly suppressed with a ref-counted shared filter around overlapping model streams and in logging setup so malformed tool arguments never reach stderr or disturb other warning policies. Proposal classification is checked on every streamed chunk and every intermediate aggregate as well as the final aggregate; incomplete proposal-name prefixes are provisional evidence until the stream completes, and provisional matches are reconciled against the completed response only when every final call name positively resolves to a registered tool identity (never merely because a name is a substring of one); malformed tool-call finish reasons (including stop/raw finish keys and enum values, not only `malformed_function_call`) are treated like malformed tool-call data in both agent and plain-chat paths (repeated or fragmented streamed tool-name deltas cannot evade it, including boundary-independent concatenations and repeated fragments whose multiplicity matters); unindexed legacy `function_call`, modern `tool_call_chunk` blocks and raw `additional_kwargs["tool_calls"]` whose name fragments concatenate to a proposal tool (grouped by stable call ID, then conservatively across ambiguous fragments) are classified conservatively while explicitly registered MCP tool names containing the proposal substring (including fragmented/prefix/suffix streams that resolve to those registered identities) are not misclassified as proposals unless independent proposal evidence is present. Proposal uncertainty is classified before unsupported-tools fallback while ordinary unsupported-tools wording is not treated as a parser marker; unsupported-tools inspection also applies a shared cumulative item/character/argument budget, and the plain-chat fallback path uses the same sanitization, result-log suppression and markup guard. Edits queued while ingestion is still running replace the edited draft text or caption with the omission marker while preserving sibling album captions; restoring replied-to media from Telegram, assistant tool-response reply metadata and autoreply engagement decisions never reimport a draft caption or command; and previously staged reply buttons are never attached to a proposal-bearing response. The Telegram library's DEBUG loggers are kept at INFO or above even when `SECTOR_AI_LOG_LEVEL=DEBUG`, because they log full Bot API payloads and incoming updates (including approval cards and replies quoting them). Callback data is only an opaque random token mapped to server-side pending state; model text or model-generated reply buttons cannot create a confirmation or press it. Tracked draft IDs are matched per chat, so an external reply quoting an ordinary message with the same numeric ID in another chat keeps its quote. When a skill is actually loaded, its instructions are conversation context and, like other tool output, may appear in prompt logs when `SECTOR_AI_LOG_PROMPTS=true`; skills are visible to everyone in the chat and are not a place for secrets.

`/clear` resets conversation history and any pending draft cards (including persisted drafts for that chat/topic), but keeps saved skills. `sector-ai-erase-chat` removes a chat's group skills and pending drafts; for a private chat ID it removes that user's personal skills and pending drafts. Skill mutation audit logs contain scope, name and revision, not the body; loaded skill bodies can still appear in prompt logs like other context. Unauthorized admin-command attempts log only the command token, update ID, chat ID and actor ID, never the Telegram update or a replied-to approval card.

Below is a summary of each command:

### Start (`/start`)
- **Description**: Shows the command reference. In a private chat it includes the admin commands when the sender is an admin.
- **Usage**: `/start`

### Help (`/help`)
- **Description**: Shows the same command reference as `/start`, with the same private-chat admin section. Like `/start`, it is answered in its place in line: after a `/clear` sent before it.
- **Usage**: `/help`

### Generate Response (`/chat`)
- **Description**: Initiates or continues a chat interaction with the user, using AI to generate responses based on the context of the conversation.
- **Usage**: `/chat [text]` (where `[text]` is the user's input)

### Skills (`/skill`)
- **Description**: Lists, shows, creates, edits, deletes or applies skills saved for this chat. Personal skills work only in a private chat; group skills are shared across the group's topics. Group admins and configured bot admins manage group skills; members can list and use them. Command changes, uploaded `SKILL.md` documents and model-proposed changes appear as approval cards and are saved only when an authorized manager confirms them. Uploading a single `SKILL.md` document (Agent Skills YAML frontmatter with `name` and `description` followed by Markdown instructions) proposes creating or updating that skill without a command or caption.
- **Usage**: `/skill` or `/skill list`; `/skill <name> [request]` (or `/skill use <name> [request]`); `/skill show <name>`; `/skill new <name> | <description>` then a newline and instructions; `/skill edit <name> | <description>` then a newline and new instructions; `/skill delete <name>`; `/skill help`; or upload a single `SKILL.md` file

### Summarize Chat Messages (`/summarize`)
- **Description**: Provides a summary of the current chat messages in context, potentially generated by the AI to quickly grasp the conversation’s essence.
- **Usage**: `/summarize`

### Generate Emojis Based on Prompt (`/emoji`)
- **Description**: Creates emojis based on user input, or from the recent conversation when no prompt is given. Recent history is bounded to the context window, oldest messages dropped first.
- **Usage**: `/emoji [prompt]` (where `[prompt]` is a description of what kind of emoji you want; leave it out to summarize the current conversation)

### Generate a Poll Based on Question or Prompt (`/poll`)
- **Description**: Creates a poll with multiple options based on user input, useful for gathering feedback. The model decides the poll shape from the prompt; use `/quiz` to force quiz mode with a marked answer key.
- **Usage**: `/poll [question]` (where `[question]` is the description of the poll)

### Create a Quiz (`/quiz`)
- **Description**: Creates a quiz-mode poll: the model marks the correct option(s), and voters see whether they were right. It can also include an explanation, a description, shuffled options, multiple correct answers, and an open period or close date when the prompt asks for them.
- **Usage**: `/quiz <question>` (where `<question>` describes the quiz)

### Generate a Poll with Chat Related Topics (`/topic`)
- **Description**: Creates a poll where users can vote on topics discussed recently in the chat context.
- **Usage**: `/topic`

### Close a Poll (`/stoppoll`)
- **Description**: Closes the newest open poll the bot posted in this chat or forum topic, or a specific poll message by ID. The final totals are recorded in the conversation.
- **Usage**: `/stoppoll [message_id]`

### Return "True" or "False" Based on Prompt (`/decide`)
- **Description**: Uses AI to decide between two possible outcomes based on user input.
- **Usage**: `/decide [prompt]` (where `[prompt]` is the question you want decided by the bot)

### Generate a Code Block Based on Specification (`/code`)
- **Description**: Generates a code snippet. Short snippets are sent inline. Longer code is sent as a file without the enclosing Markdown fence, using a safe model-suggested name and source extension. If there is no usable name, the bot infers one from the language tag (for example, `Code.py`), or falls back to `Code.txt`.
- **Usage**: `/code [specification]` (where `[specification]` describes what kind of code to generate, e.g., Python function)

### Generate Fake Website Based on Specification (`/html`)
- **Description**: Renders a mock HTML website based on given specifications or details from the user.
- **Usage**: `/html [specification]` (where `[specification]` includes layout and content requirements)
- **Note**: The page is sent with a safe model-suggested `.html` filename (or `Website.html` as a fallback). It may contain scripts or forms requested by any chat member. Open it like any other attachment from the chat.

### Generate Horrible SVG Image Based on Description (`/svg`)
- **Description**: Creates an SVG graphic according to detailed descriptions provided by users, often with humorous or nonsensical results.
- **Usage**: `/svg [description]` (where `[description]` can be anything from a simple shape to a complex scene)
- **Output**: The PNG is fitted to the painted artwork, including artwork outside the declared canvas unless it was explicitly clipped. The longest edge is twice the configured base size; the proportions stay intact. If the PNG doesn't fit Telegram's photo limits, it's sent as a PNG document instead.

### Generate an Image (`/image`)
- **Usage**: `/image <description>`
- **Output**: One photo, or a PNG document if it exceeds Telegram's photo limits. Requires [image generation](#image-generation). Works with autoreply and agent tools switched off.
- **Channels**: Post `/image` or `/edit-image` directly in a channel where the bot can post. Forwarded commands, including automatic copies in a linked discussion group, are ignored.

### Edit an Image (`/edit-image`)
- **Usage**: `/edit-image <description>` or `/edit-image --strength 0.75 <description>` with an adjustable ComfyUI workflow. Telegram's command menu uses `/edit_image` because Telegram disallows hyphens in menu names. Both spellings work when the bot receives the text. In groups with privacy mode, reply directly to the image with `/edit_image@YourBot <description>` so the bot can identify the source.
- **Source**: Reply to a photo or a still PNG, JPEG or WebP document, or send the command immediately after one image. For a specific album member, reply to that member. A rendered `/svg` image works too; editing it produces a new PNG. Send a natural-language caption with an attachment to use the agent instead.
- **Output**: A new image in the same chat. The direct command works with agent tools off. See [image generation](#image-generation) to enable editing.

### Speak a Reply as a Voice Note (`/speak`)
- **Description**: Synthesizes the given text through the separate speech endpoint and sends it as a Telegram voice note. Works without a model call, even when agent tools are disabled or autoreply is off. If ffmpeg is unavailable for a non-native format, the audio is sent as an audio file instead. Requires `SECTOR_AI_SPEECH_BASE_URL` and `SECTOR_AI_SPEECH_MODEL`.
- **Usage**: `/speak <text>` (where `<text>` is what the voice note should say)

### Get the Current Context Size (`/tokens`) (Admin Only)
- **Description**: Counts the system prompt and current chat history with the model server's tokenizer when available, so messages that have not been processed yet are included. On an OpenAI-compatible server it first uses OpenAI's free `/responses/input_tokens` endpoint, which counts the Responses API input and can differ slightly from a Chat Completions request. If that endpoint is missing, it falls back to a one-token probe for the exact chat count; on a paid endpoint that probe sends the whole prompt as a normal request. A prompt estimated over the full context window is counted locally instead of sending a counting probe. The result is cached until the context or model changes. If the server reports no count, the reply is marked as an estimate. When the server also reports its context window, the reply shows the count as a percentage of it. Ollama can truncate a prompt that exceeds the server's context window, so the reported number is then a lower bound.
- **Usage**: `/tokens`

### Inspect Model Usage (`/usage`) (Admin Only)
- **Description**: Shows the model, provider host, and per-workload request, input, output, cache-read, cache-write and cache-hit counters since the process started. Counters come from the model server's usage report; streaming counters require `SECTOR_AI_STREAM_USAGE=true` on servers that support `stream_options`. Prompt text, tool arguments and credentials are never included.
- **Usage**: `/usage`

### Compact the Context (`/compact`) (Admin Only)
- **Description**: Folds the older messages into the running summary immediately, keeps the most recent messages verbatim, and reports the token count before and after. Normally runs on its own before a reply; this command is for testing or for shrinking the context on demand. Its initial count uses a local estimate instead of an inference probe when the prompt is estimated over the full context window.
- **Usage**: `/compact`

### Toggle Automatic Replies (`/autoreply`)
- **Description**: Enables or disables automatic replies triggered by the LLM decision. When enabled, the bot decides whether to respond to each message, photos and stickers included.
- **Usage**: `/autoreply` to toggle the feature

### Reset Chat Context (`/clear`)
- **Description**: Resets the conversation and cancels answers that have yet to start sending or run an external tool. Already committed answers finish first. Messages sent after `/clear` or `/characterize` wait for the reset, subject to the usual two-minute limit. See [combining around `/clear`](docs/agent.md#debouncing).
- **Images**: `/clear` can cancel a direct `/image` or `/edit-image` before the Telegram upload starts. The agent tools `generate_image` and `edit_image` commit the turn as soon as they start. Jobs already accepted by the image server can finish in either case.
- **Usage**: `/clear`

### Set System Prompt (Admin Only) (`/system`)
- **Description**: Allows administrators to set or modify the system prompt that guides the behavior of the AI within the chat context.
- **Usage**: `/system [prompt]` where `[prompt]` is the new system message you want the bot to follow.

### Generate System Prompt (Admin Only) (`/characterize`)
- **Description**: Uses the model to write a system prompt from the requested persona, then replaces this chat's system prompt with it and clears the conversation history.
- **Usage**: `/characterize [details]` where `[details]` are a thing for the LLM to roleplay as.

### Set the Model Temperature (Admin Only) (`/temperature`)
- **Description**: Sets the model temperature for subsequent replies in every chat. Call it without a value to clear the setting and use the model's default.
- **Usage**: `/temperature [value]`

### Set the Model (Admin Only) (`/models`)
- **Description**: Lists available models in pages of 40 and switches the bot to the selected one. Use `/models 2` to open a later page directly.
- **Usage**: `/models [page]`

## Getting Started

### From PyPI

```sh
pip install sector-ai
```

Create a `.env` in the directory you will run from, or export the variables directly. The [Configuration](#configuration) table lists every setting; at minimum you need `TELEGRAM_BOT_TOKEN` and a reachable [backend](#backends).

```sh
sector-ai
```

`sector-ai` reads `.env` from the current directory. `python -m sector_ai` is equivalent.

SVG photos and generated stickers need `resvg` and `usvg` (0.49 or later). The Docker image includes both.
After installing or upgrading Sector AI locally or from PyPI, run `sector-ai-install-svg-tools` in the
bot's Python environment (or `python -m sector_ai.install_svg_tools`). The installer ships with the package
and downloads its pinned, checksum-verified helper versions. You can also supply your own binaries.
SVG text uses system fonts and falls back when a requested family is unavailable. Docker includes DejaVu;
on a minimal local installation, install a system font package if you want SVG text. Drawings without text
don't need fonts. The agent can use `search_svg_fonts` to check local families and styles when typography matters.

### From a clone

1. **Prerequisites**: Python 3.11 or newer and one reachable [backend](#backends) — Ollama or any OpenAI-compatible server.
2. **Clone and install**:
    ```sh
    git clone https://github.com/roryeckel/sector-ai.git
    cd sector-ai
    pip install .
    ```
3. **Configure**: copy `.env.example` to `.env`, then set `TELEGRAM_BOT_TOKEN` and the backend and model values you need.
4. **Install SVG tools** (for `/svg` and generated stickers): `sector-ai-install-svg-tools`
5. **Run**: `sector-ai`

Upgrading from 1.3.x: the `--config` flag and `config.json` are gone. Move the values you had changed into `.env`; `.env.example` lists every setting and its default.

## Docker

Images are published to the GitHub Container Registry for `linux/amd64` and `linux/arm64`. The bot makes no inbound connections, so no ports are exposed.

The example below reaches Ollama on the host. For an OpenAI-compatible server, add `-e SECTOR_AI_LLM_PROVIDER=openai -e SECTOR_AI_OPENAI_BASE_URL=http://host.docker.internal:11434/v1` (or the server's public `/v1` URL), plus `-e SECTOR_AI_OPENAI_API_KEY=...` if it checks one.

```sh
docker run -d --name sector-ai --restart unless-stopped \
  -e TELEGRAM_BOT_TOKEN=your-token \
  -e OLLAMA_URL=http://host.docker.internal:11434 \
  --add-host host.docker.internal:host-gateway \
  ghcr.io/roryeckel/sector-ai:latest
```

Or, from a clone, `compose.yaml` does the same:

```sh
cp .env.example .env   # set TELEGRAM_BOT_TOKEN and OLLAMA_URL
docker compose up -d
```

Inside the container, `localhost` is the container itself, so a server on the host needs `host.docker.internal` (Docker Desktop resolves it automatically; the `--add-host` flag or the `extra_hosts` entry in `compose.yaml` covers Linux). A remote OpenAI-compatible server needs no special host entry — set `SECTOR_AI_OPENAI_BASE_URL` to its public URL.

Image tags:

| Tag | Meaning |
| --- | --- |
| `latest` | latest published release, not a prerelease |
| `1.4.0` | exact release |
| `1.4` | latest patch of that minor |
| `edge` | latest commit on `master` |
| `sha-abc1234` | exact commit |

## Configuration

Bot settings come from environment variables, an optional `.env` file in the working directory, or the command line (which wins over both). MCP server definitions optionally live in a separate JSON file selected by `SECTOR_AI_MCP_CONFIG`; the old general-purpose `config.json` is not used.

| Variable | Default | Purpose |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | *required* | Token from [@BotFather](https://t.me/BotFather). `SECTOR_AI_TELEGRAM_BOT_TOKEN` is also accepted. |
| `SECTOR_AI_LLM_PROVIDER` | `ollama` | Backend: `ollama` for the native API, or `openai` for any OpenAI-compatible endpoint. |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama endpoint, used by the `ollama` provider. `SECTOR_AI_OLLAMA_URL` is also accepted. |
| `SECTOR_AI_OPENAI_BASE_URL` | `http://localhost:11434/v1` | Base URL for the `openai` provider; must include `/v1`. |
| `SECTOR_AI_OPENAI_API_KEY` | *empty* | Key for the `openai` provider. Empty sends `dummy`, which local servers ignore. |
| `SECTOR_AI_OPENAI_OUTPUT_TOKEN_PARAMETER` | `max_completion_tokens` | Parameter used for explicit generation caps by the `openai` provider. Set to `max_tokens` for endpoints that silently ignore the default, such as Ollama `/v1`. |
| `SECTOR_AI_DEFAULT_MODEL` | `llama3.2-vision:11b-instruct-fp16` | Chat model at start-up. Set it to a model the backend serves. |
| `SECTOR_AI_DEFAULT_MODEL_VISION` | `true` | The default model reads images, so photos are sent inline. Set `false` for a text-only model. |
| `SECTOR_AI_VISION_MODEL` | *empty* | Only when `SECTOR_AI_DEFAULT_MODEL_VISION=false`: model that describes photos. Empty records a placeholder instead. |
| `SECTOR_AI_IMAGE_MAX_SIDE` | `1280` | Largest Telegram photo rendition to use, by longest side in pixels. |
| `SECTOR_AI_IMAGE_HISTORY_LIMIT` | `4` | Earlier photos kept attached after a compaction; the newest photo message stays whole when the request cap allows it. |
| `SECTOR_AI_IMAGE_MAX_ATTACHED` | `32` | Cap on attached photos per request (`0` for none, which requires compaction). Exceeding it detaches older answered photos first; pending GIFs keep a still frame when room remains. |
| `SECTOR_AI_IMAGE_PATCH_PX` | `28` | Pixels per image token used by the local token estimate. |
| `SECTOR_AI_IMAGE_GENERATION_PROVIDER` | *empty* | `comfyui` or `openai`. Empty disables raster generation. |
| `SECTOR_AI_IMAGE_GENERATION_BASE_URL` | *empty* | Required image server URL. Include `/v1` only for OpenAI (added if missing). |
| `SECTOR_AI_IMAGE_GENERATION_API_KEY` | *empty* | Optional bearer token for the image server. Empty omits `Authorization`. |
| `SECTOR_AI_IMAGE_GENERATION_WORKFLOW` | *empty* | ComfyUI only: required path to the [API workflow](#comfyui-on-your-desktop). |
| `SECTOR_AI_IMAGE_EDIT_WORKFLOW` | *empty* | ComfyUI only: optional image-to-image API workflow with `%image%` and `%prompt%`. |
| `SECTOR_AI_IMAGE_EDIT_STRENGTH` | `0.5` | Default for ComfyUI `%strength%`, from 0.05 to 0.95. |
| `SECTOR_AI_IMAGE_EDIT_OPENAI_ENABLED` | `false` | OpenAI only: enable edits using the selected image model. |
| `SECTOR_AI_IMAGE_GENERATION_MODEL` | *empty* | OpenAI only: required image model ID. |
| `SECTOR_AI_IMAGE_GENERATION_RESPONSE_FORMAT` | *empty* | OpenAI only: `b64_json` to request inline data explicitly. Empty omits the field. |
| `SECTOR_AI_IMAGE_GENERATION_SIZE` | *empty* | `WIDTHxHEIGHT`, e.g. `832x1216`. OpenAI omits empty size. ComfyUI only replaces dimension placeholders, defaulting to 1024 per dimension. |
| `SECTOR_AI_IMAGE_GENERATION_TIMEOUT` | `180` | Seconds for queue wait, generation, download and image processing. |
| `SECTOR_AI_IMAGE_GENERATION_MAX_CONCURRENT` | `1` | Concurrent generation requests per bot process across all chats. |
| `SECTOR_AI_GIF_MAX_FRAMES` | `8` | Frames sampled from a GIF (`0` keeps only the still thumbnail; max 32). |
| `SECTOR_AI_GIF_FRAME_SIDE` | `480` | Longest side of a sampled GIF frame in pixels. |
| `SECTOR_AI_GIF_MAX_BYTES` | `15728640` | Largest GIF clip downloaded for sampling; larger files use the thumbnail. |
| `SECTOR_AI_DOCUMENT_MAX_BYTES` | `20971520` | Largest inbound document downloaded (PDF, DOCX, text-like files). |
| `SECTOR_AI_DOCUMENT_MAX_PAGES` | `50` | PDF pages extracted per document; the marker says when it was cut short. |
| `SECTOR_AI_DOCUMENT_MAX_CHARS` | `20000` | Extracted characters kept per document. |
| `SECTOR_AI_SEND_FILE_MAX_CHARS` | `50000` | Largest file content the `send_file` tool accepts, in characters. |
| `SECTOR_AI_GIF_TIMEOUT` | `20.0` | Seconds allowed for ffmpeg to sample one GIF. |
| `SECTOR_AI_FFMPEG_PATH` | `ffmpeg` | ffmpeg executable or absolute path. Missing ffmpeg means still previews. |
| `SECTOR_AI_TRANSCRIPTION_BASE_URL` | *empty* | OpenAI-compatible endpoint for voice/audio transcription, independent of the main LLM (`/v1` optional). Empty disables transcription. |
| `SECTOR_AI_TRANSCRIPTION_API_KEY` | *empty* | Key for the transcription endpoint. Never the main LLM key. |
| `SECTOR_AI_TRANSCRIPTION_MODEL` | *empty* | Model name sent with each transcription request, e.g. `whisper-1`. |
| `SECTOR_AI_TRANSCRIPTION_TIMEOUT` | `60.0` | Seconds allowed for one transcription request. |
| `SECTOR_AI_TRANSCRIPTION_MAX_DURATION` | `600.0` | Longest voice/audio clip transcribed, in seconds. |
| `SECTOR_AI_TRANSCRIPTION_MAX_BYTES` | `20971520` | Largest file uploaded for transcription, in bytes. |
| `SECTOR_AI_SPEECH_BASE_URL` | *empty* | OpenAI-compatible text-to-speech endpoint for voice replies, independent of the main LLM and transcription (`/v1` optional). Empty disables speech. |
| `SECTOR_AI_SPEECH_API_KEY` | *empty* | Key for the speech endpoint. Empty sends no `Authorization` header, for an unauthenticated local server. |
| `SECTOR_AI_SPEECH_MODEL` | *empty* | TTS model, e.g. `tts-1`, `gpt-4o-mini-tts` or `kokoro`. Required when the base URL is set. |
| `SECTOR_AI_SPEECH_VOICE` | `alloy` | Provider-specific voice name. |
| `SECTOR_AI_SPEECH_FORMAT` | `opus` | Requested format: `opus`, `mp3`, `aac`, `flac`, `wav` or `pcm`. |
| `SECTOR_AI_SPEECH_TIMEOUT` | `60.0` | Whole speech request budget in seconds, retries included. |
| `SECTOR_AI_SPEECH_MAX_CHARS` | `2000` | Longest text one speech request may carry (max 4096). |
| `SECTOR_AI_SPEECH_INSTRUCTIONS` | *empty* | Optional style instructions for models that support them; omitted when empty. |
| `SECTOR_AI_ALBUM_WAIT` | `1.5` | Seconds to collect an album before answering it as one turn. |
| `SECTOR_AI_DEBOUNCE_MAX_RESTARTS` | `3` | How many times a newer message, or an edit, may restart a turn that has not replied yet (`0` disables debouncing). A newer message combines with an unanswered one only if it mentions or replies to the bot, or comes from the same person (so one person's burst while the bot is busy gets one answer, decided on all of it); a message from someone else that does not address the bot gets its own decision after that answer. If the mention is edited away, the other person's message is released to its own decision only while it has not been saved yet, even if a later message took the mention over (every withdrawn mention in a chain releases what it combined); once it has been saved into the combined batch (or its answer was cancelled), the combining stands and one combined answer covers it. A mention edited into a message another one already combined takes over what is unanswered before it, as any mention does. A combined batch stays in history, as stored, until it is answered, so the decision and the answer see all of it, whatever the history cap. A message whose attachment cannot be loaded (a file download error, say) is saved all the same, its caption kept and a failure marker in place of the attachment, and is combined, restarted and answered like any other message: the model sees that the attachment failed, and no error is replied. An edit that only repeats a message's content (Telegram sending it again, even with a later edit time) uses up no restart, and an edit restarts only an answer to messages sent before it: a message sent after the edit that took its answer over reads the edit instead. A turn stays restartable while preparing a poll or SVG. It commits at the first Telegram write (including an error or usage reply) or when an external tool starts, including MCP tools, `generate_image` and `edit_image`. |
| `SECTOR_AI_OBSERVE_REACTIONS` | `true` | Record user reaction changes as silent context events. Telegram delivers them only in chats where the bot is an administrator, and never for reactions set by bots. |
| `SECTOR_AI_OBSERVE_REACTION_COUNTS` | `true` | Record anonymous reaction-count snapshots as evolving per-message totals. Identical snapshots are ignored while retained; a trimmed totals event is restored. |
| `SECTOR_AI_ADMIN_USERNAMES` | `ex0dus` | Comma separated usernames (without `@`) allowed to use admin commands. A username-only admin gets the admin menu after their first private `/start` or `/help`; set `SECTOR_AI_ADMIN_USER_IDS` to try at startup too. |
| `SECTOR_AI_ADMIN_USER_IDS` | *empty* | Comma separated Telegram user IDs allowed to use admin commands, checked alongside the usernames. Use this for an admin whose account has no username, and to try giving an admin the menu at startup. Telegram only accepts the scope once that private chat is known, so an admin can still get it on their first private `/start` or `/help`. Removing an admin does not clear a menu Telegram has already stored. |
| `SECTOR_AI_DEFAULT_SVG_SIZE` | `250` | Base size for `/svg`; the PNG's longest edge is twice this. |
| `SECTOR_AI_USVG_PATH` | *empty* | `usvg` executable or path; by default checks Python's scripts directory and `PATH`. |
| `SECTOR_AI_RESVG_PATH` | *empty* | `resvg` executable or path; by default checks Python's scripts directory and `PATH`. |
| `SECTOR_AI_STREAMING_CURSOR` | `🦙` | Cursor shown when streaming through message edits; native private-chat drafts use Telegram's animation. |
| `SECTOR_AI_STREAMING_INTERVAL_SEC` | `0.7` | Preferred seconds between preview updates; the chat-type floor wins when larger. |
| `SECTOR_AI_STREAMING_CHUNK_SIZE` | `150` | Characters buffered before the first preview; later previews follow the interval. |
| `SECTOR_AI_STREAMING_DRAFTS` | `true` | Use Telegram live drafts for private-chat previews; `false` edits a normal message instead. |
| `SECTOR_AI_STREAMING_PRIVATE_MIN_INTERVAL_SEC` | `1.0` | Safety floor between private-chat preview edits. |
| `SECTOR_AI_STREAMING_GROUP_MIN_INTERVAL_SEC` | `4.0` | Safety floor between group and channel preview edits (15 per minute). |
| `SECTOR_AI_STREAMING_DRAFT_INTERVAL_SEC` | `2.0` | Minimum seconds between live-draft updates. |
| `SECTOR_AI_MARKDOWN` | `true` | Render model markdown as Telegram formatting. `false` sends raw text. |
| `SECTOR_AI_REPLY_BUTTONS` | `true` | Allow inline buttons under agent replies. The model decides when to offer them with `offer_actions`; `false` removes the tool and all buttons. |
| `SECTOR_AI_INTERACTION_TTL_SEC` | `86400` | Seconds a reply-button callback stays valid (`60`-`172800`; two days is Telegram's callback limit). |
| `SECTOR_AI_INTERACTION_MAX` | `512` | Maximum stored reply-button keyboards; the oldest is evicted first (`1`-`10000`). |
| `SECTOR_AI_INTERACTION_COOLDOWN_SEC` | `2.0` | Per-user, per-chat cooldown between button presses (`0`-`60`; `0` disables it). |
| `SECTOR_AI_SKILLS_ENABLED` | `true` | Turn agent skills on or off. `false` disables `/skill`, `SKILL.md` imports, approval cards, and the model's skill tools, catalog and guidance without deleting saved skills or pending drafts. |
| `SECTOR_AI_SKILLS_MAX_PER_SCOPE` | `20` | Maximum saved skills for one private chat or group (`1`-`100`). |
| `SECTOR_AI_SKILL_DESCRIPTION_MAX_CHARS` | `240` | Maximum one-line skill description length (`40`-`500`). |
| `SECTOR_AI_SKILL_BODY_MAX_CHARS` | `3000` | Maximum skill instruction length (`100`-`3300`; the approval card also enforces Telegram's 4096 UTF-16 limit with the description and framing). |
| `SECTOR_AI_SKILL_PROPOSAL_TTL_SEC` | `86400` | Seconds a skill approval card, from a command or the model, stays confirmable (`60`-`172800`). |
| `SECTOR_AI_SKILL_PROPOSAL_MAX` | `128` | Maximum stored pending skill approval drafts (`1`-`2000`); oldest drafts are evicted first, preferring the same conversation before other chats. |
| `SECTOR_AI_LLM_TIMEOUT` | `200.0` | Request timeout in seconds. `SECTOR_AI_OLLAMA_TIMEOUT` is also accepted. |
| `SECTOR_AI_LLM_DISALLOWED_MODELS` | *empty* | Comma separated models hidden from `/models`. `SECTOR_AI_OLLAMA_DISALLOWED_MODELS` is also accepted. |
| `SECTOR_AI_LLM_HEADERS` | `{}` | JSON object of extra HTTP headers. `SECTOR_AI_OLLAMA_HEADERS` is also accepted. |
| `SECTOR_AI_PROMPT_CACHE_MODE` | `auto` | `auto` applies cache affinity only to recognized OpenAI/OpenRouter hosts. `off` disables it; `openai` and `openrouter` force a choice for an OpenAI-compatible provider. |
| `SECTOR_AI_PROMPT_CACHE_KEY_PREFIX` | `sector-ai` | Stable prefix for request-local cache/session keys. Chat and forum topic IDs are appended. |
| `SECTOR_AI_PROMPT_CACHE_RETENTION` | *empty* | OpenAI only, models before GPT-5.6: `in_memory` or `24h`. If a TTL is also set, the TTL wins and a startup warning says so. |
| `SECTOR_AI_PROMPT_CACHE_TTL` | *empty* | OpenAI (GPT-5.6+): `30m` for `prompt_cache_options`. OpenRouter: `1h` for Anthropic-style automatic caching. |
| `SECTOR_AI_STREAM_USAGE` | `false` | Ask OpenAI-compatible servers to include usage in stream chunks. Leave off for older local servers that reject `stream_options`. |
| `SECTOR_AI_AGENT_TOOLS_ENABLED` | `true` | Let a tool-capable chat model select tools autonomously. Explicit commands remain available when false. |
| `SECTOR_AI_DISABLED_TOOLS` | *empty* | Comma separated tool names the model is never offered, built-in or MCP, e.g. `inspect_source`. Explicit commands keep working. See [disabling tools](docs/agent.md#disabling-tools). |
| `SECTOR_AI_AUTOREPLY_HISTORY_MESSAGES` | `8` | Maximum recent history messages supplied to the tool-free engagement decision. |
| `SECTOR_AI_AUTOREPLY_CONTEXT_TOKENS` | `1536` | Conservative token budget for the entire engagement prompt, further limited by the model window. |
| `SECTOR_AI_AGENT_MAX_TOOL_CALLS` | `6` | Maximum tool executions per turn. |
| `SECTOR_AI_AGENT_MAX_ITERATIONS` | `8` | Maximum autonomous model iterations per turn. |
| `SECTOR_AI_AGENT_TIMEOUT` | `240` | Overall agent turn timeout in seconds, excluding time waiting for the conversation lock. |
| `SECTOR_AI_TOOL_TIMEOUT` | `90` | Built-in capability timeout in seconds. |
| `SECTOR_AI_TOOL_RESULT_MAX_CHARS` | `16000` | Maximum serialized tool result size in history. Does not cap delivered SVG or HTML source. |
| `SECTOR_AI_CODE_MAX_SOURCE_CHARS` | `64000` | Maximum generated code length, excluding an enclosing Markdown fence. |
| `SECTOR_AI_SVG_MAX_SOURCE_CHARS` | `32000` | Maximum SVG source length before validation and rendering, including generated stickers. |
| `SECTOR_AI_HTML_MAX_SOURCE_CHARS` | `64000` | Maximum HTML source length before delivery. |
| `SECTOR_AI_ARTIFACT_HISTORY_MAX_CHARS` | `4096` | Maximum source excerpt for ordinary prompts; tool results can shorten it further. A positive value does not limit the full SVG, HTML, or `/code` source retained on recent entries. `0` keeps only a receipt. |
| `SECTOR_AI_MCP_CONFIG` | *empty* | Optional MCP-only JSON configuration file. |
| `SECTOR_AI_CONTEXT_LENGTH` | `0` | Context window in tokens. `0` detects it from the server and falls back to 8192. |
| `SECTOR_AI_COMPACTION_ENABLED` | `true` | Fold old messages into a summary instead of dropping them. |
| `SECTOR_AI_COMPACTION_THRESHOLD` | `0.75` | Share of the context window that triggers a compaction. |
| `SECTOR_AI_COMPACTION_KEEP_MESSAGES` | `8` | Recent messages kept verbatim after a compaction. |
| `SECTOR_AI_COMPACTION_MAX_MESSAGES` | `500` | Safety cap used when compaction is off or fails. A positive value compacts at 80% on answering turns; `0` disables the cap and requires compaction enabled. |
| `SECTOR_AI_COMPACTION_SUMMARY_MAX_CHARS` | `4000` | Maximum summary length; longer summaries are truncated. |
| `SECTOR_AI_GENERATION__<SURFACE>__<SETTING>` | *unset* | See [per-surface generation settings](#per-surface-generation-settings) for reasoning, output cap, timeout, and legacy compaction options. |
| `SECTOR_AI_SYSTEM_PROMPTS__<NAME>` | built-in | Override one system prompt, e.g. `SECTOR_AI_SYSTEM_PROMPTS__SVG`. |
| `SECTOR_AI_LOG_LEVEL` | `INFO` | `CRITICAL`, `ERROR`, `WARNING`, `INFO` or `DEBUG`. Python-telegram-bot's DEBUG payload loggers stay at `INFO` or above. |
| `SECTOR_AI_LOG_PROMPTS` | `true` | Enable prompt-content records across chat and commands at `INFO`, including speech input. Logs use JSON, omit image payloads, and redact known credentials on a best-effort basis. Logs may still contain sensitive data. Set to `false` to suppress prompt records without suppressing other logs. |

Context length is detected from the server when possible; see [Context length](#context-length) and [Context compaction](#context-compaction).

**Upgrading:** `SECTOR_AI_OLLAMA_CONTEXT_LENGTH` is no longer read. Remove it and configure the context length on the Ollama server or in a Modelfile.

The flags worth changing per run are also on the command line: `--model`, `--vision-model`, `--provider`, `--ollama-url`, `--openai-url`, `--admin` and `--admin-id` (both repeatable), `--log-level` and `--version`. Secrets are intentionally environment-only, so a bot token or API key never lands in shell history or `ps` output.

## Contributions Welcome

### Optional formatting hook

If you use [uv](https://docs.astral.sh/uv/), install `pre-commit` once, then
enable the hook from your checkout:

```sh
uv tool install pre-commit
pre-commit install --allow-missing-config
```

The install flag lets linked worktrees on older branches commit before those
branches have the hook config.

The hook checks staged Python files under `src/`, `tests/`, and `scripts/`
without rewriting or re-staging them. If it fails, run `ruff format` on the
reported files and stage the formatting changes you want to commit. To run
the hook across the checkout, use `pre-commit run --all-files`. CI checks
formatting whether or not you install the hook.
