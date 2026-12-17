"""One reuse rule for loaded media, whichever path asks: a loading turn, its photos, or an edit of a stored message.

Each case is checked through the real entry points: ``agent._load_turn_media``
for an edit that arrives while a turn loads, ``handle_edited_message`` for an
edit of a stored message, the latter after a restart, so that what a record
and a receipt keep is read back from the database.
"""

import asyncio
import base64
from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.messages import HumanMessage

import sector_ai.agent as agent_module
import sector_ai.gifs as gifs_module
from sector_ai.audio import handle_audio
from sector_ai.chat_events import _edit_status, _edit_version, handle_edited_message
from sector_ai.documents import handle_document
from sector_ai.gifs import handle_animation
from sector_ai.images import handle_photo
from sector_ai.storage.hooks import bind_update, persist
from tests.test_audio import canned, json_response, use_transport
from tests.test_persistence import boot, database_url, topic_photo
from tests.test_restart_ordering import (
    handler,
    hold_first_answer,
    judge,
    message_ids,
    restarts_of,
    settle_loop,
    until,
)

# Shared fixtures, injected by name.
FIXTURES = (boot, database_url, topic_photo)
EDITED = datetime(2030, 1, 1, tzinfo=UTC)


def sent(make_update, message_id, caption, *, edit=0, album=None, **media):
    """A message holding ``media``; with ``edit``, that edit of it, each later than the one before."""
    update = make_update(text=None, caption=caption, message_id=message_id, thread_id=7, **media)
    update.update_id = 100 + message_id + 1000 * edit
    update.message.media_group_id = album
    if edit:
        update.edited_message, update.message = update.message, None
        update.edited_message.edit_date = EDITED + timedelta(seconds=edit)
    return update


def edited_while(source, edits, *versions):
    """While ``source`` downloads, ``versions`` (messages) arrive as edits."""
    get_file = source.get_file

    async def get_edited(**kwargs):
        edits.update({version.message_id: version for version in versions})
        return await get_file(**kwargs)

    source.get_file = get_edited


def entry_of(ctx):
    (entry,) = [item for item in ctx.chat_message_history if item.name != "telegram_event"]
    return entry


async def edit_stored(boot, original, handle, *edits):
    """Store ``original``, restart the bot, then apply ``edits``; the context after another restart."""
    ctx = await boot()
    await bind_update(ctx, original)
    ctx.chat_autoreply_mode = False
    await handle(original, handler(ctx))
    ctx = await boot()
    for edit in edits:
        await handle_edited_message(edit, handler(ctx))
    ctx = await boot()
    await bind_update(ctx, edits[-1])
    return ctx


def transcribe(ctx, monkeypatch, *responses):
    requests = []
    ctx.settings.transcription_base_url = "http://example.invalid/v1"
    ctx.settings.transcription_model = "test-asr"
    use_transport(monkeypatch, canned(list(responses), requests))
    return requests


# --- An edit that arrives while the turn loads ------------------------------


async def test_a_failed_copy_of_a_photo_leaves_the_loaded_copy(boot, make_update, make_photo):
    """The same photo twice in an album: the copy that loaded stays when the other failed (#49 case 10)."""
    ctx = await boot()
    ctx.settings.default_model_vision = True
    loads = make_photo(file_unique_id="same", data=b"same")
    fails = make_photo(file_unique_id="same", fail=True)
    last = make_photo(file_unique_id="last", data=b"last")
    edits = {}
    replacement = sent(make_update, 12, None, edit=1, photos=[make_photo(file_unique_id="new", data=b"new")])
    edited_while(last, edits, replacement.edited_message)
    messages = [sent(make_update, 10 + n, None, photos=[photo]).message for n, photo in enumerate((loads, fails, last))]

    images, _, _ = await agent_module._load_turn_media(ctx.settings, edits, messages, album=True)

    assert [(image["id"], bool(image.get("data"))) for image in images] == [
        ("same", True),
        ("same", False),
        ("new", True),
    ]
    assert images[1]["error"] == "download failed"
    assert len(loads.downloads) == len(fails.downloads) == 1


async def test_a_late_timeout_leaves_a_photo_already_loaded(boot, make_update, make_photo, monkeypatch):
    """A replacement that stalls until the album's time is up does not take its loaded sibling along (#49 case 15)."""
    ctx = await boot()
    ctx.settings.default_model_vision = True
    monkeypatch.setattr(gifs_module, "MEDIA_LOAD_TIMEOUT", 0.2)
    first, second, stalls = (make_photo(file_unique_id=name, data=name.encode()) for name in ("a", "b", "stalls"))

    async def stall(**kwargs):
        await asyncio.Future()

    stalls.get_file = stall
    edits = {}
    edited_while(second, edits, sent(make_update, 10, None, edit=1, photos=[stalls]).edited_message)
    messages = [sent(make_update, 10 + n, None, photos=[photo]).message for n, photo in enumerate((first, second))]

    images, _, _ = await agent_module._load_turn_media(ctx.settings, edits, messages, album=True)

    assert images[0]["error"] == "media load timed out"
    assert images[1].get("data") == base64.b64encode(b"b").decode() and "error" not in images[1]
    assert second.downloads == ["b"]


async def test_a_photo_whose_size_is_withdrawn_is_tried(boot, make_update, make_photo):
    """A photo left out for the size it declared loads once an edit withdraws that size (#49 case 21)."""
    ctx = await boot()
    ctx.settings.default_model_vision = True
    declared = make_photo(file_unique_id="a", file_size=11 * 1024 * 1024, data=b"a")
    withdrawn = make_photo(file_unique_id="a", file_size=None, data=b"a")
    sibling = make_photo(file_unique_id="b", data=b"b")
    edits = {}
    edited_while(sibling, edits, sent(make_update, 10, None, edit=1, photos=[withdrawn]).edited_message)
    messages = [sent(make_update, 10 + n, None, photos=[photo]).message for n, photo in enumerate((declared, sibling))]

    images, _, _ = await agent_module._load_turn_media(ctx.settings, edits, messages, album=True)

    assert [bool(image.get("data")) for image in images] == [True, True]
    assert (declared.downloads, withdrawn.downloads, sibling.downloads) == ([], ["a"], ["b"])


async def test_a_photo_the_album_had_no_room_for_loads_once_it_has(boot, make_update, make_photo, monkeypatch):
    """An album's size limit depends on its other photos: one left out by it loads when an edit made room."""
    import sector_ai.images as images_module

    ctx = await boot()
    ctx.settings.default_model_vision = True
    monkeypatch.setattr(images_module, "MAX_ALBUM_BYTES", 10)
    large, left_out, last = (
        make_photo(file_unique_id=name, file_size=None, data=data)
        for name, data in (("large", b"12345678"), ("left-out", b"12345"), ("last", b"1"))
    )
    small = make_photo(file_unique_id="small", file_size=None, data=b"1")
    edits = {}
    edited_while(last, edits, sent(make_update, 10, None, edit=1, photos=[small]).edited_message)
    messages = [
        sent(make_update, 10 + n, None, photos=[photo]).message for n, photo in enumerate((large, left_out, last))
    ]

    images, _, _ = await agent_module._load_turn_media(ctx.settings, edits, messages, album=True)

    assert [(image["id"], bool(image.get("data"))) for image in images] == [
        ("small", True),
        ("left-out", True),
        ("last", True),
    ]
    assert last.downloads == ["last"]


async def test_a_failed_photo_is_not_held_to_the_rendition_that_failed(boot, make_update, make_photo):
    """A rendition is kept for what it loaded: one that failed gives way to the one an edit lets the bot choose."""
    ctx = await boot()
    ctx.settings.default_model_vision = True
    ctx.settings.image_max_side = 1280
    small = make_photo(file_unique_id="small", width=320, height=240, fail=True)
    large = make_photo(file_unique_id="large", data=b"large")
    sibling = make_photo(file_unique_id="sibling", data=b"sibling")
    edits = {}
    edited_while(sibling, edits, sent(make_update, 10, None, edit=1, photos=[small, large]).edited_message)
    messages = [sent(make_update, 10 + n, None, photos=[photo]).message for n, photo in enumerate((small, sibling))]

    images, _, _ = await agent_module._load_turn_media(ctx.settings, edits, messages, album=True)

    assert [(image["id"], bool(image.get("data"))) for image in images] == [("large", True), ("sibling", True)]
    assert (len(small.downloads), sibling.downloads) == (1, ["sibling"])


async def test_the_final_edits_rendition_is_the_one_loaded(boot, make_update, make_photo):
    """While a turn loads, each version's own choice of rendition counts: never one a later edit no longer holds."""
    ctx = await boot()
    ctx.settings.default_model_vision = True
    ctx.settings.image_max_side = 1280
    a = make_photo(file_unique_id="a", width=320, height=240, data=b"a")
    b = make_photo(file_unique_id="b", data=b"b")
    first, second = (make_photo(file_unique_id=name, data=name.encode()) for name in ("first", "second"))
    edits = {}
    both = sent(make_update, 10, None, edit=1, photos=[a, b]).edited_message
    only_b = sent(make_update, 10, None, edit=2, photos=[b]).edited_message
    edited_while(first, edits, both, sent(make_update, 11, None, edit=1, photos=[second]).edited_message)
    edited_while(second, edits, only_b)
    messages = [sent(make_update, 10 + n, None, photos=[photo]).message for n, photo in enumerate((a, first))]

    images, _, _ = await agent_module._load_turn_media(ctx.settings, edits, messages, album=True)

    assert [image["id"] for image in images] == ["b", "second"]
    assert images[0]["data"] == base64.b64encode(b"b").decode()


async def test_names_uploaded_alike_are_transcribed_once(boot, make_update, make_voice, monkeypatch):
    """A rename the upload's encoding makes no difference of sends nothing again (#49 case 14)."""
    ctx = await boot()
    requests = transcribe(ctx, monkeypatch, *[json_response("words")] * 3)
    original, renamed = (
        make_voice(kind="audio", file_unique_id="song", mime_type="audio/mpeg", file_name=name)
        for name in ('my"song.mp3', "my%22song.mp3")
    )
    edits = {}
    edited_while(original, edits, sent(make_update, 10, "renamed", edit=1, audio=renamed).edited_message)

    _, records, _ = await agent_module._load_turn_media(
        ctx.settings, edits, [sent(make_update, 10, "first", audio=original).message]
    )

    assert len(requests) == 1 and b'filename="my%22song.mp3"' in requests[0].content
    assert (records[0]["transcript"], records[0]["file_name"]) == ("words", "my%22song.mp3")


async def test_files_swapped_between_album_items_are_each_tried(boot, make_update, make_animation, make_document):
    """A file that moved to another item of the album is that item's to load, whatever it did before (#49 case 18)."""
    ctx = await boot()
    ctx.settings.default_model_vision = True
    ctx.settings.gif_max_frames = 0
    broken = make_document(file_unique_id="notes", fail=True)
    works = make_document(file_unique_id="notes", data=b"readable")
    gif, moved_gif = (make_animation(file_unique_id="gif", mime_type="image/gif") for _ in range(2))
    edits = {}
    swapped = [
        sent(make_update, 10, None, edit=1, document=moved_gif).edited_message,
        sent(make_update, 11, None, edit=1, document=works).edited_message,
    ]
    edited_while(gif.thumbnail, edits, *swapped)
    messages = [sent(make_update, 10 + n, None, document=file).message for n, file in enumerate((broken, gif))]

    images, _, documents = await agent_module._load_turn_media(ctx.settings, edits, messages, album=True)

    assert [record.get("text") for record in documents] == ["readable"]
    assert works.downloads == ["notes"]
    assert [bool(image.get("frames")) for image in images] == [True]


async def test_a_corrected_format_keeps_the_size_measured(boot, make_update, make_document):
    """A file read again as another format is not judged by a declared size: it was downloaded already (#49 case 20)."""
    ctx = await boot()
    ctx.settings.document_max_bytes = 10
    wrong = make_document(file_name="notes.docx", mime_type=None, file_size=4, data=b"text")
    corrected = make_document(file_name="notes.txt", mime_type=None, file_size=4096, data=b"text")
    edits = {}
    edited_while(wrong, edits, sent(make_update, 10, None, edit=1, document=corrected).edited_message)

    _, _, records = await agent_module._load_turn_media(
        ctx.settings, edits, [sent(make_update, 10, None, document=wrong).message]
    )

    assert (records[0]["status"], records[0].get("text"), records[0]["size"]) == ("extracted", "text", 4)


async def test_an_empty_gif_download_keeps_its_preview(boot, make_update, make_animation, monkeypatch):
    """An empty download is measured too: a declared size changes nothing, and the preview stays (#49 case 22)."""
    ctx = await boot()
    ctx.settings.default_model_vision = True
    ctx.settings.gif_max_bytes = 10
    monkeypatch.setattr(gifs_module, "find_ffmpeg", lambda settings: "ffmpeg")  # Never run: nothing to sample.
    empty = make_animation(file_size=4, data=b"", thumbnail_data=b"preview")
    restated = make_animation(file_size=4096, data=b"", thumbnail_fail=True)
    edits = {}
    edited_while(empty.thumbnail, edits, sent(make_update, 10, "new", edit=1, animation=restated).edited_message)

    images, _, _ = await agent_module._load_turn_media(
        ctx.settings, edits, [sent(make_update, 10, "old", animation=empty).message]
    )

    assert images[0].get("frames") == [base64.b64encode(b"preview").decode()]
    assert restated.thumbnail.downloads == []


async def test_a_gif_measured_too_large_is_not_downloaded_for_its_new_preview(
    boot, make_update, make_animation, monkeypatch
):
    """A new preview loads; the animation already measured over the limit does not (#49 case 23)."""
    ctx = await boot()
    ctx.settings.default_model_vision = True
    ctx.settings.gif_max_bytes = 5
    monkeypatch.setattr(gifs_module, "find_ffmpeg", lambda settings: "ffmpeg")  # Never run: too large to sample.
    original = make_animation(file_size=4, data=b"0123456789", thumbnail_data=b"old")
    previewed = make_animation(file_size=4, data=b"0123456789", thumbnail_data=b"new")
    previewed.thumbnail.file_unique_id = "thumb-2"
    edits = {}
    edited_while(original.thumbnail, edits, sent(make_update, 10, None, edit=1, animation=previewed).edited_message)

    images, _, _ = await agent_module._load_turn_media(
        ctx.settings, edits, [sent(make_update, 10, None, animation=original).message]
    )

    assert (images[0]["frames"], images[0]["still_reason"]) == ([base64.b64encode(b"new").decode()], "too large")
    assert original.downloads + previewed.downloads == ["anim-1"]


async def test_a_transcript_survives_an_overstated_size(boot, make_update, make_voice, monkeypatch):
    """Audio is measured by its download like any file: a size declared since does not cost its transcript."""
    ctx = await boot()
    ctx.settings.transcription_max_bytes = 100
    requests = transcribe(ctx, monkeypatch, *[json_response("words")] * 2)
    original, overstated = make_voice(file_size=9), make_voice(file_size=4096)
    edits = {}
    edited_while(original, edits, sent(make_update, 10, None, edit=1, voice=overstated).edited_message)

    _, records, _ = await agent_module._load_turn_media(
        ctx.settings, edits, [sent(make_update, 10, None, voice=original).message]
    )

    assert (records[0].get("transcript"), len(requests)) == ("words", 1)


async def test_a_second_edit_that_only_corrects_the_mime_type_is_loaded(boot, make_update, make_voice, monkeypatch):
    """Two edits while an audio file downloads, the second correcting only its MIME type: that one loads (#49 case 17)."""
    ctx = await boot()
    ctx.chat_autoreply_mode = False
    ctx.settings.debounce_max_restarts = 0
    requests = transcribe(ctx, monkeypatch, *[json_response("words")] * 3)

    def song(caption, mime, edit=0):
        audio = make_voice(kind="audio", file_unique_id="song", mime_type=mime, file_name="song.mp3")
        return sent(make_update, 10, caption, edit=edit, audio=audio), audio

    original, loading = song("first", "audio/ogg")
    recaptioned, _ = song("second", "audio/ogg", edit=1)
    corrected, _ = song("second", "audio/mpeg", edit=2)
    started, release = asyncio.Event(), asyncio.Event()
    get_file = loading.get_file

    async def slow(**kwargs):
        started.set()
        await release.wait()
        return await get_file(**kwargs)

    loading.get_file = slow
    await bind_update(ctx, original)
    storing = asyncio.create_task(handle_audio(original, handler(ctx)))
    await asyncio.wait_for(started.wait(), 5)
    for edit in (recaptioned, corrected):
        await handle_edited_message(edit, handler(ctx))
    release.set()
    await asyncio.wait_for(storing, 5)

    assert entry_of(ctx).additional_kwargs["audio"][0]["mime_type"] == "audio/mpeg"
    assert b"Content-Type: audio/mpeg" in requests[-1].content


@pytest.mark.parametrize("first", ["ran-out-of-time", "loader-raised", "failed"])
async def test_a_caption_edit_meanwhile_tries_again_only_what_never_ended(
    boot, make_update, make_document, monkeypatch, first
):
    """As for a stored message: a caption edit arriving while a file loads tries it again, once, if its loading never ended."""
    import sector_ai.documents as documents_module
    import sector_ai.media as media_module

    ctx = await boot()
    monkeypatch.setattr(documents_module, "DOCUMENT_LOAD_TIMEOUT", 0.1)
    original, again = make_document(fail=True), make_document(data=b"readable")
    edits, passes = {}, []
    load = media_module.load_documents

    async def loading(messages, settings, **kwargs):
        passes.append(messages)
        if len(passes) == 1:
            edits[10] = sent(make_update, 10, "corrected", edit=1, document=again).edited_message
            if first == "loader-raised":
                raise RuntimeError("cannot read this")
        return await load(messages, settings, **kwargs)

    monkeypatch.setattr(media_module, "load_documents", loading)
    if first == "ran-out-of-time":

        async def stall(**kwargs):
            await asyncio.Future()

        original.get_file = stall

    _, _, records = await agent_module._load_turn_media(
        ctx.settings, edits, [sent(make_update, 10, "first", document=original).message]
    )

    assert records[0]["status"] == ("failed" if first == "failed" else "extracted")
    assert len(passes) == (1 if first == "failed" else 2)


async def test_a_file_that_keeps_running_out_of_time_is_tried_once_per_edit(
    boot, make_update, make_document, monkeypatch
):
    """Only an edit tries an unfinished file again: without another one the turn goes on with its marker."""
    import sector_ai.documents as documents_module

    ctx = await boot()
    monkeypatch.setattr(documents_module, "DOCUMENT_LOAD_TIMEOUT", 0.05)
    tries = []

    async def stall(**kwargs):
        tries.append(None)
        await asyncio.Future()

    first, again = make_document(), make_document()
    first.get_file = again.get_file = stall
    edits = {10: sent(make_update, 10, "corrected", edit=1, document=again).edited_message}

    _, _, records = await asyncio.wait_for(
        agent_module._load_turn_media(ctx.settings, edits, [sent(make_update, 10, "a", document=first).message]), 5
    )

    assert records[0]["error"] == "document load timed out" and len(tries) == 1


# --- An edit of a stored message --------------------------------------------


async def test_caption_edits_extend_a_stalled_load_once(boot, make_update, make_document, monkeypatch):
    """The chat waits while a turn loads: captions edited again and again get an unfinished file one more try, not many."""
    import sector_ai.documents as documents_module

    ctx = await boot()
    monkeypatch.setattr(documents_module, "DOCUMENT_LOAD_TIMEOUT", 0.05)
    edits, tries = {}, []

    def version(edit=0):
        file = make_document()

        async def stall(**kwargs):
            tries.append(edit)
            if edit < 5:
                edits[10] = version(edit + 1)
            await asyncio.Future()

        file.get_file = stall
        return sent(make_update, 10, f"caption {edit}", edit=edit, document=file).effective_message

    _, _, records = await agent_module._load_turn_media(ctx.settings, edits, [version()])

    assert tries == [0, 1] and records[0]["error"] == "document load timed out"


@pytest.mark.parametrize("kind", ["audio", "gif"])
async def test_a_failed_reload_of_the_same_file_keeps_what_it_held(
    boot, make_update, make_voice, make_animation, monkeypatch, kind
):
    """A correction that loads the same file again and fails costs neither its transcript nor its preview.

    What is kept is still said to be what it was loaded as, so the next edit tries the correction again.
    """
    import httpx2

    settings = (await boot()).settings
    settings.default_model_vision = True
    settings.gif_max_frames = 0
    requests = transcribe(await boot(), monkeypatch, json_response("words"), *[httpx2.Response(400)] * 3)
    if kind == "audio":
        first, corrected = (make_voice(kind="audio", mime_type=mime) for mime in ("audio/ogg", "audio/mpeg"))
        field, handle, name = "audio", handle_audio, "audio"
    else:
        first, corrected = make_animation(), make_animation(thumbnail_fail=True)
        corrected.thumbnail.file_unique_id = "thumb-2"
        field, handle, name = "animation", handle_animation, "images"

    ctx = await edit_stored(
        boot,
        sent(make_update, 10, "first", **{field: first}),
        handle,
        sent(make_update, 10, "second", edit=1, **{field: corrected}),
        sent(make_update, 10, "third", edit=2, **{field: corrected}),
    )

    (record,) = entry_of(ctx).additional_kwargs[name]
    if kind == "audio":
        assert (record["status"], record["transcript"], record["mime_type"]) == ("transcribed", "words", "audio/ogg")
        assert len(requests) == 3 and "error" not in record
    else:
        assert record["frames"] == [base64.b64encode(b"thumb-bytes").decode()] and "status" not in record
        assert record["source"]["thumbnail"][0] != "thumb-2" and len(corrected.thumbnail.downloads) == 2


@pytest.mark.parametrize(("name", "mime"), [("notes.pdf", "application/pdf"), ("notes.bin", None)])
async def test_a_rename_that_cannot_be_read_keeps_the_text_as_what_it_was(boot, make_update, make_document, name, mime):
    """Text read from a file is never shown as another format's, nor lost to a name that reads as none."""
    original = make_document(file_name="notes.txt", mime_type=None, data=b"readable")
    renamed = make_document(file_name=name, mime_type=mime, data=b"readable")

    ctx = await edit_stored(
        boot,
        sent(make_update, 10, "first", document=original),
        handle_document,
        sent(make_update, 10, "second", edit=1, document=renamed),
    )

    (record,) = entry_of(ctx).additional_kwargs["documents"]
    assert (record["status"], record["text"], record["file_name"]) == ("extracted", "readable", "notes.txt")


async def test_a_correction_while_transcription_is_off_keeps_the_transcript(boot, make_update, make_voice, monkeypatch):
    """A feature turned off since says nothing of what the same file gave before."""
    transcribe(await boot(), monkeypatch, json_response("words"))
    first, corrected = (make_voice(kind="audio", mime_type=mime) for mime in ("audio/ogg", "audio/mpeg"))
    ctx = await edit_stored(
        boot, sent(make_update, 10, "a", audio=first), handle_audio, sent(make_update, 10, "b", edit=1, audio=first)
    )
    ctx.settings.transcription_base_url = ""

    await handle_edited_message(sent(make_update, 10, "c", edit=2, audio=corrected), handler(ctx))

    (record,) = entry_of(ctx).additional_kwargs["audio"]
    assert (record["status"], record["transcript"]) == ("transcribed", "words")


async def test_a_still_does_not_replace_the_frames_sampled_before(boot, make_update, make_animation, monkeypatch):
    """The same GIF loaded again, its download failing, falls back to its preview: less than it already shows."""
    (await boot()).settings.default_model_vision = True
    monkeypatch.setattr(gifs_module, "find_ffmpeg", lambda settings: "ffmpeg")
    monkeypatch.setattr(gifs_module, "extract_frames", lambda data, duration, **kwargs: ["QUJD", "REVG"])
    original, corrected = make_animation(duration=3), make_animation(duration=4, fail=True)

    ctx = await edit_stored(
        boot,
        sent(make_update, 10, "first", animation=original),
        handle_animation,
        sent(make_update, 10, "second", edit=1, animation=corrected),
    )

    (record,) = entry_of(ctx).additional_kwargs["images"]
    assert record["frames"] == ["QUJD", "REVG"] and not record.get("still")


def test_a_description_of_a_still_comes_back_as_one():
    """What says that a description saw no motion returns with it."""
    from sector_ai.images import without_pixels

    before = {"type": "gif", "id": "a", "description": "A cat.", "still": True, "still_reason": "download failed"}

    assert without_pixels({"type": "gif", "id": "a", "frames": ["QUJD"], "described": before}) == before


@pytest.mark.parametrize("outcome", ["described", "failed", "skipped", "detached"])
async def test_a_gifs_description_stays_until_another_replaces_it(
    boot, make_update, make_animation, fake_model, monkeypatch, outcome
):
    """The same GIF sampled again for a correction keeps its description until its new frames are described."""
    import sector_ai.images as images_module

    settings = (await boot()).settings
    settings.default_model_vision, settings.vision_model = False, "eyes"
    monkeypatch.setattr(gifs_module, "find_ffmpeg", lambda settings: "ffmpeg")
    monkeypatch.setattr(gifs_module, "extract_frames", lambda data, duration, **kwargs: ["QUJD", "REVG"])
    original, corrected = make_animation(duration=3), make_animation(duration=4)
    ctx = await edit_stored(
        boot,
        sent(make_update, 10, "first", animation=original),
        handle_animation,
        sent(make_update, 10, "second", edit=1, animation=original),
    )
    monkeypatch.setattr(ctx, "create_model", lambda name: fake_model("A cat."))
    await images_module.describe_pending_images(ctx)
    (before,) = entry_of(ctx).additional_kwargs["images"]
    assert before["description"] == "A cat."

    await handle_edited_message(sent(make_update, 10, "third", edit=2, animation=corrected), handler(ctx))
    # A caption edit meanwhile loads nothing, and loses nothing either.
    await handle_edited_message(sent(make_update, 10, "fourth", edit=3, animation=corrected), handler(ctx))
    (pending,) = entry_of(ctx).additional_kwargs["images"]
    assert pending["frames"] == ["QUJD", "REVG"] and "description" not in pending

    if outcome == "detached":
        assert images_module._detached(pending) == before
        return
    if outcome == "skipped":
        monkeypatch.setattr(images_module, "DESCRIBE_MAX_PER_TURN", 1)
        ctx.chat_message_history.append(
            HumanMessage("newer", additional_kwargs={"images": [{"type": "gif", "id": "n", "frames": ["QUJD"]}]})
        )

    def model(name):
        if outcome == "failed":
            raise RuntimeError("the vision model is down")
        return fake_model("A dog.")

    monkeypatch.setattr(ctx, "create_model", model)
    await images_module.describe_pending_images(ctx)

    (after,) = ctx.chat_message_history[0].additional_kwargs["images"]
    if outcome == "described":
        assert (after["description"], after["duration"], "described" in after) == ("A dog.", 4, False)
    else:
        assert after == before


async def test_a_kept_gif_remembers_the_size_measured_since(boot, make_update, make_animation, monkeypatch):
    """A GIF found over its limit by a load that gave nothing better is not downloaded again for its next preview."""
    settings = (await boot()).settings
    settings.default_model_vision = True
    settings.gif_max_bytes = 4
    monkeypatch.setattr(gifs_module, "find_ffmpeg", lambda settings: "ffmpeg")  # Nothing is downloaded without one.

    def version(thumb, size, **fields):
        gif = make_animation(file_size=size, data=b"over the limit", **fields)
        gif.thumbnail.file_unique_id = thumb
        return gif

    declared, measured, again = (
        version("one", 4096),
        version("two", None, thumbnail_fail=True),
        version("three", None),
    )
    await edit_stored(
        boot,
        sent(make_update, 10, "first", animation=declared),
        handle_animation,
        sent(make_update, 10, "second", edit=1, animation=measured),
        sent(make_update, 10, "third", edit=2, animation=again),
    )

    assert (len(measured.downloads), len(again.downloads), len(again.thumbnail.downloads)) == (1, 0, 1)


async def test_a_correction_cut_short_is_tried_again_with_a_siblings(boot, make_update, make_document, monkeypatch):
    """While a turn loads, the text kept for a correction that did not finish does not pass for the corrected file's."""
    import sector_ai.documents as documents_module

    ctx = await boot()
    monkeypatch.setattr(documents_module, "DOCUMENT_LOAD_TIMEOUT", 0.2)
    edits = {}
    original = make_document(file_unique_id="d", file_name="d.txt", mime_type=None, data=b"readable")
    stalled = make_document(file_unique_id="d", file_name="d.pdf", mime_type=None)
    final = make_document(file_unique_id="d", file_name="d.pdf", mime_type=None, data=b"readable")
    siblings = [make_document(file_unique_id=f"s{n}", file_name="s.txt", mime_type=None, data=b"s") for n in range(2)]

    async def stall(**kwargs):
        # The batch under way keeps its bound; the next one has the time to parse a PDF.
        monkeypatch.setattr(documents_module, "DOCUMENT_LOAD_TIMEOUT", 60)
        edits[10] = sent(make_update, 10, "c", edit=2, document=final).edited_message
        edits[11] = sent(make_update, 11, None, edit=1, document=siblings[1]).edited_message
        await asyncio.Future()

    stalled.get_file = stall
    edited_while(siblings[0], edits, sent(make_update, 10, "b", edit=1, document=stalled).edited_message)
    messages = [
        sent(make_update, 10 + n, None, document=file).message for n, file in enumerate((original, siblings[0]))
    ]

    _, _, records = await agent_module._load_turn_media(ctx.settings, edits, messages, album=True)

    assert [(record["file_name"], record["status"]) for record in records] == [
        ("d.txt", "extracted"),
        ("s.txt", "extracted"),
    ]
    assert len(final.downloads) == 1  # Tried, though it is no PDF after all: the text stays what it was read as.


async def test_a_stored_gifs_new_preview_is_loaded(boot, make_update, make_animation):
    """An edit that changes only a stored GIF's preview is a change, and shows the new one (#49 case 12)."""
    (await boot()).settings.gif_max_frames = 0
    (await boot()).settings.default_model_vision = True
    original, previewed = (make_animation(thumbnail_data=data) for data in (b"old", b"new"))
    previewed.thumbnail.file_unique_id = "thumb-2"

    ctx = await edit_stored(
        boot,
        sent(make_update, 10, "look", animation=original),
        handle_animation,
        # A first edit, so that the second is compared with a receipt read back.
        sent(make_update, 10, "look here", edit=1, animation=original),
        sent(make_update, 10, "look here", edit=2, animation=previewed),
    )

    (image,) = entry_of(ctx).additional_kwargs["images"]
    assert image["frames"] == [base64.b64encode(b"new").decode()]
    assert len(original.thumbnail.downloads) == 1


async def test_renaming_a_stored_document_reads_it_as_its_new_name_says(boot, make_update, make_document):
    """``file.bin`` renamed ``file.txt`` is a text file now, its bytes and caption the same (#49 case 13)."""
    original = make_document(file_name="file.bin", mime_type=None, data=b"readable")
    renamed = make_document(file_name="file.txt", mime_type=None, data=b"readable")

    ctx = await edit_stored(
        boot,
        sent(make_update, 10, "read", document=original),
        handle_document,
        sent(make_update, 10, "read", edit=1, document=original),
        sent(make_update, 10, "read", edit=2, document=renamed),
    )

    (record,) = entry_of(ctx).additional_kwargs["documents"]
    assert (record["status"], record.get("text"), record["file_name"]) == ("extracted", "readable", "file.txt")


async def test_correcting_a_stored_audios_mime_type_transcribes_it(boot, make_update, make_voice, monkeypatch):
    """A transcription that failed under the wrong MIME type is tried again under the corrected one (#49 case 16)."""
    import httpx2

    requests = transcribe(await boot(), monkeypatch, httpx2.Response(400), json_response("words"))
    wrong, corrected = (
        make_voice(kind="audio", file_unique_id="song", mime_type=mime, file_name="song.mp3")
        for mime in ("audio/ogg", "audio/mpeg")
    )

    ctx = await edit_stored(
        boot,
        sent(make_update, 10, "listen", audio=wrong),
        handle_audio,
        sent(make_update, 10, "listen again", edit=1, audio=corrected),
    )

    (record,) = entry_of(ctx).additional_kwargs["audio"]
    assert (record["status"], record.get("transcript"), len(requests)) == ("transcribed", "words", 2)


async def test_withdrawing_a_stored_documents_size_reads_it(boot, make_update, make_document):
    """A stored file refused for the size it declared is read once an edit withdraws that size (#49 case 19)."""
    (await boot()).settings.document_max_bytes = 100
    declared, withdrawn = (make_document(file_size=size, data=b"readable") for size in (4096, None))

    ctx = await edit_stored(
        boot,
        sent(make_update, 10, "read", document=declared),
        handle_document,
        sent(make_update, 10, "read this", edit=1, document=withdrawn),
    )

    (record,) = entry_of(ctx).additional_kwargs["documents"]
    assert (record["status"], record.get("text")) == ("extracted", "readable")
    assert (declared.downloads, withdrawn.downloads) == ([], ["doc-1"])


@pytest.mark.parametrize("first", ["ran-out-of-time", "failed"])
async def test_a_stored_file_is_tried_again_only_if_its_loading_never_ended(
    boot, make_update, make_document, monkeypatch, first
):
    """As while a turn loads: a file its time bound cut short loads with an edit; one that failed is not tried twice."""
    import sector_ai.documents as documents_module

    monkeypatch.setattr(documents_module, "DOCUMENT_LOAD_TIMEOUT", 0.1)
    original, edited = make_document(fail=True), make_document(data=b"readable")
    if first == "ran-out-of-time":

        async def stall(**kwargs):
            await asyncio.Future()

        original.get_file = stall

    ctx = await edit_stored(
        boot,
        sent(make_update, 10, "read", document=original),
        handle_document,
        sent(make_update, 10, "read this", edit=1, document=edited),
    )

    (record,) = entry_of(ctx).additional_kwargs["documents"]
    expected = ("extracted", None) if first == "ran-out-of-time" else ("failed", "download failed")
    assert (record["status"], record.get("error")) == expected
    assert len(edited.downloads) == (first == "ran-out-of-time")


@pytest.mark.parametrize("limits", ["kept", "lowered"])
@pytest.mark.parametrize("kind", ["photo", "gif", "document", "audio"])
async def test_a_caption_edit_of_a_stored_message_loads_nothing(
    boot, make_update, make_photo, make_animation, make_document, make_voice, monkeypatch, kind, limits
):
    """A caption edit keeps what a stored message loaded, its handle refreshed, also once the limits were lowered.

    The event does not say the attachment was replaced, and the same version
    delivered again is no change.
    """
    settings = (await boot()).settings
    settings.default_model_vision = True
    settings.gif_max_frames = 0
    requests = transcribe(await boot(), monkeypatch, *[json_response("words")] * 3)
    make, handle, field, name, loaded = {
        "photo": (make_photo, handle_photo, "photos", "images", "data"),
        "gif": (make_animation, handle_animation, "animation", "images", "frames"),
        "document": (make_document, handle_document, "document", "documents", "text"),
        "audio": (make_voice, handle_audio, "voice", "audio", "transcript"),
    }[kind]
    files = [make() for _ in range(3)]
    for number, file in enumerate(files):
        file.file_id = f"handle-{number}"
    original, edit, again = (
        sent(make_update, 10, caption, edit=number, **{field: [file] if kind == "photo" else file})
        for number, (caption, file) in enumerate(zip(("first", "second", "second"), files, strict=True))
    )
    ctx = await boot()
    await bind_update(ctx, original)
    ctx.chat_autoreply_mode = False
    await handle(original, handler(ctx))
    (before,) = entry_of(ctx).additional_kwargs[name]
    if limits == "lowered":
        settings.gif_max_bytes = settings.document_max_bytes = settings.transcription_max_bytes = 1
    ctx = await boot()
    for update in (edit, again):
        await handle_edited_message(update, handler(ctx))
    await bind_update(ctx, again)

    entry, event = ctx.chat_message_history  # One correction: the version delivered again is none.
    (after,) = entry.additional_kwargs[name]
    assert "second" in entry.content and before[loaded] == after[loaded]
    assert after["file_id"] == "handle-1" and "_replaced" not in event.content
    downloads = [file.thumbnail.downloads if kind == "gif" else file.downloads for file in files]
    assert [len(item) for item in downloads] == [1, 0, 0] and len(requests) == (kind == "audio")


async def test_a_record_saved_before_sources_were_kept_is_kept_by_its_file(boot, make_update, make_animation):
    """After an upgrade a caption edit loads nothing for an older record, which cannot say what it was loaded from."""
    original, edited = make_animation(), make_animation(file_size=4096)
    ctx = await boot()
    ctx.chat_autoreply_mode = False
    update = sent(make_update, 10, "first", animation=original)
    await bind_update(ctx, update)
    record = {"type": "gif", "id": "anim-1", "width": 480, "height": 270, "duration": 2.0, "status": "detached"}
    ctx.save_user_message(update.message, images=[record])

    await handle_edited_message(sent(make_update, 10, "second", edit=1, animation=edited), handler(ctx))

    assert entry_of(ctx).additional_kwargs["images"] == [record]
    assert edited.downloads + edited.thumbnail.downloads == []


async def store_record(boot, update, **records):
    """``update``'s message as an earlier release stored it: with these records, whatever the loaders make now."""
    ctx = await boot()
    ctx.chat_autoreply_mode = False
    await bind_update(ctx, update)
    ctx.save_user_message(update.effective_message, **records)
    await persist(ctx)
    ctx = await boot()
    await bind_update(ctx, update)
    return ctx


async def test_a_document_read_by_2_4_0_keeps_its_text(boot, make_update, make_document):
    """2.4.0 kept the size it downloaded as ``size`` alone: for a file it read, that is a size measured."""
    (await boot()).settings.document_max_bytes = 10
    unstated = make_document(file_size=None, data=b"x" * 50)
    record = {
        **{"type": "document", "format": "text", "id": "doc-1", "file_id": "old", "file_name": "notes.txt"},
        **{"mime_type": "text/plain", "size": 50, "status": "extracted", "characters": 4, "text": "read"},
    }
    ctx = await store_record(boot, sent(make_update, 10, "first", document=make_document()), documents=[record])

    await handle_edited_message(sent(make_update, 10, "second", edit=1, document=unstated), handler(ctx))

    (after,) = entry_of(ctx).additional_kwargs["documents"]
    assert (after["status"], after.get("text"), after["size"]) == ("extracted", "read", 50)
    assert unstated.downloads == []


async def test_an_older_voice_record_is_not_an_audio_files(boot, make_update, make_voice, monkeypatch):
    """An older record is kept for the same kind of file only: a voice note edited into an audio file is loaded."""
    requests = transcribe(await boot(), monkeypatch, json_response("new words"))
    record = {"type": "voice", "id": "same", "status": "transcribed", "transcript": "old words"}
    voice = sent(make_update, 10, "first", voice=make_voice(file_unique_id="same"))
    audio = make_voice(kind="audio", file_unique_id="same", mime_type="audio/mpeg", file_name="song.mp3")
    ctx = await store_record(boot, voice, audios=[record])

    await handle_edited_message(sent(make_update, 10, "second", edit=1, audio=audio), handler(ctx))

    (after,) = entry_of(ctx).additional_kwargs["audio"]
    assert (after["type"], after["transcript"], len(requests)) == ("audio", "new words", 1)


@pytest.mark.parametrize("state", ["attached", "detached"])
async def test_a_new_preview_changes_nothing_of_a_gif_shown_by_its_frames(
    boot, make_update, make_animation, monkeypatch, state
):
    """A GIF whose frames were sampled never showed its preview: a new one loads nothing, and attaches nothing again."""
    (await boot()).settings.default_model_vision = True
    monkeypatch.setattr(gifs_module, "find_ffmpeg", lambda settings: "ffmpeg")
    monkeypatch.setattr(gifs_module, "extract_frames", lambda data, duration, **kwargs: ["QUJD", "REVG"])
    original, previewed = make_animation(), make_animation()
    previewed.thumbnail.file_unique_id = "thumb-2"
    update = sent(make_update, 10, "first", animation=original)
    ctx = await boot()
    ctx.chat_autoreply_mode = False
    await bind_update(ctx, update)
    await handle_animation(update, handler(ctx))
    if state == "detached":
        from sector_ai.images import _detached, message_images, with_images

        (entry,) = ctx.chat_message_history
        ctx.chat_message_history[0] = with_images(entry, [_detached(image) for image in message_images(entry)])

    await handle_edited_message(sent(make_update, 10, "second", edit=1, animation=previewed), handler(ctx))

    (image,) = entry_of(ctx).additional_kwargs["images"]
    assert (image.get("frames"), image.get("status")) == (
        (["QUJD", "REVG"], None) if state == "attached" else (None, "detached")
    )
    assert previewed.downloads + previewed.thumbnail.downloads == []
    # Nor is that preview alone another version, for an unsent answer to restart on, whatever history holds.
    unseen = make_animation()
    unseen.thumbnail.file_unique_id = "thumb-3"
    again = sent(make_update, 10, "second", edit=2, animation=unseen)
    assert _edit_status(again, ctx, _edit_version(again)) == "advance"
    ctx.chat_message_history.clear()
    assert _edit_status(again, ctx, _edit_version(again)) == "advance"


@pytest.mark.parametrize("kind", ["photo", "gif", "document", "audio"])
async def test_a_size_already_measured_is_no_change(
    boot, make_update, make_photo, make_animation, make_document, make_voice, monkeypatch, kind
):
    """Once a file was downloaded, no size a version declares makes it another version, also once history dropped it.

    An edit overstates the size of a file already loaded; the next states it
    correctly: no change, though the message has left history since.
    """
    settings = (await boot()).settings
    settings.default_model_vision = True
    settings.document_max_bytes = settings.gif_max_bytes = settings.transcription_max_bytes = 10 * 1024 * 1024
    monkeypatch.setattr(gifs_module, "find_ffmpeg", lambda settings: "ffmpeg")
    monkeypatch.setattr(gifs_module, "extract_frames", lambda data, duration, **kwargs: ["QUJD"])
    transcribe(await boot(), monkeypatch, json_response("words"))
    make, handle, field = {
        "photo": (make_photo, handle_photo, "photos"),
        "gif": (make_animation, handle_animation, "animation"),
        "document": (make_document, handle_document, "document"),
        "audio": (make_voice, handle_audio, "voice"),
    }[kind]

    def version(caption, size, edit=0):
        file = make(file_size=size)
        return sent(make_update, 10, caption, edit=edit, **{field: [file] if kind == "photo" else file})

    original, overstated = version("first", 1024), version("second", 11 * 1024 * 1024, edit=1)
    ctx = await edit_stored(boot, original, handle, overstated)
    corrected, again = version("second", 1024, edit=2), version("second", 1024, edit=3)

    assert _edit_status(corrected, ctx, _edit_version(corrected)) == "advance"
    ctx.chat_message_history.clear()
    await handle_edited_message(corrected, handler(ctx))
    assert ctx.chat_message_history == []  # Advanced, without the message to look at.
    overstated_again = version("second", 11 * 1024 * 1024, edit=3)
    assert _edit_status(overstated_again, ctx, _edit_version(overstated_again)) == "advance"
    assert _edit_status(again, ctx, _edit_version(again)) == "advance"


async def test_a_retry_that_runs_out_of_time_again_replaced_nothing(boot, make_update, make_document, monkeypatch):
    """The correction says what the user changed: trying an unfinished file again is not a file replaced."""
    import sector_ai.documents as documents_module

    monkeypatch.setattr(documents_module, "DOCUMENT_LOAD_TIMEOUT", 0.05)
    files = [make_document(), make_document(), make_document(file_unique_id="other", data=b"other")]

    async def stall(**kwargs):
        await asyncio.Future()

    files[0].get_file = files[1].get_file = stall
    ctx = await edit_stored(
        boot,
        sent(make_update, 10, "first", document=files[0]),
        handle_document,
        sent(make_update, 10, "second", edit=1, document=files[1]),
        sent(make_update, 10, "third", edit=2, document=files[2]),
    )

    retried, replaced = [item.content for item in ctx.chat_message_history if item.name == "telegram_event"]
    assert "document_replaced" not in retried and "document_replaced" in replaced


def status_of(ctx, update):
    return _edit_status(update, ctx, _edit_version(update))


async def test_a_size_stated_since_is_a_change_only_across_a_limit(boot, make_update, make_document):
    """An edit is compared as its loader would see it: by the outcome of the limit, not by the number declared."""
    (await boot()).settings.document_max_bytes = 100

    def version(size, edit=0):
        # Its download fails, so nothing ever measured it.
        return sent(make_update, 10, "read", edit=edit, document=make_document(file_size=size, fail=True))

    ctx = await edit_stored(boot, version(None), handle_document, version(None, edit=1))

    assert status_of(ctx, version(50, edit=2)) == "advance"
    assert status_of(ctx, version(4096, edit=2)) == "changed"


async def test_withdrawing_the_size_of_the_rendition_stored_is_a_change(boot, make_update, make_photo):
    """A stored photo refused for its declared size is tried once an edit withdraws only that, its largest rendition as before."""
    settings = (await boot()).settings
    settings.default_model_vision = True
    settings.image_max_side = 1280
    over = 11 * 1024 * 1024

    def photo(size, edit=0):
        loaded = make_photo(file_unique_id="fits", file_size=size, data=b"pixels")
        largest = make_photo(file_unique_id="largest", file_size=over, width=2560, height=1920)
        return sent(make_update, 10, "look", edit=edit, photos=[loaded, largest]), loaded

    (original, refused), (edit, loaded) = photo(over), photo(None, edit=2)
    recorded, _ = photo(over, edit=1)

    ctx = await edit_stored(boot, original, handle_photo, recorded, edit)

    (image,) = entry_of(ctx).additional_kwargs["images"]
    assert image["id"] == "fits" and image.get("data")
    assert (refused.downloads, loaded.downloads) == ([], ["fits"])


@pytest.mark.parametrize("max_side", [320, 1280, 2560])
async def test_only_the_rendition_stored_decides_whatever_would_be_selected_now(
    boot, make_update, make_photo, max_side
):
    """A stored photo is compared by the rendition it holds: no other one's size counts, selected now or not."""
    settings = (await boot()).settings
    settings.default_model_vision = True
    settings.image_max_side = 1280
    over = 11 * 1024 * 1024

    def photo(small, large, edit=0):
        sizes = [
            make_photo(file_unique_id="small", file_size=small, width=320, height=240),
            make_photo(file_unique_id="held"),
            make_photo(file_unique_id="large", file_size=large, width=2560, height=1920),
        ]
        return sent(make_update, 10, "look", edit=edit, photos=sizes)

    ctx = await edit_stored(boot, photo(1024, 1024), handle_photo, photo(1024, 1024, edit=1))
    settings.image_max_side = max_side

    assert status_of(ctx, photo(over, over, edit=2)) == "advance"


async def test_a_photo_that_failed_is_unchanged_whatever_would_be_selected_now(boot, make_update, make_photo):
    """The same version delivered again spends no restart, though the bot would now choose another rendition."""
    settings = (await boot()).settings
    settings.default_model_vision = True
    settings.image_max_side = 1280

    def photo(edit=0):
        sizes = [make_photo(file_unique_id="small", width=320, height=240), make_photo(file_unique_id="a", fail=True)]
        return sent(make_update, 10, "look", edit=edit, photos=sizes)

    ctx = await edit_stored(boot, photo(), handle_photo, photo(edit=1))
    settings.image_max_side = 320

    assert status_of(ctx, photo(edit=2)) == "advance"


async def test_a_stored_photo_that_failed_is_not_tried_again_for_a_setting(boot, make_update, make_photo):
    """A caption edit changes nothing of a failed photo, though ``image_max_side`` would select another rendition now."""
    settings = (await boot()).settings
    settings.default_model_vision = True
    settings.image_max_side = 1280
    small, failed = make_photo(file_unique_id="small", width=320, height=240), make_photo(fail=True)
    ctx = await boot()
    ctx.chat_autoreply_mode = False
    original = sent(make_update, 10, "first", photos=[small, failed])
    await bind_update(ctx, original)
    await handle_photo(original, handler(ctx))
    settings.image_max_side = 320

    await handle_edited_message(sent(make_update, 10, "second", edit=1, photos=[small, failed]), handler(ctx))

    entry, event = ctx.chat_message_history
    assert entry.additional_kwargs["images"][0]["error"] == "download failed" and small.downloads == []
    assert "photo_replaced" not in event.content


async def test_a_resized_preview_changes_nothing_of_a_gif_shown_by_its_frames(
    boot, make_update, make_animation, monkeypatch
):
    """A GIF sent as a file states no size of its own: its preview's, which stands in for it, changes nothing sampled."""
    (await boot()).settings.default_model_vision = True
    monkeypatch.setattr(gifs_module, "find_ffmpeg", lambda settings: "ffmpeg")
    monkeypatch.setattr(gifs_module, "extract_frames", lambda data, duration, **kwargs: ["QUJD", "REVG"])
    original, resized = (make_animation(mime_type="image/gif", width=None, height=None) for _ in range(2))
    resized.thumbnail.width, resized.thumbnail.height = 160, 90

    ctx = await edit_stored(
        boot,
        sent(make_update, 10, "look", document=original),
        handle_document,
        sent(make_update, 10, "look here", edit=1, document=original),
    )

    assert status_of(ctx, sent(make_update, 10, "look here", edit=2, document=resized)) == "advance"


@pytest.mark.parametrize("kind", ["gif", "audio"])
async def test_what_is_never_loaded_is_unchanged_while_its_file_is(boot, make_update, make_animation, make_voice, kind):
    """With image input or transcription off, how a file would load never took effect: correcting it is no change."""
    settings = (await boot()).settings
    settings.default_model_vision, settings.vision_model = False, ""
    settings.transcription_base_url = ""
    if kind == "gif":
        first, corrected = make_animation(), make_animation()
        corrected.thumbnail.file_unique_id = "thumb-2"
        field, handle = "animation", handle_animation
    else:
        first, corrected = (make_voice(kind="audio", mime_type=mime) for mime in ("audio/ogg", "audio/mpeg"))
        field, handle = "audio", handle_audio

    ctx = await edit_stored(
        boot,
        sent(make_update, 10, "here", **{field: first}),
        handle,
        sent(make_update, 10, "here it is", edit=1, **{field: first}),
    )

    assert status_of(ctx, sent(make_update, 10, "here it is", edit=2, **{field: corrected})) == "advance"


async def test_an_album_item_is_compared_with_its_own_record(boot, make_update, make_document):
    """The same file twice in an album: the copy that loaded says nothing of the one refused for its size."""
    settings = (await boot()).settings
    settings.document_max_bytes = 100
    settings.album_wait = 0
    ctx = await boot()
    ctx.chat_autoreply_mode = False
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)

    def copy(message_id, caption, size, edit=0):
        file = make_document(file_size=size, data=b"readable")
        return sent(make_update, message_id, caption, edit=edit, album="group", document=file)

    items = [copy(10, "one", 8), copy(11, "two", 4096)]
    await bind_update(ctx, items[0])
    for item in items:
        await handle_document(item, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    for edit in (copy(11, "corrected", 4096, edit=1), copy(11, "corrected", None, edit=2)):
        await handle_edited_message(edit, handler(ctx))

    records = entry_of(ctx).additional_kwargs["documents"]
    assert [record["status"] for record in records] == ["extracted", "extracted"]


async def test_a_receipt_from_an_earlier_release_misses_no_rename(boot, make_update, make_document):
    """A receipt tells the text and the file only; how the file loads is compared with the stored record itself."""
    record = {"type": "document", "id": "doc-1", "file_name": "file.bin", "size": 8, "status": "unsupported"}
    original = make_document(file_name="file.bin", mime_type=None)
    renamed = make_document(file_name="file.txt", mime_type=None, data=b"readable")
    first = sent(make_update, 10, "read", edit=1, document=original)
    ctx = await store_record(boot, sent(make_update, 10, "read", document=original), documents=[record])
    ctx.record_edit_version(10, {"at": "2020-01-01T00:00:00Z", "sequence": 1, "digest": _edit_version(first)["digest"]})

    await handle_edited_message(sent(make_update, 10, "read", edit=2, document=renamed), handler(ctx))

    assert entry_of(ctx).additional_kwargs["documents"][0].get("text") == "readable"


async def test_removing_the_caption_of_a_dropped_album_document_restarts_the_answer(
    boot, make_update, make_document, monkeypatch
):
    """An album file's caption removed after history dropped the file still corrects the album (#49 case 2).

    The album was decided against; a late item of it mentioning the bot is
    being answered, and the history cap dropped the first file's entry. The
    edit is recorded, and the unsent answer restarts: one answer.
    """
    ctx = await boot(*(["Answer"] * 10))
    ctx.settings.album_wait = 0
    ctx.settings.debounce_max_restarts = 3
    ctx.settings.agent_tools_enabled = False
    ctx.settings.compaction_max_messages = 1
    judge(monkeypatch, lambda message_id, history: False)
    held = []
    ctx.application.create_task = lambda coro, **kwargs: held.append(coro)
    files = [make_document(file_unique_id=name) for name in ("first", "late")]
    album = sent(make_update, 10, "old description", album="group", document=files[0])
    await bind_update(ctx, album)
    await handle_document(album, handler(ctx))
    await asyncio.wait_for(held.pop(), 10)
    entered, release = hold_first_answer(monkeypatch, keep_lock=True)
    late = sent(make_update, 12, "@testbot explain this", album="group", document=files[1])
    tasks = [asyncio.create_task(handle_document(late, handler(ctx)))]
    await asyncio.wait_for(entered.wait(), 5)
    assert message_ids(ctx.chat_message_history) == [12]  # The album's entry, dropped.
    removed = sent(make_update, 10, None, edit=1, album="group", document=files[0])
    tasks.append(asyncio.create_task(handle_edited_message(removed, handler(ctx))))
    await until(lambda: any(turn.filed_update is removed for turn in ctx.conversation_data["turns"]))
    await settle_loop()
    restarted = restarts_of(ctx)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)

    assert restarted and ctx.is_processed(removed)
    assert late.message.shown() + removed.effective_message.shown() == ["Answer"]
