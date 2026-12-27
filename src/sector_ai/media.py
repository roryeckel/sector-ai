"""The one way loaded media is reused: while a turn loads, and for an edit of a stored message.

An edit may leave an attachment as it was, or change only what its loader
never reads (its caption, a refreshed ``file_id``). Loading it again would
download, extract or transcribe the same bytes twice, and could lose what
loaded the first time. Every path asks here, one message at a time, whether
the record that message already has still holds:

* A message's record is compared with that same message as edited now, never
  with another item of its album: two items swapping files are two changes.
* They are compared by what their loader takes from a message (its *source*:
  ``photo_source``, ``animation_source``, ``audio_source``,
  ``document_source``) as it takes effect now (its *inputs*, ``*_inputs``):
  each limit by its outcome, not by the size declared.
* Once the bytes were downloaded, their size is known (``measured_size``), and
  decides every limit whatever a version declares. It outlives the record: a
  file loaded again for another reason is never judged by a declaration.

The same comparison tells whether an edit of the same file is a change at all
(``loads_as``): against the record itself, so nothing else has to keep what the
record knows.
"""

from dataclasses import dataclass

from .audio import audio_inputs, audio_record, audio_source, load_audios
from .documents import (
    document_inputs,
    document_record,
    document_source,
    is_skill_import_document,
    is_skill_import_placeholder,
    load_documents,
)
from .errors import StoreStopped
from .gifs import animation_inputs, animation_record, animation_source, load_animations, record_data
from .images import (
    awaits_room,
    described_record,
    image_mode,
    image_record,
    load_photos,
    photo_inputs,
    photo_rendition,
    photo_source,
)
from .logging_utils import unexpected_error_reason

#: Per kind, its loader's inputs from a source, each as it takes effect.
_INPUTS = {"photo": photo_inputs, "gif": animation_inputs, "audio": audio_inputs, "document": document_inputs}
#: What a record states of the message itself: the current version's, whatever was loaded.
#: Everything else in a record is what its load, or the conversation since, made of it.
_METADATA = frozenset(
    {
        "type",
        "id",
        "file_id",
        "width",
        "height",
        "duration",
        "mime_type",
        "file_name",
        "format",
        "size",
        "source",
        "still_photo",
        "has_protected_content",
        "edited_at",
    }
)
#: A batch-wide load bound ran out before the item's loading ended: not a failure of the item itself.
_BATCH_TIMEOUTS = frozenset({"document load timed out", "media load timed out"})


@dataclass(frozen=True)
class Version:
    """What a message's attachment loads as: its kind, its metadata-only record and what its loader takes from it."""

    kind: str
    record: dict
    source: dict


@dataclass(frozen=True)
class Item:
    """One message's loaded attachment."""

    record: dict
    #: The message holds another attachment than its record was made from, or the same one to be loaded otherwise.
    replaced: bool = True
    #: Its loader itself raised, so its own loading never ended: not a record to reuse.
    broken: bool = False

    @property
    def ended(self) -> bool:
        """Whether loading it came to an end: an item that did is not tried again as it is."""
        return not self.broken and _attempted(self.record)


def media_version(message, settings, rendition: str | None = None) -> Version | None:
    """What a message's attachment loads as (photo, gif, audio or document), or None if nothing of it loads.

    ``rendition``: the one of a photo's to take, by its ID, if the photo has it.
    """
    size = photo_rendition(message, settings, rendition)
    if size is not None:
        return Version("photo", image_record(size, message), photo_source(size))
    if record := animation_record(message):
        return Version("gif", record, animation_source(message))
    if record := audio_record(message):
        return Version("audio", record, audio_source(message))
    if record := document_record(message):
        return Version("document", record, document_source(record))
    return None


def _record_kind(record: dict) -> str | None:
    """The kind a saved record is of; None for an album slot that holds no media."""
    kind = record.get("type")
    if kind is None:
        return "photo"
    return "audio" if kind in ("voice", "audio") else kind if kind in _INPUTS else None


def _same_file(stored: dict, record: dict) -> bool:
    """Whether a saved record is of the file a metadata-only one names: the same ID, sent as the same thing."""
    return stored.get("type") == record.get("type") and stored.get("id") == record.get("id")


def _attempted(record: dict) -> bool:
    """Whether an item's loading was done for it: it loaded, or failed itself.

    Not one never tried, or cut short by its batch's time bound: that is
    loaded again, while one that ended is never loaded twice.
    """
    return record.get("status") != "pending" and record.get("error") not in _BATCH_TIMEOUTS


def _known_size(record: dict) -> int | None:
    """The size a record's load downloaded, if it did.

    2.4.0 kept that of a document it read as its ``size`` alone.
    """
    if record.get("measured_size") is None and record.get("type") == "document" and record.get("status") == "extracted":
        return record.get("size")
    return record.get("measured_size")


def _unchanged(stored: dict | None, version: Version, settings) -> bool:
    """Whether a message's attachment loads as the one its record was made from.

    A record saved before sources were kept says too little to compare: its
    file is all there is to go by. So it is of one never loaded, its feature off.
    """
    if not stored or ("still_photo" in stored and stored["still_photo"] != version.record.get("still_photo")):
        return False
    if stored.get("has_protected_content") != version.record.get("has_protected_content"):
        return False
    source = document_source(stored) if version.kind == "document" else stored.get("source")
    if not isinstance(source, dict) or stored.get("status") == "unavailable":
        # Nothing was loaded of an unavailable one: how it would load never took effect.
        # Older audio records may carry a transcript without a file identity.
        unnamed = version.kind == "audio" and not stored.get("id") and stored.get("type") == version.record["type"]
        return unnamed or _same_file(stored, version.record)
    if _record_kind(stored) != version.kind:
        return False
    before, now = (_INPUTS[version.kind](item, settings, _known_size(stored)) for item in (source, version.source))
    if stored.get("sampled_frames"):
        # Shown by its own frames, so its preview never took effect, nor the
        # size stated for it: the preview's, for a GIF sent as a file.
        unused = dict.fromkeys(("thumbnail", "width", "height"))
        before, now = ({**inputs, **unused} for inputs in (before, now))
    return before == now


def unloaded_record(message, settings) -> dict | None:
    """A message's attachment as a record nothing was loaded for yet, to compare another version with (``loads_as``)."""
    version = media_version(message, settings)
    return version and _record(version)


def loads_as(record: dict | None, message, settings) -> bool:
    """Whether ``message``, a version with the same file, loads as the one ``record`` was made from.

    Also without a record to compare with, or if nothing of the message
    loads: its text and its file are all there is to it then. An uploaded
    SKILL.md never counts as unchanged against a stored record so an old
    extracted copy can never survive as if it were this edit's content.
    """
    if is_skill_import_document(message):
        if record is None:
            return True  # No retained/queued attachment: the matching receipt decides.
        current = document_record(message)
        return current is not None and is_skill_import_placeholder(record) and _same_file(record, current)
    version = media_version(message, settings, record.get("id")) if record else None
    return version is None or _unchanged(record, version, settings)


def _reusable(stored: dict | None, version: Version, settings) -> dict | None:
    """The record a message already has, over its current metadata, if loading it again would load the same.

    What the load set is the load's, the size it measured included, even
    where the current version states none; metadata the loader does not take
    (a refreshed ``file_id``, another name read alike) is the current
    version's. A record saved before sources were kept stays as it is.
    """
    if not _unchanged(stored, version, settings):
        return None
    if version.kind != "document" and not isinstance(stored.get("source"), dict):
        return stored
    return _over(stored, version) if _attempted(stored) else None


def _measured(stored: dict | None, version: Version) -> int | None:
    """The size an earlier load of the same file downloaded, if one did."""
    return _known_size(stored) if stored and stored.get("id") and _same_file(stored, version.record) else None


def _usable(record: dict) -> bool:
    """Whether a record holds something of its file: text, a transcript, pixels or their description."""
    return record.get("status") in ("extracted", "transcribed") or bool(
        record_data(record) or record.get("description")
    )


def _over(stored: dict, version: Version) -> dict:
    """What a record holds of its file, over another version's metadata (``_METADATA``)."""
    record = {**_record(version), **{key: value for key, value in stored.items() if key not in _METADATA}}
    if version.kind == "document" and (known := _known_size(stored)):
        record["size"] = record["measured_size"] = known
    return record


def _settled(record: dict, stored: dict | None, version: Version, settings, *, broken=False) -> Item:
    """An item just loaded. If that got nothing better, the same file keeps the record it had: it holds the same bytes.

    The record stays whole, so what it holds is never said to be read as
    another format, and the next edit tries the correction again. Not a
    photo's: one that held pixels fails only for want of room in its album.
    """
    same = stored and version.kind != "photo" and _same_file(stored, version.record)
    nothing = record.get("status") in ("failed", "unsupported", "unavailable")
    if same and _usable(stored) and (nothing or (record.get("still") and stored.get("sampled_frames"))):
        size = record.get("measured_size")
        return Item(stored if size is None else {**stored, "measured_size": size}, replaced=False)
    if same and record_data(record) and (described := described_record(stored)):
        # Its description stands until its new frames are described, which may fail (``images.without_pixels``).
        record = {**record, "described": described}
    return Item(record, not _unchanged(stored, version, settings), broken)


def load_failure(error: Exception) -> str:
    """Why an attachment could not be loaded, as its marker says: the error is logged under a reference."""
    return unexpected_error_reason(error)


def _record(version: Version) -> dict:
    """A version's metadata-only record, with its source (a document's record states its own)."""
    return version.record if version.kind == "document" else {**version.record, "source": version.source}


def failed_record(version: Version, reason: str) -> dict:
    """An attachment marked as failed to load: its kind's own marker stands in for the media."""
    return {**_record(version), "status": "failed", "error": reason}


async def _load_kind(kind: str, messages, settings, stored, *, retained) -> list[dict]:
    """``messages``, all of one kind, through its loader. ``stored``: per message, what its loader can go by."""
    known = any(item is not None for item in stored)
    if kind == "photo":
        extra = {"kept": stored} if known else {}
        return await load_photos(messages, settings, **extra, **({"retained": retained} if retained else {}))
    extra = {"measured": stored} if known else {}
    if kind == "gif":
        return await load_animations(messages, settings, image_mode(settings), **extra)
    return await (load_audios if kind == "audio" else load_documents)(messages, settings, **extra)


async def load_items(messages, settings, stored=None, *, retained=(), hold_renditions=False) -> list[Item | None]:
    """Each message's attachment as it is now, loading only what ``stored`` does not hold already; None for none.

    ``stored``: per message, the record it already has, if any. Each kind
    loads as one batch. A loader records an item whose loading raises as
    failed, its marker in place of its media, and goes on with the next; one
    that raises anyway fails only the items it was loading. A stopped store
    stops the caller, as anywhere. ``retained``: the other pictures of the
    album, not among ``messages``, whose bytes count toward its limit.
    ``hold_renditions``: a photo stays the rendition its record was made from
    while the message has it, for a stored message: ``image_max_side`` may
    have changed since, and that is no change of the photo. While a turn
    loads, the current version's own choice counts.
    """
    stored = stored or [None] * len(messages)
    items: list[Item | None] = [None] * len(messages)
    batches: dict[str, list] = {}
    for position, (message, old) in enumerate(zip(messages, stored, strict=True)):
        if is_skill_import_document(message):
            record = document_record(message)
            if record is not None:
                same = is_skill_import_placeholder(old) and _same_file(old, record)
                items[position] = Item(record, replaced=not same)
            continue
        version = media_version(message, settings, old.get("id") if old and hold_renditions else None)
        if version is not None:
            kept = _reusable(old, version, settings)
            batches.setdefault(version.kind, []).append((position, message, version, old, kept))
    for kind, batch in batches.items():
        loading = [entry for entry in batch if entry[4] is None or _awaits_room(kind, entry[4])]
        for position, _, _, _, kept in batch:
            if kept is not None:
                items[position] = Item(kept, replaced=False)
        if not loading:
            continue
        if kind == "photo":
            # An album's photos share one size limit: those kept count toward it, in their order.
            loading = batch
        known = [kept if kind == "photo" else _measured(old, version) for _, _, version, old, kept in loading]
        try:
            records = await _load_kind(kind, [entry[1] for entry in loading], settings, known, retained=retained)
            loaded = list(zip(loading, records, strict=True))
        except StoreStopped:
            raise
        except Exception as error:
            reason = load_failure(error)
            for position, _, version, old, kept in loading:
                if kept is None:
                    items[position] = _settled(failed_record(version, reason), old, version, settings, broken=True)
            continue
        for (position, _, version, old, _), record in loaded:
            items[position] = _settled(record, old, version, settings)
    return items


def _awaits_room(kind: str, record: dict) -> bool:
    return kind == "photo" and isinstance(record.get("source"), dict) and awaits_room(record)
