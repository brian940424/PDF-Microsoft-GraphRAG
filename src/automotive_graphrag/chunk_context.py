"""Give graph input records their manual heading context and split oversized pages (F-65).

Service manuals print a heading once (for example ``AV CONTROL UNIT`` then ``Reference
Value``) and continue its terminal table over several pages without repeating it. A
continuation page embedded alone has no words linking it to the component, so vector
retrieval ranks it far below unrelated pages. Long pages that hold several topics have
the opposite problem: one topic's sentences are diluted by the others.

This module walks each document's records in page order, carries a short heading trail
across pages, splits a long page at its headings and a long Markdown table into row groups
that repeat the table header, and prefixes every resulting text with the trail.

PDF extraction often loses the heading of the next diagnostic code (for example BRC p.88
starts at the ``C1155`` detection table without its ``C1155 BR FLUID LEVEL LOW`` heading),
so the trail kept the previous code and C1155 steps were labeled ``C1154 PNP SWITCH`` (F-69).
A DTC detection table (``| DTC | Display item | ...``) whose codes are not in the trail
therefore starts a new code: the page is cut there and the trail restarts at the code.

With the PDF running headers (`page_headers`, F-84 method 3), a page's path starts from what
the page itself prints: ``CO [QR25DE] > PRECAUTION > PRECAUTIONS > <headings on the page>``.
The trail restarts when the printed topic changes, so a page whose transcription lost its topic
heading no longer carries the previous topic (BRC p.127 STEERING ANGLE SENSOR was labeled
YAW RATE, F-71), and a table of contents page is labeled ``CONTENTS`` without feeding its
entries to the trail (DLK p.6 carried ``UNIT DISASSEMBLY AND ASSEMBLY . 229``).

Version 4 (F-87) also drops the printed page footer and the dot leaders of contents pages, and
no longer takes a sentence, step or table row above an INFOID as a subsection title. Version 3
stays available so that graphs built with it are still recognized as current.

Version 5 (F-87) reads the engine from the body when the running header names none: CHG p.32-33
prints ``QR25DE`` and ``VQ35DE`` as headings inside one topic, so both engines' torques shared one
passage, and p.7-8 (VQ35DE) still carried ``QR25DE : Component Description``. Such a page is cut
where the engine changes and its path starts with ``CHG [VQ35DE]``. It also joins a passage that
holds only headings to the next one of the page (B-27): preprocessing starts a section at a line
such as ``WATER PUMP``, which left ``< REMOVAL AND INSTALLATION >`` as a passage of its own. One in
seven passages was such a fragment and they took 8% of the passages Basic search retrieved.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from .page_headers import PageHeader
from .sectioning import looks_like_section_heading

CHUNK_CONTEXT_VERSION = 5
# The first format that labels engines printed only as headings in the body (F-87) and joins
# heading-only passages to the text they introduce (B-27).
ENGINE_HEADING_VERSION = 5
# The last format without footer removal and sentence checks; older graphs are compared with it.
LEGACY_CONTEXT_VERSION = 3
CONTENTS = "CONTENTS"
# Pages at or below this size stay whole; the retrieval probe showed a heading prefix is enough.
SPLIT_MIN_CHARS = 2500
# Row groups and heading segments aim for this size.
TARGET_CHARS = 1500
# A heading starts a new segment only after this much body text, keeping short notes together.
MIN_SEGMENT_CHARS = 400

_INFOID = re.compile(r"^INFOID:\S+$")
_REVISION = re.compile(r"^Revision: [A-Z][a-z]+ \d{4}$")
_MODEL_YEAR = re.compile(r"^(?:19|20)\d{2}(?: [A-Z][A-Za-z0-9-]*){1,4}$")
_FOLIO = re.compile(r"^([A-Z]{2,4})-(\d+)$")
_DOT_LEADER = re.compile(r"\s*\.{4,}\s*")
# Lines that carry an INFOID below them without being its title: steps, list items, table rows, answers.
_NOT_A_TITLE = re.compile(r"^(?:[•*|–—-]|\d+\s*\.|(?:YES|NO)\b)")
MAX_TITLE_CHARS = 120
_ENGINE_CODE = re.compile(r"^[A-Z]{2,}\d{2}[A-Z]{2,}$")
_CHAPTER_LINE = re.compile(r"^<.+>$")
# Subsection titles that end an engine's part even when the transcription lost their INFOID.
_SHARED_TITLE = re.compile(r"^(?:Exploded View|Removal and Installation|Disassembly and Assembly|Inspection(?: .{1,40})?)$")
_UPPER_HEADING = re.compile(r"^[A-Z][A-Z0-9&/.,'()\- ]*[A-Z0-9)]$")
_ACRONYM_EXPANSION = re.compile(r"^[A-Z][A-Z0-9-]{1,7}\s+\([A-Z][A-Za-z0-9 ,/&-]+\)$")
_TABLE_SEPARATOR = re.compile(r"^\|\s*:?-{3,}")
_DTC_CODE = re.compile(r"\b[BCPU][0-9A-F][0-9A-F]{3}\b")
# The detection-logic table of one code: "| DTC | Display item | ..." (CONSULT display column).
_DTC_TABLE_HEADER = re.compile(r"^\|\s*DTC\s*\|\s*Display\b", re.IGNORECASE)
DTC_TITLE = "DTC Logic"


_TITLE_WORD = re.compile(r"^(?:[A-Z][A-Za-z0-9/-]*|for|and|of|the|on|in|with|to|a|an)$")
CAPS = "caps"
TITLE = "title"


def _is_caps_heading(value: str) -> bool:
    if len(value) > 60 or value.startswith(("|", "•", "-", "*")) or ".." in value:
        return False
    if _ACRONYM_EXPANSION.match(value):
        return True
    if not _UPPER_HEADING.match(value):
        return False
    # Two lettered words rule out figure identifiers such as "AWMIA1310ZZ" and labels such as "NOTE".
    return sum(1 for word in value.split() if len(re.sub(r"[^A-Za-z]", "", word)) >= 2) >= 2


def _is_short_title(value: str) -> bool:
    words = value.split()
    return (
        1 <= len(words) <= 5 and len(value) <= 40 and words[0][:1].isupper()
        and all(_TITLE_WORD.match(word) for word in words) and not value.isupper()
    )


def _is_title_text(value: str) -> bool:
    """False for a sentence, step, list item or table row, which cannot be a subsection title."""
    return (
        len(value) <= MAX_TITLE_CHARS and value[:1].isupper()
        and not _NOT_A_TITLE.match(value) and not value.endswith((".", ",", ";", ":", "?"))
    )


def strip_page_footer(lines: list[str], document_id: str, pages: list[Any]) -> list[str]:
    """Remove the printed footer: revision date, model year line and the page's own folio.

    The model year line is a footer only beside the revision line. A publication notice (the cover
    of the manual) keeps its revision, which is content there.
    """
    values = [line.strip() for line in lines]
    if any(value.startswith("Publication No.") for value in values):
        return lines
    filled = [index for index, value in enumerate(values) if value]
    dropped = {index for index in filled if _REVISION.match(values[index])}
    for _ in range(2):
        for position, index in enumerate(filled):
            neighbors = filled[max(0, position - 1):position] + filled[position + 1:position + 2]
            if _MODEL_YEAR.match(values[index]) and dropped.intersection(neighbors):
                dropped.add(index)
    code = Path(document_id).stem
    for index in filled:
        folio = _FOLIO.match(values[index])
        if folio and folio.group(1) == code and int(folio.group(2)) in pages:
            dropped.add(index)
    return [line for index, line in enumerate(lines) if index not in dropped]


def _title_above(lines: list[str], index: int, found: dict[int, str]) -> int | None:
    """The title whose INFOID the transcription moved below its first sentences or steps.

    The line directly above may be any title text; further up only a title-case title or a
    ``COMPONENT : Title`` line counts. A heading already found above ends the search.
    """
    above = [other for other in range(index - 1, -1, -1) if lines[other].strip()][:4]
    for distance, other in enumerate(above):
        value = " ".join(lines[other].split())
        if other in found or _INFOID.match(value):
            return None
        if _is_title_text(value) and (
            _is_short_title(value) or " : " in value or (distance == 0 and len(value) <= 60)
        ):
            return other
    return None


def heading_lines(lines: list[str], version: int = CHUNK_CONTEXT_VERSION) -> dict[int, str]:
    """Heading line indexes and their kind.

    ``caps`` is an all-caps chapter, component or sub-topic heading; ``title`` is a subsection
    title, recognized by the INFOID printed under it or by directly following a caps heading.
    """
    found: dict[int, str] = {}
    previous: int | None = None
    for index, line in enumerate(lines):
        value = " ".join(line.split())
        if not value or _INFOID.match(value):
            continue
        following = next((other.strip() for other in lines[index + 1:] if other.strip()), "")
        if _INFOID.match(following):
            if version <= LEGACY_CONTEXT_VERSION or _is_title_text(value):
                found[index] = TITLE
            else:
                title = _title_above(lines, index, found)
                if title is not None:
                    found[title] = TITLE
        elif _is_caps_heading(value):
            found[index] = CAPS
        elif previous is not None and found.get(previous) == CAPS and _is_short_title(value):
            found[index] = TITLE
        elif looks_like_section_heading(value):
            found[index] = TITLE
        previous = index
    return found


class _Trail:
    """Heading levels carried across pages.

    Caps headings stacked directly above a subsection title name the chapter and component;
    a caps heading after a title's body is a sub-topic of that title.
    """

    def __init__(self) -> None:
        self.outer: list[str] = []
        self.title = ""
        self.topic = ""
        self.pending: list[str] = []
        self.after_caps = False

    def heading(self, value: str, kind: str) -> None:
        if kind == TITLE:
            if self.pending and self.after_caps:
                self.outer = self.pending[-2:]
            self.title, self.topic, self.pending = value, "", []
            self.after_caps = False
            return
        self.pending = [*self.pending, value] if self.after_caps else [value]
        self.topic = value
        self.after_caps = True

    def restart(self, component: str, title: str) -> None:
        """Start a new component (a diagnostic code) whose own heading the page lost."""
        self.outer, self.title, self.topic, self.pending = [component], title, "", []
        self.after_caps = False

    def body(self) -> None:
        self.after_caps = False

    @property
    def items(self) -> list[str]:
        return [item for item in (*self.outer, self.title, self.topic) if item]


def dtc_switches(lines: list[str]) -> dict[int, str]:
    """Line indexes where a DTC detection table starts a code, with that code's heading.

    The index is the caps heading directly above the table (such as ``DTC DETECTION LOGIC``)
    when there is one, so the new code's context covers it. One code keeps its display item
    (``C1155 BR FLUID LEVEL LOW``); several codes are listed (``C1105, C1106``).
    """
    switches: dict[int, str] = {}
    for index, line in enumerate(lines[:-1]):
        if not _DTC_TABLE_HEADER.match(line.strip()) or not _TABLE_SEPARATOR.match(lines[index + 1].strip()):
            continue
        rows: list[tuple[str, str]] = []
        for row in lines[index + 2:]:
            if not row.lstrip().startswith("|"):
                break
            cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
            code = _DTC_CODE.fullmatch(cells[0]) if cells else None
            if code:
                rows.append((code.group(), cells[1] if len(cells) > 1 else ""))
        codes = list(dict.fromkeys(code for code, _ in rows))
        if not codes:
            continue
        label = f"{codes[0]} {rows[0][1]}".strip() if len(codes) == 1 else ", ".join(codes)
        start = index
        previous = next((other for other in range(index - 1, -1, -1) if lines[other].strip()), None)
        if previous is not None and _is_caps_heading(" ".join(lines[previous].split())):
            start = previous
        switches[start] = label
    return switches


def _starts_new_code(label: str, trail: list[str]) -> bool:
    known = set(_DTC_CODE.findall(" ".join(trail)))
    return not known.intersection(_DTC_CODE.findall(label))


def _page_cuts(lines: list[str], trail: list[str], version: int) -> set[int]:
    """Switch indexes whose code is neither in the trail nor in a heading above it on the page."""
    headings = heading_lines(lines, version)
    cuts: set[int] = set()
    for index, label in dtc_switches(lines).items():
        above = [" ".join(lines[other].split()) for other in headings if other < index]
        if _starts_new_code(label, [*trail, *above]):
            cuts.add(index)
    return cuts


def _cut_at(lines: list[str], cuts: set[int]) -> list[list[str]]:
    """Split page lines before the given indexes; a cut needs text above it."""
    result: list[list[str]] = [[]]
    for index, line in enumerate(lines):
        if index in cuts and any(item.strip() for item in result[-1]):
            result.append([])
        result[-1].append(line)
    return result


def _engine_codes(page_headers: Mapping[str, Mapping[int, PageHeader]] | None) -> frozenset[str]:
    """Engine codes the running headers of any manual name, such as QR25DE."""
    return frozenset(
        header.variant for pages in (page_headers or {}).values() for header in pages.values()
        if _ENGINE_CODE.match(header.variant)
    )


def _engine_marks(lines: list[str], codes: frozenset[str], chapter: str) -> dict[int, str]:
    """Line indexes where the body starts an engine's part, or ends it ("").

    ``QR25DE : Exploded View`` always names the engine. A bare ``QR25DE`` line does so above such a
    title and in removal and installation chapters; elsewhere it may label a single figure (GI p.28).
    Another subsection title applies to both engines again.
    """
    marks: dict[int, str] = {}
    filled = [(index, " ".join(line.split())) for index, line in enumerate(lines) if line.strip()]
    for position, (index, value) in enumerate(filled):
        following = filled[position + 1][1] if position + 1 < len(filled) else ""
        code = value.split(" : ", 1)[0]
        if code in codes:
            if value != code or following.startswith(f"{code} : ") or chapter.upper() == "REMOVAL AND INSTALLATION":
                marks[index] = code
        elif _is_title_text(value) and (_INFOID.match(following) or _SHARED_TITLE.match(value)):
            marks[index] = ""
    return marks


def _is_label(value: str) -> bool:
    """A line that only names something: an INFOID, a chapter, a short title or a word such as GENERATOR."""
    return bool(
        _INFOID.match(value) or _CHAPTER_LINE.match(value) or _is_short_title(value)
        or (value.isupper() and len(value) <= 60 and not value.startswith("|"))
    )


def _engine_cuts(lines: list[str], marks: dict[int, str], engine: str) -> set[int]:
    """Marks that change the engine below some body text and have text of their own after them."""
    headings = heading_lines(lines)
    filled = [index for index, line in enumerate(lines) if line.strip()]
    cuts: set[int] = set()
    start = 0
    for index, value in sorted(marks.items()):
        if value == engine:
            continue
        has_body = any(
            start <= other < index and other not in headings and other not in marks
            and not _is_label(" ".join(lines[other].split()))
            for other in filled
        )
        if has_body and index != filled[-1]:
            cuts.add(index)
            start = index
        engine = value
    return cuts


def _table_row_groups(lines: list[str]) -> list[list[str]] | None:
    """Split one segment holding a Markdown table into row groups that repeat the header."""
    try:
        separator = next(index for index, line in enumerate(lines) if _TABLE_SEPARATOR.match(line.strip()))
    except StopIteration:
        return None
    if separator == 0 or not lines[separator - 1].lstrip().startswith("|"):
        return None
    header_start = separator - 1
    end = separator + 1
    while end < len(lines) and lines[end].lstrip().startswith("|"):
        end += 1
    before, header, rows, after = lines[:header_start], lines[header_start:separator + 1], lines[separator + 1:end], lines[end:]
    # A row whose first cell is empty continues the row above (another condition of one terminal).
    logical: list[list[str]] = []
    for row in rows:
        cells = row.strip().strip("|").split("|")
        if logical and (not cells or not cells[0].strip()):
            logical[-1].append(row)
        else:
            logical.append([row])
    groups: list[list[str]] = []
    current: list[str] = []
    for row in logical:
        if current and sum(len(line) for line in current) + sum(len(line) for line in row) > TARGET_CHARS:
            groups.append(current)
            current = []
        current.extend(row)
    if current:
        groups.append(current)
    if len(groups) <= 1:
        return None
    pieces = [header + group for group in groups]
    pieces[0] = before + pieces[0]
    pieces[-1] = pieces[-1] + after
    return pieces


def _split_page(lines: list[str], headings: dict[int, str]) -> list[list[str]]:
    segments: list[list[str]] = [[]]
    body_chars = 0
    for index, line in enumerate(lines):
        if index in headings and body_chars >= MIN_SEGMENT_CHARS:
            segments.append([])
            body_chars = 0
        segments[-1].append(line)
        if index not in headings:
            body_chars += len(line.strip())
    result: list[list[str]] = []
    for segment in segments:
        groups = _table_row_groups(segment) if sum(len(line) for line in segment) > TARGET_CHARS else None
        result.extend(groups or [segment])
    return [segment for segment in result if any(line.strip() for line in segment)]


def _record_header(record: dict[str, Any], page_headers: Mapping[str, Mapping[int, PageHeader]] | None) -> PageHeader | None:
    """The running header of a record's first page, when the PDF prints one."""
    if not page_headers:
        return None
    pages = record.get("pages") or [record.get("page")]
    page = pages[0] if pages else None
    header = page_headers.get(str(record.get("document_id", "")), {}).get(page) if isinstance(page, int) else None
    if header is None or not (header.topic or header.chapter or header.toc):
        return None
    return header


def _header_path(record: dict[str, Any], header: PageHeader) -> list[str]:
    """``CO [QR25DE]``, chapter, topic: the path the page prints."""
    code = Path(str(record.get("document_id") or "")).stem or str(record.get("section_path") or "").split(" > ")[0]
    first = f"{code} [{header.variant}]" if header.variant else code
    if header.toc:
        return [first, CONTENTS]
    path = [first]
    for part in (header.chapter, header.topic):
        if part and part.casefold() not in {item.casefold() for item in path}:
            path.append(part)
    return path


def _context(record: dict[str, Any], trail: list[str], header: PageHeader | None = None) -> str:
    if header is not None:
        path = _header_path(record, header)
        if header.toc:
            return " > ".join(path)
        seen = {part.casefold() for part in path}
        if header.variant:
            seen.add(header.variant.casefold())
        return " > ".join([*path, *(item for item in trail if item.casefold() not in seen)])
    path = [part.strip() for part in str(record.get("section_path") or record.get("document_id") or "").split(" > ")]
    path = [part for part in path if part]
    seen = {part.casefold() for part in path}
    extra = [item for item in trail if item.casefold() not in seen]
    if not extra:
        return ""
    return " > ".join(path + extra)


def _contents_records(record: dict[str, Any], context: str, version: int) -> list[dict[str, Any]]:
    """A contents page in pieces of about `TARGET_CHARS`, each labeled with `context`."""
    pieces: list[list[str]] = [[]]
    for line in str(record.get("text", "")).splitlines():
        if version > LEGACY_CONTEXT_VERSION:
            line = _DOT_LEADER.sub(" ", line).rstrip()
        if pieces[-1] and sum(len(item) + 1 for item in pieces[-1]) + len(line) > TARGET_CHARS:
            pieces.append([])
        pieces[-1].append(line)
    bodies = [body for body in ("\n".join(piece).strip() for piece in pieces) if body] or [""]
    output = []
    for number, body in enumerate(bodies, start=1):
        item = dict(record)
        if len(bodies) > 1:
            item["id"] = f'{record.get("id")}-c{number:02d}'
        item["text"] = f"{context}\n\n{body}" if body else context
        item["chunk_context_version"] = version
        output.append(item)
    return output


def _split_context(text: str) -> tuple[str, str]:
    context, separator, body = text.partition("\n\n")
    return (context, body) if separator and " > " in context and "\n" not in context else ("", text)


def _pages(record: dict[str, Any]) -> set[Any]:
    return set(record.get("pages") or [record.get("page")])


def _join_heading_only(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Put a passage that holds only headings at the top of the next passage of the same page.

    The next passage keeps its id, pages and path. Headings of another engine, and headings at the
    end of a page whose text follows on the next one, stay as they are.
    """
    output: list[dict[str, Any]] = []
    for record in reversed(records):
        following = output[-1] if output else None
        context, body = _split_context(record["text"])
        lines = body.splitlines()
        headings = heading_lines(lines)
        if (
            following is not None and following.get("document_id") == record.get("document_id")
            and _pages(record) <= _pages(following) and not context.endswith(f"> {CONTENTS}")
            and all(index in headings or not line.strip() or _is_label(" ".join(line.split())) for index, line in enumerate(lines))
        ):
            next_context, next_body = _split_context(following["text"])
            root, next_root = context.split(" > ")[0], next_context.split(" > ")[0]
            if not next_context.endswith(f"> {CONTENTS}") and ("[" not in root or root == next_root):
                joined = f"{body.strip()}\n{next_body}".strip()
                following["text"] = f"{next_context}\n\n{joined}" if next_context else joined
                continue
        output.append(record)
    return output[::-1]


def contextualize_records(
    records: list[dict[str, Any]], page_headers: Mapping[str, Mapping[int, PageHeader]] | None = None,
    version: int = CHUNK_CONTEXT_VERSION,
) -> list[dict[str, Any]]:
    """Prefix heading context and split oversized pages; records keep their page and chunk ids.

    `page_headers` ({PDF filename: {page: header}}) gives each page the path its running header
    prints; without it, or for a page without a header, the transcription's headings are used.
    `version` reproduces an earlier format, only to recognize graphs built with it.
    """
    output: list[dict[str, Any]] = []
    trails: dict[str, _Trail] = {}
    topics: dict[str, str] = {}
    engines: dict[str, str] = {}
    codes = _engine_codes(page_headers) if version >= ENGINE_HEADING_VERSION else frozenset()
    for record in records:
        text = str(record.get("text", ""))
        document = str(record.get("document_id", ""))
        if version > LEGACY_CONTEXT_VERSION:
            kept = "\n".join(strip_page_footer(text.splitlines(), document, record.get("pages") or [record.get("page")]))
            if kept != "\n".join(text.splitlines()):
                text = kept.strip()
                record = {**record, "text": text}
        header = _record_header(record, page_headers)
        if header is not None and (header.toc or (header.topic and header.topic != topics.get(document))):
            # A new printed topic (or a contents page) ends the headings carried from earlier pages.
            trails[document] = _Trail()
            topics[document] = "" if header.toc else header.topic
            engines[document] = ""
        trail = trails.setdefault(document, _Trail())
        if header is not None and header.toc:
            # Contents entries are not headings of the pages that follow.
            output.extend(_contents_records(record, _context(record, [], header), version))
            continue
        lines = text.splitlines()
        engine = engines.get(document, "")
        marks: dict[int, str] = {}
        if codes and header is not None:
            if header.variant:
                engine = ""
            else:
                marks = _engine_marks(lines, codes, header.chapter)
        # Each segment with the engine its text belongs to.
        segments: list[tuple[list[str], str]] = []
        offset = 0
        last = max((index for index, line in enumerate(lines) if line.strip()), default=0)
        for part in _cut_at(lines, _page_cuts(lines, trail.items, version) | _engine_cuts(lines, marks, engine)):
            inside = [value for index, value in sorted(marks.items()) if offset <= index < offset + len(part) and index != last]
            engine = inside[-1] if inside else engine
            offset += len(part)
            if sum(len(line) + 1 for line in part) > SPLIT_MIN_CHARS:
                segments.extend((piece, engine) for piece in _split_page(part, heading_lines(part, version)))
            elif any(line.strip() for line in part):
                segments.append((part, engine))
        # An engine heading that ends the page belongs to the next one.
        following_engine = marks.get(last, engine)
        segments = segments or [(lines, engine)]
        pieces: list[tuple[str, str]] = []
        page_header = header
        previous_engine = engines.get(document, "")
        for segment, segment_engine in segments:
            if segment_engine != previous_engine:
                if previous_engine:
                    # Titles carried from the other engine's part do not apply.
                    trail = trails[document] = _Trail()
                previous_engine = segment_engine
            if page_header is not None and segment_engine:
                header = replace(page_header, variant=segment_engine)
            else:
                header = page_header
            # Headings that open the segment are part of its own context.
            opening = True
            context = ""
            headings = heading_lines(segment, version)
            switches = dtc_switches(segment)
            for offset, line in enumerate(segment):
                value = " ".join(line.split())
                switch = switches.get(offset)
                if switch and _starts_new_code(switch, trail.items):
                    trail.restart(switch, DTC_TITLE)
                if not value or _INFOID.match(value):
                    continue
                if offset in headings:
                    trail.heading(value, headings[offset])
                    continue
                if opening:
                    context = _context(record, trail.items, header)
                    opening = False
                trail.body()
            if opening:
                context = _context(record, trail.items, header)
            pieces.append((context, "\n".join(segment).strip()))
        engines[document] = following_engine
        if following_engine != previous_engine and previous_engine:
            trails[document] = _Trail()
        for number, (context, body) in enumerate(pieces, start=1):
            item = dict(record)
            if len(pieces) > 1:
                item["id"] = f'{record.get("id")}-c{number:02d}'
            item["text"] = f"{context}\n\n{body}" if context else body
            item["chunk_context_version"] = version
            output.append(item)
    return _join_heading_only(output) if version >= ENGINE_HEADING_VERSION else output
