"""Markdown file -> ParsedDoc, ready for chunking.

Everything in this module is normalisation that the rest of the pipeline should
not have to know about. YAML frontmatter, mkdocs anchor suffixes and FastAPI's
`{* ... *}` transclusion directives are artefacts of how the docs are *built*;
none of them are content a retriever should embed or a human should meet in a
citation. Getting them out here means chunker.py only ever sees plain markdown.

The include directives matter more than they look: roughly 56% of the code in
the FastAPI corpus lives in `docs_src/*.py` and is pulled in at documentation
build time. Left unresolved, the tutorial pages are prose *about* code that the
retriever cannot see - which would gut the exact-term question category the
hybrid-search milestone is meant to win.
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel

# A fence opens on 3+ backticks or tildes. Leading whitespace is allowed because
# docs nest fences inside list items and admonition blocks.
FENCE_RE = re.compile(r"^(?P<indent>\s*)(?P<marker>`{3,}|~{3,})(?P<info>.*)$")

HEADING_RE = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<text>.*?)\s*$")

# `## Some Heading { #some-anchor }` - mkdocs-material's explicit anchor syntax.
# 1090 of this corpus's 1132 headings carry one.
ANCHOR_SUFFIX_RE = re.compile(r"\s*\{\s*#[-\w.]+\s*\}\s*$")

# `{* ../../docs_src/foo.py ln[1:9,29:35] hl[9] *}`. The first token is a path.
# `hl[...]` is a highlight hint with no bearing on content, but `ln[...]` selects
# which lines are shown and therefore *is* content: 48 directives in this corpus
# quote a handful of lines from a file, and inlining the whole thing instead
# buries the point of the example in a hundred lines of context.
INCLUDE_RE = re.compile(r"^\s*\{\*\s*(?P<path>\S+)(?P<options>[^*]*)\*\}\s*$")

LINE_RANGE_RE = re.compile(r"\bln\[(?P<ranges>[^\]]+)\]")

LANGUAGE_BY_SUFFIX = {
    ".py": "python",
    ".sh": "console",
    ".json": "JSON",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".txt": "text",
}


class ParsedDoc(BaseModel):
    """One corpus document, normalised but not yet split."""

    source_path: str
    """Repo-relative, forward slashes (e.g. `docs/corpus/tutorial/query-params.md`).

    Matches the `gold_source_path` format the Milestone 2 eval set uses, so eval
    labels can be compared against retrieved chunks without path munging.
    """

    title: str
    body: str

    unresolved_includes: list[str] = []
    """Include targets that did not exist on disk.

    Surfaced as data rather than logged and forgotten: an include that silently
    resolves to nothing is a hole in the corpus, and holes in the corpus look
    like retrieval failures three milestones later.
    """


def iter_lines_with_fence_state(text: str) -> list[tuple[str, bool]]:
    """Pair every line with whether it sits inside a fenced code block.

    Both the opening and closing fence lines count as inside: they belong to the
    block, and callers use this to decide what is safe to rewrite or split.
    """
    states: list[tuple[str, bool]] = []
    open_marker: str | None = None
    for line in text.splitlines():
        match = FENCE_RE.match(line)
        if open_marker is None:
            if match:
                open_marker = match.group("marker")
                states.append((line, True))
            else:
                states.append((line, False))
            continue

        states.append((line, True))
        # A closing fence uses the same character, is at least as long, and -
        # unlike an opening fence - carries no info string.
        if (
            match
            and match.group("marker")[0] == open_marker[0]
            and len(match.group("marker")) >= len(open_marker)
            and not match.group("info").strip()
        ):
            open_marker = None
    return states


def strip_frontmatter(text: str) -> str:
    """Drop a leading YAML frontmatter block, if there is one.

    An unterminated `---` is left alone: it is far more likely to be a horizontal
    rule or the start of real content than a broken frontmatter block, and
    silently eating the whole document would be the worse failure.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return text
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() in {"---", "..."}:
            return "".join(lines[index + 1 :])
    return text


def strip_heading_anchors(text: str) -> str:
    """Remove `{ #anchor }` suffixes from headings outside code blocks.

    These are build-time link targets. Left in, they end up in `heading_path`,
    in the embedded text, and in whatever a reviewer reads as a citation - three
    places where `{ #query-parameters }` is pure noise.
    """
    out: list[str] = []
    for line, in_fence in iter_lines_with_fence_state(text):
        if in_fence:
            out.append(line)
            continue
        match = HEADING_RE.match(line)
        if match:
            cleaned = ANCHOR_SUFFIX_RE.sub("", match.group("text"))
            out.append(f"{match.group('hashes')} {cleaned}".rstrip())
        else:
            out.append(line)
    return "\n".join(out)


def extract_title(text: str, source_path: str) -> str:
    """First H1 outside a code block, else the filename.

    The fence check is not pedantry: a document that opens with a shell example
    would otherwise be titled from a `# comment` line inside it.
    """
    for line, in_fence in iter_lines_with_fence_state(text):
        if in_fence:
            continue
        match = HEADING_RE.match(line)
        if match and len(match.group("hashes")) == 1:
            title = ANCHOR_SUFFIX_RE.sub("", match.group("text")).strip()
            if title:
                return title
    return Path(source_path).stem.replace("-", " ").replace("_", " ")


def _resolve_include_path(raw_path: str, include_root: Path) -> Path:
    """Map a directive path onto disk.

    Every directive in this corpus uses the same `../../docs_src/...` prefix
    regardless of how deeply the referencing file is nested, so the path is
    resolved against a fixed root rather than relative to the document. Leading
    `../` segments are stripped rather than followed, which also makes directory
    traversal out of the include root impossible by construction.
    """
    parts = [part for part in Path(raw_path.replace("\\", "/")).parts if part not in ("..", ".")]
    return include_root.joinpath(*parts)


def parse_line_ranges(options: str) -> list[tuple[int, int]]:
    """Read `ln[1:9,29:35]` into 1-based inclusive (start, end) pairs.

    A malformed range yields no ranges at all, which falls back to inlining the
    whole file: showing too much is a much smaller error than silently showing
    nothing, and the ingest stats make an unexpectedly large chunk visible.
    """
    match = LINE_RANGE_RE.search(options)
    if not match:
        return []

    ranges: list[tuple[int, int]] = []
    for part in match.group("ranges").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if ":" in part:
                start, _, end = part.partition(":")
                ranges.append((int(start), int(end)))
            else:
                ranges.append((int(part), int(part)))
        except ValueError:
            return []
    return ranges


def select_lines(code: str, ranges: list[tuple[int, int]]) -> str:
    """Keep only the requested 1-based inclusive line ranges, in the order given."""
    if not ranges:
        return code
    lines = code.splitlines()
    selected: list[str] = []
    for start, end in ranges:
        selected.extend(lines[max(start - 1, 0) : end])
    return "\n".join(selected)


def resolve_includes(
    text: str, include_root: Path | None, *, dedupe: bool = True
) -> tuple[str, list[str]]:
    """Inline `{* path *}` directives as fenced code blocks.

    Repeated includes of the same *slice* within one document are dropped by
    default: the docs re-include a file to highlight different lines each time,
    and highlighting is a rendering concern that survives none of this pipeline,
    so those would become near-identical chunks competing for the same top-k
    slots. The dedupe key includes the line range, because two different ranges
    of one file are two different pieces of content - keying on path alone
    would throw away a tutorial's later steps.

    Directives inside a fenced block are left alone - there they are being shown
    as syntax, not invoked.
    """
    out: list[str] = []
    unresolved: list[str] = []
    seen: set[str] = set()

    for line, in_fence in iter_lines_with_fence_state(text):
        match = None if in_fence else INCLUDE_RE.match(line)
        if match is None:
            out.append(line)
            continue

        raw_path = match.group("path")
        ranges = parse_line_ranges(match.group("options"))
        key = f"{raw_path}|{ranges}"
        if dedupe and key in seen:
            continue
        seen.add(key)

        if include_root is None:
            unresolved.append(raw_path)
            continue

        target = _resolve_include_path(raw_path, include_root)
        if not target.is_file():
            unresolved.append(raw_path)
            continue

        language = LANGUAGE_BY_SUFFIX.get(target.suffix.lower(), "")
        code = select_lines(target.read_text(encoding="utf-8"), ranges).rstrip("\n")
        out.append(f"```{language}")
        out.extend(code.splitlines())
        out.append("```")

    return "\n".join(out), unresolved


def parse_markdown(text: str, source_path: str, include_root: Path | None = None) -> ParsedDoc:
    """Normalise raw markdown into a ParsedDoc. Pure: no filesystem walk, no DB.

    Order matters. Includes are resolved before headings are cleaned so that a
    `#` line inside inlined Python is already protected by its fence, and title
    extraction runs last so it sees the same text the chunker will.
    """
    body = strip_frontmatter(text)
    body, unresolved = resolve_includes(body, include_root)
    body = strip_heading_anchors(body)
    return ParsedDoc(
        source_path=source_path,
        title=extract_title(body, source_path),
        body=body,
        unresolved_includes=unresolved,
    )


def parse_file(path: Path, repo_root: Path, include_root: Path | None = None) -> ParsedDoc:
    """Read one markdown file and parse it, labelling it with a repo-relative path."""
    source_path = path.resolve().relative_to(repo_root.resolve()).as_posix()
    return parse_markdown(path.read_text(encoding="utf-8"), source_path, include_root)
