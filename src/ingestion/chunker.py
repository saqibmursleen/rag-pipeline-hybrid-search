"""Structure-aware chunking: ParsedDoc -> list[Chunk].

A chunk is the unit of retrieval, and dense retrieval compresses each one into a
single 384-dim vector. That vector has to stand in for everything in the chunk,
so chunk purity *is* vector quality: a chunk covering the tail of one section and
the head of the next embeds to a point between two topics and matches queries
about neither as well as a focused chunk would.

Hence the rules, each of which exists for a different failure:

- **Split on H1-H3 boundaries.** The author already decided where one idea ends.
  A fixed-N-token window has no idea and will cut mid-argument.
- **Never split a code block, table or admonition.** Half a command is not a
  degraded answer, it is a wrong one, and a table split from its header row
  loses the row-by-column relation that carried all of its meaning.
- **Cap at 400 tokens.** bge-small truncates at 512: text past the limit is not
  degraded in the vector, it is *absent* from it, so an oversized chunk has a
  silently unretrievable tail. The gap below 512 absorbs the heading prefix.
- **Merge sections under 50 tokens forward.** A heading with one line under it
  is mostly heading, and heading text matches query keywords well - such a chunk
  can win a top-5 slot and then deliver nothing behind it.
- **Prepend the heading path.** Docs prose leaves its subject unstated ("you can
  also pass a list here"); the topic was named in an H2 three paragraphs up. Five
  tokens of breadcrumb put it back, and they land in the tsvector for sparse
  retrieval too.

The heading path is prepended into `content` itself rather than being applied at
embedding time. That keeps one text: what is stored is what is embedded, what
`token_count` counts, what Postgres builds the tsvector from, and what a human
reads when spot-checking a citation. The alternative - clean content plus a
separate embedded string - invites the two drifting apart, and every debugging
session afterwards starts by asking which one you are looking at.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel

from src.ingestion.parser import HEADING_RE, ParsedDoc, iter_lines_with_fence_state

TokenCounter = Callable[[str], int]

MAX_TOKENS = 400
MIN_TOKENS = 50

# Sections split on H1-H3 only. H4+ headings stay inside their parent section:
# they are usually a handful of lines and would otherwise produce exactly the
# fragment chunks the minimum-size rule exists to prevent.
MAX_SPLIT_LEVEL = 3

TABLE_ROW_RE = re.compile(r"^\s*\|")

# mkdocs-material block syntax: `/// tip` ... `///`. Splitting one leaves a
# dangling marker in one chunk and an unattributed aside in the other.
ADMONITION_OPEN_RE = re.compile(r"^\s*(?P<marker>/{3,})\s*\S")

LIST_ITEM_RE = re.compile(r"^(?P<indent>\s*)(?:[-*+]|\d+[.)])\s+")


class Chunk(BaseModel):
    """One retrievable unit, ready to embed and index."""

    chunk_index: int
    heading_path: str
    content: str
    token_count: int

    is_oversize: bool = False
    """True when a single unsplittable block blew the cap.

    Reported rather than raised: a 600-token code sample is still the best answer
    to a question about it, and refusing to index it would be worse than
    indexing it knowing bge-small will only see its first 512 tokens.
    """


@dataclass
class _Block:
    """An atomic run of lines. Chunk boundaries may fall between blocks, never inside one."""

    lines: list[str]
    splittable: bool

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip("\n")


@dataclass
class _Section:
    heading_path: str
    lines: list[tuple[str, bool]]


def _heading_path(stack: dict[int, str], level: int) -> str:
    return " > ".join(stack[lvl] for lvl in sorted(stack) if lvl <= level)


def split_sections(body: str) -> list[_Section]:
    """Cut the document at H1-H3 boundaries, tracking the running heading path.

    Heading lines stay with the section they open, so a chunk read raw out of the
    database still announces what it is.
    """
    sections: list[_Section] = []
    stack: dict[int, str] = {}
    current = _Section(heading_path="", lines=[])

    for line, in_fence in iter_lines_with_fence_state(body):
        match = None if in_fence else HEADING_RE.match(line)
        level = len(match.group("hashes")) if match else 0

        if match and level <= MAX_SPLIT_LEVEL:
            if any(text.strip() for text, _ in current.lines):
                sections.append(current)
            stack = {lvl: text for lvl, text in stack.items() if lvl < level}
            stack[level] = match.group("text").strip()
            current = _Section(heading_path=_heading_path(stack, level), lines=[])

        current.lines.append((line, in_fence))

    if any(text.strip() for text, _ in current.lines):
        sections.append(current)
    return sections


def split_blocks(lines: list[tuple[str, bool]]) -> list[_Block]:
    """Group a section's lines into atomic blocks.

    Code fences, tables and admonitions come out as single unsplittable blocks;
    everything else is paragraphs, which chunk boundaries may fall between.
    """
    blocks: list[_Block] = []
    index = 0

    while index < len(lines):
        line, in_fence = lines[index]

        if in_fence:
            run = [line]
            index += 1
            while index < len(lines) and lines[index][1]:
                run.append(lines[index][0])
                index += 1
            blocks.append(_Block(lines=run, splittable=False))
            continue

        if TABLE_ROW_RE.match(line):
            run = []
            while index < len(lines) and not lines[index][1] and TABLE_ROW_RE.match(lines[index][0]):
                run.append(lines[index][0])
                index += 1
            blocks.append(_Block(lines=run, splittable=False))
            continue

        admonition = ADMONITION_OPEN_RE.match(line)
        if admonition:
            marker = admonition.group("marker")
            run = [line]
            index += 1
            while index < len(lines):
                run.append(lines[index][0])
                closed = lines[index][0].strip() == marker
                index += 1
                if closed:
                    break
            blocks.append(_Block(lines=run, splittable=False))
            continue

        if not line.strip():
            index += 1
            continue

        run = []
        while index < len(lines):
            candidate, candidate_in_fence = lines[index]
            if (
                not candidate.strip()
                or candidate_in_fence
                or TABLE_ROW_RE.match(candidate)
                or ADMONITION_OPEN_RE.match(candidate)
            ):
                break
            run.append(candidate)
            index += 1
        blocks.extend(_split_list_items(run))

    return blocks


def _split_list_items(run: list[str]) -> list[_Block]:
    """Break a tight list into one block per top-level item; leave prose alone.

    Markdown lists written without blank lines between items arrive here as a
    single run, which would make a 40-item list one unsplittable block - and the
    long ones in this corpus run past 512 tokens, so their tails would be
    invisible to the embedding model while still occupying the index. Unlike a
    table, a list has no header row that later items depend on, so a boundary
    between items costs little. Continuation and nested lines stay with the item
    they belong to.
    """
    if not run or not LIST_ITEM_RE.match(run[0]):
        return [_Block(lines=run, splittable=True)]

    top_indent = len(LIST_ITEM_RE.match(run[0]).group("indent"))
    items: list[list[str]] = []
    for line in run:
        match = LIST_ITEM_RE.match(line)
        if match and len(match.group("indent")) <= top_indent and items:
            items.append([line])
        elif items:
            items[-1].append(line)
        else:
            items.append([line])
    return [_Block(lines=item, splittable=True) for item in items]


def _merge_small_sections(
    sections: list[_Section], count_tokens: TokenCounter, min_tokens: int
) -> list[_Section]:
    """Fold sections below the minimum into the section that follows them.

    Forward rather than backward because the common shape is a parent heading
    whose body is one sentence of preamble before its H3 children: that preamble
    belongs with the first child, and the merged chunk is labelled with the
    child's heading path, where the bulk of the content actually lives.

    A trailing small section has no sibling to merge into and is appended to the
    previous section instead - the only alternative is emitting the fragment or
    dropping text, and both are worse.
    """
    merged: list[_Section] = []
    carry: list[tuple[str, bool]] = []

    for position, section in enumerate(sections):
        lines = carry + section.lines
        carry = []
        text = "\n".join(line for line, _ in lines)

        if count_tokens(text) < min_tokens:
            if position < len(sections) - 1:
                carry = lines
                continue
            if merged:
                merged[-1].lines.extend(lines)
                continue

        merged.append(_Section(heading_path=section.heading_path, lines=lines))

    return merged


def _merge_small_pieces(
    pieces: list[str], count_tokens: TokenCounter, min_tokens: int
) -> list[str]:
    """Apply the minimum-size rule *within* a section as well as between sections.

    Packing a section can strand a fragment on its own: a heading line followed
    by an unsplittable block that busts the budget flushes the heading by itself,
    producing a chunk that is nothing but its own title. That is precisely the
    chunk the minimum exists to prevent - it matches heading keywords, wins a
    top-5 slot, and delivers no content behind it.
    """
    merged: list[str] = []
    carry: str | None = None

    for position, piece in enumerate(pieces):
        text = f"{carry}\n\n{piece}" if carry else piece
        carry = None

        if count_tokens(text) < min_tokens:
            if position < len(pieces) - 1:
                carry = text
                continue
            if merged:
                merged[-1] = f"{merged[-1]}\n\n{text}"
                continue

        merged.append(text)

    return merged


def _pack_blocks(blocks: list[_Block], budget: int, count_tokens: TokenCounter) -> list[str]:
    """Greedily fill chunks up to `budget` tokens, breaking only between blocks."""
    packed: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for block in blocks:
        text = block.text
        if not text.strip():
            continue
        tokens = count_tokens(text)

        if current and current_tokens + tokens > budget:
            packed.append("\n\n".join(current))
            current, current_tokens = [], 0

        current.append(text)
        current_tokens += tokens

        # An unsplittable block that busts the budget on its own is emitted
        # alone rather than dragging a neighbour over the cap with it.
        if current_tokens > budget:
            packed.append("\n\n".join(current))
            current, current_tokens = [], 0

    if current:
        packed.append("\n\n".join(current))
    return packed


def chunk(
    doc: ParsedDoc,
    count_tokens: TokenCounter,
    *,
    max_tokens: int = MAX_TOKENS,
    min_tokens: int = MIN_TOKENS,
) -> list[Chunk]:
    """Split a parsed document into retrievable chunks. Pure: no DB, no network.

    `count_tokens` is injected rather than defaulted so that nothing can quietly
    measure with the wrong tokenizer - the cap only means anything when counted
    with the tokenizer that will actually truncate, and unit tests must not need
    a model download to run. Ingestion passes the bge-small tokenizer.
    """
    chunks: list[Chunk] = []
    sections = _merge_small_sections(split_sections(doc.body), count_tokens, min_tokens)

    for section in sections:
        prefix = section.heading_path or doc.title
        budget = max(max_tokens - count_tokens(prefix), 1)

        packed = _pack_blocks(split_blocks(section.lines), budget, count_tokens)
        for body_text in _merge_small_pieces(packed, count_tokens, min_tokens):
            content = f"{prefix}\n\n{body_text}" if prefix else body_text
            token_count = count_tokens(content)
            chunks.append(
                Chunk(
                    chunk_index=len(chunks),
                    heading_path=section.heading_path,
                    content=content,
                    token_count=token_count,
                    is_oversize=token_count > max_tokens,
                )
            )

    return chunks
