"""Chunker edge cases.

Token counting is a whitespace word count here, not the real bge-small
tokenizer: these tests must stay hermetic (no model download) and the rules
being tested are about *where* boundaries fall, not about tokenizer fidelity.
Caps are set per-test so the arithmetic is readable.
"""

from src.ingestion.chunker import Chunk, chunk, split_blocks, split_sections
from src.ingestion.parser import ParsedDoc


def count_words(text: str) -> int:
    return len(text.split())


def make_doc(body: str, title: str = "Doc") -> ParsedDoc:
    return ParsedDoc(source_path="docs/corpus/x.md", title=title, body=body)


def words(n: int, word: str = "lorem") -> str:
    return " ".join([word] * n)


def test_nested_headings_build_a_running_heading_path():
    body = (
        f"# Query Parameters\n\n{words(60)}\n\n"
        f"## Defaults\n\n{words(60)}\n\n"
        f"### Optional\n\n{words(60)}\n\n"
        f"## Required\n\n{words(60)}\n"
    )

    chunks = chunk(make_doc(body), count_words, max_tokens=400, min_tokens=10)

    assert [c.heading_path for c in chunks] == [
        "Query Parameters",
        "Query Parameters > Defaults",
        "Query Parameters > Defaults > Optional",
        "Query Parameters > Required",
    ]
    # H3 -> H2 pops the deeper level rather than accumulating it.
    assert "Optional" not in chunks[-1].heading_path


def test_headings_below_h3_stay_inside_their_parent_section():
    body = f"# Top\n\n{words(60)}\n\n#### Deep\n\n{words(20)}\n"

    chunks = chunk(make_doc(body), count_words, max_tokens=400, min_tokens=10)

    assert len(chunks) == 1
    assert "#### Deep" in chunks[0].content


def test_hash_lines_inside_a_code_fence_are_not_headings():
    body = (
        f"# Real Heading\n\n{words(30)}\n\n"
        "```python\n# this is a comment\n## so is this\napp = FastAPI()\n```\n\n"
        f"{words(30)}\n"
    )

    chunks = chunk(make_doc(body), count_words, max_tokens=400, min_tokens=10)

    assert len(chunks) == 1
    assert chunks[0].heading_path == "Real Heading"
    assert "# this is a comment" in chunks[0].content


def test_a_code_block_is_never_split_even_when_it_exceeds_the_cap():
    code = "\n".join(f"line_{i} = {i}" for i in range(80))
    body = f"# Heading\n\n{words(20)}\n\n```python\n{code}\n```\n"

    chunks = chunk(make_doc(body), count_words, max_tokens=40, min_tokens=5)

    code_chunks = [c for c in chunks if "line_0 = 0" in c.content]
    assert len(code_chunks) == 1, "the code block was split across chunks"
    assert "line_79 = 79" in code_chunks[0].content
    assert code_chunks[0].is_oversize is True


def test_a_table_longer_than_the_cap_survives_intact():
    rows = "\n".join(f"| `param_{i}` | `str` | {words(6)} |" for i in range(40))
    body = f"# Metadata\n\n| Parameter | Type | Description |\n|---|---|---|\n{rows}\n"

    chunks = chunk(make_doc(body), count_words, max_tokens=50, min_tokens=5)

    table_chunks = [c for c in chunks if "param_0" in c.content]
    assert len(table_chunks) == 1, "the table was split away from its header row"
    assert "| Parameter | Type | Description |" in table_chunks[0].content
    assert "param_39" in table_chunks[0].content
    assert table_chunks[0].is_oversize is True


def test_an_admonition_block_is_kept_whole():
    body = f"# Heading\n\n{words(30)}\n\n/// tip\n\n{words(30)}\n\n///\n\n{words(30)}\n"

    chunks = chunk(make_doc(body), count_words, max_tokens=45, min_tokens=5)

    tip_chunks = [c for c in chunks if "/// tip" in c.content]
    assert len(tip_chunks) == 1
    # The closing marker travels with its opener instead of dangling elsewhere.
    assert tip_chunks[0].content.rstrip().endswith("///")


def test_a_document_with_no_headings_yields_chunks_labelled_with_the_title():
    body = f"{words(30)}\n\n{words(30)}\n"

    chunks = chunk(make_doc(body, title="Untitled Notes"), count_words, min_tokens=5)

    assert len(chunks) == 1
    assert chunks[0].heading_path == ""
    # heading_path is empty, so the title carries the context instead.
    assert chunks[0].content.startswith("Untitled Notes\n\n")


def test_tiny_sections_are_merged_into_the_following_sibling():
    body = (
        "# Security\n\nThere are several tools.\n\n"
        f"## OAuth2\n\n{words(80)}\n"
    )

    chunks = chunk(make_doc(body), count_words, max_tokens=400, min_tokens=50)

    assert len(chunks) == 1
    # Labelled with the child's path, where the bulk of the content lives.
    assert chunks[0].heading_path == "Security > OAuth2"
    assert "There are several tools." in chunks[0].content


def test_consecutive_tiny_sections_accumulate_rather_than_each_becoming_a_chunk():
    body = (
        "# A\n\nshort one.\n\n"
        "## B\n\nshort two.\n\n"
        "## C\n\nshort three.\n\n"
        f"## D\n\n{words(80)}\n"
    )

    chunks = chunk(make_doc(body), count_words, max_tokens=400, min_tokens=50)

    assert len(chunks) == 1
    for fragment in ("short one.", "short two.", "short three."):
        assert fragment in chunks[0].content


def test_a_trailing_tiny_section_joins_the_previous_chunk_instead_of_standing_alone():
    body = f"# Main\n\n{words(80)}\n\n## See also\n\nAnother doc.\n"

    chunks = chunk(make_doc(body), count_words, max_tokens=400, min_tokens=50)

    assert len(chunks) == 1
    assert "Another doc." in chunks[0].content


def test_an_oversized_section_splits_on_paragraph_boundaries():
    body = "# Heading\n\n" + "\n\n".join(words(30, f"para{i}") for i in range(6))

    chunks = chunk(make_doc(body), count_words, max_tokens=70, min_tokens=5)

    assert len(chunks) > 1
    assert all(not c.is_oversize for c in chunks)
    # Paragraphs stay whole: no chunk holds part of one without the rest.
    for i in range(6):
        holders = [c for c in chunks if f"para{i}" in c.content]
        assert len(holders) == 1
        assert holders[0].content.count(f"para{i}") == 30


def test_a_heading_before_an_oversized_block_is_not_stranded_as_its_own_chunk():
    # Regression: the packer flushed the heading line by itself when the next
    # block was unsplittable and over budget, producing a chunk that was
    # nothing but its own title - which then matches heading keywords, wins a
    # top-5 slot, and delivers nothing.
    code = "\n".join(f"line_{i} = {i}" for i in range(60))
    body = f"# Top\n\n{words(60)}\n\n## Opinions\n\n```python\n{code}\n```\n"

    chunks = chunk(make_doc(body), count_words, max_tokens=50, min_tokens=20)

    assert all(c.token_count >= 20 or c.is_oversize for c in chunks)
    assert not any(c.content.strip().endswith("## Opinions") for c in chunks)


def test_a_small_packing_remainder_joins_the_previous_chunk():
    body = "# Heading\n\n" + "\n\n".join(words(30, f"para{i}") for i in range(5)) + f"\n\n{words(3)}"

    chunks = chunk(make_doc(body), count_words, max_tokens=70, min_tokens=20)

    assert all(c.token_count >= 20 for c in chunks)


def test_a_long_tight_list_splits_between_items():
    # Written without blank lines between items, a long list arrives as one run.
    # Left atomic it blows past the model's 512-token limit and its tail becomes
    # invisible to retrieval - and unlike a table, a list has no header row that
    # later items depend on.
    body = "# Features\n\n" + "\n".join(f"* item{i} {words(10)}" for i in range(30))

    chunks = chunk(make_doc(body), count_words, max_tokens=100, min_tokens=10)

    assert len(chunks) > 1
    assert all(not c.is_oversize for c in chunks)
    # No item is torn in half across two chunks.
    for i in range(30):
        assert sum(c.content.count(f"item{i} ") for c in chunks) == 1


def test_nested_list_lines_stay_with_their_parent_item():
    body = (
        "# List\n\n"
        f"* parent one {words(20)}\n"
        f"    * child of one {words(20)}\n"
        f"* parent two {words(20)}\n"
    )

    chunks = chunk(make_doc(body), count_words, max_tokens=40, min_tokens=5)

    holders = [c for c in chunks if "child of one" in c.content]
    assert len(holders) == 1
    assert "parent one" in holders[0].content


def test_prose_paragraphs_are_not_treated_as_list_items():
    body = f"# Prose\n\n{words(30)}\n{words(30)}\n\n{words(30)}\n"

    chunks = chunk(make_doc(body), count_words, max_tokens=400, min_tokens=10)

    assert len(chunks) == 1


def test_every_chunk_is_prefixed_with_its_heading_path():
    body = f"# Query Parameters\n\n{words(60)}\n\n## Defaults\n\n{words(60)}\n"

    chunks = chunk(make_doc(body), count_words, max_tokens=400, min_tokens=10)

    for c in chunks:
        assert c.content.startswith(f"{c.heading_path}\n\n")


def test_token_count_matches_the_stored_content():
    body = f"# Heading\n\n{words(60)}\n"

    chunks = chunk(make_doc(body), count_words, max_tokens=400, min_tokens=10)

    for c in chunks:
        assert c.token_count == count_words(c.content)


def test_chunk_indexes_are_contiguous_and_zero_based():
    body = "# Heading\n\n" + "\n\n".join(words(30, f"para{i}") for i in range(5))

    chunks = chunk(make_doc(body), count_words, max_tokens=70, min_tokens=5)

    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_an_empty_document_produces_no_chunks():
    assert chunk(make_doc("\n\n   \n"), count_words) == []


def test_split_sections_keeps_the_heading_line_with_its_section():
    sections = split_sections("# A\n\nalpha\n\n## B\n\nbeta\n")

    assert [s.heading_path for s in sections] == ["A", "A > B"]
    assert "# A" in "\n".join(line for line, _ in sections[0].lines)


def test_split_blocks_marks_prose_splittable_and_structure_unsplittable():
    lines = [
        ("paragraph text", False),
        ("", False),
        ("```python", True),
        ("x = 1", True),
        ("```", True),
        ("", False),
        ("| a | b |", False),
    ]

    blocks = split_blocks(lines)

    assert [b.splittable for b in blocks] == [True, False, False]


def test_chunk_returns_pydantic_chunks():
    chunks = chunk(make_doc(f"# H\n\n{words(20)}\n"), count_words, min_tokens=5)

    assert all(isinstance(c, Chunk) for c in chunks)
