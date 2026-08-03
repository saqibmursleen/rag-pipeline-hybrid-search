from pathlib import Path

from src.ingestion.parser import (
    extract_title,
    parse_file,
    parse_line_ranges,
    parse_markdown,
    resolve_includes,
    select_lines,
    strip_frontmatter,
    strip_heading_anchors,
)


def test_strip_frontmatter_removes_leading_yaml_block():
    text = "---\nhide:\n  - navigation\n---\n\n# Release Notes\n\nbody\n"
    assert strip_frontmatter(text) == "\n# Release Notes\n\nbody\n"


def test_strip_frontmatter_leaves_document_without_frontmatter_untouched():
    text = "# Title\n\nSome prose.\n"
    assert strip_frontmatter(text) == text


def test_strip_frontmatter_leaves_unterminated_block_alone():
    # A lone `---` is far likelier to be a horizontal rule than a broken
    # frontmatter block; eating the whole document would be the worse failure.
    text = "---\n\n# Title\n\nprose\n"
    assert strip_frontmatter(text) == text


def test_strip_heading_anchors_removes_mkdocs_anchor_suffix():
    text = "# Query Parameters { #query-parameters }\n\n## Defaults { #defaults }\n"
    assert strip_heading_anchors(text) == "# Query Parameters\n\n## Defaults"


def test_strip_heading_anchors_leaves_code_block_contents_alone():
    text = "# Real Heading { #real }\n\n```python\n# not a heading { #nope }\n```\n"
    result = strip_heading_anchors(text)
    assert "# Real Heading\n" in result
    assert "# not a heading { #nope }" in result


def test_extract_title_prefers_first_h1():
    assert extract_title("# First\n\n# Second\n", "docs/corpus/x.md") == "First"


def test_extract_title_ignores_h1_inside_a_code_fence():
    text = "```console\n# install the thing\n$ pip install fastapi\n```\n\n# Real Title\n"
    assert extract_title(text, "docs/corpus/x.md") == "Real Title"


def test_extract_title_falls_back_to_filename():
    assert extract_title("no headings here\n", "docs/corpus/fastapi-cli.md") == "fastapi cli"


def test_resolve_includes_inlines_referenced_file_as_fenced_code(tmp_path: Path):
    (tmp_path / "docs_src" / "tut").mkdir(parents=True)
    (tmp_path / "docs_src" / "tut" / "t001.py").write_text(
        "from fastapi import FastAPI\n\napp = FastAPI()\n", encoding="utf-8"
    )
    text = "Prose above.\n\n{* ../../docs_src/tut/t001.py hl[1] *}\n\nProse below.\n"

    body, unresolved = resolve_includes(text, tmp_path)

    assert unresolved == []
    assert "```python" in body
    assert "app = FastAPI()" in body
    assert "{*" not in body


def test_resolve_includes_drops_repeats_of_the_same_file(tmp_path: Path):
    # The docs re-include one file many times to highlight different lines.
    # Highlighting survives none of this pipeline, so repeats would only add
    # near-identical chunks competing for the same top-k slots.
    (tmp_path / "docs_src").mkdir()
    (tmp_path / "docs_src" / "t.py").write_text("app = FastAPI()\n", encoding="utf-8")
    text = "{* ../../docs_src/t.py hl[1] *}\n\ntext\n\n{* ../../docs_src/t.py hl[2] *}\n"

    body, _ = resolve_includes(text, tmp_path)

    assert body.count("app = FastAPI()") == 1


def test_parse_line_ranges_reads_mixed_ranges_and_single_lines():
    assert parse_line_ranges(" ln[1:9,29:35] hl[9] ") == [(1, 9), (29, 35)]
    assert parse_line_ranges(" ln[6,19:20] hl[20] ") == [(6, 6), (19, 20)]
    assert parse_line_ranges(" hl[3] ") == []


def test_parse_line_ranges_falls_back_to_the_whole_file_when_malformed():
    # Showing too much is a far smaller error than silently showing nothing.
    assert parse_line_ranges(" ln[abc] ") == []


def test_select_lines_keeps_one_based_inclusive_ranges_in_order():
    code = "\n".join(f"line{i}" for i in range(1, 11))

    assert select_lines(code, [(1, 3)]) == "line1\nline2\nline3"
    assert select_lines(code, [(9, 10), (1, 2)]) == "line9\nline10\nline1\nline2"
    assert select_lines(code, []) == code


def test_select_lines_clamps_ranges_past_the_end_of_the_file():
    assert select_lines("a\nb", [(1, 99)]) == "a\nb"


def test_resolve_includes_honours_line_ranges(tmp_path: Path):
    # 48 directives in this corpus quote a few lines of a file; inlining the
    # whole thing buries the point of the example in unrelated context.
    (tmp_path / "docs_src").mkdir()
    (tmp_path / "docs_src" / "t.py").write_text(
        "\n".join(f"line{i}" for i in range(1, 11)), encoding="utf-8"
    )

    body, unresolved = resolve_includes("{* ../../docs_src/t.py ln[2:4] hl[3] *}\n", tmp_path)

    assert "line2\nline3\nline4" in body
    assert "line1" not in body
    assert "line9" not in body
    assert unresolved == []


def test_different_line_ranges_of_one_file_are_not_treated_as_duplicates(tmp_path: Path):
    # Keying dedupe on path alone would drop a tutorial's later steps.
    (tmp_path / "docs_src").mkdir()
    (tmp_path / "docs_src" / "t.py").write_text(
        "\n".join(f"line{i}" for i in range(1, 11)), encoding="utf-8"
    )
    text = "{* ../../docs_src/t.py ln[1:2] *}\n\n{* ../../docs_src/t.py ln[5:6] *}\n"

    body, _ = resolve_includes(text, tmp_path)

    assert "line1" in body
    assert "line5" in body


def test_the_same_slice_twice_is_still_deduped(tmp_path: Path):
    (tmp_path / "docs_src").mkdir()
    (tmp_path / "docs_src" / "t.py").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    text = "{* ../../docs_src/t.py ln[1:2] hl[1] *}\n\n{* ../../docs_src/t.py ln[1:2] hl[2] *}\n"

    body, _ = resolve_includes(text, tmp_path)

    assert body.count("alpha") == 1


def test_resolve_includes_records_missing_targets_instead_of_failing(tmp_path: Path):
    text = "{* ../../docs_src/gone.py *}\n"

    body, unresolved = resolve_includes(text, tmp_path)

    assert unresolved == ["../../docs_src/gone.py"]
    assert "{*" not in body


def test_resolve_includes_ignores_directives_shown_inside_a_code_block(tmp_path: Path):
    (tmp_path / "docs_src").mkdir()
    (tmp_path / "docs_src" / "t.py").write_text("app = FastAPI()\n", encoding="utf-8")
    text = "How to include a file:\n\n```\n{* ../../docs_src/t.py *}\n```\n"

    body, unresolved = resolve_includes(text, tmp_path)

    assert "{* ../../docs_src/t.py *}" in body
    assert "app = FastAPI()" not in body
    assert unresolved == []


def test_resolve_includes_cannot_escape_the_include_root(tmp_path: Path):
    outside = tmp_path.parent / "secret.py"
    outside.write_text("SECRET = 1\n", encoding="utf-8")
    root = tmp_path / "root"
    root.mkdir()

    body, unresolved = resolve_includes("{* ../../../secret.py *}\n", root)

    assert "SECRET" not in body
    assert unresolved == ["../../../secret.py"]


def test_parse_markdown_produces_a_clean_doc(tmp_path: Path):
    (tmp_path / "docs_src").mkdir()
    (tmp_path / "docs_src" / "t.py").write_text("app = FastAPI()\n", encoding="utf-8")
    text = (
        "---\nhide:\n  - nav\n---\n\n"
        "# Query Parameters { #query-parameters }\n\n"
        "Intro prose.\n\n"
        "{* ../../docs_src/t.py *}\n\n"
        "## Defaults { #defaults }\n\nMore prose.\n"
    )

    doc = parse_markdown(text, "docs/corpus/tutorial/query-params.md", tmp_path)

    assert doc.title == "Query Parameters"
    assert doc.source_path == "docs/corpus/tutorial/query-params.md"
    assert doc.unresolved_includes == []
    assert "hide:" not in doc.body
    assert "{ #defaults }" not in doc.body
    assert "## Defaults" in doc.body
    assert "app = FastAPI()" in doc.body


def test_parse_file_labels_the_doc_with_a_repo_relative_posix_path(tmp_path: Path):
    doc_path = tmp_path / "docs" / "corpus" / "tutorial" / "first-steps.md"
    doc_path.parent.mkdir(parents=True)
    doc_path.write_text("# First Steps\n\nprose\n", encoding="utf-8")

    doc = parse_file(doc_path, tmp_path)

    assert doc.source_path == "docs/corpus/tutorial/first-steps.md"
    assert doc.title == "First Steps"
