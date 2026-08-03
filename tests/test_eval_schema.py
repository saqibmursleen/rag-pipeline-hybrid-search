"""Eval set schema tests.

The thing being tested here is not really the model, it is the *strictness*.
Every rule in schema.py exists to convert a silent permanent zero into a loud
load-time failure, so each test below is a mislabelled question that must not
be allowed through. No database, no models, no network.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from eval.schema import (
    Category,
    EvalQuestion,
    EvalSetError,
    load_eval_set,
    summarise,
)

ANSWERABLE = {
    "id": "q001",
    "question": "How do you declare a query parameter with a default value?",
    "answerable": True,
    "category": "paraphrase",
    "gold_source_path": "docs/corpus/tutorial/query-params.md",
    "gold_heading_path": "Query Parameters > Defaults",
    "expected_answer_contains": ["default value", "function parameter"],
    "notes": "tests basic dense retrieval",
}

UNANSWERABLE = {
    "id": "q031",
    "question": "How do you configure FastAPI's built-in Redis cache?",
    "answerable": False,
    "category": "unanswerable",
    "gold_source_path": None,
    "gold_heading_path": None,
    "expected_answer_contains": [],
    "notes": "plausible, but there is no such feature",
}


def question(**overrides: object) -> dict:
    return {**ANSWERABLE, **overrides}


def write_set(tmp_path, entries: object):
    path = tmp_path / "eval_set.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


class TestValidQuestions:
    def test_answerable_round_trips(self):
        parsed = EvalQuestion.model_validate(ANSWERABLE)
        assert parsed.id == "q001"
        assert parsed.category is Category.PARAPHRASE
        assert parsed.gold_heading_path == "Query Parameters > Defaults"

    def test_unanswerable_round_trips(self):
        parsed = EvalQuestion.model_validate(UNANSWERABLE)
        assert parsed.answerable is False
        assert parsed.gold_source_path is None
        assert parsed.expected_answer_contains == []

    def test_empty_heading_path_means_above_the_first_heading(self):
        parsed = EvalQuestion.model_validate(question(gold_heading_path=""))
        assert parsed.gold_heading_path == ""

    def test_notes_are_optional(self):
        entry = question()
        del entry["notes"]
        assert EvalQuestion.model_validate(entry).notes == ""


class TestNormalisation:
    @pytest.mark.parametrize(
        "raw",
        ["Query Parameters>Defaults", "Query Parameters  >  Defaults", " Query Parameters > Defaults "],
    )
    def test_heading_path_spacing_is_canonicalised(self, raw: str):
        # The scoring rule compares segments, so two spellings of one heading
        # path must not be able to disagree.
        parsed = EvalQuestion.model_validate(question(gold_heading_path=raw))
        assert parsed.gold_heading_path == "Query Parameters > Defaults"

    def test_backslash_source_path_is_normalised(self):
        parsed = EvalQuestion.model_validate(
            question(gold_source_path="docs\\corpus\\tutorial\\query-params.md")
        )
        assert parsed.gold_source_path == "docs/corpus/tutorial/query-params.md"

    def test_empty_heading_segment_is_rejected_not_repaired(self):
        with pytest.raises(ValidationError, match="empty segment"):
            EvalQuestion.model_validate(question(gold_heading_path="Query Parameters >  > Defaults"))

    @pytest.mark.parametrize("path", ["./docs/corpus/index.md", "/docs/corpus/index.md"])
    def test_non_relative_source_path_is_rejected(self, path: str):
        with pytest.raises(ValidationError, match="repo-relative"):
            EvalQuestion.model_validate(question(gold_source_path=path))


class TestAnswerableShape:
    def test_missing_gold_source_path_is_rejected(self):
        with pytest.raises(ValidationError, match="requires gold_source_path"):
            EvalQuestion.model_validate(question(gold_source_path=None))

    def test_missing_gold_heading_path_is_rejected(self):
        with pytest.raises(ValidationError, match="requires gold_heading_path"):
            EvalQuestion.model_validate(question(gold_heading_path=None))

    def test_empty_expected_answer_contains_is_rejected(self):
        # An empty list would make the M3+ answer metric pass this question
        # unconditionally, inflating the score rather than measuring anything.
        with pytest.raises(ValidationError, match="expected_answer_contains"):
            EvalQuestion.model_validate(question(expected_answer_contains=[]))

    def test_blank_expected_string_is_rejected(self):
        # `""` is a substring of every answer, so it passes always.
        with pytest.raises(ValidationError, match="blank strings"):
            EvalQuestion.model_validate(question(expected_answer_contains=["default value", "  "]))

    def test_unanswerable_category_on_answerable_question_is_rejected(self):
        with pytest.raises(ValidationError, match="must not use the 'unanswerable' category"):
            EvalQuestion.model_validate(question(category="unanswerable"))


class TestUnanswerableShape:
    def test_stale_gold_path_is_rejected(self):
        with pytest.raises(ValidationError, match="null gold labels"):
            EvalQuestion.model_validate(
                {**UNANSWERABLE, "gold_source_path": "docs/corpus/index.md"}
            )

    def test_expected_answer_contains_is_rejected(self):
        with pytest.raises(ValidationError, match="no expected_answer_contains"):
            EvalQuestion.model_validate({**UNANSWERABLE, "expected_answer_contains": ["redis"]})

    def test_answerable_category_on_unanswerable_question_is_rejected(self):
        with pytest.raises(ValidationError, match="must use the 'unanswerable' category"):
            EvalQuestion.model_validate({**UNANSWERABLE, "category": "paraphrase"})


class TestFieldHygiene:
    def test_unknown_field_is_rejected(self):
        # A typo'd key that is silently ignored is the exact failure this schema
        # exists to prevent.
        with pytest.raises(ValidationError):
            EvalQuestion.model_validate(question(gold_souce_path="docs/corpus/index.md"))

    @pytest.mark.parametrize("bad_id", ["1", "q1", "q0001", "Q001", "qabc", ""])
    def test_malformed_id_is_rejected(self, bad_id: str):
        with pytest.raises(ValidationError, match="q001"):
            EvalQuestion.model_validate(question(id=bad_id))

    def test_blank_question_is_rejected(self):
        with pytest.raises(ValidationError, match="must not be blank"):
            EvalQuestion.model_validate(question(question="   "))

    def test_unknown_category_is_rejected(self):
        with pytest.raises(ValidationError):
            EvalQuestion.model_validate(question(category="lexical"))


class TestLoadEvalSet:
    def test_loads_a_valid_file(self, tmp_path):
        path = write_set(tmp_path, [ANSWERABLE, UNANSWERABLE])
        loaded = load_eval_set(path)
        assert [q.id for q in loaded] == ["q001", "q031"]

    def test_missing_file(self, tmp_path):
        with pytest.raises(EvalSetError, match="not found"):
            load_eval_set(tmp_path / "nope.json")

    def test_malformed_json(self, tmp_path):
        path = tmp_path / "eval_set.json"
        path.write_text("[{,}]", encoding="utf-8")
        with pytest.raises(EvalSetError, match="not valid JSON"):
            load_eval_set(path)

    def test_top_level_must_be_an_array(self, tmp_path):
        path = write_set(tmp_path, {"questions": [ANSWERABLE]})
        with pytest.raises(EvalSetError, match="must contain a JSON array"):
            load_eval_set(path)

    def test_duplicate_ids_are_rejected(self, tmp_path):
        # Per-question results are joined across milestones by id, so a
        # duplicate silently overwrites one question's history with another's.
        path = write_set(tmp_path, [ANSWERABLE, question(question="A different question?")])
        with pytest.raises(EvalSetError, match="duplicate ids: q001"):
            load_eval_set(path)

    def test_all_problems_are_reported_at_once(self, tmp_path):
        path = write_set(
            tmp_path,
            [
                question(id="q001", gold_source_path=None),
                question(id="q002", expected_answer_contains=[]),
                question(id="bad"),
            ],
        )
        with pytest.raises(EvalSetError) as caught:
            load_eval_set(path)
        message = str(caught.value)
        assert "3 problem(s)" in message
        assert "q001" in message and "q002" in message and "[2]" in message

    def test_non_object_entry_is_reported_with_its_index(self, tmp_path):
        path = write_set(tmp_path, [ANSWERABLE, "q002"])
        with pytest.raises(EvalSetError, match=r"\[1\]: expected an object"):
            load_eval_set(path)


class TestSummarise:
    def test_counts_and_shortfalls(self):
        questions = [
            EvalQuestion.model_validate(question(id=f"q{index:03d}"))
            for index in range(1, 11)
        ] + [EvalQuestion.model_validate(UNANSWERABLE)]

        summary = summarise(questions)
        assert summary.total == 11
        assert summary.answerable == 10
        assert summary.unanswerable == 1
        assert summary.by_category["paraphrase"] == 10
        # paraphrase target is met, so only the four unmet categories are listed.
        assert len(summary.shortfalls) == 4
        assert any("unanswerable: 1 of 6" in shortfall for shortfall in summary.shortfalls)

    def test_an_incomplete_set_still_loads(self, tmp_path):
        # Authoring 36 questions is incremental; refusing to load a partial file
        # would make the file impossible to write.
        path = write_set(tmp_path, [ANSWERABLE])
        assert len(load_eval_set(path)) == 1

    def test_render_marks_unmet_targets(self):
        summary = summarise([EvalQuestion.model_validate(ANSWERABLE)])
        rendered = summary.render()
        assert "1 questions (1 answerable, 0 unanswerable)" in rendered
        assert "! paraphrase" in rendered
