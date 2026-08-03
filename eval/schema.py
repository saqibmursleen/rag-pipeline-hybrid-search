"""The eval set's schema, and a loader that refuses to accept a broken one.

This file is hand-authored by a human and is the ground truth every metric from
Milestone 3 onward is computed against. That makes its failure mode unusually
nasty: a mislabelled question does not crash anything, it just scores zero
forever, in every milestone, and reads as a retrieval failure. There is no
downstream signal that distinguishes "the retriever missed it" from "the label
was wrong", so the only place to catch it is here, at load time.

Hence the strictness. `extra="forbid"` turns a typo'd field name into an error
instead of a silently ignored line. The cross-field rules make the answerable
and unanswerable shapes mutually exclusive rather than merely conventional. And
`gold_heading_path` is normalised on the way in, because the retrieval metric
compares heading paths segment by segment - `A>B` and `A > B` describe the same
section but would not compare equal, which is exactly the invisible permanent
zero this module exists to prevent.

What is deliberately *not* enforced: the plan's target counts per category. A
partially written eval set has to be loadable, or the file cannot be authored
incrementally. `summarise()` reports the shortfall as data instead.
"""

from __future__ import annotations

import json
from collections import Counter
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

HEADING_SEPARATOR = " > "


class Category(StrEnum):
    """Why a question is in the set - i.e. which retrieval behaviour it probes.

    This field is a deviation from PLAN.md's schema, which carries only a
    free-text `notes`. It exists because Milestone 4's acceptance criterion is a
    claim about one category ("at least the exact-term category shows
    improvement"), and an aggregate over 30 questions cannot test a claim about
    8 of them: a gain in paraphrase questions silently cancels a loss in
    exact-term ones and the headline number does not move.
    """

    PARAPHRASE = "paraphrase"
    """Natural-language rewording of something the docs state plainly. Dense retrieval should win."""

    EXACT_TERM = "exact_term"
    """Function name, CLI flag, error string, config key, version number. Sparse should win."""

    CODE_OR_TABLE = "code_or_table"
    """The answer lives inside a fenced code block or a table rather than prose."""

    WORDING_MISMATCH = "wording_mismatch"
    """The question's vocabulary deliberately differs from the document's."""

    UNANSWERABLE = "unanswerable"
    """Plausible but absent from the corpus. Scored by refusal, not retrieval."""


# PLAN.md, Milestone 2 task 2. Advisory: `summarise()` reports against these,
# `load_eval_set()` does not enforce them.
TARGET_COUNTS: dict[Category, int] = {
    Category.PARAPHRASE: 10,
    Category.EXACT_TERM: 8,
    Category.CODE_OR_TABLE: 6,
    Category.WORDING_MISMATCH: 6,
    Category.UNANSWERABLE: 6,
}


class EvalQuestion(BaseModel):
    """One eval question and its human-verified gold label."""

    # forbid: this file is typed by hand, so a misspelled key is a likely
    # mistake and a silent one. Better to fail the load than to score against a
    # field that quietly defaulted.
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    answerable: bool
    category: Category

    gold_source_path: str | None = None
    """Repo-relative, forward slashes, matching `ParsedDoc.source_path` exactly.

    Null for unanswerable questions. The format has to match what the ingester
    stored or the metric compares two spellings of the same file and finds no
    hit.
    """

    gold_heading_path: str | None = None
    """The chunk's `heading_path`, or `""` for content above the first heading.

    A *parent* path counts as a match at scoring time, so labelling a section
    one level shallower than the true chunk is safe; labelling it deeper is not.
    Milestone 1 found a related trap worth remembering while authoring: a
    trailing section under 50 tokens is merged into the previous chunk and
    inherits *its* heading path, so the correct label is occasionally not the
    heading the answer appears under in the rendered docs.
    """

    expected_answer_contains: list[str] = []
    """Substrings that must appear (case-insensitively) in a correct answer.

    Required and non-empty for answerable questions: an empty list would make
    the Milestone 3+ answer metric pass the question unconditionally, which is
    worse than having no question at all because it inflates the score.
    """

    notes: str = ""

    @field_validator("id")
    @classmethod
    def _check_id_format(cls, value: str) -> str:
        """`q` followed by three digits, so ids sort lexicographically and stay stable.

        Stable ids matter more than they look: the per-question results in
        `results.jsonl` are joined across milestones by id, and renumbering the
        set would break every historical comparison.
        """
        if len(value) != 4 or value[0] != "q" or not value[1:].isdigit():
            raise ValueError(f"id must look like 'q001', got {value!r}")
        return value

    @field_validator("question")
    @classmethod
    def _check_question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()

    @field_validator("gold_source_path")
    @classmethod
    def _normalise_source_path(cls, value: str | None) -> str | None:
        """Accept a pasted Windows path, store the posix form the ingester used.

        Normalising backslashes cannot change which file is meant, so doing it
        silently is safe; a leading `./` is rejected rather than stripped
        because it more often signals the path was built from the wrong root.
        """
        if value is None:
            return None
        cleaned = value.replace("\\", "/").strip()
        if not cleaned:
            raise ValueError("gold_source_path must not be blank; use null if unanswerable")
        if cleaned.startswith("./") or cleaned.startswith("/"):
            raise ValueError(f"gold_source_path must be repo-relative, got {value!r}")
        return cleaned

    @field_validator("gold_heading_path")
    @classmethod
    def _normalise_heading_path(cls, value: str | None) -> str | None:
        """Collapse whitespace around the `>` separators into the canonical form.

        The scoring rule splits on the separator and compares segments, so
        `Query Parameters>Defaults` and `Query Parameters > Defaults` must not
        be allowed to differ. Empty segments are an error rather than something
        to drop: `A >  > B` is a typo, and guessing which of the two readings
        was meant would be inventing a gold label.
        """
        if value is None:
            return None
        if not value.strip():
            return ""
        segments = [segment.strip() for segment in value.split(">")]
        if any(not segment for segment in segments):
            raise ValueError(f"gold_heading_path has an empty segment: {value!r}")
        return HEADING_SEPARATOR.join(segments)

    @field_validator("expected_answer_contains")
    @classmethod
    def _check_expected_strings(cls, value: list[str]) -> list[str]:
        stripped = [item.strip() for item in value]
        if any(not item for item in stripped):
            raise ValueError("expected_answer_contains must not contain blank strings")
        return stripped

    @model_validator(mode="after")
    def _check_shape_matches_answerability(self) -> EvalQuestion:
        """Make the two shapes mutually exclusive instead of merely conventional.

        An unanswerable question carrying a gold path is not a harmless leftover
        - it means the author changed their mind about the question and edited
        it halfway, and whichever field is stale will quietly decide how the
        question scores.
        """
        if self.answerable:
            if self.category is Category.UNANSWERABLE:
                raise ValueError("answerable question must not use the 'unanswerable' category")
            if self.gold_source_path is None:
                raise ValueError("answerable question requires gold_source_path")
            if self.gold_heading_path is None:
                raise ValueError(
                    "answerable question requires gold_heading_path "
                    "(use \"\" for content above the first heading)"
                )
            if not self.expected_answer_contains:
                raise ValueError(
                    "answerable question requires at least one expected_answer_contains string"
                )
        else:
            if self.category is not Category.UNANSWERABLE:
                raise ValueError(
                    f"unanswerable question must use the 'unanswerable' category, "
                    f"got {self.category.value!r}"
                )
            if self.gold_source_path is not None or self.gold_heading_path is not None:
                raise ValueError("unanswerable question must have null gold labels")
            if self.expected_answer_contains:
                raise ValueError("unanswerable question must have no expected_answer_contains")
        return self


class EvalSetError(ValueError):
    """Raised when the eval set file is unusable, with the offending question identified."""


def load_eval_set(path: str | Path) -> list[EvalQuestion]:
    """Parse and validate `eval_set.json`, or raise `EvalSetError` explaining why not.

    Errors name the array index and the question id where possible. Validating
    every entry before raising - rather than stopping at the first - is a
    concession to how this file gets written: a human fixing 36 hand-typed
    questions wants the whole list of problems, not one per run.
    """
    file_path = Path(path)
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvalSetError(f"eval set not found: {file_path}") from exc
    except json.JSONDecodeError as exc:
        raise EvalSetError(f"{file_path} is not valid JSON: {exc}") from exc

    if not isinstance(raw, list):
        raise EvalSetError(
            f"{file_path} must contain a JSON array of questions, got {type(raw).__name__}"
        )

    questions: list[EvalQuestion] = []
    problems: list[str] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            problems.append(f"[{index}]: expected an object, got {type(entry).__name__}")
            continue
        try:
            questions.append(EvalQuestion.model_validate(entry))
        except ValidationError as exc:
            label = entry.get("id", "<no id>")
            for error in exc.errors():
                location = ".".join(str(part) for part in error["loc"]) or "<question>"
                problems.append(f"[{index}] {label}: {location}: {error['msg']}")

    duplicates = sorted(
        question_id
        for question_id, count in Counter(question.id for question in questions).items()
        if count > 1
    )
    if duplicates:
        problems.append(f"duplicate ids: {', '.join(duplicates)}")

    if problems:
        raise EvalSetError(
            f"{file_path} failed validation ({len(problems)} problem(s)):\n  "
            + "\n  ".join(problems)
        )
    return questions


class EvalSetSummary(BaseModel):
    """Counts and shortfalls against the plan's targets. Advisory, never fatal."""

    total: int
    answerable: int
    unanswerable: int
    by_category: dict[str, int]
    shortfalls: list[str]

    def render(self) -> str:
        """One line per category, `!` marking the ones still short of target.

        `shortfalls` carries the same information as data for callers that need
        to branch on it; printing both would say everything twice.
        """
        lines = [
            f"{self.total} questions ({self.answerable} answerable, "
            f"{self.unanswerable} unanswerable)",
        ]
        for category in Category:
            have = self.by_category.get(category.value, 0)
            want = TARGET_COUNTS[category]
            marker = "!" if have < want else " "
            lines.append(f"  {marker} {category.value:<18} {have:>2} / {want}")
        return "\n".join(lines)


def summarise(questions: list[EvalQuestion]) -> EvalSetSummary:
    """Report category coverage against PLAN.md's targets without enforcing it.

    Kept separate from loading so the file stays loadable while it is being
    written. The targets are a mix the plan asks for, not a contract - and if a
    category ends up short, that is a decision to make knowingly rather than a
    reason the harness refuses to run.
    """
    counts = Counter(question.category.value for question in questions)
    shortfalls = [
        f"{category.value}: {counts.get(category.value, 0)} of {want} authored"
        for category, want in TARGET_COUNTS.items()
        if counts.get(category.value, 0) < want
    ]
    return EvalSetSummary(
        total=len(questions),
        answerable=sum(1 for question in questions if question.answerable),
        unanswerable=sum(1 for question in questions if not question.answerable),
        by_category=dict(counts),
        shortfalls=shortfalls,
    )


def main() -> int:
    """`python -m eval.schema [path]` - validate the eval set and print its coverage.

    Exists so the file can be checked while it is being authored, without
    waiting for the retrieval harness to be wired up.
    """
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "eval/eval_set.json"
    try:
        questions = load_eval_set(path)
    except EvalSetError as exc:
        print(exc)
        return 1
    print(summarise(questions).render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
