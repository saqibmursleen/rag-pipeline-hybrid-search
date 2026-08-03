"""Score any pipeline configuration against the fixed eval set.

One script with a `--retriever` flag, rather than one script per milestone, so
that every row in the README table was produced by the same loader, the same
matching rule and the same arithmetic. If the harness differs between rows, the
delta between them is part retrieval improvement and part harness, with no way
to separate the two after the fact.

`results.jsonl` is append-only for the same reason. Milestone 6's acceptance
criterion is "no regression > 2 questions vs Milestone 5", which needs Milestone
5's *per-question* outcomes to still exist - a scoreboard that gets overwritten
cannot answer it.

Usage:
    python -m eval.run_eval --stage retrieval --retriever stub
    python -m eval.run_eval --stage retrieval --retriever dense --no-write
    python -m eval.run_eval --stage answer --retriever dense
    python -m eval.run_eval --stage answer --retriever dense --no-context
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from eval.metrics import (
    HEADING_MATCH_RULE,
    AnswerReport,
    AnswerResult,
    QuestionResult,
    RetrievalReport,
    VerificationMetrics,
    build_answer_report,
    build_retrieval_report,
    build_verification_metrics,
    score_answer,
    score_question,
)
from eval.retrievers import RETRIEVER_NAMES, Retriever, build_retriever
from eval.schema import EvalQuestion, EvalSetError, load_eval_set, summarise
from src.generation.generate import generate_grounded, generate_naive, looks_like_refusal
from src.providers.llm import LLMProvider
from src.verification.entailment import verify_answer

GENERATION_METHODS = ("naive", "grounded")

DEFAULT_EVAL_SET = Path("eval/eval_set.json")
DEFAULT_RESULTS = Path("eval/results.jsonl")
DEFAULT_K = 5


def git_commit() -> str:
    """Short commit, suffixed `-dirty` when the tree has uncommitted changes.

    A results row that cannot be traced back to code is close to worthless, and
    a row produced from a dirty tree is worse than untraceable - it looks
    reproducible and is not. Recording the dirt is cheaper than pretending.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return f"{commit}-dirty" if dirty else commit
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def eval_set_fingerprint(path: Path) -> str:
    """Short content hash of the eval set file.

    The question count alone does not identify the ruler: editing a gold label
    or an `expected_answer_contains` string changes what every row means while
    leaving the count untouched. Milestone 3 ended with the eval set being
    deliberately expanded (10 lexical questions added so Milestone 4's
    acceptance criterion could be tested at all), which is exactly the situation
    where a row needs to say which version of the questions produced it.
    """
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    except OSError:
        return "unknown"


def run_retrieval_stage(
    questions: list[EvalQuestion], retriever: Retriever, k: int
) -> RetrievalReport:
    """Retrieve and score every answerable question.

    Unanswerable questions are skipped rather than scored zero: they have no
    gold chunk, so including them would drag hit@k down by a fixed 6/36 and
    make the number mean something other than what it says. They are the
    refusal metric's business, in the answer stage.
    """
    results: list[QuestionResult] = []
    for question in questions:
        if not question.answerable:
            continue
        retrieved = retriever.retrieve(question.question, k)
        results.append(score_question(question, retrieved, k))
    return build_retrieval_report(results, k)


class AnswerRun:
    """An answer-stage run: the scored report, plus what it cost and produced.

    The generated text is kept alongside the scores because Milestone 3's second
    acceptance criterion is a written failure analysis, and "which questions
    failed" is answerable from scores while "and why" is only answerable from
    the answers themselves.
    """

    def __init__(
        self,
        report: AnswerReport,
        details: list[dict],
        input_tokens: int,
        output_tokens: int,
        verification: VerificationMetrics | None = None,
        entailment_calls: int = 0,
    ) -> None:
        self.report = report
        self.details = details
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.verification = verification
        """Set only when `--verify` ran (Milestone 7). None for naive/unverified grounded runs."""
        self.entailment_calls = entailment_calls
        """Total entailment judge calls across the run - the "N cheap-model

        calls per answer" Milestone 7's cost-note acceptance criterion asks for
        is `entailment_calls / len(details)`.
        """

    @property
    def resolved_models(self) -> list[str]:
        """The model ids the API actually answered with, deduplicated.

        Requesting a floating alias and recording it would be a reproducibility
        hole: the alias moves, and the row would claim a comparison it cannot
        support. More than one entry here means the model changed mid-run, which
        invalidates the row rather than merely annotating it.
        """
        return sorted({detail["model"] for detail in self.details})

    @property
    def spontaneous_refusals(self) -> int:
        """Answers that declined without any refusal mechanism existing.

        Diagnostic, never scored: it is the free baseline Milestone 6's
        sufficiency check has to beat.
        """
        return sum(1 for detail in self.details if detail["looks_like_refusal"])


def run_answer_stage(
    questions: list[EvalQuestion],
    retriever: Retriever,
    provider: LLMProvider,
    k: int,
    *,
    no_context: bool = False,
    generation: str = "naive",
    judge_provider: LLMProvider | None = None,
    verify: bool = False,
) -> AnswerRun:
    """Retrieve, generate and score every question - answerable and not.

    Unlike the retrieval stage, the unanswerable questions are the point here:
    they are the entire refusal metric. They still go through retrieval, because
    refusing when the retriever returned nothing is easy and refusing when it
    returned a confident-looking neighbour is the actual skill being measured.

    `no_context=True` is the control run. It skips retrieval entirely and
    generates from the question alone, which measures how much of the answer
    accuracy is the model's prior knowledge of a public corpus rather than
    anything this pipeline retrieved. Without that number, Milestone 3's answer
    accuracy silently overstates the pipeline.

    `generation="grounded"` (Milestone 6) replaces the naive one-call-no-refusal
    path with the sufficiency-gated, per-sentence-cited one. `judge_provider`
    lets the sufficiency call use a different (cheaper) model than generation;
    it is ignored when `generation="naive"`, which has no judge call at all.

    `verify=True` (Milestone 7, `generation="grounded"` only) runs
    `verify_answer` on the generated `GroundedAnswer` before scoring, using the
    same `judge_provider` as the sufficiency check. Scoring then reads the
    *verified* text - sentences that failed existence or entailment are gone by
    the time `score_answer` sees it, so a hallucinated-but-plausible sentence
    can no longer earn credit it did not actually support.
    """
    results: list[AnswerResult] = []
    details: list[dict] = []
    input_tokens = 0
    output_tokens = 0
    sentences_generated = 0
    sentences_dropped = 0
    citations_shown = 0
    entailment_calls = 0

    for question in questions:
        chunks = [] if no_context else retriever.retrieve(question.question, k)

        if generation == "grounded":
            answer = generate_grounded(
                question.question, chunks, provider, sufficiency_provider=judge_provider
            )
            refused = answer.refused
            sufficiency_reason = answer.sufficiency_reason
        else:
            # Naive generation has no refusal path, so nothing is ever scored
            # as a refusal. Milestone 3's refusal accuracy is 0 by
            # construction, and saying so is more honest than a heuristic that
            # invents the mechanism Milestone 6 is supposed to introduce.
            answer = generate_naive(question.question, chunks, provider)
            refused = False
            sufficiency_reason = ""

        dropped_sentences: list[dict] = []
        if generation == "grounded" and verify:
            verified = verify_answer(answer.answer, chunks, judge_provider or provider)
            # Independent re-check of `verify_answer`'s own invariant, not a
            # repeat of its work: every citation reaching the harness must
            # trace to a chunk that was actually retrieved for this question.
            # If this ever fails, `citation_precision` stopped meaning
            # anything and the bug is in `verify_answer`, not in scoring.
            valid_ids = {chunk.chunk_id for chunk in chunks}
            for sentence in verified.sentences:
                assert all(cid in valid_ids for cid in sentence.citations), (
                    f"{question.id}: verify_answer returned a citation not among "
                    "the ids retrieved for this question"
                )
            answer_text = verified.text
            sentences_generated += verified.sentences_generated
            sentences_dropped += len(verified.dropped_sentences)
            citations_shown += verified.citations_shown
            entailment_calls += verified.entailment_calls
            input_tokens += verified.input_tokens
            output_tokens += verified.output_tokens
            dropped_sentences = [d.model_dump() for d in verified.dropped_sentences]
        else:
            answer_text = answer.text

        result = score_answer(question, answer_text, refused=refused)
        results.append(result)
        details.append(
            {
                "id": question.id,
                "category": question.category.value,
                "answerable": question.answerable,
                "correct": result.correct,
                "refused": refused,
                "sufficiency_reason": sufficiency_reason,
                "model": answer.model,
                "context_chunk_ids": answer.context_chunk_ids,
                "looks_like_refusal": looks_like_refusal(answer.text),
                "answer": answer_text,
                "dropped_sentences": dropped_sentences,
            }
        )
        input_tokens += answer.input_tokens
        output_tokens += answer.output_tokens

    verification = (
        build_verification_metrics(sentences_generated, sentences_dropped, citations_shown)
        if verify and generation == "grounded"
        else None
    )
    return AnswerRun(
        build_answer_report(results),
        details,
        input_tokens,
        output_tokens,
        verification=verification,
        entailment_calls=entailment_calls,
    )


def append_result_row(path: Path, row: dict) -> None:
    """Append one JSON object as a line. Creates the file and its parent if absent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_row(
    report: RetrievalReport,
    retriever_name: str,
    eval_set_path: Path,
    total: int,
    retriever_config: dict | None = None,
) -> dict:
    """Assemble the results.jsonl row.

    `per_question` is a deviation from PLAN.md's four-key row. It is needed for
    Milestone 4's fail->pass flip analysis and Milestone 6's regression check,
    neither of which can be computed from aggregates.

    `retriever_config` is nested inside `pipeline_config` rather than added as a
    sixth top-level key. The strategy name alone does not identify a run: at
    Milestone 3 `dense` covers both sides of the query-prefix A/B, and two rows
    differing only by that would read as a retrieval change.
    """
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "pipeline_config": {
            "stage": "retrieval",
            "retriever": retriever_name,
            "retriever_config": retriever_config or {},
            "k": report.k,
            "heading_match_rule": HEADING_MATCH_RULE,
            "eval_set": eval_set_path.as_posix(),
            "eval_set_questions": total,
            "eval_set_sha": eval_set_fingerprint(eval_set_path),
        },
        "metrics": {
            "overall": report.overall.model_dump(),
            "by_category": {
                category: metrics.model_dump()
                for category, metrics in report.by_category.items()
            },
        },
        "per_question": [result.model_dump() for result in report.per_question],
    }


def render_report(report: RetrievalReport, retriever_name: str) -> str:
    lines = [
        f"retriever={retriever_name}  k={report.k}  "
        f"questions={report.overall.questions}  rule={HEADING_MATCH_RULE}",
        "",
        f"  {'category':<18} {'n':>3}  {'hit@' + str(report.k):>7}  {'MRR':>6}",
        f"  {'-' * 18} {'-' * 3}  {'-' * 7}  {'-' * 6}",
    ]
    for category, metrics in report.by_category.items():
        lines.append(
            f"  {category:<18} {metrics.questions:>3}  "
            f"{metrics.hit_at_k:>7.3f}  {metrics.mrr:>6.3f}"
        )
    lines.append(
        f"  {'OVERALL':<18} {report.overall.questions:>3}  "
        f"{report.overall.hit_at_k:>7.3f}  {report.overall.mrr:>6.3f}"
    )

    # The gap is the reordering headroom - what a reranker could win without
    # retrieving anything new. Worth seeing on every run, not just at M5.
    gap = round(report.overall.hit_at_k - report.overall.mrr, 4)
    lines.extend(["", f"  reordering headroom (hit@{report.k} - MRR): {gap:.3f}"])

    missed = [result.id for result in report.per_question if not result.hit]
    if missed:
        lines.append(f"  missed ({len(missed)}): {', '.join(missed)}")
    return "\n".join(lines)


def build_answer_row(
    run: AnswerRun,
    retriever_name: str,
    generation_model: str,
    eval_set_path: Path,
    total: int,
    k: int,
    *,
    no_context: bool,
    generation: str = "naive",
    judge_model: str | None = None,
    retriever_config: dict | None = None,
    verify: bool = False,
) -> dict:
    """The answer-stage row. Same five keys as the retrieval row, different metrics."""
    metrics: dict = {
        "answer_accuracy": run.report.answer_accuracy,
        "refusal_accuracy": run.report.refusal_accuracy,
        "false_refusals": run.report.false_refusals,
        "spontaneous_refusals": run.spontaneous_refusals,
        "input_tokens": run.input_tokens,
        "output_tokens": run.output_tokens,
    }
    if run.verification is not None:
        metrics["verification"] = run.verification.model_dump()
        metrics["verification"]["entailment_calls"] = run.entailment_calls

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "pipeline_config": {
            "stage": "answer",
            "retriever": "none (control)" if no_context else retriever_name,
            "retriever_config": {} if no_context else (retriever_config or {}),
            "generation": generation,
            "generation_model": generation_model,
            "judge_model": judge_model if generation == "grounded" else None,
            "resolved_models": run.resolved_models,
            "temperature": 0.0,
            "no_context_control": no_context,
            "verify": verify,
            "k": k,
            "eval_set": eval_set_path.as_posix(),
            "eval_set_questions": total,
            "eval_set_sha": eval_set_fingerprint(eval_set_path),
        },
        "metrics": metrics,
        "per_question": run.details,
    }


def render_answer_report(
    run: AnswerRun,
    retriever_name: str,
    model: str,
    *,
    no_context: bool,
    generation: str = "naive",
    verify: bool = False,
) -> str:
    report = run.report
    answerable = sum(1 for result in report.per_question if result.answerable)
    unanswerable = len(report.per_question) - answerable
    label = "none (no-context control)" if no_context else retriever_name

    lines = [
        f"stage=answer  retriever={label}  generation={generation}  model={model}"
        + ("  verify=on" if verify else ""),
        "",
        f"  answer accuracy    {report.answer_accuracy:>6.3f}   ({answerable} answerable)",
        f"  refusal accuracy   {report.refusal_accuracy:>6.3f}   ({unanswerable} unanswerable)",
        f"  false refusals     {report.false_refusals:>6}",
    ]
    if generation == "naive":
        lines.append(
            f"  spontaneous refusals {run.spontaneous_refusals:>4}   (diagnostic; no refusal path exists)"
        )
    if run.verification is not None:
        v = run.verification
        answers_generated = sum(1 for detail in run.details if not detail["refused"])
        per_answer = round(run.entailment_calls / answers_generated, 2) if answers_generated else 0.0
        lines.extend(
            [
                f"  sentences generated {v.sentences_generated:>4}",
                f"  sentences dropped   {v.sentences_dropped:>4}   (drop rate {v.drop_rate:.3f})",
                f"  citation precision  {v.citation_precision:>6.3f}   ({v.citations_shown} shown)",
                f"  entailment calls    {run.entailment_calls:>4}   ({per_answer} per answered question)",
            ]
        )
    lines.append(f"  tokens             {run.input_tokens:>6} in / {run.output_tokens} out")

    missed = [
        result.id
        for result in report.per_question
        if result.answerable and not result.correct
    ]
    if missed:
        lines.append(f"  wrong ({len(missed)}): {', '.join(missed)}")
    not_refused = [
        result.id
        for result in report.per_question
        if not result.answerable and not result.correct
    ]
    if not_refused:
        lines.append(f"  answered anyway ({len(not_refused)}): {', '.join(not_refused)}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m eval.run_eval", description=__doc__)
    parser.add_argument("--stage", choices=("retrieval", "answer"), default="retrieval")
    parser.add_argument("--retriever", choices=RETRIEVER_NAMES, default="stub")
    parser.add_argument("-k", "--top-k", type=int, default=DEFAULT_K)
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="print the report without appending to results.jsonl (use while iterating)",
    )
    parser.add_argument(
        "--no-context",
        action="store_true",
        help=(
            "answer stage only: generate with an empty context, skipping retrieval. "
            "Measures how much of the answer accuracy is the model's prior knowledge "
            "of a public corpus rather than anything this pipeline retrieved."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="override the generation model id (default: the Milestone 3 choice in src/providers/llm.py)",
    )
    parser.add_argument(
        "--generation",
        choices=GENERATION_METHODS,
        default="naive",
        help=(
            "answer stage only: 'naive' (Milestone 3, no refusal path) or "
            "'grounded' (Milestone 6, sufficiency-gated with per-sentence citations)"
        ),
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help=(
            "answer stage, --generation grounded only (Milestone 7): mechanically "
            "verify every citation (existence + entailment) before scoring, dropping "
            "sentences that fail either check."
        ),
    )
    return parser.parse_args(argv)


def build_provider(model: str | None = None) -> LLMProvider:
    """The one place the eval decides what generates. A seam, so tests stay free."""
    from src.providers.llm import OpenAIProvider

    return OpenAIProvider(model)


def build_judge_provider(model: str | None = None) -> LLMProvider:
    """The sufficiency judge's provider - defaults to `DEFAULT_JUDGE_MODEL`, not

    the generation model, so overriding `--model` for generation does not
    silently also change what judges sufficiency.
    """
    from src.providers.llm import DEFAULT_JUDGE_MODEL, OpenAIProvider

    return OpenAIProvider(model or DEFAULT_JUDGE_MODEL)


def _run_answer(args: argparse.Namespace, questions: list[EvalQuestion], retriever: Retriever) -> int:
    """The answer stage, including the no-context control."""
    provider = build_provider(args.model)
    judge_provider = build_judge_provider() if args.generation == "grounded" else None
    try:
        run = run_answer_stage(
            questions,
            retriever,
            provider,
            args.top_k,
            no_context=args.no_context,
            generation=args.generation,
            judge_provider=judge_provider,
            verify=args.verify,
        )
    except RuntimeError as exc:
        # Overwhelmingly this is the missing/placeholder API key, and it is
        # worth failing on the first question rather than the forty-second.
        print(exc)
        return 2

    model = getattr(provider, "model", "unknown")
    print(
        render_answer_report(
            run,
            retriever.name,
            model,
            no_context=args.no_context,
            generation=args.generation,
            verify=args.verify,
        )
    )

    if args.no_write:
        print("\n(--no-write: nothing appended)")
        return 0

    append_result_row(
        args.results,
        build_answer_row(
            run,
            retriever.name,
            model,
            args.eval_set,
            len(questions),
            args.top_k,
            no_context=args.no_context,
            generation=args.generation,
            judge_model=getattr(judge_provider, "model", None),
            retriever_config=getattr(retriever, "config", None),
            verify=args.verify,
        ),
    )
    print(f"\nappended 1 row to {args.results.as_posix()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.no_context and args.stage != "answer":
        print("--no-context only applies to --stage answer; retrieval has no context to withhold.")
        return 2

    if args.verify and (args.stage != "answer" or args.generation != "grounded"):
        print("--verify only applies to --stage answer --generation grounded; naive answers carry no citations to verify.")
        return 2

    try:
        questions = load_eval_set(args.eval_set)
    except EvalSetError as exc:
        print(exc)
        return 1

    if not questions:
        print(f"{args.eval_set} is empty; author some questions first (PLAN.md M2 task 2).")
        return 1

    summary = summarise(questions)
    if summary.shortfalls:
        # A warning, not a failure: the set has to be runnable while it is
        # being written, or it cannot be written incrementally.
        print("eval set is incomplete against PLAN.md's targets:")
        print(summary.render())
        print()

    try:
        retriever = build_retriever(args.retriever)
    except NotImplementedError as exc:
        print(exc)
        return 2

    if args.stage == "answer":
        return _run_answer(args, questions, retriever)

    report = run_retrieval_stage(questions, retriever, args.top_k)
    print(render_report(report, retriever.name))

    if args.no_write:
        print("\n(--no-write: nothing appended)")
        return 0

    row = build_row(
        report,
        retriever.name,
        args.eval_set,
        len(questions),
        # Optional by design: the protocol does not require it, so a retriever
        # with nothing worth recording (the stub, a test fake) stays conformant.
        retriever_config=getattr(retriever, "config", None),
    )
    append_result_row(args.results, row)
    print(f"\nappended 1 row to {args.results.as_posix()}")
    return 0


if __name__ == "__main__":
    from src.db import close_pool

    try:
        raise SystemExit(main())
    finally:
        # Mirrors src/db.py's __main__: without it the pool's worker threads
        # outlive main() and psycopg_pool complains on interpreter shutdown.
        close_pool()
