"""Harness tests: the CLI, the results row, and the retriever registry.

These run against a fake retriever rather than the stub, so nothing here needs
a database. The stub's own job - proving the real query path works - is checked
in the DB-backed test at the bottom.
"""

from __future__ import annotations

import json

import pytest

from eval.metrics import HEADING_MATCH_RULE
from eval.retrievers import RETRIEVER_NAMES, RetrievedChunk, Retriever, build_retriever
from eval.run_eval import append_result_row, build_row, main, run_retrieval_stage
from eval.schema import EvalQuestion

GOLD_PATH = "docs/corpus/tutorial/query-params.md"

ANSWERABLE = {
    "id": "q001",
    "question": "How do you declare a query parameter with a default value?",
    "answerable": True,
    "category": "paraphrase",
    "gold_source_path": GOLD_PATH,
    "gold_heading_path": "Query Parameters",
    "expected_answer_contains": ["default value"],
}

UNANSWERABLE = {
    "id": "q031",
    "question": "How do you configure FastAPI's built-in Redis cache?",
    "answerable": False,
    "category": "unanswerable",
}


class FakeRetriever:
    """Returns a fixed list, with the gold chunk planted at a chosen rank."""

    name = "fake"

    def __init__(self, gold_rank: int | None = 1) -> None:
        self.gold_rank = gold_rank
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        self.calls.append((query, k))
        chunks = []
        for position in range(1, k + 1):
            is_gold = position == self.gold_rank
            chunks.append(
                RetrievedChunk(
                    chunk_id=position,
                    source_path=GOLD_PATH if is_gold else "docs/corpus/other.md",
                    heading_path="Query Parameters",
                    content="...",
                    score=1.0 / position,
                )
            )
        return chunks


def write_set(tmp_path, entries):
    path = tmp_path / "eval_set.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


class TestRunRetrievalStage:
    def test_scores_every_answerable_question(self):
        questions = [
            EvalQuestion.model_validate({**ANSWERABLE, "id": "q001"}),
            EvalQuestion.model_validate({**ANSWERABLE, "id": "q002"}),
        ]
        report = run_retrieval_stage(questions, FakeRetriever(gold_rank=2), k=5)
        assert report.overall.questions == 2
        assert report.overall.hit_at_k == 1.0
        assert report.overall.mrr == 0.5

    def test_unanswerable_questions_are_skipped_not_scored_zero(self):
        # Scoring them zero would drag hit@k down by a fixed fraction and make
        # the number mean something other than what it says.
        questions = [
            EvalQuestion.model_validate(ANSWERABLE),
            EvalQuestion.model_validate(UNANSWERABLE),
        ]
        report = run_retrieval_stage(questions, FakeRetriever(), k=5)
        assert report.overall.questions == 1
        assert [result.id for result in report.per_question] == ["q001"]

    def test_k_is_passed_through_to_the_retriever(self):
        retriever = FakeRetriever()
        run_retrieval_stage([EvalQuestion.model_validate(ANSWERABLE)], retriever, k=20)
        assert retriever.calls == [(ANSWERABLE["question"], 20)]


class TestResultsRow:
    def _row(self, tmp_path):
        questions = [EvalQuestion.model_validate(ANSWERABLE)]
        report = run_retrieval_stage(questions, FakeRetriever(gold_rank=2), k=5)
        return build_row(report, "fake", tmp_path / "eval_set.json", total=1)

    def test_row_has_the_documented_keys(self, tmp_path):
        row = self._row(tmp_path)
        assert set(row) == {
            "timestamp",
            "git_commit",
            "pipeline_config",
            "metrics",
            "per_question",
        }

    def test_pipeline_config_records_what_would_change_the_numbers(self, tmp_path):
        config = self._row(tmp_path)["pipeline_config"]
        assert config["retriever"] == "fake"
        assert config["k"] == 5
        # If the matching rule ever changes, old rows must not silently be
        # reinterpreted under the new one.
        assert config["heading_match_rule"] == HEADING_MATCH_RULE

    def test_per_question_detail_survives_into_the_row(self, tmp_path):
        # M4's flip analysis and M6's regression check both need this; neither
        # can be computed from aggregates.
        per_question = self._row(tmp_path)["per_question"]
        assert per_question[0]["id"] == "q001"
        assert per_question[0]["first_gold_rank"] == 2
        assert per_question[0]["retrieved_chunk_ids"] == [1, 2, 3, 4, 5]

    def test_row_is_json_serialisable(self, tmp_path):
        json.dumps(self._row(tmp_path))

    def test_row_fingerprints_the_eval_set(self, tmp_path):
        # The question count does not identify the ruler: editing a gold label
        # changes what every row means and leaves the count alone.
        path = write_set(tmp_path, [ANSWERABLE])
        report = run_retrieval_stage(
            [EvalQuestion.model_validate(ANSWERABLE)], FakeRetriever(), k=5
        )
        first = build_row(report, "fake", path, total=1)["pipeline_config"]["eval_set_sha"]

        path.write_text(json.dumps([{**ANSWERABLE, "gold_heading_path": "Something Else"}]), encoding="utf-8")
        second = build_row(report, "fake", path, total=1)["pipeline_config"]["eval_set_sha"]
        assert first != second

    def test_missing_eval_set_fingerprints_as_unknown(self, tmp_path):
        report = run_retrieval_stage(
            [EvalQuestion.model_validate(ANSWERABLE)], FakeRetriever(), k=5
        )
        row = build_row(report, "fake", tmp_path / "gone.json", total=1)
        assert row["pipeline_config"]["eval_set_sha"] == "unknown"

    def test_append_is_append_not_overwrite(self, tmp_path):
        path = tmp_path / "nested" / "results.jsonl"
        append_result_row(path, {"run": 1})
        append_result_row(path, {"run": 2})
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert [json.loads(line)["run"] for line in lines] == [1, 2]


class TestRetrieverRegistry:
    def test_stub_is_built(self):
        assert build_retriever("stub").name == "stub"

    def test_dense_is_built(self):
        # Constructing it must not load the embedding model: the provider is
        # lazy, and a registry lookup that downloaded 130 MB would make
        # `--retriever stub` pay for a model it never uses.
        assert build_retriever("dense").name == "dense"

    def test_hybrid_is_built(self):
        assert build_retriever("hybrid").name == "hybrid"

    def test_hybrid_rerank_is_built(self):
        # Constructing it must not load the cross-encoder: the provider is
        # lazy, same reason as dense's embedding provider above.
        assert build_retriever("hybrid+rerank").name == "hybrid+rerank"

    def test_unknown_retriever(self):
        with pytest.raises(ValueError, match="unknown retriever"):
            build_retriever("bm25")

    def test_fake_satisfies_the_protocol(self):
        assert isinstance(FakeRetriever(), Retriever)

    def test_every_advertised_name_is_handled(self):
        # A name in the CLI's choices that the factory does not know would be an
        # argparse-accepted crash.
        for name in RETRIEVER_NAMES:
            try:
                build_retriever(name)
            except NotImplementedError:
                pass


class TestCli:
    def test_missing_eval_set_exits_one(self, tmp_path, capsys):
        code = main(["--eval-set", str(tmp_path / "nope.json"), "--no-write"])
        assert code == 1
        assert "not found" in capsys.readouterr().out

    def test_invalid_eval_set_exits_one(self, tmp_path, capsys):
        path = write_set(tmp_path, [{**ANSWERABLE, "gold_source_path": None}])
        code = main(["--eval-set", str(path), "--no-write"])
        assert code == 1
        assert "requires gold_source_path" in capsys.readouterr().out

    def test_empty_eval_set_exits_one(self, tmp_path, capsys):
        code = main(["--eval-set", str(write_set(tmp_path, [])), "--no-write"])
        assert code == 1
        assert "empty" in capsys.readouterr().out

    def test_no_context_is_rejected_for_the_retrieval_stage(self, capsys):
        assert main(["--stage", "retrieval", "--no-context"]) == 2
        assert "only applies to --stage answer" in capsys.readouterr().out

    def test_incomplete_set_warns_but_still_runs(self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr("eval.run_eval.build_retriever", lambda name: FakeRetriever())
        path = write_set(tmp_path, [ANSWERABLE])
        results = tmp_path / "results.jsonl"
        code = main(["--eval-set", str(path), "--results", str(results), "--retriever", "stub"])
        output = capsys.readouterr().out
        assert code == 0
        assert "incomplete against PLAN.md's targets" in output
        assert results.exists()

    def test_end_to_end_writes_one_row(self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr("eval.run_eval.build_retriever", lambda name: FakeRetriever(gold_rank=3))
        path = write_set(tmp_path, [ANSWERABLE, UNANSWERABLE])
        results = tmp_path / "results.jsonl"

        code = main(["--eval-set", str(path), "--results", str(results), "--retriever", "stub"])
        assert code == 0

        rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1
        assert rows[0]["metrics"]["overall"] == {
            "questions": 1,
            "hit_at_k": 1.0,
            "mrr": round(1 / 3, 4),
        }
        assert "OVERALL" in capsys.readouterr().out

    def test_no_write_leaves_no_row(self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr("eval.run_eval.build_retriever", lambda name: FakeRetriever())
        path = write_set(tmp_path, [ANSWERABLE])
        results = tmp_path / "results.jsonl"
        main(["--eval-set", str(path), "--results", str(results), "--no-write"])
        assert not results.exists()
        assert "nothing appended" in capsys.readouterr().out

    def test_report_shows_the_reordering_headroom(self, tmp_path, capsys, monkeypatch):
        # hit@5 - MRR is what a reranker could win without retrieving anything
        # new; worth seeing on every run, not just at M5.
        monkeypatch.setattr("eval.run_eval.build_retriever", lambda name: FakeRetriever(gold_rank=5))
        path = write_set(tmp_path, [ANSWERABLE])
        main(["--eval-set", str(path), "--no-write"])
        assert "reordering headroom" in capsys.readouterr().out


class ScriptedLLM:
    """Answers from a script keyed by nothing - order only. Records its prompts."""

    model = "scripted"

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts) or ["default value goes in the function parameter"]
        self.prompts: list[str] = []

    def complete(self, system: str, user: str, *, temperature: float = 0.0):
        from src.providers.llm import LLMResponse

        self.prompts.append(user)
        text = self.texts[min(len(self.prompts) - 1, len(self.texts) - 1)]
        return LLMResponse(text=text, model=self.model, input_tokens=10, output_tokens=3)


class TestAnswerStage:
    """The M3 answer stage: naive generation, scored, with the control run."""

    def _main(self, monkeypatch, tmp_path, llm, extra_args=(), entries=(ANSWERABLE, UNANSWERABLE)):
        monkeypatch.setattr("eval.run_eval.build_retriever", lambda name: FakeRetriever())
        monkeypatch.setattr("eval.run_eval.build_provider", lambda model=None: llm)
        path = write_set(tmp_path, list(entries))
        results = tmp_path / "results.jsonl"
        code = main(
            ["--stage", "answer", "--eval-set", str(path), "--results", str(results), *extra_args]
        )
        rows = (
            [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
            if results.exists()
            else []
        )
        return code, rows

    def test_scores_answerable_by_substring_and_unanswerable_by_refusal(
        self, monkeypatch, tmp_path
    ):
        llm = ScriptedLLM("You give the function parameter a default value.")
        code, rows = self._main(monkeypatch, tmp_path, llm)
        assert code == 0
        metrics = rows[0]["metrics"]
        assert metrics["answer_accuracy"] == 1.0
        # Naive generation has no refusal path, so the unanswerable question is
        # answered anyway. 0.0 here is by construction, and it is the entire
        # setup for Milestone 6's sufficiency check.
        assert metrics["refusal_accuracy"] == 0.0

    def test_a_wrong_answer_scores_zero(self, monkeypatch, tmp_path):
        _, rows = self._main(monkeypatch, tmp_path, ScriptedLLM("Something unrelated."))
        assert rows[0]["metrics"]["answer_accuracy"] == 0.0

    def test_unanswerable_questions_are_generated_for_not_skipped(self, monkeypatch, tmp_path):
        # They are the refusal metric. Skipping them the way the retrieval stage
        # does would leave nothing to measure.
        llm = ScriptedLLM("anything")
        self._main(monkeypatch, tmp_path, llm)
        assert len(llm.prompts) == 2

    def test_token_usage_is_totalled(self, monkeypatch, tmp_path):
        _, rows = self._main(monkeypatch, tmp_path, ScriptedLLM("x"))
        assert rows[0]["metrics"]["input_tokens"] == 20
        assert rows[0]["metrics"]["output_tokens"] == 6

    def test_spontaneous_refusals_are_counted_but_not_scored(self, monkeypatch, tmp_path):
        llm = ScriptedLLM("The context does not mention that.")
        _, rows = self._main(monkeypatch, tmp_path, llm)
        assert rows[0]["metrics"]["spontaneous_refusals"] == 2
        # Counted, but the unanswerable question still scores as unrefused:
        # a diagnostic must not quietly become the mechanism.
        assert rows[0]["metrics"]["refusal_accuracy"] == 0.0

    def test_answers_are_kept_for_the_failure_analysis(self, monkeypatch, tmp_path):
        _, rows = self._main(monkeypatch, tmp_path, ScriptedLLM("a specific answer"))
        assert rows[0]["per_question"][0]["answer"] == "a specific answer"
        assert rows[0]["per_question"][0]["context_chunk_ids"] == [1, 2, 3, 4, 5]

    def test_row_records_the_generation_config(self, monkeypatch, tmp_path):
        _, rows = self._main(monkeypatch, tmp_path, ScriptedLLM("x"))
        config = rows[0]["pipeline_config"]
        assert config["stage"] == "answer"
        assert config["generation"] == "naive"
        assert config["generation_model"] == "scripted"
        assert config["temperature"] == 0.0
        assert config["no_context_control"] is False

    def test_row_records_the_model_the_api_resolved_to(self, monkeypatch, tmp_path):
        # A row that names a floating alias cannot support the comparison it
        # claims; the dated id the API answered with is the reproducible one.
        _, rows = self._main(monkeypatch, tmp_path, ScriptedLLM("x"))
        assert rows[0]["pipeline_config"]["resolved_models"] == ["scripted"]


class TestNoContextControl:
    def _run(self, monkeypatch, tmp_path, args):
        llm = ScriptedLLM("default value in the function parameter")
        monkeypatch.setattr("eval.run_eval.build_provider", lambda model=None: llm)
        retriever = FakeRetriever()
        monkeypatch.setattr("eval.run_eval.build_retriever", lambda name: retriever)
        path = write_set(tmp_path, [ANSWERABLE])
        results = tmp_path / "results.jsonl"
        code = main(
            ["--stage", "answer", "--eval-set", str(path), "--results", str(results), *args]
        )
        rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
        return code, rows, llm, retriever

    def test_control_skips_retrieval_entirely(self, monkeypatch, tmp_path):
        _, _, _, retriever = self._run(monkeypatch, tmp_path, ["--no-context"])
        assert retriever.calls == []

    def test_control_prompt_carries_no_chunk_text(self, monkeypatch, tmp_path):
        _, _, llm, _ = self._run(monkeypatch, tmp_path, ["--no-context"])
        assert "..." not in llm.prompts[0]

    def test_control_row_is_labelled_as_such(self, monkeypatch, tmp_path):
        # Two rows that differ only by whether retrieval happened must not be
        # indistinguishable in results.jsonl.
        _, rows, _, _ = self._run(monkeypatch, tmp_path, ["--no-context"])
        assert rows[0]["pipeline_config"]["no_context_control"] is True
        assert rows[0]["pipeline_config"]["retriever"] == "none (control)"

    def test_normal_run_does_retrieve(self, monkeypatch, tmp_path):
        _, _, _, retriever = self._run(monkeypatch, tmp_path, [])
        assert retriever.calls == [(ANSWERABLE["question"], 5)]


class ScriptedGroundedLLM:
    """Plays both the sufficiency judge and the grounded generator.

    Scripted by call order across *all* questions, same pattern as
    `ScriptedLLM` above but returning `complete_json` JSON strings instead of
    free text - grounded generation never calls `complete`.
    """

    model = "scripted-grounded"

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system, user, *, temperature=0.0):
        raise NotImplementedError("grounded generation only calls complete_json")

    def complete_json(self, system, user, json_schema, *, temperature=0.0):
        from src.providers.llm import LLMResponse

        self.calls.append((system, user))
        text = self.texts[min(len(self.calls) - 1, len(self.texts) - 1)]
        return LLMResponse(text=text, model=self.model, input_tokens=10, output_tokens=3)


def sufficient_json(reason: str = "answers it") -> str:
    return json.dumps({"sufficient": True, "reason": reason})


def insufficient_json(reason: str = "not covered") -> str:
    return json.dumps({"sufficient": False, "reason": reason})


def grounded_json(text: str, chunk_id: int = 1) -> str:
    return json.dumps(
        {
            "insufficient_context": False,
            "sentences": [{"text": text, "citations": [chunk_id], "is_transition": False}],
        }
    )


class TestGroundedAnswerStage:
    """Milestone 6 wiring: --generation grounded through the harness."""

    def _main(self, monkeypatch, tmp_path, llm, entries=(ANSWERABLE, UNANSWERABLE)):
        monkeypatch.setattr("eval.run_eval.build_retriever", lambda name: FakeRetriever())
        monkeypatch.setattr("eval.run_eval.build_provider", lambda model=None: llm)
        monkeypatch.setattr("eval.run_eval.build_judge_provider", lambda model=None: llm)
        path = write_set(tmp_path, list(entries))
        results = tmp_path / "results.jsonl"
        code = main(
            [
                "--stage",
                "answer",
                "--generation",
                "grounded",
                "--eval-set",
                str(path),
                "--results",
                str(results),
            ]
        )
        rows = (
            [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
            if results.exists()
            else []
        )
        return code, rows

    def test_a_sufficient_answerable_question_scores_correct(self, monkeypatch, tmp_path):
        llm = ScriptedGroundedLLM(
            sufficient_json(),
            grounded_json("You give the function parameter a default value."),
            insufficient_json(),
        )
        code, rows = self._main(monkeypatch, tmp_path, llm)
        assert code == 0
        assert rows[0]["metrics"]["answer_accuracy"] == 1.0

    def test_a_correctly_refused_unanswerable_question_scores_correct(self, monkeypatch, tmp_path):
        llm = ScriptedGroundedLLM(
            sufficient_json(),
            grounded_json("You give the function parameter a default value."),
            insufficient_json("no Redis mention anywhere in the corpus"),
        )
        code, rows = self._main(monkeypatch, tmp_path, llm)
        assert rows[0]["metrics"]["refusal_accuracy"] == 1.0

    def test_row_records_grounded_generation_and_judge_model(self, monkeypatch, tmp_path):
        llm = ScriptedGroundedLLM(
            sufficient_json(), grounded_json("an answer"), insufficient_json()
        )
        _, rows = self._main(monkeypatch, tmp_path, llm)
        config = rows[0]["pipeline_config"]
        assert config["generation"] == "grounded"
        assert config["judge_model"] == "scripted-grounded"

    def test_per_question_detail_carries_the_refusal_and_reason(self, monkeypatch, tmp_path):
        llm = ScriptedGroundedLLM(
            sufficient_json(), grounded_json("an answer"), insufficient_json("plausible but absent")
        )
        _, rows = self._main(monkeypatch, tmp_path, llm)
        by_id = {row["id"]: row for row in rows[0]["per_question"]}
        assert by_id["q001"]["refused"] is False
        assert by_id["q031"]["refused"] is True
        assert by_id["q031"]["sufficiency_reason"] == "plausible but absent"

    def test_a_refused_answerable_question_scores_incorrect(self, monkeypatch, tmp_path):
        llm = ScriptedGroundedLLM(insufficient_json("too cautious"), insufficient_json())
        _, rows = self._main(monkeypatch, tmp_path, llm)
        by_id = {row["id"]: row for row in rows[0]["per_question"]}
        assert by_id["q001"]["refused"] is True
        assert by_id["q001"]["correct"] is False


def entailment_json(supported: bool) -> str:
    return json.dumps({"supported": supported})


class TestVerifiedAnswerStage:
    """Milestone 7 wiring: --verify through the harness on top of grounded generation."""

    def _main(self, monkeypatch, tmp_path, llm, entries=(ANSWERABLE, UNANSWERABLE)):
        monkeypatch.setattr("eval.run_eval.build_retriever", lambda name: FakeRetriever())
        monkeypatch.setattr("eval.run_eval.build_provider", lambda model=None: llm)
        monkeypatch.setattr("eval.run_eval.build_judge_provider", lambda model=None: llm)
        path = write_set(tmp_path, list(entries))
        results = tmp_path / "results.jsonl"
        code = main(
            [
                "--stage",
                "answer",
                "--generation",
                "grounded",
                "--verify",
                "--eval-set",
                str(path),
                "--results",
                str(results),
            ]
        )
        rows = (
            [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
            if results.exists()
            else []
        )
        return code, rows

    def test_supported_citation_survives_and_scores_correct(self, monkeypatch, tmp_path):
        llm = ScriptedGroundedLLM(
            sufficient_json(),
            grounded_json("You give the function parameter a default value."),
            entailment_json(True),
            insufficient_json(),
        )
        code, rows = self._main(monkeypatch, tmp_path, llm)
        assert code == 0
        assert rows[0]["metrics"]["answer_accuracy"] == 1.0

    def test_unsupported_citation_drops_the_sentence_and_scores_incorrect(self, monkeypatch, tmp_path):
        llm = ScriptedGroundedLLM(
            sufficient_json(),
            grounded_json("You give the function parameter a default value."),
            entailment_json(False),
            insufficient_json(),
        )
        code, rows = self._main(monkeypatch, tmp_path, llm)
        assert code == 0
        assert rows[0]["metrics"]["answer_accuracy"] == 0.0
        by_id = {row["id"]: row for row in rows[0]["per_question"]}
        assert by_id["q001"]["answer"] == ""
        assert len(by_id["q001"]["dropped_sentences"]) == 1

    def test_row_records_verification_metrics(self, monkeypatch, tmp_path):
        llm = ScriptedGroundedLLM(
            sufficient_json(), grounded_json("an answer"), entailment_json(True), insufficient_json()
        )
        _, rows = self._main(monkeypatch, tmp_path, llm)
        verification = rows[0]["metrics"]["verification"]
        assert verification["sentences_generated"] == 1
        assert verification["sentences_dropped"] == 0
        assert verification["citation_precision"] == 1.0
        assert verification["entailment_calls"] == 1
        assert rows[0]["pipeline_config"]["verify"] is True

    # The seeded fake-citation test (PLAN.md's Milestone 7 acceptance criterion)
    # lives in tests/test_entailment.py, not here: generate_grounded's own
    # citation validator (Milestone 6) already rejects an invented id before it
    # can leave generation, so the harness-level path can never actually produce
    # one to feed into verification. Exercising the existence check therefore
    # requires constructing a GroundedAnswer directly, bypassing that guard -
    # see test_entailment.py's module docstring for why that is the right seam.

class TestVerifyCliValidation:
    def test_verify_rejected_without_grounded_generation(self, capsys):
        code = main(["--stage", "answer", "--generation", "naive", "--verify"])
        assert code == 2
        assert "--verify" in capsys.readouterr().out

    def test_verify_rejected_for_retrieval_stage(self, capsys):
        code = main(["--stage", "retrieval", "--verify"])
        assert code == 2
        assert "--verify" in capsys.readouterr().out


class TestAnswerStageErrors:
    def test_missing_api_key_exits_two_with_the_instruction(self, monkeypatch, tmp_path, capsys):
        class NoKeyProvider:
            model = "unused"

            def complete(self, system, user, *, temperature=0.0):
                raise RuntimeError("OPENAI_API_KEY is unset or still the placeholder")

        monkeypatch.setattr("eval.run_eval.build_retriever", lambda name: FakeRetriever())
        monkeypatch.setattr("eval.run_eval.build_provider", lambda model=None: NoKeyProvider())
        path = write_set(tmp_path, [ANSWERABLE])
        assert main(["--stage", "answer", "--eval-set", str(path), "--no-write"]) == 2
        assert "OPENAI_API_KEY" in capsys.readouterr().out


@pytest.mark.usefixtures("_requires_index")
class TestStubRetrieverAgainstTheIndex:
    """The stub's own contract: real chunks, real metadata, same answer twice."""

    def test_returns_k_real_chunks(self):
        results = build_retriever("stub").retrieve("how do i declare a query parameter?", k=5)
        assert len(results) == 5
        assert all(chunk.source_path.startswith("docs/corpus/") for chunk in results)
        assert all(chunk.content for chunk in results)

    def test_is_deterministic_across_instances(self):
        # A new instance, not just a second call: caching must not be what makes
        # this pass, or determinism breaks across processes.
        query = "what is a path operation decorator?"
        first = [chunk.chunk_id for chunk in build_retriever("stub").retrieve(query, k=5)]
        second = [chunk.chunk_id for chunk in build_retriever("stub").retrieve(query, k=5)]
        assert first == second

    def test_different_queries_give_different_samples(self):
        one = [chunk.chunk_id for chunk in build_retriever("stub").retrieve("query params", k=5)]
        two = [chunk.chunk_id for chunk in build_retriever("stub").retrieve("dependencies", k=5)]
        assert one != two
