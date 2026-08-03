"""Metric tests. Every expected value here was worked out by hand.

That is the whole point: these functions decide what the README table claims
about the pipeline, so an arithmetic slip would not read as a bug, it would
read as a retrieval result. Nothing here touches a database or a model.
"""

from __future__ import annotations

import pytest

from eval.metrics import (
    answer_contains_all,
    build_answer_report,
    build_retrieval_report,
    build_verification_metrics,
    first_gold_rank,
    heading_paths_match,
    score_answer,
    score_question,
    split_heading_path,
)
from eval.retrievers import RetrievedChunk
from eval.schema import EvalQuestion

GOLD_PATH = "docs/corpus/tutorial/query-params.md"


def chunk(chunk_id: int, source_path: str = GOLD_PATH, heading_path: str = "Query Parameters"):
    return RetrievedChunk(
        chunk_id=chunk_id,
        source_path=source_path,
        heading_path=heading_path,
        content=f"content {chunk_id}",
        score=1.0,
    )


def answerable(**overrides) -> EvalQuestion:
    return EvalQuestion.model_validate(
        {
            "id": "q001",
            "question": "How do you declare a query parameter with a default value?",
            "answerable": True,
            "category": "paraphrase",
            "gold_source_path": GOLD_PATH,
            "gold_heading_path": "Query Parameters > Defaults",
            "expected_answer_contains": ["default value"],
            **overrides,
        }
    )


class TestHeadingPathMatching:
    def test_split_drops_empty_path(self):
        assert split_heading_path("") == []
        assert split_heading_path("   ") == []

    def test_split_on_separator(self):
        assert split_heading_path("A > B > C") == ["A", "B", "C"]

    def test_identical_paths_match(self):
        assert heading_paths_match("A > B", "A > B")

    def test_gold_shallower_than_chunk_matches(self):
        # Labelled from the rendered docs; the chunk sits one level deeper.
        assert heading_paths_match("A", "A > B > C")

    def test_chunk_shallower_than_gold_matches(self):
        # M1's merge rule: a small trailing section joins its neighbour and
        # inherits that chunk's shallower heading path.
        assert heading_paths_match("A > B > C", "A")

    def test_siblings_do_not_match(self):
        assert not heading_paths_match("A > B", "A > C")

    def test_unrelated_paths_do_not_match(self):
        assert not heading_paths_match("Deployment > Docker", "Security > OAuth2")

    def test_empty_gold_matches_anything_in_the_document(self):
        # Deliberate: an empty gold path labels content above the first heading,
        # and the source-path check is what bounds the leniency.
        assert heading_paths_match("", "Anything > At > All")

    def test_partial_segment_is_not_a_prefix(self):
        # "Query" must not match "Query Parameters" - prefix means segments, not
        # characters, or half the corpus would match half the labels.
        assert not heading_paths_match("Query", "Query Parameters > Defaults")


class TestFirstGoldRank:
    def test_finds_the_first_match_one_based(self):
        retrieved = [chunk(1, source_path="other.md"), chunk(2), chunk(3)]
        assert first_gold_rank(retrieved, GOLD_PATH, "Query Parameters") == 2

    def test_returns_none_when_absent(self):
        retrieved = [chunk(1, source_path="other.md"), chunk(2, source_path="another.md")]
        assert first_gold_rank(retrieved, GOLD_PATH, "Query Parameters") is None

    def test_right_document_wrong_section_is_not_a_hit(self):
        retrieved = [chunk(1, heading_path="Query Parameters > Optional")]
        assert first_gold_rank(retrieved, GOLD_PATH, "Query Parameters > Defaults") is None

    def test_right_section_wrong_document_is_not_a_hit(self):
        retrieved = [chunk(1, source_path="docs/corpus/other.md", heading_path="Query Parameters")]
        assert first_gold_rank(retrieved, GOLD_PATH, "Query Parameters") is None

    def test_reports_the_first_of_several_matches(self):
        retrieved = [chunk(1, source_path="other.md"), chunk(2), chunk(3)]
        assert first_gold_rank(retrieved, GOLD_PATH, "Query Parameters") == 2


class TestScoreQuestion:
    @pytest.mark.parametrize(
        "gold_position, expected_rr",
        [(1, 1.0), (2, 0.5), (3, 1 / 3), (4, 0.25), (5, 0.2)],
    )
    def test_reciprocal_rank_by_position(self, gold_position: int, expected_rr: float):
        retrieved = [
            chunk(index, source_path="other.md" if index != gold_position else GOLD_PATH)
            for index in range(1, 6)
        ]
        result = score_question(answerable(gold_heading_path="Query Parameters"), retrieved, k=5)
        assert result.hit is True
        assert result.first_gold_rank == gold_position
        assert result.reciprocal_rank == pytest.approx(expected_rr)

    def test_miss_scores_zero(self):
        retrieved = [chunk(index, source_path="other.md") for index in range(1, 6)]
        result = score_question(answerable(), retrieved, k=5)
        assert result.hit is False
        assert result.reciprocal_rank == 0.0
        assert result.first_gold_rank is None

    def test_gold_beyond_the_cutoff_is_a_miss(self):
        # Rank 6 and rank 600 both score zero. That flattening is why
        # first_gold_rank is logged per question.
        retrieved = [chunk(index, source_path="other.md") for index in range(1, 6)]
        retrieved.append(chunk(6, heading_path="Query Parameters"))
        result = score_question(answerable(), retrieved, k=5)
        assert result.hit is False
        assert result.retrieved_chunk_ids == [1, 2, 3, 4, 5]

    def test_over_returning_cannot_inflate_the_score(self):
        # A retriever handing back 10 chunks when asked for 5 must not get
        # credit for the tail.
        retrieved = [chunk(index, source_path="other.md") for index in range(1, 10)]
        retrieved.append(chunk(10, heading_path="Query Parameters"))
        assert score_question(answerable(), retrieved, k=5).hit is False

    def test_empty_result_list(self):
        result = score_question(answerable(), [], k=5)
        assert result.hit is False and result.retrieved_chunk_ids == []

    def test_unanswerable_question_is_rejected(self):
        unanswerable = EvalQuestion.model_validate(
            {
                "id": "q031",
                "question": "How do you configure the built-in Redis cache?",
                "answerable": False,
                "category": "unanswerable",
            }
        )
        with pytest.raises(ValueError, match="unanswerable"):
            score_question(unanswerable, [chunk(1)], k=5)


class TestRetrievalReport:
    def _results(self, ranks: list[int | None], categories: list[str] | None = None):
        categories = categories or ["paraphrase"] * len(ranks)
        results = []
        for index, (rank, category) in enumerate(zip(ranks, categories), start=1):
            retrieved = [chunk(position, source_path="other.md") for position in range(1, 6)]
            if rank is not None:
                retrieved[rank - 1] = chunk(rank, heading_path="Query Parameters")
            results.append(
                score_question(
                    answerable(id=f"q{index:03d}", category=category, gold_heading_path="Query Parameters"),
                    retrieved,
                    k=5,
                )
            )
        return results

    def test_all_gold_at_rank_five_is_perfect_hit_and_worst_mrr(self):
        # The saturated-first-stage profile: hit@5 = 1.0, MRR = 0.2. This is the
        # situation a reranker exists to fix.
        report = build_retrieval_report(self._results([5, 5, 5, 5]), k=5)
        assert report.overall.hit_at_k == 1.0
        assert report.overall.mrr == 0.2

    def test_bimodal_retrieval_has_equal_hit_and_mrr(self):
        # Nails it or misses entirely: 3 of 5 at rank 1 gives 0.6 / 0.6, the
        # ceiling case for "great MRR, mediocre hit@5".
        report = build_retrieval_report(self._results([1, 1, 1, None, None]), k=5)
        assert report.overall.hit_at_k == 0.6
        assert report.overall.mrr == 0.6

    def test_mrr_never_exceeds_hit_at_k(self):
        report = build_retrieval_report(self._results([1, 2, 3, None, 5]), k=5)
        assert report.overall.mrr <= report.overall.hit_at_k

    def test_hand_computed_mixed_case(self):
        # ranks 1, 2, 4, miss -> hit@5 = 3/4 = 0.75
        # MRR = (1 + 0.5 + 0.25 + 0) / 4 = 0.4375
        report = build_retrieval_report(self._results([1, 2, 4, None]), k=5)
        assert report.overall.hit_at_k == 0.75
        assert report.overall.mrr == 0.4375

    def test_per_category_breakdown(self):
        report = build_retrieval_report(
            self._results([1, None, 1, 1], ["exact_term", "exact_term", "paraphrase", "paraphrase"]),
            k=5,
        )
        assert report.by_category["exact_term"].hit_at_k == 0.5
        assert report.by_category["paraphrase"].hit_at_k == 1.0
        # The aggregate hides the split, which is why M4's criterion needs the
        # breakdown: 0.75 overall says nothing about the exact-term claim.
        assert report.overall.hit_at_k == 0.75

    def test_empty_result_set_does_not_divide_by_zero(self):
        report = build_retrieval_report([], k=5)
        assert report.overall.questions == 0
        assert report.overall.hit_at_k == 0.0
        assert report.overall.mrr == 0.0


class TestAnswerScoring:
    def test_substring_match_is_case_insensitive(self):
        assert answer_contains_all("The DEFAULT VALUE is used.", ["default value"])

    def test_all_strings_required(self):
        assert not answer_contains_all("The default value is used.", ["default value", "Query()"])

    def test_correct_answerable(self):
        result = score_answer(answerable(), "You give the default value in the signature.", False)
        assert result.correct is True

    def test_refusal_on_answerable_is_incorrect(self):
        # Refusing everything is the trivial way to score 6/6 on the
        # unanswerable set; it has to cost something here.
        result = score_answer(answerable(), "", refused=True)
        assert result.correct is False

    def test_unanswerable_scored_by_refusal(self):
        unanswerable = EvalQuestion.model_validate(
            {
                "id": "q031",
                "question": "How do you configure the built-in Redis cache?",
                "answerable": False,
                "category": "unanswerable",
            }
        )
        assert score_answer(unanswerable, "", refused=True).correct is True
        assert score_answer(unanswerable, "Use RedisMiddleware.", refused=False).correct is False

    def test_report_separates_the_two_accuracies(self):
        unanswerable = EvalQuestion.model_validate(
            {
                "id": "q031",
                "question": "How do you configure the built-in Redis cache?",
                "answerable": False,
                "category": "unanswerable",
            }
        )
        results = [
            score_answer(answerable(id="q001"), "the default value", False),
            score_answer(answerable(id="q002"), "unrelated text", False),
            score_answer(answerable(id="q003"), "", refused=True),
            score_answer(unanswerable, "", refused=True),
        ]
        report = build_answer_report(results)
        # Rounded to 4dp on the way out, so rows in results.jsonl stay readable.
        assert report.answer_accuracy == 0.3333
        assert report.refusal_accuracy == 1.0
        assert report.false_refusals == 1


class TestVerificationMetrics:
    def test_drop_rate_worked_out_by_hand(self):
        metrics = build_verification_metrics(
            sentences_generated=10, sentences_dropped=3, citations_shown=7
        )
        assert metrics.drop_rate == 0.3
        assert metrics.sentences_generated == 10
        assert metrics.sentences_dropped == 3

    def test_zero_sentences_generated_does_not_divide_by_zero(self):
        metrics = build_verification_metrics(
            sentences_generated=0, sentences_dropped=0, citations_shown=0
        )
        assert metrics.drop_rate == 0.0

    def test_citation_precision_is_always_one_by_construction(self):
        # Only sentences that survived verify_answer's checks are ever counted
        # in citations_shown, so precision cannot be anything but 1.0.
        metrics = build_verification_metrics(
            sentences_generated=5, sentences_dropped=1, citations_shown=6
        )
        assert metrics.citation_precision == 1.0

    def test_no_citations_shown_is_still_one_not_undefined(self):
        metrics = build_verification_metrics(
            sentences_generated=2, sentences_dropped=2, citations_shown=0
        )
        assert metrics.citation_precision == 1.0
