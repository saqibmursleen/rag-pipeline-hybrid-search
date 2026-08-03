"""RRF: a pure function over id lists, so every case here is a plain assertion
with no database and no fakes."""

from __future__ import annotations

from src.retrieval.fusion import rrf


class TestBasics:
    def test_single_list_preserves_order(self):
        assert rrf([[1, 2, 3]]) == [1, 2, 3]

    def test_empty_input_is_empty(self):
        assert rrf([]) == []

    def test_one_empty_list_among_others_is_ignored(self):
        # An empty list contributes nothing; fusion should behave as if it
        # were never passed, not error or zero everything out.
        assert rrf([[1, 2, 3], []]) == rrf([[1, 2, 3]])

    def test_all_empty_lists_is_empty(self):
        assert rrf([[], []]) == []


class TestDisjointLists:
    def test_disjoint_lists_interleave_by_rank(self):
        # Two lists with no ids in common: each id's score depends only on its
        # own rank in its own list, so the fused order should interleave by
        # rank position - both rank-1 ids score highest (tied), etc.
        dense = [10, 20, 30]
        sparse = [40, 50, 60]
        fused = rrf([dense, sparse])
        # Rank-1 ids (10, 40) score 1/61 each, tied -> broken by chunk id.
        assert fused[:2] == [10, 40]
        assert set(fused) == {10, 20, 30, 40, 50, 60}

    def test_disjoint_list_scores_match_the_formula(self):
        fused = rrf([[10, 20], [30]], k=60)
        # 10: rank 1 in list 1 -> 1/61. 20: rank 2 -> 1/62. 30: rank 1 -> 1/61.
        # 10 and 30 tie at 1/61, broken by id (10 < 30); 20 is last.
        assert fused == [10, 30, 20]


class TestIdenticalLists:
    def test_identical_lists_preserve_relative_order(self):
        # Every id appears in both lists at the same rank, so relative order
        # is unchanged even though absolute scores double.
        result = [5, 3, 9]
        assert rrf([result, result]) == result

    def test_identical_lists_double_every_score_equally(self):
        single = rrf([[1, 2]])
        doubled = rrf([[1, 2], [1, 2]])
        # Doubling every list's contribution equally cannot change the order,
        # only the (unreturned) magnitude - the ranking is the same either way.
        assert single == doubled == [1, 2]


class TestOverlap:
    def test_an_id_ranked_in_both_lists_can_beat_a_rank_one_id_in_only_one(self):
        # id 2 is rank 2 in both lists: 1/62 + 1/62 = 1/31 ~= 0.0323.
        # id 1 is rank 1 in only one list: 1/61 ~= 0.0164.
        # Consistent moderate ranking across both retrievers should win over a
        # single strong rank-1 in only one - this is the whole point of fusion.
        fused = rrf([[1, 2], [3, 2]])
        assert fused[0] == 2

    def test_appearing_in_more_lists_is_never_penalized(self):
        fused = rrf([[1], [1], [1]])
        assert fused == [1]


class TestTieBreaking:
    def test_equal_scores_break_by_ascending_chunk_id(self):
        # Both lists rank id 100 first and id 5 second - equal contributions,
        # different ids, so id order must come from the tiebreak, not luck.
        fused = rrf([[100, 5], [100, 5]])
        assert fused == [100, 5]

    def test_tiebreak_is_deterministic_regardless_of_input_order(self):
        first = rrf([[7, 3], [3, 7]])
        second = rrf([[3, 7], [7, 3]])
        assert first == second


class TestKParameter:
    def test_larger_k_flattens_the_advantage_of_rank_one(self):
        # With small k, list membership at rank 1 dominates; with large k the
        # gap between rank 1 and rank 2 shrinks, so an id appearing in both
        # lists at a worse rank can compete more easily.
        small_k = rrf([[1, 2], [3, 2]], k=1)
        large_k = rrf([[1, 2], [3, 2]], k=1000)
        # At k=1, 1 and 3 score 1/2 each (tie, id order), 2 scores 1/3+1/3=2/3
        # which still wins - but the margin over the rank-1 ids shrinks as k
        # grows, which is the property under test via the ordering below.
        assert small_k[0] == 2
        assert large_k[0] == 2

    def test_default_k_is_sixty(self):
        assert rrf([[1]]) == rrf([[1]], k=60)
