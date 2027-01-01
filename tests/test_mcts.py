from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import chess
import pytest

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evaluation import ranked_action_scores
from darkboard_mcts.mcts import MCTSConfig
from darkboard_mcts.mcts import search


def matrix(square: chess.Square, value: float) -> tuple[float, ...]:
    values = [0.0] * 64
    values[square] = value
    return tuple(values)


def test_mcts_prefers_high_value_capture_by_value() -> None:
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/8/R6K w - - 0 1",
        legal_actions=("a1a2", "a1a8"),
        opponent_pieces=matrix(chess.A8, 1.0),
    )

    result = search(
        belief,
        config=MCTSConfig(time_budget_seconds=1.0, max_iterations=64, selection_rule="value", seed=7),
    )

    assert result.actions[0] == "a1a8"
    assert result.iterations == 64
    assert result.used_fallback is False


def test_mcts_builds_public_outcome_tree_levels() -> None:
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/8/R6K w - - 0 1",
        legal_actions=("a1a8",),
        opponent_pieces=matrix(chess.A8, 1.0),
        opponent_king=matrix(chess.H8, 1.0),
    )

    result = search(
        belief,
        config=MCTSConfig(time_budget_seconds=1.0, max_iterations=12, selection_rule="visits", seed=3),
    )
    action = result.root.children["a1a8"]

    assert result.iterations == 12
    assert action.visits == 12
    assert set(action.own_outcomes) == {"capture_check"}
    capture = action.own_outcomes.get("capture_check")
    assert capture is not None
    assert "quiet" in capture.opponent_outcomes


def test_mcts_disabled_returns_deterministic_fallback() -> None:
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/8/R6K w - - 0 1",
        legal_actions=("a1a2", "a1a8"),
        opponent_pieces=matrix(chess.A8, 1.0),
    )

    result = search(belief, config=MCTSConfig(enabled=False))

    assert result.actions == tuple(score.uci for score in ranked_action_scores(belief))
    assert result.used_fallback is True
    assert result.iterations == 0


def test_mcts_config_reads_env_and_clamps_budget() -> None:
    with patch.dict(
        "os.environ",
        {
            "DARKBOARD_MCTS_ENABLED": "true",
            "DARKBOARD_MCTS_TIME_BUDGET_SECONDS": "99",
            "DARKBOARD_MCTS_MAX_ITERATIONS": "25",
            "DARKBOARD_MCTS_EXPLORATION": "2.5",
            "DARKBOARD_MCTS_SELECTION_RULE": "value",
            "DARKBOARD_MCTS_SEED": "42",
        },
    ):
        config = MCTSConfig.from_env()

    assert config.enabled is True
    assert config.time_budget_seconds == 8.0
    assert config.max_iterations == 25
    assert config.exploration == 2.5
    assert config.selection_rule == "value"
    assert config.seed == 42


def test_mcts_defaults_to_visit_selection() -> None:
    with patch.dict("os.environ", {}, clear=True):
        config = MCTSConfig.from_env()

    assert config.selection_rule == "visits"


def test_mcts_legal_leaf_branches_include_endgame_urgency() -> None:
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/3P4/4K3 w - - 0 1",
        legal_actions=("d2e3",),
        opponent_pieces=matrix(chess.E3, 1.0),
        ply=600,
    )

    score = ranked_action_scores(belief)[0]
    result = search(
        belief,
        config=MCTSConfig(time_budget_seconds=1.0, max_iterations=1, selection_rule="value", seed=5),
    )
    capture = result.root.children["d2e3"].own_outcomes["capture"]

    assert score.endgame_urgency > 0
    assert capture.value >= score.endgame_urgency


def test_leaf_integrates_every_capture_class_once_even_for_rare_events():
    # Both classes on a3 are possible. The black pawn on b4 is the only
    # attacker and can take the rook. No trial count is needed for this sum.
    pawns = list(matrix(chess.A3, 0.01))
    pawns[chess.B4] = 0.99
    belief = BeliefState(
        chess.WHITE,
        "8/8/8/8/8/8/8/R6K w - - 0 1",
        ("a1a3",),
        opponent_pawns=tuple(pawns),
        opponent_pieces=matrix(chess.A3, 0.02),
    )
    for seed in (0, 22, 9999):
        r = search(belief, config=MCTSConfig(max_iterations=1, seed=seed))
        node = r.root.children["a1a3"]
        own = node.own_outcomes
        assert set(own) == {"pawn_capture", "capture", "quiet"}
        assert own["pawn_capture"].probability == pytest.approx(0.01)
        assert own["capture"].probability == pytest.approx(0.02)
        assert own["capture"].opponent_outcomes["capture_a3"].probability == pytest.approx(0.99)
        pawn_reply = 0.99 * 0.99
        quiet_loss = pawn_reply + (1 - pawn_reply) * 0.10
        assert own["quiet"].opponent_outcomes["capture_a3"].probability == pytest.approx(quiet_loss)
        # The explicit reply replaces the major-piece pawn prior only on quiet moves.
        prior = 500 * 0.38 * 0.99
        assert own["capture"].value == pytest.approx(own["quiet"].value + 360 - prior)
        expected = own["quiet"].value + 0.01 * 100 + 0.02 * 360 - 0.03 * prior
        expected -= 500 * (0.03 * 0.99 + 0.97 * quiet_loss)
        assert node.value == pytest.approx(expected)
        assert r.root.best_value == node.value
    # The loss of a newly captured piece cannot generate a phantom reply.
    unprotected = replace(belief, opponent_pawns=matrix(chess.A3, 0.01))
    node = search(unprotected, config=MCTSConfig(max_iterations=1)).root.children["a1a3"]
    assert all(set(own.opponent_outcomes) == {"quiet"} for own in node.own_outcomes.values())


def test_response_distribution_accounts_for_check_and_every_exposed_man():
    pawns = list(matrix(chess.B4, 1.0))
    pawns[chess.G4] = 0.5
    belief = BeliefState(
        chess.WHITE,
        "8/8/8/8/8/7N/8/R5K1 w - - 0 1",
        ("a1a3",),
        opponent_king=matrix(chess.E3, 0.5),
        opponent_pawns=tuple(pawns),
    )
    action = search(belief, config=MCTSConfig(max_iterations=1)).root.children["a1a3"]
    assert set(action.own_outcomes) == {"quiet", "check"}
    assert sum(o.probability for o in action.own_outcomes.values()) == pytest.approx(1)
    for own in action.own_outcomes.values():
        assert set(own.opponent_outcomes) == {"quiet", "capture_a3", "capture_h3"}
        assert sum(r.probability for r in own.opponent_outcomes.values()) == pytest.approx(1)
    checking = action.own_outcomes["check"].opponent_outcomes
    assert checking["capture_a3"].probability == pytest.approx(0.30)
    assert checking["capture_h3"].probability == pytest.approx(0.07)
    quiet = action.own_outcomes["quiet"].opponent_outcomes
    assert quiet["capture_a3"].probability == pytest.approx(0.99 + 2 * quiet["capture_h3"].probability)
    assert quiet["quiet"].probability == pytest.approx(0.01 * 0.90)


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_wild16_quiet_push_prices_either_pawn_route_once(color):
    pawns = list(matrix(chess.C5, 0.5))
    pawns[chess.E5] = 0.4
    board = chess.Board("8/8/8/8/8/8/2PP4/7K w - - 0 1")
    if color == chess.BLACK:
        board = board.mirror()
        pawns = [pawns[chess.square_mirror(sq)] for sq in chess.SQUARES]
    exposed, safer = ("d2d4", "c2c4") if color else ("d7d5", "c7c5")
    belief = BeliefState(color, board.fen(), (exposed, safer), opponent_pawns=tuple(pawns))
    result = search(belief, config=MCTSConfig(max_iterations=64))
    assert result.actions == (safer, exposed)
    replies = result.root.children[exposed].own_outcomes["quiet"].opponent_outcomes
    capture = "capture_" + exposed[2:]
    assert set(replies) == {"quiet", capture}
    pawn_reply = (1 - 0.5 * 0.6) * 0.99
    assert replies[capture].probability == pytest.approx(pawn_reply + (1 - pawn_reply) * 0.10)
    assert replies["quiet"].probability == pytest.approx((1 - pawn_reply) * 0.90)


def test_accepted_diagonal_clears_a_possible_pawn_attacker_before_scoring():
    belief = BeliefState(
        chess.WHITE, "8/8/1B6/8/8/8/8/7K w - - 0 1", ("b6d4",), opponent_pawns=matrix(chess.C5, 0.75)
    )
    branches = search(belief, config=MCTSConfig(max_iterations=1)).root.children["b6d4"].own_outcomes
    assert branches["illegal"].probability == pytest.approx(0.75)
    assert set(branches["illegal"].opponent_outcomes) == {"retry"}
    assert set(branches["quiet"].opponent_outcomes) == {"quiet"}


def test_wild16_merged_reply_discounts_the_expected_value_of_the_first_recapture():
    # A pawn or a generic piece can take the knight. The bishop can take back.
    belief = BeliefState(
        chess.WHITE,
        "8/8/8/8/5B2/5N2/8/7K w - - 0 1",
        ("f3e5",),
        opponent_pawns=matrix(chess.D6, 0.5),
        opponent_pieces=matrix(chess.C6, 1.0),
    )
    leaf = search(belief, config=MCTSConfig(max_iterations=1)).root.children["f3e5"]
    reply = leaf.own_outcomes["quiet"].opponent_outcomes["capture_e5"]
    pawn = 0.5 * 0.99
    ordinary = (1 - pawn) * 0.10
    usual_value = (0.5 * 100 + (2 / 7) * 360) / (0.5 + 2 / 7)
    assert reply.probability == pytest.approx(pawn + ordinary)
    assert reply.recovery == pytest.approx((pawn * 100 + ordinary * usual_value) / (pawn + ordinary))


@pytest.mark.parametrize("ruleset", ["berkeley", "cincinnati"])
def test_variants_without_counted_tries_retain_their_ordinary_reply_rate(ruleset):
    belief = BeliefState(
        chess.WHITE, "8/8/8/8/8/8/8/R6K w - - 0 1", ("a1a3",), ruleset=ruleset,
        opponent_pawns=matrix(chess.B4, 1),
    )
    action = search(belief, config=MCTSConfig(max_iterations=1)).root.children["a1a3"]
    assert action.prior_score.quiet_pawn_prior == 0
    assert action.own_outcomes["quiet"].opponent_outcomes["capture_a3"].probability == pytest.approx(0.10)


def test_illegal_attempt_leaves_turn_and_projection_intact_and_cannot_repeat():
    belief = BeliefState(chess.WHITE, "8/8/8/8/8/8/3P4/7K w - - 0 1", ("d2e3", "d2c3"))
    result = search(belief, config=MCTSConfig(max_iterations=10))
    assert not result.used_fallback
    for uci, node in result.root.children.items():
        assert set(node.own_outcomes) == {"illegal"}
        replies = node.own_outcomes["illegal"].opponent_outcomes
        assert set(replies) == {"retry"}
        retry = replies["retry"].continuation
        assert retry.belief.ply == belief.ply
        assert retry.belief.visible_fen == belief.visible_fen
        assert set(retry.children) == set(belief.legal_actions) - {uci}
        assert retry.belief.legal_actions == tuple(retry.children)


def test_tree_grows_and_backs_up_best_decision_without_resampling_the_leaf():
    from darkboard_mcts.mcts import CONTINUATION_DISCOUNT

    belief = BeliefState(chess.WHITE, "8/8/8/8/8/8/8/R6K w - - 0 1", ("a1a2", "a1a2"))
    result = search(belief, config=MCTSConfig(max_iterations=25))
    assert result.actions == ("a1a2",)
    action = result.root.children["a1a2"]
    own = action.own_outcomes["quiet"]
    reply = own.opponent_outcomes["quiet"]
    child = reply.continuation
    assert reply.visits == child.visits == 24
    assert child.belief.ply == 3
    assert child.board.piece_at(chess.A2) == chess.Piece(chess.ROOK, chess.WHITE)
    assert chess.Board(belief.visible_fen).piece_at(chess.A1)
    assert child.best_value == max(c.value for c in child.children.values())
    assert any(c.visits > 1 for c in child.children.values())
    assert action.value == pytest.approx(own.value + CONTINUATION_DISCOUNT * child.best_value)


def test_hypothetical_pawn_captures_cover_all_promotions_and_stay_inside_tree():
    from darkboard_mcts.mcts import _future_moves

    belief = BeliefState(chess.BLACK, "7k/8/8/8/8/8/3p4/8 b - - 0 1", ("d2d1b",), opponent_pieces=matrix(chess.E1, 1.0))
    moves = _future_moves(belief, chess.Board(belief.visible_fen), None)
    assert {m.uci() for m in moves if m.to_square == chess.E1} == {"d2e1" + p for p in "qrbn"}
    assert not any(m.to_square == chess.C1 for m in moves)
    result = search(belief, config=MCTSConfig(max_iterations=20))
    assert not result.used_fallback
    assert result.actions == belief.legal_actions


def test_zero_time_and_expired_budget_keep_full_fallback_no_partial_order():
    belief = BeliefState(chess.WHITE, "8/8/8/8/8/8/8/R6K w - - 0 1", ("a1a2", "a1b1", "a1a3"))
    fallback = tuple(s.uci for s in ranked_action_scores(belief))
    with patch("darkboard_mcts.mcts.time.monotonic", side_effect=(10, 12, 12)):
        result = search(belief, config=MCTSConfig(time_budget_seconds=1))
    assert result.used_fallback
    assert result.iterations == 0
    assert result.actions == fallback
    assert search(belief, config=MCTSConfig(time_budget_seconds=0)).actions == fallback


@pytest.mark.parametrize("ruleset", ["cincinnati", "berkeley", "wild16"])
def test_retreat_keeps_discovered_check_without_a_spurious_direct_check(ruleset):
    king = list(matrix(chess.F6, 0.75))
    king[chess.C8] = 0.25
    belief = BeliefState(
        chess.WHITE, "8/8/8/8/8/2B5/8/2R4K w - - 0 1", ("c3b2",),
        ruleset=ruleset, opponent_king=tuple(king), opponent_pieces=matrix(chess.E5, 0.4),
    )
    result = search(belief, config=MCTSConfig(time_budget_seconds=1, max_iterations=1))
    action = result.root.children["c3b2"]
    # Only the rook on c1 can have delivered a new check.
    assert action.prior_score.check_probability == pytest.approx(0.25)
    assert action.own_outcomes["check"].probability == pytest.approx(0.25)
    assert action.own_outcomes["quiet"].probability == pytest.approx(0.75)
