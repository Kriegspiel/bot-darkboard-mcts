from dataclasses import replace

import chess
import pytest

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evaluation import ActionScore
from darkboard_mcts.planning import apply_priority_plan


def _position(fen, *actions, **event):
    return BeliefState(
        color=chess.WHITE,
        visible_fen=fen + " w - - 0 1",
        legal_actions=actions,
        ply=17,
        referee_log=({"color": "black", "move_done": True, **event},) if event else (),
    )


def _scores(belief):
    return {uci: ActionScore(uci, -i) for i, uci in enumerate(belief.legal_actions)}


def _plan(belief, scores=None, **kwargs):
    return apply_priority_plan(belief, belief.legal_actions, _scores(belief) if scores is None else scores, **kwargs)


def test_check_allows_interposition_on_either_ray_and_retains_retries():
    belief = _position(
        "8/8/R7/8/3K4/8/7R/8", "a6b6", "a6d6", "h2d2", "d4c4", special_announcement="CHECK_FILE"
    )
    assert _plan(belief) == ("a6d6", "h2d2", "d4c4", "a6b6")

    # A friendly pawn on d5 rules out a checker beyond d5.
    blocked = replace(belief, visible_fen="8/8/R7/3P4/3K4/8/7R/8 w - - 0 1")
    assert _plan(blocked) == ("h2d2", "d4c4", "a6b6", "a6d6")


@pytest.mark.parametrize(
    "event", [{"special_announcement": "CHECK_DOUBLE"}, {"checks": ["CHECK_FILE", "CHECK_KNIGHT"]}]
)
def test_double_check_prioritizes_only_king_steps(event):
    belief = _position("8/8/8/8/8/R7/8/4K2R", "a3e3", "a3f3", "e1g1", "e1d1", **event)
    assert _plan(belief) == ("e1d1", "a3e3", "a3f3", "e1g1")


def test_knight_check_can_be_met_by_capture():
    belief = _position("8/8/8/8/8/R7/8/4K3", "a3e3", "a3f3", "e1f1", special_announcement="CHECK_KNIGHT")
    assert _plan(belief) == ("a3f3", "e1f1", "a3e3")


def test_en_passant_can_remove_a_checking_pawn_on_another_square():
    belief = _position("8/8/8/5P2/3K4/8/8/8", "f5g6", "f5e6", special_announcement="CHECK_LONG_DIAGONAL")
    assert _plan(belief) == ("f5e6", "f5g6")


def test_recapture_on_a1_uses_only_the_current_opponent_move():
    belief = _position("8/8/8/8/8/8/R7/7K", "a2a3", "a2a1", capture_square="a1")
    assert _plan(belief) == ("a2a1", "a2a3")
    quiet = replace(belief, referee_log=(*belief.referee_log, {"color": "white"}, {"color": "black"}))
    assert _plan(quiet) == belief.legal_actions


def test_pawn_try_is_a_diagonal_attempt_even_without_visible_targets():
    belief = _position("8/8/8/8/4P3/8/8/4K3", "e4e5", "e4d5", next_turn_pawn_tries=1)
    assert _plan(belief) == ("e4d5", "e4e5")
    scores = _scores(belief)
    scores["e4d5"] = ActionScore("e4d5", -200)
    assert _plan(belief, scores) == belief.legal_actions


def test_promotion_precedes_formation_goals_and_keeps_search_preference():
    belief = _position("8/1P6/8/8/8/8/P5K1/R1B4R", "c1d2", "b7b8n", "b7b8q")
    assert _plan(belief) == ("b7b8n", "c1d2", "b7b8q")


def test_two_steps_can_connect_rooks_but_never_invent_a_root_action():
    # Neither first move connects the rooks. Only after moving both knights
    # can they protect one another. The second knight isn't a root candidate.
    belief = _position("8/8/8/8/8/8/P5K1/R1N2N1R", "a2a3", "c1d3")
    assert _plan(belief) == ("c1d3", "a2a3")
    # Connecting through a probable opponent on e1 would be speculative.
    blocked = replace(belief, opponent_pieces=tuple(float(sq == chess.E1) for sq in chess.SQUARES))
    assert _plan(blocked) == belief.legal_actions


def test_gasparro_appendix_b_move_27_forms_a_rook_queen_battery():
    # White has no information about the hidden rook on f2. With the
    # published shortlist the planner still chooses Qf2 over MCTS's Be2.
    belief = _position("8/8/8/8/P2P4/RP1BP1PP/2PQ4/1NBNKR2", "d3e2", "c2c3", "d2f2")
    assert _plan(belief) == ("d2f2", "d3e2", "c2c3")


def test_supported_advance_is_symmetric_and_stable_on_ties():
    white = _position("8/8/8/8/2PP4/8/8/4K3", "e1e2", "d4d5", "c4c5")
    assert _plan(white) == ("d4d5", "e1e2", "c4c5")
    black = replace(
        white,
        color=chess.BLACK,
        visible_fen=chess.Board(white.visible_fen).mirror().fen(),
        legal_actions=("e8e7", "d5d4", "c5c4"),
    )
    assert _plan(black) == ("d5d4", "e8e7", "c5c4")


def test_formation_never_overrides_forcing_or_significantly_better_search_choices():
    belief = _position("8/8/8/8/8/8/P5K1/R1B4R", "a2a3", "c1d2")
    assert _plan(belief)[0] == "c1d2"
    first, second = belief.legal_actions
    for adjustment in ({"score": 100}, {"capture_probability": 0.75}, {"check_probability": 0.8}):
        scores = _scores(belief)
        scores[first] = replace(scores[first], **adjustment)
        assert _plan(belief, scores) == belief.legal_actions
    assert _plan(belief, {first: ActionScore(first, 0)}) == belief.legal_actions
    scores = _scores(belief)
    scores[second] = replace(scores[second], legal_probability=0.2)
    assert _plan(belief, scores) == belief.legal_actions


def test_pawnless_positions_and_opening_keep_search_order():
    belief = _position("8/8/8/8/8/8/6K1/R1B4R", "g2g3", "c1d2")
    assert _plan(belief) == belief.legal_actions
    with_pawn = replace(belief, opponent_pawns=tuple(float(sq == chess.A6) for sq in chess.SQUARES))
    assert _plan(with_pawn)[0] == "c1d2"
    assert _plan(replace(with_pawn, ply=1)) == belief.legal_actions


def test_timeout_discards_partial_plans(monkeypatch):
    belief = _position("8/8/8/8/8/8/P5K1/R1B4R", "a2a3", "c1d2")
    assert _plan(belief)[0] == "c1d2"
    ticks = iter([0.0, 0.25, 0.75])
    monkeypatch.setattr("darkboard_mcts.planning.time.monotonic", lambda: next(ticks, 1.0))
    assert _plan(belief, deadline=0.5) == belief.legal_actions
    assert _plan(belief, deadline=0.5) == belief.legal_actions


def test_bad_input_keeps_the_original_order():
    belief = _position("8/8/8/8/8/8/P5K1/R1B4R", "a2a3", "bad")
    assert _plan(belief) == belief.legal_actions
    assert _plan(replace(belief, visible_fen="bad fen")) == belief.legal_actions
