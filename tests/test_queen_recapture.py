"""Cincinnati exchanges from the player's own board and referee messages."""

from dataclasses import replace

import chess
import pytest

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evaluation import ActionScore
from darkboard_mcts.planning import apply_priority_plan
from darkboard_mcts.search import after_attempt


def _position(color=chess.WHITE):
    board = chess.Board("8/8/8/8/3Q4/8/1P6/4K3 w - - 0 1")
    if not color:
        board = board.mirror()
    actions = ("b2b3", "e1d1", "d4a4") if color else ("b7b6", "e8d8", "d5a5")
    push, step, take = actions
    target = chess.parse_square(take[2:])
    view = BeliefState(
        color,
        board.fen(),
        actions,
        ruleset="cincinnati",
        ply=25,
        referee_log=(
            {"actor": "opponent", "capture_square": take[2:], "captured_piece_announcement": "PIECE"},
            {"actor": "self", "kind": "status", "next_turn_has_pawn_capture": False},
        ),
        opponent_pieces=tuple(float(sq == target) for sq in chess.SQUARES),
    )
    scores = {
        push: ActionScore(push, 300),
        step: ActionScore(step, 180),
        take: ActionScore(take, 100, capture_value=360, capture_probability=1, exposed_piece_capture_probability=0.1),
    }
    return view, scores


def _plan(view, scores, **kwargs):
    return apply_priority_plan(view, view.legal_actions, scores, **kwargs)


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_take_now_instead_of_attacking_the_capturer_with_a_pawn_next_turn(color):
    view, scores = _position(color)
    push, step, take = view.legal_actions
    assert _plan(view, scores) == (take, push, step)
    assert _plan(view, scores, deadline=0) == view.legal_actions

    # A compatible hidden rook could itself take the queen after the push.
    full = chess.Board("8/7k/8/8/r2Q4/8/1P6/4K3 w - - 0 1")
    if not color:
        full = full.mirror()
    assert full.is_valid() and full.is_capture(full.parse_uci(take))
    full.push_uci(push)
    reply = take[2:] + take[:2]
    assert full.is_capture(full.parse_uci(reply))


@pytest.mark.parametrize("ruleset", ["berkeley", "wild16"])
def test_do_not_change_other_variants(ruleset):
    view, scores = _position()
    assert _plan(replace(view, ruleset=ruleset), scores) == view.legal_actions


@pytest.mark.parametrize("piece", ["R", "N", "K"])
def test_do_not_displace_a_move_by_another_piece(piece):
    view, scores = _position()
    push, step, take = view.legal_actions
    board = chess.Board(view.visible_fen)
    if piece == "K":
        lead = step
    else:
        board.set_piece_at(chess.B2, chess.Piece.from_symbol(piece))
        lead = "b2b3" if piece == "R" else "b2d3"
    actions = (lead, take)
    scores[lead] = ActionScore(lead, 300)
    assert _plan(replace(view, visible_fen=board.fen(), legal_actions=actions), scores) == actions


def test_keep_a_pawn_capture_or_promotion_and_an_existing_check():
    view, scores = _position()
    push, step, take = view.legal_actions
    for uci in ("b2c3", "b7b8q"):
        board = chess.Board(view.visible_fen)
        if uci == "b7b8q":
            board.remove_piece_at(chess.B2)
            board.set_piece_at(chess.B7, chess.Piece(chess.PAWN, chess.WHITE))
        actions = (uci, take)
        scores[uci] = ActionScore(uci, 300)
        assert _plan(replace(view, visible_fen=board.fen(), legal_actions=actions), scores) == actions
    scores[push] = replace(scores[push], check_probability=0.5)
    assert _plan(view, scores) == view.legal_actions


def test_preserve_a_pawn_notice_and_a_possible_en_passant_capture():
    view, scores = _position()
    event, status = view.referee_log
    yes = dict(status, next_turn_has_pawn_capture=True)
    assert _plan(replace(view, referee_log=(event, yes)), scores) == view.legal_actions
    double = {"actor": "self", "move_uci": "a2a4"}
    for kind in ("PAWN", None):
        log = (double, dict(event, captured_piece_announcement=kind), status)
        assert _plan(replace(view, referee_log=log), scores) == view.legal_actions


def test_a_check_and_a_private_refusal_stay_with_the_existing_planner():
    view, scores = _position()
    push, step, take = view.legal_actions
    event, status = view.referee_log
    checked = replace(view, referee_log=(dict(event, checks=["CHECK_FILE"]), status))
    assert _plan(checked, scores)[0] == step
    for refused in (step, take):
        retried = after_attempt(view, refused, {"move_done": False, "announcement": "ILLEGAL_MOVE"})
        assert _plan(retried, scores) == retried.legal_actions


def test_a_push_can_defend_the_queen_or_block_the_attack():
    view, scores = _position()
    take = view.legal_actions[-1]
    for push in ("c2c3", "c3c4"):
        board = chess.Board(view.visible_fen)
        board.set_piece_at(chess.parse_square(push[:2]), chess.Piece(chess.PAWN, chess.WHITE))
        actions = (push, take)
        scores[push] = ActionScore(push, 300)
        assert _plan(replace(view, visible_fen=board.fen(), legal_actions=actions), scores) == actions


def test_require_a_scored_profitable_recapture_with_strictly_lower_danger():
    view, scores = _position()
    push, step, take = view.legal_actions
    base = scores.pop(take)
    assert _plan(view, scores) == view.legal_actions
    for change in (
        {"legal_probability": 0.49},
        {"capture_probability": 0.49},
        {"capture_value": 75},
        {"capture_value": 600, "exposed_piece_capture_probability": 0.55},
    ):
        scores[take] = replace(base, **change)
        assert _plan(view, scores) == view.legal_actions


def test_keep_the_push_when_a_different_piece_has_the_best_recapture():
    view, scores = _position()
    board = chess.Board(view.visible_fen)
    board.set_piece_at(chess.C3, chess.Piece(chess.KNIGHT, chess.WHITE))
    actions = (*view.legal_actions, "c3a4")
    scores["c3a4"] = ActionScore("c3a4", 75, capture_value=360, capture_probability=1)
    assert _plan(replace(view, visible_fen=board.fen(), legal_actions=actions), scores) == actions


def test_a_hidden_defender_can_still_win_the_recapturing_queen():
    view, scores = _position()
    take = _plan(view, scores)[0]
    full = chess.Board("8/7k/1n6/8/r2Q4/8/1P6/4K3 w - - 0 1")
    assert full.is_valid() and take == "d4a4"
    full.push_uci(take)
    assert full.is_capture(full.parse_uci("b6a4"))
