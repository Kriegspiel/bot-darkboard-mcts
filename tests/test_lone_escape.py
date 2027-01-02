"""Player-view regressions for a corner escape with only our king left."""

from dataclasses import replace

import chess
import pytest

from darkboard_mcts.belief import BeliefState, SUPPORTED_RULESETS
from darkboard_mcts.evaluation import ranked_action_scores
from darkboard_mcts.mcts import MCTSConfig, search
from darkboard_mcts.search import after_attempt


def _step(uci, accepted=True):
    return {"actor": "self", "move_uci": uci, "move_done": accepted}


_REPLY = {"actor": "opponent"}


def _view(color=chess.WHITE, ruleset="wild16"):
    board = chess.Board(None)
    origin, escape, up, diagonal = ("a1", "b1", "a2", "b2") if color else ("a8", "b8", "a7", "b7")
    board.turn = color
    board.set_piece_at(chess.parse_square(origin), chess.Piece(chess.KING, color))
    return BeliefState(
        color,
        board.fen(),
        (origin + up, origin + diagonal, origin + escape),
        ruleset=ruleset,
        ply=81,
        referee_log=(
            _step(origin + escape),
            _REPLY,
            _step(escape + origin),
            _REPLY,
            _step(origin + up, False),
            _step(origin + diagonal, False),
            _step(origin + escape),
            _REPLY,
            _step(escape + origin),
            _REPLY,
        ),
    )


def _adjustment(view, route="a1b1"):
    return next(score.decision_adjustment for score in ranked_action_scores(view) if score.uci == route)


@pytest.mark.parametrize("ruleset", SUPPORTED_RULESETS)
@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_lone_king_can_repeat_the_only_recently_successful_exit(color, ruleset):
    view = _view(color, ruleset)
    escape = view.legal_actions[-1]
    assert _adjustment(view, escape) == 0
    for enabled in (True, False):
        answer = search(view, config=MCTSConfig(enabled=enabled, max_iterations=48))
        assert answer.actions[0] == escape
        assert set(answer.actions) == set(view.legal_actions)
    failed = after_attempt(view, escape, {"move_done": False})
    assert escape not in search(failed, config=MCTSConfig(max_iterations=48)).actions


def test_all_other_destinations_must_have_been_refused_recently():
    view = _view()
    history = view.referee_log
    assert _adjustment(replace(view, referee_log=history[:4] + history[5:])) < 0
    # Two more accepted king moves put the original refusals outside memory.
    assert _adjustment(replace(view, referee_log=history + history[:4])) < 0
    # A refused step from another square is evidence about its destination too.
    retried = history[:-2] + (_step("b1b2", False), *history[-2:])
    assert _adjustment(replace(view, referee_log=retried[:4] + retried[5:])) < 0
    assert _adjustment(replace(view, referee_log=retried[:5] + retried[6:])) == 0


def test_keep_normal_penalties_for_a_recently_refused_return_or_another_friendly_man():
    view = _view()
    # A later refusal of b1 from a different source makes it suspect again.
    history = view.referee_log[:-2] + (
        _step("b1a2"), _REPLY, _step("a2b1", False), _step("a2a1"), _REPLY,
    )
    assert _adjustment(replace(view, referee_log=history)) < 0
    with_pawn = replace(view, visible_fen="8/8/8/8/8/8/7P/K7 w - - 0 1")
    assert _adjustment(with_pawn) < 0


def test_a_reversal_or_one_prior_success_does_not_establish_the_escape():
    view = _view()
    assert _adjustment(replace(view, referee_log=view.referee_log[4:])) < 0
    history = (_step("b1a2", False), _step("b1b2", False), _step("b1a1"), _REPLY)
    assert _adjustment(replace(view, referee_log=history)) < 0


def test_repetition_relief_leaves_the_attack_estimate_intact():
    view = _view()
    # An opposing king on c1 now controls the previously successful b1.
    attacked = replace(view, opponent_king=tuple(float(sq == chess.C1) for sq in chess.SQUARES))
    score = next(score for score in ranked_action_scores(attacked) if score.uci == "a1b1")
    assert score.decision_adjustment == 0
    assert score.legal_probability == 0


def test_a_check_keeps_the_directional_evasion_penalty():
    view = _view()
    checked = replace(view, referee_log=(*view.referee_log[:-1], dict(_REPLY, checks=["CHECK_RANK"])))
    assert _adjustment(checked) < 0


def test_an_intervening_capture_resets_the_success_count():
    view = _view()
    history = (*view.referee_log[:3], dict(_REPLY, capture_square="h7"), *view.referee_log[4:])
    assert _adjustment(replace(view, referee_log=history)) < 0
