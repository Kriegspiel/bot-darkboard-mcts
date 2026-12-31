"""Regressions at the public information boundary of Cincinnati and Berkeley."""

from dataclasses import replace

import chess
import pytest
from kriegspiel.game import KriegspielGame
from kriegspiel.move import KriegspielMove, QuestionAnnouncement

from darkboard_mcts.api import serialize_belief
from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evaluation import ranked_action_scores
from darkboard_mcts.evidence import (
    apply_referee_log_evidence,
    last_opponent_move,
    referee_events,
    restore_belief_snapshot,
)
from darkboard_mcts.king_endgame import _reference_board
from darkboard_mcts.mcts import MCTSConfig, search
from darkboard_mcts.search import after_attempt
from darkboard_mcts.strategy import turn_memory


def _view(ruleset, *, men=5, **state):
    return BeliefState.from_api_state(
        {
            "rule_variant": ruleset,
            "your_color": "white",
            "your_fen": "8/8/8/8/8/8/3P4/R6K w - - 0 1",
            "allowed_moves": ["d2e3", "d2c3", "d2d3"],
            "material_summary": {"black": {"pieces_remaining": men, "pawns_captured": None}},
            "ply": 21,
            **state,
        }
    )


def _mass(*items):
    row = [0.0] * 64
    for square, mass in items:
        row[square] = mass
    return tuple(row)


def _memory(view):
    return turn_memory(view, chess.Board(view.visible_fen), referee_events(view), last_opponent_move(view))


@pytest.mark.parametrize("ruleset", ["cincinnati", "berkeley"])
def test_only_publicly_completed_opponent_moves_advance_the_maps(ruleset):
    rejected = {"actor": "opponent", "kind": "illegal_move", "move_uci": "a7a6"}
    done = {"actor": "opponent", "kind": "move", "message": "Opponent move — Move complete"}
    base = _view(ruleset, referee_log=[done])
    seen = replace(base, referee_log=(done, rejected), observed_referee_log_size=1)
    assert referee_events(seen)[-1].uci is None
    assert last_opponent_move(seen) == last_opponent_move(base)
    assert apply_referee_log_evidence(seen) == replace(seen, observed_referee_log_size=2)
    assert not _memory(seen).failed


def test_cincinnati_yes_does_not_rule_out_two_pawns_attacking_one_square():
    view = _view(
        "cincinnati",
        your_fen="8/8/8/8/8/8/2P1P3/7K w - - 0 1",
        allowed_moves=["c2d3", "e2d3", "e2f3"],
        referee_turns=[
            {"black": [{"kind": "move", "actor": "opponent"}]},
            {"white": [{"kind": "status", "actor": "self", "message": "Has pawn capture"}]},
        ],
    )
    last = last_opponent_move(view)
    assert last.has_pawn_capture is True and last.pawn_tries is None
    assert not _memory(view).excluded_pawns
    assert not _memory(view).forced_pawns
    one = after_attempt(view, "c2d3", {"move_done": False})
    assert not _memory(one).forced_pawns
    two = after_attempt(one, "e2d3", {"move_done": False})
    assert _memory(two).forced_pawns == {"e2f3"}
    assert ranked_action_scores(two)[0].legal_probability == 1


def test_cincinnati_real_referee_opening_conditions_only_reachable_targets():
    game = KriegspielGame(ruleset="cincinnati")
    opening = _view("cincinnati", men=16, ply=1, your_fen="8/8/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1")
    white = game.ask_for(KriegspielMove(QuestionAnnouncement.COMMON, chess.Move.from_uci("e2e4")))
    assert white.next_turn_has_pawn_capture is False
    moved = after_attempt(opening, "e2e4", {"move_done": True, "next_turn_has_pawn_capture": False})
    black = game.ask_for(KriegspielMove(QuestionAnnouncement.COMMON, chess.Move.from_uci("d7d5")))
    assert black.next_turn_has_pawn_capture is True and black.next_turn_pawn_tries is None
    view = _view(
        "cincinnati",
        men=16,
        ply=3,
        your_fen="8/8/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQ - 0 2",
        allowed_moves=sorted(move.chess_move.uci() for move in game.possible_to_ask),
        referee_log=[
            {"actor": "self", "move_uci": "e2e4", "move_done": True},
            {"actor": "opponent", "move_done": True, "next_turn_has_pawn_capture": black.next_turn_has_pawn_capture},
        ],
    )
    conditioned = restore_belief_snapshot(view, serialize_belief(moved))
    assert conditioned.opponent_pawns[chess.D5] == pytest.approx(conditioned.opponent_pawns[chess.F5])
    assert conditioned.opponent_pawns[chess.D5] > 0.45
    assert conditioned.opponent_pieces[chess.D5] == 0
    assert conditioned.opponent_pawns[chess.B3] == conditioned.opponent_pieces[chess.B3] == 0
    assert not _memory(conditioned).forced_pawns


def test_cincinnati_negative_differs_from_a_missing_berkeley_signal():
    no = {"actor": "opponent", "next_turn_has_pawn_capture": False, "next_turn_pawn_tries": 42}
    view = _view("cincinnati", referee_log=[no])
    assert last_opponent_move(view).minimum_pawn_tries == 0
    assert apply_referee_log_evidence(view).opponent_pawns[chess.E3] == 0
    silent = _view("berkeley", referee_log=[no])
    assert last_opponent_move(silent).minimum_pawn_tries is None
    assert apply_referee_log_evidence(silent).opponent_pawns[chess.E3] > 0


def test_berkeley_untyped_capture_updates_and_restores_fractional_material():
    fresh = _view("berkeley", men=3)
    assert sum(fresh.opponent_pawns) == pytest.approx(16 / 15)
    assert sum(fresh.opponent_pieces) == pytest.approx(14 / 15)
    prior = replace(
        fresh,
        opponent_pawns=_mass((chess.E3, 0.25), (chess.E6, 0.75)),
        opponent_pieces=_mass((chess.E3, 0.75), (chess.D7, 0.25)),
    )
    result = {"move_done": True, "capture_square": "e3"}
    updated = after_attempt(prior, "d2e3", result)
    assert updated == after_attempt(prior, "d2e3", {**result, "captured_piece_announcement": "PAWN"})
    assert sum(updated.opponent_pawns) == pytest.approx(0.75)
    assert sum(updated.opponent_pieces) == pytest.approx(0.25)
    current = _view(
        "berkeley",
        men=2,
        your_fen="8/8/8/8/8/4P3/8/R6K w - - 0 2",
        referee_log=[{"actor": "self", "move_uci": "d2e3", "message": "Move attempt — Capture done at E3"}],
    )
    restored = restore_belief_snapshot(current, serialize_belief(updated))
    assert sum(restored.opponent_pawns) == pytest.approx(0.75)
    assert sum(restored.opponent_pieces) == pytest.approx(0.25)
    assert restored.opponent_pawns[chess.E3] == restored.opponent_pieces[chess.E3] == 0
    assert restore_belief_snapshot(current, {**serialize_belief(updated), "ruleset": "wild16"}) == (
        apply_referee_log_evidence(current)
    )


def test_berkeley_knight_check_identifies_last_non_king_as_a_piece():
    view = _view("berkeley", men=2, referee_log=[{"actor": "opponent", "checks": ["CHECK_KNIGHT"]}])
    updated = apply_referee_log_evidence(view)
    assert sum(updated.opponent_pawns) == pytest.approx(0)
    assert sum(updated.opponent_pieces) == pytest.approx(1)


def test_berkeley_search_combines_capture_observations_and_keeps_expected_reward():
    view = replace(
        _view("berkeley", men=3, allowed_moves=["d2e3"]),
        opponent_pawns=_mass((chess.E3, 0.25), (chess.D7, 0.75)),
        opponent_pieces=_mass((chess.E3, 0.75), (chess.D7, 0.25)),
        opponent_king=_mass((chess.H8, 1)),
    )
    config = MCTSConfig(max_iterations=8, time_budget_seconds=1)
    merged = search(view, config=config).root.children["d2e3"].own_outcomes
    typed = search(replace(view, ruleset="cincinnati"), config=config).root.children["d2e3"].own_outcomes
    assert set(merged) == {"capture"}
    assert set(typed) == {"capture", "pawn_capture"}
    assert merged["capture"].value == pytest.approx(sum(o.probability * o.value for o in typed.values()))
    assert merged["capture"].probability == pytest.approx(1)


def test_berkeley_en_passant_victim_is_not_necessarily_the_landing_square():
    view = replace(
        _view(
            "berkeley",
            your_fen="8/8/8/8/8/8/8/7K w - - 0 1",
            referee_log=[
                {"actor": "self", "move_uci": "e2e4"},
                {"actor": "opponent", "message": "Opponent move — Capture done at E4"},
            ],
        ),
        opponent_king=_mass((chess.H8, 1)),
        opponent_pawns=_mass((chess.D4, 1)),
        opponent_pieces=(0.0,) * 64,
    )
    updated = apply_referee_log_evidence(view)
    assert updated.opponent_pawns[chess.E3] == 1
    assert updated.opponent_pawns[chess.E4] == 0


@pytest.mark.parametrize("ruleset", ["berkeley", "cincinnati"])
def test_public_failures_do_not_break_lone_king_replay(ruleset):
    view = _view(
        ruleset,
        men=1,
        your_fen="8/8/2K5/Q7/8/8/8/8 w - - 0 1",
        referee_log=[
            {"actor": "opponent", "message": "Opponent move — Capture done at A8"},
            {"actor": "self", "move_uci": "b5a5", "checks": ["CHECK_FILE"]},
            {"actor": "opponent", "kind": "illegal_move"},
            {"actor": "opponent", "kind": "move"},
        ],
    )
    assert _reference_board(view, chess.Board(view.visible_fen))[0] == chess.BB_B8


def test_berkeley_lone_king_mate_survives_blind_pawn_attempts():
    view = _view(
        "berkeley",
        men=1,
        your_fen="8/8/1QK5/8/8/8/7P/8 w - - 0 1",
        allowed_moves=["h2g3", "b6c7", "b6b8", "b6b5", "b6b7"],
        referee_log=[{"actor": "opponent", "message": "Opponent move — Capture done at A8"}],
    )
    result = search(view)
    assert result.used_endgame
    assert result.actions[0] == "b6b7" and result.actions[-1] == "h2g3"
    assert set(result.actions) == set(view.legal_actions)


def test_berkeley_capturer_occupies_one_square_even_with_a_fractional_material_prior():
    view = replace(
        _view("berkeley", men=2, referee_log=[{"actor": "opponent", "capture_square": "d3"}]),
        opponent_king=_mass((chess.H8, 1)),
        opponent_pawns=_mass((chess.E4, 8 / 15)),
        opponent_pieces=_mass((chess.H7, 7 / 15)),
    )
    updated = apply_referee_log_evidence(view)
    assert updated.opponent_pawns[chess.D3] + updated.opponent_pieces[chess.D3] == pytest.approx(1)
    assert sum(updated.opponent_pawns) + sum(updated.opponent_pieces) == pytest.approx(1)


def test_cincinnati_positive_remains_true_after_an_unpinned_failed_try():
    view = replace(
        _view("cincinnati", referee_log=[{"actor": "opponent", "next_turn_has_pawn_capture": True}]),
        opponent_king=_mass((chess.H8, 1)),
        opponent_pawns=_mass((chess.C3, 0.5), (chess.E3, 0.5), (chess.H7, 1)),
        opponent_pieces=(0.0,) * 64,
    )
    retried = after_attempt(view, "d2c3", {"move_done": False})
    assert retried.opponent_pawns[chess.C3] == 0
    assert retried.opponent_pawns[chess.E3] == pytest.approx(1)
    assert sum(retried.opponent_pawns) == pytest.approx(2)
    assert search(retried, config=MCTSConfig(max_iterations=32)).actions[0] == "d2e3"


def test_cincinnati_unsupported_queen_recapture_discloses_a_costly_target():
    from darkboard_mcts.evaluation import evaluate_action

    belief = _view(
        "cincinnati",
        men=8,
        your_fen="8/8/8/8/8/8/8/3Q3K w - - 0 1",
        allowed_moves=["d1d4"],
        referee_log=[{"actor": "opponent", "kind": "capture", "capture_square": "d4"}],
    )
    belief = replace(belief, opponent_pieces=_mass((chess.D4, 1), (chess.E6, 1), (chess.F6, 1), (chess.A6, 1)))

    def adjustment(view):
        return evaluate_action(view, board=chess.Board(view.visible_fen), uci="d1d4").decision_adjustment

    assert adjustment(belief) < adjustment(replace(belief, visible_fen="8/8/8/8/8/2P5/8/3Q3K w - - 0 1"))
