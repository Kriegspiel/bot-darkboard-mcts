"""What an observed Berkeley refusal establishes about a sliding path."""

from dataclasses import replace

import chess
import pytest
from kriegspiel.game import KriegspielGame
from kriegspiel.move import KriegspielMove, QuestionAnnouncement

from darkboard_mcts.api import serialize_belief
from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evidence import (
    RefereeEvent,
    apply_referee_log_evidence,
    condition_attempt,
    restore_belief_snapshot,
)
from darkboard_mcts.search import after_attempt


def row(**weights):
    return tuple(weights.get(s, 0.0) for s in chess.SQUARE_NAMES)


def view(fen, attempt, **overrides):
    state = dict(
        color=chess.Board(fen).turn,
        visible_fen=fen,
        ruleset="berkeley",
        legal_actions=(attempt,),
        opponent_king=row(h6=1),
        opponent_pawns=row(h4=1),
        opponent_pieces=row(f6=1),
        referee_log=({"actor": "opponent", "move_done": True},),
        observed_referee_log_size=1,
    )
    state.update(overrides)
    return BeliefState(**state)


def refuse(belief):
    updated = after_attempt(belief, belief.legal_actions[0], {"move_done": False})
    before = (belief.opponent_king, belief.opponent_pawns, belief.opponent_pieces)
    after = (updated.opponent_king, updated.opponent_pawns, updated.opponent_pieces)
    assert sum(map(sum, after)) == pytest.approx(sum(map(sum, before)))
    assert all(min(t) >= 0 and sum(t) <= 1 + 1e-10 for t in zip(*after))
    assert updated.legal_actions == belief.legal_actions[1:]
    assert updated.visible_fen == belief.visible_fen
    return updated


@pytest.mark.parametrize(
    ("fen", "attempt", "path"),
    [
        ("Q7/8/8/8/8/2K5/8/8 w - - 0 1", "a8e8", (chess.B8, chess.C8, chess.D8)),
        ("8/8/3k4/8/8/8/8/7r b - - 0 1", "h1d1", (chess.G1, chess.F1, chess.E1)),
    ],
)
def test_back_rank_requires_one_piece_even_when_all_remaining_men_were_assumed_pawns(fen, attempt, path):
    original = view(fen, attempt, opponent_pieces=row(), opponent_pawns=row(b5=1, g4=1))
    result = refuse(original)
    assert [result.opponent_pieces[sq] for sq in path] == pytest.approx([1 / 3] * 3)
    assert sum(result.opponent_pieces) == pytest.approx(1)
    assert sum(result.opponent_pawns) == pytest.approx(1)
    assert not any(result.opponent_pawns[sq] for sq in path)
    assert not any(original.opponent_pieces)


def test_even_a_contradicted_king_estimate_cannot_supply_the_first_blocker():
    original = view(
        "8/8/8/8/7K/8/8/6Q1 w - - 0 1", "g1d1",
        opponent_king=row(f1=1), opponent_pieces=row(),
    )
    result = refuse(original)
    assert result.opponent_king[chess.F1] == 0
    assert sum(result.opponent_king) == pytest.approx(1)
    assert result.opponent_pieces[chess.F1] + result.opponent_pieces[chess.E1] == pytest.approx(1)


def test_single_blocker_is_certain_and_excludes_the_king():
    original = view(
        "8/8/8/8/8/1B6/7K/8 w - - 0 1", "b3d5",
        opponent_pawns=row(c4=0.2, h4=0.8),
        opponent_pieces=row(c4=0.3, f6=0.7),
        opponent_king=row(c4=0.1, h6=0.9),
    )
    result = refuse(original)
    assert result.opponent_king[chess.C4] == 0
    assert result.opponent_pawns[chess.C4] == pytest.approx(0.4)
    assert result.opponent_pieces[chess.C4] == pytest.approx(0.6)
    assert result.opponent_king[chess.H6] == pytest.approx(1)


def test_a_long_refusal_allows_a_king_behind_the_nearest_possible_blocker():
    original = view(
        "8/8/8/8/7K/8/8/6Q1 w - - 0 1", "g1d1",
        opponent_king=row(e1=0.3, f1=0.1, h6=0.6),
        opponent_pawns=row(b5=1, c5=0.5),
        opponent_pieces=row(f1=0.5),
    )
    result = refuse(original)
    assert result.opponent_pieces[chess.F1] + result.opponent_pieces[chess.E1] == pytest.approx(1)
    assert sum(result.opponent_pawns) == pytest.approx(1)
    assert result.opponent_king[chess.E1] > 0
    assert result.opponent_king[chess.F1] == 0


@pytest.mark.parametrize(
    ("fen", "uci"),
    [
        ("8/8/8/8/8/8/3R4/3K4 w - - 0 1", "d2d4"),
        ("8/8/8/8/8/3R4/3N4/3K4 w - - 0 1", "d3b3"),
    ],
)
def test_staying_on_the_pin_line_or_leaving_another_shield_proves_a_blocker(fen, uci):
    move = chess.Move.from_uci(uci)
    middle = chess.lsb(chess.between(move.from_square, move.to_square))
    updated = refuse(view(fen, uci))
    assert updated.opponent_pawns[middle] + updated.opponent_pieces[middle] == pytest.approx(1)


@pytest.mark.parametrize(
    ("fen", "uci", "changes"),
    [
        ("8/8/8/8/8/8/8/Q3N2K w - - 0 1", "a1d1", {}),  # uncertain piece location
        ("8/8/8/8/8/8/3R4/3K4 w - - 0 1", "d2b2", {}),  # possible pin
        ("8/8/8/8/8/8/8/Q3N2K w - - 0 1", "a1c1", {"ruleset": "wild16"}),
        ("8/8/8/8/8/8/8/Q3N2K w - - 0 1", "a1c1", {"ruleset": "cincinnati"}),
        ("8/8/8/8/8/8/8/Q3N2K w - - 0 1", "a1c1", {"referee_log": ()}),
        ("8/8/8/8/8/8/8/Q3N2K w - - 0 1", "a1c1", {"referee_log": ({"actor": "opponent", "checks": ["CHECK_FILE"]},)}),
        ("8/8/8/8/8/8/8/Q3N2K w - - 0 1", "a1c1", {"opponent_pawns": row(), "opponent_pieces": row()}),
        ("8/8/8/8/8/8/8/QN5K w - - 0 1", "a1c1", {}),  # friendly blocker
        ("8/8/8/8/8/8/8/B3N2K w - - 0 1", "a1c1", {}),  # malformed route
    ],
)
def test_ambiguous_and_unrelated_refusals_keep_the_existing_update(fen, uci, changes):
    original = view(fen, uci, **changes)
    simulated = condition_attempt(original, chess.Board(fen), uci, RefereeEvent(ours=True))
    observed = refuse(original)
    assert observed.opponent_king == simulated.opponent_king
    assert observed.opponent_pawns == simulated.opponent_pawns
    assert observed.opponent_pieces == simulated.opponent_pieces


def test_observation_and_scoresheet_replay_agree_and_survive_checkpoint_restore():
    original = view(
        "8/8/8/8/8/6K1/8/5R2 w - - 0 1", "f1d1",
        material_summary={"black": {"pieces_remaining": 3}},
    )
    live = refuse(original)
    replayed = apply_referee_log_evidence(
        replace(original, legal_actions=live.legal_actions, referee_log=live.referee_log)
    )
    assert replayed == live
    assert live.opponent_pieces[chess.E1] == pytest.approx(1)
    restored = restore_belief_snapshot(replace(original, referee_log=live.referee_log), serialize_belief(live))
    assert restored.opponent_pieces == pytest.approx(live.opponent_pieces)
    assert apply_referee_log_evidence(restored) == restored


def test_real_berkeley_refusal_proves_one_occupied_square():
    game = KriegspielGame(ruleset="berkeley")

    def ask(uci):
        return game.ask_for(KriegspielMove(QuestionAnnouncement.COMMON, chess.Move.from_uci(uci)))

    for move in ("a2a4", "b7b5", "a4b5", "a7a5", "a1a4", "h7h6"):
        assert ask(move).move_done
    visible = view("8/8/8/1P6/R7/8/1PPPPPPP/1NBQKBNR w K - 0 1", "a4a6")
    assert not ask("a4a6").move_done
    result = refuse(visible)
    assert result.opponent_pieces[chess.A5] + result.opponent_pawns[chess.A5] == pytest.approx(1)
    assert ask("a4a5").move_done
