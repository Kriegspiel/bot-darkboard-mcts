from __future__ import annotations

from unittest.mock import patch

import chess
import pytest

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.outcome_model import OutcomeModelWeights
from darkboard_mcts.outcome_model import estimate_referee_outcome


def matrix(square: chess.Square, value: float) -> tuple[float, ...]:
    values = [0.0] * 64
    values[square] = value
    return tuple(values)


def outcome_for(belief: BeliefState, uci: str):
    board = chess.Board(belief.visible_fen)
    move = chess.Move.from_uci(uci)
    piece = board.piece_at(move.from_square)
    assert piece is not None
    return estimate_referee_outcome(belief, board=board, move=move, piece=piece)


def test_sliding_path_density_lowers_legality_probability() -> None:
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/8/R6K w - - 0 1",
        legal_actions=("a1a8",),
        opponent_pieces=matrix(chess.A4, 1.0),
    )

    outcome = outcome_for(belief, "a1a8")

    assert outcome.path_block_probability == pytest.approx(1.0)
    assert outcome.legal_probability == pytest.approx(0.0)


def test_capture_and_check_probabilities_come_from_belief_matrices() -> None:
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/8/R6K w - - 0 1",
        legal_actions=("a1a8",),
        opponent_pieces=matrix(chess.A8, 1.0),
        opponent_king=matrix(chess.H8, 1.0),
    )

    outcome = outcome_for(belief, "a1a8")

    assert outcome.capture_probability == pytest.approx(1.0)
    assert outcome.expected_capture_value == pytest.approx(360.0)
    assert outcome.check_probability == pytest.approx(1.0)


def test_pawn_diagonal_without_target_occupancy_is_likely_illegal() -> None:
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/3P4/4K3 w - - 0 1",
        legal_actions=("d2e3",),
    )

    outcome = outcome_for(belief, "d2e3")

    assert outcome.capture_probability == pytest.approx(0.0)
    assert outcome.legal_probability == pytest.approx(0.0)
    assert outcome.illegal_probability == pytest.approx(1.0)


def test_exposed_piece_capture_probability_uses_opponent_pawn_attacks() -> None:
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/8/R6K w - - 0 1",
        legal_actions=("a1a2",),
        opponent_pawns=matrix(chess.B3, 1.0),
    )

    outcome = outcome_for(belief, "a1a2")

    assert outcome.exposed_piece_capture_probability == pytest.approx(1.0)


def test_outcome_model_weights_can_be_overridden_from_env() -> None:
    with patch.dict(
        "os.environ",
        {
            "DARKBOARD_MODEL_CHECK_PRESSURE": "210",
            "DARKBOARD_MODEL_ILLEGAL_ATTEMPT_PENALTY": "55.5",
            "DARKBOARD_MODEL_SAFETY_PENALTY_SCALE": "not-a-number",
        },
    ):
        weights = OutcomeModelWeights.from_env()

    assert weights.check_pressure == pytest.approx(210.0)
    assert weights.illegal_attempt_penalty == pytest.approx(55.5)
    assert weights.safety_penalty_scale == pytest.approx(0.28)


def test_control_uses_directional_weights_occlusion_and_uncapped_counts():
    from darkboard_mcts.outcome_model import control_at
    from darkboard_mcts.metaposition import build_metaposition

    pieces = list(matrix(chess.D7, 1.0))
    pieces[chess.F5] = 1.0
    pawns = list(matrix(chess.C5, 1.0))
    pawns[chess.D6] = 0.5
    belief = BeliefState(
        chess.WHITE, "8/8/8/8/8/8/8/7K w - - 0 1", (), opponent_pawns=tuple(pawns), opponent_pieces=tuple(pieces)
    )
    board = chess.Board(belief.visible_fen)
    assert control_at(belief, board, chess.D4) == pytest.approx(1 + 2 / 7 + 0.5 * 3 / 7)
    expected = tuple(control_at(belief, board, sq) for sq in chess.SQUARES)
    assert build_metaposition(belief, board=board).opponent_control == pytest.approx(expected)
    board.set_piece_at(chess.D5, chess.Piece(chess.PAWN, chess.WHITE))
    assert control_at(belief, board, chess.D4) == pytest.approx(1 + 2 / 7)


def test_discovered_promoted_and_castling_checks_and_impossible_ray():
    from dataclasses import replace

    belief = BeliefState(chess.WHITE, "8/8/8/8/8/8/B7/R6K w - - 0 1", (), opponent_king=matrix(chess.A8, 1.0))
    assert outcome_for(belief, "a2b3").check_probability == pytest.approx(1.0)
    blocked = replace(belief, opponent_pawns=matrix(chess.A5, 0.6))
    assert outcome_for(blocked, "a2b3").check_probability == pytest.approx(0.4)
    promotion = replace(belief, visible_fen="8/2P5/8/8/8/8/8/7K w - - 0 1")
    assert outcome_for(promotion, "c7c8r").check_probability == 1
    assert outcome_for(promotion, "c7c8b").check_probability == 0
    castle = replace(belief, visible_fen="8/8/8/8/8/8/8/4K2R w - - 0 1", opponent_king=matrix(chess.F8, 1))
    assert outcome_for(castle, "e1g1").check_probability == 1
    pinned = replace(castle, opponent_pawns=matrix(chess.G2, 1))
    assert outcome_for(pinned, "e1g1").legal_probability == 0
    impossible = replace(belief, visible_fen="8/8/8/8/8/8/8/R6K w - - 0 1", opponent_king=matrix(chess.A7, 1))
    assert outcome_for(impossible, "a1a8").legal_probability == 0
    assert outcome_for(impossible, "a1a8").check_probability == 0


def test_only_uncovering_a_king_line_introduces_a_pin():
    belief = BeliefState(chess.WHITE, "8/8/8/8/8/8/4R3/4K3 w - - 0 1", (), opponent_pieces=matrix(chess.E8, 1))
    assert outcome_for(belief, "e2a2").king_safety_risk == pytest.approx(3 / 7)
    assert outcome_for(belief, "e2e4").king_safety_risk == 0
    assert outcome_for(belief, "e2e8").king_safety_risk == 0


def test_pawn_capture_occupancy_is_not_squared():
    belief = BeliefState(
        chess.WHITE,
        "8/8/8/8/8/8/3P4/7K w - - 0 1",
        ("d2e3",),
        opponent_pawns=matrix(chess.E3, 0.10),
        opponent_pieces=matrix(chess.E3, 0.15),
    )
    outcome = outcome_for(belief, "d2e3")
    assert outcome.legal_probability == pytest.approx(0.25)
    assert outcome.capture_probability == pytest.approx(1.0)
    assert outcome.legal_probability * outcome.expected_capture_value == pytest.approx(0.1 * 100 + 0.15 * 360)


@pytest.mark.parametrize(
    ("fen", "uci"),
    [
        ("8/8/8/8/8/8/8/4K2R w - - 0 1", "e1g1"),
        ("8/8/8/8/8/8/8/R3K3 w - - 0 1", "e1c1"),
        ("4k2r/8/8/8/8/8/8/8 b - - 0 1", "e8g8"),
        ("r3k3/8/8/8/8/8/8/8 b - - 0 1", "e8c8"),
    ],
)
def test_castling_can_never_capture_a_hidden_blocker(fen, uci):
    move = chess.Move.from_uci(uci)
    belief = BeliefState(chess.Board(fen).turn, fen, (uci,), opponent_pieces=matrix(move.to_square, 1.0))
    outcome = outcome_for(belief, uci)
    assert outcome.legal_probability == outcome.capture_probability == outcome.expected_capture_value == 0
