from __future__ import annotations

import chess
import pytest

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evidence import (
    RefereeEvent,
    advance_opponent,
    apply_move_result_evidence,
    apply_referee_log_evidence,
    check_direction,
    condition_attempt,
    last_opponent_move,
    referee_events,
    restore_belief_snapshot,
)


def matrix(square: chess.Square, value: float, *, total: float | None = None) -> tuple[float, ...]:
    values = [0.0] * 64
    values[square] = value
    if total is not None and total > value:
        values[chess.H6] = total - value
    return tuple(values)


def base_belief(**overrides) -> BeliefState:
    values = {
        "color": chess.WHITE,
        "visible_fen": "8/8/8/8/8/8/3P4/R6K w - - 0 1",
        "legal_actions": ("d2e3", "d2d3"),
        "material_summary": {"white": {"pieces_remaining": 10}, "black": {"pieces_remaining": 16}},
    }
    values.update(overrides)
    return BeliefState(**values)


def test_failed_pawn_capture_attempt_suppresses_target_occupancy() -> None:
    belief = base_belief(opponent_pawns=matrix(chess.E3, 4.0, total=8.0))

    updated = apply_move_result_evidence(
        belief,
        uci="d2e3",
        result={"announcement": "ILLEGAL_MOVE", "move_done": False},
    )

    assert updated.opponent_pawns[chess.E3] < belief.opponent_pawns[chess.E3]
    assert sum(updated.opponent_pawns) == pytest.approx(8.0)
    assert updated.observed_referee_log_size == 1


def test_failed_sliding_attempt_boosts_possible_hidden_blockers() -> None:
    belief = base_belief(
        visible_fen="8/8/8/8/8/8/8/R6K w - - 0 1",
        legal_actions=("a1a8",),
    )

    updated = apply_move_result_evidence(
        belief,
        uci="a1a8",
        result={"announcement": "ILLEGAL_MOVE", "move_done": False},
    )

    assert updated.opponent_pieces[chess.A2] > belief.opponent_pieces[chess.A2]
    assert updated.opponent_pawns[chess.A2] > belief.opponent_pawns[chess.A2]


def test_capture_result_removes_captured_pawn_from_expected_count() -> None:
    belief = base_belief(opponent_pawns=matrix(chess.E3, 4.0, total=8.0))

    updated = apply_move_result_evidence(
        belief,
        uci="d2e3",
        result={
            "announcement": "CAPTURE_DONE",
            "move_done": True,
            "capture_square": "e3",
            "captured_piece_announcement": "PAWN",
        },
    )

    assert updated.opponent_pawns[chess.E3] == 0
    assert sum(updated.opponent_pawns) == pytest.approx(7.0)


def test_check_announcement_boosts_king_density_on_attacked_squares() -> None:
    belief = base_belief(
        visible_fen="8/8/8/8/8/8/8/R6K w - - 0 1",
        legal_actions=("a1d1",),
    )

    updated = apply_move_result_evidence(
        belief,
        uci="a1d1",
        result={"announcement": "REGULAR_MOVE", "special_announcement": "CHECK_FILE", "move_done": True},
    )

    assert updated.opponent_king[chess.D7] > belief.opponent_king[chess.D7]
    assert sum(updated.opponent_king) == pytest.approx(1.0)


def test_restore_snapshot_applies_new_referee_log_once() -> None:
    current = base_belief(
        referee_log=({"announcement": "Move attempt — Pawn captured at E3", "capture_square": None},),
    )
    snapshot = {
        "game_id": "",
        "ruleset": "wild16",
        "color": "white",
        "observed_referee_log_size": 0,
        "opponent_pawns": list(matrix(chess.E3, 4.0, total=8.0)),
        "opponent_king": list(current.opponent_king),
        "opponent_pieces": list(current.opponent_pieces),
    }

    updated = restore_belief_snapshot(current, snapshot)
    reapplied = apply_referee_log_evidence(updated)

    assert updated.opponent_pawns[chess.E3] == 0
    assert sum(updated.opponent_pawns) == pytest.approx(8.0)
    assert updated.observed_referee_log_size == 1
    assert reapplied.opponent_pawns == updated.opponent_pawns


def test_incompatible_snapshot_falls_back_to_current_priors() -> None:
    current = base_belief()
    snapshot = {
        "ruleset": "wild16",
        "color": "black",
        "observed_referee_log_size": 10,
        "opponent_pawns": list(matrix(chess.E3, 8.0)),
    }

    updated = restore_belief_snapshot(current, snapshot)

    assert updated.color == chess.WHITE
    assert updated.observed_referee_log_size == 0
    assert updated.opponent_pawns == current.opponent_pawns


def public_position(fen: str, **state) -> BeliefState:
    return BeliefState.from_api_state(
        {
            "your_fen": fen,
            "your_color": "white" if chess.Board(fen).turn else "black",
            "move_number": 21,
            **state,
        }
    )


def assert_maps(belief, totals=(1, 8, 7)):
    board = chess.Board(belief.visible_fen)
    rows = belief.opponent_king, belief.opponent_pawns, belief.opponent_pieces
    assert tuple(map(sum, rows)) == pytest.approx(totals)
    for sq, values in enumerate(zip(*rows)):
        assert min(values) >= 0
        assert sum(values) <= 1 + 1e-12
        if board.piece_at(sq):
            assert not any(values)
        if chess.square_rank(sq) in (0, 7):
            assert not values[1]


def test_typed_and_flattened_history_are_one_log_and_never_disclose_enemy_uci():
    belief = base_belief(
        referee_turns=(
            {
                "black": [
                    {
                        "kind": "capture",
                        "actor": "opponent",
                        "move_uci": "a8a1",
                        "message": "Opponent move — Pawn captured at A1 · Double check · Check on file · Check by knight",
                    }
                ]
            },
            {
                "white": [
                    {"kind": "status", "actor": "self", "message": "2 pawn tries"},
                    {"kind": "illegal_move", "move_uci": "d2e3"},
                ]
            },
        ),
        referee_log=({"announcement": "Opponent move — Move complete"},),
    )
    events = referee_events(belief)
    assert len(events) == 3
    assert events[0].uci is None
    assert not events[2].move_done and events[2].uci == "d2e3"
    assert last_opponent_move(belief) == RefereeEvent(
        ours=False,
        move_done=True,
        capture_square=chess.A1,
        captured_kind="PAWN",
        checks=("CHECK_FILE", "CHECK_KNIGHT"),
        pawn_tries=2,
    )
    assert referee_events(belief, start=2) == events[2:]


@pytest.mark.parametrize(
    ("color", "pawn", "first", "second"),
    [
        (chess.WHITE, chess.E7, chess.E6, chess.E5),
        (chess.BLACK, chess.E2, chess.E3, chess.E4),
    ],
)
def test_quiet_pawn_motion_is_directional_and_respects_blockers(color, pawn, first, second):
    board = chess.Board(None)
    board.turn = color
    belief = base_belief(color=color, visible_fen=board.fen(), opponent_pawns=matrix(pawn, 1.0))
    advanced = advance_opponent(belief, board)
    assert advanced.opponent_pawns[first] == advanced.opponent_pawns[second] == pytest.approx(0.5)
    assert sum(advanced.opponent_pawns) == pytest.approx(1)
    board.set_piece_at(first, chess.Piece(chess.ROOK, color))
    assert advance_opponent(belief, board).opponent_pawns == belief.opponent_pawns


def test_one_man_moves_across_classes_and_sliders_cannot_jump_visible_blockers():
    belief = base_belief(
        visible_fen="8/8/8/8/8/P7/8/7K w - - 0 1",
        opponent_king=matrix(chess.E8, 1),
        opponent_pawns=matrix(chess.E7, 1),
        opponent_pieces=matrix(chess.A7, 1),
    )
    advanced = advance_opponent(belief, chess.Board(belief.visible_fen))
    assert_maps(advanced, (1, 1, 1))
    assert advanced.opponent_king[chess.E8] == pytest.approx(2 / 3)
    assert advanced.opponent_pawns[chess.E7] == pytest.approx(2 / 3)
    assert advanced.opponent_pieces[chess.A7] == pytest.approx(2 / 3)
    assert advanced.opponent_pieces[chess.A2] == 0
    assert advanced.opponent_pieces[chess.A4] > 0
    assert advanced.opponent_pieces[chess.C6] > 0  # knight
    assert advanced.opponent_pieces[chess.C3] == 0


def test_black_processes_first_public_move_once_and_late_reconnect_uses_diffuse_prior():
    fen = "rnbqkbnr/pppppppp/8/8/8/8/8/8 b - - 0 1"
    log = [{"ply": 1, "announcement": "Opponent move — Move complete"}, {"ply": 2, "announcement": "No pawn captures"}]
    initial = public_position(fen, move_number=2, referee_log=log)
    assert initial.opponent_king[chess.E1] == initial.opponent_pawns[chess.E2] == 1
    advanced = restore_belief_snapshot(initial, None)
    assert_maps(advanced)
    assert advanced.opponent_king[chess.E1] == advanced.opponent_pieces[chess.A1] == 1
    assert advanced.opponent_pawns[chess.E4] > 0
    assert advanced.opponent_pieces[chess.C3] > 0
    assert advanced.opponent_pieces[chess.E3] == 0
    assert advanced == apply_referee_log_evidence(advanced)
    late = public_position(fen, move_number=42)
    assert 0 < late.opponent_king[chess.E1] < 1


def test_own_live_result_then_opponent_status_and_move_matches_raw_log_with_single_hint():
    fen = "8/8/8/8/8/8/3P4/R6K w - - 0 1"
    before = public_position(fen)
    used = apply_move_result_evidence(before, uci="d2d3", result={"move_done": True, "next_turn_pawn_tries": 1})
    assert used.opponent_pawns[chess.E4] > before.opponent_pawns[chess.E4]
    assert used.opponent_pawns[chess.E3] < before.opponent_pawns[chess.E3]
    assert used.observed_referee_log_size == 1
    after_fen = "8/8/8/8/8/3P4/8/7K w - - 0 1"  # enemy captured the rook
    turns = [
        {
            "white": [{"actor": "self", "move_uci": "d2d3", "message": "Move attempt — Move complete"}],
            "black": [
                {"kind": "status", "actor": "opponent", "message": "1 pawn try"},
                {"kind": "capture", "actor": "opponent", "message": "Opponent move — Piece captured at A1"},
            ],
        },
        {"white": [{"kind": "status", "actor": "self", "message": "No pawn captures"}]},
    ]
    raw = [
        {"color": "white", "move_done": True, "next_turn_pawn_tries": 1},
        {
            "color": "black",
            "move_done": True,
            "next_turn_pawn_tries": 0,
            "capture_square": "a1",
            "captured_piece_announcement": "PIECE",
        },
    ]
    snapshot = {
        name: getattr(used, name)
        for name in ("opponent_king", "opponent_pawns", "opponent_pieces", "observed_referee_log_size")
    }
    structured = restore_belief_snapshot(public_position(after_fen, referee_turns=turns), snapshot)
    benchmark = restore_belief_snapshot(public_position(after_fen, referee_log=raw), snapshot)
    assert_maps(structured)
    assert structured.observed_referee_log_size == 4
    assert benchmark.observed_referee_log_size == 2
    assert structured.opponent_pawns == pytest.approx(benchmark.opponent_pawns)
    assert structured.opponent_pieces == pytest.approx(benchmark.opponent_pieces)
    assert structured.opponent_king == pytest.approx(benchmark.opponent_king)
    assert structured.opponent_king[chess.A1] + structured.opponent_pieces[chess.A1] == pytest.approx(1)
    assert structured.opponent_pieces[chess.C4] == structured.opponent_pawns[chess.E4] == 0
    assert apply_referee_log_evidence(structured) == structured


@pytest.mark.parametrize(
    ("push", "victim", "landing", "pawn", "fen"),
    [
        ("e2e4", "e4", chess.E3, chess.D4, "8/8/8/8/8/8/8/7K w - - 0 1"),
        ("e7e5", "e5", chess.E6, chess.D5, "7k/8/8/8/8/8/8/8 b - - 0 1"),
    ],
)
def test_en_passant_announcement_names_victim_not_necessarily_landing(push, victim, landing, pawn, fen):
    belief = base_belief(
        color=chess.Board(fen).turn,
        visible_fen=fen,
        opponent_pawns=matrix(pawn, 1),
        referee_log=(
            {"actor": "self", "move_uci": push, "move_done": True},
            {"actor": "opponent", "capture_square": victim, "captured_piece_announcement": "PAWN"},
        ),
    )
    updated = apply_referee_log_evidence(belief)
    assert updated.opponent_pawns[landing] == 1
    assert updated.opponent_pawns[chess.parse_square(victim)] == 0


def test_no_pawn_captures_preserves_possible_targets_of_pinned_pawn():
    fen = "8/8/8/8/8/8/P3P3/4K3 w - - 0 1"
    belief = public_position(fen, referee_log=[{"ply": 21, "announcement": "No pawn captures"}])
    updated = apply_referee_log_evidence(belief)
    assert updated.opponent_pawns[chess.B3] == updated.opponent_pieces[chess.B3] == 0
    assert 0 < updated.opponent_pawns[chess.D3] < belief.opponent_pawns[chess.D3]
    assert_maps(updated)


def test_empty_simulation_does_not_reseed_and_does_not_move_cursor():
    empty = base_belief(material_summary={}, observed_referee_log_size=4)
    for legal in (False, True):
        assert condition_attempt(empty, chess.Board(empty.visible_fen), "a1a8", RefereeEvent(move_done=legal)) == empty


def test_castling_clears_every_traversed_square_and_discovered_check_uses_post_move_board():
    before = public_position("8/8/8/8/8/8/8/R3K3 w - - 0 1")
    moved = condition_attempt(
        before, chess.Board(before.visible_fen), "e1c1", RefereeEvent(move_done=True, checks=("CHECK_FILE",))
    )
    assert sum(moved.opponent_king) == pytest.approx(1)
    assert all(not p or chess.square_file(sq) == 3 for sq, p in enumerate(moved.opponent_king))
    for row in (moved.opponent_king, moved.opponent_pawns, moved.opponent_pieces):
        assert not any(row[:5])


def test_malformed_snapshot_does_not_poison_the_current_maps():
    belief = public_position("8/8/8/8/8/8/3P4/R6K w - - 0 1")
    restored = restore_belief_snapshot(
        belief,
        {
            "opponent_king": matrix(chess.A8, float("nan")),
            "opponent_pawns": matrix(chess.A8, float("inf")),
            "opponent_pieces": matrix(chess.A8, -1),
        },
    )
    assert_maps(restored)
    assert restored.opponent_king == pytest.approx(belief.opponent_king)
    assert restored.opponent_pawns == pytest.approx(belief.opponent_pawns)
    assert restored.opponent_pieces == pytest.approx(belief.opponent_pieces)


def test_wild16_diagonals_depend_on_king_quadrant():
    assert check_direction(chess.C3, chess.B2) == "CHECK_LONG_DIAGONAL"
    assert check_direction(chess.C1, chess.B2) == "CHECK_SHORT_DIAGONAL"
    assert check_direction(chess.G3, chess.F2) == "CHECK_SHORT_DIAGONAL"
    assert check_direction(chess.E3, chess.F2) == "CHECK_LONG_DIAGONAL"


def test_capturing_the_last_pawn_does_not_resurrect_it_on_the_following_turn():
    belief = base_belief(opponent_king=matrix(chess.E8, 1), opponent_pawns=matrix(chess.E3, 1))
    captured = apply_move_result_evidence(
        belief,
        uci="d2e3",
        result={"move_done": True, "capture_square": "e3", "captured_piece_announcement": "PAWN"},
    )
    assert sum(captured.opponent_pawns) == 0
    current = public_position(
        "8/8/8/8/8/4P3/8/R6K w - - 0 1",
        material_summary={"black": {"pieces_remaining": 1}},
        referee_log=[{"color": "white", "capture_square": "e3"}, {"color": "black"}],
    )
    restored = restore_belief_snapshot(
        current,
        {
            "observed_referee_log_size": 1,
            "opponent_king": captured.opponent_king,
            "opponent_pawns": captured.opponent_pawns,
            "opponent_pieces": captured.opponent_pieces,
        },
    )
    assert_maps(restored, (1, 0, 0))
    assert restored.opponent_king[chess.E8] == 0
    assert sum(
        restored.opponent_king[sq] for sq in chess.scan_forward(chess.BB_KING_ATTACKS[chess.E8])
    ) == pytest.approx(1)


def test_knight_check_shifts_only_the_checker_class_toward_knight_squares():
    fen = "8/8/8/8/8/8/8/4K3 w - - 0 1"

    def incoming(**extra):
        return apply_referee_log_evidence(public_position(fen, referee_log=[{"color": "black", **extra}]))

    quiet = incoming()
    checked = incoming(special_announcement="CHECK_KNIGHT")
    assert checked.opponent_pieces[chess.F3] > quiet.opponent_pieces[chess.F3]
    assert checked.opponent_pieces[chess.F4] < quiet.opponent_pieces[chess.F4]
    assert checked.opponent_pawns == pytest.approx(quiet.opponent_pawns)
    assert checked.opponent_king == pytest.approx(quiet.opponent_king)
