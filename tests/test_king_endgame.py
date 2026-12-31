from dataclasses import replace

import chess
import pytest

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.king_endgame import _controlled, _reference_board, _try_move, rank_king_endgame


QUEEN = "8/8/1QK5/8/8/8/8/8 w - - 0 1"
ROOK = "8/7R/1K6/8/8/8/8/8 w - - 0 1"


def _belief(fen=QUEEN, *, actions=(), log=(), turns=()):
    board = chess.Board(fen)
    return BeliefState(
        color=board.turn,
        visible_fen=fen,
        legal_actions=actions or tuple(sorted(m.uci() for m in board.generate_pseudo_legal_moves())),
        material_summary={"black" if board.turn else "white": {"pieces_remaining": 1}},
        referee_log=tuple(log),
        referee_turns=tuple(turns),
    )


def _support(belief):
    return _reference_board(belief, chess.Board(belief.visible_fen))[0]


@pytest.mark.parametrize(
    "fen, square, actions, mate",
    [
        (QUEEN, "a8", ("b6c7", "b6b8", "b6b5", "b6b7"), "b6b7"),
        ("8/8/8/8/8/1qk5/8/8 b - - 0 1", "a1", ("b3c2", "b3b1", "b3b4", "b3b2"), "b3b2"),
        (ROOK, "a8", ("h7h6", "b6b5", "h7h8"), "h7h8"),
    ],
)
def test_mates_after_an_opponent_capture_without_using_probability_cutoffs(fen, square, actions, mate):
    belief = _belief(fen, actions=actions, log=[{"actor": "opponent", "capture_square": square}])
    assert _support(belief) == chess.BB_SQUARES[chess.parse_square(square)]
    order = rank_king_endgame(belief, actions)
    assert order[0] == mate
    assert sorted(order) == sorted(actions)


def test_when_mate_is_unavailable_avoid_stalemate_and_losing_the_queen():
    actions = ("b6c7", "b6b8", "b6b5")
    belief = _belief(actions=actions, log=[{"actor": "opponent", "capture_square": "a8"}])
    order = rank_king_endgame(belief, actions)
    assert order[0] == "b6b5"
    assert set(order) == set(actions)


def test_private_king_rejections_intersect_without_giving_the_opponent_a_move():
    rejected = {"color": "white", "move_done": False, "move_uci": "c6b7"}
    assert _support(_belief(log=[rejected])) == chess.BB_A8 | chess.BB_C8
    assert _support(_belief(log=[rejected, {**rejected, "move_uci": "c6c7"}])) == chess.BB_C8


def test_reference_board_rewinds_and_replays_typed_history_including_check_and_silence():
    # A capture identifies Ka8. Qa5+ leaves exactly one safe reply, ...Kb8.
    turns = [
        {"black": [{"kind": "capture", "actor": "opponent", "message": "Opponent move — Piece captured at A8"}]},
        {
            "white": [
                {"kind": "status", "message": "No pawn captures"},
                {"kind": "move", "move_uci": "b5a5", "message": "Move attempt — Move complete · Check on file"},
            ],
            "black": [{"kind": "move", "message": "Opponent move — Move complete"}],
        },
    ]
    belief = _belief("8/8/2K5/Q7/8/8/8/8 w - - 0 1", turns=turns)
    assert _support(belief) == chess.BB_B8


def test_last_own_capture_seeds_from_post_capture_position_and_announced_file():
    belief = _belief(
        "8/8/2K5/Q7/8/8/8/8 w - - 0 1",
        log=[
            {"color": "white", "capture_square": "a5", "move_uci": "b5a5", "special_announcement": "CHECK_FILE"},
            {"color": "black", "move_done": True},
        ],
    )
    assert _support(belief) == chess.BB_B8 | chess.BB_B3 | chess.BB_B2 | chess.BB_B1


@pytest.mark.parametrize("fen", [QUEEN, ROOK, "8/8/8/3K4/8/8/3P4/1R6 w - - 0 1"])
def test_singleton_branches_agree_with_full_board_chess_rules(fen):
    visible = chess.Board(fen)
    support = _support(_belief(fen))
    assert support == chess.BB_ALL & ~(visible.occupied | _controlled(visible))
    for square in chess.scan_forward(support):
        full = visible.copy(stack=False)
        full.set_piece_at(square, chess.Piece(chess.KING, not visible.turn))
        for move in visible.generate_pseudo_legal_moves():
            result = _try_move(visible, chess.BB_SQUARES[square], move)
            if not full.is_legal(move):
                assert result.risk == 3
                continue
            full.push(move)
            if full.is_checkmate():
                assert result.risk == 0 and result.cost < 0 and not result.worst
            elif full.is_stalemate():
                assert result.risk == 2
            elif any(full.is_capture(reply) for reply in full.legal_moves):
                assert result.risk == 1
            else:
                assert result.risk == 0
                assert result.worst == sum(chess.BB_SQUARES[m.to_square] for m in full.legal_moves)
            full.pop()


def test_defer_to_general_search_on_ambiguous_inconsistent_or_expired_inputs():
    belief = _belief()
    for other in (
        replace(belief, material_summary={}),
        replace(belief, material_summary={"black": {"pieces_remaining": 2}}),
        replace(belief, visible_fen="bad fen"),
        replace(belief, visible_fen="k7/8/1QK5/8/8/8/8/8 w - - 0 1"),
        replace(belief, color=chess.BLACK, material_summary={"white": {"pieces_remaining": 1}}),
        _belief(log=[{"actor": "opponent", "capture_square": "c6"}]),
        _belief("8/8/1BK5/8/8/8/8/8 w - - 0 1"),
    ):
        assert rank_king_endgame(other, other.legal_actions) is None
    assert rank_king_endgame(belief, ()) is None
    assert rank_king_endgame(belief, ("invalid",)) is None
    assert rank_king_endgame(belief, belief.legal_actions, deadline=0.0) is None


def test_reranks_using_information_from_the_failed_attempt():
    from darkboard_mcts.search import after_attempt

    actions = ("c6b7", "b6b5", "b6a7", "b6a5")
    belief = _belief(actions=actions)
    assert rank_king_endgame(belief, actions)[0] == "c6b7"
    retry = after_attempt(belief, "c6b7", {"move_done": False, "announcement": "ILLEGAL_MOVE"})
    assert _support(retry) == chess.BB_A8 | chess.BB_C8
    assert rank_king_endgame(retry, retry.legal_actions)[0] == "b6a5"


def test_discovered_long_diagonal_check_forces_a_single_reply_and_mate():
    belief = _belief(
        "8/8/2K5/8/8/8/8/7Q w - - 0 1",
        log=[{"color": "black", "capture_square": "a8"}],
    )
    assert rank_king_endgame(belief, belief.legal_actions)[0] == "c6b6"
    reply = _belief(
        "8/8/1K6/8/8/8/8/7Q w - - 0 2",
        log=[
            *belief.referee_log,
            {"color": "white", "move_uci": "c6b6", "special_announcement": "CHECK_LONG_DIAGONAL"},
            {"color": "black", "move_done": True},
        ],
    )
    assert _support(reply) == chess.BB_B8
    assert rank_king_endgame(reply, reply.legal_actions)[0] == "h1b7"


def test_deadline_during_lookahead_discards_the_partial_ranking(monkeypatch):
    belief = _belief()
    clock = iter([0.0, 0.1, 0.2, 0.3, 1.0])
    monkeypatch.setattr("darkboard_mcts.king_endgame.time.monotonic", lambda: next(clock, 1.0))
    assert rank_king_endgame(belief, belief.legal_actions, deadline=0.5) is None


def test_search_uses_confirmed_endgame_and_never_appends_an_unavailable_attempt():
    from darkboard_mcts.mcts import MCTSConfig, search

    belief = _belief(actions=("b6b5", "b6b7"), log=[{"actor": "opponent", "capture_square": "a8"}])
    assert rank_king_endgame(belief, ("b6b7", "b6c7")) is None
    result = search(belief, config=MCTSConfig(time_budget_seconds=1.0))
    assert result.used_endgame and not result.used_fallback
    assert result.actions == ("b6b7", "b6b5")


def test_even_a_zero_probability_king_can_make_a_move_stalemate():
    # The refusal leaves Ka8 or Kc8. Qc7 stalemates Ka8, even when the
    # approximate matrix puts its entire mass on the other square.
    belief = _belief(
        actions=("b6c7", "b6b7"),
        log=[{"color": "white", "move_done": False, "move_uci": "c6b7"}],
    )
    belief = replace(belief, opponent_king=tuple(float(s == chess.C8) for s in chess.SQUARES))
    assert _support(belief) == chess.BB_A8 | chess.BB_C8
    assert rank_king_endgame(belief, belief.legal_actions)[0] == "b6b7"


def test_mating_net_discounts_stalemate_and_king_captures_with_another_man_left():
    from darkboard_mcts.king_endgame import mating_net_mass

    def mass(fen, uci, squares):
        view = replace(_belief(fen), opponent_king=tuple(squares.get(sq, 0.0) for sq in chess.SQUARES))
        return mating_net_mass(view, chess.Board(fen), chess.Move.from_uci(uci))

    # Qc7 mates on c8, but a king on a8 would have no move and no check.
    assert mass(QUEEN, "b6c7", {chess.C8: 1}) == 1
    assert mass(QUEEN, "b6c7", {chess.C8: 0.99, chess.A8: 0.01}) == 0
    assert mass(QUEEN, "b6b7", {chess.C8: 0.75, chess.A8: 0.25}) == 0.25
    # Rh8 would trap Ka8 or Kb8, but Kg8 could take the rook.
    assert mass(ROOK, "h7h8", {chess.A8: 0.5, chess.B8: 0.5}) == 1
    assert mass(ROOK, "h7h8", {chess.A8: 0.99, chess.G8: 0.01}) == 0
    assert mass(ROOK, "h7h8", {}) == 0
