"""A known enemy piece need not be safe, or even legal, to recapture."""

from dataclasses import replace

import chess
import pytest

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.mcts import MCTSConfig, search


def mass(*squares: int) -> tuple[float, ...]:
    return tuple(float(i in squares) for i in chess.SQUARES)


def root(belief: BeliefState):
    result = search(belief, config=MCTSConfig(max_iterations=1, time_budget_seconds=2))
    assert result.iterations == 1 and result.root.belief is not None
    return result.root


def back_rank(white: bool = True) -> BeliefState:
    # Our last move, including the square it vacated, establishes the
    # rear queen's entire line. The public count still suggests a pawn.
    return BeliefState(
        color=white,
        visible_fen="8/8/8/8/1Q6/8/5K2/8 w - - 0 1" if white else "8/5k2/8/1q6/8/8/8/8 b - - 0 1",
        legal_actions=("b4b8", "b4a4") if white else ("b5b1", "b5a5"),
        material_summary={"black" if white else "white": {"pieces_remaining": 2, "pawns_captured": 7}},
        opponent_king=mass(chess.C7 if white else chess.C2),
        opponent_pawns=mass(chess.G5 if white else chess.G4),
        referee_log=(
            {"actor": "self", "move_uci": "b5b8" if white else "b4b1"},
            {"actor": "opponent", "capture_square": "b8" if white else "b1"},
            {"actor": "self", "kind": "status", "message": "No pawn captures"},
        ),
        observed_referee_log_size=3,
    )


@pytest.mark.parametrize("white", [True, False])
def test_last_rank_capturer_can_be_a_promoted_piece(white):
    original = back_rank(white)
    move = original.legal_actions[0]
    target = chess.Move.from_uci(move).to_square
    node = root(original)
    result = node.belief
    assert node.children[move].prior_score.capture_probability == 1
    assert result.opponent_pieces == mass(target)
    assert result.opponent_pawns == mass()
    assert result.opponent_king == original.opponent_king
    assert original.opponent_pieces == mass()
    assert root(result).belief == result

    # Grade the exchange separately. The enemy king could take the
    # recapturing queen, even though it could not take the first.
    actual = chess.Board("q7/2k5/8/1Q6/1Q6/8/5K2/8 w - - 0 1")
    if not white:
        actual = actual.mirror()
    assert actual.is_valid()
    actual.push_uci(original.referee_log[0]["move_uci"])
    assert chess.Move.from_uci("c7b8" if white else "c2b1") not in actual.legal_moves
    actual.push_uci("a8b8" if white else "a1b1")
    actual.push_uci(move)
    actual.push_uci("c7b8" if white else "c2b1")
    assert actual.is_insufficient_material()


def pinned() -> BeliefState:
    return BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/5N2/8/5K2 w - - 0 1",
        legal_actions=("f3e5", "f1e2"),
        opponent_king=mass(chess.A8),
        opponent_pawns=mass(chess.E5),
        opponent_pieces=mass(chess.F8, chess.D6),
        referee_log=(
            {"actor": "opponent", "kind": "status", "message": "No pawn captures"},
            {"actor": "opponent", "capture_square": "e5", "next_turn_pawn_tries": 0},
            {"actor": "self", "kind": "illegal_move", "move_uci": "f1e1"},
        ),
    )


@pytest.mark.parametrize("raw", [False, True])
def test_zero_before_capture_rules_out_pawn_but_pin_can_prevent_recapture(raw):
    original = pinned()
    if raw:
        previous = {"actor": "self", "move_uci": "d4e5", "next_turn_pawn_tries": 0}
        original = replace(original, referee_log=(previous, *original.referee_log[1:]))
    node = root(original)
    outcome = node.children["f3e5"].prior_score
    assert outcome.capture_probability == 1 and outcome.pawn_capture_probability == 0
    assert outcome.legal_probability < 1
    rows = node.belief.opponent_king, node.belief.opponent_pawns, node.belief.opponent_pieces
    assert tuple(map(sum, rows)) == pytest.approx((1, 1, 2))
    assert all(sum(values) <= 1 + 1e-8 for values in zip(*rows))
    assert rows[2][chess.E5] == 1
    actual = chess.Board("k4r2/p7/8/4q3/8/5N2/8/5K2 w - - 0 1")
    assert actual.is_valid() and actual.is_pinned(chess.WHITE, chess.F3)
    assert chess.Move.from_uci("f3e5") not in actual.legal_moves


def unchanged(belief: BeliefState):
    projected = root(belief).belief
    assert projected == replace(belief, legal_actions=projected.legal_actions)


@pytest.mark.parametrize("ruleset", ["berkeley", "cincinnati"])
def test_other_variants_keep_their_own_capture_model(ruleset):
    unchanged(replace(back_rank(), ruleset=ruleset))


@pytest.mark.parametrize("previous", [None, "b6b8", "b5a5"])
def test_an_unknown_square_in_the_supporting_line_can_hide_a_blocker(previous):
    belief = back_rank()
    first = ({"actor": "self", "move_uci": previous},) if previous else ()
    unchanged(replace(belief, referee_log=(*first, *belief.referee_log[1:])))


@pytest.mark.parametrize("prior", [(), ({"actor": "opponent", "kind": "status", "message": "1 pawn try"},)])
def test_our_own_zero_does_not_rule_out_a_pawn(prior):
    belief = pinned()
    unchanged(replace(belief, referee_log=(*prior, *belief.referee_log[1:])))


def test_a_permitted_en_passant_capture_can_leave_the_guarded_square_empty():
    actual = chess.Board("k7/8/8/8/3p4/8/4PN2/5K2 w - - 0 1")
    actual.push_uci("e2e4")
    assert actual.has_legal_en_passant()
    actual.push_uci("d4e3")
    assert actual.piece_at(chess.E4) is None
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/5N2/5K2 w - - 0 1",
        legal_actions=("f2e4", "f1e2"),
        opponent_king=mass(chess.A8),
        opponent_pawns=mass(chess.E3),
        referee_log=(
            {"actor": "self", "move_uci": "e2e4", "next_turn_pawn_tries": 1},
            {"actor": "opponent", "capture_square": "e4", "next_turn_pawn_tries": 0},
        ),
    )
    unchanged(belief)


def test_a_later_completed_move_expires_the_capture():
    belief = back_rank()
    unchanged(replace(belief, referee_log=(*belief.referee_log, {"actor": "opponent", "move_done": True})))


def test_no_material_is_invented_without_a_remaining_nonking():
    unchanged(replace(back_rank(), opponent_pawns=mass()))


def test_latest_structured_notice_beats_an_older_zero_and_the_flat_log():
    belief = pinned()
    turns = (
        {"black": [{"kind": "status", "message": "No pawn captures"}, {"move_done": True}]},
        {
            "white": [{"move_uci": "d4e5", "move_done": True}],
            "black": [{"kind": "status", "message": "1 pawn try"}, {"capture_square": "e5"}],
        },
        {"white": [{"kind": "status", "message": "No pawn captures"}]},
    )
    unchanged(replace(belief, referee_turns=turns))


def test_no_defender_leaves_a_king_capture_possible():
    belief = back_rank()
    unchanged(replace(belief, visible_fen="8/8/8/8/2Q5/8/5K2/8 w - - 0 1", legal_actions=("c4c8", "c4a4")))
