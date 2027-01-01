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


@pytest.mark.parametrize("reply", ["d7d5", "f7f5"])
def test_cincinnati_real_referee_opening_uses_the_hint_until_a_capture_succeeds(reply):
    game = KriegspielGame(ruleset="cincinnati")
    opening = _view("cincinnati", men=16, ply=1, your_fen="8/8/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1")
    white = game.ask_for(KriegspielMove(QuestionAnnouncement.COMMON, chess.Move.from_uci("e2e4")))
    assert white.next_turn_has_pawn_capture is False
    moved = after_attempt(opening, "e2e4", {"move_done": True, "next_turn_has_pawn_capture": False})
    black = game.ask_for(KriegspielMove(QuestionAnnouncement.COMMON, chess.Move.from_uci(reply)))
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

    # Both replies give White the same observation. The first try can be
    # refused, in which case the original announcement still holds.
    remaining = {"e4d5", "e4f5"}
    while remaining:
        result = search(conditioned, config=MCTSConfig(max_iterations=64))
        attempt = result.actions[0]
        assert attempt in remaining
        remaining.remove(attempt)
        answer = game.ask_for(KriegspielMove(QuestionAnnouncement.COMMON, chess.Move.from_uci(attempt)))
        if answer.move_done:
            assert attempt[2:] == reply[2:]
            assert answer.capture_at_square == chess.parse_square(reply[2:])
            break
        conditioned = after_attempt(conditioned, attempt, {"move_done": False, "announcement": "ILLEGAL_MOVE"})
        assert last_opponent_move(conditioned).has_pawn_capture is True
    else:
        pytest.fail("Both plausible captures were refused")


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


def _queen_exchange(pawn_share, *, pressure=0.2):
    # The unknown man on d4 just captured. Only a pawn on e5 can retaliate.
    return replace(
        _view(
            "berkeley",
            men=6,
            your_fen="8/8/8/8/7K/8/1P1Q4/8 w - - 0 1",
            allowed_moves=["d2d4"],
            referee_log=[{"actor": "opponent", "capture_square": "d4"}],
        ),
        opponent_king=_mass((chess.A8, 1)),
        opponent_pawns=_mass(
            (chess.D4, pawn_share),
            (chess.E5, pressure),
            (chess.F7, 1 - pressure),
            (chess.A7, 1),
            (chess.B7, 1),
            (chess.C7, 1),
        ),
        opponent_pieces=_mass((chess.D4, 1 - pawn_share)),
    )


def _queen_leaf(view):
    return search(view, config=MCTSConfig(max_iterations=1)).root.children["d2d4"]


def test_berkeley_queen_recapture_prices_one_untyped_exchange():
    action = _queen_leaf(_queen_exchange(0.6))
    assert set(action.own_outcomes) == {"capture"}
    capture = action.own_outcomes["capture"]
    rate = 0.6 * 0.99 + 0.4 * 0.2
    assert capture.opponent_outcomes["capture_d4"].probability == pytest.approx(rate)
    assert capture.opponent_outcomes["quiet"].probability == pytest.approx(1 - rate)
    assert action.value == pytest.approx(capture.value - 900 * rate)
    # Fallback pays only the increase over its existing safety term.
    baseline = _queen_leaf(_queen_exchange(0)).prior_score
    assert action.prior_score.safety_penalty - baseline.safety_penalty == pytest.approx(900 * (rate - 0.2))


def test_berkeley_risk_is_conditional_on_an_accepted_capture():
    # Half the mass lies off d4 and a pawn may block the path on d3.
    view = replace(
        _queen_exchange(0.6),
        opponent_pawns=_mass(
            (chess.D4, 0.3),
            (chess.D3, 0.5),
            (chess.E5, 0.2),
            (chess.F7, 0.8),
            (chess.A7, 1),
            (chess.B7, 1),
            (chess.C7, 1),
        ),
        opponent_pieces=_mass((chess.D4, 0.2)),
    )
    action = _queen_leaf(view)
    rejected, quiet, capture = (action.own_outcomes[key] for key in ("illegal", "quiet", "capture"))
    assert (rejected.probability, quiet.probability, capture.probability) == pytest.approx((0.5, 0.25, 0.25))
    assert set(rejected.opponent_outcomes) == {"retry"}
    assert quiet.opponent_outcomes["capture_d4"].probability == pytest.approx(0.1)
    assert capture.opponent_outcomes["capture_d4"].probability == pytest.approx(0.6 * 0.99 + 0.4 * 0.2)
    baseline = _queen_leaf(replace(view, ruleset="wild16")).prior_score
    delta = action.prior_score.safety_penalty - baseline.safety_penalty
    assert delta == pytest.approx(0.25 * 900 * 0.6 * (0.99 - 0.2))


@pytest.mark.parametrize("enabled", [False, True])
def test_berkeley_queen_avoids_a_pawn_trade_but_can_take_a_piece(enabled):
    config = MCTSConfig(enabled=enabled, max_iterations=64)
    for share, preferred in [(1, "b2b4"), (0, "d2d4")]:
        view = replace(_queen_exchange(share), legal_actions=("d2d4", "b2b4", "d2d3"))
        result = search(view, config=config)
        assert result.used_fallback != enabled
        assert result.actions[0] == preferred
        assert set(result.actions) == set(view.legal_actions)


def test_berkeley_queen_risk_respects_support_checks_and_sparse_material():
    view = _queen_exchange(0.6)
    # The queen vacates d2, uncovering the rook's protection on d4.
    protected = replace(view, visible_fen="8/8/8/8/7K/8/1P1Q4/3R4 w - - 0 1")
    checked = replace(view, referee_log=({**view.referee_log[0], "checks": ["CHECK_RANK"]},))
    sparse = replace(view, opponent_pawns=_mass((chess.D4, 0.6), (chess.E5, 0.2), (chess.F7, 0.8)))
    for position in (protected, checked, sparse):
        replies = _queen_leaf(position).own_outcomes["capture"].opponent_outcomes
        assert replies["capture_d4"].probability == pytest.approx(0.2)
    safe = _queen_leaf(_queen_exchange(1, pressure=0))
    assert set(safe.own_outcomes["capture"].opponent_outcomes) == {"quiet"}
    certain = _queen_leaf(_queen_exchange(1, pressure=1))
    assert certain.own_outcomes["capture"].opponent_outcomes["capture_d4"].probability == 1


@pytest.mark.parametrize("ruleset", ["wild16", "cincinnati"])
def test_typed_queen_recaptures_use_control_for_both_reply_distributions(ruleset):
    action = _queen_leaf(replace(_queen_exchange(0.6), ruleset=ruleset))
    assert set(action.own_outcomes) == {"capture", "pawn_capture"}
    for outcome in action.own_outcomes.values():
        assert outcome.opponent_outcomes["capture_d4"].probability == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("line", "straight", "capture"),
    [
        ("a2a4 b7b5 a4b5 b8c6 b5b6 g8f6 b6b7 d7d6", "b7b8q", "b7a8q"),
        ("h2h3 a7a5 b2b4 a5b4 b1c3 b4b3 g1f3 b3b2 d2d3", "b2b1q", "b2a1q"),
    ],
)
def test_berkeley_search_probes_the_less_exposed_promotion_before_pushing(line, straight, capture):
    from darkboard_mcts.local_benchmark import _public_material_summary, _visible_fen

    game = KriegspielGame(ruleset="berkeley")

    def attempt(uci):
        return game.ask_for(KriegspielMove(QuestionAnnouncement.COMMON, chess.Move.from_uci(uci)))

    for uci in line.split():
        assert attempt(uci).move_done
    side = chess.COLOR_NAMES[game.turn]
    view = _view(
        "berkeley",
        your_color=side,
        your_fen=_visible_fen(game, side),
        allowed_moves=sorted(m.chess_move.uci() for m in game.possible_to_ask),
        material_summary=_public_material_summary(game),
        ply=len(line.split()) + 1,
    )
    result = search(view, config=MCTSConfig(max_iterations=96))
    assert result.root.children[straight].visits > result.root.children[capture].visits
    assert result.actions[0] == capture
    assert set(result.actions) == set(view.legal_actions)
    reply = attempt(capture)
    assert reply.move_done and reply.capture_at_square == chess.parse_square(capture[2:4])
    assert reply.captured_piece_announcement is None


@pytest.mark.parametrize("block", ["c2c3", "b1c3"])
def test_berkeley_bishop_retreat_uses_only_the_quiet_referee_reply(block):
    from darkboard_mcts.local_benchmark import _attempt_move, _move_record, _state_payload

    game = KriegspielGame(ruleset="berkeley")
    records = []
    snapshot = None

    def black_view():
        state = _state_payload(
            game, game_code="test", viewer_color="black", state="active",
            move_number=len(records) + 1, move_records=records,
        )
        state["rule_variant"] = "berkeley"
        return restore_belief_snapshot(BeliefState.from_api_state(state), snapshot)

    # After 1. Nf3 e6 2. d3 Bb4+, c3 and Nc3 sound the same to Black.
    for ply, uci in enumerate(("g1f3", "e7e6", "d2d3", "f8b4", block), 1):
        color = chess.COLOR_NAMES[game.turn]
        if color == "black":
            view = black_view()
        reply = _attempt_move(game, uci)
        assert reply["move_done"]
        records.append(_move_record(ply=ply, color=color, uci=uci, result=reply))
        if color == "black":
            snapshot = serialize_belief(after_attempt(view, uci, reply))

    view = black_view()
    events = referee_events(view)
    assert events[-2].checks == ("CHECK_LONG_DIAGONAL",)
    assert events[-1].uci is None and not events[-1].checks and events[-1].capture_square is None
    assert not chess.Board(view.visible_fen).occupied_co[chess.WHITE]
    result = search(view, config=MCTSConfig(max_iterations=128, time_budget_seconds=3))
    assert result.actions[0] == "b4f8"
    assert result.root.children["b8c6"].visits > result.root.children["b4f8"].visits
    # Only the local grader can distinguish the actual blocker.
    board = game._board.copy(stack=False)
    board.push_uci("b8c6")
    assert board.is_legal(chess.Move.from_uci("c3b4")) == (block == "c2c3")
    assert _attempt_move(game, result.actions[0])["move_done"]


def test_cincinnati_blocked_push_can_reopen_after_a_capture():
    from darkboard_mcts.evidence import repeated_pawn_block
    from darkboard_mcts.local_benchmark import _attempt_move, _move_record, _state_payload

    game = KriegspielGame(ruleset="cincinnati")
    records = []
    push = chess.Move.from_uci("g3g2")

    def play(line):
        for uci in line.split():
            side = chess.COLOR_NAMES[game.turn]
            ply = 1 + sum(r["move_done"] for r in records)
            reply = _attempt_move(game, uci)
            records.append(_move_record(ply=ply, color=side, uci=uci, result=reply))
            assert reply["move_done"] == (uci != push.uci())

    def black_view():
        state = _state_payload(
            game, game_code="test", viewer_color="black", state="active",
            move_number=1 + sum(r["move_done"] for r in records), move_records=records,
        )
        state["rule_variant"] = "cincinnati"
        return BeliefState.from_api_state(state)

    # The g-pawns oppose each other. Only the local referee sees g2.
    play("f2f4 g7g5 h2h3 g5g4 a2a3 g4g3 c2c3 g3g2 d7d5 b2b4 g3g2 d8d7 c1b2")
    view = black_view()
    assert not chess.Board(view.visible_fen).occupied_co[chess.WHITE]
    assert all(event.uci is None for event in referee_events(view) if not event.ours)
    assert repeated_pawn_block(view, push)
    play("d7h3 g2h3")
    view = black_view()
    assert last_opponent_move(view).capture_square == chess.H3
    assert not repeated_pawn_block(view, push)
    assert _attempt_move(game, push.uci())["move_done"]
