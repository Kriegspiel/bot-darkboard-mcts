"""Ordering regressions from the paired Wild 16 matches, using player views only."""

from dataclasses import replace

import chess
import pytest

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evaluation import evaluate_action, ranked_action_scores
from darkboard_mcts.evidence import last_opponent_move, referee_events
from darkboard_mcts.mcts import MCTSConfig, search
from darkboard_mcts.search import after_attempt
from darkboard_mcts.strategy import turn_memory


def _view(placement, actions, *history, **kwargs):
    return BeliefState(chess.WHITE, placement + " w - - 0 1", actions, ply=51, referee_log=history, **kwargs)


def _ours(uci, **kwargs):
    return dict(actor="self", move_uci=uci, **kwargs)


def _reply(**kwargs):
    return dict(actor="opponent", **kwargs)


def _mass(sq):
    return tuple(float(i == sq) for i in chess.SQUARES)


def _scores(belief):
    return {item.uci: item for item in ranked_action_scores(belief)}


def _memory(view):
    return turn_memory(view, chess.Board(view.visible_fen), referee_events(view), last_opponent_move(view))


def test_repeated_queen_shuttle_loses_priority_in_search_and_static_fallback():
    # White's view of a KQP v KP loop. The hidden king and pawn are absent.
    cycle = (_ours("b3c3"), _reply(), _ours("c3b3"), _reply())
    view = _view("8/8/8/8/8/1Q4P1/4K3/8", ("b3c3", "b3a3", "e2e3"), *cycle, *cycle)
    assert _memory(view).repeated == {"b3c3": 2}
    assert _scores(view)["b3c3"].decision_adjustment < -300
    for enabled in (True, False):
        answer = search(view, config=MCTSConfig(enabled=enabled, max_iterations=32))
        assert answer.actions[0] != "b3c3"
        assert set(answer.actions) == set(view.legal_actions)
        assert answer.used_fallback != enabled


def test_repetition_requires_same_friendly_disposition_and_resets_on_progress():
    view = _view(
        "8/8/8/8/8/1Q4P1/4K3/8",
        ("b3c3",),
        _ours("b3c3"),
        _reply(),
        _ours("e1e2"),
        _reply(),
        _ours("c3b3"),
        _reply(),
    )
    assert not _memory(view).repeated
    for progress in (_reply(capture_square="h5"), _ours("g2g3"), _ours("b4c3", capture_square="c3")):
        changed = replace(view, referee_log=(_ours("b3c3"), progress, _ours("c3b3"), _reply()))
        assert not _memory(changed).repeated


def test_king_remembers_unsafe_destinations_across_sources_until_fresh_evidence():
    view = _view(
        "8/8/8/8/8/4K3/8/8",
        ("e3e4", "e3d4"),
        _ours("d3e4", move_done=False),
        _ours("d3e3"),
        _reply(),
    )
    assert _scores(view)["e3e4"].decision_adjustment < 0
    assert search(view, config=MCTSConfig(max_iterations=24)).actions[0] == "e3d4"
    changed = replace(
        view, referee_log=(*view.referee_log[:-1], _reply(capture_square="e4")), opponent_pieces=_mass(chess.E4)
    )
    assert _scores(changed)["e3e4"].decision_adjustment > 0


def test_only_private_failed_probes_matter_and_they_age_out():
    view = _view("8/8/8/8/8/8/P7/3K4", ("a2a3", "d1e1"), _ours("a2a3", move_done=False), _ours("e1d1"), _reply())
    assert _scores(view)["a2a3"].decision_adjustment < 0
    older = replace(view, referee_log=(*view.referee_log, *(_ours("d1e1"), _reply(), _ours("e1d1"), _reply()) * 2))
    assert not _memory(older).recent
    hidden = replace(view, referee_log=(_reply(move_uci="a2a3", move_done=False), _ours("e1d1"), _reply()))
    assert not _memory(hidden).recent


def test_promotions_are_one_route_and_the_remaining_capture_can_be_certain():
    actions = tuple("d7" + target + promotion for target in ("c8", "e8") for promotion in "qrbn")
    view = _view("8/3P4/8/8/8/8/8/4K3", actions, _reply(next_turn_pawn_tries=1))
    assert not _memory(view).forced_pawns
    view = after_attempt(view, "d7c8q", {"move_done": False})
    assert _memory(view).forced_pawns == {"d7e8"}
    scores = _scores(view)
    assert scores["d7e8q"].legal_probability == scores["d7e8q"].capture_probability == 1
    assert scores["d7c8r"].decision_adjustment < -1000
    answer = search(view, config=MCTSConfig(max_iterations=24))
    assert answer.actions[0] == "d7e8q"
    assert set(answer.actions) == set(actions) - {"d7c8q"}


def test_structured_count_and_rejection_survive_restore_and_do_not_double_count_flat_log():
    view = _view("8/8/8/3P4/8/8/8/K7", ("d5e6", "d5c6"), _reply(next_turn_pawn_tries=2))
    view = replace(
        view, referee_turns=({"black": [_reply()]}, {"white": [{"kind": "status", "message": "1 pawn try"}]})
    )
    assert not _memory(view).forced_pawns
    retried = after_attempt(view, "d5c6", {"move_done": False})
    score = _scores(retried)["d5e6"]
    assert score == evaluate_action(retried, board=chess.Board(retried.visible_fen), uci="d5e6")
    assert score.legal_probability == score.pawn_capture_probability == 1


def test_blocked_single_push_discourages_double_push_but_check_can_require_interposition():
    view = _view("8/8/8/8/4K3/8/2P5/8", ("c2c3", "c2c4", "e4e5"), _reply())
    failed = {"move_done": False}
    assert _scores(after_attempt(view, "c2c3", failed))["c2c4"].decision_adjustment < -1000
    checked = replace(view, referee_log=(_reply(checks=["CHECK_RANK"]),))
    assert _scores(after_attempt(checked, "c2c3", failed))["c2c4"].decision_adjustment == 0


@pytest.mark.parametrize(("check", "along", "escape"), [("CHECK_RANK", "d4e4", "d4d5"), ("CHECK_FILE", "d4d5", "d4e4")])
def test_king_prefers_leaving_check_line_but_can_take_a_known_checker(check, along, escape):
    view = _view("8/8/8/8/3K4/8/8/8", (along, escape), _reply(checks=[check]))
    assert search(view, config=MCTSConfig(max_iterations=16)).actions == (escape, along)
    known = replace(
        view,
        opponent_pieces=_mass(chess.parse_square(along[2:])),
        referee_log=(_reply(checks=[check], capture_square=along[2:]),),
    )
    assert _scores(known)[along].decision_adjustment > 0


def test_contact_checks_have_a_cost_only_when_the_major_is_loose():
    loose = _view("8/8/Q7/8/8/8/8/7K", ("a6d6",), opponent_king=_mass(chess.D7))
    defended = replace(loose, visible_fen="8/8/Q7/4K3/8/8/8/8 w - - 0 1")
    assert _scores(loose)["a6d6"].decision_adjustment < -400
    assert _scores(defended)["a6d6"].decision_adjustment == 0
    assert _scores(replace(defended, opponent_pawns=_mass(chess.C7)))["a6d6"].decision_adjustment < 0


def test_king_escort_is_color_symmetric():
    view = _view("8/8/8/3P4/8/8/4K3/8", ("e2d3", "e2e1"))
    other = replace(
        view,
        visible_fen=chess.Board(view.visible_fen).mirror().fen(),
        color=chess.BLACK,
        legal_actions=("e7d6", "e7e8"),
    )
    assert _scores(view)["e2d3"].decision_adjustment == _scores(other)["e7d6"].decision_adjustment > 0
    assert _scores(view)["e2e1"].decision_adjustment == _scores(other)["e7e8"].decision_adjustment < 0


def test_single_hint_rules_out_shared_target_when_other_pawn_cannot_be_pinned():
    view = _view("8/8/8/8/2P1P3/8/8/K7", ("c4d5", "e4d5", "e4f5"), _reply(next_turn_pawn_tries=1))
    memory = _memory(view)
    assert memory.forced_pawns == {"e4f5"}
    assert memory.excluded_pawns == {"c4d5", "e4d5"}
    assert search(view, config=MCTSConfig(max_iterations=16)).actions[0] == "e4f5"
    for last in (_reply(next_turn_pawn_tries=2), _reply(next_turn_pawn_tries=1, checks=["CHECK_FILE"])):
        assert not _memory(replace(view, referee_log=(last,))).excluded_pawns


def test_single_hint_respects_possible_pins_en_passant_and_incomplete_input():
    view = _view("8/8/8/8/2P1P3/8/8/2K5", ("c4d5", "e4d5", "e4f5"), _reply(next_turn_pawn_tries=1))
    assert _memory(view).excluded_pawns == {"c4d5"}  # c4 may be pinned, e4 cannot be.
    ep = _view("8/8/8/2P1P3/8/8/8/K7", ("c5d6", "e5d6", "e5f6"), _reply(next_turn_pawn_tries=1))
    assert not _memory(ep).excluded_pawns
    partial = replace(view, legal_actions=("c4d5",))
    assert not _memory(partial).excluded_pawns and not _memory(partial).forced_pawns


def test_recently_advanced_pawn_is_a_better_probe_when_a_try_is_announced():
    view = _view("8/8/8/8/3P4/8/P7/K7", ("d4e5", "a2b3"), _ours("d2d4"), _reply(next_turn_pawn_tries=1))
    scores = _scores(view)
    assert scores["d4e5"].decision_adjustment > scores["a2b3"].decision_adjustment


@pytest.mark.parametrize(
    ("line", "legal"),
    [
        ("e2e4 d7d5", {"e4d5"}),
        ("e2e4 d7d5 h2h3", {"d5e4"}),
        ("e2e4 a7a6 e4e5 d7d5", {"e5d6"}),  # en passant
        ("e2e4 a7a6 c2c4 d7d5", {"c4d5", "e4d5"}),
    ],
)
def test_pawn_deductions_survive_every_private_retry_with_wild16(line, legal):
    from darkboard_mcts import local_benchmark as referee

    game = referee.Wild16Game()
    records = []
    for ply, uci in enumerate(line.split(), 1):
        color = referee._color_name(game.turn)
        result = referee._attempt_move(game, uci)
        assert result["move_done"]
        records.append(referee._move_record(ply=ply, color=color, uci=uci, result=result))
    assert result["next_turn_pawn_tries"] == len(legal)
    payload = referee._state_payload(
        game,
        game_code="TEST",
        viewer_color=referee._color_name(game.turn),
        state="active",
        move_number=len(records) + 1,
        move_records=records,
    )
    view = BeliefState.from_api_state(payload)
    board = chess.Board(view.visible_fen)
    assert not board.occupied_co[not view.color]
    for uci in view.legal_actions:
        if uci in legal or uci[0] == uci[2] or board.piece_type_at(chess.parse_square(uci[:2])) != chess.PAWN:
            continue
        memory = _memory(view)
        assert not memory.excluded_pawns & legal
        assert memory.forced_pawns <= legal
        result = referee._attempt_move(game, uci)
        assert not result["move_done"]
        view = after_attempt(view, uci, result)
    assert _memory(view).forced_pawns == legal
    selected = search(view, config=MCTSConfig(max_iterations=48)).actions[0]
    assert selected in legal
    assert referee._attempt_move(game, selected)["move_done"]


def test_sustained_check_prefers_a_proven_escape_even_with_intervening_rejections():
    check = _reply(special_announcement="CHECK_RANK")
    cycle = (check, _ours("a2a3", move_done=False), _ours("a2a1"), check, _ours("a1a2"))
    view = _view("8/8/8/8/3N4/8/K7/8", ("a2a1", "a2a3", "d4c2"), *cycle, *cycle, *cycle, check)
    assert _memory(view).evasions == {"a2a1": 3}
    assert _scores(view)["a2a1"].decision_adjustment > 0
    assert search(view, config=MCTSConfig(max_iterations=48)).actions[0] == "a2a1"
    for repeats in (1, 2):
        brief = replace(view, referee_log=(*cycle * repeats, check))
        assert _scores(brief)["a2a1"].decision_adjustment == 0
    for changed in (
        _reply(checks=["CHECK_FILE"]),
        _reply(checks=["CHECK_RANK"], capture_square="a3"),
        _reply(checks=["CHECK_RANK"], next_turn_pawn_tries=1),
        _reply(),
    ):
        assert not _memory(replace(view, referee_log=(*cycle, *cycle, *cycle, changed))).evasions
    failed = after_attempt(view, "a2a1", {"move_done": False})
    assert "a2a1" not in search(failed, config=MCTSConfig(max_iterations=16)).actions
