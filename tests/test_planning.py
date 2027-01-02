from dataclasses import replace

import chess
import pytest

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evaluation import ActionScore, ranked_action_scores
from darkboard_mcts.mcts import MCTSConfig, search
from darkboard_mcts.planning import apply_priority_plan
from darkboard_mcts.search import after_attempt


def _position(fen, *actions, **event):
    return BeliefState(
        color=chess.WHITE,
        visible_fen=fen + " w - - 0 1",
        legal_actions=actions,
        ply=17,
        referee_log=({"color": "black", "move_done": True, **event},) if event else (),
    )


def _scores(belief):
    return {uci: ActionScore(uci, -i) for i, uci in enumerate(belief.legal_actions)}


def _plan(belief, scores=None, **kwargs):
    return apply_priority_plan(belief, belief.legal_actions, _scores(belief) if scores is None else scores, **kwargs)


def test_check_allows_interposition_on_either_ray_and_retains_retries():
    belief = _position(
        "8/8/R7/8/3K4/8/7R/8", "a6b6", "a6d6", "h2d2", "d4c4", special_announcement="CHECK_FILE"
    )
    assert _plan(belief) == ("a6d6", "h2d2", "d4c4", "a6b6")

    # A friendly pawn on d5 rules out a checker beyond d5.
    blocked = replace(belief, visible_fen="8/8/R7/3P4/3K4/8/7R/8 w - - 0 1")
    assert _plan(blocked) == ("h2d2", "d4c4", "a6b6", "a6d6")


@pytest.mark.parametrize(
    "event", [{"special_announcement": "CHECK_DOUBLE"}, {"checks": ["CHECK_FILE", "CHECK_KNIGHT"]}]
)
def test_double_check_prioritizes_only_king_steps(event):
    belief = _position("8/8/8/8/8/R7/8/4K2R", "a3e3", "a3f3", "e1g1", "e1d1", **event)
    assert _plan(belief) == ("e1d1", "a3e3", "a3f3", "e1g1")


def test_knight_check_can_be_met_by_capture():
    belief = _position("8/8/8/8/8/R7/8/4K3", "a3e3", "a3f3", "e1f1", special_announcement="CHECK_KNIGHT")
    assert _plan(belief) == ("a3f3", "e1f1", "a3e3")


def test_en_passant_can_remove_a_checking_pawn_on_another_square():
    belief = _position("8/8/8/5P2/3K4/8/8/8", "f5g6", "f5e6", special_announcement="CHECK_LONG_DIAGONAL")
    assert _plan(belief) == ("f5e6", "f5g6")


def test_recapture_on_a1_uses_only_the_current_opponent_move():
    belief = _position("8/8/8/8/8/8/R7/7K", "a2a3", "a2a1", capture_square="a1")
    assert _plan(belief) == ("a2a1", "a2a3")
    quiet = replace(belief, referee_log=(*belief.referee_log, {"color": "white"}, {"color": "black"}))
    assert _plan(quiet) == belief.legal_actions


def test_pawn_try_is_a_diagonal_attempt_even_without_visible_targets():
    belief = _position("8/8/8/8/4P3/8/8/4K3", "e4e5", "e4d5", next_turn_pawn_tries=1)
    assert _plan(belief) == ("e4d5", "e4e5")
    scores = _scores(belief)
    scores["e4d5"] = ActionScore("e4d5", -200)
    assert _plan(belief, scores) == belief.legal_actions


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_wild16_count_reaches_beyond_the_shortlist_on_either_side(color):
    board = chess.Board("8/8/8/4P3/8/8/1P6/R5K1 w - - 0 1")
    actions = ("a1a3", "e5d6", "e5f6", "b2c3")
    if not color:
        board = board.mirror()
        actions = ("a8a6", "e4d3", "e4f3", "b7c6")
    squares = chess.SQUARES if color else chess.SQUARES_180
    pieces = {chess.D6: 0.25, chess.B8: 0.75}
    pawns = {chess.F6: 0.375, chess.C3: 0.375, chess.D7: 0.25}
    view = BeliefState(
        color, board.fen(), actions, ply=31,
        referee_log=({"actor": "opponent", "next_turn_pawn_tries": 1},),
        opponent_king=tuple(float(sq == chess.H8) for sq in squares),
        opponent_pieces=tuple(pieces.get(sq, 0.0) for sq in squares),
        opponent_pawns=tuple(pawns.get(sq, 0.0) for sq in squares),
    )
    result = search(view, config=MCTSConfig(max_iterations=32))
    quiet, capture = (result.root.children[uci] for uci in actions[:2])
    assert quiet.visits > capture.visits and quiet.value > capture.value + 25
    assert result.actions[0] == actions[1]
    assert set(result.actions) == set(actions)


@pytest.mark.parametrize(
    ("ruleset", "hint"), [("wild16", {"next_turn_pawn_tries": 1}), ("cincinnati", {"next_turn_has_pawn_capture": True})]
)
def test_pawn_hint_survives_a_refusal_when_every_route_has_a_negative_estimate(ruleset, hint):
    view = replace(_position("8/8/8/4P3/8/8/8/R5K1", "a1a3", "e5d6", "e5f6", **hint), ruleset=ruleset)
    scores = _scores(view)
    # Both tries have negative estimates. The existing 90 cp refusal cost
    # favors the second route even though its expected capture is smaller.
    scores["a1a3"] = ActionScore("a1a3", 500)
    scores["e5d6"] = ActionScore(
        "e5d6", 10, capture_probability=1, capture_value=36, legal_probability=0.1, legality_penalty=81,
    )
    scores["e5f6"] = ActionScore(
        "e5f6", 0, capture_probability=1, capture_value=30, legal_probability=0.3, legality_penalty=63,
    )
    assert _plan(view, scores) == ("e5f6", "a1a3", "e5d6")
    retry = after_attempt(view, "e5f6", {"move_done": False})
    assert _plan(retry, scores) == ("e5d6", "a1a3")
    zero = replace(
        view, referee_log=({"actor": "opponent", "next_turn_pawn_tries": 0, "next_turn_has_pawn_capture": False},)
    )
    assert _plan(zero, scores) == view.legal_actions


def test_wild16_skips_routes_ruled_out_by_the_count_or_a_refused_promotion():
    view = _position(
        "8/1P6/8/8/8/8/2P1P3/R6K", "a1a3", "c2d3", "e2d3", "b7a8q", "b7a8n", "e2f3", next_turn_pawn_tries=1
    )
    scores = {uci: ActionScore(uci, 0, capture_value=300, capture_probability=1) for uci in view.legal_actions}
    scores["a1a3"] = ActionScore("a1a3", 500)
    scores["e2f3"] = ActionScore("e2f3", -200, capture_value=100, capture_probability=1)
    # Two unpinned pawns could capture on d3. The single try cannot be there.
    assert _plan(view, scores)[0] == "b7a8q"
    retry = after_attempt(view, "b7a8q", {"move_done": False})
    assert _plan(retry, scores)[0] == "e2f3"
    two = replace(view, referee_log=({"actor": "opponent", "next_turn_pawn_tries": 2},))
    assert _plan(after_attempt(two, "b7a8q", {"move_done": False}), scores)[0] == "c2d3"
    scores["e2f3"] = replace(scores["e2f3"], legal_probability=0)
    assert _plan(retry, scores) == retry.legal_actions
    del scores["e2f3"]
    assert _plan(retry, scores) == retry.legal_actions


def test_cincinnati_hint_orders_scored_captures_beyond_the_shortlist_and_keeps_ties_stable():
    view = replace(
        _position("8/8/8/4P3/8/8/8/R5K1", "a1a3", "e5d6", "e5f6", next_turn_has_pawn_capture=True),
        ruleset="cincinnati",
    )
    scores = _scores(view)
    scores["a1a3"] = ActionScore("a1a3", 500)
    # Both tries face a reply. For f6 the 144 cp already includes the 40%
    # acceptance chance. Expected loss is 40 cp and expected refusal cost is 54.
    scores["e5f6"] = ActionScore(
        "e5f6", -200, capture_value=144, legal_probability=0.4, legality_penalty=54,
        exposed_piece_capture_probability=1.0, capture_probability=1.0,
    )
    scores["e5d6"] = replace(scores["e5f6"], uci="e5d6", capture_value=40)
    assert _plan(view, scores) == ("e5f6", "a1a3", "e5d6")
    costly = {**scores, "e5f6": replace(scores["e5f6"], capture_value=40)}
    assert _plan(view, costly) == ("e5d6", "a1a3", "e5f6")
    partial = {u: scores[u] for u in ("a1a3", "e5d6")}
    assert _plan(view, partial)[0] == "e5d6"
    for probability in ("legal_probability", "capture_probability"):
        impossible = replace(partial["e5d6"], **{probability: 0})
        assert _plan(view, {**partial, "e5d6": impossible}) == view.legal_actions
    for ruleset in ("berkeley", "wild16"):
        assert _plan(replace(view, ruleset=ruleset), scores) == view.legal_actions
    for message in ({}, {"next_turn_has_pawn_capture": False}):
        quiet = replace(view, referee_log=({"actor": "opponent", **message},))
        assert _plan(quiet, scores) == view.legal_actions


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_cincinnati_search_can_capture_while_promoting_on_either_side(color):
    board = chess.Board("8/5P2/8/8/8/8/7K/R7 w - - 0 1")
    actions = ("f7f8q", "f7e8q", "f7g8q", "a1a3")
    if not color:
        board = board.mirror()
        actions = ("f2f1q", "f2e1q", "f2g1q", "a8a6")
    squares = chess.SQUARES if color else chess.SQUARES_180
    pieces = {chess.E8: 0.65, chess.G8: 0.35}
    view = BeliefState(
        color, board.fen(), actions, ruleset="cincinnati", ply=35,
        referee_log=({"actor": "opponent", "next_turn_has_pawn_capture": True},),
        opponent_king=tuple(float(sq == chess.D6) for sq in squares),
        opponent_pieces=tuple(pieces.get(sq, 0.0) for sq in squares),
    )
    result = search(view, config=MCTSConfig(max_iterations=32))
    assert result.root.children[actions[0]].visits > result.root.children[actions[1]].visits
    assert result.actions[0] == actions[1]
    assert set(result.actions) == set(actions)


def test_promotion_priority_compares_reply_cost_and_respects_a_refused_route():
    view = replace(
        _position("8/5P2/8/8/8/8/7K/8", "f7f8q", "f7e8q", "f7e8r", next_turn_has_pawn_capture=True),
        ruleset="cincinnati",
    )
    scores = _scores(view)
    scores["f7f8q"] = ActionScore("f7f8q", 800, exposed_piece_capture_probability=0.5)
    scores["f7e8q"] = ActionScore(
        "f7e8q", 100, capture_value=216, legal_probability=0.6, legality_penalty=36,
        exposed_piece_capture_probability=1.0, capture_probability=1.0,
    )
    scores["f7e8r"] = replace(scores["f7e8q"], uci="f7e8r")
    assert _plan(view, scores) == view.legal_actions
    for uci in ("f7e8q", "f7e8r"):
        scores[uci] = replace(scores[uci], exposed_piece_capture_probability=0.0)
    assert _plan(view, scores)[0] == "f7e8q"
    retry = after_attempt(view, "f7e8q", {"move_done": False})
    assert _plan(retry, scores) == ("f7f8q", "f7e8r")


@pytest.mark.parametrize(
    ("ruleset", "hint"), [("cincinnati", {"next_turn_has_pawn_capture": True}), ("wild16", {"next_turn_pawn_tries": 1})]
)
def test_pawn_hint_preserves_check_evasions_and_other_tactical_priorities(ruleset, hint):
    view = replace(_position("8/8/8/4P3/8/8/8/R5K1", "a1a3", "g1f1", "e5d6", **hint), ruleset=ruleset)
    scores = _scores(view)
    scores["e5d6"] = ActionScore("e5d6", -200, capture_value=250, capture_probability=1.0)
    assert _plan(view, scores)[0] == "e5d6"
    for change in ({"capture_probability": 0.8}, {"check_probability": 0.8}):
        forcing = {**scores, "a1a3": replace(scores["a1a3"], **change)}
        assert _plan(view, forcing) == view.legal_actions
    message = view.referee_log[0]
    checked = replace(view, referee_log=({**message, "checks": ["CHECK_KNIGHT"]},))
    assert _plan(checked, scores)[0] == "g1f1"
    recapture = replace(view, referee_log=({**message, "capture_square": "a3"},))
    scores["a1a3"] = replace(scores["a1a3"], capture_probability=0.25)
    assert _plan(recapture, scores) == view.legal_actions


def test_promotion_precedes_formation_goals_and_keeps_search_preference():
    belief = _position("8/1P6/8/8/8/8/P5K1/R1B4R", "c1d2", "b7b8n", "b7b8q")
    assert _plan(belief) == ("b7b8n", "c1d2", "b7b8q")


def test_two_steps_can_connect_rooks_but_never_invent_a_root_action():
    # Neither first move connects the rooks. Only after moving both knights
    # can they protect one another. The second knight isn't a root candidate.
    belief = _position("8/8/8/8/8/8/P5K1/R1N2N1R", "a2a3", "c1d3")
    assert _plan(belief) == ("c1d3", "a2a3")
    # Connecting through a probable opponent on e1 would be speculative.
    blocked = replace(belief, opponent_pieces=tuple(float(sq == chess.E1) for sq in chess.SQUARES))
    assert _plan(blocked) == belief.legal_actions


def test_gasparro_appendix_b_move_27_forms_a_rook_queen_battery():
    # White has no information about the hidden rook on f2. With the
    # published shortlist the planner still chooses Qf2 over MCTS's Be2.
    belief = _position("8/8/8/8/P2P4/RP1BP1PP/2PQ4/1NBNKR2", "d3e2", "c2c3", "d2f2")
    assert _plan(belief) == ("d2f2", "d3e2", "c2c3")


def test_supported_advance_is_symmetric_and_stable_on_ties():
    white = _position("8/8/8/8/2PP4/8/8/4K3", "e1e2", "d4d5", "c4c5")
    assert _plan(white) == ("d4d5", "e1e2", "c4c5")
    black = replace(
        white,
        color=chess.BLACK,
        visible_fen=chess.Board(white.visible_fen).mirror().fen(),
        legal_actions=("e8e7", "d5d4", "c5c4"),
    )
    assert _plan(black) == ("d5d4", "e8e7", "c5c4")


def test_formation_never_overrides_forcing_or_significantly_better_search_choices():
    belief = _position("8/8/8/8/8/8/P5K1/R1B4R", "a2a3", "c1d2")
    assert _plan(belief)[0] == "c1d2"
    first, second = belief.legal_actions
    for adjustment in ({"score": 100}, {"capture_probability": 0.75}, {"check_probability": 0.8}):
        scores = _scores(belief)
        scores[first] = replace(scores[first], **adjustment)
        assert _plan(belief, scores) == belief.legal_actions
    assert _plan(belief, {first: ActionScore(first, 0)}) == belief.legal_actions
    scores = _scores(belief)
    scores[second] = replace(scores[second], legal_probability=0.2)
    assert _plan(belief, scores) == belief.legal_actions


def test_pawnless_positions_and_opening_keep_search_order():
    belief = _position("8/8/8/8/8/8/6K1/R1B4R", "g2g3", "c1d2")
    assert _plan(belief) == belief.legal_actions
    with_pawn = replace(belief, opponent_pawns=tuple(float(sq == chess.A6) for sq in chess.SQUARES))
    assert _plan(with_pawn)[0] == "c1d2"
    assert _plan(replace(with_pawn, ply=1)) == belief.legal_actions


def test_timeout_discards_partial_plans(monkeypatch):
    belief = _position("8/8/8/8/8/8/P5K1/R1B4R", "a2a3", "c1d2")
    assert _plan(belief)[0] == "c1d2"
    ticks = iter([0.0, 0.25, 0.75])
    monkeypatch.setattr("darkboard_mcts.planning.time.monotonic", lambda: next(ticks, 1.0))
    assert _plan(belief, deadline=0.5) == belief.legal_actions
    assert _plan(belief, deadline=0.5) == belief.legal_actions


def test_bad_input_keeps_the_original_order():
    belief = _position("8/8/8/8/8/8/P5K1/R1B4R", "a2a3", "bad")
    assert _plan(belief) == belief.legal_actions
    assert _plan(replace(belief, visible_fen="bad fen")) == belief.legal_actions


def test_berkeley_probe_uses_one_scored_diagonal_of_the_planned_pawn():
    view = replace(
        _position("8/1P3P2/8/8/8/8/8/7K", "b7b8q", "f7e8q", "b7a8n", "b7c8q", "b7a8q"),
        ruleset="berkeley",
    )
    # Both diagonals have the same control. Preserve the search order on ties.
    scores = _scores(view)
    scores["b7b8q"] = ActionScore("b7b8q", 500)
    assert _plan(view, scores) == ("b7c8q", "b7b8q", "f7e8q", "b7a8n", "b7a8q")
    retry = after_attempt(view, "b7c8q", {"move_done": False})
    assert _plan(retry, scores) == retry.legal_actions

    scores["b7c8q"] = replace(scores["b7c8q"], legal_probability=0)
    assert _plan(view, scores)[0] == "b7a8q"
    del scores["b7a8q"]
    assert _plan(view, scores) == view.legal_actions


def test_berkeley_probe_skips_recent_refusals_and_preserves_other_priorities():
    view = replace(
        _position("8/1P6/8/8/8/8/8/7K", "b7b8q", "b7c8q", "b7a8q"),
        ruleset="berkeley",
        referee_log=(
            {"actor": "self", "move_uci": "b7c8r", "move_done": False},
            {"actor": "self", "move_uci": "g1h1"},
            {"actor": "opponent"},
        ),
    )
    assert _plan(view)[0] == "b7a8q"
    for ruleset in ("wild16", "cincinnati"):
        assert _plan(replace(view, ruleset=ruleset)) == view.legal_actions
    for first in ("b7b8n", "b7c8q"):
        actions = (first, "b7a8q")
        assert _plan(replace(view, legal_actions=actions)) == actions
    checked = replace(
        view,
        legal_actions=(*view.legal_actions, "h1g1"),
        referee_log=({"actor": "opponent", "checks": ["CHECK_FILE"]},),
    )
    assert _plan(checked) == ("h1g1", *view.legal_actions)


def test_berkeley_probe_distinguishes_two_squares_with_more_than_one_expected_attacker():
    pieces = {chess.A5: 0.5, chess.C6: 1, chess.B6: 1, chess.E8: 1, chess.D7: 1, chess.A8: 0.25, chess.C8: 0.25}
    view = replace(
        _position("8/1P6/8/8/8/8/8/7K", "b7b8q", "b7c8q", "b7a8q"),
        ruleset="berkeley",
        opponent_pieces=tuple(pieces.get(sq, 0) for sq in chess.SQUARES),
    )
    # The projected controls are 19/14 on a8 and 47/28 on c8. Both would
    # be 1 if clipped to a probability, which would preserve c8 first.
    assert _plan(view) == ("b7a8q", "b7b8q", "b7c8q")


def _refused_king_step():
    return replace(
        _position("8/8/8/8/R7/8/1K6/8", "a4d4", "b2c2", "a4e4"),
        ruleset="berkeley",
        referee_log=(
            {"actor": "self", "move_uci": "c3d4", "move_done": False},
            {"actor": "self", "move_uci": "c3b2"},
            {"actor": "opponent"},
        ),
    )


def test_berkeley_rook_uses_a_close_alternative_after_a_refused_king_step():
    view = _refused_king_step()
    # Preserve the piece selected by search, even with a higher-ranked king
    # move available, and keep the original destination for a possible retry.
    assert _plan(view) == ("a4e4", "a4d4", "b2c2")
    retry = after_attempt(view, "a4e4", {"move_done": False})
    assert _plan(retry) == ("a4d4", "b2c2")
    for ruleset in ("wild16", "cincinnati"):
        assert _plan(replace(view, ruleset=ruleset)) == view.legal_actions


def test_berkeley_black_queen_avoids_both_recently_refused_steps():
    view = BeliefState(
        chess.BLACK,
        "8/1k6/8/q7/8/8/8/8 b - - 0 1",
        ("a5d5", "a5c5", "a5e5"),
        ruleset="berkeley",
        ply=32,
        referee_turns=(
            {
                "black": [
                    {"move_uci": "c6d5", "move_done": False},
                    {"move_uci": "c6c5", "move_done": False},
                    {"move_uci": "c6b7"},
                ]
            },
            {"white": [{"move_done": True}]},
        ),
    )
    assert _plan(view) == ("a5e5", "a5d5", "a5c5")
    assert _plan(replace(view, legal_actions=view.legal_actions[:2])) == view.legal_actions[:2]


def test_berkeley_major_requires_recent_own_evidence_and_a_scored_near_tie():
    view = _refused_king_step()
    refused, moved, reply = view.referee_log
    shuttle = ({"actor": "self", "move_uci": "b2b3"}, reply, {"actor": "self", "move_uci": "b3b2"}, reply)
    for history in (
        ({**refused, "actor": "opponent"}, moved, reply),
        (refused, moved, {**reply, "capture_square": "g6"}),
        (refused, moved, reply, *shuttle, *shuttle),
    ):
        assert _plan(replace(view, referee_log=history)) == view.legal_actions
    scores = _scores(view)
    scores["a4e4"] = ActionScore("a4e4", -25)
    assert _plan(view, scores)[0] == "a4e4"
    for change in ({"score": -26}, {"legal_probability": 0.49}):
        assert _plan(view, {**scores, "a4e4": replace(scores["a4e4"], **change)}) == view.legal_actions
    del scores["a4e4"]
    assert _plan(view, scores) == view.legal_actions


def test_berkeley_major_keeps_tactical_priority_and_stops_on_timeout(monkeypatch):
    view = _refused_king_step()
    for change in ({"capture_probability": 0.5}, {"check_probability": 0.5}):
        scores = _scores(view)
        scores["a4d4"] = replace(scores["a4d4"], **change)
        assert _plan(view, scores) == view.legal_actions
    checked = replace(view, referee_log=(*view.referee_log[:-1], {"actor": "opponent", "checks": ["CHECK_FILE"]}))
    assert _plan(checked)[0] == "b2c2"
    ticks = iter((0.0, 1.0))
    monkeypatch.setattr("darkboard_mcts.planning.time.monotonic", lambda: next(ticks, 1.0))
    assert _plan(view, deadline=0.5) == view.legal_actions


def test_berkeley_major_keeps_friendly_support_when_changing_destination():
    view = replace(
        _refused_king_step(),
        visible_fen="8/8/8/8/R7/4B3/1K6/8 w - - 0 1",
        legal_actions=("a4d4", "a4e4", "a4f4"),
    )
    # The bishop defends d4 and f4. The closer-scoring e4 would leave the
    # rook loose. If f4 is unavailable, keep the original plan.
    assert _plan(view) == ("a4f4", "a4d4", "a4e4")
    assert _plan(replace(view, legal_actions=view.legal_actions[:2])) == view.legal_actions[:2]


def test_berkeley_search_uses_a_refusal_without_assuming_the_threat_persists():
    projected = _refused_king_step()
    view = BeliefState.from_api_state(
        {
            "your_color": "white",
            "your_fen": projected.visible_fen,
            "rule_variant": "berkeley",
            "material_summary": {"black": {"pieces_remaining": 2}},
            "ply": 15,
            "allowed_moves": ["a4d4", "a4e4"],
            "referee_log": list(projected.referee_log),
        }
    )
    result = search(view, config=MCTSConfig(max_iterations=32))
    refused, other = (result.root.children[uci] for uci in view.legal_actions)
    assert (refused.visits, refused.value) > (other.visits, other.value)
    assert result.actions == ("a4e4", "a4d4")

    # Two silent replies fit the same view. Only the first leaves the
    # knight attacking d4. Neither hidden board is supplied to search.
    for reply, threatened in (("h8g8", True), ("f5e7", False)):
        board = chess.Board("7k/8/8/5n2/R7/2K5/8/8 w - - 0 1")
        assert not board.is_legal(chess.Move.from_uci("c3d4"))
        board.push_uci("c3b2")
        board.push_uci(reply)
        assert not board.is_check()
        assert board.is_attacked_by(chess.BLACK, chess.D4) == threatened
        assert not board.is_attacked_by(chess.BLACK, chess.E4)


def _sparse_wild16(color=chess.WHITE):
    board = chess.Board("8/8/1QK5/8/8/8/8/4R3 w - - 0 1")
    actions = ("b6c7", "b6b7", "e1e8", "e1a1")
    if color == chess.BLACK:
        board = board.mirror()
        actions = ("b3c2", "b3b2", "e8e1", "e8a8")
    squares = chess.SQUARES if color else chess.SQUARES_180
    return BeliefState(
        color,
        board.fen(),
        actions,
        ply=41,
        material_summary={"black" if color else "white": {"pieces_remaining": 2, "pawns_captured": 7}},
        opponent_king=tuple(0.5 if sq in (chess.A8, chess.C8) else 0.0 for sq in squares),
        opponent_pawns=tuple(float(sq == chess.H7) for sq in squares),
    )


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_wild16_search_checks_all_estimated_king_squares_before_choosing_a_finish(color):
    view = _sparse_wild16(color)
    _, queen, rook, _ = view.legal_actions
    result = search(view, config=MCTSConfig(max_iterations=32))
    assert not result.used_endgame and not result.used_fallback
    assert result.root.children[queen].visits > result.root.children[rook].visits
    assert result.actions[0] == rook
    assert set(result.actions) == set(view.legal_actions)

    # Only the referee knows which king square is occupied. The last pawn
    # has moves in both positions, but cannot answer this check.
    for king in (chess.A8, chess.C8):
        board = chess.Board(view.visible_fen)
        square = king if color else chess.square_mirror(king)
        board.set_piece_at(square, chess.Piece(chess.KING, not color))
        board.set_piece_at(chess.H7 if color else chess.H2, chess.Piece(chess.PAWN, not color))
        assert board.is_valid()
        board.push_uci(rook)
        assert board.is_checkmate()


def test_wild16_mating_net_needs_a_likely_scored_check_and_preserves_retries():
    view = _sparse_wild16()
    first, _, rook, _ = view.legal_actions
    scores = _scores(view)
    scores[first] = replace(scores[first], check_probability=0.5)
    scores[rook] = ActionScore(rook, -100, legal_probability=0.5, check_probability=0.5)
    assert _plan(view, scores)[0] == rook
    retry = after_attempt(view, rook, {"move_done": False})
    assert _plan(retry, scores) == retry.legal_actions
    for change in ({"legal_probability": 0.49}, {"check_probability": 0.49}):
        assert _plan(view, {**scores, rook: replace(scores[rook], **change)})[0] == first
    del scores[rook]
    assert _plan(view, scores)[0] == first


def test_wild16_mating_net_defers_to_announcements_and_other_endings(monkeypatch):
    view = _sparse_wild16()
    scores = _scores(view)
    rook = view.legal_actions[2]
    scores[rook] = replace(scores[rook], check_probability=1)
    assert _plan(view, scores)[0] == rook
    for rule in ("berkeley", "cincinnati"):
        assert _plan(replace(view, ruleset=rule), scores) == view.legal_actions
    for side in (
        {},
        {"pieces_remaining": 2},
        {"pieces_remaining": 2, "pawns_captured": 8},
        {"pieces_remaining": 3, "pawns_captured": 7},
    ):
        assert _plan(replace(view, material_summary={"black": side}), scores) == view.legal_actions
    for event in ({"capture_square": "h1"}, {"next_turn_pawn_tries": 1}):
        assert _plan(replace(view, referee_log=({"actor": "opponent", **event},)), scores) == view.legal_actions
    ticks = iter((0.0, 1.0))
    monkeypatch.setattr("darkboard_mcts.planning.time.monotonic", lambda: next(ticks, 1.0))
    assert _plan(view, scores, deadline=0.5) == view.legal_actions


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_wild16_defers_when_the_remaining_pawn_may_have_promoted(color):
    view = _sparse_wild16(color)
    rook = view.legal_actions[2]
    scores = _scores(view)
    scores[rook] = replace(scores[rook], check_probability=1)
    assert _plan(view, scores)[0] == rook
    squares = chess.SQUARES if color else chess.SQUARES_180
    # The capture count does not distinguish a pawn on its seventh rank
    # from a promoted piece. Do not force the rook check on this evidence.
    for mass in (0.5, 1.0):
        pawns = {chess.A2: mass, chess.H7: 1 - mass}
        uncertain = replace(view, opponent_pawns=tuple(pawns.get(sq, 0.0) for sq in squares))
        assert _plan(uncertain, scores) == view.legal_actions
    assert _plan(replace(view, opponent_pawns=(0.0,) * 64), scores) == view.legal_actions


def _contact_view(color=chess.WHITE, *, queen=False):
    if queen:
        position, actions = "8/8/1QK5/8/8/8/8/8", ("b6a6", "b6b7", "b6b8")
    else:
        position, actions = "8/2R5/2N5/8/8/8/6K1/8", ("c7c8", "c7a7", "c7d7")
    board = chess.Board(position + " w - - 0 1")
    if not color:
        board = board.mirror()
        actions = ("b3a3", "b3b2", "b3b1") if queen else ("c2c1", "c2a2", "c2d2")
    squares = chess.SQUARES if color else chess.SQUARES_180
    return BeliefState(
        color, board.fen(), actions, ruleset="cincinnati", ply=34,
        material_summary={"black" if color else "white": {"pieces_remaining": 2, "pawns_captured": 7}},
        opponent_king=tuple(float(sq == chess.A8) for sq in squares),
        opponent_pawns=tuple(float(sq == chess.H6) for sq in squares),
    )


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
@pytest.mark.parametrize("queen", [False, True])
def test_cincinnati_prefers_supported_contact_to_a_check_with_an_escape(color, queen):
    view = _contact_view(color, queen=queen)
    lead, contact, retry = view.legal_actions
    scores = {k: ActionScore(k, -10 * i, check_probability=1) for i, k in enumerate(view.legal_actions)}
    assert _plan(view, scores) == (contact, lead, retry)

    # Independent legal-board example. Only the grader sees the two hidden men.
    board = chess.Board(view.visible_fen)
    board.set_piece_at(chess.A8 if color else chess.A1, chess.Piece(chess.KING, not color))
    board.set_piece_at(chess.H6 if color else chess.H3, chess.Piece(chess.PAWN, not color))
    assert board.is_valid()
    board.push_uci(lead)
    assert board.is_check() and not board.is_checkmate()
    board.pop()
    board.push_uci(contact)
    assert board.is_checkmate()


def test_cincinnati_king_support_can_reach_beyond_the_shortlist():
    view = _contact_view(queen=True)
    lead, contact, retry = view.legal_actions
    result = search(view, config=MCTSConfig(max_iterations=128, time_budget_seconds=2))
    first, second = (result.root.children[k] for k in (lead, contact))
    assert first.visits > second.visits and first.value > second.value + 25
    assert result.actions == (contact, lead, retry)


def test_cincinnati_contact_keeps_an_existing_net_and_does_not_switch_pieces():
    view = _contact_view(queen=True)
    lead, contact, retry = view.legal_actions
    scores = {k: ActionScore(k, -i, check_probability=1) for i, k in enumerate(view.legal_actions)}
    assert _plan(replace(view, legal_actions=(contact, lead, retry)), scores)[0] == contact
    other = replace(view, visible_fen="8/8/1QK5/8/8/8/8/7R w - - 0 1", legal_actions=("h1h8", contact, retry))
    scores["h1h8"] = ActionScore("h1h8", 0, check_probability=1)
    assert _plan(other, scores) == other.legal_actions


def test_cincinnati_contact_respects_uncertainty_and_tactical_priorities():
    view = _contact_view()
    lead, contact, retry = view.legal_actions
    scores = {k: ActionScore(k, -10 * i, check_probability=1) for i, k in enumerate(view.legal_actions)}
    assert _plan(view, scores)[0] == contact
    for uci, changes in (
        (lead, {"check_probability": 0.49}),
        (lead, {"capture_probability": 0.5}),
        (contact, {"legal_probability": 0.49}),
        (contact, {"check_probability": 0.49}),
        (contact, {"score": -26}),
    ):
        assert _plan(view, {**scores, uci: replace(scores[uci], **changes)}) == view.legal_actions
    assert _plan(view, {lead: scores[lead], retry: scores[retry]}) == view.legal_actions
    uncertain = tuple(0.5 if sq in (chess.A8, chess.E8) else 0.0 for sq in chess.SQUARES)
    assert _plan(replace(view, opponent_king=uncertain), scores) == view.legal_actions
    for event in ({"next_turn_has_pawn_capture": True}, {"capture_square": "c8"}):
        before = replace(view, referee_log=({"actor": "opponent", "move_done": True, **event},))
        assert _plan(before, scores) == view.legal_actions
    for ruleset in ("berkeley", "wild16"):
        other = replace(view, ruleset=ruleset, material_summary={})
        assert _plan(other, scores) == view.legal_actions
    assert _plan(view, scores, deadline=0.0) == view.legal_actions


def test_cincinnati_does_not_offer_a_contact_check_the_king_can_take():
    view = replace(_contact_view(queen=True), visible_fen="8/8/1Q6/8/3K4/8/8/8 w - - 0 1")
    scores = {k: ActionScore(k, -i, check_probability=1) for i, k in enumerate(view.legal_actions)}
    assert _plan(view, scores) == view.legal_actions


def _ladder_view(color=chess.WHITE, on_file=False, piece=chess.ROOK):
    def square(name):
        sq = chess.parse_square(name)
        if on_file:
            sq = chess.square(chess.square_rank(sq), chess.square_file(sq))
        return sq if color else 63 - sq

    def uci(move):
        return chess.Move(square(move[:2]), square(move[2:])).uci()

    # Rf5+ (or Qf5+) Ke7 Rc7+ Kd8. A king on g8 could take the
    # checker on f8. Mirror the position onto all four edges.
    board = chess.Board(None)
    board.turn = color
    for name, kind in (("b6", chess.KING), ("c7", chess.ROOK), ("f5", piece)):
        board.set_piece_at(square(name), chess.Piece(kind, color))
    history = (
        {"actor": "self", "move_uci": uci("e5f5"), "special_announcement": "CHECK_RANK" if on_file else "CHECK_FILE"},
        {"actor": "opponent"},
        {"actor": "self", "move_uci": uci("c6c7"), "special_announcement": "CHECK_FILE" if on_file else "CHECK_RANK"},
        {"actor": "opponent"},
    )
    kings = {square("d8"): 0.6, square("g8"): 0.4}
    view = BeliefState(
        color, board.fen(), tuple(map(uci, ("c7c8", "f5f8", "f5f6"))), ruleset="berkeley", ply=31,
        referee_log=history, opponent_king=tuple(kings.get(sq, 0.0) for sq in chess.SQUARES),
        opponent_pieces=tuple(float(sq == square("h6")) for sq in chess.SQUARES),
    )
    scores = {
        k: ActionScore(k, -100 * i, check_probability=0.8, legal_probability=0.9)
        for i, k in enumerate(view.legal_actions)
    }
    board.set_piece_at(square("d8"), chess.Piece(chess.KING, not color))
    board.set_piece_at(square("h6"), chess.Piece(chess.KNIGHT, not color))
    return view, scores, board


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
@pytest.mark.parametrize("on_file", [False, True])
@pytest.mark.parametrize("piece", [chess.ROOK, chess.QUEEN])
def test_berkeley_ladder_keeps_the_checking_line_and_closes_the_edge(color, on_file, piece):
    view, scores, board = _ladder_view(color, on_file, piece)
    lead, mate, retry = view.legal_actions
    assert _plan(view, scores) == (mate, lead, retry)
    assert board.is_valid()
    board.push_uci(lead)
    assert board.is_check() and not board.is_checkmate()
    board.pop()
    board.push_uci(mate)
    assert board.is_checkmate()


def test_berkeley_ladder_requires_two_recent_checks_and_the_matching_line():
    view, scores, _ = _ladder_view()
    first, reply, second, last = view.referee_log
    for history in (
        (second, last),
        ({**first, "special_announcement": None}, reply, second, last),
        (first, reply, {**second, "special_announcement": "CHECK_FILE"}, last),
        (first, reply, {**second, "move_uci": "c6b6"}, last),
        (first, reply, {**second, "move_uci": "?"}, last),
        (first, reply, second, {**last, "capture_square": "a4"}),
    ):
        assert _plan(replace(view, referee_log=history), scores) == view.legal_actions
    refused = {"actor": "self", "move_done": False, "move_uci": "c6c8"}
    retry = replace(view, referee_log=(first, reply, refused, second, last))
    assert _plan(retry, scores)[0] == "f5f8"


def test_berkeley_ladder_requires_a_visited_check_with_majority_support():
    view, scores, _ = _ladder_view()
    lead, mate, retry = view.legal_actions
    # Only 60% of the king estimate is trapped. At 80% legality
    # the discounted support drops below half.
    for change in ({"legal_probability": 0.8}, {"check_probability": 0.49}):
        assert _plan(view, {**scores, mate: replace(scores[mate], **change)}) == view.legal_actions
    assert _plan(view, {lead: scores[lead], retry: scores[retry]}) == view.legal_actions
    assert _plan(view, scores, deadline=0.0) == view.legal_actions
    for ruleset in ("wild16", "cincinnati"):
        assert _plan(replace(view, ruleset=ruleset), scores) == view.legal_actions


def _queen_recapture_view(color=chess.WHITE, *, pawn_defender=False):
    board = chess.Board("8/8/8/5P2/3P4/8/2P5/1K3Q2 w - - 0 1")
    actions = ("f1f4", "c2b3", "d4e5" if pawn_defender else "f5g6")
    if not color:
        board = board.mirror()
        actions = ("f8f5", "c7b6", "d5e4" if pawn_defender else "f4g3")
    event = {
        "actor": "opponent", "capture_square": actions[0][2:], "captured_piece_announcement": "PAWN",
        "next_turn_pawn_tries": 1,
    }
    view = BeliefState(color, board.fen(), actions, ruleset="wild16", referee_log=(event,), ply=21)
    queen, other, local = actions
    scores = {
        queen: ActionScore(queen, 200, capture_probability=1, capture_value=250, exposed_piece_capture_probability=0.4),
        other: ActionScore(other, 5, capture_probability=1, capture_value=300),
        local: ActionScore(local, -50, capture_probability=1, capture_value=100),
    }
    return view, scores


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
@pytest.mark.parametrize("pawn_defender", [False, True])
def test_wild16_probes_a_possible_defender_before_risking_a_queen(color, pawn_defender):
    view, scores = _queen_recapture_view(color, pawn_defender=pawn_defender)
    queen, other, probe = view.legal_actions
    assert _plan(view, scores) == (probe, queen, other)

    # Only the grader knows that the defender exists. The queen can be
    # taken immediately, while the pawn can take that defender instead.
    board = chess.Board(view.visible_fen)
    target, source = chess.parse_square(queen[2:]), chess.parse_square(probe[2:])
    board.set_piece_at(chess.B8 if color else chess.B1, chess.Piece(chess.KING, not color))
    board.set_piece_at(target, chess.Piece(chess.PAWN, not color))
    board.set_piece_at(source, chess.Piece(chess.PAWN if pawn_defender else chess.KNIGHT, not color))
    assert board.is_valid()
    board.push_uci(queen)
    assert chess.Move(source, target) in board.legal_moves
    board.pop()
    assert board.is_capture(board.parse_uci(probe))


def test_wild16_pawn_can_recapture_on_the_same_square_before_trying_a_defender():
    view, scores = _queen_recapture_view()
    board = chess.Board(view.visible_fen)
    board.set_piece_at(chess.E3, chess.Piece(chess.PAWN, chess.WHITE))
    view = replace(view, visible_fen=board.fen(), legal_actions=(*view.legal_actions, "e3f4"))
    scores["e3f4"] = ActionScore("e3f4", -100, capture_probability=1, capture_value=50)
    assert _plan(view, scores) == ("e3f4", *view.legal_actions[:-1])
    # Even after losing a non-pawn, both recaptures target the same man.
    scores["f1f4"] = replace(scores["f1f4"], exposed_piece_capture_probability=0.1)
    loss = {**view.referee_log[0], "captured_piece_announcement": "PIECE"}
    assert _plan(replace(view, referee_log=(loss,)), scores)[0] == "e3f4"


def test_wild16_keeps_the_queen_recapture_when_the_probe_lacks_support():
    view, scores = _queen_recapture_view()
    queen, other, probe = view.legal_actions
    for change in (
        {"check_probability": 0.5},
        {"capture_value": 360},
        {"exposed_piece_capture_probability": 0},
    ):
        assert _plan(view, {**scores, queen: replace(scores[queen], **change)}) == view.legal_actions
    assert _plan(view, {queen: scores[queen], other: scores[other]}) == view.legal_actions
    assert _plan(view, {**scores, probe: replace(scores[probe], legal_probability=0)}) == view.legal_actions
    for change in ({"next_turn_pawn_tries": 0}, {"captured_piece_announcement": "PIECE"}):
        event = {**view.referee_log[0], **change}
        assert _plan(replace(view, referee_log=(event,)), scores) == view.legal_actions
    for ruleset in ("berkeley", "cincinnati"):
        event = {**view.referee_log[0], "next_turn_has_pawn_capture": True}
        assert _plan(replace(view, ruleset=ruleset, referee_log=(event,)), scores) == view.legal_actions
    retry = after_attempt(view, probe, {"move_done": False, "announcement": "ILLEGAL_MOVE"})
    assert _plan(retry, scores) == (queen, other)
    assert _plan(view, scores, deadline=0.0) == view.legal_actions


def test_wild16_private_retries_can_find_a_knight_covering_the_recapture():
    from darkboard_mcts.api import serialize_belief
    from darkboard_mcts.evidence import restore_belief_snapshot
    from darkboard_mcts.local_benchmark import Wild16Game, _attempt_move, _move_record, _state_payload

    game = Wild16Game()
    snapshot = None
    records = []

    def white_view():
        state = _state_payload(
            game, game_code="test", viewer_color="white", state="active",
            move_number=len(records) + 1, move_records=records,
        )
        return restore_belief_snapshot(BeliefState.from_api_state(state), snapshot)

    # After ...exd4, Qxd4 loses to ...Nxd4. White hears one pawn try
    # and can take the knight instead, without seeing Black's moves.
    for ply, uci in enumerate("d2d4 b8c6 b2b4 e7e5 b4b5 e5d4".split(), 1):
        color = chess.COLOR_NAMES[game.turn]
        if color == "white":
            view = white_view()
        reply = _attempt_move(game, uci)
        assert reply["move_done"]
        records.append(_move_record(ply=ply, color=color, uci=uci, result=reply))
        if color == "white":
            snapshot = serialize_belief(after_attempt(view, uci, reply))
    assert reply["capture_square"] == "d4" and reply["next_turn_pawn_tries"] == 1
    view = white_view()
    assert not chess.Board(view.visible_fen).occupied_co[chess.BLACK]
    for _ in range(len(view.legal_actions)):
        result = search(view, config=MCTSConfig(max_iterations=96, time_budget_seconds=2))
        attempt = result.actions[0]
        reply = _attempt_move(game, attempt)
        if reply["move_done"]:
            assert attempt == "b5c6" and reply["captured_piece_announcement"] == "PIECE"
            assert result.root.children["d1d4"].visits > result.root.children[attempt].visits
            break
        view = after_attempt(view, attempt, reply)
    else:
        pytest.fail("No pawn capture was found")


def _cincinnati_threat(color=chess.WHITE, *, piece=chess.QUEEN):
    board = chess.Board("8/8/8/8/8/3Q4/P7/4K3 w - - 0 1")
    board.set_piece_at(chess.D3, chess.Piece(piece, chess.WHITE))
    actions = ("a2a3", "d3f3", "d3d2", "d3d1")
    if not color:
        board = board.mirror()
        actions = ("a7a6", "d6f6", "d6d7", "d6d8")
    target = chess.E4 if color else chess.E5
    log = (
        {"actor": "self", "next_turn_has_pawn_capture": True},
        {"actor": "opponent", "capture_square": chess.square_name(target), "next_turn_has_pawn_capture": False},
    )
    view = BeliefState(
        color, board.fen(), actions, ruleset="cincinnati", referee_log=log, ply=19,
        opponent_pawns=tuple(0.3 if sq == target else 0.0 for sq in chess.SQUARES),
    )
    # Only the quiet lead is in the formation shortlist.
    scores = _scores(view)
    scores[actions[0]] = ActionScore(actions[0], 100)
    return view, scores


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
@pytest.mark.parametrize("piece", [chess.QUEEN, chess.ROOK])
def test_cincinnati_pawn_threat_moves_the_major_off_both_diagonals(color, piece):
    view, scores = _cincinnati_threat(color, piece=piece)
    lead, attacked, escape, other = view.legal_actions
    assert _plan(view, scores) == (escape, lead, attacked, other)
    retry = after_attempt(view, escape, {"move_done": False, "announcement": "ILLEGAL_MOVE"})
    assert _plan(retry, scores) == (lead, attacked, other)


def test_cincinnati_pawn_threat_requires_fresh_opponent_notice_and_pawn_support():
    view, scores = _cincinnati_threat()
    own, capture = view.referee_log
    for history in (
        (capture,),
        ({"actor": "self", "next_turn_has_pawn_capture": False}, capture),
        (own, {"actor": "opponent"}, {"actor": "self"}, capture),
        (own, {"actor": "opponent", "kind": "status", "message": "No pawn captures"}, capture),
        (own, {**capture, "next_turn_has_pawn_capture": True}),
    ):
        assert _plan(replace(view, referee_log=history), scores) == view.legal_actions
    assert _plan(replace(view, opponent_pawns=(0.0,) * 64), scores) == view.legal_actions
    for ruleset in ("berkeley", "wild16"):
        assert _plan(replace(view, ruleset=ruleset), scores) == view.legal_actions


def test_cincinnati_pawn_threat_respects_tactics_and_requires_a_visited_escape():
    view, scores = _cincinnati_threat()
    lead, attacked, escape, other = view.legal_actions
    scores.pop(other)
    for change in ({"legal_probability": 0.49}, {"exposed_piece_capture_probability": 0.5}):
        assert _plan(view, {**scores, escape: replace(scores[escape], **change)}) == view.legal_actions
    for change in ({"check_probability": 0.5}, {"capture_probability": 0.5}):
        assert _plan(view, {**scores, lead: replace(scores[lead], **change)}) == view.legal_actions
    assert _plan(view, scores, deadline=0.0) == view.legal_actions
    scores.pop(escape)
    assert _plan(view, scores) == view.legal_actions


def test_cincinnati_pawn_threat_after_en_passant_uses_the_passed_square():
    from kriegspiel.game import KriegspielGame
    from kriegspiel.move import KriegspielMove, QuestionAnnouncement

    game = KriegspielGame(ruleset="cincinnati")
    for uci in "d2d4 f7f5 d1d2 f5f4 f2f3 a7a6 e2e4 f4e3".split():
        answer = game.ask_for(KriegspielMove(QuestionAnnouncement.COMMON, chess.Move.from_uci(uci)))
        assert answer.move_done
        if uci == "e2e4":
            assert answer.next_turn_has_pawn_capture is True
    assert answer.capture_at_square == chess.E4 and answer.next_turn_has_pawn_capture is False

    # The victim is on e4. The pawn could now be on e3, attacking d2 and f2.
    view = _position("8/8/8/8/3P4/5P2/PPPQ2PP/RNB1KBNR", "b1c3", "d2e3", "d2f2", "d2d1")
    pushed = {"kind": "move", "move_uci": "e2e4"}
    history = (
        {"white": [pushed], "black": [
            {"kind": "status", "message": "Has pawn capture"},
            {"kind": "move", "message": "Pawn captured at e4"},
        ]},
        {"white": [{"kind": "status", "message": "No pawn captures"}]},
    )
    view = replace(
        view, ruleset="cincinnati", referee_turns=history,
        opponent_pawns=tuple(0.1 if sq in (chess.E3, chess.E4) else 0.0 for sq in chess.SQUARES),
    )
    scores = _scores(view)
    scores["b1c3"] = ActionScore("b1c3", 100)
    assert _plan(view, scores) == ("d2d1", "b1c3", "d2e3", "d2f2")
    # Check both choices on the full board only after choosing from the view.
    for uci, target in (("b1c3", chess.D2), ("d2d1", chess.D1)):
        board = game._board.copy(stack=False)
        board.push_uci(uci)
        assert board.is_attacked_by(chess.BLACK, target) == (target == chess.D2)
    no_jump = ({**history[0], "white": [{**pushed, "move_uci": "e3e4"}]}, history[1])
    assert _plan(replace(view, referee_turns=no_jump), scores) == view.legal_actions


def test_cincinnati_pawn_threat_keeps_a_recapture_and_discards_an_expired_plan(monkeypatch):
    view, scores = _cincinnati_threat()
    capture = "d3e4"
    recapture = replace(view, legal_actions=(*view.legal_actions, capture))
    assert _plan(recapture, {**scores, capture: ActionScore(capture, 90, capture_probability=1)})[0] == capture
    clock = iter((0.0, 1.0))
    monkeypatch.setattr("darkboard_mcts.planning.time.monotonic", lambda: next(clock))
    assert _plan(view, scores, deadline=0.5) == view.legal_actions


def _berkeley_bishop(color=chess.WHITE, *, short=False):
    board = chess.Board("8/8/8/8/8/8/P7/4K3 w - - 0 1")
    start, bishop, block, king = (chess.C1, chess.G5, chess.F6, chess.E7) if short else (
        chess.F1, chess.B5, chess.C6, chess.E8,
    )
    if not color:
        board = board.mirror()
        start, bishop, block, king = map(chess.square_mirror, (start, bishop, block, king))
    board.set_piece_at(bishop, chess.Piece(chess.BISHOP, color))
    actions = ("a2a3" if color else "a7a6", chess.Move(bishop, block).uci(), chess.Move(bishop, start).uci())
    check = {
        "actor": "self", "move_uci": chess.Move(start, bishop).uci(),
        "checks": ["CHECK_SHORT_DIAGONAL" if short else "CHECK_LONG_DIAGONAL"],
    }
    view = BeliefState(
        color, board.fen(), actions, ruleset="berkeley", ply=15,
        referee_log=(check, {"actor": "opponent", "move_done": False}, {"actor": "opponent"}),
        opponent_king=tuple(float(sq == king) for sq in chess.SQUARES),
        opponent_pawns=tuple(0.1 if sq == block else 0 for sq in chess.SQUARES),
    )
    scores = _scores(view)
    scores[actions[0]] = ActionScore(actions[0], 100)
    return view, scores


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
@pytest.mark.parametrize("short", [False, True])
def test_berkeley_bishop_returns_along_its_path_after_a_possible_pawn_block(color, short):
    view, scores = _berkeley_bishop(color, short=short)
    quiet, probe, retreat = view.legal_actions
    assert _plan(view, scores) == (retreat, quiet, probe)
    # Public refusals before the opponent's answer are fine. Once our
    # own first attempt fails, trust the ordinary retry ranking.
    retry = after_attempt(view, probe, {"move_done": False, "announcement": "ILLEGAL_MOVE"})
    assert _plan(retry, scores) == (quiet, retreat)


def test_berkeley_bishop_needs_recent_check_and_majority_support_on_the_announced_diagonal():
    view, scores = _berkeley_bishop()
    check, _, answer = view.referee_log
    for history in (
        (answer,),
        (check, {**answer, "capture_square": "a4"}),
        (check, answer, {"actor": "self", "move_uci": "e2e3"}, answer),
        ({**check, "checks": ["CHECK_SHORT_DIAGONAL"]}, answer),
        ({**check, "move_uci": "bad"}, answer),
    ):
        assert _plan(replace(view, referee_log=history), scores) == view.legal_actions
    tied = tuple(0.5 if sq in (chess.E8, chess.F8) else 0 for sq in chess.SQUARES)
    assert _plan(replace(view, opponent_king=tied), scores) == view.legal_actions
    assert _plan(replace(view, opponent_pawns=(0.0,) * 64), scores) == view.legal_actions
    for square in (chess.C7, chess.D7):
        board = chess.Board(view.visible_fen)
        board.set_piece_at(square, chess.Piece(chess.KNIGHT, chess.WHITE))
        assert _plan(replace(view, visible_fen=board.fen()), scores) == view.legal_actions
    for variant in ("wild16", "cincinnati"):
        assert _plan(replace(view, ruleset=variant), scores) == view.legal_actions


def test_berkeley_bishop_retreat_respects_tactics_visited_scores_and_deadline(monkeypatch):
    view, scores = _berkeley_bishop()
    lead, probe, retreat = view.legal_actions
    for change in ({"capture_probability": 0.5}, {"check_probability": 0.5}):
        assert _plan(view, {**scores, lead: replace(scores[lead], **change)}) == view.legal_actions
    for change in ({"legal_probability": 0.49}, {"exposed_piece_capture_probability": 0.5}):
        assert _plan(view, {**scores, retreat: replace(scores[retreat], **change)}) == view.legal_actions
    assert _plan(view, {lead: scores[lead], probe: scores[probe]}) == view.legal_actions
    assert _plan(replace(view, legal_actions=(lead, probe)), scores) == (lead, probe)
    ticks = iter((0.0, 1.0))
    monkeypatch.setattr("darkboard_mcts.planning.time.monotonic", lambda: next(ticks, 1.0))
    assert _plan(view, scores, deadline=0.5) == view.legal_actions


def _wild16_contact(color=chess.WHITE):
    board = chess.Board("8/8/8/8/2Q5/8/P7/5R1K w - - 0 1")
    actions = ("a2a3", "f1f3", "c4f7")
    if not color:
        board = board.mirror()
        actions = ("a7a6", "f8f6", "c5f2")
    squares = chess.SQUARES if color else chess.SQUARES_180
    view = BeliefState(
        color, board.fen(), actions, ruleset="wild16", ply=31,
        referee_log=({"actor": "opponent"}, {"actor": "self", "kind": "status", "next_turn_pawn_tries": 0}),
        opponent_king=tuple({chess.F8: 0.125, chess.B8: 0.875}.get(sq, 0.0) for sq in squares),
        opponent_pawns=tuple({chess.F7: 0.5, chess.F5: 0.25, chess.B6: 0.25}.get(sq, 0.0) for sq in squares),
    )
    lead, _, contact = actions
    scores = _scores(view)
    scores[lead] = ActionScore(lead, 260)
    scores[contact] = ActionScore(contact, 60, legal_probability=0.8, capture_probability=0.5, check_probability=0.3)
    return view, scores


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_wild16_rook_contact_can_finish_against_a_secondary_king_estimate(color):
    view, scores = _wild16_contact(color)
    lead, retry, contact = view.legal_actions
    assert _plan(view, scores) == (contact, lead, retry)

    # The same player board can conceal another blocker on the rook file.
    board = chess.Board("5k2/5p2/8/8/2Q5/8/P7/5R1K w - - 0 1")
    if not color:
        board = board.mirror()
    assert board.is_valid()
    board.push_uci(contact)
    assert board.is_checkmate()
    board.pop()
    board.set_piece_at(chess.F5 if color else chess.F4, chess.Piece(chess.KNIGHT, not color))
    board.push_uci(contact)
    assert board.is_check() and board.is_legal(chess.Move.from_uci("f8f7" if color else "f1f2"))


def test_wild16_rook_contact_needs_probable_support_and_a_removable_file_blocker():
    view, scores = _wild16_contact()
    lead, _, contact = view.legal_actions
    for change in ({"legal_probability": 0.6}, {"capture_probability": 0.2}, {"score": 0}):
        assert _plan(view, {**scores, contact: replace(scores[contact], **change)}) == view.legal_actions
    assert _plan(view, {lead: scores[lead]}) == view.legal_actions
    diffuse = tuple(0.05 if sq == chess.F8 else 0.95 if sq == chess.B8 else 0 for sq in chess.SQUARES)
    assert _plan(replace(view, opponent_king=diffuse), scores) == view.legal_actions
    for square, piece in ((chess.F5, chess.KNIGHT), (chess.F1, chess.BISHOP)):
        board = chess.Board(view.visible_fen)
        board.set_piece_at(square, chess.Piece(piece, chess.WHITE))
        assert _plan(replace(view, visible_fen=board.fen()), scores) == view.legal_actions


def test_wild16_rook_contact_can_use_rank_support_without_a_capture():
    view, _ = _wild16_contact()
    lead, contact = "c4c8", "c4f7"
    view = replace(
        view, visible_fen="8/R7/8/8/2Q5/8/P7/7K w - - 0 1", legal_actions=(lead, contact),
        opponent_pawns=(0.0,) * 64,
    )
    scores = {
        lead: ActionScore(lead, 300, check_probability=0.6),
        contact: ActionScore(contact, 40, legal_probability=0.6),
    }
    assert _plan(view, scores) == (contact, lead)
    board = chess.Board(view.visible_fen)
    board.set_piece_at(chess.F8, chess.Piece(chess.KING, chess.BLACK))
    board.push_uci(contact)
    assert board.is_checkmate()
    blocker = tuple(0.4 if sq == chess.B7 else 0 for sq in chess.SQUARES)
    assert _plan(replace(view, opponent_pawns=blocker), scores) == view.legal_actions


@pytest.mark.parametrize(
    ("fen", "contact"),
    [("8/R1Q5/8/8/8/8/P7/7K", "c7f7"), ("8/2Q4R/8/8/8/8/P7/7K", "c7f7"), ("8/8/8/8/5Q2/8/P7/5R1K", "f4f7")],
)
def test_wild16_rook_contact_needs_two_distinct_lines(fen, contact):
    view, _ = _wild16_contact()
    view = replace(view, visible_fen=fen + " w - - 0 1", legal_actions=("a2a3", contact))
    scores = {"a2a3": ActionScore("a2a3", 300), contact: ActionScore(contact, 40, capture_probability=0.5)}
    assert _plan(view, scores) == view.legal_actions


def test_wild16_rook_contact_preserves_other_priorities_retries_and_deadline(monkeypatch):
    view, scores = _wild16_contact()
    lead, retry, contact = view.legal_actions
    for event in ({"capture_square": "a5"}, {"next_turn_pawn_tries": 1}):
        log = ({"actor": "opponent", **event},)
        assert _plan(replace(view, referee_log=log), scores) == view.legal_actions
    for variant in ("berkeley", "cincinnati"):
        assert _plan(replace(view, ruleset=variant), scores) == view.legal_actions
    assert _plan(view, {**scores, lead: replace(scores[lead], capture_probability=0.5)}) == view.legal_actions
    rejected = after_attempt(view, retry, {"move_done": False, "announcement": "ILLEGAL_MOVE"})
    assert _plan(rejected, scores) == (lead, contact)
    ticks = iter((0, 1))
    monkeypatch.setattr("darkboard_mcts.planning.time.monotonic", lambda: next(ticks, 1))
    assert _plan(view, scores, deadline=0.5) == view.legal_actions


def test_wild16_rook_contact_leaves_leading_promotion_alone():
    view, scores = _wild16_contact()
    _, retry, contact = view.legal_actions
    board = chess.Board(view.visible_fen)
    board.set_piece_at(chess.A7, chess.Piece(chess.PAWN, chess.WHITE))
    view = replace(view, visible_fen=board.fen(), legal_actions=("a7a8q", retry, contact))
    scores["a7a8q"] = ActionScore("a7a8q", 900)
    assert _plan(view, scores) == view.legal_actions


def _blocked_push(color=chess.WHITE):
    board = chess.Board("8/8/P7/8/8/8/8/4K3 w - - 0 6")
    push, step, other = "a6a7", "e1e2", "e1d2"
    if not color:
        board = board.mirror()
        push, step, other = "a3a2", "e8e7", "e8d7"
    target = chess.Move.from_uci(push).to_square
    quiet = {"actor": "opponent"}
    refused = {"actor": "self", "kind": "illegal_move", "move_uci": push}
    view = BeliefState(
        color, board.fen(), (push, step, other), ruleset="cincinnati", ply=11,
        opponent_pawns=tuple(0.8 if sq == target else 0.0 for sq in chess.SQUARES),
        referee_log=(
            quiet, refused, {"actor": "self", "move_uci": step}, quiet,
            refused, {"actor": "self", "move_uci": step[2:] + step[:2]}, quiet,
        ),
    )
    scores = {
        push: ActionScore(push, -100, legal_probability=0.2),
        step: ActionScore(step, -125, legal_probability=0.4),
        other: ActionScore(other, -126, legal_probability=0.9),
    }
    return view, scores


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_cincinnati_blocked_push_defers_to_a_more_likely_near_tie(color):
    view, scores = _blocked_push(color)
    push, step, other = view.legal_actions
    assert _plan(view, scores) == (step, push, other)
    assert _plan(view, scores, deadline=0.0) == view.legal_actions
    assert _plan(after_attempt(view, step, {"move_done": False}), scores) == (push, other)
    assert _plan(view, {push: scores[push], other: scores[other]}) == view.legal_actions
    for change in ({"score": -126}, {"legal_probability": 0.2}):
        assert _plan(view, {**scores, step: replace(scores[step], **change)}) == view.legal_actions


def test_cincinnati_blocked_push_needs_two_distinct_earlier_turns_outside_check():
    view, scores = _blocked_push()
    log = view.referee_log
    for history in (
        log[3:], (*log[3:5], *log[4:]), (*log[3:], log[1]),
        ({**log[0], "special_announcement": "CHECK_RANK"}, *log[1:]),
        (*log[:3], {**log[3], "capture_square": "b6"}, *log[4:]),
        (*log[:2], {"actor": "self", "move_uci": "a5a6"}, *log[3:]),
        (*log[:2], {"actor": "self", "move_uci": "a7b7"}, *log[3:]),
        (*log[:2], {"actor": "self"}, *log[3:]),
    ):
        assert _plan(replace(view, referee_log=history), scores) == view.legal_actions
    # A status line and an opponent refusal do not start another turn.
    turns = (
        {"black": [log[0]]},
        {"white": list(log[1:3]), "black": [log[3]]},
        {"white": list(log[4:6]), "black": [{"kind": "illegal_move"}, log[-1]]},
        {"white": [{"kind": "status", "message": "No pawn captures"}]},
    )
    assert _plan(replace(view, referee_log=(), referee_turns=turns), scores)[0] == "e1e2"


def test_cincinnati_blocked_push_preserves_announcements_and_other_positions():
    view, scores = _blocked_push()
    for notice in ({"capture_square": "h2"}, {"next_turn_has_pawn_capture": True}):
        log = (*view.referee_log[:-1], {"actor": "opponent", **notice})
        assert _plan(replace(view, referee_log=log), scores) == view.legal_actions
    for change in (
        {"ruleset": "berkeley"}, {"ruleset": "wild16"},
        {"opponent_pawns": tuple(0.5 if sq == chess.A7 else 0.0 for sq in chess.SQUARES)},
        {"visible_fen": view.visible_fen.replace("4K3", "Q3K3")},
    ):
        assert _plan(replace(view, **change), scores) == view.legal_actions


def test_cincinnati_blocked_push_uses_only_the_shortlist_and_keeps_check_evasions_first():
    view, scores = _blocked_push()
    push, step, other = view.legal_actions
    scores[step] = replace(scores[step], legal_probability=0.1)
    scores[other] = replace(scores[other], score=-125)
    assert _plan(view, scores) == (other, push, step)
    longer = replace(view, legal_actions=(push, step, "e1f2", other))
    scores["e1f2"] = ActionScore("e1f2", -125, legal_probability=0.1)
    assert _plan(longer, scores) == longer.legal_actions
    checks = (*view.referee_log[:-1], {"actor": "opponent", "special_announcement": "CHECK_KNIGHT"})
    assert _plan(replace(view, referee_log=checks), scores) == (step, other, push)


@pytest.mark.parametrize(("route", "board"), [("a6b7", "8/8/P7/8/8/8/8/4K3"), ("a5a6", "8/8/8/P7/8/8/8/4K3")])
def test_cincinnati_blocked_push_requires_a_head_on_pawn_on_its_starting_rank(route, board):
    view, scores = _blocked_push()
    log = tuple({**e, "move_uci": route} if e.get("move_uci") == "a6a7" else e for e in view.referee_log)
    view = replace(
        view, referee_log=log, visible_fen=board + " w - - 0 6", legal_actions=(route, *view.legal_actions[1:]),
        opponent_pawns=tuple(0.8 if sq == chess.parse_square(route[2:]) else 0.0 for sq in chess.SQUARES),
    )
    scores[route] = replace(scores.pop("a6a7"), uci=route)
    assert _plan(view, scores) == view.legal_actions


def _berkeley_failed_pawn(color=chess.WHITE, diagonal=True):
    board = chess.Board("8/8/P7/8/8/8/8/1K6 w - - 0 50")
    push, probe, back, step, previous = "a6a7", "a6b7", "b1a1", "b1c1", "a1b1"
    if not color:
        board = board.mirror()
        push, probe, back, step, previous = "a3a2", "a3b2", "b8a8", "b8c8", "a8b8"
    lead = probe if diagonal else push
    view = BeliefState(
        color, board.fen(), (lead, back, step), ruleset="berkeley", ply=99,
        referee_log=(
            {"actor": "opponent"},
            {"actor": "self", "kind": "illegal_move", "move_uci": lead},
            {"actor": "self", "move_uci": previous},
            {"actor": "opponent"},
        ),
    )
    return view, {
        lead: ActionScore(lead, -50, legal_probability=0.1, legality_penalty=81, capture_probability=float(diagonal)),
        back: ActionScore(back, -80, legal_probability=0.49),
        step: ActionScore(step, -90, legal_probability=0.5),
    }


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
@pytest.mark.parametrize("diagonal", [False, True])
def test_berkeley_unlikely_pawn_retry_can_wait_for_a_visited_alternative(color, diagonal):
    view, scores = _berkeley_failed_pawn(color, diagonal)
    lead, back, step = view.legal_actions
    assert _plan(view, scores) == (step, lead, back)
    assert _plan(view, {**scores, back: replace(scores[back], legal_probability=0.5)}) == (back, lead, step)
    assert _plan(view, {lead: scores[lead], back: scores[back]}) == view.legal_actions
    retry = after_attempt(view, step, {"move_done": False})
    assert _plan(retry, scores) == (lead, back)


def test_berkeley_pawn_retry_compares_weighted_reward_to_the_existing_refusal_cost():
    view, scores = _berkeley_failed_pawn()
    lead = view.legal_actions[0]
    for change in (
        {"legal_probability": 0.2, "legality_penalty": 72},
        {"piece_reward": 810},
        {"legality_penalty": 0},
    ):
        assert _plan(view, {**scores, lead: replace(scores[lead], **change)}) == view.legal_actions


def test_berkeley_pawn_retry_requires_recent_evidence_and_no_new_tactical_signal(monkeypatch):
    view, scores = _berkeley_failed_pawn()
    log = view.referee_log
    for change in (
        {"referee_log": log[2:]},
        {"referee_log": (*log[:1], {**log[1], "actor": "opponent"}, *log[2:])},
        {"referee_log": (*log[:-1], {"actor": "opponent", "capture_square": "b7"})},
        {"visible_fen": view.visible_fen.replace("1K6", "1K5R")},
        {"ruleset": "wild16"}, {"ruleset": "cincinnati"},
    ):
        assert _plan(replace(view, **change), scores) == view.legal_actions
    checked = replace(view, referee_log=(*log[:-1], {"actor": "opponent", "checks": ["CHECK_KNIGHT"]}))
    assert _plan(checked, scores) == ("b1a1", "b1c1", "a6b7")
    ticks = iter((0.0, 1.0))
    monkeypatch.setattr("darkboard_mcts.planning.time.monotonic", lambda: next(ticks, 1.0))
    assert _plan(view, scores, deadline=0.5) == view.legal_actions


def test_berkeley_pawn_retry_can_miss_a_newly_available_capture():
    view, scores = _berkeley_failed_pawn()
    # Both quiet knight moves sound the same. Only one lets White take it.
    for reply in ("c5d7", "c5b7"):
        board = chess.Board("7k/p7/P7/2n5/8/8/8/K7 w - - 0 49")
        probe = chess.Move.from_uci("a6b7")
        assert not board.is_legal(probe)
        board.push_uci("a1b1")
        board.push_uci(reply)
        assert not board.is_check()
        assert board.is_legal(probe) == (reply == "c5b7")
        step, retry, _ = _plan(view, scores)
        assert board.is_legal(chess.Move.from_uci(step))
        assert retry == probe.uci()


def test_berkeley_pawn_retry_leaves_fresh_refusals_and_stale_history_to_search():
    view, scores = _berkeley_failed_pawn()
    lead, back, step = view.legal_actions
    # A rejected king step supplies new information about nearby control.
    retry = after_attempt(view, back, {"move_done": False})
    assert _plan(retry, scores) == (lead, step)
    log = list(view.referee_log)
    for uci in ("b1b2", "b2c2", "c2b1"):
        log.extend(({"actor": "self", "move_uci": uci}, {"actor": "opponent"}))
    assert _plan(replace(view, referee_log=tuple(log)), scores) == view.legal_actions


def test_berkeley_pawn_retry_leaves_promotions_first():
    view, scores = _berkeley_failed_pawn()
    lead, back, step = view.legal_actions
    promotion = "a7b8q"
    view = replace(
        view, visible_fen="8/P7/8/8/8/8/8/1K6 w - - 0 50", legal_actions=(promotion, back, step),
        referee_log=tuple({**e, "move_uci": promotion} if e.get("move_uci") == lead else e for e in view.referee_log),
    )
    scores[promotion] = replace(scores.pop(lead), uci=promotion)
    assert _plan(view, scores) == view.legal_actions


def _back_rank_check(color=chess.WHITE, *, pawn=0.35, piece=0.20, major=True):
    board = chess.Board("8/8/8/8/8/4N3/5Q2/5K1R w - - 0 1")
    if not major:
        board.remove_piece_at(chess.H1)
    actions = ("f1e1", "f2g2", "e3g2", "f1g2")
    target = chess.G2
    if not color:
        board = board.mirror()
        target = chess.G7
        actions = tuple(uci.translate(str.maketrans("123", "876")) for uci in actions)
    return BeliefState(
        color, board.fen(), actions, ruleset="wild16", ply=48,
        referee_log=({"actor": "opponent", "checks": ["CHECK_SHORT_DIAGONAL"]},),
        opponent_pawns=tuple(pawn if sq == target else 0.0 for sq in chess.SQUARES),
        opponent_pieces=tuple(piece if sq == target else 0.0 for sq in chess.SQUARES),
    )


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_wild16_back_rank_check_tries_the_king_then_the_cheapest_fork_defender(color):
    view = _back_rank_check(color)
    escape, queen, knight, king = view.legal_actions
    assert _plan(view) == (king, escape, queen, knight)
    retry = after_attempt(view, king, {"move_done": False})
    assert _plan(retry) == (knight, escape, queen)
    retry = after_attempt(retry, knight, {"move_done": False})
    assert _plan(retry) == (queen, escape)
    assert _plan(after_attempt(retry, queen, {"move_done": False})) == (escape,)


def test_wild16_back_rank_check_needs_a_likely_pawn_unless_it_forks_a_major():
    for pawn, piece, major, expected in (
        (0.50, 0.00, False, "f1g2"),
        (0.49, 0.20, False, "f1e1"),
        (0.25, 0.25, True, "f1g2"),
        (0.25, 0.24, True, "f1e1"),
        (0.25, 0.26, True, "f1e1"),
    ):
        assert _plan(_back_rank_check(pawn=pawn, piece=piece, major=major))[0] == expected
    view = _back_rank_check(pawn=0.7, major=False)
    retry = after_attempt(view, "f1g2", {"move_done": False})
    assert _plan(retry) == retry.legal_actions


@pytest.mark.parametrize("ruleset", ["berkeley", "cincinnati"])
def test_wild16_back_rank_check_does_not_change_other_rules(ruleset):
    view = replace(_back_rank_check(), ruleset=ruleset)
    assert _plan(view) == view.legal_actions


def test_wild16_back_rank_check_preserves_an_existing_answer_and_stronger_evidence(monkeypatch):
    view = _back_rank_check()
    escape, queen, knight, king = view.legal_actions
    already = replace(view, legal_actions=(queen, escape, knight, king))
    assert _plan(already) == already.legal_actions
    for change in ({"next_turn_pawn_tries": 1}, {"capture_square": "h3"}):
        event = {**view.referee_log[0], **change}
        assert _plan(replace(view, referee_log=(event,))) == view.legal_actions
    same = {**view.referee_log[0], "capture_square": "g2"}
    assert _plan(replace(view, referee_log=(same,)))[0] == king
    ticks = iter((0.0, 1.0))
    monkeypatch.setattr("darkboard_mcts.planning.time.monotonic", lambda: next(ticks))
    assert _plan(view, deadline=0.5) == view.legal_actions


def test_wild16_back_rank_check_requires_one_matching_diagonal_and_our_home_rank():
    view = _back_rank_check()
    for checks in (["CHECK_LONG_DIAGONAL"], ["CHECK_FILE"], ["CHECK_SHORT_DIAGONAL", "CHECK_KNIGHT"]):
        event = {**view.referee_log[0], "checks": checks}
        assert _plan(replace(view, referee_log=(event,)))[0] == "f1e1"
    away = replace(
        _back_rank_check(chess.BLACK), color=chess.WHITE,
        visible_fen="5K1R/5Q2/4N3/8/8/8/8/8 w - - 0 1",
    )
    assert _plan(away)[0] == "f8e8"


def test_wild16_back_rank_check_can_be_a_pawn_or_a_distant_slider():
    # Only the referee can distinguish a pawn, a guarded pawn and a bishop.
    view = _back_rank_check()
    for rank_three, rank_two, king_safe in (
        ("4N3", "5Qp1", True), ("4N2b", "5Qp1", False), ("4N2b", "5Q2", False),
    ):
        board = chess.Board(f"k7/8/8/8/8/{rank_three}/{rank_two}/5K1R w - - 0 1")
        assert board.is_valid() and board.is_check()
        step = _plan(view)[0]
        assert step == "f1g2"
        assert board.is_legal(chess.Move.from_uci(step)) == king_safe
        if not king_safe:
            retry = after_attempt(view, step, {"move_done": False})
            move = chess.Move.from_uci(_plan(retry)[0])
            assert move.uci() == "e3g2" and board.is_legal(move)
            board.push(move)
            assert not any(response.promotion for response in board.legal_moves)


def test_wild16_back_rank_check_can_require_a_queen_to_prevent_promotion_mate():
    board = chess.Board("k3r3/1b6/8/8/8/8/5Qp1/5K1R w - - 0 1")
    assert board.is_valid() and board.is_check()
    assert {move.uci() for move in board.legal_moves} == {"f1g1", "f2g2"}
    view = replace(
        _back_rank_check(), visible_fen="8/8/8/8/8/8/5Q2/5K1R w - - 0 1",
        legal_actions=("f1g1", "f2g2", "f1g2"),
    )
    failed = _plan(view)[0]
    assert failed == "f1g2" and not board.is_legal(chess.Move.from_uci(failed))
    retry = after_attempt(view, failed, {"move_done": False})
    assert _plan(retry) == ("f2g2", "f1g1")

    escape = board.copy()
    escape.push_uci("f1g1")
    escape.push_uci("g2h1q")
    assert escape.is_checkmate()

    board.push_uci("f2g2")
    assert not any(reply.promotion for reply in board.legal_moves)
    board.push_uci("b7g2")
    board.push_uci("f1g2")
    assert not board.is_checkmate()


def test_wild16_back_rank_check_keeps_an_evasion_by_the_threatened_major():
    # A bishop or queen farther along the line could be the real checker.
    board = chess.Board("k7/8/8/8/8/7q/5Q2/5K1R w - - 0 1")
    assert board.is_valid() and board.is_check()
    view = replace(
        _back_rank_check(), visible_fen="8/8/8/8/8/8/5Q2/5K1R w - - 0 1",
        legal_actions=("h1h3", "f1g2", "f2g2"),
    )
    assert _plan(view) == view.legal_actions
    assert not board.is_legal(chess.Move.from_uci("f1g2"))
    retry = after_attempt(view, "f1g2", {"move_done": False})
    assert _plan(retry) == ("h1h3", "f2g2")
    board.push_uci("h1h3")
    assert not board.is_check() and not board.pieces(chess.QUEEN, chess.BLACK)


def _battery_view(color=chess.WHITE):
    board = chess.Board("8/8/8/K7/8/2Q5/1Q6/8 w - - 0 1")
    actions = ("c3c4", "c3g7", "a5a4")
    if not color:
        board = board.mirror()
        actions = ("c6c5", "c6g2", "a4a5")
    squares = chess.SQUARES if color else chess.SQUARES_180
    kings = {chess.H7: 0.2, chess.H5: 0.8}
    view = BeliefState(
        color, board.fen(), actions, ruleset="berkeley", ply=125,
        material_summary={chess.COLOR_NAMES[not color]: {"pieces_remaining": 2}},
        referee_log=({"actor": "opponent", "move_done": True},),
        opponent_king=tuple(kings.get(sq, 0.0) for sq in squares),
        opponent_pawns=tuple(float(sq == chess.E7) for sq in squares),
    )
    scores = {k: ActionScore(k, -100 * i, check_probability=0.2) for i, k in enumerate(actions)}
    return view, scores


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_berkeley_queen_battery_can_mate_when_the_advance_clears_its_own_support(color):
    view, scores = _battery_view(color)
    lead, contact, retry = view.legal_actions
    assert _plan(view, scores) == (contact, lead, retry)
    # Both hidden king locations are consistent with the same input.
    for rank, mate in ((7, True), (5, False)):
        board = chess.Board(view.visible_fen)
        board.set_piece_at(chess.square(7, rank - 1 if color else 8 - rank), chess.Piece(chess.KING, not color))
        board.set_piece_at(chess.E7 if color else chess.E2, chess.Piece(chess.PAWN, not color))
        assert board.is_valid()
        board.push_uci(contact)
        assert board.is_checkmate() == mate
    refused = after_attempt(view, contact, {"move_done": False})
    assert _plan(refused, scores) == (lead, retry)


def test_berkeley_queen_battery_requires_adjacent_queens_and_no_unverified_gap():
    view, scores = _battery_view()
    for rank2, rank1 in (("8", "Q7"), ("1B6", "8"), ("2Q5", "8")):
        fen = f"8/8/8/K7/8/2Q5/{rank2}/{rank1} w - - 0 1"
        assert _plan(replace(view, visible_fen=fen), scores) == view.legal_actions
    # A king in the interior still has a flight outside the queen's reach.
    mobile = tuple(float(sq == chess.F7) for sq in chess.SQUARES)
    assert _plan(replace(view, opponent_king=mobile), scores) == view.legal_actions


def test_berkeley_queen_battery_respects_defenders_and_earlier_tactics():
    view, scores = _battery_view()
    lead, contact, _ = view.legal_actions
    # An opposing knight on e6 could take the checker on g7.
    guarded = replace(
        view, opponent_pawns=(0.0,) * 64,
        opponent_pieces=tuple(float(sq == chess.E6) for sq in chess.SQUARES),
    )
    assert _plan(guarded, scores) == view.legal_actions
    assert _plan(view, {**scores, lead: replace(scores[lead], capture_probability=0.5)}) == view.legal_actions
    for update in ({"legal_probability": 0.49}, {"check_probability": 0}):
        assert _plan(view, {**scores, contact: replace(scores[contact], **update)}) == view.legal_actions
    assert _plan(view, {lead: scores[lead]}) == view.legal_actions
    for remaining in (1, 3):
        other = replace(view, material_summary={"black": {"pieces_remaining": remaining}})
        assert _plan(other, scores) == view.legal_actions
    assert _plan(replace(view, material_summary={}), scores) == view.legal_actions


def test_berkeley_queen_battery_requires_a_quiet_reply_and_time_to_finish(monkeypatch):
    view, scores = _battery_view()
    for history in ((), ({"actor": "opponent", "capture_square": "f3"},)):
        assert _plan(replace(view, referee_log=history), scores) == view.legal_actions
    for ruleset in ("wild16", "cincinnati"):
        assert _plan(replace(view, ruleset=ruleset), scores) == view.legal_actions
    ticks = iter((0, 1))
    monkeypatch.setattr("darkboard_mcts.planning.time.monotonic", lambda: next(ticks))
    assert _plan(view, scores, deadline=0.5) == view.legal_actions


def test_berkeley_queen_battery_keeps_an_equally_likely_mating_line():
    view, scores = _battery_view()
    # On f7 our king helps Qh3 seal every flight for a king on h7.
    lead = "c3h3"
    actions = (lead, *view.legal_actions[1:])
    board = chess.Board("8/5K2/8/8/8/2Q5/1Q6/8 w - - 0 1")
    view = replace(view, visible_fen=board.fen(), legal_actions=actions)
    scores[lead] = ActionScore(lead, 0, check_probability=1.0)
    assert _plan(view, scores) == actions
    board.set_piece_at(chess.H7, chess.Piece(chess.KING, chess.BLACK))
    board.set_piece_at(chess.E7, chess.Piece(chess.PAWN, chess.BLACK))
    assert board.is_valid()
    board.push_uci(lead)
    assert board.is_checkmate()


@pytest.mark.parametrize(
    ("fen", "lead", "contact", "king"),
    [
        ("8/8/8/K7/8/8/1QQ5/8", "c2c4", "c2f2", chess.F1),
        ("8/8/8/8/8/1Q6/1Q6/4K3", "b3d3", "b3b6", chess.A6),
    ],
)
def test_berkeley_queen_battery_also_works_on_ranks_and_files(fen, lead, contact, king):
    view = replace(
        _position(fen, lead, contact, move_done=True), ruleset="berkeley",
        material_summary={"black": {"pieces_remaining": 2}},
        opponent_king=tuple(float(sq == king) for sq in chess.SQUARES),
        opponent_pawns=tuple(float(sq == chess.H7) for sq in chess.SQUARES),
    )
    scores = {lead: ActionScore(lead, 100), contact: ActionScore(contact, 0, check_probability=1)}
    assert _plan(view, scores) == (contact, lead)
    board = chess.Board(view.visible_fen)
    board.set_piece_at(king, chess.Piece(chess.KING, chess.BLACK))
    board.set_piece_at(chess.H7, chess.Piece(chess.PAWN, chess.BLACK))
    assert board.is_valid()
    board.push_uci(contact)
    assert board.is_checkmate()


def test_berkeley_queen_battery_must_capture_a_shield_on_its_own_line():
    view, scores = _battery_view()
    lead, contact, retry = view.legal_actions
    view = replace(
        view, opponent_king=tuple(float(sq == chess.H8) for sq in chess.SQUARES),
        opponent_pawns=tuple(float(sq == chess.G7) for sq in chess.SQUARES),
    )
    # A positive estimate of check alone does not establish that this line can open.
    assert _plan(view, scores) == view.legal_actions
    scores[contact] = replace(scores[contact], capture_probability=1)
    assert _plan(view, scores) == (contact, lead, retry)
    board = chess.Board(view.visible_fen)
    board.set_piece_at(chess.H8, chess.Piece(chess.KING, chess.BLACK))
    board.set_piece_at(chess.G7, chess.Piece(chess.PAWN, chess.BLACK))
    assert board.is_valid()
    board.push_uci(contact)
    assert board.is_checkmate()


def _shield_view(color=chess.WHITE):
    board = chess.Board("8/8/8/8/8/8/8/1KQ2N2 w - - 0 1")
    actions = ("f1h2", "f1d2", "b1a1")
    if not color:
        board = board.mirror()
        actions = ("f8h7", "f8d7", "b8a8")
    attacker = chess.F4 if color else chess.F5
    view = BeliefState(
        color, board.fen(), actions, ruleset="wild16", ply=15,
        referee_log=({"actor": "opponent", "next_turn_pawn_tries": 0},),
        opponent_pieces=tuple(float(sq == attacker) for sq in chess.SQUARES),
    )
    scores = {uci: ActionScore(uci, score) for uci, score in zip(actions, (125, 100, 0))}
    return view, scores


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_wild16_queen_shield_interposes_a_knight_and_preserves_the_other_attempts(color):
    view, scores = _shield_view(color)
    lead, shield, retry = view.legal_actions
    assert _plan(view, scores) == (shield, lead, retry)
    board = chess.Board(view.visible_fen)
    board.set_piece_at(chess.H8 if color else chess.H1, chess.Piece(chess.KING, not color))
    board.set_piece_at(chess.F4 if color else chess.F5, chess.Piece(chess.BISHOP, not color))
    assert board.is_valid()
    board.push_uci(lead)
    assert any(board.piece_type_at(m.to_square) == chess.QUEEN for m in board.generate_legal_captures())
    board.pop()
    board.push_uci(shield)
    assert not any(board.piece_type_at(m.to_square) == chess.QUEEN for m in board.generate_legal_captures())
    assert any(board.piece_type_at(m.to_square) == chess.KNIGHT for m in board.generate_legal_captures())
    assert _plan(after_attempt(view, shield, {"move_done": False}), scores) == (lead, retry)


def test_wild16_queen_shield_requires_a_reduction_in_expected_attacks():
    view, scores = _shield_view()
    assert _plan(replace(view, opponent_pieces=(0.0,) * 64), scores) == view.legal_actions
    # Vacating f1 also opens the rank from h1. Count both lines.
    two = tuple(float(sq in (chess.F4, chess.H1)) for sq in chess.SQUARES)
    assert _plan(replace(view, opponent_pieces=two), scores) == view.legal_actions


def test_wild16_queen_shield_stays_in_the_shortlist_and_respects_risk():
    view, scores = _shield_view()
    lead, shield, retry = view.legal_actions
    for change in ({"score": 99}, {"legal_probability": 0.49}, {"exposed_piece_capture_probability": 0.5}):
        assert _plan(view, {**scores, shield: replace(scores[shield], **change)}) == view.legal_actions
    assert _plan(view, {lead: scores[lead], retry: scores[retry]}) == view.legal_actions
    for change in ({"capture_probability": 0.5}, {"check_probability": 0.5}):
        assert _plan(view, {**scores, lead: replace(scores[lead], **change)}) == view.legal_actions


def test_wild16_queen_shield_requires_a_quiet_reply_and_completed_plan(monkeypatch):
    view, scores = _shield_view()
    for history in (
        (), ({"actor": "opponent", "capture_square": "e5"},),
        ({"actor": "opponent", "next_turn_pawn_tries": 1},),
    ):
        assert _plan(replace(view, referee_log=history), scores) == view.legal_actions
    for ruleset in ("berkeley", "cincinnati"):
        assert _plan(replace(view, ruleset=ruleset), scores) == view.legal_actions
    ticks = iter((0, 1))
    monkeypatch.setattr("darkboard_mcts.planning.time.monotonic", lambda: next(ticks))
    assert _plan(view, scores, deadline=0.5) == view.legal_actions


def test_wild16_queen_shield_can_precede_the_two_step_formation():
    view, scores = _shield_view()
    view = replace(view, visible_fen="8/8/8/8/8/8/P7/1KQ1BN2 w - - 0 1")
    assert _plan(view, scores)[0] == "f1d2"
    # With the diagonal clear of estimated threats, use the ordinary formation.
    assert _plan(replace(view, opponent_pieces=(0.0,) * 64), scores)[0] == "f1h2"


def _home_capture(color=chess.WHITE):
    board = chess.Board("8/8/8/4P3/8/8/8/3Q2K1 w - - 0 1")
    actions = ("e5f6", "g1h2", "d1a1")
    if not color:
        board = board.mirror()
        actions = ("e4f3", "g8h7", "d8a8")
    pawn, quiet, take = actions
    view = BeliefState(
        color, board.fen(), actions, ruleset="cincinnati", ply=33,
        referee_log=(
            {"actor": "opponent", "capture_square": take[2:], "captured_piece_announcement": "PIECE"},
            {"actor": "self", "kind": "status", "next_turn_has_pawn_capture": True},
        ),
    )
    scores = {
        pawn: ActionScore(pawn, 150, capture_probability=1, capture_value=100),
        quiet: ActionScore(quiet, 100),
        take: ActionScore(take, -100, capture_probability=1, capture_value=360, exposed_piece_capture_probability=0.1),
    }
    return view, scores


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_cincinnati_home_recapture_can_outrank_an_announced_pawn_try(color):
    view, scores = _home_capture(color)
    pawn, quiet, take = view.legal_actions
    assert _plan(view, scores) == (take, pawn, quiet)

    # The same announcement can follow either promotion. The player
    # cannot see whether a distant rook protects the new piece.
    for promotion, guarded in (("q", False), ("n", True)):
        board = chess.Board("7k/8/5p2/4P3/8/8/1p6/R2Q2K1 b - - 0 1")
        board.set_piece_at(chess.A8 if guarded else chess.H6, chess.Piece(chess.ROOK, chess.BLACK))
        if not color:
            board = board.mirror()
        assert board.is_valid()
        board.push_uci(("b2a1" if color else "b7a8") + promotion)
        assert not board.is_check() and board.is_capture(board.parse_uci(pawn))
        board.push_uci(take)
        assert any(m.to_square == chess.parse_square(take[2:]) for m in board.legal_moves) == guarded


def test_cincinnati_home_recapture_counts_acceptance_and_loss_once():
    view, scores = _home_capture()
    pawn, quiet, take = view.legal_actions
    # At half acceptance the 180 cp already accounts for legality.
    # Subtract 45 cp for refusal and 45 cp for losing the queen.
    close = replace(scores[take], capture_value=180, legal_probability=0.5, legality_penalty=45)
    scores[take] = close
    assert _plan(view, scores) == view.legal_actions
    scores[pawn] = replace(scores[pawn], capture_value=90)
    assert _plan(view, scores) == view.legal_actions
    scores[pawn] = replace(scores[pawn], capture_value=89)
    assert _plan(view, scores) == (take, pawn, quiet)


def test_cincinnati_home_recapture_needs_a_scored_attempt_and_preserves_retries():
    view, scores = _home_capture()
    pawn, quiet, take = view.legal_actions
    for change in (
        {"legal_probability": 0.49}, {"capture_probability": 0.49}, {"exposed_piece_capture_probability": 0.5},
    ):
        assert _plan(view, {**scores, take: replace(scores[take], **change)}) == view.legal_actions
    assert _plan(view, {pawn: scores[pawn], quiet: scores[quiet]}) == view.legal_actions
    retry = after_attempt(view, take, {"move_done": False})
    assert _plan(retry, scores) == (pawn, quiet)
    assert _plan(view, scores, deadline=0.0) == view.legal_actions
    for ruleset in ("berkeley", "wild16"):
        assert _plan(replace(view, ruleset=ruleset), scores) == view.legal_actions


def test_cincinnati_home_recapture_preserves_evasions_checks_and_promotions():
    view, scores = _home_capture()
    pawn, quiet, take = view.legal_actions
    assert _plan(view, {**scores, pawn: replace(scores[pawn], check_probability=0.5)}) == view.legal_actions
    event, notice = view.referee_log
    check = replace(view, referee_log=({**event, "checks": ["CHECK_FILE"]}, notice))
    assert _plan(check, scores)[0] == quiet
    promotion = replace(
        view, visible_fen="8/4P3/8/8/8/8/8/3Q2K1 w - - 0 1", legal_actions=("e7e8q", quiet, take),
        referee_log=(event,),
    )
    assert _plan(promotion, {**scores, "e7e8q": ActionScore("e7e8q", 150)}) == promotion.legal_actions


def test_cincinnati_home_recapture_requires_the_latest_own_back_rank_loss():
    view, scores = _home_capture()
    _, quiet, take = view.legal_actions
    event = view.referee_log[0]
    view = replace(view, legal_actions=(quiet, take), referee_log=(event,))
    assert _plan(view, scores) == (take, quiet)
    later = ({"actor": "self", "move_uci": "g1h1"}, {"actor": "opponent"})
    assert _plan(replace(view, referee_log=(event, *later)), scores) == view.legal_actions
    for target in ("d3", "d8"):
        other = "d1" + target
        away = replace(view, legal_actions=(quiet, other), referee_log=({**event, "capture_square": target},))
        assert _plan(away, {**scores, other: replace(scores[take], uci=other)}) == away.legal_actions


def test_cincinnati_home_recapture_keeps_the_best_positive_trade_in_search_order():
    view = replace(
        _position("8/8/8/8/8/1N6/2B5/R3K3", "e1f2", "a1d1", "b3d2", "c2d1", capture_square="d1"),
        ruleset="cincinnati",
    )
    scores = {uci: ActionScore(uci, -100 * i) for i, uci in enumerate(view.legal_actions)}
    rook = ActionScore("a1d1", -100, capture_probability=1, capture_value=360, exposed_piece_capture_probability=0.5)
    bishop = replace(rook, uci="c2d1")
    scores.update(a1d1=rook, c2d1=bishop)
    assert _plan(view, scores) == ("c2d1", "e1f2", "a1d1", "b3d2")
    # The rook and bishop tie if neither expects an immediate loss.
    scores.update(
        a1d1=replace(rook, exposed_piece_capture_probability=0),
        c2d1=replace(bishop, exposed_piece_capture_probability=0),
    )
    assert _plan(view, scores)[0] == "a1d1"
    scores.update(a1d1=replace(rook, capture_value=0), c2d1=replace(bishop, capture_value=0))
    assert _plan(view, scores) == view.legal_actions


def test_cincinnati_castling_cannot_recapture_on_the_announced_square():
    view = replace(_position("8/8/8/8/8/8/8/4K2R", "e1f2", "e1g1", capture_square="g1"), ruleset="cincinnati")
    scores = _scores(view)
    scores["e1g1"] = ActionScore("e1g1", -100, capture_probability=1, capture_value=360)
    assert _plan(view, scores) == view.legal_actions


def _supported_contact_view(color=chess.WHITE):
    board = chess.Board("8/8/1Q6/1Q6/8/8/8/K7 w - - 0 1")
    actions = ("b6a6", "b6b8", "b6b7")
    if not color:
        board = board.mirror()
        actions = ("b3a3", "b3b1", "b3b2")
    squares = chess.SQUARES if color else chess.SQUARES_180
    view = BeliefState(
        color, board.fen(), actions, ruleset="berkeley", ply=95,
        material_summary={chess.COLOR_NAMES[not color]: {"pieces_remaining": 3}},
        referee_log=({"actor": "opponent", "move_done": True},),
        opponent_king=tuple(float(sq == chess.C8) for sq in squares),
        opponent_pawns=tuple(float(sq in (chess.G6, chess.H7)) for sq in squares),
    )
    scores = {uci: ActionScore(uci, 100 - 100 * i, check_probability=1) for i, uci in enumerate(actions)}
    return view, scores


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_berkeley_supported_contact_can_use_another_piece_to_cover_a_flight(color):
    view, scores = _supported_contact_view(color)
    lead, contact, retry = view.legal_actions
    assert _plan(view, scores) == (contact, lead, retry)
    assert _plan(after_attempt(view, contact, {"move_done": False}), scores) == (lead, retry)
    # In the white position the rear queen both guards b8 and covers d7.
    board = chess.Board("2k5/7p/1Q4p1/1Q6/8/8/8/K7 w - - 0 1")
    if not color:
        board = board.mirror()
    assert board.is_valid()
    board.push_uci(lead)
    assert board.is_check() and not board.is_checkmate()
    board.pop()
    board.push_uci(contact)
    assert board.is_checkmate()


def test_berkeley_supported_contact_can_use_a_knight_but_a_hidden_piece_may_still_take():
    view, scores = _supported_contact_view()
    lead, contact, retry = view.legal_actions
    view = replace(view, visible_fen="8/8/1QN5/8/8/8/8/K2R4 w - - 0 1")
    assert _plan(view, scores) == (contact, lead, retry)
    for hidden, mate in ((chess.G6, True), (chess.A6, False)):
        board = chess.Board(view.visible_fen)
        board.set_piece_at(chess.C8, chess.Piece(chess.KING, chess.BLACK))
        board.set_piece_at(chess.H7, chess.Piece(chess.PAWN, chess.BLACK))
        board.set_piece_at(hidden, chess.Piece(chess.KNIGHT, chess.BLACK))
        assert board.is_valid()
        board.push_uci(contact)
        assert board.is_checkmate() == mate
        if not mate:
            assert chess.Move.from_uci("a6b8") in board.legal_moves


@pytest.mark.parametrize(
    "fen",
    [
        "8/K7/1Q6/8/8/8/8/3R4",  # Only the king guards b8.
        "8/8/1Q6/8/1Q6/8/8/K2R4",  # Acceptance leaves b5 unverified.
        "8/8/1QN5/8/8/8/8/K7",  # The king can escape to d7.
    ],
)
def test_berkeley_supported_contact_needs_clear_support_and_a_complete_net(fen):
    view, scores = _supported_contact_view()
    assert _plan(replace(view, visible_fen=fen + " w - - 0 1"), scores) == view.legal_actions


def test_berkeley_supported_contact_requires_one_king_square_and_orthogonal_contact():
    view, scores = _supported_contact_view()
    split = tuple(0.5 if sq in (chess.C8, chess.A8) else 0.0 for sq in chess.SQUARES)
    assert _plan(replace(view, opponent_king=split), scores) == view.legal_actions
    # Qb7 is also protected. A rook on d1 closes d7 and d8 for this diagonal check.
    diagonal = replace(view, visible_fen="8/8/1Q6/1Q6/8/8/8/K2R4 w - - 0 1", legal_actions=("b6a6", "b6b7"))
    assert _plan(diagonal, scores) == diagonal.legal_actions


def test_berkeley_supported_contact_counts_only_nonking_attacks_after_clearing_the_path():
    view, scores = _supported_contact_view()
    lead, contact, retry = view.legal_actions
    # Knights could attack from both a6 and d7. One uncertain attacker
    # alone is insufficient, but the two expected contributions add up.
    for sources, allowed in (((chess.A6,), True), ((chess.A6, chess.D7), False)):
        danger = replace(
            view,
            opponent_pawns=(0.0,) * 64,
            opponent_pieces=tuple(float(sq in sources) for sq in chess.SQUARES),
        )
        assert _plan(danger, scores) == ((contact, lead, retry) if allowed else view.legal_actions)
    for change in ({"legal_probability": 0.5}, {"check_probability": 0.49}):
        assert _plan(view, {**scores, contact: replace(scores[contact], **change)}) == view.legal_actions
    assert _plan(view, {lead: scores[lead]}) == view.legal_actions
    assert _plan(view, {**scores, lead: replace(scores[lead], capture_probability=0.5)}) == view.legal_actions


def test_berkeley_supported_contact_on_the_same_line_requires_a_possible_capture():
    view, scores = _supported_contact_view()
    view = replace(
        view, legal_actions=("b6a6", "b6b7"),
        opponent_king=tuple(float(sq == chess.B8) for sq in chess.SQUARES),
    )
    assert _plan(view, scores) == view.legal_actions
    scores["b6b7"] = replace(scores["b6b7"], capture_probability=1)
    assert _plan(view, scores) == ("b6b7", "b6a6")


def test_berkeley_supported_contact_preserves_earlier_tactics_variants_and_deadline(monkeypatch):
    view, scores = _supported_contact_view()
    for history in ((), ({"actor": "opponent", "move_done": True, "capture_square": "h6"},)):
        assert _plan(replace(view, referee_log=history), scores) == view.legal_actions
    for ruleset in ("cincinnati", "wild16"):
        assert _plan(replace(view, ruleset=ruleset), scores) == view.legal_actions
    ticks = iter((0, 1))
    monkeypatch.setattr("darkboard_mcts.planning.time.monotonic", lambda: next(ticks))
    assert _plan(view, scores, deadline=0.5) == view.legal_actions


def test_berkeley_supported_contact_keeps_a_projected_mating_check_in_front():
    view, scores = _supported_contact_view()
    view = replace(view, visible_fen="8/8/1Q6/1Q6/8/8/8/K2R4 w - - 0 1", legal_actions=("b6b7", "b6b8"))
    assert _plan(view, scores) == view.legal_actions
    board = chess.Board(view.visible_fen)
    board.set_piece_at(chess.C8, chess.Piece(chess.KING, chess.BLACK))
    board.set_piece_at(chess.H7, chess.Piece(chess.PAWN, chess.BLACK))
    board.set_piece_at(chess.G6, chess.Piece(chess.PAWN, chess.BLACK))
    assert board.is_valid()
    for uci in view.legal_actions:
        board.push_uci(uci)
        assert board.is_checkmate()
        board.pop()


def _recapture_options(color=chess.WHITE):
    board = chess.Board("8/8/8/8/8/5N2/8/R2QK3 w - - 0 1")
    if not color:
        board = board.mirror()
    actions = ("d1d4", "e1e2", "f3d4") if color else ("d8d5", "e8e7", "f6d5")
    major, quiet, minor = actions
    target = chess.parse_square(major[2:])
    view = BeliefState(
        color, board.fen(), actions, ruleset="cincinnati", ply=25,
        referee_log=(
            {"actor": "opponent", "capture_square": major[2:], "captured_piece_announcement": "PAWN"},
            {"actor": "self", "kind": "status", "next_turn_has_pawn_capture": False},
        ),
        opponent_pieces=tuple(float(sq == target) for sq in chess.SQUARES),
    )
    scores = {
        major: ActionScore(major, 550, capture_probability=1, capture_value=360, exposed_piece_capture_probability=0.25),
        quiet: ActionScore(quiet, 400),
        minor: ActionScore(minor, 300, capture_probability=1, capture_value=360, exposed_piece_capture_probability=0.25),
    }
    return view, scores


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_cincinnati_compares_recaptures_outside_the_formation_shortlist(color):
    view, scores = _recapture_options(color)
    major, quiet, minor = view.legal_actions
    # The occupant on d4 would be a possible attacker of d1 until taken.
    assert _plan(view, scores) == (minor, major, quiet)
    assert _plan(view, scores, deadline=0) == view.legal_actions
    assert _plan(after_attempt(view, minor, {"move_done": False, "announcement": "ILLEGAL_MOVE"}), scores)[0] == major

    # The same announcement is compatible with either knight location.
    # A hidden attack on the queen's starting square can spoil this plan.
    for knight, victim in ((chess.C6, major[2:]), (chess.B2, major[:2])):
        board = chess.Board("8/7k/8/8/3b4/5N2/8/R2QK3 w - - 0 1")
        board.set_piece_at(knight, chess.Piece(chess.KNIGHT, chess.BLACK))
        if not color:
            board = board.mirror()
            knight = chess.square_mirror(knight)
        assert board.is_valid() and not board.is_check()
        assert board.is_capture(board.parse_uci(major))
        board.push_uci(minor)
        assert board.is_capture(board.parse_uci(chess.square_name(knight) + victim))


@pytest.mark.parametrize("ruleset", ["wild16", "berkeley"])
def test_lighter_recapture_does_not_change_other_variants(ruleset):
    view, scores = _recapture_options()
    assert _plan(replace(view, ruleset=ruleset), scores) == view.legal_actions


def test_lighter_recapture_needs_support_on_the_square_left_behind():
    view, scores = _recapture_options()
    # No friendly man covers d1 once the knight moves.
    unguarded = replace(view, visible_fen="8/8/8/8/8/5N2/8/3Q3K w - - 0 1", legal_actions=("d1d4", "f3d4"))
    assert _plan(unguarded, scores) == unguarded.legal_actions
    # A king alone cannot necessarily take back on a defended square.
    king_only = replace(view, visible_fen="8/8/8/8/8/5N2/8/3QK3 w - - 0 1")
    assert _plan(king_only, scores) == king_only.legal_actions
    # Even with support, a possible knight attack on d1 makes staying riskier.
    danger = tuple(float(sq in (chess.D4, chess.B2)) for sq in chess.SQUARES)
    assert _plan(replace(view, opponent_pieces=danger), scores) == view.legal_actions


def test_lighter_recapture_counts_newly_opened_lines_to_the_original_square():
    view, scores = _recapture_options()
    # Nf3 currently screens d1 from a possible diagonal attacker on g4.
    danger = tuple(float(sq in (chess.D4, chess.G4)) for sq in chess.SQUARES)
    assert _plan(replace(view, opponent_pieces=danger), scores) == view.legal_actions


def test_lighter_recapture_keeps_a_check_and_requires_a_better_trade():
    view, scores = _recapture_options()
    major, quiet, minor = view.legal_actions
    for updated in (
        replace(scores[major], check_probability=0.5),
        replace(scores[major], capture_probability=0.49),
        replace(scores[major], exposed_piece_capture_probability=0),
    ):
        assert _plan(view, {**scores, major: updated}) == view.legal_actions
    for updated in (
        replace(scores[minor], legal_probability=0.49),
        replace(scores[minor], capture_probability=0.49),
        replace(scores[minor], capture_value=215),  # equal net gain of 135
        replace(scores[minor], legality_penalty=150),
    ):
        assert _plan(view, {**scores, minor: updated}) == view.legal_actions
    assert _plan(view, {major: scores[major], quiet: scores[quiet]}) == view.legal_actions


def test_lighter_recapture_needs_the_latest_loss_and_never_overrides_an_evasion():
    view, scores = _recapture_options()
    for event in (
        {"actor": "opponent", "capture_square": "g4"},
        {"actor": "opponent", "move_done": True},
        {"actor": "opponent", "capture_square": "d4", "checks": ["CHECK_KNIGHT"]},
    ):
        current = replace(view, referee_log=(*view.referee_log, event))
        assert _plan(current, scores)[0] != "f3d4"


def test_cincinnati_rook_keeps_priority_over_a_bishop_but_can_yield_to_a_pawn_try():
    view, scores = _recapture_options()
    view = replace(
        view, visible_fen="8/8/8/8/8/2P5/5B2/R2RK3 w - - 0 1", legal_actions=("d1d4", "c3d4", "f2d4")
    )
    rook, pawn, bishop = view.legal_actions
    scores = {
        rook: scores[rook],
        pawn: replace(scores["f3d4"], uci=pawn),
        bishop: replace(scores["f3d4"], uci=bishop),
    }
    assert _plan(view, scores) == (rook, pawn, bishop)
    yes = {"actor": "self", "kind": "status", "message": "Has pawn capture"}
    assert _plan(replace(view, referee_log=(view.referee_log[0], yes)), scores) == (pawn, rook, bishop)


def test_cincinnati_retains_a_selected_promotion_and_skips_unavailable_minor_moves():
    view, scores = _recapture_options()
    first = "b7b8q"
    view = replace(
        view, visible_fen="8/1P6/8/8/8/5N2/8/R2QK3 w - - 0 1", legal_actions=(first, "d1d4", "f3d4")
    )
    scores[first] = ActionScore(first, 600)
    assert _plan(view, scores) == view.legal_actions
    only_major = replace(view, legal_actions=("d1d4", first))
    assert _plan(only_major, scores) == only_major.legal_actions


def test_zero_search_budget_keeps_static_ranking_after_a_cincinnati_loss():
    view, _ = _recapture_options()
    result = search(view, config=MCTSConfig(time_budget_seconds=0))
    assert result.used_fallback
    assert result.actions == tuple(score.uci for score in ranked_action_scores(view))


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_cincinnati_does_not_leave_an_advanced_queen_for_a_minor_recapture(color):
    view, scores = _recapture_options(color)
    major, _, minor = view.legal_actions
    board = chess.Board(view.visible_fen)
    source = chess.D2 if color else chess.D7
    board.remove_piece_at(chess.parse_square(major[:2]))
    board.set_piece_at(source, chess.Piece(chess.QUEEN, color))
    board.set_piece_at(chess.A2 if color else chess.A7, chess.Piece(chess.ROOK, color))
    advanced = chess.square_name(source) + major[2:]
    view = replace(view, visible_fen=board.fen(), legal_actions=(advanced, minor))
    scores[advanced] = replace(scores.pop(major), uci=advanced)
    assert _plan(view, scores) == view.legal_actions
