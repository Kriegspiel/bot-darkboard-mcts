"""Bounded MCTS over public referee outcome branches."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
import math
import os
import random
import time
from typing import TypeVar

import chess

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evidence import (
    RefereeEvent,
    advance_opponent,
    condition_attempt,
    condition_wild16_capturer,
    last_opponent_move,
)
from darkboard_mcts.king_endgame import rank_king_endgame
from darkboard_mcts.outcome_model import (
    FIRST_RECAPTURE,
    GENERIC_OPPONENT_PIECE_VALUE,
    MIN_CONTROL,
    PIECE_VALUES,
    OutcomeModelWeights,
    check_sources,
    cleared_path,
    control_at,
    estimate_referee_outcome,
    project_move,
)
from darkboard_mcts.planning import apply_priority_plan
from darkboard_mcts.quiescence import exchange_gain
from darkboard_mcts.evaluation import ActionScore
from darkboard_mcts.evaluation import ranked_action_scores


logger = logging.getLogger(__name__)
T = TypeVar("T")

# IJCAI 2009, §4 and Favini §5.7. For subsequent recaptures use
# expected control as in the revised AI 2010 model, §5.2.
CHECK_RESPONSE = 0.30
ORDINARY_CAPTURE = 0.10
CONTINUATION_DISCOUNT = 0.6
MAX_DEPTH = 5


@dataclass(frozen=True)
class MCTSConfig:
    enabled: bool = True
    time_budget_seconds: float = 1.0
    max_iterations: int = 384
    exploration: float = 1.4
    selection_rule: str = "visits"
    seed: int = 0

    @classmethod
    def from_env(cls) -> "MCTSConfig":
        return cls(
            enabled=_bool_env("DARKBOARD_MCTS_ENABLED", True),
            time_budget_seconds=_float_env("DARKBOARD_MCTS_TIME_BUDGET_SECONDS", 1.0, minimum=0.0, maximum=8.0),
            max_iterations=_int_env("DARKBOARD_MCTS_MAX_ITERATIONS", 384, minimum=1),
            exploration=_float_env("DARKBOARD_MCTS_EXPLORATION", 1.4, minimum=0.0, maximum=10.0),
            selection_rule=_selection_rule_env("DARKBOARD_MCTS_SELECTION_RULE", "visits"),
            seed=_int_env("DARKBOARD_MCTS_SEED", 0, minimum=0),
        )


@dataclass(slots=True)
class OpponentOutcomeNode:
    name: str
    probability: float
    value: float
    victim: int | None = None
    recovery: float = 0.0
    continuation: RootNode | None = None
    visits: int = 0

    def backed_value(self) -> float:
        node = self.continuation
        # A searched reply supersedes the static exchange on this branch.
        if node is not None and node.visits:
            discount = 1.0 if self.name == "retry" else CONTINUATION_DISCOUNT
            return self.value + discount * node.best_value
        return self.value + self.recovery


@dataclass(slots=True)
class OwnOutcomeNode:
    name: str
    probability: float
    value: float
    opponent_outcomes: dict[str, OpponentOutcomeNode] = field(default_factory=dict)
    visits: int = 0


@dataclass(slots=True)
class ActionNode:
    uci: str
    prior_score: ActionScore
    own_outcomes: dict[str, OwnOutcomeNode]
    visits: int = 0
    value: float = 0.0


@dataclass(slots=True)
class RootNode:
    """A decision with a player projection. Inner actions are expanded lazily."""

    children: dict[str, ActionNode]
    visits: int = 0
    belief: BeliefState | None = None
    board: chess.Board | None = None
    pending: list[chess.Move] = field(default_factory=list)
    best_value: float = 0.0
    last_capture: int | None = None


@dataclass(frozen=True)
class MCTSResult:
    actions: tuple[str, ...]
    root: RootNode
    iterations: int
    elapsed_seconds: float
    selection_rule: str
    used_fallback: bool = False
    used_endgame: bool = False


def ranked_actions_mcts(belief: BeliefState, *, config: MCTSConfig | None = None) -> tuple[str, ...]:
    return search(belief, config=config).actions


def search(belief: BeliefState, *, config: MCTSConfig | None = None) -> MCTSResult:
    config = config or MCTSConfig.from_env()
    started = time.monotonic()
    deadline = started + config.time_budget_seconds
    belief = condition_wild16_capturer(belief)
    scores = ranked_action_scores(belief)
    actions = tuple(score.uci for score in scores)
    root = RootNode({})

    def result(order, *, fallback=False, endgame=False):
        return MCTSResult(
            order, root, root.visits, time.monotonic() - started, config.selection_rule, fallback, endgame
        )

    if not config.enabled or not actions or time.monotonic() >= deadline or not belief.visible_fen:
        return result(actions, fallback=True)
    try:
        board = chess.Board(belief.visible_fen)
        board.turn = belief.color
        ending = rank_king_endgame(belief, actions, deadline=deadline)
        if ending:
            return result(ending, endgame=True)
        root = build_root(scores, typed_captures=belief.ruleset != "berkeley")
        root.belief = replace(belief, legal_actions=actions)
        root.board = board
        last = last_opponent_move(belief)
        root.last_capture = last.capture_square if last else None
        rng = random.Random(config.seed)
        weights = OutcomeModelWeights.from_env()
        cutoff = deadline - min(0.015, config.time_budget_seconds * 0.08)
        while root.visits < config.max_iterations and time.monotonic() < cutoff:
            _visit(root, config, rng, weights, depth=0)
        if not root.visits:
            return result(actions, fallback=True)

        ranked = _rank_actions(root, config)
        backed = {
            uci: replace(node.prior_score, score=node.value) for uci, node in root.children.items() if node.visits
        }
        ranked = apply_priority_plan(belief, ranked, backed, deadline=deadline)
        logger.debug("mcts iterations=%s value=%.2f order=%s", root.visits, root.best_value, ranked)
        return result(ranked)
    except Exception:  # pragma: no cover - keep the bot available if search fails
        logger.exception("MCTS failed, falling back to the static ranking")
        return result(actions, fallback=True)


def build_root(scores: tuple[ActionScore, ...], *, typed_captures: bool = True) -> RootNode:
    return RootNode({score.uci: _action_node(score, typed_captures=typed_captures) for score in scores})


def _action_node(score: ActionScore, *, typed_captures: bool = True) -> ActionNode:
    """Partition own messages. A check may accompany either capture class."""
    legal = _clamp(score.legal_probability)
    check = _clamp(score.check_probability)
    capture = _clamp(score.capture_probability)
    pawn = min(capture, _clamp(score.pawn_capture_probability))
    capture_reward = score.piece_reward
    if not typed_captures and capture:
        # Berkeley gives a single observation. Keep the expected gain, but
        # never let a continuation condition on which hidden victim was taken.
        capture_reward = (pawn * score.pawn_reward + (capture - pawn) * score.piece_reward) / capture
        pawn = 0.0
    # Keep the metaposition and strategic priors at the root. Tactical gains
    # and losses are scored on the events where they occur, exactly once.
    base = score.development + score.endgame_urgency + score.decision_adjustment
    if legal:
        # These two priors are already weighted by acceptance in the fallback.
        base += (score.metaposition_adjustment + score.promotion_race_bonus) / legal
    branches = {}
    if legal < 1:
        branches["illegal"] = OwnOutcomeNode(
            "illegal",
            1 - legal,
            score.decision_adjustment - score.illegal_cost,
            {"retry": OpponentOutcomeNode("retry", 1.0, 0.0)},
        )
    for kind, mass, reward in (
        ("quiet", 1 - capture, 0.0),
        ("pawn_capture", pawn, score.pawn_reward),
        ("capture", capture - pawn, capture_reward),
    ):
        for checking, fraction in ((False, 1 - check), (True, check)):
            probability = legal * mass * fraction
            if probability <= 0:
                continue
            name = kind if not checking else ("check" if kind == "quiet" else kind + "_check")
            value = base + reward + (score.check_reward if checking else 0.0)
            if name == "quiet":
                # Wild 16 explicitly prices this risk in the reply distribution.
                value += score.quiet_pawn_prior
            branches[name] = OwnOutcomeNode(name, probability, value)
    return ActionNode(score.uci, score, branches, value=score.score)


def _expand(node: RootNode, action: ActionNode) -> None:
    """Compute the complete one-step expectation once, before any sampling."""
    board, belief = node.board, node.belief
    move = chess.Move.from_uci(action.uci)
    if action.prior_score.legal_probability <= 0:
        return
    after = project_move(board, move)
    conditioned = cleared_path(belief, board, move)
    checkers = check_sources(conditioned, board, after, move) if action.prior_score.check_probability else {}
    risks = {}
    for square in chess.scan_forward(after.occupied_co[belief.color] & ~after.kings):
        control = control_at(conditioned, after, square)
        if after.attackers_mask(belief.color, square):
            # A king can never take a protected piece.
            control -= sum(conditioned.opponent_king[s] for s in chess.scan_forward(chess.BB_KING_ATTACKS[square]))
        if control > MIN_CONTROL:
            risks[square] = (
                control,
                PIECE_VALUES[after.piece_type_at(square)],
                exchange_gain(conditioned, after, square, control),
            )
    for own in action.own_outcomes.values():
        if own.name == "illegal":
            continue
        priority = {}
        pawn_reply = 0.0
        if "capture" in own.name and move.to_square in risks:
            pressure = risks[move.to_square][0]
            priority[move.to_square] = (
                min(1.0, pressure + action.prior_score.extra_retaliation_probability)
                if move.to_square == node.last_capture
                else FIRST_RECAPTURE
            )
        elif "check" in own.name:
            total_checks = sum(checkers.values())
            priority = {sq: CHECK_RESPONSE * mass / total_checks for sq, mass in checkers.items() if sq in risks}
        elif own.name == "quiet" and belief.ruleset == "wild16" and move.to_square in risks:
            # IJCAI 2007 §3.1 predicts a pawn try against the newly moved man.
            # Estimate at least one direct route from the conditioned pawn map.
            sources = chess.BB_PAWN_ATTACKS[belief.color][move.to_square]
            no_pawn = math.prod(1 - conditioned.opponent_pawns[sq] for sq in chess.scan_forward(sources))
            pawn_reply = FIRST_RECAPTURE * (1 - no_pawn)
        # Priority targets get their specified rate. If that response fails,
        # the ordinary budget is shared among the remaining exposed men.
        remaining = 1 - sum(priority.values()) - pawn_reply
        total = sum(risk[0] for sq, risk in risks.items() if sq not in priority)
        ordinary = remaining * ORDINARY_CAPTURE if total else 0.0
        for victim, (pressure, cost, gain) in risks.items():
            probability = priority[victim] if victim in priority else ordinary * pressure / total
            if pawn_reply and victim == move.to_square:
                # The referee reports the same victim for an ordinary capture.
                # Merge both causes before selecting or backing up a reply.
                probability += pawn_reply
                if gain:
                    gain = exchange_gain(conditioned, after, victim, pressure, pawn_reply=pawn_reply / probability)
            if probability > 0:
                name = "capture_" + chess.square_name(victim)
                own.opponent_outcomes[name] = OpponentOutcomeNode(name, probability, -cost, victim, gain)
        quiet = remaining - ordinary
        if quiet > 0:
            own.opponent_outcomes["quiet"] = OpponentOutcomeNode("quiet", quiet, 0.0)


def _future_moves(belief: BeliefState, board: chess.Board, last_capture: int | None) -> list[chess.Move]:
    """Generate hypothetical attempts only. The API supplies every root action."""
    moves = list(board.generate_pseudo_legal_moves())
    # python-chess cannot see the opposing targets on a player projection.
    for source in chess.scan_forward(board.pawns & board.occupied_co[belief.color]):
        for target in chess.scan_forward(chess.BB_PAWN_ATTACKS[belief.color][source] & ~board.occupied):
            if target != last_capture and not (belief.opponent_pawns[target] + belief.opponent_pieces[target]):
                continue
            promotions = (
                (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT) if target < 8 or target >= 56 else (None,)
            )
            moves.extend(chess.Move(source, target, promotion) for promotion in promotions)

    def priority(move):
        target = move.to_square
        pawn = board.piece_type_at(move.from_square) == chess.PAWN
        straight = pawn and chess.square_file(move.from_square) == chess.square_file(target)
        gain = (
            0
            if straight
            else (
                PIECE_VALUES[chess.PAWN] * belief.opponent_pawns[target]
                + GENERIC_OPPONENT_PIECE_VALUE * belief.opponent_pieces[target]
            )
        )
        return (target == last_capture and not straight, PIECE_VALUES.get(move.promotion, 0) + gain, pawn)

    return sorted(moves, key=priority)


def _successor(node: RootNode, action: ActionNode, own: OwnOutcomeNode, reply: OpponentOutcomeNode) -> RootNode:
    board, belief = node.board, node.belief
    move = chess.Move.from_uci(action.uci)
    captured = "capture" in own.name
    event = RefereeEvent(
        ours=True,
        move_done=own.name != "illegal",
        uci=action.uci,
        capture_square=move.to_square if captured else None,
        captured_kind=(
            ("PAWN" if own.name.startswith("pawn") else "PIECE") if captured and belief.ruleset != "berkeley" else None
        ),
        checks=("CHECK",) if "check" in own.name else (),
    )
    updated = condition_attempt(belief, board, action.uci, event)
    if not event.move_done:
        # No opponent turn, no invented actions, and no second attempt of the
        # same rejected move, even after multiple consecutive failures.
        remaining = tuple(uci for uci in belief.legal_actions if uci != action.uci)
        pending = [chess.Move.from_uci(uci) for uci in reversed(remaining)]
        updated = replace(updated, legal_actions=remaining)
        return RootNode({}, belief=updated, board=board, pending=pending, last_capture=node.last_capture)

    after = project_move(board, move)
    if reply.victim is not None:
        after.remove_piece_at(reply.victim)
    updated = advance_opponent(updated, after, capture_square=reply.victim)
    pending = _future_moves(updated, after, reply.victim)
    updated = replace(
        updated,
        visible_fen=after.fen(),
        ply=belief.ply + 2,
        legal_actions=tuple(m.uci() for m in reversed(pending)),
        referee_log=(),
        referee_turns=(),
    )
    return RootNode({}, belief=updated, board=after, pending=pending, last_capture=reply.victim)


def _inner_action(node: RootNode, weights: OutcomeModelWeights) -> ActionNode:
    move = node.pending.pop()
    piece = node.board.piece_at(move.from_square)
    outcome = estimate_referee_outcome(
        node.belief, board=node.board, move=move, piece=piece, latest_capture_square=node.last_capture
    )
    score = ActionScore(
        uci=move.uci(),
        score=0.0,
        legal_probability=outcome.legal_probability,
        capture_probability=outcome.capture_probability,
        pawn_capture_probability=outcome.pawn_capture_probability,
        check_probability=outcome.check_probability,
        check_reward=weights.check_pressure,
        pawn_reward=PIECE_VALUES[chess.PAWN] * weights.capture_value_scale,
        piece_reward=GENERIC_OPPONENT_PIECE_VALUE * weights.capture_value_scale,
        illegal_cost=weights.illegal_attempt_penalty,
        development=PIECE_VALUES[move.promotion] - PIECE_VALUES[chess.PAWN] if move.promotion else 0.0,
    )
    action = _action_node(score, typed_captures=node.belief.ruleset != "berkeley")
    node.children[action.uci] = action
    return action


def _select_action(node: RootNode, config: MCTSConfig, weights: OutcomeModelWeights) -> ActionNode:
    if node.pending:
        return _inner_action(node, weights)
    for child in node.children.values():
        if not child.visits:
            return child
    exploration = config.exploration * math.sqrt(math.log(max(2, node.visits)))
    return max(
        node.children.values(),
        key=lambda child: child.value / PIECE_VALUES[chess.PAWN] + exploration / math.sqrt(child.visits),
    )


def _visit(node: RootNode, config: MCTSConfig, rng: random.Random, weights: OutcomeModelWeights, depth: int) -> None:
    action = _select_action(node, config, weights)
    if not action.visits:
        _expand(node, action)
    elif depth < MAX_DEPTH:
        # Randomness selects where to spend the next expansion, never the
        # value of a leaf. There is no hidden opposing move to choose here.
        own = _weighted_choice(action.own_outcomes, rng=rng)
        reply = _weighted_choice(own.opponent_outcomes, rng=rng)
        own.visits += 1
        reply.visits += 1
        if reply.continuation is None:
            reply.continuation = _successor(node, action, own, reply)
        child = reply.continuation
        if child.pending or child.children:
            _visit(child, config, rng, weights, depth + 1)

    node.visits += 1
    action.visits += 1
    action.value = sum(
        own.probability * (own.value + sum(r.probability * r.backed_value() for r in own.opponent_outcomes.values()))
        for own in action.own_outcomes.values()
    )
    node.best_value = max(child.value for child in node.children.values() if child.visits)


def _rank_actions(node: RootNode, config: MCTSConfig) -> tuple[str, ...]:
    def key(child):
        primary = (child.value, child.visits) if config.selection_rule == "value" else (child.visits, child.value)
        return (bool(child.visits), *primary, child.prior_score.score)

    return tuple(child.uci for child in sorted(node.children.values(), key=key, reverse=True))


def _weighted_choice(branches: dict[str, T], *, rng: random.Random) -> T:
    threshold = rng.random()
    for branch in branches.values():
        threshold -= branch.probability
        if threshold < 0:
            return branch
    return next(reversed(branches.values()))  # tolerate rounding at 1.0


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _int_env(name: str, default: int, *, minimum: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _float_env(name: str, default: float, *, minimum: float, maximum: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return min(maximum, max(minimum, float(raw)))
    except ValueError:
        return default


def _selection_rule_env(name: str, default: str) -> str:
    raw = os.environ.get(name, default).strip().lower()
    return raw if raw in {"visits", "value"} else default


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))
