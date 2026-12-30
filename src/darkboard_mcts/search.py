"""Search entrypoints for the Darkboard-inspired bot."""

from __future__ import annotations

from dataclasses import replace
import logging

from darkboard_mcts.belief import BeliefState
from darkboard_mcts.evaluation import ranked_action_scores
from darkboard_mcts.evidence import apply_move_result_evidence
from darkboard_mcts.mcts import MCTSConfig, ranked_actions_mcts


logger = logging.getLogger(__name__)


def ranked_actions(belief: BeliefState, *, config: MCTSConfig | None = None) -> tuple[str, ...]:
    """Return MCTS-ranked candidate attempts with deterministic fallback."""

    try:
        return ranked_actions_mcts(belief, config=config)
    except Exception as exc:  # pragma: no cover - defensive runtime fallback
        logger.warning("falling back to deterministic ranking: %s", exc)
        return tuple(score.uci for score in ranked_action_scores(belief))


def choose_action(belief: BeliefState) -> str | None:
    """Choose the first search-ranked action from a belief state."""

    actions = ranked_actions(belief)
    return actions[0] if actions else None


def after_attempt(belief: BeliefState, uci: str, result: dict) -> BeliefState:
    """Condition on a response and retain private rejections for this turn."""
    updated = apply_move_result_evidence(belief, uci=uci, result=result)
    if result.get("move_done"):
        return updated
    rejection = {"actor": "self", "kind": "illegal_move", "move_uci": uci, "move_done": False}
    turns = belief.referee_turns
    if turns:
        turns += ({"white" if belief.color else "black": [rejection]},)
    return replace(
        updated,
        legal_actions=tuple(move for move in belief.legal_actions if move != uci),
        referee_log=belief.referee_log + (rejection,),
        referee_turns=turns,
    )
