"""One-move public referee outcome model for Darkboard-style scoring."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from os import environ

import chess

from darkboard_mcts.belief import BeliefState


PIECE_VALUES = {
    chess.PAWN: 100.0,
    chess.KNIGHT: 320.0,
    chess.BISHOP: 330.0,
    chess.ROOK: 500.0,
    chess.QUEEN: 900.0,
    chess.KING: 0.0,
}
GENERIC_OPPONENT_PIECE_VALUE = 360.0
# Ciancarini & Favini, IJCAI 2009 §4. Only used with a possible attacker.
FIRST_RECAPTURE = 0.99
MIN_CONTROL = 1e-12
WEIGHT_ENV_PREFIX = "DARKBOARD_MODEL_"


@dataclass(frozen=True)
class OutcomeModelWeights:
    """Tunable scoring weights around the public referee outcome model."""

    capture_value_scale: float = 1.0
    check_pressure: float = 180.0
    recapture_bonus: float = 260.0
    illegal_attempt_penalty: float = 90.0
    safety_penalty_scale: float = 0.28
    checking_piece_vulnerability_scale: float = 0.16
    development_scale: float = 1.0
    legal_development_floor: float = 0.35

    @classmethod
    def from_env(cls) -> "OutcomeModelWeights":
        values: dict[str, float] = {}
        for field in fields(cls):
            raw = environ.get(f"{WEIGHT_ENV_PREFIX}{field.name.upper()}")
            if raw is None:
                continue
            try:
                values[field.name] = float(raw)
            except ValueError:
                continue
        return cls(**values)


@dataclass(frozen=True)
class RefereeOutcomeEstimate:
    """Capture and check probabilities are conditional on a successful attempt.

    A pawn diagonal can be unlikely to succeed, but if accepted always takes
    something. Applying its occupancy twice would systematically undervalue it.
    """

    legal_probability: float
    path_block_probability: float
    king_safety_risk: float
    target_occupancy_probability: float
    pawn_capture_probability: float
    piece_capture_probability: float
    capture_probability: float
    expected_capture_value: float
    check_probability: float
    recapture_probability: float
    exposed_piece_capture_probability: float
    checking_piece_vulnerability: float

    @property
    def illegal_probability(self) -> float:
        return 1.0 - self.legal_probability


def estimate_referee_outcome(
    belief: BeliefState,
    *,
    board: chess.Board,
    move: chess.Move,
    piece: chess.Piece,
    latest_capture_square: chess.Square | None = None,
    confirmed_pawn_capture: bool = False,
) -> RefereeOutcomeEstimate:
    """Estimate public referee outcomes for one possible attempt."""

    target = move.to_square
    pawn = piece.piece_type == chess.PAWN
    straight = pawn and chess.square_file(move.from_square) == chess.square_file(target)
    require_empty = straight or board.is_castling(move)
    path_block = 1.0 - path_clear_probability(belief, travel_path(move, piece.piece_type))
    king = _clamp_probability(belief.opponent_king[target])
    pw = _clamp_probability(belief.opponent_pawns[target])
    pc = _clamp_probability(belief.opponent_pieces[target])
    occupancy = min(1.0, pw + pc + king)
    recapturing = not require_empty and target == latest_capture_square
    if recapturing and not belief.observed_referee_log_size and not any(belief.opponent_pawns + belief.opponent_pieces):
        # Older API snapshots can contain an announcement but no updated map.
        pc = 0.75 * (1.0 - king) - pw

    projected = project_move(board, move)
    conditioned = cleared_path(belief, board, move)
    exposure = min(1.0, control_at(conditioned, projected, target))
    pin = _pin_risk(conditioned, board, projected, move, piece, exposure)
    clear = 1.0 - path_block
    if require_empty:
        legal = clear * (1.0 - occupancy)
        pw = pc = 0.0
    elif pawn:
        legal = clear * min(pw + pc, 1.0 - king)
        if legal > 0:
            pw, pc = pw / (pw + pc), pc / (pw + pc)
        else:
            pw = pc = 0.0
    else:
        legal = clear * (1.0 - king)
        if legal > 0:
            # Given legality the target cannot hold the opposing king.
            denominator = max(pw + pc, 1.0 - king)
            pw, pc = pw / denominator, pc / denominator
        elif king >= 1:
            pw = pc = 0.0
    legal = _clamp_probability(legal - pin)
    if confirmed_pawn_capture and pawn and not straight:
        # The public count can resolve a previously ambiguous route,
        # including an en passant target with zero prior occupancy.
        legal = 1.0
        pin = 0.0
        if not (pw + pc):
            pw = 1.0
    expected = pw * PIECE_VALUES[chess.PAWN] + pc * GENERIC_OPPONENT_PIECE_VALUE
    if straight:
        expected = -occupancy * 80.0
    check = sum(check_sources(conditioned, board, projected, move).values())
    if piece.piece_type == chess.KING:
        # King safety is already accounted for by legality. The king is never a victim.
        exposure = 0.0
    return RefereeOutcomeEstimate(
        legal_probability=legal,
        path_block_probability=path_block,
        king_safety_risk=pin,
        target_occupancy_probability=occupancy,
        pawn_capture_probability=pw,
        piece_capture_probability=pc,
        capture_probability=min(1.0, pw + pc),
        expected_capture_value=expected,
        check_probability=min(1.0, check),
        recapture_probability=min(1.0, pw + pc) if recapturing else 0.0,
        exposed_piece_capture_probability=exposure,
        checking_piece_vulnerability=check * exposure,
    )


def project_move(board: chess.Board, move: chess.Move) -> chess.Board:
    """Project only the mover's pieces, including rook motion and promotion."""
    projected = board.copy(stack=False)
    # A player FEN omits the opposing army, including en passant information.
    # push() would otherwise infer an en passant victim from that empty square.
    projected.ep_square = None
    color = board.color_at(move.from_square)
    if color is None:
        raise ValueError("missing mover on player projection")
    projected.turn = color
    projected.push(move)
    projected.turn = color
    projected.ep_square = None
    return projected


def _rays(source: int) -> tuple[tuple[int, ...], ...]:
    rays = []
    for df, dr in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        f, r = chess.square_file(source) + df, chess.square_rank(source) + dr
        ray = []
        while 0 <= f < 8 and 0 <= r < 8:
            ray.append(chess.square(f, r))
            f, r = f + df, r + dr
        if ray:
            rays.append(tuple(ray))
    return tuple(rays)


RAYS = tuple(_rays(sq) for sq in chess.SQUARES)


def _empty(belief: BeliefState, sq: int) -> float:
    return max(0.0, 1.0 - belief.opponent_pawns[sq] - belief.opponent_pieces[sq] - belief.opponent_king[sq])


def travel_path(move: chess.Move, piece_type: int) -> int:
    """Required clear squares other than the landing square."""
    if piece_type == chess.KING and abs(move.from_square - move.to_square) == 2:
        rook = (move.from_square & 56) + (7 if move.to_square > move.from_square else 0)
        return chess.between(move.from_square, rook) & ~chess.BB_SQUARES[move.to_square]
    return chess.between(move.from_square, move.to_square)


def cleared_path(belief: BeliefState, board: chess.Board, move: chess.Move) -> BeliefState:
    """Local attack map conditional on a successful move, before the reply.

    This temporary mask is only for evaluating attacks. For persistent or
    simulated decisions condition_attempt also reconciles the material totals.
    """
    mask = travel_path(move, board.piece_type_at(move.from_square)) | chess.BB_SQUARES[move.to_square]
    cleared = tuple(chess.scan_forward(mask))
    if all(_empty(belief, sq) == 1.0 for sq in cleared):
        return belief

    def without(row):
        values = list(row)
        for square in cleared:
            values[square] = 0.0
        return tuple(values)

    return replace(
        belief,
        opponent_king=without(belief.opponent_king),
        opponent_pawns=without(belief.opponent_pawns),
        opponent_pieces=without(belief.opponent_pieces),
    )


def path_clear_probability(belief: BeliefState, path: chess.Bitboard) -> float:
    """Estimate vacancy along a ray already free of visible blockers."""
    clear = 1.0
    for sq in chess.scan_forward(path):
        clear *= _empty(belief, sq)
    return clear


def control_at(belief: BeliefState, board: chess.Board, target: int) -> float:
    """Expected number of attackers, following Ciancarini & Favini §5.2.

    Reverse the pawn direction to find sources. Known men stop a ray and
    uncertain ones attenuate everything behind them. Do not cap counts here.
    """
    control = sum(belief.opponent_king[s] for s in chess.scan_forward(chess.BB_KING_ATTACKS[target]))
    control += sum(belief.opponent_pawns[s] for s in chess.scan_forward(chess.BB_PAWN_ATTACKS[belief.color][target]))
    control += (2 / 7) * sum(belief.opponent_pieces[s] for s in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[target]))
    for ray in RAYS[target]:
        clear = 1.0
        for sq in ray:
            if board.occupied & chess.BB_SQUARES[sq]:
                break
            control += clear * (3 / 7) * belief.opponent_pieces[sq]
            clear *= _empty(belief, sq)
            if not clear:
                break
    return control


def _pin_risk(belief, board, projected, move, piece, exposure):
    if piece.piece_type == chess.KING:
        if abs(move.to_square - move.from_square) == 2:
            passed = (move.to_square + move.from_square) // 2
            transit = board.copy(stack=False)
            transit.remove_piece_at(move.from_square)
            exposure = max(exposure, control_at(belief, transit, passed), control_at(belief, board, move.from_square))
        return min(1.0, exposure)
    king = board.king(belief.color)
    if king is None:
        return 0.0
    # Only the ray uncovered by removing this particular man can create a pin.
    ray = chess.ray(king, move.from_square)
    if not ray or chess.between(king, move.from_square) & board.occupied:
        return 0.0
    delta = (move.from_square - king) // chess.square_distance(king, move.from_square)
    clear, risk = 1.0, 0.0
    for i in range(1, 8):
        sq = king + delta * i
        if not 0 <= sq < 64 or not ray & chess.BB_SQUARES[sq] or projected.piece_at(sq):
            break
        if chess.square_distance(king, sq) > chess.square_distance(king, move.from_square):
            risk += clear * (3 / 7) * belief.opponent_pieces[sq]
        clear *= _empty(belief, sq)
    return min(1.0, risk)


def check_sources(
    belief: BeliefState, board: chess.Board, projected: chess.Board, move: chess.Move
) -> dict[int, float]:
    """Mass of newly checked king locations, attributed to their checker."""
    # A check can also come from a slider uncovered by the departing man,
    # or the rook in castling. A king can never give a legal contact check.
    sources = projected.occupied & ~board.occupied
    sliders = board.rooks | board.bishops | board.queens
    sources |= board.attackers_mask(belief.color, move.from_square) & sliders
    sources &= projected.occupied_co[belief.color] & ~projected.kings
    sources_by_king = {}
    for source in chess.scan_forward(sources):
        attacks = projected.attacks_mask(source)
        if source != move.to_square and board.piece_at(source):
            attacks &= ~board.attacks_mask(source)
        for sq in chess.scan_forward(attacks & ~projected.occupied):
            if not belief.opponent_king[sq]:
                continue
            path = chess.between(source, sq)
            # A retreat cannot check through the mover's old square. Any
            # intervening man that shielded the king must still be there.
            if source == move.to_square and path & chess.BB_SQUARES[move.from_square] & sliders:
                continue
            clear = 1.0
            for blocker in chess.scan_forward(path):
                clear *= _empty(belief, blocker)
            mass = clear * belief.opponent_king[sq]
            if mass and (sq not in sources_by_king or mass > sources_by_king[sq][1]):
                sources_by_king[sq] = source, mass
    # A discovered double check still checks a single opposing king.
    checks = {}
    for source, mass in sources_by_king.values():
        checks[source] = checks.get(source, 0.0) + mass
    return checks


def _clamp_probability(value: float) -> float:
    return min(1.0, max(0.0, value))
