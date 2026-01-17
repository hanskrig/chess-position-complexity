import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Literal

import chess
import chess.engine


# -------------------------
# Softmax / Entropy
# -------------------------

def softmax(logits: List[float], temperature: float = 1.0) -> List[float]:
    if not logits:
        return []
    t = max(temperature, 1e-9)
    scaled = [x / t for x in logits]
    m = max(scaled)
    # Stable softmax: subtract max before exp to avoid overflow.
    # exps_from_scaled() already performs exp(x - m).
    exps = exps_from_scaled(scaled, m)
    s = sum(exps)
    return [e / s for e in exps]


def exps_from_scaled(scaled: List[float], m: float) -> List[float]:
    return [math.exp(x - m) for x in scaled]


def shannon_entropy(probs: List[float], normalize: bool = True) -> float:
    if not probs or len(probs) == 1:
        return 0.0
    h = 0.0
    for p in probs:
        if p > 0:
            h -= p * math.log(p)
    if normalize:
        h /= math.log(len(probs))
    return h


def analyse_list(engine, board, limit, multipv: int) -> List[dict]:
    info = engine.analyse(board, limit, multipv=multipv)
    return info if isinstance(info, list) else [info]


# -------------------------
# Score conversions (root POV)
# -------------------------

def score_to_key_cp_root_pov(score: chess.engine.Score, root_turn: bool) -> float:
    pov = score.pov(root_turn)
    if pov.is_mate():
        m = pov.mate()
        if m is None:
            return 0.0
        return (1e9 - abs(m) * 1e6) if m > 0 else (-1e9 + abs(m) * 1e6)
    cp = pov.score(mate_score=100000) or 0
    return float(cp)


def score_to_str_pawns_root_pov(score: chess.engine.Score, root_turn: bool) -> str:
    pov = score.pov(root_turn)
    if pov.is_mate():
        m = pov.mate()
        return f"M#{m:+d}" if m is not None else "M#?"
    cp = pov.score(mate_score=100000) or 0
    return f"{cp/100:+.2f}"


# -------------------------
# Cached engine wrapper
# -------------------------

class CachedStockfish:
    def __init__(self, engine: chess.engine.SimpleEngine, Sdepth: int, Kmoves: int, root_turn: bool):
        self.engine = engine
        self.Sdepth = Sdepth
        self.Kmoves = Kmoves
        self.root_turn = root_turn
        self.limit = chess.engine.Limit(depth=Sdepth)

        self._top_moves_cache: Dict[str, List[chess.Move]] = {}
        self._best_reply_cache: Dict[str, Optional[chess.Move]] = {}
        self._best_eval_cache: Dict[str, float] = {}
        self._move_entropy_cache: Dict[str, float] = {}

    def top_k_moves(self, board: chess.Board) -> List[chess.Move]:
        fen = board.fen()
        if fen in self._top_moves_cache:
            return self._top_moves_cache[fen]

        info_list = analyse_list(self.engine, board, self.limit, multipv=self.Kmoves)

        scored: List[Tuple[float, chess.Move]] = []
        for d in info_list:
            pv = d.get("pv", [])
            if not pv:
                continue
            mv = pv[0]
            key = score_to_key_cp_root_pov(d["score"], self.root_turn)
            scored.append((key, mv))

        scored.sort(key=lambda x: x[0], reverse=True)
        moves = [mv for _, mv in scored][: self.Kmoves]

        self._top_moves_cache[fen] = moves
        return moves

    def best_reply(self, board: chess.Board) -> Optional[chess.Move]:
        fen = board.fen()
        if fen in self._best_reply_cache:
            return self._best_reply_cache[fen]

        info_list = analyse_list(self.engine, board, self.limit, multipv=1)
        pv = info_list[0].get("pv", [])
        mv = pv[0] if pv else None

        self._best_reply_cache[fen] = mv
        return mv

    def best_eval_key(self, board: chess.Board) -> float:
        fen = board.fen()
        if fen in self._best_eval_cache:
            return self._best_eval_cache[fen]

        info_list = analyse_list(self.engine, board, self.limit, multipv=1)
        key = score_to_key_cp_root_pov(info_list[0]["score"], self.root_turn)
        self._best_eval_cache[fen] = key
        return key

    def move_entropy_here(self, board: chess.Board, temperature_pawns: float, normalize: bool) -> float:
        """
        Entropy of top-K moves at this position, based on MultiPV score softmax.
        Root POV, logits in pawns.
        """
        fen = board.fen()
        cache_key = f"{fen}|T={temperature_pawns}|N={int(normalize)}"
        if cache_key in self._move_entropy_cache:
            return self._move_entropy_cache[cache_key]

        info_list = analyse_list(self.engine, board, self.limit, multipv=self.Kmoves)
        logits_pawns: List[float] = []
        for d in info_list:
            pv = d.get("pv", [])
            if not pv:
                continue
            key_cp = score_to_key_cp_root_pov(d["score"], self.root_turn)
            logits_pawns.append(key_cp / 100.0)

        probs = softmax(logits_pawns, temperature=temperature_pawns)
        H = shannon_entropy(probs, normalize=normalize)

        self._move_entropy_cache[cache_key] = H
        return H


# -------------------------
# Output structures
# -------------------------

@dataclass
class FirstMoveDepthEntropies:
    m1_uci: str
    m1_eval_pawns: str
    leaf_entropies: List[float]  # depths 2..Mdepth


LeafEntropyMode = Literal["eval", "last_entropy"]


def entropies_by_depth(
    fen: str,
    Kmoves: int = 10,
    Mdepth: int = 4,
    Sdepth: int = 16,
    cores: int = 4,
    hash_mb: int = 256,
    temp_root_pawns: float = 0.25,
    temp_leaf: float = 50.0,
    temp_leaf_last_entropy_pawns: float = 0.25,
    normalize_entropy: bool = True,
    leaf_entropy_mode: LeafEntropyMode = "eval",
    print_results: bool = True,
    stockfish_path: str = r"stockfish-windows-x86-64-avx2\stockfish\stockfish.exe",
) -> Tuple[float, List[FirstMoveDepthEntropies]]:
    """Compute root entropy H0 and per-first-move leaf entropies.

    Conventions (matches your older M/K rollout notation):
    - H0: entropy of the root top-K moves.
    - For each chosen first move m1, define depth d as the total number of YOUR moves made from the root.
      After each YOUR move, we apply one engine best reply.

    Therefore:
    - d = 1  -> one leaf (after m1 + reply), leaf entropy is 0 and is not reported.
    - d = 2  -> K leaves (your 2nd move top-K + replies), leaf entropy is computed.
    - ...
    We return leaf entropies for d = 2..Mdepth inclusive (length Mdepth-1).
    """

    if Mdepth < 1:
        raise ValueError("Mdepth must be >= 1")

    root_board = chess.Board(fen)
    root_turn = root_board.turn

    with chess.engine.SimpleEngine.popen_uci([stockfish_path]) as engine:
        engine.configure({"Threads": int(cores), "Hash": int(hash_mb)})
        csf = CachedStockfish(engine, Sdepth=Sdepth, Kmoves=Kmoves, root_turn=root_turn)

        # Root entropy over top-K moves
        H0 = csf.move_entropy_here(root_board, temperature_pawns=temp_root_pawns, normalize=normalize_entropy)

        # Root top-K first moves with preserved eval strings (root POV)
        info0 = analyse_list(engine, root_board, csf.limit, multipv=Kmoves)
        tmp: List[Tuple[float, chess.Move, str]] = []
        for dct in info0:
            pv = dct.get("pv", [])
            if not pv:
                continue
            mv = pv[0]
            key_cp = score_to_key_cp_root_pov(dct["score"], root_turn)
            eval_str = score_to_str_pawns_root_pov(dct["score"], root_turn)
            tmp.append((key_cp, mv, eval_str))
        tmp.sort(key=lambda x: x[0], reverse=True)
        tmp = tmp[:Kmoves]

        results: List[FirstMoveDepthEntropies] = []

        for _key_cp, m1, m1_eval_str in tmp:
            # Start from the state after m1 and opponent best reply
            b = root_board.copy()
            b.push(m1)
            opp = csf.best_reply(b)
            if opp is not None:
                b.push(opp)

            leaves: List[str] = [b.fen()]  # depth d=1 (one leaf)
            leaf_entropies: List[float] = []

            # For d = 2..Mdepth: expand once, then compute leaf entropy
            for d in range(2, Mdepth + 1):
                # Expand: one of YOUR moves (top-K) + opponent best reply
                next_leaves: List[str] = []
                for lf_fen in leaves:
                    bb = chess.Board(lf_fen)
                    if bb.is_game_over():
                        # Terminal positions: keep as-is (no children)
                        next_leaves.append(lf_fen)
                        continue

                    for mv in csf.top_k_moves(bb):
                        b2 = bb.copy()
                        b2.push(mv)
                        rr = csf.best_reply(b2)
                        if rr is not None:
                            b2.push(rr)
                        next_leaves.append(b2.fen())

                leaves = next_leaves

                # Compute leaf "logits" (eval or last-entropy) on the expanded leaves
                leaf_values: List[float] = []
                for lf_fen in leaves:
                    bb = chess.Board(lf_fen)
                    if leaf_entropy_mode == "eval":
                        leaf_values.append(csf.best_eval_key(bb))
                    else:
                        leaf_values.append(
                            csf.move_entropy_here(
                                bb,
                                temperature_pawns=temp_leaf_last_entropy_pawns,
                                normalize=True,
                            )
                        )

                # Note: if leaves collapses to length 1, entropy is 0 by definition
                probs = softmax(leaf_values, temperature=temp_leaf)
                H_leaf = shannon_entropy(probs, normalize=normalize_entropy)
                leaf_entropies.append(H_leaf)

            results.append(
                FirstMoveDepthEntropies(
                    m1_uci=m1.uci(),
                    m1_eval_pawns=m1_eval_str,
                    leaf_entropies=leaf_entropies,  # d=2..Mdepth
                )
            )

    # Print results
    if print_results:
        print(f"\nFEN: {fen}")
        print(f"Entropy for: Kmoves={Kmoves}, Mdepth={Mdepth}, temp={temp_leaf}")
        print(f"Engine: Sdepth={Sdepth}, Threads={cores}, Hash={hash_mb}MB")
        print(f"H0 (root move entropy) = {H0:.4f}")

        header = ["m1", "eval_m1(p)"] + [f"H@{d}" for d in range(2, Mdepth + 1)]
        print(" | ".join(f"{h:>10s}" for h in header))
        print("-" * (13 * len(header)))

        for r in results:
            vals = [r.m1_uci, r.m1_eval_pawns] + [f"{x:.4f}" for x in r.leaf_entropies]
            print(" | ".join(f"{v:>10s}" for v in vals))

    return H0, results


def entropy_at_single_depth(
    fen: str,
    target_depth: int,
    Kmoves: int = 10,
    Sdepth: int = 16,
    cores: int = 4,
    hash_mb: int = 256,
    temp_root_pawns: float = 0.25,
    temp_leaf: float = 50.0,
    temp_leaf_last_entropy_pawns: float = 0.25,
    normalize_entropy: bool = True,
    leaf_entropy_mode: LeafEntropyMode = "eval",
    stockfish_path: str = r"stockfish-windows-x86-64-avx2\stockfish\stockfish.exe",
) -> Tuple[float, List[Tuple[str, str, float]]]:
    """Compute leaf entropy only at a single rollout depth.

    Depth convention:
    - target_depth counts YOUR moves from the root.
    - After each YOUR move we apply one engine best reply.

    So:
    - target_depth = 1  -> one leaf; leaf entropy = 0 (not meaningful)
    - target_depth = 2  -> K leaves; entropy computed across them
    - target_depth = d  -> K^(d-1) leaves (worst case)

    Returns (H0, [(m1_uci, m1_eval_pawns, H_leaf@target_depth), ...]).
    """

    if target_depth < 1:
        raise ValueError("target_depth must be >= 1")

    root_board = chess.Board(fen)
    root_turn = root_board.turn

    with chess.engine.SimpleEngine.popen_uci([stockfish_path]) as engine:
        engine.configure({"Threads": int(cores), "Hash": int(hash_mb)})
        csf = CachedStockfish(engine, Sdepth=Sdepth, Kmoves=Kmoves, root_turn=root_turn)

        H0 = csf.move_entropy_here(root_board, temperature_pawns=temp_root_pawns, normalize=normalize_entropy)

        info0 = analyse_list(engine, root_board, csf.limit, multipv=Kmoves)
        tmp: List[Tuple[float, chess.Move, str]] = []
        for dct in info0:
            pv = dct.get("pv", [])
            if not pv:
                continue
            mv = pv[0]
            key_cp = score_to_key_cp_root_pov(dct["score"], root_turn)
            eval_str = score_to_str_pawns_root_pov(dct["score"], root_turn)
            tmp.append((key_cp, mv, eval_str))
        tmp.sort(key=lambda x: x[0], reverse=True)
        tmp = tmp[:Kmoves]

        out: List[Tuple[str, str, float]] = []

        for _key_cp, m1, m1_eval_str in tmp:
            # Start from after m1 and opponent best reply (depth=1)
            b = root_board.copy()
            b.push(m1)
            opp = csf.best_reply(b)
            if opp is not None:
                b.push(opp)

            leaves: List[str] = [b.fen()]

            # Expand (target_depth-1) times
            for _ in range(2, target_depth + 1):
                next_leaves: List[str] = []
                for lf_fen in leaves:
                    bb = chess.Board(lf_fen)
                    if bb.is_game_over():
                        next_leaves.append(lf_fen)
                        continue

                    for mv in csf.top_k_moves(bb):
                        b2 = bb.copy()
                        b2.push(mv)
                        rr = csf.best_reply(b2)
                        if rr is not None:
                            b2.push(rr)
                        next_leaves.append(b2.fen())

                leaves = next_leaves

            # Compute entropy across the final leaf set
            leaf_values: List[float] = []
            for lf_fen in leaves:
                bb = chess.Board(lf_fen)
                if leaf_entropy_mode == "eval":
                    leaf_values.append(csf.best_eval_key(bb))
                else:
                    leaf_values.append(
                        csf.move_entropy_here(
                            bb,
                            temperature_pawns=temp_leaf_last_entropy_pawns,
                            normalize=True,
                        )
                    )

            probs = softmax(leaf_values, temperature=temp_leaf)
            H_leaf = shannon_entropy(probs, normalize=normalize_entropy)
            out.append((m1.uci(), m1_eval_str, H_leaf))

        return H0, out
