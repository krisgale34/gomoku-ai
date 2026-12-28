#!/usr/bin/env python3
"""Interactive CLI Human-vs-AI Gomoku powered strictly by runner/looped.py + gomoku_net."""
import argparse
import os
import sys
import time
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "runner"))
import looped  # noqa: E402

SIZE = 15


def board_to_text(grid):
    return "\n".join("".join(row) for row in grid)


def parse_coord(s):
    s = s.strip().upper()
    if len(s) < 2 or not ("A" <= s[0] <= "O") or not s[1:].isdigit():
        return None
    c = ord(s[0]) - ord("A")
    num = int(s[1:])
    if not (1 <= num <= 15):
        return None
    return 15 - num, c


def format_coord(r, c):
    return f"{chr(ord('A') + c)}{15 - r}"


def check_winner(grid):
    for r in range(SIZE):
        for c in range(SIZE):
            ch = grid[r][c]
            if ch == ".":
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if all(0 <= r + k * dr < SIZE and 0 <= c + k * dc < SIZE and grid[r + k * dr][c + k * dc] == ch for k in range(5)):
                    return ch
    return None


def print_board(grid, last_rc=None):
    cols = "   " + " ".join(chr(ord("A") + c) for c in range(SIZE))
    print("\n" + cols)
    for r in range(SIZE):
        label = f"{15 - r:2d} "
        cells = []
        for c in range(SIZE):
            ch = grid[r][c]
            if last_rc == (r, c):
                cells.append(f"[{ch}]")
            else:
                cells.append(f" {ch} ")
        # compact spacing
        line = "".join(cells).replace("  ", " ")
        row_str = " ".join(
            (f"\033[1;33m{grid[r][c]}\033[0m" if last_rc == (r, c) else grid[r][c])
            for c in range(SIZE)
        )
        print(f"{label}{row_str} {15 - r:2d}")
    print(cols + "\n")


def main():
    ap = argparse.ArgumentParser(description="Play 15x15 Gomoku against the LoopedWSP Transformer.")
    ap.add_argument("--human", choices=["X", "O"], default="X", help="Play as Black (X, first) or White (O, second)")
    ap.add_argument("--loops", type=int, default=13, help="Number of Transformer loops R per AI move (1..25)")
    ap.add_argument("--backend", choices=["numpy", "numpy32"], default="numpy")
    args = ap.parse_args()

    net_dir = os.path.join(BASE, "gomoku_net")
    net = looped.load(net_dir)
    net["cfg"]["loops"]["const"] = args.loops
    tok = looped.load_tokenizer(net_dir)

    grid = [["." for _ in range(SIZE)] for _ in range(SIZE)]
    turn = "X"
    last_rc = None

    print(f"=== Gomoku LoopedWSP (d_model={net['cfg']['d_model']}, R={args.loops} loops, backend={args.backend}) ===")
    print(f"You play '{args.human}'. Enter coordinates like H8, G9, or 'q' to quit.")

    while True:
        print_board(grid, last_rc)
        w = check_winner(grid)
        if w:
            print(f"Game over! {'You win!' if w == args.human else f'LoopedWSP ({w}) wins!'}")
            break
        if all(ch != "." for row in grid for ch in row):
            print("Draw!")
            break

        if turn == args.human:
            raw = input(f"Your move ({turn}) > ").strip()
            if raw.lower() in ("q", "quit", "exit"):
                break
            rc = parse_coord(raw)
            if rc is None or grid[rc[0]][rc[1]] != ".":
                print("Invalid or occupied coordinate. Example: H8")
                continue
            grid[rc[0]][rc[1]] = turn
            last_rc = rc
        else:
            t0 = time.perf_counter()
            btxt = board_to_text(grid)
            T = looped.tokens(net, tok, btxt)
            dt = np.float32 if args.backend == "numpy32" else np.float64
            logits = looped.forward_numpy(net, T, args.loops, dt)
            move_str = looped.emit(net, logits)
            ms = (time.perf_counter() - t0) * 1000.0
            rc = parse_coord(move_str)
            assert rc is not None and grid[rc[0]][rc[1]] == ".", f"Illegal network output: {move_str}"
            grid[rc[0]][rc[1]] = turn
            last_rc = rc
            print(f"LoopedWSP ({turn}) plays {move_str}  [{args.loops} loops in {ms:.1f} ms]")

        turn = "O" if turn == "X" else "X"


if __name__ == "__main__":
    main()
