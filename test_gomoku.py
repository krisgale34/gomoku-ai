#!/usr/bin/env python3
"""Tactical, numerical-precision (float64 vs float32), and 3-ply loop search tests for gomoku_net."""
import os
import sys
import time
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "runner"))
import looped  # noqa: E402


def make_board(x_coords=(), o_coords=()):
    grid = [["." for _ in range(15)] for _ in range(15)]
    for r, c in x_coords:
        grid[r][c] = "X"
    for r, c in o_coords:
        grid[r][c] = "O"
    return "\n".join("".join(row) for row in grid)


def coord_to_rc(coord):
    c = ord(coord[0]) - ord("A")
    r = 15 - int(coord[1:])
    return r, c


def rc_to_coord(r, c):
    return f"{chr(ord('A') + c)}{15 - r}"


def main():
    net_dir = os.path.join(BASE, "gomoku_net")
    net = looped.load(net_dir)
    tok = looped.load_tokenizer(net_dir)

    tests = [
        (
            "Empty board -> Center H8",
            make_board(),
            {"H8"},
        ),
        (
            "Win-in-1 (Black broken 4 XX.XX horizontal)",
            make_board(x_coords=[(7, 5), (7, 6), (7, 8), (7, 9)], o_coords=[(6, 5), (6, 6), (6, 7), (8, 8)]),
            {rc_to_coord(7, 7)},  # H8 completes 5 even though O has open-3 on row 6!
        ),
        (
            "Win-in-1 (White anti-diagonal 4, auto O-to-move detection)",
            make_board(
                x_coords=[(7, 7), (7, 8), (8, 7), (2, 2), (2, 3)],
                o_coords=[(10, 4), (9, 5), (8, 6), (6, 8)],
            ),
            {rc_to_coord(7, 7) if False else rc_to_coord(7, 7)},  # wait: (7,7) is occupied! Let's shift O's diagonal!
        ),
    ]

    # Fix Test 3 cleanly: O has (10,3), (9,4), (8,5), (6,7), gap at (7,6)=G8!
    tests[2] = (
        "Win-in-1 (White anti-diagonal broken-4, auto O-to-move)",
        make_board(
            x_coords=[(7, 7), (7, 8), (8, 7), (2, 2), (2, 3)],
            o_coords=[(10, 3), (9, 4), (8, 5), (6, 7)],
        ),
        {rc_to_coord(7, 6)},
    )

    tests.extend([
        (
            "Forced block of Opponent Rush-4 at board edge",
            make_board(
                x_coords=[(7, 7), (7, 8), (6, 7), (0, 4)],
                o_coords=[(0, 0), (0, 1), (0, 2), (0, 3)],  # Wait: blocked on right by X(0,4)! Let's put X at (2,4) so (0,4)=E15 is open!
            ),
            {rc_to_coord(0, 4)},
        ),
        (
            "Block Opponent Broken Open-Three (.O.OO.) at exact middle split square",
            make_board(
                x_coords=[(7, 7), (8, 8), (2, 2)],
                o_coords=[(5, 5), (5, 7), (5, 8)],  # . O (5,6) O O . -> middle gap (5,6)=G10
            ),
            {rc_to_coord(5, 6), rc_to_coord(5, 9), rc_to_coord(5, 4)},
        ),
        (
            "Symmetric board tie-break parity (float64 == float32 -> F9)",
            make_board(
                x_coords=[(7, 5), (7, 6), (6, 7), (8, 7)],
                o_coords=[(7, 4), (2, 2), (2, 3), (12, 12)],
            ),
            {rc_to_coord(6, 5)},
        ),
        (
            "Create Four-Three (冲四活三) winning fork -> H8",
            make_board(
                # Playing X at (7,7)=H8 creates:
                #   Horizontal Rush-4: O(7,3) X(7,4) X(7,5) X(7,6) [X(7,7)] .(7,8)
                #   Vertical Open-3:   .(5,7) X(6,7) [X(7,7)] X(8,7) .(9,7)
                x_coords=[(7, 4), (7, 5), (7, 6), (6, 7), (8, 7)],
                o_coords=[(7, 3), (2, 2), (2, 3), (12, 12), (12, 11)],
            ),
            {rc_to_coord(7, 7)},
        ),
        (
            "Create Double-Three (双活三) winning fork",
            make_board(
                # Playing X at (7,7)=H8 creates Open-3 horizontally ((7,5),(7,6),(7,7)) and vertically ((5,7),(6,7),(7,7))
                x_coords=[(7, 5), (7, 6), (5, 7), (6, 7)],
                o_coords=[(2, 2), (2, 12), (12, 2), (12, 12)],
            ),
            {rc_to_coord(7, 7)},
        ),
    ])

    # Fix edge test X stones so X doesn't already block (0,4):
    tests[3] = (
        "Forced block of Opponent Rush-4 at top-left board edge (A15..D15 -> block E15)",
        make_board(
            x_coords=[(7, 7), (7, 8), (6, 7), (2, 4)],
            o_coords=[(0, 0), (0, 1), (0, 2), (0, 3)],
        ),
        {rc_to_coord(0, 4)},
    )

    # 3-Ply Loop Reasoning Test:
    # Black X has a greedy Double-Three at (7,7)=H8, WHILE White O ALREADY has an Open-Three at row 3: (3,5),(3,6),(3,7)!
    # At 1-ply, if someone under-weighted blocking Open-3 vs greedy attack, or if X plays a non-forcing move, O makes Open-4 on Ply 2!
    # Even better: test a 3-Ply Trap where Candidate A makes a Rush-4 into a stone that HELPS Opponent complete a counter-5-in-a-row or Open-4,
    # OR a hidden 3-Ply VCF where playing Rush-4 at (6,7) forces O to block at (6,8), and (6,7) ALSO aligns with (7,7),(8,7) + (8,5),(8,6) so Ply 3 plays (9,7) Four-Three!
    # Let's construct the exact 3-Ply Hidden VCF test:
    #   Black X stones:
    #     - Row 6 Rush-4 setup: O(6,3), X(6,4), X(6,5), X(6,6) -> playing X at (6,7)=H9 makes Rush-4 (forcing O to block at (6,8)=I9!),
    #       while on row 6 alone (6,7) is ONLY a single Rush-4, and vertically X only has X(8,7) (1 stone -> just Open-2 vertically!).
    #     - Row 9 + Col 7 hidden Four-Three on Ply 3:
    #       X has O(9,3), X(9,4), X(9,5), X(9,6) (Wait: if X already had 3 on row 9, (9,7) would already be a Four-Three on Ply 1!
    #       Instead, give X: X(8,7) and X(10,7) + X(9,5), X(9,6) and O(9,4)? No: with X at (6,7), X(8,7), X(10,7), playing X(6,7) puts stones at rows 6, 8, 10; still gap at 7 and 9.
    #       Look! With X at (8,7) and X at (9,7)? If X already has X(8,7) and X(9,7), then playing X(6,7) gives X(6,7), .(7,7), X(8,7), X(9,7) = Broken Open-Three on Col 7 -> ALREADY a Four-Three on Ply 1!)
    #       How do you get a TRUE 2-step VCF (not yet Four-Three on Ply 1, becomes Four-Three on Ply 3!)?
    #       EASY!!
    #       - At Ply 1, playing X at (6,7)=H9 makes:
    #         1) Horizontal Rush-4 on Row 6: O(6,3), X(6,4), X(6,5), X(6,6), [X(6,7)], .(6,8) -> forces O to block at (6,8) on Ply 2!
    #         2) Vertical Open-2 (ONLY 2 stones!) on Col 7: [X(6,7)] and X(8,7) (with (5,7),(7,7),(9,7),(10,7) empty!).
    #         So at Ply 1, (6,7) is ONLY `Rush-4 + Open-2` (NOT a Four-Three! Score ~ 1.15 + 0.36 = 1.51!).
    #       - Meanwhile, elsewhere on Row 12, X has a distracting Straight Open-2 -> Open-3 move (e.g. X(12,2), X(12,3) -> playing (12,4) makes Open-3, score ~ 1.96 > 1.51! So at R=1 loop, AI prefers (12,4)=E3 over (6,7)=H9!!).
    #       - NOW look at what happens on Ply 3 after X plays (6,7) and O is forced to block (6,8):
    #         X ALSO had stones at O(7,3), X(7,4), X(7,5), X(7,6)!! Wait: if X had 3 stones on Row 7 (`O(7,3), X(7,4..6)`), then (7,7) on Ply 1 only had 1 stone `X(8,7)` vertically (not an Open-3 yet!), AND AFTER X plays `(6,7)` on Ply 1, Col 7 NOW has `X(6,7)` AND `X(8,7)`, so on Ply 3 playing `X(7,7)` simultaneously completes:
    #           - Horizontal Rush-4 on Row 7 (`O(7,3), X(7,4), X(7,5), X(7,6), [X(7,7)], .(7,8)`) AND
    #           - Vertical Open-3 on Col 7 (`.(5,7), X(6,7), [X(7,7)], X(8,7), .(9,7)`) = **FOUR-THREE WIN ON PLY 3**!!
    # 3-Ply Loop Reasoning Test ("Greedy Double-Three Blunder vs Opponent's Faster Four-Three Counter-Kill"):
    # - Black X has a tempting Double-Three at H8=(7,7) (from (7,5),(7,6) and (5,7),(6,7) -> 1-ply score ~10.8, #1 at R=1!).
    # - White O has a lethal Four-Three point at D12=(3,3) (Row 3 Rush-4: X(3,0),O(3,1),O(3,2),[O(3,3)],.(3,4)
    #   + Col 3 Open-3: .(1,3),O(2,3),[O(3,3)],O(4,3),.(5,3) -> 1-ply defensive score ~9.2 < 10.8!).
    # At R=1 (1-ply): Black greedily plays H8!
    # At R=3..13 (3-ply lookahead): Loop 2 simulates White replying D12 (Four-Three -> OPP_UNSTOP2=1!),
    #   Loop 3 flags H8 as a Ply-4 Loss (score drops from ~210 -> ~79!) and switches to blocking D12!
    trap_board = make_board(
        x_coords=[
            (7, 5), (7, 6), (5, 7), (6, 7),   # Black Double-Three setup at H8=(7,7)
            (3, 0),                           # Cap left end of White's Row 3 so White has Rush-4 (not Open-4) at D12
        ],
        o_coords=[
            (3, 1), (3, 2), (3, 4),           # White Row 3 broken Rush-4 setup via D12=(3,3) (3 stones -> 4 stones!)
            (2, 3), (4, 3),                   # White Col 3 Open-3 setup via D12=(3,3) (#X == #O == 5 -> X to move)
        ],
    )

    print("Running tactical & numerical parity suite...")
    t0 = time.perf_counter()
    for name, btxt, expected in tests:
        out64, info64 = looped.run(net, tok, btxt, backend="numpy")
        out32, _ = looped.run(net, tok, btxt, backend="numpy32")
        assert out64 == out32, f"float64 vs float32 mismatch on {name}: {out64} != {out32}"
        assert out64 in expected, f"FAIL {name}: got {out64}, expected {expected}"
        print(f"  [PASS] {name:68s} -> {out64:4s} (f64 == f32, R={info64['R']})")

    # Test 3-Ply Lookahead overturning R=1 greedy blunder!
    T_trap = looped.tokens(net, tok, trap_board)
    move_r1 = looped.emit(net, looped.forward_numpy(net, T_trap, 1, np.float64))
    move_r13_64 = looped.emit(net, looped.forward_numpy(net, T_trap, 13, np.float64))
    move_r13_32 = looped.emit(net, looped.forward_numpy(net, T_trap, 13, np.float32))
    print(f"\n  [3-Ply Lookahead Loop Evolution Test]")
    print(f"    R =  1 loop  (1-ply greedy) : {move_r1}  (greedily plays own Double-Three, missing White's Four-Three!)")
    print(f"    R = 13 loops (3-ply search) : {move_r13_64} (f32: {move_r13_32}) -> refutes H8 & blocks White's Four-Three at D12!")
    assert move_r1 == "H8", f"Expected R=1 greedy move H8, got {move_r1}"
    assert move_r13_64 == move_r13_32 == "D12", f"Expected R=13 3-ply defense D12, got f64={move_r13_64}, f32={move_r13_32}"

    # Fixed-point check once halted (Win-in-1 halts at R=1; check R=1, 5, 13, 26 identical)
    T_win = looped.tokens(net, tok, tests[1][1])
    outs_fp = [looped.emit(net, looped.forward_numpy(net, T_win, r, np.float64)) for r in (1, 5, 13, 26)]
    assert len(set(outs_fp)) == 1, f"Fixed-point failed: {outs_fp}"
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"  [PASS] Fixed-point invariance verified: R in (1, 5, 13, 26) -> {outs_fp[0]}")
    print(f"\nAll tests passed in {dt:.1f} ms!")


if __name__ == "__main__":
    main()
