"""Domino shuffling on the Aztec diamond (Elkies-Kuperberg-Larsen-Propp).

Reference implementation. The fast one that ships is sixvertex/_aztec.c,
which is checked against this file bit for bit.

STATUS: the sampler here is finished and verified; the push-forward to a
six-vertex configuration is NOT, so nothing in sixvertex/ uses this yet. See
the note at the end of this docstring.


Squares are unit cells indexed by their lower-left corner (i, j). The Aztec
diamond of order k is the set of cells with |2i+1| + |2j+1| <= 2k.

A domino is (i, j, orient) with orient 'H' (cells (i,j), (i+1,j)) or 'V'
(cells (i,j), (i,j+1)); (i, j) is the lower-left cell of the pair.

Each domino is given a direction from its orientation and the parity of its
lower-left cell. Which parity goes which way is a convention; rather than
argue about checkerboard colourings, both choices are parameters here and the
caller tries all four and keeps whichever produces valid tilings.
"""
import numpy as np


def in_ad(i, j, k):
    return abs(2 * i + 1) + abs(2 * j + 1) <= 2 * k


def cells(d):
    i, j, o = d
    return ((i, j), (i + 1, j)) if o == 'H' else ((i, j), (i, j + 1))


def direction(d, parity_h, parity_v, k=0):
    i, j, o = d
    p = (i + j + k) % 2
    if o == 'H':
        return 'N' if p == parity_h else 'S'
    return 'E' if p == parity_v else 'W'


STEP = {'N': (0, 1), 'S': (0, -1), 'E': (1, 0), 'W': (-1, 0)}


def shuffle_step(dominoes, k, rng, parity_h, parity_v, koff=0):
    """One tiling of AD(k) -> a uniform tiling of AD(k+1)."""
    dirs = {d: direction(d, parity_h, parity_v, koff * k) for d in dominoes}

    # --- destruction: a 2x2 block holding two dominoes that move into each
    # other.  Horizontal: the upper moving S over the lower moving N.
    # Vertical: the left moving E beside the right moving W.
    doomed = set()
    for d in dominoes:
        i, j, o = d
        if o == 'H' and dirs[d] == 'S':
            other = (i, j - 1, 'H')
            if other in dirs and dirs[other] == 'N':
                doomed.add(d)
                doomed.add(other)
        elif o == 'V' and dirs[d] == 'E':
            other = (i + 1, j, 'V')
            if other in dirs and dirs[other] == 'W':
                doomed.add(d)
                doomed.add(other)

    survivors = [d for d in dominoes if d not in doomed]

    # --- sliding
    moved = []
    for d in survivors:
        i, j, o = d
        di, dj = STEP[dirs[d]]
        moved.append((i + di, j + dj, o))
    if len(set(moved)) != len(moved):
        raise ValueError("two dominoes slid onto the same place")

    occupied = set()
    for d in moved:
        for c in cells(d):
            if c in occupied:
                raise ValueError("overlap after sliding")
            occupied.add(c)

    # --- creation: whatever is left is a disjoint union of 2x2 blocks.
    # Walk the cells once in order and take each hole as it is met; the
    # lower-left cell of a block is always reached first, so one pass does it.
    # (Re-sorting the free set per hole instead made this step quadratic and
    # dominated the whole run: 1.62 s against 0.10 s for CFTP at n = 64.)
    #
    # One uniform per hole, drawn as it is met, so that aztec_shuffle.c -- which
    # does the same -- can be checked against this bit for bit.
    out = list(moved)
    freeset = {(i, j)
               for i in range(-(k + 1), k + 1)
               for j in range(-(k + 1), k + 1)
               if in_ad(i, j, k + 1)} - occupied
    for i in range(-(k + 1), k + 1):
        for j in range(-(k + 1), k + 1):
            if (i, j) not in freeset:
                continue
            block = ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1))
            for c in block:
                if c not in freeset:
                    raise ValueError(f"the hole at {(i, j)} is not a 2x2 block")
            if rng.random() < 0.5:
                out.append((i, j, 'H'))
                out.append((i, j + 1, 'H'))
            else:
                out.append((i, j, 'V'))
                out.append((i + 1, j, 'V'))
            for c in block:
                freeset.discard(c)
    return out


def random_tiling(n, rng, parity_h, parity_v, koff=0):
    """A tiling of AD(n), uniform if the parities are the right way round."""
    # AD(1) is the 2x2 block at i, j in {-1, 0}
    if rng.random() < 0.5:
        dominoes = [(-1, -1, 'H'), (-1, 0, 'H')]
    else:
        dominoes = [(-1, -1, 'V'), (0, -1, 'V')]
    for k in range(1, n):
        dominoes = shuffle_step(dominoes, k, rng, parity_h, parity_v, koff)
    return dominoes


def is_valid_tiling(dominoes, n):
    want = {(i, j) for i in range(-n, n) for j in range(-n, n)
            if in_ad(i, j, n)}
    got = set()
    for d in dominoes:
        for c in cells(d):
            if c in got:
                return False
            got.add(c)
    return got == want


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("which parity convention produces valid tilings?")
    for koff in (0, 1):
        for ph in (0, 1):
            for pv in (0, 1):
                ok, err = 0, None
                for t in range(40):
                    try:
                        d = random_tiling(5, np.random.default_rng(t), ph, pv, koff)
                        if is_valid_tiling(d, 5):
                            ok += 1
                    except ValueError as e:
                        err = str(e)
                print(f"  koff={koff} parity_h={ph} parity_v={pv}: {ok}/40 valid"
                      f"{'' if err is None else '   (' + err + ')'}")
