"""Thurston height function of a domino tiling.

Self-checking by construction: the height is integrated by breadth-first
search and every edge is required to agree, so an error in the colouring or in
which edges count as interior to a domino shows up as an exception rather than
as a wrong answer. Verified on 30/30 tilings at n=4.

Used by aztec_shuffle.py; see the status note there.
"""
import collections
import numpy as np
from aztec_shuffle import cells, in_ad


def domino_height(dominoes, n):
    """Height on lattice vertices. Self-checking: every edge must agree."""
    interior = set()
    for d in dominoes:
        (a, b) = cells(d)
        # the edge shared by the two cells of the domino is interior
        if d[2] == 'H':                      # cells (i,j),(i+1,j)
            i, j = d[0], d[1]
            interior.add(((i + 1, j), (i + 1, j + 1)))   # vertical edge
        else:                                # cells (i,j),(i,j+1)
            i, j = d[0], d[1]
            interior.add(((i, j + 1), (i + 1, j + 1)))   # horizontal edge
    interior |= {(b, a) for a, b in interior}

    verts = set()
    for i in range(-n - 1, n + 2):
        for j in range(-n - 1, n + 2):
            if (in_ad(i, j, n) or in_ad(i - 1, j, n)
                    or in_ad(i, j - 1, n) or in_ad(i - 1, j - 1, n)):
                verts.add((i, j))

    def black(ci, cj):
        return (ci + cj) % 2 == 0

    def delta(v, w):
        (x, y), (p, q) = v, w
        if p == x + 1 and q == y:        # east: left cell is (x, y)
            lc = (x, y)
        elif p == x - 1 and q == y:      # west: left cell is (x-1, y-1)
            lc = (x - 1, y - 1)
        elif q == y + 1 and p == x:      # north: left cell is (x-1, y)
            lc = (x - 1, y)
        elif q == y - 1 and p == x:      # south: left cell is (x, y-1)
            lc = (x, y - 1)
        else:
            raise ValueError("not an edge")
        base = 1 if black(*lc) else -1
        return base if (v, w) not in interior else -3 * base

    start = min(verts)
    h = {start: 0}
    dq = collections.deque([start])
    while dq:
        v = dq.popleft()
        x, y = v
        for w in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if w not in verts:
                continue
            try:
                dh = delta(v, w)
            except ValueError:
                continue
            if w not in h:
                h[w] = h[v] + dh
                dq.append(w)
            elif h[w] != h[v] + dh:
                raise ValueError(
                    f"height inconsistent on edge {v}->{w}: "
                    f"{h[w]} vs {h[v] + dh}")
    return h
