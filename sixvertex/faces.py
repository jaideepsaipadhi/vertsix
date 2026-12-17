"""The six-vertex face labelling, in one place.

This labelling used to be written out independently five times in Python and
twice in JavaScript, and the project's worst bug was that it came out right in
five of those and wrong in the sixth: b1 and b2 were exchanged in a classifier,
which no sampling test could see, because under DWBC every configuration has
#b1 = #b2 and swapping the labels multiplies each weight by (b1/b2)^0 = 1.
A reader comparing the legend against the picture could see it; the suite
could not. The fix reached four copies, then a fifth, then an eighth
statement of the same geometry in a comment.

Tests were then added that discover every table and require them to agree.
That catches the next drift, which is worth having, but the copies were still
there to drift. This module is the other half: the Python statements of the
labelling now DERIVE from the dict below, so there is one thing to be wrong.

The two JavaScript copies cannot import this and are still checked by the
agreement tests, which is the right division -- a cross-language constant has
no single source, only a verified one.

THE CONVENTION. Bits are (l, t, b, r): whether the left, top, bottom and
right edge of the face carries a path, read off the corner heights as
l = (bl - tl == 1), t = (tr - tl == 1), b = (br - bl == 1), r = (br - tr == 1).
They pack as l*8 + t*4 + b*2 + r.

b1 is the HORIZONTAL through-vertex, (1,0,0,1), and b2 the vertical one,
(0,1,1,0), per Gorin-Kenyon arXiv:2408.14446. The proof of Theorem 2.11 fills
the bottom-left corner of DWBC with Type 3 (= b1) and the top-right with
Type 4 (= b2); with paths entering from the left of every row and leaving the
top of every column, the bottom-left frozen corner is the horizontal one.
Sampling at n = 60 and reading the four frozen corners reproduces this, and a
test does exactly that rather than trusting the citation.

The ten bit patterns absent from FACE are not six-vertex faces at all. They
weigh 0, which is load-bearing rather than tidy: the heat-bath update relies
on an illegal branch scoring zero to hold a non-flippable site in place.
"""
from __future__ import annotations

# (l, t, b, r) -> weight name. The single statement of the labelling.
FACE = {
    (0, 0, 0, 0): "a1",   # empty
    (1, 1, 1, 1): "a2",   # both paths through
    (1, 1, 0, 0): "c1",   # turn: left and top
    (0, 0, 1, 1): "c2",   # turn: bottom and right
    (1, 0, 0, 1): "b1",   # HORIZONTAL through
    (0, 1, 1, 0): "b2",   # vertical through
}

WEIGHT_NAMES = ("a1", "a2", "b1", "b2", "c1", "c2")

TABLE_SIZE = 16


def pack(l: int, t: int, b: int, r: int) -> int:
    """(l, t, b, r) -> l*8 + t*4 + b*2 + r."""
    return l * 8 + t * 4 + b * 2 + r


# index -> weight name, or None for the ten patterns that are not faces.
NAME_BY_INDEX = tuple(
    FACE.get(next((bits for bits in FACE if pack(*bits) == i), None))
    for i in range(TABLE_SIZE)
)


def weight_list(w):
    """16 weights indexed by the packed bits; non-faces weigh 0.

    Returns a plain list. Callers wanting an array wrap it, so this module
    stays importable without numpy.
    """
    tbl = [0.0] * TABLE_SIZE
    for bits, name in FACE.items():
        tbl[pack(*bits)] = float(w[name])
    return tbl


def bits_of(tl, tr, bl, br):
    """Corner heights -> (l, t, b, r), for scalars."""
    return (int(bl - tl == 1), int(tr - tl == 1),
            int(br - bl == 1), int(br - tr == 1))


def index_of(tl, tr, bl, br) -> int:
    """Corner heights -> packed index, for scalars."""
    return pack(*bits_of(tl, tr, bl, br))


def masks_in_order(l, t, b, r):
    """Yield (weight_name, mask) for each face, given boolean edge arrays.

    Lets the vectorised classifiers build their where-chains from FACE
    instead of restating it. Works for anything supporting & and ~, so numpy
    and torch share the code.
    """
    for bits, name in FACE.items():
        bl_, tt, bb, rr = bits
        mask = (l if bl_ else ~l)
        mask = mask & (t if tt else ~t)
        mask = mask & (b if bb else ~b)
        mask = mask & (r if rr else ~r)
        yield name, mask
