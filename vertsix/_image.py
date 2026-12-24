"""PNG files of vertex types, in the colours of the page, with nothing but the
standard library."""
import struct
import zlib

import numpy as np

COLOURS = np.array([(5, 6, 7), (232, 92, 92), (232, 160, 92), (232, 220, 92),
                    (180, 92, 232), (127, 216, 232), (92, 140, 232)], np.uint8)


def save_types(path, types, scale=None):
    """A square of scale x scale pixels for each vertex; so many that the picture
    is some 1000 wide if not said."""
    n = len(types)
    scale = max(1, 1024 // n) if scale is None else int(scale)
    if scale < 1:
        raise ValueError("scale is a whole number of pixels")
    T = np.repeat(np.repeat(types.astype(np.uint8), scale, 0), scale, 1)
    side = len(T)
    rows = np.zeros((side, side + 1), np.uint8)      # each begins with filter 0
    rows[:, 1:] = T

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n"
                + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 3, 0, 0, 0))
                + chunk(b"PLTE", COLOURS.tobytes())
                + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
                + chunk(b"IEND", b""))
