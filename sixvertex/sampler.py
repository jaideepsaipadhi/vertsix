from __future__ import annotations
import json
import base64

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

import numpy as np

from . import faces


class SixVertexSampler:
    def __init__(self, n: int, c_up: float = 1.0, c_down: float = 1.0,
                 a1: float = 1.0, a2: float = 1.0,
                 b1: float = 1.0, b2: float = 1.0,
                 device: str | None = None, seed: int | None = None):
        self.n = n
        self.a1 = float(a1)
        self.a2 = float(a2)
        self.b1 = float(b1)
        self.b2 = float(b2)
        self.c1 = float(c_up)
        self.c2 = float(c_down)

        # Torch is used when there is a GPU to use it on, or when the caller
        # names a device explicitly. Not merely because torch imports.
        #
        # It had been `use_torch = _HAS_TORCH`, which turned the accelerator on
        # for anyone with a CPU-only torch installed -- and on CPU it is a
        # decelerator at every size measured: 0.18x numpy's sweep rate at
        # n = 8, 0.23x at 32, 0.32x at 96, 0.47x at 192, never reaching parity.
        # Small tensors are all overhead. The fallback message even read
        # "install torch for GPU support", so the intent was always the GPU;
        # the condition just did not say so. Both engines sample the same law
        # (checked against the exact distribution at n = 4: p = 0.81 and 0.68),
        # so this is purely about speed.
        self.use_torch = _HAS_TORCH and (
            device is not None or torch.cuda.is_available())
        if self.use_torch:
            if device is None:
                device = "cuda"
            self.device = torch.device(device)
            if seed is not None:
                torch.manual_seed(seed)
        else:
            if _HAS_TORCH:
                self.device = ("cpu (numpy engine -- torch is installed but "
                               "no GPU is available, and on CPU it is slower; "
                               "pass device='cpu' to force it)")
            else:
                self.device = (
                    "cpu (numpy fallback -- install torch for GPU support)")
            if seed is not None:
                np.random.seed(seed)

        self.H = self._init_height()

        i_idx, j_idx = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        interior = (i_idx > 0) & (i_idx < n) & (j_idx > 0) & (j_idx < n)
        color = (i_idx % 2) * 2 + (j_idx % 2)
        self._masks_np = [interior & (color == c) for c in range(4)]
        if self.use_torch:
            self._masks = [torch.from_numpy(m).to(self.device) for m in self._masks_np]

    @staticmethod
    def extremal_height(n: int, kind: str):
        """Minimal ("lo") or maximal ("hi") DWBC height function.

        Validated for the reason spelled out on cftp_exact.extremal_height:
        the else-branch used to absorb every misspelling and return the hi
        height, which in a CFTP context starts both chains from one state and
        turns a wrong measure into a report of faster coalescence.
        """
        if kind not in ("lo", "hi"):
            raise ValueError(
                f"kind must be 'lo' or 'hi', got {kind!r}; anything but 'lo' "
                f"used to return the 'hi' height silently")
        i = np.arange(n + 1).reshape(-1, 1).astype(np.float32)
        j = np.arange(n + 1).reshape(1, -1).astype(np.float32)
        corners = [(0, 0, 0), (n, 0, n), (0, n, n), (n, n, 0)]
        if kind == "lo":
            H = np.full((n + 1, n + 1), -1e9, dtype=np.float32)
            for a, b, hv in corners:
                dist = np.abs(i - a) + np.abs(j - b)
                H = np.maximum(H, hv - dist)
        else:
            H = np.full((n + 1, n + 1), 1e9, dtype=np.float32)
            for a, b, hv in corners:
                dist = np.abs(i - a) + np.abs(j - b)
                H = np.minimum(H, hv + dist)
        return H

    def _init_height(self):
        H = SixVertexSampler.extremal_height(self.n, "lo")
        if self.use_torch:
            import torch
            return torch.from_numpy(H).to(self.device)
        return H

    # is_symmetric_regime() was removed here, not merely stopped being
    # reported. It returned a1 == a2 == b1 == b2 == 1 -- the superseded CFTP
    # criterion, which ignores c1 and c2 entirely and corresponds to no
    # decision this package makes. The server stopped sending it and the
    # suite guards the API surface against its return, but the method stayed
    # PUBLIC on this class with no docstring and no callers, so anyone using
    # the library directly could still ask it and get the wrong criterion
    # back as a verdict. The condition that governs exact sampling is
    # in_monotone_region(weights): c1c2 >= a1a2 and c1c2 >= b1b2.

    def step(self, sweeps: int = 1):
        if self.use_torch:
            self._step_torch(sweeps)
        else:
            self._step_numpy(sweeps)

    def _classify_face_np(self, tl, tr, bl, br):
        """Face weights for arrays of corner heights.

        The six where-clauses used to be written out here, which made this
        one of five independent Python statements of the labelling -- and
        this was the copy that had b1 and b2 exchanged, undetectably, since
        under DWBC #b1 = #b2 and the swap multiplies every weight by
        (b1/b2)^0 = 1. The clauses are generated from faces.FACE now, so the
        convention is stated once and this file cannot disagree with it.

        Still six np.where passes over a default of 1.0, in FACE's order, so
        the arithmetic and its cost are unchanged.
        """
        t = (tr - tl) == 1
        b = (br - bl) == 1
        l = (bl - tl) == 1
        r = (br - tr) == 1
        w = np.ones_like(tr - tl, dtype=np.float64)
        for name, mask in faces.masks_in_order(l, t, b, r):
            w = np.where(mask, getattr(self, name), w)
        return w

    def _step_numpy(self, sweeps):
        H = self.H
        n = self.n
        for _ in range(sweeps):
            for mask in self._masks_np:
                N = np.zeros_like(H); S = np.zeros_like(H)
                E = np.zeros_like(H); W = np.zeros_like(H)
                N[1:, :] = H[:-1, :]
                S[:-1, :] = H[1:, :]
                E[:, :-1] = H[:, 1:]
                W[:, 1:] = H[:, :-1]
                same = (N == S) & (S == E) & (E == W)
                is_extremum = mask & same

                NW = np.zeros_like(H); NE = np.zeros_like(H)
                SW = np.zeros_like(H); SE = np.zeros_like(H)
                NW[1:, 1:] = H[:-1, :-1]
                NE[1:, :-1] = H[:-1, 1:]
                SW[:-1, 1:] = H[1:, :-1]
                SE[:-1, :-1] = H[1:, 1:]

                H_after = np.where(H == N + 1, N - 1, N + 1)

                before = (self._classify_face_np(NW, N, W, H)
                          * self._classify_face_np(N, NE, H, E)
                          * self._classify_face_np(W, H, SW, S)
                          * self._classify_face_np(H, E, S, SE))
                after = (self._classify_face_np(NW, N, W, H_after)
                         * self._classify_face_np(N, NE, H_after, E)
                         * self._classify_face_np(W, H_after, SW, S)
                         * self._classify_face_np(H_after, E, S, SE))

                ratio = np.where(is_extremum, after / np.maximum(before, 1e-300), 1.0)
                p_accept = ratio / (1.0 + ratio)
                rnd = np.random.rand(*H.shape)
                do_flip = is_extremum & (rnd < p_accept)
                H = np.where(do_flip, H_after, H)
        self.H = H

    def _classify_face_torch(self, tl, tr, bl, br):
        """Torch twin of _classify_face_np, generated from the same FACE.

        Pin float64 rather than inheriting the height tensor's dtype.
        `torch.ones_like(top)` took its dtype from the heights (float32),
        which broke two things the numpy path gets right:
          * the divide-by-zero guard downstream is 1e-300, not representable
            in float32 -- it underflows to 0.0, so clamp(before, min=1e-300)
            returns 0 and the division yields inf;
          * heights are conceptually integers, and if the height dtype were
            ever changed to an integer type the weights would be silently
            truncated (a1=1.5 -> 1) while the numpy path stayed correct.
        """
        import torch

        t = (tr - tl) == 1
        b = (br - bl) == 1
        l = (bl - tl) == 1
        r = (br - tr) == 1
        w = torch.ones_like(tr - tl, dtype=torch.float64)
        for name, mask in faces.masks_in_order(l, t, b, r):
            value = torch.tensor(getattr(self, name),
                                 device=w.device, dtype=w.dtype)
            w = torch.where(mask, value, w)
        return w

    def _step_torch(self, sweeps):
        import torch
        H = self.H
        n = self.n
        for _ in range(sweeps):
            for mask in self._masks:
                N = torch.zeros_like(H); S = torch.zeros_like(H)
                E = torch.zeros_like(H); W = torch.zeros_like(H)
                N[1:, :] = H[:-1, :]
                S[:-1, :] = H[1:, :]
                E[:, :-1] = H[:, 1:]
                W[:, 1:] = H[:, :-1]
                same = (N == S) & (S == E) & (E == W)
                is_extremum = mask & same

                NW = torch.zeros_like(H); NE = torch.zeros_like(H)
                SW = torch.zeros_like(H); SE = torch.zeros_like(H)
                NW[1:, 1:] = H[:-1, :-1]
                NE[1:, :-1] = H[:-1, 1:]
                SW[:-1, 1:] = H[1:, :-1]
                SE[:-1, :-1] = H[1:, 1:]

                H_after = torch.where(H == N + 1, N - 1, N + 1)

                before = (self._classify_face_torch(NW, N, W, H)
                          * self._classify_face_torch(N, NE, H, E)
                          * self._classify_face_torch(W, H, SW, S)
                          * self._classify_face_torch(H, E, S, SE))
                after = (self._classify_face_torch(NW, N, W, H_after)
                         * self._classify_face_torch(N, NE, H_after, E)
                         * self._classify_face_torch(W, H_after, SW, S)
                         * self._classify_face_torch(H_after, E, S, SE))

                # `before`/`after` are float64 (see _classify_face_torch), so
                # the 1e-300 floor is representable and actually guards.
                ratio = torch.where(is_extremum, after / torch.clamp(before, min=1e-300), torch.ones_like(before))
                p_accept = ratio / (1.0 + ratio)
                rnd = torch.rand(H.shape, device=H.device)
                do_flip = is_extremum & (rnd < p_accept)
                H = torch.where(do_flip, H_after, H)
        self.H = H

    def height_array(self):
        if self.use_torch:
            return self.H.detach().cpu().numpy()
        return self.H

    def active_mask(self):
        H = self.height_array()
        N = np.zeros_like(H); S = np.zeros_like(H)
        E = np.zeros_like(H); W = np.zeros_like(H)
        N[1:, :] = H[:-1, :]
        S[:-1, :] = H[1:, :]
        E[:, :-1] = H[:, 1:]
        W[:, 1:] = H[:, :-1]
        same = (N == S) & (S == E) & (E == W)
        n = self.n
        i_idx, j_idx = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        interior = (i_idx > 0) & (i_idx < n) & (j_idx > 0) & (j_idx < n)
        return interior & same

    def to_json(self):
        """Plain-JSON frame. NOT used by the server or the browser -- both use
        `to_binary_frame` (base64 int16, ~3x smaller). Kept for notebook use.

        If you change the frame format, change BOTH: a mismatch between these
        two is exactly the bug that made "Exact Sample" silently return
        nothing for weeks (the server switched to the binary frame while the
        browser still parsed the plain one).
        """
        Hn = self.height_array()
        active = self.active_mask()
        return json.dumps({
            "n": self.n,
            "height": Hn.astype(int).tolist(),
            "active": active.astype(int).tolist(),
            "min": float(Hn.min()),
            "max": float(Hn.max()),
        })

    def to_binary_frame(self):
        Hn = self.height_array().astype(np.int16)
        active = self.active_mask().astype(np.uint8)
        height_bytes = Hn.tobytes()
        active_bytes = active.tobytes()
        return {
            "n": self.n,
            "height_b64": base64.b64encode(height_bytes).decode("ascii"),
            "active_b64": base64.b64encode(active_bytes).decode("ascii"),
            "min": float(Hn.min()),
            "max": float(Hn.max()),
        }
