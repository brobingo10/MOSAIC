"""FP64 warp and library checks including signed soft modes and failure paths."""

import json
from functools import partial

import numpy as np
import torch

from mosaic import Crystal, IFCs
from mosaic.gpu import Spectrum, Unavailable, frequencies
from mosaic.ifc import THZ, _hermitian, _signed


def rejects(error, fn):
    try:
        fn()
    except error:
        return
    raise AssertionError(f"missed {error}")


def compare(ref, w):
    delta = float(abs(w - ref).max())
    signed = float(abs(_signed(w) - _signed(ref)).max())
    strong = np.abs(ref) > 1.0e-8
    assert delta < 1.0e-8 and signed <= (2 * delta) ** 0.5 + 1.0e-12
    assert np.array_equal(np.signbit(ref[strong]), np.signbit(w[strong]))
    return {"nu2": delta, "signed": signed, "negative": int((ref < -1.0e-8).sum())}


def main():
    rng = np.random.default_rng(130413)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), Spectrum(mode="gpu", workspace_bytes=32 << 20) as op:
        for n in (3, 9, 24, 30, 33, 42, 96):
            m = rng.uniform(1.0, 180.0, n // 3)
            h = rng.normal(size=(23, n, n)) + 1j * rng.normal(size=(23, n, n))
            h = h + h.conj().swapaxes(1, 2)
            h[0] = 0
            h[1] = np.diag(np.resize([-1.0e-23, -1.0, 0.0, 0.0, 3.0, 3.0], n))
            h[2] = np.eye(n) * 0.25
            h[3] = np.ones((n, n))
            h[4, 0, 1] += 1.0e-13j
            factor = THZ / np.repeat(np.sqrt(m), 3)
            ref = np.linalg.eigvalsh(_hermitian(h * factor[:, None] * factor[None, :]))
            original = h.copy()
            h.flags.writeable = False
            if n in (33, 42, 96):
                with Spectrum(mode="gpu", workspace_bytes=2 << 20) as tight:
                    if n == 96:
                        rejects(MemoryError, partial(tight.values, h, m))
                    else:
                        tight_w = tight.values(h, m, batch=10)
                        assert tight.last["batch"] < 10
                        print(json.dumps(dict(**tight.last, **compare(ref, tight_w))))
            w = op.values(h[::-1], m, batch=10)[::-1]
            assert np.array_equal(h, original) and np.array_equal(w[0], ref[0])
            if n <= 32:
                np.testing.assert_array_equal(w[1:3], ref[1:3])
            assert op.last["buffer_bytes"] <= 32 << 20 and op.last["calls"] >= 3
            print(json.dumps(dict(**op.last, **compare(ref, w))))
        for n in (3, 33):
            u = np.eye(n, dtype=np.complex128)[None]
            m = np.ones(n // 3)
            for bad in (0.0, -1.0, np.nan, 1j):
                rejects(ValueError, partial(op.values, u, m * bad))
            for bad in (1.0, np.inf, np.nan):
                v = u.copy()
                v[0, 1, 0] = bad * 1j
                rejects(ValueError, partial(op.values, v, m))
            rejects(ValueError, partial(op.values, u.real, m))
            rejects(ValueError, partial(op.values, u, m, batch=0))
            with Spectrum(mode="gpu", workspace_bytes=1) as strict:
                rejects(MemoryError, partial(strict.values, u, m))
        with Spectrum(device="cpu") as cpu:
            w = cpu.values(np.repeat(u, 4, axis=0), m)
            assert cpu.last["engine"] == "numpy"
        with Spectrum(mode="warp") as warp:
            rejects(Unavailable, partial(warp.values, u, m))
        with Spectrum(workspace_bytes=1) as op2:
            op2.values(np.repeat(u, 4, axis=0), m)
            assert op2.last["engine"] == "numpy"
            h = np.zeros((1, 258, 258), complex)
            op2.values(h, np.ones(86))
            assert op2.last["engine"] == "numpy"
        # An asymmetric real image and its reciprocal transpose. Both
        # arbitrary-q gauges have identical signed spectra.
        c = Crystal(np.eye(3), [[0.1, 0.2, 0.3], [0.2, 0.1, 0.4]], [1, 8], [1.0, 15.0])
        a = rng.standard_normal((6, 6))
        fc = IFCs(c, [[-1, 1, 0], [0, 0, 0], [1, -1, 0]], [a, np.eye(6) * -0.1, a.T])
        q = rng.normal(size=(2, 7, 3))
        q[0, :2] = [[0.0, 0.0, 0.0], [1.0e-12, 0.0, -1.0e-12]]
        ref = fc.frequencies(q)
        for gauge in ("cell", "position"):
            v = op.frequencies(fc, q, gauge=gauge, batch=6)
            assert v.shape == ref.shape and (v < 0).any() and abs(v - ref).max() < 1.0e-10
        assert frequencies(fc, q[0, 0]).shape == (6,)
        rejects(ValueError, partial(frequencies, fc, [0.0, np.inf, 1.0]))
    rejects(RuntimeError, partial(op.values, u, m))
    stream.synchronize()
    print("PASS spectrum, streamed batches, arbitrary waves and negative controls")


if __name__ == "__main__":
    main()
