"""Experiment: what the torus sees that the circle cannot.

The circle pipeline (``experiments.run_atari_floor``) collapses each frame to one
scalar with ``mean|dframe|`` and then runs the floor on that series.  This
experiment keeps the field and reports, per spatial frequency, the cost that the
scalar average hides.

Four questions, four tables:

  1. LADDER   on a space-time field: noncausal <= halfspace <= orthant, and how
              far above the circle bound the honest causal floor sits.
  2. STRIDE   the ladder after decimating the time axis (``alias_axis``).  The
              structural gap *closes* with stride: aliasing destroys the
              directionality, so the field becomes causally factorable again.
  3. HIDING   per-spatial-frequency floors vs the scalar-marginal floor: the
              falsifier for the ``mean|dframe|`` observable.
  4. FIELD    the same on a simulated 3-D video (no ale-py needed), to show where
              the orthant generalisation stops (d = 2 only, stated).

Needs numpy only.  Run:
    PYTHONPATH=. python3 -m experiments.run_torus_experiment
    PYTHONPATH=. python3 -m experiments.run_torus_experiment --out torus.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from spectral_floor import szego
from spectral_floor.torus import (
    TorusSpectrum,
    alias_axis,
    floor_halfspace,
    floor_noncausal,
    floor_orthant,
    ladder,
)

N = 64
TH = np.arange(N) / N
T0, T1 = np.meshgrid(TH, TH, indexing="ij")

N3 = 32
TH3 = np.arange(N3) / N3
G0, G1, G2 = np.meshgrid(TH3, TH3, TH3, indexing="ij")


def E(a):
    return np.exp(2j * np.pi * a)


def density(f):
    f = np.asarray(f, dtype=float)
    return TorusSpectrum.from_psd(f / f.mean(), (TH, TH), estimator="analytic", exact=True)


def two_direction(a=0.9):
    return 1 / np.abs(1 - a * E(-(T0 + T1))) ** 2 + 1 / np.abs(1 - a * E(-(T0 - T1))) ** 2


def quarter_plane_ar(a=0.9):
    return 1 / np.abs(1 - a * E(-T0)) ** 2


def density3(f):
    f = np.asarray(f, dtype=float)
    return TorusSpectrum.from_psd(
        f / f.mean(), (TH3, TH3, TH3), estimator="analytic", exact=True
    )


def causal_3d(a=0.9):
    return 1 / np.abs(1 - a * E(-(G0 + G1 + G2))) ** 2


def three_direction_3d(a=0.9):
    return (
        1 / np.abs(1 - a * E(-(G0 + G1))) ** 2
        + 1 / np.abs(1 - a * E(-(G0 - G1))) ** 2
        + 1 / np.abs(1 - a * E(-(G0 + G2))) ** 2
    )


def moving_packet(nt=512, nx=128, velocity=0.2, noise=1.0, seed=0):
    """A 2-D space-time field: a translating packet plus white sensor noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(nt)
    x = np.arange(nx)
    centre = (velocity * t)[:, None]
    packet = np.exp(-0.5 * ((x[None, :] - centre) / 3.0) ** 2)
    return packet + noise * rng.normal(size=(nt, nx))


def video(nt=192, ny=64, nx=80, seed=0):
    """A 3-D video: a blob moving across, plus noise.  Orthant is d = 2 only."""
    rng = np.random.default_rng(seed)
    t = np.arange(nt)[:, None, None]
    y = np.arange(ny)[None, :, None]
    x = np.arange(nx)[None, None, :]
    cy, cx = 8 + 0.02 * t, 10 + 0.15 * t
    frames = np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * 5.0 ** 2))
    return frames + rng.normal(size=frames.shape)


def per_line_floor(S: TorusSpectrum, axis: int = 0) -> np.ndarray:
    """The cost surface: the relative floor for each transverse frequency."""
    part = np.exp(np.log(S.values).mean(axis=axis))
    return part / S.values.mean(axis=axis)


def table_ladder(a=0.9):
    rows = []
    for name, f in [("quarter-plane AR (causal)", quarter_plane_ar(a)),
                    ("two directions (n0+n1, n0-n1)", two_direction(a))]:
        S = density(f)
        L = ladder(S, window=8)
        ratio = L["orthant"] / L["noncausal"]
        rows.append({"field": name, **{k: round(v, 5) for k, v in L.items()},
                     "orthant/noncausal": round(ratio, 3)})
    return rows


def table_stride(a=0.9):
    S = density(two_direction(a))
    rows = []
    for s in (1, 2, 4, 8):
        A = alias_axis(S, s, axis=0)
        L = ladder(A, window=8)
        rows.append({"stride": s, **{k: round(v, 5) for k, v in L.items()},
                     "orthant/noncausal": round(L["orthant"] / L["noncausal"], 3)})
    return rows


def table_convergence(a=0.9):
    """The orthant value against the window: the gap must survive a bigger window."""
    S = density(two_direction(a))
    bound = floor_noncausal(S)
    return {
        "bound": round(bound, 5),
        "windows": [
            {"window": w, "orthant": round(floor_orthant(S, window=w), 5),
             "ratio": round(floor_orthant(S, window=w) / bound, 3)}
            for w in (4, 8, 12, 16, 20)
        ],
    }


def table_ladder_3d(a=0.9):
    rows = []
    for name, f in [("causal 3-D (1,1,1)", causal_3d(a)),
                    ("3 directions in 3-D", three_direction_3d(a))]:
        S = density3(f)
        L = ladder(S, window=5)
        rows.append({"field": name, **{k: round(v, 5) for k, v in L.items()},
                     "orthant/noncausal": round(L["orthant"] / L["noncausal"], 3)})
    return rows


def table_ladder_3d_window(a=0.9):
    S = density3(three_direction_3d(a))
    bound = floor_noncausal(S)
    return {
        "bound": round(bound, 5),
        "windows": [
            {"window": w, "orthant": round(floor_orthant(S, window=w), 5),
             "ratio": round(floor_orthant(S, window=w) / bound, 3)}
            for w in (2, 4, 6, 8, 9)
        ],
    }


def table_hiding():
    """Alternating slow/white columns: the scalar cannot see the hard line."""
    slow = 1 / np.abs(1 - 0.99 * E(-T0)) ** 2
    f = np.where(np.arange(N)[None, :] % 2 == 0, slow, 1.0)
    S = density(f)
    line = per_line_floor(S)
    marginal = szego(S.marginal(0))
    return {
        "line_min": round(float(line.min()), 5),
        "line_max": round(float(line.max()), 5),
        "field_noncausal": round(floor_noncausal(S), 5),
        "scalar_marginal": round(float(marginal), 5),
        "hidden_by": round(float(line.max() / marginal), 2),
    }


def table_field():
    """A simulated 2-D space-time field, and a 3-D video."""
    st = TorusSpectrum.from_field(moving_packet())
    L = ladder(st, window=8)
    line = per_line_floor(st)
    out = {
        "spacetime_2d": {k: round(v, 5) for k, v in L.items()},
        "spacetime_2d_orthant_over_bound_window8": round(L["orthant"] / L["noncausal"], 3),
        "spacetime_2d_line_min": round(float(line.min()), 5),
        "spacetime_2d_line_max": round(float(line.max()), 5),
    }
    frames = video()
    v = TorusSpectrum.from_field(frames)
    out["video_3d"] = {
        "shape": list(frames.shape),
        "centro_symmetric": v.is_centro_symmetric(),
        "axis_even_time": v.axis_even(0),
        "noncausal": round(floor_noncausal(v), 5),
        "halfspace_time": round(floor_halfspace(v, axis=0), 5),
        "orthant_w442": round(floor_orthant(v, window=(4, 4, 2)), 5),
        "orthant_w883": round(floor_orthant(v, window=(8, 8, 3)), 5),
        "orthant_w883_over_bound": round(
            floor_orthant(v, window=(8, 8, 3)) / floor_noncausal(v), 3
        ),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    res = {
        "ladder": table_ladder(),
        "stride": table_stride(),
        "convergence": table_convergence(),
        "ladder_3d": table_ladder_3d(),
        "ladder_3d_window": table_ladder_3d_window(),
        "hiding": table_hiding(),
        "field": table_field(),
    }

    print("\n1. LADDER  noncausal <= halfspace <= orthant")
    print(f"   {'field':34s} {'noncausal':>10s} {'halfspace':>10s} {'orthant':>9s} {'ratio':>6s}")
    for r in res["ladder"]:
        print(f"   {r['field']:34s} {r['noncausal']:10.5f} {r['halfspace']:10.5f} "
              f"{r['orthant']:9.5f} {r['orthant/noncausal']:6.2f}x")

    print("\n2. STRIDE  the same field, time decimated (alias_axis)")
    print(f"   {'s':>3s} {'noncausal':>10s} {'halfspace':>10s} {'orthant':>9s} {'ratio':>6s}")
    for r in res["stride"]:
        print(f"   {r['stride']:3d} {r['noncausal']:10.5f} {r['halfspace']:10.5f} "
              f"{r['orthant']:9.5f} {r['orthant/noncausal']:6.2f}x")

    c = res["convergence"]
    print(f"\n2b. CONVERGENCE  the gap is not truncation (bound = {c['bound']})")
    for row in c["windows"]:
        print(f"   window {row['window']:2d}   orthant {row['orthant']:.5f}   "
              f"{row['ratio']:.2f}x  the bound")

    print("\n1b. LADDER in 3-D (window (5,5,5), m = 215 offsets)")
    print(f"   {'field':28s} {'noncausal':>10s} {'halfspace':>10s} {'orthant':>9s} {'ratio':>6s}")
    for r in res["ladder_3d"]:
        print(f"   {r['field']:28s} {r['noncausal']:10.5f} {r['halfspace']:10.5f} "
              f"{r['orthant']:9.5f} {r['orthant/noncausal']:6.2f}x")
    c3 = res["ladder_3d_window"]
    print(f"   window sweep on the 3-direction field (bound = {c3['bound']}), still descending:")
    for row in c3["windows"]:
        print(f"     window {row['window']}   orthant {row['orthant']:.5f}   "
              f"{row['ratio']:.2f}x the bound")

    h = res["hiding"]
    print("\n3. HIDING  alternating slow / white columns")
    print(f"   per-line floor range  [{h['line_min']}, {h['line_max']}]")
    print(f"   field noncausal floor  {h['field_noncausal']}")
    print(f"   scalar marginal floor  {h['scalar_marginal']}")
    print(f"   the scalar hides the hard line by {h['hidden_by']}x")

    f = res["field"]
    print("\n4. FIELD  simulated data (numpy only)")
    print(f"   2-D space-time field: {f['spacetime_2d']}")
    print(f"     orthant/bound at window 8 = {f['spacetime_2d_orthant_over_bound_window8']}x "
          f"(not converged; 0.9631 at window 24)")
    print(f"     per-line floor range "
          f"[{f['spacetime_2d_line_min']}, {f['spacetime_2d_line_max']}]")
    print(f"   3-D video: {f['video_3d']}")
    print("     the video orthant is a *loose* bound: a translating blob needs a")
    print("     temporal window comparable to its crossing time, so a small window")
    print("     sees almost none of the motion.  Not evidence of unpredictability.")

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
