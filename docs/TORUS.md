# The spectrum is a measure on a torus, not a circle

> The circle `S^1` is the `d = 1` case. A world model of a video sees a field on
> `Z_t x Z_y x Z_x`, whose spectral measure lives on the 3-torus. The fold becomes
> a toral endomorphism, the mirror stops being lossless, and the floor splits into
> three.

This is the companion to `docs/SYSTEM-DESIGN.md`. That document is correct for what
it computes: the spectrum of a scalar, stationary, real time series is a measure on
`S^1` by Herglotz, and every identity there holds. The problem is that the object
the project studies is not a scalar series.

## 1. Where the circle lives

| Location | The circle assumption |
|---|---|
| `docs/SYSTEM-DESIGN.md:11-25` | "decimation is the covering map on the unit circle, `z -> z^s`"; "a circle maps onto a smaller circle" |
| `README.md:6-8`, `scripts/make_figure.py:64,77` | the spectrum drawn as a rose on a circle |
| `floor.py:172` `_periodic_interp` | interpolation is periodic on `[0, 1)` |
| `floor.py:182-208` `alias_spectrum` | one axis; calls `.two_sided()` itself |
| `psd.py:113-140` `two_sided_psd` | rebuilds the upper band by the per-axis mirror `S(f) = S(1-f)` |
| `spectrum.py:232-245` `two_sided` | "the even density on `[0, 1)`" |
| `spectrum.py:340-343` | the grid is uniform on `[0, 0.5]` or `[0, 1)` |
| `experiments/run_atari_floor.py:161-164`, `:211` | `mean|dframe|` collapses a 210x160 field to one number, then the floor runs on that number |

The crossing happens at `run_atari_floor.py:161`. Everything above it is a correct
circle computation, applied to a scalar that is not the world model's input.

## 2. Three places a torus is the right object

**The data.** By Herglotz in `d` dimensions the spectral measure of a stationary
field on `Z^d` is a positive measure on `T^d = R^d / Z^d`. A video is `d = 3`. The
grid is `values[k0, k1, ...]` at `theta_j = k_j / n_j` (FFT order, so index
arithmetic is frequency arithmetic).

**The deterministic part.** A finite sum of sinusoids is the README's honest
negative: all power below Nyquist, yet perfectly predictable. It is not an edge
case. `m` incommensurate frequencies wind densely on `T^m` (Weyl), the spectral
measure is singular, `∫ log f = -inf`, and the Szegő floor is 0. The torus is the
shape of the zero-floor corner. Its dimension is also the answer to the other half
of the question: a deterministic stationary process with `m` incommensurate
frequencies has state space `T^m`, and Takens needs `2m + 1` delays. The temporal
floor and the latent-dimension floor meet on the same torus.

**The clock.** Several sensors at different rates (video 30 Hz, proprio 100 Hz, IMU
1 kHz) make the joint index set a sublattice of `Z^2`, and the joint spectrum a
measure on `T^2` supported on a line. A rational rate ratio `p/q` gives a closed
geodesic of winding `(p, q)`; an irrational one gives a dense orbit. Striding one
sensor folds one factor and either respects or cuts the geodesic. This is the
torus generalisation of the `temporal_budget` / KV-cache work.

## 3. The maths

### 3.1 The fold is a toral endomorphism

Decimating by `s` along axis `j` is `(z_0, ..., z_j, ...) -> (z_0, ..., z_j^s, ...)`:

```
f_dec(v, k') = (1/s) sum_{j=0}^{s-1} f((v + j)/s, k')
```

periodic around axis `j` only. It is anisotropic, and it is *not* separable across
axes: `log` of a sum is not a sum of logs. `alias_axis` implements exactly this.

### 3.2 Evenness is only joint

A real field satisfies `f(theta) = f(-theta)` (centro-symmetry) because
`X(-k) = conj(X(k))` bin by bin. It does **not** satisfy `f(t0, t1) = f(-t0, t1)`.
A pattern translating at velocity `v` has energy on `nu = v * k`, so a rightward
grating has support on `{(nu, k), (-nu, -k)}` and **zero** at the per-axis mirrors.

On the circle, `S(f) = S(1 - f)` is a lossless inverse, so one-siding costs nothing.
On the torus, one-siding an axis deletes the *sign* of the frequency, which is the
direction of motion. `TorusSpectrum.one_sided` therefore raises.

Consequence: decimation in time can flip the apparent direction (wagon wheel), and
the even 1-D floor cannot see the flip. Measured on a 256-point grating:

```
centro-symmetric   S(w,k) = S(-w,-k):  True
axis-wise even     S(w,k) = S(-w,k) :  False
peak cell 16384.000 ; its per-axis mirror 0.000
s = 16: apparent nu = -0.375 (sign FLIPPED) ; 1-D floor = 0.00000 before and after
```

### 3.3 The floor splits by the shape of the past

On a circle the past is linearly ordered and there is one causal class. On a torus
there are nested classes, with three floors:

| Floor | Formula | Attained by |
|---|---|---|
| noncausal | `exp(<log f>) / <f>` | a non-causal (two-sided) predictor: a lower bound on everything |
| half-space | `< exp(<log f>_axis) >_others / <f>` | a filter causal in one axis, two-sided in the rest |
| orthant | finite-window causal optimum (normal equations), any `d` | the honest causal past: causal in every axis, lexicographic order |

The inequalities

```
floor_noncausal  <=  floor_halfspace  <=  floor_orthant
```

are structural. `floor_noncausal` is the old Szegő formula, so the circle bound
stays *valid* on a torus: every causal predictor is also a half-space predictor,
and every half-space predictor is also a non-causal one, so the non-causal optimum
lower-bounds them all.

What fails is *attainability*. On the circle, Szegő's theorem closes the gap: the
analytic (outer) factorisation exists, so a causal filter attains `exp(<log f>)`.
In `d >= 2` the corresponding statement is the Helson-Lowdenslager theorem, which
gives the same number as the infimum over analytic polynomials on the polydisc, but
the polydisc `H^2` corpus does not contain the inverse of an arbitrary density. If
`f` has no causal (outer, invertible-in-the-polydisc) factorisation, the orthant
error is strictly larger. The gap is a property of the field, and it is measurable.

For a separable `f = f1(t0) f2(t1)` the identity is exact:

```
floor_noncausal = floor_halfspace * floor_rel(f2)
```

where `floor_rel(g) = exp(<log g>) / <g>`. So a separable field generically has a
gap, and it vanishes only when the transverse factor is flat. This is asserted as
`test_separable_density_has_the_exact_gap`.

## 4. What is measured

Reproduce: `PYTHONPATH=. python3 -m experiments.run_torus_experiment` (numpy only,
about a second).

**Ladder.** Two fields, `a = 0.9`, window 8:

```
field                            noncausal  halfspace   orthant   ratio
quarter-plane AR (causal)          0.18956    0.18956   0.18955   1.00x
two directions (n0+n1, n0-n1)      0.27785    0.28267   0.66699   2.40x
```

A causal field has no gap (all three coincide, as the theory requires). A field
carrying two counter-propagating components has an orthant floor **2.4x** the
circle bound. No causal filter can reach `exp(<log f>)` on that field.

The orthant number is a finite-window upper bound, so it must be shown not to be
truncation. It converges cleanly and then plateaus:

```
window   4      8      12      16      20
orthant  0.67399 0.66699 0.66601 0.66581 0.66575     (bound = 0.27785)
ratio    2.43x   2.40x   2.40x   2.40x   2.40x
```

A quarter of the window change buys 1% of the value, then nothing. The gap is a
property of the field, not of the window. `test_orthant_plateau_is_a_real_gap_not_truncation`
asserts this.

**The same ladder in 3-D** (32x32x32 grid, window `(5, 5, 5)`, 215 offsets):

```
field                      noncausal  halfspace   orthant   ratio
causal 3-D, recursion (1,1,1)  0.17777    0.17777   0.17727   1.00x
three directions in 3-D        0.32887    0.33505   0.60217   1.83x
```

The causal 3-D recursion has no gap, as it must: the offset `(1,1,1)` is inside the
lexicographic orthant. The three-direction field has a gap, and it is *larger* than
the 2-D case at the same nominal window, because a 3-D predictor must cover more
directions before it can reach the bound.

Unlike the 2-D field, the 3-D value has not plateaued at the affordable window
(the offset cap is 1200):

```
window   2       4       6       8       9
orthant  0.66250 0.60892 0.59787 0.59423 0.59334
ratio    2.01x   1.85x   1.82x   1.81x   1.80x
```

So 1.80x is a **floor on the ratio**, not a converged value. Two costs are real
here: the offsets grow as `w^d`, so the cap bites at `w = 9` in 3-D, and the
normal equations are `O(m^3)`.

**Stride.** The same field, time axis decimated:

```
  s  noncausal  halfspace   orthant   ratio
  1    0.27785    0.28267   0.66699   2.40x
  2    0.47354    0.48021   0.75766   1.60x
  4    0.71058    0.71609   0.86444   1.22x
  8    0.90357    0.90504   0.95574   1.06x
```

The structural gap *closes* with stride, because aliasing destroys the
directionality and the field becomes causally factorable again. This is a third
kind of gap, and it behaves like the nonlinear gap in the README: it is largest
where the structure is richest.

**Hiding.** Alternating slow (`a = 0.99`) and white columns:

```
per-line floor range   [0.00633, 1.0]
field noncausal floor   0.01244
scalar marginal floor   0.01639
the scalar hides the hard line by 61.01x
```

This is the falsifier for `mean|dframe|`. The scalar reports a floor of 0.016; the
white columns have a floor of 1.0 at every stride. No pixel experiences 0.016. A
design law built on the mean is a law about a process that does not exist.

**Simulated data (numpy only).** A translating packet plus white noise, as a 2-D
space-time field and as a 3-D video:

```
2-D space-time field  noncausal 0.54268  halfspace 0.54349  orthant 0.98038 (window 8)
                      per-line floor range [0.40561, 0.60790]
3-D video (192x64x80)  centro-symmetric True, axis-even-time False
                      noncausal 0.55337, halfspace 0.55585
```

The orthant value on the packet is a finite-window upper bound and converges down
slowly, because a moving pattern needs a long time window to be predicted from its
past. Do not read it as the infinite-window value.

## 5. What this does and does not change

**Changed.**
- The fold is per axis, and preserved direction: `alias_axis`.
- One-siding an axis is refused, because it deletes motion direction.
- The floor is a ladder, not a number. The gap is the diagnostic: it says whether
  the field is causally factorable.
- The design law becomes a cost *surface* `C(nu, k, s)` rather than a curve `C(s)`,
  so the sampling budget can be allocated across directions instead of along one.

**Unchanged.**
- `exp(<log f>) / <f>` is still a valid lower bound on a torus.
- The 1-D pipeline is untouched, and `TorusSpectrum.from_psd` on a 1-D grid agrees
  with `szego` to machine precision (asserted in `test_1d_torus_agrees_with_the_circle`).

**Not done, and stated rather than hidden.**
- `floor_orthant` is general in `d`, but the window is capped at 1200 offsets
  because the normal equations are `O(m^3)` and `m` grows like `w^d`. In 3-D that
  caps `w` at 9, and the 3-D ratio is still descending there (1.80x at `w = 9`
  against 2.01x at `w = 2`), so the 3-D gap is quoted as a lower bound on the ratio.
- A finite causal window is a poor bound for a *translating* pattern: on the
  simulated 3-D video the orthant sits at 0.9906 at window `(8, 8, 3)` against a
  bound of 0.5534, because the predictor needs a temporal memory comparable to the
  time the blob takes to cross. That is a limitation of the finite-window method,
  not evidence that the field is unpredictable.
- `from_field` is a single rectangular-window periodogram: no segmentation, no
  bootstrap interval on the torus. The circle's honest interval came from
  resampling segments; the torus needs the same and does not have it yet.
- The infinite-window orthant floor is not computed in closed form, only a
  finite-window upper bound that decreases with the window. For the two-direction
  field it plateaus (2.40x from window 8 to 20), which is evidence the gap is real;
  it is not a proof of the limit.
- The Helson-Lowdenslager attainability condition is stated, not proved here.
  Before it goes in the README as a theorem, verify it on a brute-force
  quarter-plane oracle across a family of densities. The oracle is in the tests
  (`test_halfspace_matches_brute_force_half_plane`) and is the template for that.

## 6. API

```python
import numpy as np
from spectral_floor.torus import (
    TorusSpectrum, alias_axis, floor_noncausal, floor_halfspace, floor_orthant, ladder,
)

S = TorusSpectrum.from_field(frames)      # frames[t, y, x]; [0, 1)^3, both +k and -k

ladder(S, window=(5, 5, 5))               # {"noncausal", "halfspace", "orthant"}
alias_axis(S, 4, axis=0)                  # decimate time only; space keeps direction
floor_halfspace(S, axis=0)                # causal in time
floor_orthant(S, window=(4, 4, 2))        # causal in time, y and x; loose, see §5
```

`window` is one entry per axis, or one int for the same width everywhere. The 2-D
quadrant and the 3-D octant are the same construction: an offset is in the past
when its first nonzero coordinate is negative.

Design decisions, matching the circle's "parse, don't validate" rule:
- the type carries its per-axis grids, so a bare array cannot be folded by mistake;
- the grid is `[0, 1)` with no endpoint, because `1.0 == 0.0` on a circle and storing
  it invites the clamp bug the 1-D suite already fixed;
- `covariance()` refuses a non-centro-symmetric density, because such a density
  cannot come from a real field and its inverse transform is not an autocovariance;
- `from_field` replaces the DC bin with the band mean. Detrending leaves DC exactly
  zero, `log f` diverges there, and the floor would be 0 for *every* real field. A
  constant is deterministic and carries no prediction information, so the fill
  changes the log-mean by `O(1 / size)` and nothing else. A field that is constant
  outright is refused rather than silently floored at 0.

## References

- Kolmogorov, A. N. (1941). Interpolation and extrapolation of stationary random
  sequences.
- Szegő, G. (1920). Beiträge zur Theorie der Toeplitzschen Formen.
- Helson, H. and Lowdenslager, D. (1960). Prediction theory and Fourier series in
  several variables.
- Wiener, N. and Masani, P. (1957). The prediction theory of multivariate
  stochastic processes.
