# Signal Processing

Use `symrs.dsp` to turn a causal sequence into a rational Z transform or to analyze a digital filter from its coefficients. The library keeps the arithmetic exact, so you can distinguish a frequency response from the stability of the recurrence that produces it.

## Quick Start

Build a second-order filter by listing its coefficients from zero delay onward. Its complex-conjugate poles lie inside the unit circle and its zero at minus one removes the response at the Nyquist frequency.

```pycon
>>> from symrs import E
>>> from symrs.dsp import DigitalFilter
>>> filt = DigitalFilter([0, 1, 1], [1, "-6/5", "13/25"])
>>> assert filt.transfer_function() == E("(z+1)/(z**2-6*z/5+13/25)")
>>> assert len(filt.poles()) == 2 and filt.zeros() == [(E(-1), 1)]
>>> assert filt.frequency_response(0) == E("25/4")
>>> filt.is_strictly_stable()
True
```

$$
H(z)=\frac{z+1}{z^2-\tfrac65 z+\tfrac{13}{25}},\qquad
z_{\mathrm{poles}}=\frac35\pm\frac25i,\qquad
H(1)=\frac{25}{4},\quad H(-1)=0.
$$

![Unit-circle pole–zero plot and frequency response for a second-order digital filter](../assets/figures/signal_processing.svg){ .domain-figure }

## Core Workflows

### Transform a causal sequence and recover its samples

A geometric sequence starts at sample zero and is zero for negative indices. Compute its unilateral Z transform, then invert it and check where it converges.

```pycon
>>> from symrs import E
>>> from symrs.dsp import CausalSequence, inverse_z_transform, z_transform
>>> transform = z_transform(CausalSequence.geometric("1/3"))
>>> assert transform.expression == E("z/(z-1/3)")
>>> assert transform.roc_radius == E("1/3")
>>> inverse = inverse_z_transform(transform.expression)
>>> assert inverse.roc_radius == transform.roc_radius
>>> assert [inverse.sample(n) for n in range(3)] == [E(1), E("1/3"), E("1/9")]
```

$$
X(z)=\sum_{n\ge0}x[n]z^{-n}=\frac{z}{z-1/3},\qquad |z|>\frac13,\qquad
x[0]=1,\quad x[1]=\frac13,\quad x[2]=\frac19.
$$

### Check the declared recurrence with Jury margins

Jury tests whether all characteristic roots of the declared feedback recurrence lie strictly inside the unit circle. A canceled root still matters: the next filter passes its input through in its reduced transfer, but its recurrence retains an unstable mode.

```pycon
>>> from symrs import E
>>> from symrs.dsp import DigitalFilter
>>> symbolic = DigitalFilter([1], [1, "-a"])
>>> assert symbolic.jury_margins() == [E("1-a**2")]
>>> canceled = DigitalFilter([1, -2], [1, -2])
>>> assert canceled.transfer_function() == E(1)
>>> assert canceled.jury_margins() == [E(-3)]
>>> canceled.is_strictly_stable()
False
```

$$
m(a)=1-a^2>0\quad\Longleftrightarrow\quad |a|<1,\qquad
H(z)=1\quad\text{after cancellation at }a=2,\qquad m(2)=-3.
$$

### Discretize an analog transfer with Tustin conversion

Start with a continuous-time first-order low-pass transfer and use a sample period of 1. The bilinear substitution produces a rational digital transfer and a stable filter.

```pycon
>>> from symrs import E
>>> from symrs.dsp import DigitalFilter
>>> digital = DigitalFilter.from_analog("1/(s+1)", "s", "z", 1)
>>> assert digital.transfer_function() == E("(1/3+z/3)/(z-1/3)")
>>> assert digital.to_analog("s", 1) == E("1/(s+1)")
>>> assert digital.is_strictly_stable()
```

$$
s=\frac{2}{T}\frac{z-1}{z+1},\qquad
H(s)=\frac{1}{s+1}\quad\xrightarrow{\ T=1\ }\quad H_{\mathrm d}(z)=\frac{z+1}{3z-1}.
$$

## API at a Glance

| `symrs.dsp` entry point | Use it to… |
| --- | --- |
| `CausalSequence.delta`, `.step`, `.ramp`, `.geometric`, `.power_geometric`, `.damped_cosine`, `.damped_sine` | Construct elementary causal sequences. |
| `z_transform(sequence)` or `CausalSequence.z_transform`; `ZTransform.expression`, `.roc_radius` | Compute and inspect the unilateral transform and its convergence radius. |
| `inverse_z_transform`; `InverseZTransform.roc_radius`, `.partial_fractions`, `.sample` | Recover the causal sequence from a proper rational transform. |
| `DigitalFilter(feedforward, feedback)`, `.from_analog`, `.to_analog` | Declare a recurrence or use the bilinear substitution to convert a transfer. |
| `DigitalFilter.transfer_function`, `.poles`, `.zeros`, `.impulse_response`, `.frequency_response` | Inspect the transfer, repeated roots, time response, or response on the unit circle. |
| `DigitalFilter.jury_margins`, `.is_strictly_stable` | Derive the strict stability inequalities or test a rational specialization. |

## Guarantees, Internals & Verification

??? info "Mathematical contracts"

    - The direct unilateral transform is $\sum_{n\ge0}x[n]z^{-n}$. Its region of convergence (ROC) is sufficient; cancellation can widen it. Rational inversion works on a reduced transfer over $\mathbb Q(z)$ that is proper at infinity, handles repeated poles, and reports the maximal *causal* ROC.
    - Filter coefficients are listed in increasing delay for $A(z^{-1})y=B(z^{-1})x$, including nonzero $a_0$. Jury margins test the **declared** feedback recurrence, not merely the poles left in a reduced transfer. The symbolic margins all need to be strictly positive; the Boolean test requires rational specialization.
    - Tustin conversion requires a positive rational sample period $T$ and uses $s=(2/T)(z-1)/(z+1)$.

??? info "Rust entry points and limits"

    [`symrs-dsp`](../../crates/engineering/dsp/Cargo.toml) owns the implementation; see the [Python module](../../python/symrs/dsp.py), [type signatures](../../python/symrs/_domain_stubs.pyi#L9256), and [native bindings](../../crates/python/src/domains/engineering/dsp.rs). Exact scalar inputs can use rational strings such as `"1/3"`.

    | Rust entry point | Key operations |
    | --- | --- |
    | [`symrs_dsp::CausalSequence`](../../crates/engineering/dsp/src/lib.rs) | `Delta(delay)`, `Step`, `Ramp`, `Geometric(ratio)`, `PowerGeometric { ratio, power }`, `DampedCosine { ratio, omega }`, `DampedSine { ratio, omega }`; call `z_transform(variable)` or the free `z_transform(variable, sequence)`. |
    | `ZTransform`, `RegionOfConvergence` | Inspect `expression` and `roc` (`EntirePlane` or `Exterior(radius)`); use `add`, `scale`, `delay`, `advance(&prefix)`, `exponential_scale(a, initial_sample)`. |
    | `CausalRational`, `Pole` | `new(&transfer, &variable)`, `poles`, `zeros`, `impulse_series(count)` (no pole factorization needed); roots expose `location` and `multiplicity`. |
    | `InverseZTransform` | `inverse_z_transform(&transfer, &variable)`; inspect `roc`, `partial_fractions(&variable)`, and `sample(n)`. |
    | [`filter::DigitalFilter`](../../crates/engineering/dsp/src/filter.rs) | `from_coefficients(variable, &feedforward, &feedback)`, `from_transfer(&transfer, variable)`, `from_analog(&analog, &s, z, &period)`; `transfer`, `coefficient_domain`, `recurrence(&index, &input, &output)`, `poles`, `zeros`, `impulse_series`, `frequency_response`, `jury_margins`, `is_strictly_stable`, `to_analog(s, &period)`. |

    Rational Z inversion caps degree at 64; impulse-series requests cap the count at 4,096. Symbolic Jury tests cap feedback order at 8. Rust exposes `ZTransformError`, `RationalZError`, and `DigitalFilterError` on fallible results. Python maps native domain errors to `ValueError`; argument conversion can fail separately. A failure is not a verdict of instability.

??? info "Tests, demo, and benchmarks"

    - `cargo test -p symrs-dsp` includes the [Z-transform and Jury unit suite](../../crates/engineering/dsp/src/tests.rs), with repeated poles and symbolic margins.
    - `.venv/bin/python -B -m pytest -p no:cacheprovider python/tests/test_dsp.py -q` runs the [Python regressions](../../python/tests/test_dsp.py). The [engineering demo](../../demos/engineering_bio_verify.py#L66) transforms a geometric sequence and checks filter stability.
    - See the [benchmark and audit notes](../BENCHMARKS.md). This crate has no dedicated Cargo benchmark; the [workspace SymPy comparison](../../scripts/bench_sympy_vs_symrs.py) times generic symbolic-matrix operations, not this API.

[Documentation Index](../README.md)
