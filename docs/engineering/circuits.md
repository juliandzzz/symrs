# Analog Circuits

Use `symrs.circuits` to derive an exact transfer function or impedance from the connections and values of a linear circuit. The solver works in the Laplace domain, where resistors, capacitors, and inductors can be handled in the same equation system.

## Quick Start

Drive a resistor, inductor, and capacitor in series, then read the voltage across the capacitor at node 3. Keep the component values symbolic and specify the source and output probe to get the low-pass transfer.

```pycon
>>> from symrs import E
>>> from symrs.circuits import Component, Netlist, Probe
>>> rlc = Netlist([
...     ("Vin", Component.voltage_source((1, 0), 1)),
...     ("R1", Component.resistor((1, 2), "R")),
...     ("L1", Component.inductor((2, 3), "L")),
...     ("C1", Component.capacitor((3, 0), "C")),
... ])
>>> transfer = rlc.transfer_function("Vin", Probe.voltage(3))
>>> denominator = E("L*C*s**2 + R*C*s + 1")
>>> assert (transfer * denominator).expand().as_rational() == (1, 1)
```

$$
H(s)=\frac{1}{LCs^2+RCs+1},\qquad
\big|H(j\omega)\big|=\frac{1}{\sqrt{(1-LC\omega^2)^2+(RC\omega)^2}},\qquad
\arg H(j\omega)=-\arg\!\left(1-LC\omega^2+jRC\omega\right)\pmod{2\pi}.
$$

![Series RLC low-pass circuit and Bode magnitude and phase as resistance varies](../assets/figures/circuits.svg){ .domain-figure }

## Core Workflows

### Solve at a nominal drive or measure an impedance

Modified nodal analysis (MNA) combines node-current balances with branch equations. For this RC version, the nominal source amplitude is 2. Compare the resulting node voltage and resistor current with the transfer for a unit source and the output impedance for a suppressed source.

```pycon
>>> from symrs import E
>>> from symrs.circuits import Component, Netlist, Probe
>>> rc = Netlist([
...     ("Vin", Component.voltage_source((1, 0), 2)),
...     ("R1", Component.resistor((1, 2), 1)),
...     ("C1", Component.capacitor((2, 0), 1)),
... ])
>>> output = Probe.voltage(2)
>>> voltage, current = rc.solve([output, Probe.current("R1")])
>>> assert voltage == E("2/(1+s)") and current == E("2-2/(1+s)")
>>> assert rc.transfer_function("Vin", output) == E("1/(1+s)")
>>> assert rc.port_impedance((2, 0)) == E("1/(1+s)")
```

$$
V_2(s)=\frac{2}{1+s},\qquad I_{R_1}(s)=2-\frac{2}{1+s},\qquad
H(s)=\frac{1}{1+s},\qquad Z_{\mathrm{out}}(s)=\frac{1}{1+s}.
$$

### See how resistance changes the Bode response

Reuse the RLC `rlc` netlist from the quick start. Bode sensitivity returns the local change in log magnitude and phase per proportional change in the requested parameter. Here that parameter is $R$.

```pycon
>>> magnitude, phase = rlc.bode_sensitivity("Vin", Probe.voltage(3), "omega", "R")
>>> d = E("(1-C*L*omega**2)**2 + (C*R*omega)**2")
>>> assert magnitude == -E("C**2*R**2*omega**2") / d
>>> assert phase == -E("C*R*omega*(1-C*L*omega**2)") / d
```

$$
D=(1-LC\omega^2)^2+(RC\omega)^2,\qquad
R\,\partial_R\ln|H(j\omega)|=-\frac{(RC\omega)^2}{D},\qquad
R\,\partial_R\arg H(j\omega)=-\frac{RC\omega(1-LC\omega^2)}{D}.
$$

## API at a Glance

| `symrs.circuits` entry point | Use it to… |
| --- | --- |
| `Component.resistor`, `.capacitor`, `.inductor`, `.voltage_source`, `.current_source` | Specify a two-terminal branch in positive-to-negative order. |
| `Component.vccs`, `.vcvs`, `.cccs`, `.ccvs`, `.ideal_opamp` | Add a controlled source or ideal op-amp. |
| `Netlist(components, laplace="s")`, `Probe.voltage`, `Probe.current` | Name the branches and select a node-pair voltage or branch current. |
| `Netlist.solve`, `.transfer_function`, `.port_impedance` | Measure a nominal solution, one source’s transfer, or the impedance at a port. |
| `Netlist.bode_sensitivity` | Get exact log-magnitude and local phase sensitivities of a transfer. |
| `Circuit.from_spice`, `SpiceNetlist.to_spice`, `Circuit.to_spice` | Exchange linear SPICE decks; use the parsed deck for named nodes and parameters. |

See [Interoperability & External Solvers](../compute/interoperability.md#robotics-circuits-and-native-code) for a SPICE transfer example and the supported netlist subset.

## Guarantees, Internals & Verification

??? info "Mathematical contracts"

    - MNA solves linear Laplace-domain netlists with zero initial conditions. Node `0` is ground, and branch current points from the positive to the negative terminal. Transfer functions excite one independent source at unit amplitude; impedance suppresses independent sources and probes the voltage under a unit port current. Dependent devices remain active. Exact solves may retain nonzero conditions on component values or on the solution.
    - For a nonzero reduced response $H$, Bode sensitivity returns $p\,\partial_p\ln|H(j\omega)|$ and $p\,\partial_p\arg H(j\omega)$ with real parameters and frequency, away from response zeros and poles. The second component is a local phase derivative in radians, not an unwrapped phase. Multiply the first by $20/\ln 10$ for dB sensitivity.
    - The Python Bode call works on the generic reduced rational transfer. Keep the original circuit’s solvability restrictions when using the result.

??? info "Rust entry points and limits"

    [`symrs-circuits`](../../crates/engineering/circuits/Cargo.toml) owns the implementation; see the [Python module](../../python/symrs/circuits.py), [type signatures](../../python/symrs/_domain_stubs.pyi#L10280), and [native bindings](../../crates/python/src/domains/engineering/circuits.rs). Exact scalar inputs can use rational strings such as `"1/3"`.

    | Rust entry point | Key operations |
    | --- | --- |
    | [`symrs_circuits::Node`](../../crates/engineering/circuits/src/lib.rs), `Port` | `Node::new(label)` with `0` for ground; `Port::new(positive, negative)` or `Port::grounded(positive)`. |
    | `Component`, `Probe` | `Resistor(Port, Expr)`, `Capacitor`, `Inductor`, `VoltageSource`, `CurrentSource`, `Vccs`, `Vcvs`, `Cccs`, `Ccvs`, `IdealOpAmp`; probe with `Voltage(port)` or `Current(&branch)`. |
    | `Netlist`, `CircuitSolution` | `Netlist::new(&laplace, components)` with `(Symbol, Component)` pairs; `solve`, `transfer_function(&input, output)`, `impedance(port)`; `measure(probe)` at nominal independent drives on a solved circuit. |
    | [`BodeSensitivity`](../../crates/engineering/circuits/src/sensitivity.rs) | `from_response(&response, &laplace, &angular_frequency, &parameter)`, `log_magnitude`, `phase_radians`; the free `normalized_sensitivity(&response, &parameter)` computes $(p/H)\,\partial H/\partial p$. |

    A netlist accepts up to 256 components, subject to matrix-solve limits. Rust exposes `CircuitError` and `SensitivityError` on fallible results. Python maps native domain errors to `ValueError`; argument conversion can fail separately.

??? info "Tests, demo, and benchmarks"

    - `cargo test -p symrs-circuits` includes the [MNA unit suite](../../crates/engineering/circuits/src/tests.rs), with RC and RLC responses.
    - `.venv/bin/python -B -m pytest -p no:cacheprovider python/tests/test_circuits.py -q` runs the [Python regressions](../../python/tests/test_circuits.py). The [engineering demo](../../demos/engineering_bio_verify.py#L71) derives a symbolic RC response.
    - See the [benchmark and audit notes](../BENCHMARKS.md). This crate has no dedicated Cargo benchmark; the [workspace SymPy comparison](../../scripts/bench_sympy_vs_symrs.py) times generic symbolic-matrix operations, not this API.

[Documentation Index](../README.md)
