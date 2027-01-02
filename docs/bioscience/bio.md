# Mathematical Biology

Use `symrs.bio` to derive a rate law, compute a likelihood on a fixed tree, or check a prediction of an idealized biological model. The package keeps supported model parameters symbolic and uses exact arithmetic for rational inputs. Its namespaces cover phylogenetics, population genetics, reaction kinetics, compartment models, biophysics, and pharmacology.

## Quick Start

Derive the steady-state production rate for an enzyme with two states: free ($E$) and substrate-bound ($ES$). Binding occurs at rate $2S$ for substrate concentration $S$; dissociation and catalysis return to the free state at rates $1$ and $2$. Only the catalytic transition makes product.

```python
from fractions import Fraction
from symrs.bio import systems

def production_rate(substrate):
    transitions = [
        systems.Transition(0, 1, 2 * substrate),
        systems.Transition(1, 0, 1),
        systems.Transition(1, 0, 2),
    ]
    enzyme = systems.KingAltman.derive(2, transitions, max_steps=40)
    return enzyme.rate_law(total_enzyme=3, yields=[0, 0, 1])

assert production_rate(Fraction(3, 2)).as_rational() == 3
assert production_rate(3).as_rational() == 4
```

$$
v(S) = k_{\mathrm{cat}} E_{\mathrm{tot}} \frac{S}{K_M + S}
= \frac{6S}{3/2 + S}, \qquad
K_M = \frac{k_{\mathrm{off}} + k_{\mathrm{cat}}}{k_{\mathrm{on}}} = \frac{3}{2}.
$$

![Kimura fixation probabilities versus scaled genic selection and a King–Altman enzyme saturation curve](../assets/figures/bio.svg){ .domain-figure }

*The fixation curves pass through their starting frequencies at neutral selection. The two-state enzyme’s product flux rises with substrate concentration and approaches its catalytic capacity.*

## Core Workflows

### Check the neutral limit of fixation

In a mutation-free Wright–Fisher diffusion with $N$ effective gene copies, start at allele frequency $p=1/10$ and set the genic selection coefficient $s$ to zero. The probability of reaching frequency $1$ before $0$ should equal the initial frequency.

```python
from fractions import Fraction
from symrs.bio import popgen

population = popgen.FrequencyDiffusion.wright_fisher(100)
p = Fraction(1, 10)
assert population.fixation_probability(p, genic=0).as_rational() == p
```

$$
q = 2Ns, \qquad
u(p; q) = \begin{cases}
\dfrac{1 - e^{-qp}}{1 - e^{-q}}, & q \ne 0,\\[4pt]
p, & q = 0.
\end{cases}
$$

### Compute a site likelihood by pruning

At one site, a leaf is observed in state $1$, so give it the likelihood vector `[0, 1]`. Rows of the branch transition matrix index the parent state; columns index the child state. Prune the tree and average over the root prior.

```python
from fractions import Fraction as F
from symrs.bio import phylogenetics

leaf = phylogenetics.LikelihoodTree.leaf([0, 1])
kernel = [[F(1, 4), F(3, 4)], [F(1, 2), F(1, 2)]]
tree = phylogenetics.LikelihoodTree.branch([(kernel, leaf)], states=2)
likelihood = tree.site_likelihood([F(1, 4), F(3, 4)])
assert likelihood.as_rational() == F(9, 16)
```

$$
\mathcal{L} = \tfrac{1}{4}\cdot\tfrac{3}{4} + \tfrac{3}{4}\cdot\tfrac{1}{2} = \tfrac{9}{16}.
$$

### Compute the mean helicity of a short chain

Use the Zimm–Bragg helix–coil model to compute the partition sum and helical fraction for an idealized two-site chain. The model weights the start of a helical run and each helical site; the fraction is the weighted site count divided by both chain length and partition sum.

```python
from fractions import Fraction
from symrs.bio import biophysics

chain = biophysics.zimm_bragg(2, 2, 3)
assert chain.partition_sum.as_rational() == 31
helicity = chain.helicity()
assert helicity is not None and helicity.as_rational() == Fraction(24, 31)
```

### Pharmacology & QSP

Use `symrs.bio.pharmacology` to check what a model can identify, derive drug and receptor balances, and certify concentration bounds for a linear one-compartment model. Structural identifiability here is generic over complex parameters with free initial states and free known inputs. It does not show that a parameter can be estimated from a sampled or noisy experiment.

The model $\dot{x}=p^2$, $y=x$ illustrates finite ambiguity: observing the output determines $p^2$ but cannot distinguish the two generic values of $p$.

```python
from symrs import E
from symrs.bio import pharmacology as pk

model = pk.RationalOde("t", [("x", "p**2")], ["p"], [], [("y", "x")])
assert model.analyze_local().parameters == [("p", True)]
assert model.analyze_global().parameters == [("p", 2)]  # degree two
io = model.input_output_characteristic_set()
assert io.reduce(io.coordinate("y", 1) - E("p**2")).as_rational() == 0
```

For target-mediated drug disposition (TMDD), `TmddRates.rhs` gives the full balances. Use `BindingReduction.QuasiEquilibrium` or `QuasiSteadyState` for the slow balances; `michaelis_menten_limit` drops bound-drug inertia for a fixed receptor pool. `ForwardSensitivity.derive` builds symbolic forward sensitivities and can emit C99 or Rust source.

For a separate linear repeated-dose model, the intravenous bolus peak is $C_{\max}=D/[V(1-e^{-k\tau})]$. The example certifies the entire steady-state cycle over a dose interval of possible amounts, not just at a nominal dose.

```python
from fractions import Fraction

from symrs.bio import pharmacology as pk
from symrs.numerics import RealBall

regimen = pk.RepeatedRegimen(dose=1, interval=1, volume=1, elimination_rate=1)
assert regimen.steady_state(pk.RepeatedRoute.iv_bolus()).auc_tau.as_rational() == 1

one = RealBall(1, precision=80)
amount = RealBall.from_bounds(1, Fraction(11, 10), precision=80)
parameters = pk.DoseParameterBox(amount, one, one, one, pk.DosingRoute.iv_bolus())
window = pk.TherapeuticWindow(Fraction(1, 2), 2)
check = pk.certify_therapeutic_window(parameters, window)
assert check.status == "certified" and check.extrema is not None
assert check.extrema.trough.lower >= window.minimum
assert check.extrema.peak.upper <= window.maximum
```

An `inconclusive` result does not certify safety or violation. `BolusSchedule.nlp(window)` instead formulates a finite scheduling problem; its `kkt_system` gives necessary optimality conditions, not a certificate of a global optimum. Both workflows concern the stated mathematical models, not clinical dosing guidance.

`BindingPolynomial.mwc` and `.knf` model concerted and sequential binding. For example, `BindingPolynomial.mwc(2, 1, 2, 4).certify(1).fractional_occupancy` is exactly `Fraction(5, 13)`. `BlissCertificate` compares fractional effects against independence; `LoeweIsobole` compares dose pairs against additivity at a fixed effect. These use different reference models.

## Module Map & Reference

| Python namespace | Rust Source | Highlights |
| :--- | :--- | :--- |
| `symrs.bio.phylogenetics` | `crates/bioscience/bio/src/phylogenetics/` | Reversible DNA substitution models (JC69, K80, F81, HKY85, TN93, GTR), stationary currents, expected substitutions, closed-form/spectral transition kernels & cubic resolvents, Walsh/Hadamard Fourier transforms, quartet Gröbner-basis toric invariants (`symrs-algebra`), CFN identifiability, and Felsenstein pruning likelihood polynomials |
| `symrs.bio.popgen` | `crates/bioscience/bio/src/popgen/` | Wright–Fisher & Moran diffusion generators (`symrs-sde`), exact Kimura fixation probability & conditional/unconditional absorption times, Wright stationary densities, arbitrary-order Kingman coalescent moments, Watterson / Tajima's $D$ / Fay–Wu's $H$ constants, piecewise/exponential demography hazards, and two-locus Ohta–Kimura LD moments |
| `symrs.bio.systems` | `crates/bioscience/bio/src/systems/` | King–Altman spanning-tree exact enzyme rate laws, stoichiometric nullspaces & exact Elementary Flux Modes (EFMs) (`symrs-crnt`), Kummer/confluent-hypergeometric Telegraph gene-expression CME distributions, Fano/variance noise decomposition, polynomial moment closures, and compartmental PK/PD Laplace transfer functions, AUC, terminal half-life & identifiability fibers |
| `symrs.bio.epidemiology` | `crates/bioscience/bio/src/epidemiology/` | Automated labelled-flow Next-Generation Matrix ($F, V$) decomposition and symbolic/algebraic $R_0 = \rho(FV^{-1})$, DFE Routh–Hurwitz stability (`symrs-control`), semialgebraic endemic loci & backward-bifurcation certificates, Lotka–Volterra coexistence, Replicator–Mutator / Price equations, and Adaptive Dynamics ESS/CSS classification |
| `symrs.bio.biophysics` | `crates/bioscience/bio/src/biophysics/` | DNA Zimm–Bragg & Poland–Scheraga helix–coil transfer sums, RNA noncrossing secondary-structure generating functions & asymptotics, FJC & exact thermodynamic low-load WLC Taylor series, planar neural models (FitzHugh–Nagumo, Morris–Lecar, Wilson–Cowan, reduced Hodgkin–Huxley) with `symrs-control::hopf` Lyapunov coefficients, and cable-equation Green's functions |
| `symrs.bio.pharmacology` | `crates/bioscience/bio/src/pharmacology/identifiability/` | Rational ODE local/global identifiability, differential input–output characteristic sets, and minimal state measurements |
| `symrs.bio.pharmacology` | `crates/bioscience/bio/src/pharmacology/tmdd/` | Full TMDD, QE/QSS and Michaelis–Menten reductions, periodic steady state, forward sensitivities, and C99/Rust kernels |
| `symrs.bio.pharmacology` | `crates/bioscience/bio/src/pharmacology/dosing/` | Therapeutic-window enclosure certificates and counterexamples; bolus-schedule sparse NLP and KKT conditions |
| `symrs.bio.pharmacology` | `crates/bioscience/bio/src/pharmacology/allostery/` | MWC and KNF binding, Hill and occupancy certificates, single-site competition, and Bliss/Loewe comparisons |

See the [Python facade](../../python/symrs/bio.py), [type signatures](../../python/symrs/_bio_stubs.pyi), and [native bindings](../../crates/python/src/domains/bioscience/bio/mod.rs) for the exposed API. The [crate guide](https://github.com/juliandzzz/symrs/blob/main/crates/bioscience/bio/README.md) covers Rust usage; the [Python tests](../../python/tests/test_bio.py) and [pharmacology tests](../../python/tests/test_pharmacology.py) check exact results and boundary cases.

[Documentation Index](../index.md)
