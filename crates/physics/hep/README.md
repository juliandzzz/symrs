# symrs-hep

Exact symbolic and numerical tools for high-energy physics in Rust. Compute spin and color factors or helicity amplitudes, generate and integrate tree processes, and turn loop graphs into integral families for reduction, master counting, and evaluation.

For Python, see the [High-Energy Physics guide](../../../docs/physics/hep.md) and [runnable full pipeline](../../../demos/hep_full_pipeline.py).

## Rust Quick Start

Trace a left-chiral projector using an explicit four-dimensional prescription, and contract a generator pair in compact $\mathrm{Sp}(4)$. Explicit groups share the fundamental trace normalization $T_F=1/2$.

```rust
use symrs_hep::{
    ColorExpr, Dimension, DiracChain, DiracElement, Expr, Gamma5Scheme, GaugeGroup, Index,
    dirac_trace_with_scheme,
};

let chain = DiracChain::new(vec![DiracElement::ProjL]).expect("Dirac chain");
let trace = dirac_trace_with_scheme(&chain, &Dimension::exact(4), Gamma5Scheme::FourDim)
    .expect("four-dimensional trace");
assert_eq!(trace.scalar_value(), Some(Expr::integer(2)));

let (a, i, j) = (
    Index::color_adj("a"),
    Index::color_fund("i"),
    Index::color_fund("j"),
);
let left = ColorExpr::generator(a.clone(), i.clone(), j.clone()).expect("generator");
let right = ColorExpr::generator(a, j, i).expect("generator");
let contracted = left.mul(&right).contract_with_group(&GaugeGroup::Sp(Expr::integer(4)))
    .expect("compact symplectic contraction");
assert_eq!(contracted.scalar_value(), Some(Expr::integer(5)));
```

Reduce a dotted massless bubble in a finite IBP seed window, then count the critical points of its top-sector Baikov cut at the exact sample $s=-1$.

```rust
use symrs_algebra::{RationalFunction, Symbol};
use symrs_hep::{
    BaikovRepresentation, CriticalPointSystem, IntegralFamily, KinematicPoint, SeedBounds,
};
use symrs_hep::ibp::IbpSystem;

let s = Symbol::new("s");
let family = IntegralFamily::massless_bubble(RationalFunction::variable(s.clone()))
    .expect("bubble family");
let target = family.integral(&[2, 1]).expect("target powers");
let targets = std::slice::from_ref(&target);
let system = IbpSystem::generate(&family, targets, SeedBounds::new(2, 0)).expect("seed system");
let reduction = system.reduce_direct(targets).expect("exact reduction");
assert_eq!(
    reduction.masters,
    [family.integral(&[1, 1]).expect("master powers")]
);

let baikov = BaikovRepresentation::from_family(&family).expect("Baikov representation");
let cut = baikov.maximal_cut(0b11).expect("cut both independent coordinates");
let point = KinematicPoint::from([(s, "-1".parse().expect("rational sample"))]);
let critical = CriticalPointSystem::from_baikov(&cut, &point).expect("critical ideal");
assert_eq!(critical.count().expect("finite critical algebra"), 1);
```

## Modules

| Module | Responsibility |
| :--- | :--- |
| [`lorentz`](src/lorentz/mod.rs) | Abstract-index tensors, Levi-Civita and Schouten identities, mostly-minus scalar products, `Kinematics` and `MultiPointKinematics`. Public through `index`, `tensor` and `kinematics`. |
| [`dirac`](src/dirac/mod.rs) | Exact Clifford contractions and traces in dimension $d$, with strict nonchiral, four-dimensional, NDR, Larin and BMHV prescriptions. |
| [`color`](src/color/mod.rs) | Exact SU(N), SO(N) and compact Sp(N) color contractions, traces and Casimirs; $N$ is the defining dimension and is even for Sp(N). |
| [`spinor`](src/spinor/mod.rs) | Spinor brackets and twistors, Parke–Taylor, massless Berends–Giele gluon and quark-line trees, and the DDM half-ladder color metric. |
| [`model`](src/model/mod.rs), [`amplitude`](src/amplitude/mod.rs) | Built-in and JSON models, non-executing UFO import, Wick-contracted diagrams, and supported spin/color-summed or initial-state averaged tree amplitudes. |
| [`phase_space`](src/phase_space/mod.rs) | Massless and massive RAMBO, a Breit–Wigner channel, Monte Carlo cross sections and binned observables. |
| [`pv`](src/pv/mod.rs) | Gram-based Lorentz projection at arbitrary rank, including mixed loop moments; one-loop Gram-free dimension shifts. |
| [`graph`](src/graph/mod.rs) | Half-edge Feynman graphs, canonical topology, DOT import, momentum routing, and the Symanzik polynomials $U,F$. |
| [`baikov`](src/baikov/mod.rs) | Standard and loop-by-loop Baikov Gram data, coordinate cuts, exact critical-algebra master counts, and Landau elimination. |
| [`ibp`](src/ibp/mod.rs) | Line-permutation symmetries, bounded tangent syzygies, symbolic recurrences, sparse direct and finite-field Laporta reduction, and the persistent reduction cache. |
| [`flow`](src/flow/mod.rs) | IBP-derived rational connections, certified univariate Moser–Lee $\epsilon$-form and hyperlog expansion, Pfaffian pullbacks, multiprecision transport and AMFlow seeds. |
| [`hyperlog`](src/hyperlog/mod.rs) | Hyperlogarithm and symbol algebra, Goncharov coproducts, compatibility-graph reduction, optional quadratic rationalization, and exact Euclidean graph periods. |
| [`sector`](src/sector/mod.rs) | Euclidean endpoint decomposition and Laurent subtraction, with numerical integration of the resulting finite coefficient integrands. |

## Conventions and scope

- Propagators use $D_i=q_i^2-m_i^2$ in mostly-minus signature. In the Dirac algebra $\operatorname{tr}1=4$ even with symbolic $d$; select a scheme for chiral input. Tensor projection assumes an invariant integration weight and a nondegenerate external Gram basis; the one-loop dimension shift avoids the Gram inverse.
- Laporta solves a finite seed system; a master in this system need not be globally irreducible. The modular path reconstructs rational functions from `Zp64` images and checks independent full solves; with at most one remaining symbol it also checks the exact row space. Multiple-symbol probe checks are not an exact row-space proof.
- Critical-point counts are exact at the supplied rational kinematic point; they do not prove genericity. Landau results are algebraic candidates, not a physical-sheet test. Sector quadrature targets the real Euclidean region.

## Tests and benchmarks

```sh
cargo test -p symrs-hep
cargo bench -p symrs-benches --bench ibp_reduction --bench graph_ibp
```

See [AGENTS.md](../../../AGENTS.md) for workspace contributor checks.
