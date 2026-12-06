# SymRS Theoretical Computer Science

`symrs-tcs` computes exact finite invariants and checks certificates over the rationals. Use it when the distinction between an optimum and a numerical estimate matters: a dual witness rules out a low-degree approximant, a polynomial identity refutes a system of equations, or a voltage vector certifies effective resistance.

## A certified competitive ratio

With a purchase price of three and daily rent of one, the optimal discrete randomized ski-rental ratio against an oblivious adversary is **27/19**. The solver produces both a feasible adversarial distribution and matching dual multipliers.

```rust
use num_rational::BigRational;
use symrs_tcs::{TcsLimits, algorithms::{certify_competitive_ratio, randomized_ski_rental}};

fn main() -> Result<(), symrs_tcs::TcsError> {
    let lp = randomized_ski_rental(3, TcsLimits::default())?;
    let proof = certify_competitive_ratio(&lp, Default::default())?;
    assert_eq!(proof.objective_value, BigRational::new(27.into(), 19.into()));
    assert_eq!(proof.objective_value, proof.boundedness.objective_upper_bound);
    Ok(())
}
```

## What the five modules compute

| Module | Operations and conventions |
| --- | --- |
| `boolean` | Exact Walsh coefficients, influences and noise operators; bounded block sensitivity and minimum certificates; layer symmetrization and minimax approximants with dual witnesses. Bit zero denotes coordinate zero. Boolean Fourier values use `false → +1`, `true → −1`; Boolean approximate degree uses `0/1`. Arbitrary rational cube tables specify their own encoding. |
| `algebraic_complexity` | Partial-derivative and shifted-partial matrices; Jacobian rank over the characteristic-zero function field; binary catalecticants and squarefree apolar witnesses for Waring rank **over the algebraic closure of Q**. Brent residuals certify a tensor-rank *upper* bound. Includes Strassen’s seven-term algorithm and its 49-term tensor square. |
| `proof_complexity` | Bounded-degree Nullstellensatz cofactor search; replay of PC/PCR, resolution and cutting-planes derivations; Boolean quotient reduction, moment and localizing matrices, exact PSD factors and Positivstellensatz certificates. Search failure at one degree is not a satisfiability proof. |
| `algorithms` | Master and Akra–Bazzi analysis for positive rational contractions and nonnegative sums of rational-power/integer-log tolls; factor-revealing LPs for ski rental, online matching and greedy cover; symbolic Chernoff bounds for named MGF families, local-lemma witnesses and exact Shearer tests. The finite harmonic matching relaxation is not an all-instances RANKING guarantee. |
| `spectral_graph` | Weighted multigraph Laplacians, matrix-tree cofactors, resistances and walk commute times; unit-weight Hashimoto/Ihara and regular-graph Ramanujan tests; Tutte and derived counting polynomials. Combinatorial polynomials use the underlying edge multiset, not conductances. |

`TcsLimits` bounds state spaces, dense entries and algorithm-specific work units. Some solvers additionally take arithmetic limits. A `LimitExceeded` error means **not decided**; unsupported inputs are not approximated by a floating-point result. The APIs distinguish certificate validity from generator success.

Run `cargo test -p symrs-tcs --all-targets` to exercise the engines, including forged evidence and cross-checks against independent SymRS solvers. For repository conventions see the [contributor instructions](../../../AGENTS.md).
