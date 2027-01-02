//! Exact associators for standard multiplicity-free fusion categories.

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs::{ExactConstant, Expr, cos, exp, pi};

use super::{FSymbolKey, FSymbols, FusionCategory, FusionRing};
use crate::topological_order::error::{Result, TopologicalOrderError, TopologicalOrderLimits};

/// The pointed fusion ring of the cyclic group of order `n`, labeled `0..n-1`.
pub fn zn_fusion_ring(n: usize) -> Result<FusionRing> {
    check_rank(n)?;
    let labels = (0..n).map(|a| a.to_string()).collect();
    let duals = (0..n).map(|a| (n - a) % n).collect();
    multiplicity_free_ring(labels, duals, |a, b, c| (a + b) % n == c)
}

/// The pointed category `Vec(Z_n)` with trivial associator.
pub fn zn_category(n: usize) -> Result<FusionCategory> {
    zn_twisted_category(n, 0)
}

/// The pointed category `Vec^ω(Z_n)` with cocycle class `omega_p` modulo `n`.
///
/// The associator on `[a, b, c]` is `exp(2πi p a ⌊(b+c)/n⌋ / n)`.
pub fn zn_twisted_category(n: usize, omega_p: usize) -> Result<FusionCategory> {
    let ring = zn_fusion_ring(n)?;
    let p = omega_p % n;
    category_from_entries(ring, |FSymbolKey { a, b, c, .. }| {
        let phase = p * a * ((b + c) / n) % n;
        match phase {
            0 => Expr::integer(1),
            _ if 2 * phase == n => Expr::integer(-1),
            _ => exp(Expr::mul([
                rational(2 * phase, n),
                pi(),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            ])),
        }
    })
}

/// The `Vec(Z₂)` input category of the toric-code string-net model.
pub fn toric_code_category() -> Result<FusionCategory> {
    zn_category(2)
}

/// The `Vec^ω(Z₂)` input category of the double-semion string-net model.
pub fn double_semion_category() -> Result<FusionCategory> {
    zn_twisted_category(2, 1)
}

/// The Fibonacci fusion ring with labels `1, τ` and `τ ⊗ τ = 1 ⊕ τ`.
pub fn fibonacci_ring() -> Result<FusionRing> {
    multiplicity_free_ring(named_labels(["1", "τ"]), vec![0, 1], |a, b, c| {
        match (a, b) {
            (0, _) | (_, 0) => c == a + b,
            _ => true,
        }
    })
}

/// The unitary Fibonacci category with the positive off-diagonal gauge.
pub fn fibonacci_category() -> Result<FusionCategory> {
    let inverse_phi = inverse_golden_ratio();
    let off_diagonal = positive_sqrt(inverse_phi.clone());
    category_from_entries(fibonacci_ring()?, |FSymbolKey { a, b, c, d, e, f }| {
        if [a, b, c, d] != [1; 4] {
            return Expr::integer(1);
        }
        match (e, f) {
            (0, 0) => inverse_phi.clone(),
            (1, 1) => -inverse_phi.clone(),
            _ => off_diagonal.clone(),
        }
    })
}

/// The Ising fusion ring, in the order `1, σ, ψ`.
pub fn ising_ring() -> Result<FusionRing> {
    multiplicity_free_ring(
        named_labels(["1", "σ", "ψ"]),
        vec![0, 1, 2],
        |a, b, c| match (a, b) {
            (0, _) | (_, 0) => c == a + b,
            (1, 1) => c != 1,
            (2, 2) => c == 0,
            _ => c == 1,
        },
    )
}

/// The unitary Ising category, with the Hadamard `F` block on `σ ⊗ σ ⊗ σ → σ`.
pub fn ising_category() -> Result<FusionCategory> {
    let h = positive_sqrt(rational(1, 2));
    category_from_entries(ising_ring()?, |FSymbolKey { a, b, c, d, e, f }| {
        match [a, b, c, d] {
            [1, 1, 1, 1] if e == 2 && f == 2 => -h.clone(),
            [1, 1, 1, 1] => h.clone(),
            [1, 2, 1, 2] | [2, 1, 2, 1] => Expr::integer(-1),
            _ => Expr::integer(1),
        }
    })
}

/// The level-`k` truncated `SU(2)` fusion ring, in doubled-spin labels `0..=k`.
pub fn su2_k_ring(k: usize) -> Result<FusionRing> {
    if k == 0 {
        return Err(TopologicalOrderError::InvalidParameter {
            detail: "SU(2) level must be positive".to_owned(),
        });
    }
    let rank = k.saturating_add(1);
    check_rank(rank)?;
    let labels = (0..rank).map(|a| a.to_string()).collect();
    multiplicity_free_ring(labels, (0..rank).collect(), |a, b, c| {
        c >= a.abs_diff(b) && c <= (a + b).min(2 * k - a - b) && (a + b + c).is_multiple_of(2)
    })
}

/// The unitary `SU(2)_k` category in the vacuum-normalized quantum Racah gauge.
pub fn su2_k_category(k: usize) -> Result<FusionCategory> {
    let ring = su2_k_ring(k)?;
    let quantum = QuantumFactorials::new(k);
    category_from_entries(ring, |key| quantum.recoupling(key))
}

/// The pointed category `Vec(S₃)` with the trivial associator.
pub fn vec_s3_category() -> Result<FusionCategory> {
    let labels = named_labels(["1", "(123)", "(132)", "(12)", "(13)", "(23)"]);
    let ring = multiplicity_free_ring(labels, vec![0, 2, 1, 3, 4, 5], |a, b, c| {
        s3_product(a, b) == c
    })?;
    category_from_entries(ring, |_| Expr::integer(1))
}

/// The representation ring of `S₃`, ordered as `1, ε, π` (trivial, sign, standard).
pub fn rep_s3_ring() -> Result<FusionRing> {
    multiplicity_free_ring(
        named_labels(["1", "ε", "π"]),
        vec![0, 1, 2],
        |a, b, c| match (a, b) {
            (0, _) | (_, 0) => c == a + b,
            (1, 1) => c == 0,
            (2, 2) => true,
            _ => c == 2,
        },
    )
}

/// The unitary category `Rep(S₃)` in a real, orthonormal Clebsch–Gordan gauge.
pub fn rep_s3_category() -> Result<FusionCategory> {
    category_from_entries(rep_s3_ring()?, s3_recoupling)
}

fn check_rank(rank: usize) -> Result<()> {
    let limit = TopologicalOrderLimits::default().max_rank;
    if rank == 0 {
        Err(TopologicalOrderError::EmptyObjects)
    } else if rank > limit {
        Err(TopologicalOrderError::LimitExceeded {
            resource: "max_rank",
            limit,
        })
    } else {
        Ok(())
    }
}

fn named_labels<const N: usize>(labels: [&str; N]) -> Vec<String> {
    labels.into_iter().map(str::to_owned).collect()
}

fn multiplicity_free_ring(
    labels: Vec<String>,
    duals: Vec<usize>,
    allowed: impl Fn(usize, usize, usize) -> bool,
) -> Result<FusionRing> {
    let rank = labels.len();
    let rules = (0..rank)
        .map(|a| {
            (0..rank)
                .map(|b| (0..rank).map(|c| usize::from(allowed(a, b, c))).collect())
                .collect()
        })
        .collect();
    FusionRing::from_tensor(labels, duals, rules)
}

fn category_from_entries(
    ring: FusionRing,
    entry: impl Fn(FSymbolKey) -> Expr,
) -> Result<FusionCategory> {
    let rank = ring.rank();
    let channels: Vec<Vec<Vec<usize>>> = (0..rank)
        .map(|a| (0..rank).map(|b| ring.outputs(a, b).collect()).collect())
        .collect();
    let mut symbols = FSymbols::new();
    for (a, row) in channels.iter().enumerate().skip(1) {
        for (b, ab) in row.iter().enumerate().skip(1) {
            for (c, bc) in channels[b].iter().enumerate().skip(1) {
                for &e in ab {
                    for &d in &channels[e][c] {
                        for &f in bc.iter().filter(|&&f| ring.n(a, f, d) != 0) {
                            let key = FSymbolKey { a, b, c, d, e, f };
                            symbols.insert(key, entry(key));
                        }
                    }
                }
            }
        }
    }
    FusionCategory::new(ring, symbols)
}

fn rational(numerator: impl Into<BigInt>, denominator: impl Into<BigInt>) -> Expr {
    Expr::rational(numerator, denominator).expect("catalog denominator is nonzero")
}

fn inverse_golden_ratio() -> Expr {
    Expr::mul([
        rational(1, 2),
        Expr::add([positive_sqrt(Expr::integer(5)), Expr::integer(-1)]),
    ])
}

fn positive_sqrt(value: Expr) -> Expr {
    Expr::pow_rational(value, BigRational::new(1.into(), 2.into()))
        .expect("catalog radicand is positive")
        .without_conditions()
}

struct QuantumFactorials {
    level: usize,
    bases: Vec<Expr>,
    factorials: Vec<Vec<i32>>,
}

impl QuantumFactorials {
    fn new(level: usize) -> Self {
        let bases = Self::quantum_bases(level);
        let mut table = Self {
            level,
            factorials: vec![vec![0; bases.len()]],
            bases,
        };
        let mut running = table.factorials[0].clone();
        for index in 1..=level + 1 {
            table.add_integer_power(&mut running, index);
            table.factorials.push(running.clone());
        }
        table
    }

    fn quantum_bases(level: usize) -> Vec<Expr> {
        match level {
            1 => Vec::new(),
            2 => vec![positive_sqrt(Expr::integer(2))],
            3 => vec![inverse_golden_ratio()],
            4 => vec![positive_sqrt(Expr::integer(3)), Expr::integer(2)],
            _ => {
                let angle = Expr::mul([pi(), rational(1, level + 2)]);
                let delta = Expr::mul([Expr::integer(2), cos(angle)]);
                let mut previous = Expr::integer(1);
                let mut current = delta.clone();
                let mut bases = Vec::new();
                // [j+1] = 2cos(π/(k+2))[j] - [j-1]; [k+2-j] = [j].
                for _ in 2..=(level + 2) / 2 {
                    bases.push(current.clone());
                    let next = Expr::add([Expr::mul([delta.clone(), current.clone()]), -previous]);
                    previous = current;
                    current = next;
                }
                bases
            }
        }
    }

    fn recoupling(&self, FSymbolKey { a, b, c, d, e, f }: FSymbolKey) -> Expr {
        let triangles = [[a, b, e], [c, d, e], [b, c, f], [a, d, f]];
        let lower = triangles.map(|t| t.iter().sum::<usize>() / 2);
        let upper = [a + b + c + d, a + c + e + f, b + d + e + f].map(|u| u / 2);
        let mut squared_prefactor = vec![0; self.bases.len()];
        self.add_integer_power(&mut squared_prefactor, e + 1);
        self.add_integer_power(&mut squared_prefactor, f + 1);
        for (tri, t) in triangles.into_iter().zip(lower) {
            for label in tri {
                self.add_factorial_powers(&mut squared_prefactor, t - label, 1);
            }
            self.add_factorial_powers(&mut squared_prefactor, t + 1, -1);
        }
        let radicand = self.monomial(squared_prefactor.iter().map(|n| n.rem_euclid(2)));
        let outside: Vec<_> = squared_prefactor.iter().map(|n| n.div_euclid(2)).collect();
        let first = lower.into_iter().max().expect("four triangle sums");
        let last = upper.into_iter().min().expect("three quadrilateral sums");
        // Terms beyond k have a factor [k+2] = 0 in [z+1]! and no zero denominator.
        let sum = Expr::add((first..=last.min(self.level)).map(|z| {
            let mut powers = outside.clone();
            self.add_factorial_powers(&mut powers, z + 1, 1);
            for t in lower {
                self.add_factorial_powers(&mut powers, z - t, -1);
            }
            for u in upper {
                self.add_factorial_powers(&mut powers, u - z, -1);
            }
            let term = self.monomial(powers);
            if (z + upper[0]).is_multiple_of(2) {
                term
            } else {
                -term
            }
        }));
        Expr::mul([positive_sqrt(radicand), sum])
    }

    fn add_integer_power(&self, powers: &mut [i32], n: usize) {
        let index = n.min(self.level + 2 - n);
        if index > 1 {
            // The k=3 basis is φ⁻¹, so the common value [2] = [3] is its reciprocal.
            powers[index - 2] += if self.level == 3 { -1 } else { 1 };
        }
    }

    fn add_factorial_powers(&self, powers: &mut [i32], n: usize, sign: i32) {
        for (power, count) in powers.iter_mut().zip(&self.factorials[n]) {
            *power += sign * count;
        }
    }

    fn monomial(&self, powers: impl IntoIterator<Item = i32>) -> Expr {
        Expr::mul(
            self.bases
                .iter()
                .zip(powers)
                .filter(|&(_, n)| n != 0)
                .map(|(base, n)| {
                    // Every basis element is positive, as [j] = sin(jθ)/sin(θ) for 0 < jθ < π.
                    let power = Expr::pow(base.clone(), n).expect("positive quantum-integer basis");
                    if n < 0 {
                        power.without_conditions()
                    } else {
                        power
                    }
                }),
        )
    }
}

fn s3_product(a: usize, b: usize) -> usize {
    // Encode r^j s^i as j + 3i, with s r s = r^(-1).
    let rotation_b = if a < 3 { b % 3 } else { 3 - b % 3 };
    (a % 3 + rotation_b) % 3 + 3 * ((a / 3) ^ (b / 3))
}

fn s3_recoupling(FSymbolKey { a, b, c, d, e, f }: FSymbolKey) -> Expr {
    let mut overlap = 0;
    // By Schur's lemma the overlap is scalar on d; take its first diagonal entry.
    for i in 0..s3_dimension(a) {
        for j in 0..s3_dimension(b) {
            for k in 0..s3_dimension(c) {
                let left: i64 = (0..s3_dimension(e))
                    .map(|u| s3_cg([a, b, e], [i, j, u]) * s3_cg([e, c, d], [u, k, 0]))
                    .sum();
                let right: i64 = (0..s3_dimension(f))
                    .map(|v| s3_cg([b, c, f], [j, k, v]) * s3_cg([a, f, d], [i, v, 0]))
                    .sum();
                overlap += left * right;
            }
        }
    }
    let roots = [[a, b], [e, c], [b, c], [a, f]]
        .into_iter()
        .filter(|pair| *pair == [2, 2])
        .count();
    let coefficient = rational(overlap, 1_i64 << (roots / 2));
    if roots.is_multiple_of(2) {
        coefficient
    } else {
        Expr::mul([coefficient, positive_sqrt(rational(1, 2))])
    }
}

fn s3_dimension(label: usize) -> usize {
    if label == 2 { 2 } else { 1 }
}

/// Numerators of the isometries `c → a ⊗ b`, with an extra `1/√2` for `π ⊗ π`.
fn s3_cg([a, b, c]: [usize; 3], [i, j, k]: [usize; 3]) -> i64 {
    // In the plane model of π, r rotates by 2π/3 and s acts as diag(1, -1).
    const J: [[i64; 2]; 2] = [[0, -1], [1, 0]];
    match (a, b, c) {
        (0, _, _) | (_, 0, _) => i64::from(i + j == k),
        (1, 1, 0) => 1,
        (1, 2, 2) => J[j][k],
        (2, 1, 2) => J[i][k],
        (2, 2, 0) => i64::from(i == j),
        (2, 2, 1) => J[j][i],
        (2, 2, 2) => [[[1, 0], [0, -1]], [[0, -1], [-1, 0]]][k][i][j],
        _ => unreachable!("Clebsch–Gordan inclusions are evaluated only for admissible triples"),
    }
}
