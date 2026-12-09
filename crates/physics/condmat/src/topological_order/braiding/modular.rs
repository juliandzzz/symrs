//! Ribbon traces and exact modular identities in the dual-index Hopf-link convention.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs::{Expr, ln, sqrt};

use super::{BraidedCategory, invalid_braiding, inverse, phase};
use crate::topological_order::error::{Result, TopologicalOrderError};
use crate::topological_order::fusion::{
    FusionRing, expr_conj, expr_is_zero, expr_simplify, phase_argument,
};

/// Exact ribbon data, including the possibly singular normalized Hopf-link matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModularData {
    ring: FusionRing,
    s_matrix: Vec<Vec<Expr>>,
    t_diagonal: Vec<Expr>,
    gauss_sum_plus: Expr,
    gauss_sum_minus: Expr,
    chiral_central_charge_mod_8: Option<BigRational>,
    total_quantum_dimension: Expr,
    topological_entanglement_entropy: Expr,
}

impl BraidedCategory {
    /// Computes the normalized Hopf links, twists, and Gauss sums from balanced ribbon data.
    /// A nontrivial Müger center gives singular `S`; use [`ModularData::is_modular`] to test it.
    pub fn modular_data(&self) -> Result<ModularData> {
        let ring = self.ring();
        let dimensions = ring.quantum_dimensions()?;
        let twists = self.twists_with_dimensions(&dimensions)?;
        if !self.balanced(&twists) {
            return Err(invalid_braiding("ribbon balancing failed".into()));
        }
        ModularData::from_ribbon(ring.clone(), &dimensions, twists)
    }
}

impl ModularData {
    /// The Hopf-link matrix `S`, with the second label dualized.
    #[must_use]
    pub fn s_matrix(&self) -> &[Vec<Expr>] {
        &self.s_matrix
    }

    /// The diagonal of `T`, without a central-charge prefactor.
    #[must_use]
    pub fn t_diagonal(&self) -> &[Expr] {
        &self.t_diagonal
    }

    /// The normalized Gauss sum with positive twist.
    #[must_use]
    pub fn gauss_sum_plus(&self) -> &Expr {
        &self.gauss_sum_plus
    }

    /// The normalized Gauss sum with inverse twist.
    #[must_use]
    pub fn gauss_sum_minus(&self) -> &Expr {
        &self.gauss_sum_minus
    }

    /// `c₋ mod 8` when the exact scalar backend identifies the Gauss sum as a root of unity.
    #[must_use]
    pub fn chiral_central_charge_mod_8(&self) -> Option<BigRational> {
        self.chiral_central_charge_mod_8.clone()
    }

    /// Positive total quantum dimension `D = √(∑ d_a²)`.
    #[must_use]
    pub fn total_quantum_dimension(&self) -> &Expr {
        &self.total_quantum_dimension
    }

    /// Topological entanglement entropy `ln D`.
    #[must_use]
    pub fn topological_entanglement_entropy(&self) -> &Expr {
        &self.topological_entanglement_entropy
    }

    /// Checks `S† S = I`.
    #[must_use]
    pub fn verify_s_unitarity(&self) -> bool {
        let adjoint = transpose_with(&self.s_matrix, expr_conj);
        let rank = self.ring.rank();
        (0..rank).all(|a| {
            (0..rank).all(|b| {
                expr_is_zero(&(matrix_entry(&adjoint, &self.s_matrix, a, b) - indicator(a == b)))
            })
        })
    }

    /// Checks `Sᵀ = S`.
    #[must_use]
    pub fn verify_s_symmetry(&self) -> bool {
        (0..self.ring.rank())
            .all(|a| (0..a).all(|b| expr_is_zero(&(&self.s_matrix[a][b] - &self.s_matrix[b][a]))))
    }

    /// Checks `S² = C`, where `C` is charge conjugation.
    #[must_use]
    pub fn verify_s_squared_is_charge_conjugation(&self) -> bool {
        let rank = self.ring.rank();
        (0..rank).all(|a| {
            (0..rank).all(|b| {
                expr_is_zero(
                    &(matrix_entry(&self.s_matrix, &self.s_matrix, a, b)
                        - indicator(self.ring.dual(a) == b)),
                )
            })
        })
    }

    /// Certifies that the Verlinde sum reproduces every fusion multiplicity.
    #[must_use]
    pub fn verify_verlinde(&self) -> bool {
        let Ok(weights) = self.s_matrix[0]
            .iter()
            .map(inverse)
            .collect::<Result<Vec<_>>>()
        else {
            return false;
        };
        let rank = self.ring.rank();
        let adjoint = transpose_with(&self.s_matrix, expr_conj);
        (0..rank).all(|a| {
            (a..rank).all(|b| {
                let product: Vec<_> = (0..rank)
                    .map(|x| {
                        expr_simplify(&(&self.s_matrix[a][x] * &self.s_matrix[b][x] * &weights[x]))
                    })
                    .collect();
                (0..rank).all(|c| {
                    let sum = Expr::add(
                        product
                            .iter()
                            .zip(&adjoint)
                            .map(|(value, row)| value * &row[c]),
                    );
                    expr_is_zero(&(sum - Expr::integer(self.ring.n(a, b, c))))
                })
            })
        })
    }

    /// Checks the projective modular-group relation `(ST)³ = p₊ S²`.
    #[must_use]
    pub fn verify_modular_st_relation(&self) -> bool {
        let st: Vec<Vec<_>> = self
            .s_matrix
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&self.t_diagonal)
                    .map(|(s, t)| expr_simplify(&(s * t)))
                    .collect()
            })
            .collect();
        let rank = self.ring.rank();
        let st_squared: Vec<Vec<_>> = (0..rank)
            .map(|a| {
                (0..rank)
                    .map(|b| expr_simplify(&matrix_entry(&st, &st, a, b)))
                    .collect()
            })
            .collect();
        (0..rank).all(|a| {
            (0..rank).all(|b| {
                expr_is_zero(
                    &(matrix_entry(&st_squared, &st, a, b)
                        - &self.gauss_sum_plus
                            * matrix_entry(&self.s_matrix, &self.s_matrix, a, b)),
                )
            })
        })
    }

    /// For unitary ribbon data, nondegeneracy is equivalent to unitarity of `S`.
    #[must_use]
    pub fn is_modular(&self) -> bool {
        self.verify_s_unitarity()
    }

    /// The number of simple objects, the torus degeneracy in a modular category.
    #[must_use]
    pub fn ground_state_degeneracy_torus(&self) -> usize {
        self.ring.rank()
    }

    /// The exact genus-`g` Verlinde sum, `∑ₐ S₀ₐ^(2−2g)`.
    pub fn ground_state_degeneracy(&self, genus: u32) -> Result<Expr> {
        let exponent = 2 - 2 * i64::from(genus);
        if exponent == 0 {
            return Ok(Expr::integer(self.ground_state_degeneracy_torus()));
        }
        let terms = self.s_matrix[0]
            .iter()
            .map(|value| {
                let base = if exponent > 0 {
                    value.clone()
                } else {
                    inverse(value)?
                };
                Expr::pow(base, exponent.unsigned_abs()).map_err(|error| {
                    TopologicalOrderError::AlgebraFailure {
                        detail: error.to_string(),
                    }
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(expr_simplify(&Expr::add(terms)))
    }

    fn from_ribbon(ring: FusionRing, dimensions: &[Expr], twists: Vec<Expr>) -> Result<Self> {
        let dimension_squares: Vec<_> =
            dimensions.iter().map(|d| expr_simplify(&(d * d))).collect();
        let total = expr_simplify(&sqrt(Expr::add(dimension_squares.iter().cloned())));
        let normalization = inverse(&total)?;
        let inverse_twists = twists.iter().map(inverse).collect::<Result<Vec<_>>>()?;
        let s_matrix = hopf_links(&ring, dimensions, &twists, &inverse_twists, &normalization);
        let gauss = |phases: &[Expr]| {
            expr_simplify(
                &(&normalization
                    * Expr::add(dimension_squares.iter().zip(phases).map(|(d, t)| d * t))),
            )
        };
        let gauss_sum_plus = gauss(&twists);
        let gauss_sum_minus = gauss(&inverse_twists);
        let chiral_central_charge_mod_8 = central_charge(&gauss_sum_plus, &twists);
        Ok(Self {
            ring,
            s_matrix,
            t_diagonal: twists,
            gauss_sum_plus,
            gauss_sum_minus,
            chiral_central_charge_mod_8,
            topological_entanglement_entropy: ln(total.clone()),
            total_quantum_dimension: total,
        })
    }
}

fn hopf_links(
    ring: &FusionRing,
    dimensions: &[Expr],
    twists: &[Expr],
    inverse_twists: &[Expr],
    normalization: &Expr,
) -> Vec<Vec<Expr>> {
    (0..ring.rank())
        .map(|a| {
            (0..ring.rank())
                .map(|b| {
                    let trace = Expr::add(
                        ring.fuse(a, ring.dual(b))
                            .into_iter()
                            .map(|(c, n)| Expr::integer(n) * &twists[c] * &dimensions[c]),
                    );
                    expr_simplify(
                        &(trace * &inverse_twists[a] * &inverse_twists[b] * normalization),
                    )
                })
                .collect()
        })
        .collect()
}

fn central_charge(gauss: &Expr, twists: &[Expr]) -> Option<BigRational> {
    if let Some(angle) = phase_argument(gauss) {
        return Some(angle * BigInt::from(4));
    }
    if !expr_is_zero(&(gauss * expr_conj(gauss) - Expr::integer(1))) {
        return None;
    }
    // Taking determinants in (ST)^3 = p₊ S² gives p₊^rank = det(S) det(T)^3.
    // Since S^4 = I, this bounds the possible Gauss phase orders in the modular case.
    let order_bound = twists
        .iter()
        .map(phase_argument)
        .sum::<Option<BigRational>>()
        .map(|angle| {
            let det_t_turns = angle * BigRational::new(3.into(), 2.into());
            det_t_turns.denom() * BigInt::from(4 * twists.len())
        });
    // Radically represented twists need not have a syntactically recognizable angle.
    // Try all candidate orders within the exact cyclotomic arithmetic budget.
    for order in 1..=256 {
        let denominator = BigInt::from(order);
        if order_bound
            .as_ref()
            .is_some_and(|bound| !(bound % &denominator).is_zero())
        {
            continue;
        }
        for numerator in 0..order {
            let turns = BigRational::new(numerator.into(), denominator.clone());
            if turns.denom() == &denominator && expr_is_zero(&(gauss - phase(numerator, order))) {
                return Some(turns * BigInt::from(8));
            }
        }
    }
    None
}

fn transpose_with(matrix: &[Vec<Expr>], transform: impl Fn(&Expr) -> Expr) -> Vec<Vec<Expr>> {
    (0..matrix.len())
        .map(|i| matrix.iter().map(|row| transform(&row[i])).collect())
        .collect()
}

fn matrix_entry(left: &[Vec<Expr>], right: &[Vec<Expr>], a: usize, b: usize) -> Expr {
    Expr::add(
        left[a]
            .iter()
            .zip(right)
            .map(|(value, row)| value * &row[b]),
    )
}

fn indicator(holds: bool) -> Expr {
    Expr::integer(u8::from(holds))
}
