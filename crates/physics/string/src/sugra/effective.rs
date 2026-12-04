//! Exact polarized four-field contractions in a flat orthonormal frame.

mod duality;
pub use duality::*;
mod gram;
pub use gram::{t8_gluon_kinematic, t8_graviton_kinematic};

use std::array;

use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

/// Diagonal entry of the inverse metric in the chosen orthonormal frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MetricSign {
    Negative,
    Positive,
}

/// Invalid covariant components supplied to a polarization constructor.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PolarizationError {
    #[error("two-form components are not antisymmetric at ({row}, {column})")]
    NonAntisymmetric { row: usize, column: usize },
    #[error("metric polarization is not symmetric at ({row}, {column})")]
    NonSymmetric { row: usize, column: usize },
}

/// Covariant two-form with exact components.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TwoForm<const D: usize>([[BigRational; D]; D]);

impl<const D: usize> TwoForm<D> {
    /// # Errors
    /// Returns an error unless `components[a][b] = -components[b][a]`.
    pub fn try_from_components(
        components: [[BigRational; D]; D],
    ) -> Result<Self, PolarizationError> {
        for (row, entries) in components.iter().enumerate() {
            if !entries[row].is_zero() {
                return Err(PolarizationError::NonAntisymmetric { row, column: row });
            }
            for (column, entry) in entries.iter().enumerate().skip(row + 1) {
                if *entry != -&components[column][row] {
                    return Err(PolarizationError::NonAntisymmetric { row, column });
                }
            }
        }
        Ok(Self(components))
    }

    /// Returns the covariant component `F_ab`, or `None` for an invalid index.
    pub fn component(&self, [a, b]: [usize; 2]) -> Option<&BigRational> {
        self.0.get(a)?.get(b)
    }
}

/// Covariant rank-four tensor antisymmetric in each adjacent pair.
#[derive(Clone, Debug)]
pub struct DoubleTwoForm<const D: usize> {
    terms: Vec<CurvatureTerm<D>>,
}

impl<const D: usize> DoubleTwoForm<D> {
    /// Constructs `sum(weight * left_ab * right_cd)`.
    ///
    /// This does not impose Bianchi or pair-exchange symmetry. Use
    /// [`linearized_riemann`] to construct curvature from a metric polarization.
    pub fn from_terms(
        terms: impl IntoIterator<Item = (BigRational, TwoForm<D>, TwoForm<D>)>,
    ) -> Self {
        Self {
            terms: terms
                .into_iter()
                .filter(|(weight, _, _)| !weight.is_zero())
                .map(|(weight, left, right)| CurvatureTerm {
                    weight,
                    left,
                    right,
                })
                .collect(),
        }
    }

    /// Returns the covariant component `R_abcd`, or `None` for an invalid index.
    pub fn component(&self, [a, b, c, d]: [usize; 4]) -> Option<BigRational> {
        if [a, b, c, d].into_iter().any(|i| i >= D) {
            return None;
        }
        Some(
            self.terms
                .iter()
                .map(|term| &term.weight * &term.left.0[a][b] * &term.right.0[c][d])
                .sum(),
        )
    }
}

/// Polarized field strength `F_ab = k_a e_b - k_b e_a` (without the Fourier `i`).
#[must_use]
pub fn field_strength<const D: usize>(
    momentum: &[BigRational; D],
    polarization: &[BigRational; D],
) -> TwoForm<D> {
    TwoForm(array::from_fn(|a| {
        array::from_fn(|b| &momentum[a] * &polarization[b] - &momentum[b] * &polarization[a])
    }))
}

/// Linearized `R_abcd` for a mode `h_ab exp(i k·x)`, stripped of the phase.
///
/// With `R^a_bcd = ∂_c Γ^a_db - ∂_d Γ^a_cb + ...`, its covariant components are
/// `(k_a k_c h_bd - k_a k_d h_bc - k_b k_c h_ad + k_b k_d h_ac) / 2`.
/// Neither the momentum nor the symmetric polarization is restricted on shell.
///
/// # Errors
/// Returns an error if `polarization` is not symmetric.
pub fn linearized_riemann<const D: usize>(
    momentum: &[BigRational; D],
    mut polarization: [[BigRational; D]; D],
) -> Result<DoubleTwoForm<D>, PolarizationError> {
    for (row, entries) in polarization.iter().enumerate() {
        for (column, entry) in entries.iter().enumerate().skip(row + 1) {
            if *entry != polarization[column][row] {
                return Err(PolarizationError::NonSymmetric { row, column });
            }
        }
    }

    let mut terms = Vec::new();
    let half = BigRational::new(1.into(), 2.into());
    // Split h into weighted squares: a term w v⊗v gives (w/2)(k∧v)⊗(k∧v).
    while let Some((weight, vector)) = take_symmetric_rank_one(&mut polarization) {
        let plane = field_strength(momentum, &vector);
        if plane
            .0
            .iter()
            .flatten()
            .any(|component| !component.is_zero())
        {
            terms.push(CurvatureTerm {
                weight: weight * &half,
                left: plane.clone(),
                right: plane,
            });
        }
    }
    Ok(DoubleTwoForm { terms })
}

/// Normalized `t8` contraction of four covariant two-forms.
///
/// With one index raised on each form, the normalization is
/// `8[tr(ABCD) + tr(ACBD) + tr(ACDB)]`
/// `- 2[tr(AB)tr(CD) + tr(AC)tr(BD) + tr(AD)tr(BC)]`.
#[must_use]
pub fn t8_contract<const D: usize>(
    signature: &[MetricSign; D],
    forms: [&TwoForm<D>; 4],
) -> BigRational {
    let products = T8_PAIRS.map(|(i, j)| PairProduct::new(signature, forms[i], forms[j]));
    t8_from_pairs(signature, products.each_ref())
}

/// Contracts two normalized `t8` tensors with four covariant rank-four tensors.
///
/// One `t8` acts on the first pair of each input and the other acts on the
/// second pair. This is multilinear, with no `4!` or action coefficient included.
#[must_use]
pub fn t8_t8_r4<const D: usize>(
    signature: &[MetricSign; D],
    curvatures: [&DoubleTwoForm<D>; 4],
) -> BigRational {
    if curvatures
        .iter()
        .any(|curvature| curvature.terms.is_empty())
    {
        return BigRational::zero();
    }
    let left = curvature_pair_products(signature, curvatures, |term| &term.left);
    let symmetric_terms = curvatures
        .iter()
        .flat_map(|curvature| &curvature.terms)
        .all(|term| term.left == term.right);
    let right = (!symmetric_terms)
        .then(|| curvature_pair_products(signature, curvatures, |term| &term.right));
    let mut total = BigRational::zero();
    for (a, ta) in curvatures[0].terms.iter().enumerate() {
        for (b, tb) in curvatures[1].terms.iter().enumerate() {
            for (c, tc) in curvatures[2].terms.iter().enumerate() {
                for (d, td) in curvatures[3].terms.iter().enumerate() {
                    let indices = [a, b, c, d];
                    let l = t8_from_pairs(signature, select_pairs(&left, indices));
                    if l.is_zero() {
                        continue;
                    }
                    let product = match &right {
                        Some(right) => l * t8_from_pairs(signature, select_pairs(right, indices)),
                        None => &l * &l,
                    };
                    total += product * &ta.weight * &tb.weight * &tc.weight * &td.weight;
                }
            }
        }
    }
    total
}

#[derive(Clone, Debug)]
struct CurvatureTerm<const D: usize> {
    weight: BigRational,
    left: TwoForm<D>,
    right: TwoForm<D>,
}

fn take_symmetric_rank_one<const D: usize>(
    residual: &mut [[BigRational; D]; D],
) -> Option<(BigRational, [BigRational; D])> {
    // Use w=e_i, or w=e_i+e_j when the residual has a zero diagonal.
    let (i, j) = (0..D)
        .find(|&i| !residual[i][i].is_zero())
        .map(|i| (i, i))
        .or_else(|| {
            (0..D).find_map(|i| {
                (i + 1..D)
                    .find(|&j| !residual[i][j].is_zero())
                    .map(|j| (i, j))
            })
        })?;
    let column = residual.each_ref().map(|row| {
        if i == j {
            row[i].clone()
        } else {
            &row[i] + &row[j]
        }
    });
    let pivot = if i == j {
        column[i].clone()
    } else {
        &column[i] + &column[j]
    };
    let vector = column.each_ref().map(|entry| entry / &pivot);
    // The rank drops by one: residual - (residual*w)(residual*w)^T / (w^T*residual*w).
    for (row, factor) in residual.iter_mut().zip(&column) {
        for (entry, component) in row.iter_mut().zip(&vector) {
            *entry -= factor * component;
        }
    }
    Some((pivot, vector))
}

const T8_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

fn t8_from_pairs<const D: usize>(
    signature: &[MetricSign; D],
    [ab, ac, ad, bc, bd, cd]: [&PairProduct<D>; 6],
) -> BigRational {
    let four = ab.trace_with(cd, signature, false)
        + ac.trace_with(bd, signature, false)
        + ab.trace_with(cd, signature, true);
    let two = &ab.trace * &cd.trace + &ac.trace * &bd.trace + &ad.trace * &bc.trace;
    four * BigRational::from_integer(8.into()) - two * BigRational::from_integer(2.into())
}

fn curvature_pair_products<const D: usize>(
    signature: &[MetricSign; D],
    curvatures: [&DoubleTwoForm<D>; 4],
    side: impl Fn(&CurvatureTerm<D>) -> &TwoForm<D>,
) -> [Vec<Vec<PairProduct<D>>>; 6] {
    T8_PAIRS.map(|(i, j)| {
        curvatures[i]
            .terms
            .iter()
            .map(|a| {
                curvatures[j]
                    .terms
                    .iter()
                    .map(|b| PairProduct::new(signature, side(a), side(b)))
                    .collect()
            })
            .collect()
    })
}

fn select_pairs<const D: usize>(
    products: &[Vec<Vec<PairProduct<D>>>; 6],
    indices: [usize; 4],
) -> [&PairProduct<D>; 6] {
    array::from_fn(|p| {
        let (i, j) = T8_PAIRS[p];
        &products[p][indices[i]][indices[j]]
    })
}

struct PairProduct<const D: usize> {
    covariant: [[BigRational; D]; D],
    trace: BigRational,
}

impl<const D: usize> PairProduct<D> {
    fn new(signature: &[MetricSign; D], left: &TwoForm<D>, right: &TwoForm<D>) -> Self {
        let covariant: [[BigRational; D]; D] = array::from_fn(|i| {
            array::from_fn(|j| {
                left.0[i]
                    .iter()
                    .zip(&right.0)
                    .zip(signature)
                    .filter(|((a, row), _)| !a.is_zero() && !row[j].is_zero())
                    .map(|((a, row), &sign)| sign.apply(a * &row[j]))
                    .sum()
            })
        });
        let trace = covariant
            .iter()
            .zip(signature)
            .enumerate()
            .map(|(i, (row, &sign))| sign.apply(row[i].clone()))
            .sum();
        Self { covariant, trace }
    }

    fn trace_with(
        &self,
        rhs: &Self,
        signature: &[MetricSign; D],
        reverse_left: bool,
    ) -> BigRational {
        // (A g⁻¹ B)^T = B g⁻¹ A, so the reversed product needs no new matrix.
        let mut trace = BigRational::zero();
        for (i, (row, sign_i)) in self.covariant.iter().zip(signature).enumerate() {
            for (j, (a, sign_j)) in row.iter().zip(signature).enumerate() {
                let b = if reverse_left {
                    &rhs.covariant[i][j]
                } else {
                    &rhs.covariant[j][i]
                };
                if !a.is_zero() && !b.is_zero() {
                    let product = a * b;
                    if sign_i == sign_j {
                        trace += product;
                    } else {
                        trace -= product;
                    }
                }
            }
        }
        trace
    }
}

impl MetricSign {
    fn apply(self, value: BigRational) -> BigRational {
        match self {
            Self::Negative => -value,
            Self::Positive => value,
        }
    }
}

#[cfg(test)]
mod polarization_tests;
