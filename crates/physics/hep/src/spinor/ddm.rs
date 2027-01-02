//! Del Duca–Dixon–Maltoni half-ladder color metric for gluon trees.

use rayon::prelude::*;
use thiserror::Error;

use crate::color::{ColorError, ColorExpr, GaugeGroup, GaugeGroupError};
use crate::flow::Complex64;
use crate::{Expr, Index};

use super::berends_giele::{Helicity, gluon_amplitude};
use super::field::{ComplexField, SpinorField};
use super::kinematics::{SpinorError, SpinorKinematics, SpinorPair};

/// Exact Gram matrix of adjoint half ladders with endpoint labels 0 and n−1.
/// It has `(n−2)!` rows and columns; reuse it across helicities/phase-space points.
#[derive(Clone, Debug)]
pub struct DdmColorMetric {
    orders: Vec<Vec<usize>>,
    gram: Vec<Vec<Expr>>,
}

/// Color-contraction or evaluation error in a DDM color sum.
#[derive(Debug, Error)]
pub enum DdmError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Color(#[from] ColorError),
    #[error(transparent)]
    Group(#[from] GaugeGroupError),
    #[error(transparent)]
    Spinor(#[from] SpinorError),
    #[error("a DDM basis needs at least three legs")]
    TooFewLegs,
    #[error("a closed DDM ladder retained an uncontracted color factor")]
    UncontractedColor,
    #[error("the partial amplitude vectors do not match the DDM basis")]
    WrongBasisSize,
    #[error("color metric coefficient is symbolic or not representable in the target field")]
    UnrepresentableCoefficient,
}

impl DdmColorMetric {
    /// Construct the DDM basis and sum each pair of half ladders over all
    /// external adjoint indices, with exact group contractions.
    pub fn new(legs: usize, group: &GaugeGroup) -> Result<Self, DdmError> {
        if legs < 3 {
            return Err(DdmError::TooFewLegs);
        }
        let mut order: Vec<_> = (0..legs).collect();
        let mut orders = Vec::new();
        permute(&mut order, 1, &mut orders)?;
        let left = ladders(&orders, "ddm_left")?;
        let right = ladders(&orders, "ddm_right")?;
        let row = |(i, ladder): (usize, &ColorExpr)| {
            right[i..]
                .iter()
                .map(|other| {
                    symrs_core::check_cancelled()?;
                    ladder
                        .mul(other)
                        .contract_with_group(group)?
                        .scalar_value()
                        .ok_or(DdmError::UncontractedColor)
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let rows: Vec<_> = if orders.len() >= 24 {
            let active = symrs_core::ActiveCancellation::snapshot();
            left.par_iter()
                .enumerate()
                .map(|item| active.enter(|| row(item)))
                .collect()
        } else {
            left.iter().enumerate().map(row).collect()
        };
        Ok(Self {
            orders,
            gram: rows.into_iter().collect::<Result<Vec<_>, _>>()?,
        })
    }

    /// Color orders corresponding to the rows and columns of the Gram matrix.
    pub fn orders(&self) -> impl ExactSizeIterator<Item = &[usize]> {
        self.orders.iter().map(Vec::as_slice)
    }

    /// One exact Gram matrix element before multiplying by any vertex normalization.
    pub fn entry(&self, row: usize, col: usize) -> Option<&Expr> {
        let (lo, hi) = if row <= col { (row, col) } else { (col, row) };
        self.gram.get(lo)?.get(hi - lo)
    }

    /// Contract two vectors of normalized partial amplitudes in DDM order.
    /// Supply the conjugate on one side for a squared amplitude. Finite
    /// fields have no intrinsic physical conjugation. This includes the
    /// factor `2^(n−2)` from converting the stripped Parke–Taylor vertices
    /// to vertices normalized with `f^{abc}`. The gauge coupling is omitted.
    pub fn bilinear<F: SpinorField>(
        &self,
        field: F,
        left: &[F::Scalar],
        right: &[F::Scalar],
    ) -> Result<F::Scalar, DdmError> {
        if left.len() != self.orders.len() || right.len() != self.orders.len() {
            return Err(DdmError::WrongBasisSize);
        }
        let canonical = |values: &[F::Scalar]| {
            values
                .iter()
                .map(|v| field.canonicalize(v))
                .collect::<Option<Vec<_>>>()
                .ok_or(SpinorError::SingularExpression)
        };
        let left = canonical(left)?;
        let right = canonical(right)?;
        let mut sum = field.integer(0);
        for (i, row) in self.gram.iter().enumerate() {
            symrs_core::check_cancelled()?;
            for (j, weight) in (i..).zip(row) {
                let weight = weight
                    .as_rational()
                    .and_then(|w| field.rational(w))
                    .ok_or(DdmError::UnrepresentableCoefficient)?;
                let lr = field.mul(&left[i], &right[j]);
                let term = if i == j {
                    lr
                } else {
                    field.add(&lr, &field.mul(&left[j], &right[i]))
                };
                sum = field.add(&sum, &field.mul(&weight, &term));
            }
        }
        for _ in 2..self.orders[0].len() {
            sum = field.add(&sum, &sum);
        }
        Ok(field
            .canonicalize(&sum)
            .ok_or(SpinorError::SingularExpression)?)
    }

    /// Sum over all external colors for one helicity assignment. No initial
    /// average, helicity sum, or coupling factor is applied.
    pub fn gluon_squared(
        &self,
        point: &SpinorKinematics<ComplexField>,
        helicities: &[Helicity],
        references: Option<&[SpinorPair<Complex64>]>,
    ) -> Result<f64, DdmError> {
        let evaluate = |order: &Vec<usize>| -> Result<_, DdmError> {
            symrs_core::check_cancelled()?;
            Ok(gluon_amplitude(point, order, helicities, references)?)
        };
        let partials: Vec<_> = if self.orders.len() >= 24 {
            let active = symrs_core::ActiveCancellation::snapshot();
            self.orders
                .par_iter()
                .map(|order| active.enter(|| evaluate(order)))
                .collect()
        } else {
            self.orders.iter().map(evaluate).collect()
        };
        let partials = partials.into_iter().collect::<Result<Vec<_>, _>>()?;
        let conjugates: Vec<_> = partials
            .iter()
            .map(|a| Complex64::new(a.re, -a.im))
            .collect();
        Ok(self.bilinear(ComplexField, &partials, &conjugates)?.re)
    }
}

fn permute(
    order: &mut [usize],
    cursor: usize,
    orders: &mut Vec<Vec<usize>>,
) -> Result<(), DdmError> {
    symrs_core::check_cancelled()?;
    let last = order.len() - 1;
    if cursor == last {
        orders.push(order.to_vec());
        return Ok(());
    }
    for i in cursor..last {
        order.swap(i, cursor);
        permute(order, cursor + 1, orders)?;
        order.swap(i, cursor);
    }
    Ok(())
}

fn ladders(orders: &[Vec<usize>], prefix: &str) -> Result<Vec<ColorExpr>, ColorError> {
    let n = orders[0].len();
    let external: Vec<_> = (0..n)
        .map(|i| Index::color_adj(format!("ddm_a{i}")))
        .collect();
    let internal: Vec<_> = (0..n - 3)
        .map(|i| Index::color_adj(format!("{prefix}{i}")))
        .collect();
    orders
        .iter()
        .map(|order| {
            let links = std::iter::once(external[0].clone())
                .chain(internal.iter().cloned())
                .chain(std::iter::once(external[n - 1].clone()))
                .collect::<Vec<_>>();
            let mut iter = links.windows(2).zip(&order[1..n - 1]);
            iter.try_fold(
                ColorExpr::scalar(Expr::integer(1)),
                |product, (link, &leg)| {
                    Ok(product.mul(&ColorExpr::structure_constant(
                        link[0].clone(),
                        external[leg].clone(),
                        link[1].clone(),
                    )?))
                },
            )
        })
        .collect()
}
