//! Exact factorized T-duality in the NS–NS sector and Einstein-frame IIB S-duality.

mod iib;
mod scalar;

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs::math::{SymbolicExprMatrix as Matrix, SymbolicMatrixError};
use symrs_algebra::{RationalFunctionError, RationalFunctionMatrixError};
use symrs_core::{DomainCondition, Expr, ExprError, ExprView};
use symrs_diffgeom::{DifferentialForm, FormError, GeometryError, MetricTensor};
use thiserror::Error;

pub use iib::{IibAxiodilaton, IibSl2};
use scalar::{FormalScalars, negate, subtract};

/// A real string-frame NS–NS background in coordinates adapted to an isometry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NsNsBackground {
    metric: Matrix,
    two_form: Matrix,
    dilaton: Expr,
}

/// Errors in the construction or exact transformation of supergravity fields.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum DualityError {
    #[error("metric and two-form must be nonempty square matrices of the same size")]
    BackgroundShape,
    #[error("metric is not symmetric at ({row}, {column})")]
    MetricNotSymmetric { row: usize, column: usize },
    #[error("two-form is not antisymmetric at ({row}, {column})")]
    TwoFormNotAntisymmetric { row: usize, column: usize },
    #[error("isometry axis {axis} is out of bounds in dimension {dimension}")]
    AxisOutOfBounds { axis: usize, dimension: usize },
    #[error("metric component along the isometry axis {axis} vanishes")]
    NullIsometry { axis: usize },
    #[error("the metric is singular")]
    SingularMetric,
    #[error("doubled dimension overflows addressable storage")]
    DoubledDimensionOverflow,
    #[error("the imaginary part of the axiodilaton must be positive")]
    NotUpperHalfPlane,
    #[error("the IIB transformation matrix is not provably determinant one")]
    NotSpecialLinear,
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    RationalMatrix(#[from] RationalFunctionMatrixError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

impl NsNsBackground {
    /// Constructs a background with symmetric `g` and antisymmetric `B`.
    ///
    /// Components are real. The metric is assumed nonsingular on the region of
    /// interest; singularity is checked when computing its inverse or density.
    ///
    /// # Errors
    /// Rejects incompatible shapes or tensor symmetries not established by exact
    /// rational identities on the supplied component expressions.
    pub fn new(metric: Matrix, two_form: Matrix, dilaton: Expr) -> Result<Self, DualityError> {
        let (rows, cols) = metric.shape();
        if rows == 0 || rows != cols || metric.shape() != two_form.shape() {
            return Err(DualityError::BackgroundShape);
        }
        validate_symmetries(&metric, &two_form)?;
        Ok(Self {
            metric,
            two_form,
            dilaton,
        })
    }

    /// Imports a metric and a genuine exterior two-form from the same geometry chart.
    /// An increasing wedge coefficient `Bᵢⱼ` is the component itself, not twice it.
    /// Metric regularity and form coefficient restrictions are retained.
    pub fn from_geometry(
        metric: &MetricTensor,
        two_form: &DifferentialForm,
        dilaton: Expr,
    ) -> Result<Self, FormError> {
        two_form.require_metric(metric)?;
        if two_form.degree() != 2 {
            return Err(FormError::BasisDegree {
                degree: two_form.degree(),
                arity: 2,
            });
        }
        let n = metric.dimension();
        let mut g = Vec::with_capacity(n * n);
        let mut b = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                g.push((
                    i,
                    j,
                    metric
                        .component(i, j)?
                        .with_conditions(metric.domain_conditions().iter().cloned()),
                ));
                b.push((i, j, two_form.coefficient(&[i, j])?));
            }
        }
        Ok(Self {
            metric: Matrix::from_triplets(n, n, g).map_err(GeometryError::from)?,
            two_form: Matrix::from_triplets(n, n, b).map_err(GeometryError::from)?,
            dilaton,
        })
    }

    /// Returns the string-frame metric.
    #[must_use]
    pub fn metric(&self) -> &Matrix {
        &self.metric
    }

    /// Returns the NS two-form.
    #[must_use]
    pub fn two_form(&self) -> &Matrix {
        &self.two_form
    }

    /// Returns the ordinary dilaton, not the shifted or doubled dilaton.
    #[must_use]
    pub fn dilaton(&self) -> &Expr {
        &self.dilaton
    }

    /// Applies Buscher duality along a zero-based non-null Abelian isometry axis.
    ///
    /// The caller supplies fields independent of that coordinate; dependence on
    /// spectator coordinates is arbitrary. The convention is `g′ₓᵢ = Bₓᵢ/gₓₓ`,
    /// `B′ₓᵢ = gₓᵢ/gₓₓ`, and `Φ′ = Φ − ½ log|gₓₓ|` in units α′ = 1.
    /// Using `|gₓₓ|` gives a real shift on either non-null signature branch.
    ///
    /// # Errors
    /// Rejects an out-of-range axis or a pivot that is identically zero. Symbolic
    /// pivots retain a nonzero guard; exact expression and matrix errors propagate.
    pub fn buscher(&self, axis: usize) -> Result<Self, DualityError> {
        let n = self.metric.rows();
        validate_axis(n, axis)?;
        let pivot = self.metric.entry(axis, axis)?;
        if FormalScalars::default().lower(&pivot)?.is_zero() {
            return Err(DualityError::NullIsometry { axis });
        }
        let inverse = match pivot.view() {
            ExprView::Pow { base, exponent } if *exponent == (-1).into() => {
                base.with_conditions(pivot.domain_conditions().iter().cloned())
            }
            _ => Expr::pow(pivot.clone(), -1)?,
        };
        let guards = self
            .metric
            .domain_conditions()
            .iter()
            .chain(self.two_form.domain_conditions())
            .chain(inverse.domain_conditions());
        let marker = Expr::integer(0).with_conditions(guards.cloned());
        let mut metric = vec![(0, 0, marker.clone())];
        let mut two_form = vec![(0, 0, marker)];
        let along_axis = (0..n)
            .map(|i| Ok((self.metric.entry(axis, i)?, self.two_form.entry(axis, i)?)))
            .collect::<Result<Vec<_>, SymbolicMatrixError>>()?;
        for (i, (gi, bi)) in along_axis.iter().enumerate() {
            for (j, (gj, bj)) in along_axis.iter().enumerate().skip(i) {
                let (g, b) = if i == axis && j == axis {
                    (inverse.clone(), Expr::integer(0))
                } else if i == axis {
                    (
                        Expr::mul([bj.clone(), inverse.clone()]),
                        Expr::mul([gj.clone(), inverse.clone()]),
                    )
                } else if j == axis {
                    (
                        Expr::mul([bi.clone(), inverse.clone()]),
                        negate(Expr::mul([gi.clone(), inverse.clone()])),
                    )
                } else {
                    let correction = |left: &Expr, right: &Expr| {
                        Expr::mul([
                            subtract(
                                Expr::mul([gi.clone(), left.clone()]),
                                Expr::mul([bi.clone(), right.clone()]),
                            ),
                            inverse.clone(),
                        ])
                    };
                    (
                        subtract(self.metric.entry(i, j)?, correction(gj, bj)),
                        subtract(self.two_form.entry(i, j)?, correction(bj, gj)),
                    )
                };
                if i != j {
                    metric.push((j, i, g.clone()));
                    two_form.push((j, i, negate(b.clone())));
                }
                metric.push((i, j, g));
                two_form.push((i, j, b));
            }
        }
        let dilaton = subtract(self.dilaton.clone(), half_log_abs(&pivot));
        Ok(Self {
            metric: Matrix::from_triplets(n, n, metric)?,
            two_form: Matrix::from_triplets(n, n, two_form)?,
            dilaton,
        })
    }

    /// Computes `det g` exactly, including for non-polynomial symbolic components.
    ///
    /// # Errors
    /// Propagates exact scalar or matrix arithmetic failures.
    pub fn metric_determinant(&self) -> Result<Expr, DualityError> {
        let mut scalars = FormalScalars::default();
        let determinant = scalars.lower_matrix(&self.metric)?.determinant()?;
        Ok(scalars.into_lifter()(&determinant)?
            .with_conditions(self.metric.domain_conditions().iter().cloned()))
    }

    /// Computes the Buscher-invariant density `e⁻²ᶲ √|det g|` as an exact real expression.
    ///
    /// # Errors
    /// Rejects a singular metric and propagates exact arithmetic failures.
    pub fn dilaton_density(&self) -> Result<Expr, DualityError> {
        let determinant = self.metric_determinant()?;
        if determinant.is_zero() {
            return Err(DualityError::SingularMetric);
        }
        Ok(Expr::apply(
            "exp",
            [Expr::add([
                Expr::mul([Expr::integer(-2), self.dilaton.clone()]),
                half_log_abs(&determinant),
            ])],
        ))
    }

    /// Computes the generalized metric in `(coordinate, dual)` order:
    /// `[[g − B g⁻¹ B, −B g⁻¹], [g⁻¹ B, g⁻¹]]`.
    /// If `T` exchanges the isometry and dual directions, `H′ = Tᵀ H T`.
    ///
    /// # Errors
    /// Rejects a singular metric and propagates exact scalar and matrix failures.
    pub fn generalized_metric(&self) -> Result<Matrix, DualityError> {
        let n = self.metric.rows();
        let size = n
            .checked_mul(2)
            .ok_or(DualityError::DoubledDimensionOverflow)?;
        let mut scalars = FormalScalars::default();
        let g = scalars.lower_matrix(&self.metric)?;
        let determinant = g.determinant()?;
        if determinant.is_zero() {
            return Err(DualityError::SingularMetric);
        }
        let b = scalars.lower_matrix(&self.two_form)?;
        let g_inv = g.inverse()?;
        let bg_inv = b.mul(&g_inv)?;
        let upper_left = g.sub(&bg_inv.mul(&b)?)?;
        let lift = scalars.into_lifter();
        let det = lift(&determinant)?;
        let mut marker = Expr::integer(0).with_conditions(
            self.metric
                .domain_conditions()
                .iter()
                .chain(self.two_form.domain_conditions())
                .chain(det.domain_conditions())
                .cloned(),
        );
        if det.as_rational().is_none() {
            marker =
                marker.with_domain_condition(DomainCondition::NonZero(det.without_conditions()));
        }
        let mut triplets = vec![(0, 0, marker)];
        for (block, offset, off_diagonal) in [
            (&upper_left, 0, false),
            (&bg_inv, n, true),
            (&g_inv, n, false),
        ] {
            for (k, value) in block
                .entries()
                .iter()
                .enumerate()
                .filter(|(_, value)| !value.is_zero())
            {
                let (i, j) = (k / n, k % n);
                let value = lift(value)?;
                if off_diagonal {
                    let value = negate(value);
                    triplets.push((i, j + offset, value.clone()));
                    triplets.push((j + offset, i, value));
                } else {
                    triplets.push((i + offset, j + offset, value));
                }
            }
        }
        Ok(Matrix::from_triplets(size, size, triplets)?)
    }
}

/// Constructs the factorized O(d,d) transformation in `(coordinate, dual)` order.
/// It exchanges `axis` with `dimension + axis` and fixes all other coordinates.
///
/// # Errors
/// Rejects an out-of-range axis or unsupported doubled matrix dimension.
pub fn factorized_t_duality(dimension: usize, axis: usize) -> Result<Matrix, DualityError> {
    validate_axis(dimension, axis)?;
    let size = dimension
        .checked_mul(2)
        .ok_or(DualityError::DoubledDimensionOverflow)?;
    let dual = dimension + axis;
    Ok(Matrix::from_triplets(
        size,
        size,
        (0..size).map(|i| {
            let j = if i == axis {
                dual
            } else if i == dual {
                axis
            } else {
                i
            };
            (i, j, Expr::integer(1))
        }),
    )?)
}

fn validate_symmetries(metric: &Matrix, two_form: &Matrix) -> Result<(), DualityError> {
    let n = metric.rows();
    let mut scalars = FormalScalars::default();
    for i in 0..n {
        for j in i..n {
            if i != j
                && !scalars
                    .lower(&subtract(metric.entry(i, j)?, metric.entry(j, i)?))?
                    .is_zero()
            {
                return Err(DualityError::MetricNotSymmetric { row: i, column: j });
            }
            if !scalars
                .lower(&Expr::add([two_form.entry(i, j)?, two_form.entry(j, i)?]))?
                .is_zero()
            {
                return Err(DualityError::TwoFormNotAntisymmetric { row: i, column: j });
            }
        }
    }
    Ok(())
}

fn validate_axis(dimension: usize, axis: usize) -> Result<(), DualityError> {
    if axis >= dimension {
        return Err(DualityError::AxisOutOfBounds { axis, dimension });
    }
    Ok(())
}

fn half_log_abs(value: &Expr) -> Expr {
    // Canonicalize reciprocals even when the kernel folds a rational inverse.
    if let Some(q) = value.as_rational() {
        let q = q.abs();
        let log = if q.is_one() {
            Expr::integer(0)
        } else if q < BigRational::one() {
            negate(Expr::apply(
                "log_abs",
                [Expr::from_normalized_rational(q.recip())],
            ))
        } else {
            Expr::apply("log_abs", [Expr::from_normalized_rational(q)])
        };
        return Expr::mul([half(), log]).with_conditions(value.domain_conditions().iter().cloned());
    }
    if let ExprView::Pow { base, exponent } = value.view() {
        return Expr::mul([Expr::integer(exponent.clone()), half_log_abs(base)])
            .with_conditions(value.domain_conditions().iter().cloned());
    }
    Expr::mul([half(), Expr::log_abs(value.clone())])
}

fn half() -> Expr {
    Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()))
}

#[cfg(test)]
mod tests;
