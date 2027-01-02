//! Exact factorized T-duality in the NS–NS sector and Einstein-frame IIB S-duality.

mod iib;
mod scalar;

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs::math::simplify::{BridgeError, ExprFieldBridge};
use symrs::math::{SymbolicExprMatrix as Matrix, SymbolicMatrixError};
use symrs_algebra::RationalFunctionMatrixError;
use symrs_core::{DomainCondition, Expr, ExprError, ExprView};
use symrs_diffgeom::{DifferentialForm, FormError, GeometryError, MetricTensor};
use thiserror::Error;

pub use iib::{IibAxiodilaton, IibSl2};
use scalar::{lower_matrix, negate, subtract};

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
    Field(#[from] BridgeError),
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
        if ExprFieldBridge::default().intern_expr(&pivot)?.is_zero() {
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
        let mut scalars = ExprFieldBridge::default();
        let determinant = lower_matrix(&mut scalars, &self.metric)?.determinant()?;
        Ok(scalars
            .restore(&determinant)?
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
        let mut scalars = ExprFieldBridge::default();
        let g = lower_matrix(&mut scalars, &self.metric)?;
        let determinant = g.determinant()?;
        if determinant.is_zero() {
            return Err(DualityError::SingularMetric);
        }
        let b = lower_matrix(&mut scalars, &self.two_form)?;
        let g_inv = g.inverse()?;
        let bg_inv = b.mul(&g_inv)?;
        let upper_left = g.sub(&bg_inv.mul(&b)?)?;
        let det = scalars.restore(&determinant)?;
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
                let value = scalars.restore(value)?;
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
    let mut scalars = ExprFieldBridge::default();
    for i in 0..n {
        for j in i..n {
            if i != j
                && !scalars
                    .intern_expr(&subtract(metric.entry(i, j)?, metric.entry(j, i)?))?
                    .is_zero()
            {
                return Err(DualityError::MetricNotSymmetric { row: i, column: j });
            }
            if !scalars
                .intern_expr(&Expr::add([two_form.entry(i, j)?, two_form.entry(j, i)?]))?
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
mod tests {
    use symrs::math::calculus::{REAL_POSITIVE_DOMAIN_PREDICATE, differentiate};
    use symrs_core::Symbol;

    use super::scalar::square;
    use super::*;

    #[test]
    fn buscher_involution_and_density_with_three_generic_coordinates() {
        let [a, u, v, w, z, p, q, r] =
            symbols(["sugra_duality_0", "u", "v", "w", "z", "p", "q", "r"]);
        let pivot = Expr::apply("gxx", [z.clone()]);
        let phi = Expr::apply("Phi", [z.clone()]);
        let background = NsNsBackground::new(
            matrix([
                [a.clone(), u.clone(), v.clone()],
                [u.clone(), pivot.clone(), w.clone()],
                [v, w.clone(), z],
            ]),
            matrix([
                [Expr::integer(0), p.clone(), q.clone()],
                [negate(p.clone()), Expr::integer(0), r.clone()],
                [negate(q.clone()), negate(r.clone()), Expr::integer(0)],
            ]),
            phi.clone(),
        )
        .unwrap();
        let dual = background.buscher(1).unwrap();
        let inverse = Expr::pow(pivot.clone(), -1).unwrap();
        assert_value_eq(
            &dual.metric().entry(1, 0).unwrap(),
            &Expr::mul([negate(p.clone()), inverse.clone()]),
        );
        assert_value_eq(
            &dual.two_form().entry(1, 0).unwrap(),
            &Expr::mul([u.clone(), inverse.clone()]),
        );
        let expected_b02 = Expr::add([
            q,
            negate(Expr::mul([u, r, inverse.clone()])),
            negate(Expr::mul([p, w, inverse.clone()])),
        ]);
        assert_value_eq(&dual.two_form().entry(0, 2).unwrap(), &expected_b02);

        let twice = dual.buscher(1).unwrap();
        assert_matrix_value_eq(twice.metric(), background.metric());
        assert_matrix_value_eq(twice.two_form(), background.two_form());
        assert_eq!(twice.dilaton().without_conditions(), phi);

        let det = background.metric_determinant().unwrap();
        let dual_det = dual.metric_determinant().unwrap();
        assert_value_eq(&Expr::mul([dual_det.clone(), square(&pivot)]), &det);
        let scale_log = |log| Expr::mul([Expr::rational(1, 2).unwrap(), log]);
        let dilaton_weight = |dilaton: &Expr| Expr::mul([Expr::integer(-2), dilaton.clone()]);
        let log_det = Expr::log_abs(det);
        let exponent = Expr::add([dilaton_weight(&phi), scale_log(log_det.clone())]);
        assert_eq!(
            background.dilaton_density().unwrap(),
            Expr::apply("exp", [exponent.clone()])
        );
        let dual_weight = dilaton_weight(dual.dilaton());
        let dual_exponent = Expr::add([dual_weight.clone(), scale_log(Expr::log_abs(dual_det))]);
        assert_eq!(
            dual.dilaton_density().unwrap(),
            Expr::apply("exp", [dual_exponent])
        );

        // The independently proven determinant identity gives log|det g′| = log|det g| − 2 log|gₓₓ|.
        let log_pivot = Expr::log_abs(pivot.clone());
        let rewritten_dual_log_det = subtract(log_det, Expr::mul([Expr::integer(2), log_pivot]));
        assert_value_eq(
            &Expr::add([dual_weight, scale_log(rewritten_dual_log_det)]),
            &exponent,
        );
        for guards in [
            dual.metric().domain_conditions(),
            dual.two_form().domain_conditions(),
            dual.dilaton().domain_conditions(),
        ] {
            assert!(guards.contains(&DomainCondition::NonZero(pivot.clone())));
        }
    }

    #[test]
    fn factorized_duality_conjugates_the_generalized_metric() {
        let [a, c, d, b, phi] = symbols(["a", "c", "d", "b", "phi"]);
        let background = NsNsBackground::new(
            matrix([[a, c.clone()], [c, d]]),
            matrix([[Expr::integer(0), b.clone()], [negate(b), Expr::integer(0)]]),
            phi,
        )
        .unwrap();
        let transform = factorized_t_duality(2, 0).unwrap();
        let eta = Matrix::from_triplets(4, 4, (0..4).map(|i| (i, (i + 2) % 4, Expr::integer(1))))
            .unwrap();
        let transform_t = transform.transpose().unwrap();
        assert_eq!(transform_t.mul(&eta).unwrap().mul(&transform).unwrap(), eta);
        let h = background.generalized_metric().unwrap();
        assert_matrix_value_eq(&h.mul(&eta).unwrap().mul(&h).unwrap(), &eta);
        let expected = transform_t.mul(&h).unwrap().mul(&transform).unwrap();
        assert_matrix_value_eq(
            &background.buscher(0).unwrap().generalized_metric().unwrap(),
            &expected,
        );
    }

    #[test]
    fn buscher_handles_a_timelike_rational_pivot_and_rejects_a_null_pivot() {
        let z = Matrix::zeros(1, 1).unwrap();
        let phi = Expr::symbol("phi");
        let timelike =
            NsNsBackground::new(matrix([[Expr::integer(-2)]]), z.clone(), phi.clone()).unwrap();
        let transformed = timelike.buscher(0).unwrap();
        assert_eq!(
            transformed.metric().entry(0, 0).unwrap(),
            Expr::rational(-1, 2).unwrap()
        );
        assert_eq!(transformed.buscher(0).unwrap(), timelike);

        let null = NsNsBackground::new(
            matrix([[0, 1], [1, 0]].map(|r| r.map(Expr::integer))),
            Matrix::zeros(2, 2).unwrap(),
            phi.clone(),
        )
        .unwrap();
        assert_eq!(null.metric_determinant().unwrap(), Expr::integer(-1));
        assert_eq!(null.buscher(0), Err(DualityError::NullIsometry { axis: 0 }));
        assert_eq!(
            null.buscher(2),
            Err(DualityError::AxisOutOfBounds {
                axis: 2,
                dimension: 2
            })
        );
        let singular = NsNsBackground::new(z.clone(), z, phi).unwrap();
        assert_eq!(
            singular.generalized_metric(),
            Err(DualityError::SingularMetric)
        );
        assert_eq!(
            singular.dilaton_density(),
            Err(DualityError::SingularMetric)
        );
    }

    #[test]
    fn tensor_guards_survive_sparse_zero_elision() {
        let q = Expr::symbol("q");
        let guard = DomainCondition::NonZero(q);
        let two_form = matrix([[Expr::integer(0).with_domain_condition(guard.clone())]]);
        let background =
            NsNsBackground::new(matrix([[Expr::integer(2)]]), two_form, Expr::integer(0)).unwrap();
        let transformed = background.buscher(0).unwrap();
        assert_eq!(transformed.two_form().stored_entries(), 0);
        assert!(transformed.two_form().domain_conditions().contains(&guard));
        assert!(transformed.metric().domain_conditions().contains(&guard));
        assert!(
            background
                .generalized_metric()
                .unwrap()
                .domain_conditions()
                .contains(&guard)
        );
        assert_eq!(
            NsNsBackground::new(
                matrix([[Expr::integer(1)]]),
                matrix([[Expr::symbol("badB")]]),
                Expr::integer(0)
            ),
            Err(DualityError::TwoFormNotAntisymmetric { row: 0, column: 0 }),
        );
    }

    #[test]
    fn iib_symbolic_mobius_action_and_einstein_kinetics() {
        let [a, b, c, x, y] = symbols(["a", "b", "c", "x", "y"]);
        let d = Expr::mul([
            Expr::add([Expr::integer(1), Expr::mul([b.clone(), c.clone()])]),
            Expr::pow(a.clone(), -1).unwrap(),
        ]);
        let action = IibSl2::new(a.clone(), b, c, d).unwrap();
        let tau = IibAxiodilaton::new(x, y.clone()).unwrap();
        let transformed = action.transform_axiodilaton(&tau).unwrap();
        let (x2, y2) = transformed.parts();
        assert!(y2.domain_conditions().contains(&DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [y]
        )));
        assert!(
            y2.domain_conditions()
                .contains(&DomainCondition::NonZero(a))
        );

        let tangent = symbols(["dx", "dy"]);
        let other_tangent = symbols(["dX", "dY"]);
        let moved = action.transform_tangent(&tau, &tangent).unwrap();
        for (field, given) in [x2, y2].into_iter().zip(&moved) {
            let dx = differentiate(field, &Symbol::new("x")).unwrap();
            let dy = differentiate(field, &Symbol::new("y")).unwrap();
            let actual = Expr::add([
                Expr::mul([dx, tangent[0].clone()]),
                Expr::mul([dy, tangent[1].clone()]),
            ]);
            assert_value_eq(given, &actual);
        }
        let moved_other = action.transform_tangent(&tau, &other_tangent).unwrap();
        assert_value_eq(
            &transformed.scalar_kinetic(&moved, &moved_other).unwrap(),
            &tau.scalar_kinetic(&tangent, &other_tangent).unwrap(),
        );

        let flux = symbols(["f", "h"]);
        let other_flux = symbols(["F", "H"]);
        let moved_flux = action.transform_doublet(&flux);
        let moved_other_flux = action.transform_doublet(&other_flux);
        assert_value_eq(
            &transformed
                .three_form_kinetic(&moved_flux, &moved_other_flux)
                .unwrap(),
            &tau.three_form_kinetic(&flux, &other_flux).unwrap(),
        );
        let recovered_flux = action.inverse().transform_doublet(&moved_flux);
        for (recovered, original) in recovered_flux.iter().zip(&flux) {
            assert_value_eq(recovered, original);
        }
    }

    #[test]
    fn iib_generators_and_invalid_inputs() {
        let [x, y] = symbols(["x", "y"]);
        let tau = IibAxiodilaton::new(x.clone(), y.clone()).unwrap();
        let t = IibSl2::new(1.into(), 1.into(), 0.into(), 1.into()).unwrap();
        let translated = t.transform_axiodilaton(&tau).unwrap();
        assert_value_eq(
            translated.parts().0,
            &Expr::add([x.clone(), Expr::integer(1)]),
        );
        assert_value_eq(translated.parts().1, &y);
        let s = IibSl2::new(0.into(), (-1).into(), 1.into(), 0.into()).unwrap();
        let s_tau = s.transform_axiodilaton(&tau).unwrap();
        let reciprocal_norm = Expr::pow(Expr::add([square(&x), square(&y)]), -1).unwrap();
        assert_value_eq(
            s_tau.parts().0,
            &Expr::mul([negate(x.clone()), reciprocal_norm.clone()]),
        );
        assert_value_eq(s_tau.parts().1, &Expr::mul([y.clone(), reciprocal_norm]));
        let s2_tau = s.transform_axiodilaton(&s_tau).unwrap();
        assert_value_eq(s2_tau.parts().0, &x);
        assert_value_eq(s2_tau.parts().1, &y);
        assert_eq!(
            IibSl2::new(2.into(), 0.into(), 0.into(), 1.into()),
            Err(DualityError::NotSpecialLinear)
        );
        assert_eq!(
            IibAxiodilaton::new(x, (-1).into()),
            Err(DualityError::NotUpperHalfPlane)
        );
    }

    fn matrix<const N: usize>(rows: [[Expr; N]; N]) -> Matrix {
        Matrix::from_rows(rows.into_iter().map(Vec::from).collect()).unwrap()
    }

    fn symbols<const N: usize>(names: [&str; N]) -> [Expr; N] {
        names.map(Expr::symbol)
    }

    fn assert_matrix_value_eq(left: &Matrix, right: &Matrix) {
        assert_eq!(left.shape(), right.shape());
        for i in 0..left.rows() {
            for j in 0..left.columns() {
                assert_value_eq(&left.entry(i, j).unwrap(), &right.entry(i, j).unwrap());
            }
        }
    }

    fn assert_value_eq(left: &Expr, right: &Expr) {
        let difference = subtract(left.clone(), right.clone());
        assert!(
            ExprFieldBridge::default()
                .intern_expr(&difference)
                .unwrap()
                .is_zero(),
            "{left} != {right}"
        );
    }
}
