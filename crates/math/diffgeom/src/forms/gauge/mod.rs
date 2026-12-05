//! Local matrix-valued gauge connections and Chern–Weil forms.
//!
//! In a fixed trivialization, `F = dA + A ∧ A` and a frame change `g` acts by
//! `A ↦ g⁻¹Ag + g⁻¹dg`. Matrix products of forms always include the wedge.

use symrs::{AssumptionError, Assumptions, Expr, Predicate, complex_conjugate, pi};
use thiserror::Error;

use super::{Chart, DifferentialForm, FormError, Terms};
use crate::GeometryError;
use crate::scalar::{is_zero, negate, scale};

mod matrix;

pub use matrix::MatrixForm;
use matrix::{check_degree, finish_form, imaginary_unit, scalar_form, scale_form};

/// The defining matrix representation used by the local connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaugeGroup {
    /// General linear group in any supported matrix rank.
    Gl,
    U1,
    Su2,
    Su3,
    /// Special orthogonal group in a real, oriented orthonormal frame.
    So,
}

/// Invalid gauge data or exhausted symbolic exact-work limits.
#[derive(Debug, Error)]
pub enum GaugeError {
    #[error(transparent)]
    Form(#[from] FormError),
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    #[error(transparent)]
    Assumptions(#[from] AssumptionError),
    #[error("matrix forms must have positive rank")]
    EmptyMatrix,
    #[error("{group:?} requires matrix rank {expected}, got {actual}")]
    GroupRank {
        group: GaugeGroup,
        expected: usize,
        actual: usize,
    },
    #[error("the potential could not be certified to take values in the Lie algebra of {0:?}")]
    LieAlgebra(GaugeGroup),
    #[error("the frame change could not be certified to take values in {0:?}")]
    GroupMembership(GaugeGroup),
    #[error("the gauge matrix has zero determinant")]
    Singular,
    #[error("the supplied inverse could not be certified on both sides")]
    InvalidInverse,
    #[error("the Pfaffian requires an even matrix rank, got {0}")]
    OddPfaffianRank(usize),
    #[error("the Pfaffian requires a skew-symmetric matrix of two-forms")]
    NonSkewPfaffian,
    #[error("the Euler form requires a special orthogonal connection")]
    EulerGroup,
}

/// A degree-one potential with an exactly verified Lie-algebra constraint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaugeConnection {
    group: GaugeGroup,
    potential: MatrixForm,
}

impl GaugeConnection {
    /// Validates degree, defining rank, and the Lie-algebra equations.
    ///
    /// Chart coordinates are real. Use explicit `Re`/`Im` projections for
    /// independent parameters whose realness is otherwise unknown to the CAS.
    pub fn new(group: GaugeGroup, potential: MatrixForm) -> Result<Self, GaugeError> {
        check_degree(1, potential.degree())?;
        check_group_rank(group, potential.rank())?;
        if group != GaugeGroup::Gl {
            let adjoint = adjoint(&potential)?;
            if !potential.add(&adjoint)?.is_zero()
                || (matches!(group, GaugeGroup::Su2 | GaugeGroup::Su3)
                    && !potential.trace()?.is_zero())
                || (group == GaugeGroup::So && !is_real_matrix(&potential)?)
            {
                return Err(GaugeError::LieAlgebra(group));
            }
        }
        Ok(Self { group, potential })
    }

    pub fn group(&self) -> GaugeGroup {
        self.group
    }

    pub fn potential(&self) -> &MatrixForm {
        &self.potential
    }

    /// Computes `F = dA + A ∧ A`.
    pub fn curvature(&self) -> Result<MatrixForm, GaugeError> {
        self.potential
            .exterior_derivative()?
            .add(&self.potential.wedge(&self.potential)?)
    }

    /// Computes `dX + A ∧ X − (−1)^deg(X) X ∧ A`.
    pub fn covariant_derivative(&self, form: &MatrixForm) -> Result<MatrixForm, GaugeError> {
        let left = self.potential.wedge(form)?;
        let right = form.wedge(&self.potential)?;
        let derivative = form.exterior_derivative()?.add(&left)?;
        if form.degree().rem_euclid(2) == 0 {
            derivative.subtract(&right)
        } else {
            derivative.add(&right)
        }
    }

    /// Computes the exact Bianchi residual `D_A F`.
    pub fn bianchi_residual(&self) -> Result<MatrixForm, GaugeError> {
        self.covariant_derivative(&self.curvature()?)
    }

    /// Changes frame by `A ↦ g⁻¹Ag + g⁻¹dg`, requiring `g` to be in this group.
    pub fn gauge_transform(&self, change: &GaugeTransform) -> Result<Self, GaugeError> {
        self.potential.require_compatible(change.matrix())?;
        check_group_change(self.group, change)?;
        let potential = change.conjugate(&self.potential)?.add(
            &change
                .inverse
                .wedge(&change.matrix.exterior_derivative()?)?,
        )?;
        Ok(Self {
            group: self.group,
            potential,
        })
    }

    /// Computes `F(A^g) − g⁻¹ F(A) g` on the domain of the frame change.
    pub fn curvature_covariance_residual(
        &self,
        change: &GaugeTransform,
    ) -> Result<MatrixForm, GaugeError> {
        self.gauge_transform(change)?
            .curvature()?
            .subtract(&change.conjugate(&self.curvature()?)?)
    }

    /// The unnormalized Chern–Simons form `tr(A ∧ dA + ⅔ A ∧ A ∧ A)`.
    pub fn chern_simons_3(&self) -> Result<DifferentialForm, GaugeError> {
        let a = self.potential();
        let cubic = a.wedge(a)?.wedge(a)?.trace()?;
        let quadratic = a.wedge(&a.exterior_derivative()?)?.trace()?;
        let mut terms = Terms::default();
        terms.push_scaled_form(&quadratic, &Expr::integer(1));
        terms.push_scaled_form(&cubic, &Expr::rational(2, 3).map_err(GeometryError::from)?);
        finish_form(terms, a.chart(), 3)
    }

    /// Computes `d CS₃ − tr(F ∧ F)` as an exact scalar form.
    pub fn chern_simons_residual(&self) -> Result<DifferentialForm, GaugeError> {
        let f = self.curvature()?;
        let derivative = self.chern_simons_3()?.exterior_derivative()?;
        let mut terms = Terms::default();
        terms.push_scaled_form(&derivative, &Expr::integer(1));
        terms.push_scaled_form(&f.wedge(&f)?.trace()?, &Expr::integer(-1));
        finish_form(terms, self.potential().chart(), 4)
    }

    /// The degree-two part of `det(1 + iF/(2π))`.
    pub fn first_chern_form(&self) -> Result<DifferentialForm, GaugeError> {
        scale_form(&self.curvature()?.trace()?, &chern_scale()?)
    }

    /// The degree-four part of `det(1 + iF/(2π))`.
    pub fn second_chern_form(&self) -> Result<DifferentialForm, GaugeError> {
        let f = self.curvature()?;
        let trace = f.trace()?;
        let mut terms = Terms::default();
        terms.push_scaled_form(&trace.wedge(&trace)?, &Expr::integer(1));
        terms.push_scaled_form(&f.wedge(&f)?.trace()?, &Expr::integer(-1));
        let quadratic = finish_form(terms, f.chart(), 4)?;
        scale_form(
            &quadratic,
            &scale(Expr::pow(two_pi(), -2).map_err(GeometryError::from)?, -1, 2),
        )
    }

    /// Returns `chₖ = tr((iF/(2π))^k)/k!` for `0 ≤ k ≤ order`, omitting
    /// orders whose exterior degree is larger than the chart dimension.
    pub fn chern_character(&self, order: usize) -> Result<Vec<DifferentialForm>, GaugeError> {
        let a = self.potential();
        let order = order.min(a.chart().dimension() / 2);
        let rank = i64::try_from(a.rank()).expect("bounded matrix rank fits i64");
        let rank = Expr::integer(rank).with_conditions(a.domain_conditions().cloned());
        let mut forms = vec![scalar_form(a.chart(), rank)?];
        if order == 0 {
            return Ok(forms);
        }
        let normalized = self.curvature()?.scale(&chern_scale()?)?;
        let mut power = normalized.diagonal_scalar(&Expr::integer(1))?;
        for k in 1..=order {
            let k = i64::try_from(k).expect("chart-bounded order fits i64");
            power = power
                .wedge(&normalized)?
                .scale(&scale(Expr::integer(1), 1, k))?;
            forms.push(power.trace()?);
        }
        Ok(forms)
    }

    /// The degree-four polynomial `−tr(F ∧ F)/(8π²)`, representing `p₁`
    /// when the connection is on a real vector bundle.
    pub fn first_pontryagin_form(&self) -> Result<DifferentialForm, GaugeError> {
        let f = self.curvature()?;
        let factor = scale(Expr::pow(two_pi(), -2).map_err(GeometryError::from)?, -1, 2);
        scale_form(&f.wedge(&f)?.trace()?, &factor)
    }

    /// The oriented Euler form `Pf(F/(2π))` of an even-rank SO connection.
    pub fn euler_form(&self) -> Result<DifferentialForm, GaugeError> {
        if self.group() != GaugeGroup::So {
            return Err(GaugeError::EulerGroup);
        }
        check_even_rank(self.potential())?;
        let curvature = self.curvature()?;
        let rank = i64::try_from(curvature.rank()).expect("bounded matrix rank fits i64");
        let normalization = Expr::pow(two_pi(), -rank / 2).map_err(GeometryError::from)?;
        scale_form(&skew_pfaffian(&curvature)?, &normalization)
    }
}

/// A degree-zero frame change and its inverse, with their joint domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GaugeTransform {
    matrix: MatrixForm,
    inverse: MatrixForm,
}

impl GaugeTransform {
    /// Constructs the inverse on the nonsingular domain without pivot restrictions.
    pub fn new(matrix: MatrixForm) -> Result<Self, GaugeError> {
        check_degree(0, matrix.degree())?;
        let (adjugate_factor, constant) = characteristic_constant(&matrix)?;
        if is_zero(&constant) {
            return Err(GaugeError::Singular);
        }
        let factor = negate(Expr::pow(constant, -1).map_err(GeometryError::from)?);
        let inverse = adjugate_factor.scale(&factor)?;
        Ok(Self::on_joint_domain(matrix, inverse))
    }

    /// Verifies an explicit inverse by checking both `g g⁻¹ = 1` and `g⁻¹ g = 1`.
    pub fn with_inverse(matrix: MatrixForm, inverse: MatrixForm) -> Result<Self, GaugeError> {
        check_degree(0, matrix.degree())?;
        check_degree(0, inverse.degree())?;
        let identity = matrix.diagonal_scalar(&Expr::integer(1))?;
        if !matrix.wedge(&inverse)?.subtract(&identity)?.is_zero()
            || !inverse.wedge(&matrix)?.subtract(&identity)?.is_zero()
        {
            return Err(GaugeError::InvalidInverse);
        }
        Ok(Self::on_joint_domain(matrix, inverse))
    }

    pub fn matrix(&self) -> &MatrixForm {
        &self.matrix
    }

    pub fn inverse(&self) -> &MatrixForm {
        &self.inverse
    }

    /// Transforms an endomorphism-valued form by `X ↦ g⁻¹ X g`.
    pub fn conjugate(&self, form: &MatrixForm) -> Result<MatrixForm, GaugeError> {
        self.inverse.wedge(form)?.wedge(&self.matrix)
    }

    fn on_joint_domain(matrix: MatrixForm, inverse: MatrixForm) -> Self {
        let domain = matrix
            .domain_conditions()
            .chain(inverse.domain_conditions())
            .cloned()
            .collect();
        Self {
            matrix: matrix.with_domain(&domain),
            inverse: inverse.with_domain(&domain),
        }
    }
}

/// The Pfaffian of a skew-symmetric, even-rank matrix of two-forms.
///
/// Products are wedges. The frame ordering fixes the Pfaffian sign.
pub fn pfaffian(matrix: &MatrixForm) -> Result<DifferentialForm, GaugeError> {
    check_degree(2, matrix.degree())?;
    check_even_rank(matrix)?;
    if !matrix.add(&matrix.transposed(Clone::clone)?)?.is_zero() {
        return Err(GaugeError::NonSkewPfaffian);
    }
    skew_pfaffian(matrix)
}

fn check_group_rank(group: GaugeGroup, actual: usize) -> Result<(), GaugeError> {
    let expected = match group {
        GaugeGroup::U1 => 1,
        GaugeGroup::Su2 => 2,
        GaugeGroup::Su3 => 3,
        GaugeGroup::Gl | GaugeGroup::So => return Ok(()),
    };
    if expected != actual {
        return Err(GaugeError::GroupRank {
            group,
            expected,
            actual,
        });
    }
    Ok(())
}

fn check_group_change(group: GaugeGroup, change: &GaugeTransform) -> Result<(), GaugeError> {
    if group == GaugeGroup::Gl {
        return Ok(());
    }
    if !adjoint(change.matrix())?
        .subtract(change.inverse())?
        .is_zero()
    {
        return Err(GaugeError::GroupMembership(group));
    }
    if group != GaugeGroup::U1 {
        let (_, constant) = characteristic_constant(change.matrix())?;
        let expected = if change.matrix.rank().is_multiple_of(2) {
            1
        } else {
            -1
        };
        let determinant_residual =
            matrix::scalar_form(change.matrix.chart(), constant - Expr::integer(expected))?;
        if !determinant_residual.is_zero() {
            return Err(GaugeError::GroupMembership(group));
        }
    }
    if group == GaugeGroup::So && !is_real_matrix(change.matrix())? {
        return Err(GaugeError::GroupMembership(group));
    }
    Ok(())
}

fn adjoint(matrix: &MatrixForm) -> Result<MatrixForm, GaugeError> {
    let real = real_coordinates(matrix.chart())?;
    matrix.transposed(|expr| complex_conjugate(expr, Some(&real)))
}

fn is_real_matrix(matrix: &MatrixForm) -> Result<bool, GaugeError> {
    let real = real_coordinates(matrix.chart())?;
    let transpose = matrix.transposed(Clone::clone)?;
    Ok(matrix
        .transposed(|expr| complex_conjugate(expr, Some(&real)))?
        .subtract(&transpose)?
        .is_zero())
}

fn real_coordinates(chart: &Chart) -> Result<Assumptions, AssumptionError> {
    let mut real = Assumptions::new();
    for coordinate in chart.coordinates() {
        let coordinate = Expr::from(coordinate.clone());
        real.assume(
            Predicate::equal(coordinate.clone(), Expr::apply("Re", [coordinate])),
            true,
        )?;
    }
    Ok(real)
}

// Faddeev–LeVerrier: B₀ = 1, cₖ = −tr(g Bₖ₋₁)/k, Bₖ = g Bₖ₋₁ + cₖ.
// At rank n, cₙ = det(−g) and g Bₙ₋₁ = −cₙ·1 by Cayley–Hamilton.
fn characteristic_constant(matrix: &MatrixForm) -> Result<(MatrixForm, Expr), GaugeError> {
    let mut b = matrix.diagonal_scalar(&Expr::integer(1))?;
    let mut k = 1;
    loop {
        let product = matrix.wedge(&b)?;
        let c = scale(product.trace()?.coefficient(&[])?, -1, k);
        if k as usize == matrix.rank() {
            return Ok((b, c));
        }
        b = product.add(&matrix.diagonal_scalar(&c)?)?;
        k += 1;
    }
}

fn check_even_rank(matrix: &MatrixForm) -> Result<(), GaugeError> {
    if !matrix.rank().is_multiple_of(2) {
        return Err(GaugeError::OddPfaffianRank(matrix.rank()));
    }
    Ok(())
}

fn skew_pfaffian(matrix: &MatrixForm) -> Result<DifferentialForm, GaugeError> {
    let rank = matrix.rank();
    let degree = isize::try_from(rank).expect("bounded matrix rank fits isize");
    if rank > matrix.chart().dimension() {
        let mut zero = DifferentialForm::zero(matrix.chart().clone(), degree);
        zero.domain.extend(matrix.domain_conditions().cloned());
        return Ok(zero);
    }
    let mut minors = vec![None; 1 << rank];
    minors[0] = Some(scalar_form(matrix.chart(), Expr::integer(1))?);
    let mut result = pfaffian_minor(matrix, minors.len() - 1, &mut minors)?;
    result.domain.extend(matrix.domain_conditions().cloned());
    Ok(result)
}

fn pfaffian_minor(
    matrix: &MatrixForm,
    mask: usize,
    minors: &mut [Option<DifferentialForm>],
) -> Result<DifferentialForm, GaugeError> {
    if let Some(minor) = &minors[mask] {
        return Ok(minor.clone());
    }
    let first = mask.trailing_zeros() as usize;
    let rest = mask ^ (1 << first);
    let mut terms = Terms::default();
    for (position, other) in (first + 1..matrix.rank())
        .filter(|&j| rest & (1 << j) != 0)
        .enumerate()
    {
        let entry = matrix.entry(first, other)?;
        if !entry.is_zero() {
            let minor = pfaffian_minor(matrix, rest ^ (1 << other), minors)?;
            let product = entry.wedge(&minor)?;
            let sign = Expr::integer(if position.is_multiple_of(2) { 1 } else { -1 });
            terms.push_scaled_form(&product, &sign);
        }
    }
    let degree = isize::try_from(mask.count_ones()).expect("bounded matrix rank fits isize");
    let minor = finish_form(terms, matrix.chart(), degree)?;
    minors[mask] = Some(minor.clone());
    Ok(minor)
}

fn two_pi() -> Expr {
    Expr::mul([Expr::integer(2), pi()])
}

fn chern_scale() -> Result<Expr, GaugeError> {
    let reciprocal = Expr::pow(two_pi(), -1).map_err(GeometryError::from)?;
    Ok(Expr::mul([imaginary_unit(), reciprocal]))
}

#[cfg(test)]
mod tests {
    use symrs::{DomainCondition, Expr, Symbol, complex_im, complex_re, cos, pi, sin};

    use super::super::{Chart, DifferentialForm, FormError};
    use super::matrix::imaginary_unit;
    use super::{GaugeConnection, GaugeError, GaugeGroup, GaugeTransform, MatrixForm, pfaffian};
    use crate::GeometryError;
    use crate::scalar::{is_zero, negate, normalize};

    #[test]
    fn matrix_wedge_is_ordered_and_guarded_zero_keeps_its_domain() {
        let chart = chart(["x", "y"]);
        let x = Expr::symbol("x");
        let dx_over_x = form(&chart, [([0], Expr::pow(x.clone(), -1).unwrap())]);
        let dy = form(&chart, [([1], Expr::integer(1))]);
        let zero = DifferentialForm::zero(chart.clone(), 1);
        let a = matrix([[zero.clone(), dx_over_x], [zero.clone(), zero.clone()]]);
        let b = matrix([[zero.clone(), zero.clone()], [dy, zero]]);
        let forward = a.wedge(&b).unwrap();
        let reverse = b.wedge(&a).unwrap();
        assert_value(
            forward.entry(0, 0).unwrap().coefficient(&[0, 1]).unwrap(),
            Expr::pow(x.clone(), -1).unwrap(),
        );
        assert_value(
            reverse.entry(1, 1).unwrap().coefficient(&[0, 1]).unwrap(),
            negate(Expr::pow(x.clone(), -1).unwrap()),
        );
        assert!(forward.entry(1, 1).unwrap().is_zero());
        assert!(reverse.entry(0, 0).unwrap().is_zero());
        let difference = forward.subtract(&forward).unwrap();
        assert!(difference.is_zero());
        assert!(
            difference
                .domain_conditions()
                .any(|guard| matches!(guard, DomainCondition::NonZero(expr) if expr == &x))
        );
    }

    #[test]
    fn nonabelian_curvature_bianchi_and_transgression_are_exact() {
        let chart = chart(["x", "y", "z", "t"]);
        let [x, y, z, t] = ["x", "y", "z", "t"].map(Expr::symbol);
        let i = imaginary_unit();
        let a = form(&chart, [([0], x.clone() * i.clone())]);
        let b = form(&chart, [([1], y.clone())]);
        let zero = DifferentialForm::zero(chart.clone(), 1);
        let connection = GaugeConnection::new(
            GaugeGroup::Su2,
            matrix([
                [zero.clone(), a.add(&b).unwrap()],
                [
                    a.add(&form(&chart, [([1], negate(y.clone()))])).unwrap(),
                    zero,
                ],
            ]),
        )
        .unwrap();
        assert_value(
            connection
                .curvature()
                .unwrap()
                .entry(0, 0)
                .unwrap()
                .coefficient(&[0, 1])
                .unwrap(),
            Expr::integer(-2) * i.clone() * x.clone() * y.clone(),
        );

        let diagonal = form(&chart, [([0], i.clone() * t.clone())]);
        let diagonal_negative = form(&chart, [([0], negate(i.clone() * t))]);
        let offdiag = form(
            &chart,
            [
                ([1], i.clone() * x.clone()),
                ([2], y.clone()),
                ([3], i.clone() * z.clone()),
            ],
        );
        let offdiag_swapped = form(
            &chart,
            [([1], i.clone() * x), ([2], negate(y)), ([3], i * z)],
        );
        let connection = GaugeConnection::new(
            GaugeGroup::Su2,
            matrix([[diagonal, offdiag], [offdiag_swapped, diagonal_negative]]),
        )
        .unwrap();
        let curvature = connection.curvature().unwrap();
        assert!(!curvature.is_zero());
        assert!(!curvature.exterior_derivative().unwrap().is_zero());
        assert!(connection.bianchi_residual().unwrap().is_zero());
        assert!(
            !curvature
                .wedge(&curvature)
                .unwrap()
                .trace()
                .unwrap()
                .is_zero()
        );
        assert!(!connection.chern_simons_3().unwrap().is_zero());
        assert!(connection.chern_simons_residual().unwrap().is_zero());

        let scalar_matrix = MatrixForm::from_functions(
            chart,
            vec![
                vec![Expr::integer(1), Expr::integer(1)],
                vec![Expr::integer(0), Expr::integer(0)],
            ],
        )
        .unwrap();
        for form in [&scalar_matrix, connection.potential()] {
            let dd = connection
                .covariant_derivative(&connection.covariant_derivative(form).unwrap())
                .unwrap();
            let commutator = curvature
                .wedge(form)
                .unwrap()
                .subtract(&form.wedge(&curvature).unwrap())
                .unwrap();
            assert!(!commutator.is_zero());
            assert!(dd.subtract(&commutator).unwrap().is_zero());
        }
    }

    #[test]
    fn symbolic_gl_frame_change_covaries_curvature_and_retains_open_domain() {
        let chart = chart(["x", "y", "z"]);
        let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
        let one = Expr::integer(1);
        let zero = Expr::integer(0);
        let change = GaugeTransform::new(
            MatrixForm::from_functions(
                chart.clone(),
                vec![vec![x.clone(), y.clone()], vec![zero.clone(), one.clone()]],
            )
            .unwrap(),
        )
        .unwrap();
        let supplied_inverse = MatrixForm::from_functions(
            chart.clone(),
            vec![
                vec![
                    Expr::pow(x.clone(), -1).unwrap(),
                    negate(y * Expr::pow(x.clone(), -1).unwrap()),
                ],
                vec![zero, one],
            ],
        )
        .unwrap();
        assert!(
            change
                .inverse()
                .subtract(&supplied_inverse)
                .unwrap()
                .is_zero()
        );
        GaugeTransform::with_inverse(change.matrix().clone(), supplied_inverse).unwrap();
        let zero = DifferentialForm::zero(chart.clone(), 1);
        let connection = GaugeConnection::new(
            GaugeGroup::Gl,
            matrix([
                [zero.clone(), form(&chart, [([1], z)])],
                [form(&chart, [([2], x.clone())]), zero],
            ]),
        )
        .unwrap();
        let transformed = connection.gauge_transform(&change).unwrap();
        assert!(
            !transformed
                .potential()
                .subtract(connection.potential())
                .unwrap()
                .is_zero()
        );
        let residual = connection.curvature_covariance_residual(&change).unwrap();
        assert!(residual.is_zero());
        assert!(
            residual
                .domain_conditions()
                .any(|guard| matches!(guard, DomainCondition::NonZero(expr) if expr == &x))
        );

        let rank = 5;
        let rows = (0..rank)
            .map(|i| {
                (0..rank)
                    .map(|j| match (i, j) {
                        (0, 0) => x.clone(),
                        (0, 1) | (1, 0) => Expr::integer(1),
                        (i, j) if i == j && i >= 2 => Expr::integer(1),
                        _ => Expr::integer(0),
                    })
                    .collect()
            })
            .collect();
        let change = GaugeTransform::new(MatrixForm::from_functions(chart, rows).unwrap()).unwrap();
        assert_eq!(change.inverse().rank(), rank);
        assert_eq!(change.inverse().domain_conditions().count(), 0);
        assert_value(
            change
                .inverse()
                .entry(1, 1)
                .unwrap()
                .coefficient(&[])
                .unwrap(),
            negate(x),
        );
    }

    #[test]
    fn unitary_line_character_has_exact_normalization_through_degree_six() {
        let chart = chart(["x", "y", "z", "t", "u", "v"]);
        let potential = form(
            &chart,
            [
                ([1], negate(imaginary_unit() * Expr::symbol("x"))),
                ([3], negate(imaginary_unit() * Expr::symbol("z"))),
                ([5], negate(imaginary_unit() * Expr::symbol("u"))),
            ],
        );
        let a = GaugeConnection::new(GaugeGroup::U1, matrix([[potential.clone()]])).unwrap();
        assert!(
            a.curvature()
                .unwrap()
                .entry(0, 0)
                .unwrap()
                .add(&form(
                    &chart,
                    [
                        ([0, 1], imaginary_unit()),
                        ([2, 3], imaginary_unit()),
                        ([4, 5], imaginary_unit())
                    ]
                ))
                .unwrap()
                .is_zero()
        );
        assert!(a.second_chern_form().unwrap().is_zero());
        assert!(a.chern_simons_residual().unwrap().is_zero());
        let c1 = a.first_chern_form().unwrap();
        assert_value(c1.coefficient(&[0, 1]).unwrap(), pi_power(-1));
        let ch = a.chern_character(usize::MAX).unwrap();
        assert_eq!(
            ch.iter().map(DifferentialForm::degree).collect::<Vec<_>>(),
            [0, 2, 4, 6]
        );
        assert_value(ch[0].coefficient(&[]).unwrap(), Expr::integer(1));
        assert_eq!(ch[1], c1);
        assert_value(ch[2].coefficient(&[0, 1, 2, 3]).unwrap(), pi_power(-2));
        assert_value(
            ch[3].coefficient(&[0, 1, 2, 3, 4, 5]).unwrap(),
            pi_power(-3),
        );
        let x = Expr::symbol("x");
        let rotation = imaginary_unit() * sin(&x);
        let g = MatrixForm::from_functions(chart.clone(), vec![vec![cos(&x) + rotation.clone()]])
            .unwrap();
        let inverse = MatrixForm::from_functions(chart, vec![vec![cos(&x) - rotation]]).unwrap();
        let change = GaugeTransform::with_inverse(g, inverse).unwrap();
        let transformed = a.gauge_transform(&change).unwrap();
        let original = a
            .potential()
            .entry(0, 0)
            .unwrap()
            .coefficient(&[0])
            .unwrap();
        let updated = transformed
            .potential()
            .entry(0, 0)
            .unwrap()
            .coefficient(&[0])
            .unwrap();
        let change_term = updated - original;
        let real_coordinates = super::real_coordinates(a.potential().chart()).unwrap();
        assert_value(
            complex_re(&change_term, Some(&real_coordinates)),
            Expr::integer(0),
        );
        assert_value(
            complex_im(&change_term, Some(&real_coordinates)),
            Expr::integer(1),
        );
        assert!(a.curvature_covariance_residual(&change).unwrap().is_zero());
    }

    #[test]
    fn special_unitary_rank_three_has_traceless_curvature_and_quadratic_chern_form() {
        let chart = chart(["x", "y", "z", "t"]);
        let i = imaginary_unit();
        let x = Expr::symbol("x");
        let z = Expr::symbol("z");
        let b = form(
            &chart,
            [([1], i.clone() * x.clone()), ([3], i.clone() * z.clone())],
        );
        let c = form(
            &chart,
            [([1], negate(i.clone() * x)), ([3], negate(i.clone() * z))],
        );
        let zero = DifferentialForm::zero(chart.clone(), 1);
        let a = GaugeConnection::new(
            GaugeGroup::Su3,
            matrix([
                [b.clone(), zero.clone(), zero.clone()],
                [zero.clone(), c, zero.clone()],
                [zero.clone(), zero.clone(), zero.clone()],
            ]),
        )
        .unwrap();
        assert!(a.first_chern_form().unwrap().is_zero());
        assert!(a.bianchi_residual().unwrap().is_zero());
        assert_value(
            a.second_chern_form()
                .unwrap()
                .coefficient(&[0, 1, 2, 3])
                .unwrap(),
            negate(Expr::integer(2) * pi_power(-2)),
        );
        assert!(matches!(
            GaugeConnection::new(
                GaugeGroup::Su3,
                matrix([
                    [b, zero.clone(), zero.clone()],
                    [zero.clone(), zero.clone(), zero.clone()],
                    [zero.clone(), zero.clone(), zero]
                ])
            ),
            Err(GaugeError::LieAlgebra(GaugeGroup::Su3))
        ));
        let change = GaugeTransform::new(
            MatrixForm::from_functions(
                chart,
                vec![
                    vec![i.clone(), Expr::integer(0), Expr::integer(0)],
                    vec![Expr::integer(0), negate(i), Expr::integer(0)],
                    vec![Expr::integer(0), Expr::integer(0), Expr::integer(1)],
                ],
            )
            .unwrap(),
        )
        .unwrap();
        assert!(a.curvature_covariance_residual(&change).unwrap().is_zero());
    }

    #[test]
    fn oriented_pfaffian_and_pontryagin_form_have_correct_signs() {
        let chart = chart(["x", "y", "z", "t"]);
        let x = Expr::symbol("x");
        let z = Expr::symbol("z");
        let zero = DifferentialForm::zero(chart.clone(), 1);
        let first = form(&chart, [([1], x.clone()), ([3], z.clone())]);
        let second = form(
            &chart,
            [
                ([1], Expr::integer(2) * x.clone()),
                ([3], Expr::integer(3) * z.clone()),
            ],
        );
        let minus_first = form(&chart, [([1], negate(x.clone())), ([3], negate(z.clone()))]);
        let minus_second = form(
            &chart,
            [
                ([1], Expr::integer(-2) * x.clone()),
                ([3], Expr::integer(-3) * z),
            ],
        );
        // Put the two blocks at indices (0,2) and (1,3): the Pfaffian term is negative.
        let a = GaugeConnection::new(
            GaugeGroup::So,
            matrix([
                [zero.clone(), zero.clone(), first, zero.clone()],
                [zero.clone(), zero.clone(), zero.clone(), second],
                [minus_first, zero.clone(), zero.clone(), zero.clone()],
                [zero.clone(), minus_second, zero.clone(), zero],
            ]),
        )
        .unwrap();
        let curvature = a.curvature().unwrap();
        let orientation = [0, 1, 2, 3];
        assert_value(
            pfaffian(&curvature)
                .unwrap()
                .coefficient(&orientation)
                .unwrap(),
            Expr::integer(-5),
        );
        assert_value(
            a.euler_form().unwrap().coefficient(&orientation).unwrap(),
            Expr::integer(-5) * pi_power(-2),
        );
        assert_value(
            a.first_pontryagin_form()
                .unwrap()
                .coefficient(&orientation)
                .unwrap(),
            Expr::integer(14) * pi_power(-2),
        );
        let cos = cos(&x);
        let sin = sin(&x);
        let z = Expr::integer(0);
        let o = Expr::integer(1);
        let change = GaugeTransform::new(
            MatrixForm::from_functions(
                chart,
                vec![
                    vec![cos.clone(), negate(sin.clone()), z.clone(), z.clone()],
                    vec![sin, cos, z.clone(), z.clone()],
                    vec![z.clone(), z.clone(), o.clone(), z.clone()],
                    vec![z.clone(), z.clone(), z, o],
                ],
            )
            .unwrap(),
        )
        .unwrap();
        assert!(a.curvature_covariance_residual(&change).unwrap().is_zero());
        let e = a.gauge_transform(&change).unwrap().euler_form().unwrap();
        assert_value(
            e.coefficient(&orientation).unwrap(),
            Expr::integer(-5) * pi_power(-2),
        );
    }

    #[test]
    fn rejects_nonmembers_invalid_inverses_and_incompatible_matrices() {
        let xy = chart(["x", "y"]);
        let yx = chart(["y", "x"]);
        let a = DifferentialForm::zero(xy.clone(), 1);
        let b = DifferentialForm::zero(yx, 1);
        let c = DifferentialForm::zero(xy.clone(), 2);
        assert!(matches!(
            MatrixForm::new(vec![]),
            Err(GaugeError::EmptyMatrix)
        ));
        assert!(matches!(
            MatrixForm::new(vec![vec![a.clone(), b.clone()], vec![b, a.clone()]]),
            Err(GaugeError::Form(FormError::Geometry(
                GeometryError::ChartMismatch
            )))
        ));
        assert!(matches!(
            MatrixForm::new(vec![vec![a.clone(), c.clone()], vec![c, a.clone()]]),
            Err(GaugeError::Form(FormError::DegreeMismatch { .. }))
        ));
        assert!(matches!(
            GaugeConnection::new(GaugeGroup::Su2, matrix([[a.clone()]])),
            Err(GaugeError::GroupRank { .. })
        ));
        let i = form(&xy, [([0], imaginary_unit())]);
        assert!(matches!(
            GaugeConnection::new(
                GaugeGroup::So,
                matrix([[i.clone(), a.clone()], [a.clone(), a.clone()]])
            ),
            Err(GaugeError::LieAlgebra(GaugeGroup::So))
        ));
        let u1 = GaugeConnection::new(GaugeGroup::U1, matrix([[i]])).unwrap();
        let rank_one =
            |x| MatrixForm::from_functions(xy.clone(), vec![vec![Expr::integer(x)]]).unwrap();
        assert!(matches!(
            GaugeTransform::new(rank_one(0)),
            Err(GaugeError::Singular)
        ));
        assert!(matches!(
            GaugeTransform::with_inverse(rank_one(2), rank_one(1)),
            Err(GaugeError::InvalidInverse)
        ));
        assert!(matches!(
            u1.gauge_transform(&GaugeTransform::new(rank_one(2)).unwrap()),
            Err(GaugeError::GroupMembership(GaugeGroup::U1))
        ));
        let so = GaugeConnection::new(
            GaugeGroup::So,
            matrix([[a.clone(), a.clone()], [a.clone(), a]]),
        )
        .unwrap();
        let reflection = MatrixForm::from_functions(
            xy.clone(),
            vec![
                vec![Expr::integer(1), Expr::integer(0)],
                vec![Expr::integer(0), Expr::integer(-1)],
            ],
        )
        .unwrap();
        assert!(matches!(
            so.gauge_transform(&GaugeTransform::new(reflection).unwrap()),
            Err(GaugeError::GroupMembership(GaugeGroup::So))
        ));
        let top = form(&xy, [([0, 1], Expr::integer(1))]);
        assert!(matches!(
            pfaffian(&matrix([[top.clone()]])),
            Err(GaugeError::OddPfaffianRank(1))
        ));
        let zero = DifferentialForm::zero(xy, 2);
        assert!(matches!(
            pfaffian(&matrix([[top, zero.clone()], [zero.clone(), zero]])),
            Err(GaugeError::NonSkewPfaffian)
        ));
    }

    fn chart<const N: usize>(names: [&str; N]) -> Chart {
        Chart::new(names.into_iter().map(Symbol::new).collect()).unwrap()
    }

    fn form<const P: usize, const N: usize>(
        chart: &Chart,
        terms: [([usize; P], Expr); N],
    ) -> DifferentialForm {
        DifferentialForm::new(
            chart.clone(),
            P as isize,
            terms.map(|(axes, value)| (axes.to_vec(), value)),
        )
        .unwrap()
    }

    fn matrix<const N: usize>(rows: [[DifferentialForm; N]; N]) -> MatrixForm {
        MatrixForm::new(rows.into_iter().map(Vec::from).collect()).unwrap()
    }

    fn pi_power(power: i64) -> Expr {
        Expr::pow(Expr::integer(2) * pi(), power).unwrap()
    }

    fn assert_value(actual: Expr, expected: Expr) {
        assert!(
            is_zero(&normalize(actual.clone() - expected.clone()).unwrap()),
            "{actual} != {expected}"
        );
    }
}
