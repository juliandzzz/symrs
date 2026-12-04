use symrs::{Expr, pi};

use super::super::{DifferentialForm, Terms};
use super::matrix::{check_degree, finish_form, imaginary_unit, scalar_form, scale_form};
use super::{GaugeConnection, GaugeError, GaugeGroup, MatrixForm};
use crate::GeometryError;
use crate::scalar::scale;

impl GaugeConnection {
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
