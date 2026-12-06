//! Exact scalar CAD reductions. Each accepted problem quantifies over all real
//! matrices of the given positive dimensions, subject only to the stated bounds
//! on all `min(rows, cols)` singular values.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::{Expr, Polynomial, PolynomialError, RealAlgebraic, Symbol};
use symrs_verify::smt::Model;
use symrs_verify::{SmtFormula, SmtLimits, SmtResult, SmtSolver, SmtUnknown};
use thiserror::Error;

use crate::matrix_calc::Shape;

/// Which spectrum the same-operator polynomial comparison uses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpectralTarget {
    /// Compare on the `min(rows, cols)` singular values.
    SingularValues,
    /// Compare on the full spectrum of `[[0, X], [X^T, 0]]`.
    SymmetricDilation,
}

/// A closed nonempty interval in the nonnegative reals.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SingularValueInterval {
    lower: BigRational,
    upper: Option<BigRational>,
}

impl SingularValueInterval {
    pub fn new(lower: BigRational, upper: Option<BigRational>) -> Result<Self, SpectralError> {
        if lower.denom().is_zero()
            || lower.is_negative()
            || upper
                .as_ref()
                .is_some_and(|x| x.denom().is_zero() || x < &lower)
        {
            return Err(SpectralError::InvalidInterval);
        }
        Ok(Self { lower, upper })
    }

    fn formula(
        &self,
        variable: &Polynomial,
        negative: bool,
    ) -> Result<SmtFormula, PolynomialError> {
        let endpoint = |x: &BigRational| {
            let x = if negative { -x } else { x.clone() };
            Polynomial::from_expr(&Expr::from_normalized_rational(x.reduced()))
        };
        let lower = endpoint(&self.lower)?;
        let (lo, hi): (_, fn(&Polynomial, &Polynomial) -> SmtFormula) = if negative {
            (SmtFormula::le(variable, &lower), SmtFormula::ge)
        } else {
            (SmtFormula::ge(variable, &lower), SmtFormula::le)
        };
        Ok(match self.upper.as_ref() {
            Some(upper) => lo & hi(variable, &endpoint(upper)?),
            None => lo,
        })
    }
}

/// A scalar obstruction is exact and realizable by suitable singular values.
/// No claim about a specific matrix expression or numeric input is made.
#[derive(Debug)]
pub enum SpectralDecision {
    Verified,
    Counterexample(Vec<RealAlgebraic>),
    Unknown(SmtUnknown),
}

#[derive(Debug, Error)]
pub enum SpectralError {
    #[error("expected a nonempty singular-value interval contained in [0, +infinity)")]
    InvalidInterval,
    #[error("spectral polynomials may only use the designated spectral variables")]
    UnexpectedVariable,
    #[error("provide a nonempty list of distinct spectral variables")]
    DuplicateVariables,
    #[error("perturbation radius must be a nonnegative rational")]
    InvalidRadius,
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
}

/// Decides `lhs <= rhs` pointwise on the selected spectrum. For a common
/// functional calculus this is equivalent to Loewner order of the two polynomial
/// matrix functions. The result is exact for every shape realization, not a
/// finite-dimensional sample or an assumed diagonalization of two operators.
pub fn verify_spectral_bound(
    shape: &Shape,
    target: SpectralTarget,
    variable: &Symbol,
    lhs: &Expr,
    rhs: &Expr,
    singular_values: &SingularValueInterval,
    limits: SmtLimits,
) -> Result<SpectralDecision, SpectralError> {
    let variables = std::slice::from_ref(variable);
    let lhs = spectral_polynomial(lhs, variables)?;
    let rhs = spectral_polynomial(rhs, variables)?;
    let spectral_value = spectral_polynomial(&Expr::from(variable), variables)?;
    let mut domain = singular_values.formula(&spectral_value, false)?;
    if target == SpectralTarget::SymmetricDilation {
        domain = domain | singular_values.formula(&spectral_value, true)?;
        if shape.rows != shape.cols {
            // Distinct symbolic extents can realize unequal sizes, admitting
            // additional zero eigenvalues even if every singular value is positive.
            domain = domain | SmtFormula::eq(&spectral_value, &Polynomial::zero());
        }
    }
    Ok(decide(
        domain & SmtFormula::gt(&lhs, &rhs),
        variables,
        limits,
    ))
}

/// Decides the universal bound `tr(X^T Y) <= sum_i p(s_i(X), s_i(Y))`
/// for matrices of a common shape and with descending singular values in their
/// respective intervals. Von Neumann's trace inequality gives sufficiency of
/// `u v <= p(u, v)`. Necessity follows by taking aligned matrices with all
/// singular values equal to the respective scalar witnesses; the common shape
/// is arbitrary and has positive extents.
pub fn verify_von_neumann_bound(
    variables: &[Symbol; 2],
    bound: &Expr,
    intervals: &[SingularValueInterval; 2],
    limits: SmtLimits,
) -> Result<SpectralDecision, SpectralError> {
    let [u, v] = variables;
    if u == v {
        return Err(SpectralError::DuplicateVariables);
    }
    let (u, v) = (Expr::from(u), Expr::from(v));
    let domain = intervals[0].formula(&spectral_polynomial(&u, variables)?, false)?
        & intervals[1].formula(&spectral_polynomial(&v, variables)?, false)?;
    let product = spectral_polynomial(&(u * v), variables)?;
    let bound = spectral_polynomial(bound, variables)?;
    Ok(decide(
        domain & SmtFormula::gt(&product, &bound),
        variables,
        limits,
    ))
}

/// Matrix norm used to bound the ordered singular-value perturbation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PerturbationNorm {
    /// Weyl: the maximum absolute singular-value gap is at most the operator norm.
    Operator,
    /// Mirsky: the Euclidean norm of the gap vector is at most the Frobenius norm.
    Frobenius,
}

/// Decide a polynomial inequality in signed ordered singular-value gaps,
/// subject to a bound on the matrix perturbation norm. The scalar reduction
/// is exact: any gap vector in the Weyl box or Mirsky ball is realized by
/// aligned diagonal matrices. Choose a positive, strictly decreasing common
/// baseline with spacings larger than adjacent gap differences, then add
/// the gaps to one diagonal.
pub fn verify_singular_perturbation_bound(
    variables: &[Symbol],
    lhs: &Expr,
    rhs: &Expr,
    radius: &BigRational,
    norm: PerturbationNorm,
    limits: SmtLimits,
) -> Result<SpectralDecision, SpectralError> {
    if radius.denom().is_zero() || radius.is_negative() {
        return Err(SpectralError::InvalidRadius);
    }
    if variables.is_empty()
        || variables
            .iter()
            .enumerate()
            .any(|(i, v)| variables[..i].contains(v))
    {
        return Err(SpectralError::DuplicateVariables);
    }
    let lhs = spectral_polynomial(lhs, variables)?;
    let rhs = spectral_polynomial(rhs, variables)?;
    let constant = |r: BigRational| Polynomial::from_expr(&Expr::from_normalized_rational(r));
    let domain = match norm {
        PerturbationNorm::Operator => {
            let upper = constant(radius.reduced())?;
            let lower = constant(-radius.reduced())?;
            variables.iter().try_fold(SmtFormula::True, |domain, g| {
                let gap = Polynomial::from_expr(&Expr::from(g))?;
                Ok::<_, PolynomialError>(
                    domain & SmtFormula::ge(&gap, &lower) & SmtFormula::le(&gap, &upper),
                )
            })?
        }
        PerturbationNorm::Frobenius => {
            let squared = Expr::add(
                variables
                    .iter()
                    .map(|g| Expr::mul([Expr::from(g), Expr::from(g)])),
            );
            SmtFormula::le(
                &Polynomial::from_expr(&squared)?,
                &constant(radius * radius)?,
            )
        }
    };
    Ok(decide(
        domain & SmtFormula::gt(&lhs, &rhs),
        variables,
        limits,
    ))
}

fn spectral_polynomial(
    expression: &Expr,
    variables: &[Symbol],
) -> Result<Polynomial, SpectralError> {
    let polynomial = Polynomial::from_expr(expression)?;
    if polynomial
        .variables()
        .iter()
        .any(|variable| !variables.contains(variable))
    {
        return Err(SpectralError::UnexpectedVariable);
    }
    Ok(polynomial)
}

fn decide(obstruction: SmtFormula, variables: &[Symbol], limits: SmtLimits) -> SpectralDecision {
    match SmtSolver::new(limits).solve(&obstruction) {
        Ok(SmtResult::Unsat) => SpectralDecision::Verified,
        Ok(SmtResult::Sat(model)) => lift_model(&model, variables).map_or(
            SpectralDecision::Unknown(SmtUnknown::InvalidWitness),
            SpectralDecision::Counterexample,
        ),
        Ok(SmtResult::Unknown(reason)) | Err(reason) => SpectralDecision::Unknown(reason),
    }
}

fn lift_model(model: &Model, variables: &[Symbol]) -> Option<Vec<RealAlgebraic>> {
    variables
        .iter()
        .map(|symbol| model.real(symbol).cloned())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix_calc::Dimension;
    use num_traits::One;

    #[test]
    fn checks_singular_value_inequalities_and_preserves_a_counterexample() {
        let shape = Shape::square(Dimension::named("n"));
        let x = Expr::symbol("sigma");
        let sigma = x.as_symbol().unwrap();
        let square = &x * &x;
        let bounds =
            SingularValueInterval::new(BigRational::zero(), Some(BigRational::one())).unwrap();
        let verify = |a, b| {
            verify_spectral_bound(
                &shape,
                SpectralTarget::SingularValues,
                sigma,
                a,
                b,
                &bounds,
                SmtLimits::default(),
            )
            .unwrap()
        };
        assert!(matches!(verify(&square, &x), SpectralDecision::Verified));
        assert!(
            matches!(verify(&x, &square), SpectralDecision::Counterexample(values) if values.len() == 1)
        );
    }

    #[test]
    fn dilation_includes_negative_values_and_rectangular_nullspace() {
        let m = Dimension::named("m");
        let n = Dimension::named("n");
        let t = Expr::symbol("t");
        let bounds = SingularValueInterval::new(BigRational::from_integer(2.into()), None).unwrap();
        let a = Expr::integer(1);
        let t_squared = &t * &t;
        let verify = |shape, left, right| {
            verify_spectral_bound(
                &shape,
                SpectralTarget::SymmetricDilation,
                t.as_symbol().unwrap(),
                left,
                right,
                &bounds,
                SmtLimits::default(),
            )
            .unwrap()
        };
        assert!(matches!(
            verify(Shape::square(n.clone()), &a, &t_squared),
            SpectralDecision::Verified
        ));
        assert!(matches!(
            verify(Shape::square(n.clone()), &a, &t),
            SpectralDecision::Counterexample(_)
        ));
        assert!(matches!(
            verify(Shape::new(m, n), &a, &t_squared),
            SpectralDecision::Counterexample(_)
        ));
    }

    #[test]
    fn mirsky_ball_and_weyl_box_have_different_sharp_cad_bounds() {
        let variables = [Symbol::new("g1"), Symbol::new("g2")];
        let cross = Expr::mul([
            Expr::integer(2),
            Expr::from(&variables[0]),
            Expr::from(&variables[1]),
        ]);
        let verify = |norm| {
            verify_singular_perturbation_bound(
                &variables,
                &cross,
                &Expr::integer(1),
                &BigRational::one(),
                norm,
                SmtLimits::default(),
            )
            .unwrap()
        };
        assert!(matches!(
            verify(PerturbationNorm::Frobenius),
            SpectralDecision::Verified
        ));
        assert!(matches!(
            verify(PerturbationNorm::Operator),
            SpectralDecision::Counterexample(_)
        ));
    }

    #[test]
    fn verifies_von_neumann_bound_with_two_independent_spectral_variables() {
        let u = Symbol::new("u");
        let v = Symbol::new("v");
        let u_expr = Expr::from(&u);
        let v_expr = Expr::from(&v);
        let half = Expr::rational(1, 2).unwrap();
        let doubled = &u_expr * &u_expr + &v_expr * &v_expr;
        let average = doubled * half;
        let bounds =
            SingularValueInterval::new(BigRational::zero(), Some(BigRational::one())).unwrap();
        assert!(matches!(
            verify_von_neumann_bound(
                &[u, v],
                &average,
                &[bounds.clone(), bounds],
                SmtLimits::default()
            )
            .unwrap(),
            SpectralDecision::Verified,
        ));
    }
}
