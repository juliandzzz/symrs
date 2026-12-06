//! Kovacic’s algorithm for second-order linear homogeneous equations over Q(x).
//!
//! Local ansätze are those of J. J. Kovacic, *An algorithm for solving
//! second order linear homogeneous differential equations* (1986). The finite
//! case uses indicial exponents of the indicated symmetric powers and exact
//! differential divisibility instead of explicitly extracting algebraic branches.
//!
//! Solutions are local over the complex numbers: a Riccati root selects a
//! branch on an ordinary simply connected region. The output retains the
//! original coefficient domain conditions rather than extending it by cancellation.

mod local;
mod number_field;
mod rational;
mod search;
mod symmetric;

use num_rational::BigRational;
use symrs_algebra::extension::{AlgebraicExtension, ExtensionError, merge_extensions};
use symrs_algebra::rational::rational_function::{RationalFunction, RationalFunctionError};
use symrs_core::{DomainCondition, Expr, Symbol};
use thiserror::Error;

use local::Singularities;
use number_field::generator_expression;
use rational::Rat;
use symmetric::certifies;

/// First Kovacic case admitting a solution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KovacicCase {
    /// An algebraic-constant rational function solves the Riccati equation.
    RationalRiccati,
    /// A quadratic algebraic function solves the Riccati equation.
    QuadraticRiccati,
    /// A primitive finite group admits a Riccati polynomial of degree 4, 6, or 12.
    FiniteGroup { symmetric_power: usize },
}

/// Exact classification, provided the computation did not return an error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KovacicOutcome {
    /// A certified Liouvillian solution by quadrature.
    Liouvillian(Box<KovacicSolution>),
    /// All three Liouvillian cases were excluded by exhaustive exact search.
    NonLiouvillian,
}

/// An input error or a computation that did not establish a classification.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum KovacicError {
    #[error("coefficients must be rational functions in the independent variable only")]
    NotUnivariate,
    #[error("a polynomial degree exceeds the representable range")]
    DegreeOverflow,
    #[error("bounds of the exact rational factorizer were exceeded")]
    FactorizationLimit,
    #[error("a Kovacic witness failed its exact Riccati certificate")]
    CertificationFailed,
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    Extension(#[from] ExtensionError),
}

/// Represents `y = exp(∫(w + g) dx)`, where `w` is any local branch of a
/// root of the reduced Riccati polynomial and `g = -a/2`. The second
/// independent solution follows by reduction of order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KovacicSolution {
    case: KovacicCase,
    variable: Symbol,
    a: Rat,
    b: Rat,
    polynomial: Vec<Rat>,
    field: AlgebraicExtension,
    generator: Expr,
    conditions: Vec<DomainCondition>,
}

impl KovacicSolution {
    pub fn case(&self) -> KovacicCase {
        self.case
    }

    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    /// Monic square-free polynomial coefficients in ascending powers of `w`.
    pub fn riccati_polynomial(&self) -> Vec<Expr> {
        let x = Expr::symbol(self.variable.name());
        self.polynomial
            .iter()
            .map(|coefficient| coefficient.to_expr(&x, &self.generator))
            .collect()
    }

    /// The logarithmic derivative of the gauge factor, `g = -a/2`.
    pub fn gauge_logarithmic_derivative(&self) -> Expr {
        Expr::mul([
            Expr::from_normalized_rational(ratio(-1, 2)),
            self.a
                .to_expr(&Expr::symbol(self.variable.name()), &self.generator),
        ])
    }

    /// Domain conditions on the input coefficients prior to algebraic normalization.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.conditions
    }

    /// Rechecks the original normalized ODE exactly for every represented root.
    pub fn verify(&self) -> Result<bool, KovacicError> {
        certifies(&self.field, &self.polynomial, &self.a, &self.b)
    }
}

/// Solves `y″ + a y′ + b y = 0`, for `a,b ∈ Q(x)`.
///
/// Searches rational Riccati, degree-two, and finite-group symmetric powers
/// in that order. Resource or arithmetic failure is an error, never a proof
/// of non-Liouvillian behavior.
pub fn solve_kovacic(a: &Expr, b: &Expr, x: &Symbol) -> Result<KovacicOutcome, KovacicError> {
    let conditions = Expr::add([a.clone(), b.clone()])
        .domain_conditions()
        .to_vec();
    let base_a = RationalFunction::from_expr_algebraic(a)?;
    let base_b = RationalFunction::from_expr_algebraic(b)?;
    let (rational, _) = merge_extensions(&[])?;
    let r = potential(
        &rational,
        &Rat::from_base(&base_a, x, &rational)?,
        &Rat::from_base(&base_b, x, &rational)?,
    )?;
    let sites = Singularities::new(&rational, r)?;
    let Some(witness) = search::solve(&sites)? else {
        return Ok(KovacicOutcome::NonLiouvillian);
    };
    let solution = KovacicSolution {
        case: witness.case,
        variable: x.clone(),
        a: Rat::from_base(&base_a, x, &witness.field)?,
        b: Rat::from_base(&base_b, x, &witness.field)?,
        generator: generator_expression(&witness.field)?,
        polynomial: witness.polynomial,
        field: witness.field,
        conditions,
    };
    if !solution.verify()? {
        return Err(KovacicError::CertificationFailed);
    }
    Ok(KovacicOutcome::Liouvillian(Box::new(solution)))
}

pub(super) fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn potential(field: &AlgebraicExtension, a: &Rat, b: &Rat) -> Result<Rat, ExtensionError> {
    let half = a.scale(&field.from_rational(ratio(1, 2)))?;
    half.derivative()?.add(&half.mul(&half)?)?.sub(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn case_one_solves_polynomial_and_irregular_principal_part() {
        let x = Expr::symbol("x");
        let harmonic = Expr::add([pow(&x, 2), Expr::integer(-3)]);
        let result = solve_reduced(harmonic, KovacicCase::RationalRiccati, 1);
        let w = Expr::add([x.clone(), Expr::mul([Expr::integer(-1), pow(&x, -1)])]);
        let coefficients = result.riccati_polynomial();
        assert_eq!(
            RationalFunction::from_expr_algebraic(&coefficients[0]).unwrap(),
            RationalFunction::from_expr_algebraic(&w).unwrap(),
        );

        let w = Expr::add([
            pow(&x, -2),
            Expr::mul([Expr::integer(3), pow(&x, -1)]),
            x.clone(),
        ]);
        let derivative = Expr::add([
            Expr::mul([Expr::integer(-2), pow(&x, -3)]),
            Expr::mul([Expr::integer(-3), pow(&x, -2)]),
            Expr::integer(1),
        ]);
        solve_reduced(
            Expr::add([derivative, pow(&w, 2)]),
            KovacicCase::RationalRiccati,
            1,
        );
    }

    #[test]
    fn case_one_certifies_gauge_and_algebraic_constants() {
        let x = Symbol::new("x");
        let solution = solve_kovacic(&Expr::integer(2), &Expr::integer(-1), &x).unwrap();
        let KovacicOutcome::Liouvillian(solution) = solution else {
            panic!("expected a witness")
        };
        assert_eq!(solution.case(), KovacicCase::RationalRiccati);
        assert_eq!(solution.gauge_logarithmic_derivative(), Expr::integer(-1));
        assert!(solution.verify().unwrap());

        let x = Expr::symbol("x");
        let r = Expr::mul([
            Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-2), x.clone()])]),
            pow(&Expr::add([pow(&x, 2), Expr::integer(1)]), -2),
        ]);
        solve_reduced(r, KovacicCase::RationalRiccati, 1);
    }

    #[test]
    fn case_two_certifies_both_branches_at_an_odd_pole() {
        let x = Expr::symbol("x");
        for exponent in [-1, -3] {
            let r = Expr::add([pow(&x, exponent), Expr::mul([q(-3, 16), pow(&x, -2)])]);
            solve_reduced(r, KovacicCase::QuadraticRiccati, 2);
        }
    }

    #[test]
    fn case_three_certifies_tetrahedral_octahedral_and_icosahedral_cases() {
        let x = Expr::symbol("x");
        let xm1 = Expr::add([x.clone(), Expr::integer(-1)]);
        // The three local exponent differences are 1/2, 1/3, and 1/k.
        for (k, n) in [(3, 4), (4, 6), (5, 12)] {
            let crossing =
                (ratio(1, k * k) + ratio(1, 1) - ratio(1, 4) - ratio(1, 9)) / ratio(4, 1);
            let r = Expr::add([
                Expr::mul([q(-3, 16), pow(&x, -2)]),
                Expr::mul([q(-2, 9), pow(&xm1, -2)]),
                Expr::mul([
                    Expr::from_normalized_rational(crossing),
                    pow(&x, -1),
                    pow(&xm1, -1),
                ]),
            ]);
            solve_reduced(r, KovacicCase::FiniteGroup { symmetric_power: n }, n);
        }
    }

    #[test]
    fn exhausts_all_cases_for_airy_and_bessel_of_order_one_third() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        assert_eq!(
            solve_kovacic(
                &Expr::integer(0),
                &Expr::mul([Expr::integer(-1), x.clone()]),
                &variable
            )
            .unwrap(),
            KovacicOutcome::NonLiouvillian
        );
        let a = pow(&x, -1);
        let b = Expr::add([Expr::integer(1), Expr::mul([q(-1, 9), pow(&x, -2)])]);
        assert_eq!(
            solve_kovacic(&a, &b, &variable).unwrap(),
            KovacicOutcome::NonLiouvillian
        );
    }

    #[test]
    fn failed_input_is_not_a_nonliouvillian_proof() {
        let variable = Symbol::new("x");
        assert_eq!(
            solve_kovacic(&Expr::integer(0), &Expr::symbol("parameter"), &variable),
            Err(KovacicError::NotUnivariate)
        );
    }

    fn solve_reduced(r: Expr, case: KovacicCase, degree: usize) -> KovacicSolution {
        let b = Expr::mul([Expr::integer(-1), r]);
        let result = solve_kovacic(&Expr::integer(0), &b, &Symbol::new("x")).unwrap();
        let KovacicOutcome::Liouvillian(solution) = result else {
            panic!("expected {case:?}")
        };
        assert_eq!(solution.case(), case);
        assert_eq!(solution.riccati_polynomial().len(), degree + 1);
        assert!(solution.verify().unwrap());
        *solution
    }

    fn pow(x: &Expr, n: i64) -> Expr {
        Expr::pow(x.clone(), n).unwrap()
    }

    fn q(n: i64, d: i64) -> Expr {
        Expr::from_normalized_rational(ratio(n, d))
    }
}
