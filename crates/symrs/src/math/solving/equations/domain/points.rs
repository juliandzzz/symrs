//! Distinct points of finite rational ideals in characteristic zero.

use num_traits::One;
use symrs_algebra::{
    AlgebraicExtension, ExtPoly, ExtensionError, FactorizationError, FactorizationOutcome, Qqbar,
    UniPolynomial, factor_over_extension, factor_univariate_polynomial,
    rational::univariate_prs::{IntUniPoly, primitive_gcd},
};
use symrs_core::check_cancelled;

use crate::math::solving::{
    real_algebraic::{RealAlgebraicError, real_roots},
    real_rur::{RurError, RurOptions, distinct_rur_certificate, solve_rur_with},
};
use crate::{Expr, Polynomial, Symbol};

use super::{SolutionBranch, SolutionValue, SolveDomain, SolveError, SolveResult};

pub(super) fn solve(
    system: &[Polynomial],
    variables: &[Symbol],
    domain: &SolveDomain,
    generator: Option<&Symbol>,
) -> SolveResult<Vec<SolutionBranch>> {
    check_cancelled()?;
    if variables.is_empty() {
        return Ok(if system.iter().all(Polynomial::is_zero) {
            vec![SolutionBranch::point(Vec::new())]
        } else {
            Vec::new()
        });
    }
    if matches!(domain, SolveDomain::Reals) {
        return real_points(system, variables);
    }

    // The separator is rational-linear, so a point lies in a given field
    // iff its parameter does. Integrality still needs every coordinate.
    let (eliminant, coordinates) = if let [variable] = variables {
        (
            common_polynomial(system, variable)?,
            vec![UniPolynomial::monomial(1, One::one())],
        )
    } else {
        let Some(certificate) = distinct_rur_certificate(system, variables).map_err(rur_error)?
        else {
            return Ok(Vec::new());
        };
        let dense = |p: &Polynomial| univariate(p, certificate.parameter());
        let eliminant = dense(certificate.eliminant())?;
        let coordinates = certificate
            .coordinate_polynomials()
            .iter()
            .map(dense)
            .collect::<SolveResult<_>>()?;
        (eliminant, coordinates)
    };
    if matches!(domain, SolveDomain::Complexes) {
        return complex_points(&eliminant, &coordinates, variables).map_err(extension_error);
    }
    let factors = rational_factors(&eliminant, &variables[0])?;
    match domain {
        SolveDomain::Integers | SolveDomain::Rationals => rational_points(
            &factors,
            &coordinates,
            variables,
            matches!(domain, SolveDomain::Integers),
        ),
        SolveDomain::AlgebraicExtension(field) => {
            extension_points(&factors, &coordinates, variables, field, generator)
                .map_err(extension_error)
        }
        _ => Err(SolveError::Unsupported(
            "expected a characteristic-zero field or the integers",
        )),
    }
}

// A univariate ideal is principal. Avoid constructing a dense quotient
// multiplication table (including nilpotents) merely to recover its generator.
fn common_polynomial(system: &[Polynomial], variable: &Symbol) -> SolveResult<UniPolynomial> {
    let mut gcd = IntUniPoly::default();
    for p in system.iter().filter(|p| !p.is_zero()) {
        check_cancelled()?;
        let next = IntUniPoly::try_from_uni_polynomial(&univariate(p, variable)?)?;
        gcd = if gcd.is_zero() {
            next
        } else {
            primitive_gcd(&gcd, &next)?
        };
        if gcd.degree() == Some(0) {
            break;
        }
    }
    if gcd.is_zero() {
        return Err(SolveError::invalid(
            "the zero ideal in one variable is not finite",
        ));
    }
    Ok(gcd.to_uni_polynomial())
}

fn univariate(polynomial: &Polynomial, variable: &Symbol) -> SolveResult<UniPolynomial> {
    UniPolynomial::from_polynomial(polynomial, variable, usize::MAX).map_err(SolveError::invalid)
}

fn real_points(system: &[Polynomial], variables: &[Symbol]) -> SolveResult<Vec<SolutionBranch>> {
    if let [variable] = variables {
        let p = common_polynomial(system, variable)?.to_polynomial(variable);
        let roots = real_roots(&p).map_err(|error| rur_error(error.into()))?;
        return Ok(roots
            .into_iter()
            .map(|root| SolutionBranch::point(vec![(variable.clone(), SolutionValue::Real(root))]))
            .collect());
    }
    let points = solve_rur_with(system, variables, RurOptions::reduced()).map_err(rur_error)?;
    points
        .solutions()
        .iter()
        .map(|row| {
            check_cancelled()?;
            let assignments = variables
                .iter()
                .cloned()
                .zip(row.iter().cloned().map(SolutionValue::Real))
                .collect();
            Ok(SolutionBranch::point(assignments))
        })
        .collect()
}

fn complex_points(
    eliminant: &UniPolynomial,
    coordinates: &[UniPolynomial],
    variables: &[Symbol],
) -> Result<Vec<SolutionBranch>, ExtensionError> {
    let roots = Qqbar::roots(eliminant)?;
    let mut rows = vec![Vec::new(); roots.len()];
    for (variable, coordinate) in variables.iter().zip(coordinates) {
        let values = Qqbar::evaluate_univariate_many(coordinate, &roots)?;
        for (row, value) in rows.iter_mut().zip(values) {
            row.push((variable.clone(), SolutionValue::Complex(value)));
        }
    }
    Ok(rows.into_iter().map(SolutionBranch::point).collect())
}

fn rational_factors(
    eliminant: &UniPolynomial,
    variable: &Symbol,
) -> SolveResult<Vec<UniPolynomial>> {
    let factorization =
        factor_univariate_polynomial(&eliminant.to_polynomial(variable)).map_err(|error| {
            match error {
                FactorizationError::Cancelled(e) => SolveError::Cancelled(e),
                _ => SolveError::invalid(error),
            }
        })?;
    match factorization {
        FactorizationOutcome::Complete(result) => result
            .factors()
            .iter()
            .map(|factor| univariate(factor.polynomial(), variable))
            .collect(),
        FactorizationOutcome::ResourceExhausted(bound) => Err(SolveError::limit(bound.resource)),
        _ => Err(SolveError::invalid(
            "expected a nonzero univariate eliminant",
        )),
    }
}

fn rational_points(
    factors: &[UniPolynomial],
    coordinates: &[UniPolynomial],
    variables: &[Symbol],
    integers: bool,
) -> SolveResult<Vec<SolutionBranch>> {
    let mut points = Vec::new();
    for linear in factors.iter().filter(|f| f.degree() == Some(1)) {
        let root = -linear.coefficient(0); // factors are monic
        let mut row = Vec::with_capacity(variables.len());
        for (variable, coordinate) in variables.iter().zip(coordinates) {
            check_cancelled()?;
            let value = coordinate.evaluate(&root);
            if integers && !value.is_integer() {
                break;
            }
            row.push((
                variable.clone(),
                SolutionValue::Expression(Expr::from_normalized_rational(value)),
            ));
        }
        if row.len() == variables.len() {
            points.push(SolutionBranch::point(row));
        }
    }
    Ok(points)
}

fn extension_points(
    factors: &[UniPolynomial],
    coordinates: &[UniPolynomial],
    variables: &[Symbol],
    field: &AlgebraicExtension,
    generator: Option<&Symbol>,
) -> Result<Vec<SolutionBranch>, ExtensionError> {
    let embed =
        |p: &UniPolynomial| ExtPoly::from_rationals(field, p.coefficients().iter().cloned());
    let mut outputs = Vec::new();
    let mut constraint = None;
    for (variable, coordinate) in variables.iter().zip(coordinates) {
        check_cancelled()?;
        if Some(variable) == generator {
            constraint = Some(embed(coordinate).sub(&ExtPoly::constant(field.generator()))?);
        } else {
            outputs.push((variable, embed(coordinate)));
        }
    }
    let mut points = Vec::new();
    for f in factors {
        check_cancelled()?;
        // Q(t) must be a subfield. A lifted generator also forces the
        // reverse inclusion, and its coordinate fixes a single embedding.
        let degree = f
            .degree()
            .expect("an irreducible factor has positive degree");
        if !field.degree().is_multiple_of(degree)
            || (constraint.is_some() && degree != field.degree())
        {
            continue;
        }
        let mut polynomial = embed(f);
        if let Some(restriction) = &constraint {
            polynomial = polynomial.gcd(restriction)?;
        }
        let factorization = factor_over_extension(&polynomial)?;
        for (linear, _) in factorization
            .factors()
            .iter()
            .filter(|(p, _)| p.degree() == Some(1))
        {
            let root = linear.coefficient(0).neg();
            let mut row = Vec::with_capacity(outputs.len());
            for &(variable, ref coordinate) in &outputs {
                row.push((
                    variable.clone(),
                    SolutionValue::Algebraic(coordinate.evaluate(&root)?),
                ));
            }
            points.push(SolutionBranch::point(row));
        }
    }
    Ok(points)
}

fn extension_error(error: ExtensionError) -> SolveError {
    match error {
        ExtensionError::Cancelled(e) => SolveError::Cancelled(e),
        ExtensionError::ResourceLimit => SolveError::limit(error),
        _ => SolveError::invalid(error),
    }
}

fn rur_error(error: RurError) -> SolveError {
    match error {
        RurError::Cancelled(e) | RurError::RealAlgebraic(RealAlgebraicError::Cancelled(e)) => {
            SolveError::Cancelled(e)
        }
        RurError::ResourceLimit { .. }
        | RurError::RealAlgebraic(RealAlgebraicError::ResourceLimit { .. }) => {
            SolveError::limit(error)
        }
        _ => match symrs_core::check_cancelled_now() {
            Err(e) => SolveError::Cancelled(e),
            Ok(()) => SolveError::invalid(error),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::solving::solve_polynomial_system;
    use num_rational::BigRational;

    fn polynomials<const N: usize>(expressions: [&str; N]) -> [Polynomial; N] {
        expressions.map(|s| Polynomial::from_expr(&crate::parse_expr(s).unwrap()).unwrap())
    }

    fn number(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }

    fn extension(n: i64) -> AlgebraicExtension {
        AlgebraicExtension::new([-n, 0, 1].map(number), Expr::symbol("alpha")).unwrap()
    }

    fn complex(value: &SolutionValue) -> &Qqbar {
        let SolutionValue::Complex(z) = value else {
            panic!("expected a complex coordinate")
        };
        z
    }

    #[test]
    fn rational_parameter_filter_agrees_with_lex_fibers_and_checks_every_integer_coordinate() {
        let system = polynomials(["(x-1)*(x+2)*(3*x-1)*(x^2-2)*(x^2+1)", "2*y-x^2", "z-x*y"]);
        let vars = ["z", "x", "y"].map(Symbol::new);
        let fibers = solve_polynomial_system(&system, &vars).unwrap();
        assert_eq!(fibers.solutions().len(), 3);
        for (domain, count) in [(SolveDomain::Rationals, 3), (SolveDomain::Integers, 1)] {
            let rows = solve(&system, &vars, &domain, None).unwrap();
            let mut observed = Vec::new();
            for row in rows {
                assert!(row.assignments.iter().map(|(s, _)| s).eq(&vars));
                let values = row
                    .assignments
                    .iter()
                    .map(|(_, v)| {
                        let SolutionValue::Expression(q) = v else {
                            panic!("expected a rational")
                        };
                        q.as_rational().unwrap().clone()
                    })
                    .collect::<Vec<_>>();
                assert!(fibers.solutions().contains(&values));
                assert!(!observed.contains(&values));
                observed.push(values);
            }
            assert_eq!(observed.len(), count);
            if matches!(domain, SolveDomain::Integers) {
                assert_eq!(observed[0], [-4, -2, 2].map(number));
            }
        }
    }

    #[test]
    fn nonlinear_tower_matches_a_degree_twelve_eliminant_and_preserves_conjugate_pairings() {
        let system = polynomials(["y-x^3", "z-y^2", "z^2-2"]);
        let vars = ["z", "y", "x"].map(Symbol::new);
        let [eliminant] = polynomials(["x^12-2"]);
        let sturm = real_roots(&eliminant).unwrap();
        let reals = solve(&system, &vars, &SolveDomain::Reals, None).unwrap();
        assert_eq!(reals.len(), sturm.len());
        assert_eq!(reals.len(), 2);
        for expected in sturm {
            assert!(reals.iter().any(|row| matches!(&row.assignments[2].1, SolutionValue::Real(x) if x.equals(&expected).unwrap())));
        }
        let rows = solve(&system, &vars, &SolveDomain::Complexes, None).unwrap();
        assert_eq!(rows.len(), 12);
        for (index, row) in rows.iter().enumerate() {
            assert!(row.assignments.iter().map(|(s, _)| s).eq(&vars));
            let [z, y, x] = [0, 1, 2].map(|i| complex(&row.assignments[i].1));
            assert!(
                rows[..index]
                    .iter()
                    .all(|other| complex(&other.assignments[2].1) != x)
            );
            assert_eq!(&x.pow(3).unwrap(), y);
            assert_eq!(&y.pow(2).unwrap(), z);
            assert_eq!(z.pow(2).unwrap().as_rational(), Some(number(2)));
        }
        assert!(
            solve(&system, &vars, &SolveDomain::Rationals, None)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_nonreduced_grid_has_four_distinct_complex_points_and_no_real_points() {
        let system = polynomials(["(x^2-1)^2", "y^2+1", "z-x*y"]);
        let vars = ["x", "y", "z"].map(Symbol::new);
        let rows = solve(&system, &vars, &SolveDomain::Complexes, None).unwrap();
        assert_eq!(rows.len(), 4);
        for x in [-1, 1].map(number).map(Qqbar::from_rational) {
            for y in [Qqbar::i(), Qqbar::i().conjugate()] {
                let z = x.mul(&y).unwrap();
                assert!(rows.iter().any(|row| {
                    row.assignments
                        .iter()
                        .map(|(_, v)| complex(v))
                        .eq([&x, &y, &z])
                }));
            }
        }
        assert!(
            solve(&system, &vars, &SolveDomain::Reals, None)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn common_high_degree_factors_ignore_multiplicity_and_extraneous_roots_in_all_domains() {
        let system = polynomials(["(x^24-1)^3*(x+3)", "(x^24-1)^2*(2*x-1)"]);
        let x = [Symbol::new("x")];
        for (domain, count) in [
            (SolveDomain::Integers, 2),
            (SolveDomain::Rationals, 2),
            (SolveDomain::Reals, 2),
            (SolveDomain::AlgebraicExtension(extension(-1)), 4),
            (SolveDomain::Complexes, 24),
        ] {
            let rows = solve(&system, &x, &domain, None).unwrap();
            assert_eq!(rows.len(), count, "{domain:?}");
            if matches!(domain, SolveDomain::Complexes) {
                for (i, row) in rows.iter().enumerate() {
                    let z = complex(&row.assignments[0].1);
                    assert_eq!(z.pow(24).unwrap().as_rational(), Some(number(1)));
                    assert!(rows[..i].iter().all(|r| complex(&r.assignments[0].1) != z));
                }
            }
        }
    }

    #[test]
    fn lifted_generator_selects_the_distinguished_embedding_before_projection() {
        let field = extension(2);
        let a = field.generator();
        let system = polynomials(["a^2-2", "(x-a)*(x+1)", "y-x^2-a"]);
        let vars = ["x", "y", "a"].map(Symbol::new);
        let domain = SolveDomain::AlgebraicExtension(field.clone());
        let rows = solve(&system, &vars, &domain, Some(&vars[2])).unwrap();
        assert_eq!(rows.len(), 2);
        for x in [a.clone(), field.one().neg()] {
            let y = x.pow(2).unwrap().add(&a).unwrap();
            assert!(rows.iter().any(|row| matches!(row.assignments.as_slice(),
                [(sx, SolutionValue::Algebraic(u)), (sy, SolutionValue::Algebraic(v))]
                if sx == &vars[0] && sy == &vars[1] && u == &x && v == &y
            )));
        }
        let incompatible = polynomials(["x^2-3", "a^2-2"]);
        let vars = ["x", "a"].map(Symbol::new);
        assert!(
            solve(&incompatible, &vars, &domain, Some(&vars[1]))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn contradictions_and_interruptions_are_distinct() {
        let x = [Symbol::new("x")];
        let system = polynomials(["x^3-1", "x^3+1"]);
        assert!(
            solve(&system, &x, &SolveDomain::Complexes, None)
                .unwrap()
                .is_empty()
        );
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || {
            solve(&system, &x, &SolveDomain::Complexes, None)
        });
        assert!(matches!(result, Err(SolveError::Cancelled(_))));
    }
}
