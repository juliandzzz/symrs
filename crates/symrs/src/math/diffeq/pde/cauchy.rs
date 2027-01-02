//! Exact time-zero problems for the constant-coefficient heat and wave equations.

#![allow(clippy::mutable_key_type)] // Expr substitution keys have only a derived hash cache.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::Signed;

use crate::{Expr, ExprView, Polynomial, Symbol, differentiate, substitute};

use super::analysis::{PdeAnalysisError, elementary_normal_form, neg, normal_form, zero};
use super::separation::{SeparablePde, exponential, validate_coordinates, validate_parameter};
use super::transport::PdeSolution;

/// Evolves a finite sum of sine and cosine modes with affine phases in space.
/// When two boundary points are supplied, verifies homogeneous Dirichlet traces.
pub fn solve_heat_initial_value(
    coordinates: [Symbol; 2],
    diffusivity: Expr,
    profile: &Expr,
    zero_boundaries: Option<[&Expr; 2]>,
) -> Result<PdeSolution, PdeAnalysisError> {
    validate_initial_data(&coordinates, &[profile])?;
    validate_parameter(&diffusivity, &coordinates)?;
    let [x, t] = &coordinates;
    let t_expr = Expr::symbol(t.name());
    let expanded = normal_form(profile.clone())?;
    let modes = match expanded.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(&expanded),
    };
    let evolved = modes
        .iter()
        .map(|mode| {
            let frequency = mode_frequency(mode, &coordinates)?;
            Ok(Expr::mul([
                mode.clone(),
                exponential(neg(Expr::mul([
                    diffusivity.clone(),
                    Expr::pow(frequency, 2)?,
                    t_expr.clone(),
                ]))),
            ]))
        })
        .collect::<Result<Vec<_>, PdeAnalysisError>>()?;
    // Splitting the sum into modes bypasses conditions on the sum itself.
    let candidate = Expr::add(evolved).with_conditions(
        profile
            .domain_conditions()
            .iter()
            .chain(expanded.domain_conditions())
            .cloned(),
    );
    if let Some(points) = zero_boundaries {
        symrs_core::check_cancelled()?;
        for point in points {
            validate_parameter(point, &coordinates)?;
            certify_zero(
                at(&candidate, x, point.clone())?,
                "homogeneous Dirichlet trace",
            )?;
        }
    }
    certify_initial_value(
        &coordinates,
        SeparablePde::Heat { diffusivity },
        candidate,
        profile,
        None,
    )
}

/// Evolves the wave Cauchy problem by d'Alembert's formula. The squared speed
/// must be positive rational and the initial velocity an exact polynomial.
pub fn solve_wave_initial_value(
    coordinates: [Symbol; 2],
    squared_speed: Expr,
    displacement: &Expr,
    velocity: &Expr,
) -> Result<PdeSolution, PdeAnalysisError> {
    validate_initial_data(&coordinates, &[displacement, velocity])?;
    symrs_core::check_cancelled()?;
    let rational = squared_speed
        .as_rational()
        .filter(|value| value.is_positive())
        .filter(|_| squared_speed.domain_conditions().is_empty())
        .ok_or(PdeAnalysisError::Unsupported(
            "wave speed squared must be positive rational",
        ))?;
    let speed = Expr::pow_rational(
        Expr::from_normalized_rational(rational.clone()),
        BigRational::new(1.into(), 2.into()),
    )?;
    let [x, t] = &coordinates;
    let primitive = polynomial_primitive(velocity, x)?;
    let shift = Expr::mul([speed.clone(), Expr::symbol(t.name())]);
    let [left, right] =
        [neg(shift.clone()), shift].map(|shift| Expr::add([Expr::symbol(x.name()), shift]));
    let mean = Expr::mul([
        Expr::rational(1, 2)?,
        Expr::add([
            at(displacement, x, left.clone())?,
            at(displacement, x, right.clone())?,
        ]),
    ]);
    let integral = Expr::mul([
        Expr::pow(Expr::mul([Expr::integer(2), speed.clone()]), -1)?,
        Expr::add([at(&primitive, x, right)?, neg(at(&primitive, x, left)?)]),
    ]);
    let candidate = normal_form(Expr::add([mean, integral]))?;
    certify_initial_value(
        &coordinates,
        SeparablePde::Wave { speed },
        candidate,
        displacement,
        Some(velocity),
    )
}

fn validate_initial_data(
    coordinates: &[Symbol; 2],
    profiles: &[&Expr],
) -> Result<(), PdeAnalysisError> {
    validate_coordinates(coordinates)?;
    symrs_core::check_cancelled()?;
    if profiles
        .iter()
        .any(|profile| profile.contains_symbol(&coordinates[1]))
    {
        return Err(PdeAnalysisError::Unsupported(
            "initial profiles cannot depend on time",
        ));
    }
    Ok(())
}

fn mode_frequency(term: &Expr, coordinates: &[Symbol; 2]) -> Result<Expr, PdeAnalysisError> {
    let x = &coordinates[0];
    let factors = match term.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(term),
    };
    let mut frequency = None;
    for factor in factors.iter().filter(|factor| factor.contains_symbol(x)) {
        let ExprView::Function {
            function,
            args: [phase],
        } = factor.view()
        else {
            return Err(PdeAnalysisError::Unsupported(
                "heat data must be a finite sum of trigonometric modes",
            ));
        };
        if !matches!(function.name(), "sin" | "cos") || frequency.is_some() {
            return Err(PdeAnalysisError::Unsupported(
                "heat data must be a finite sum of trigonometric modes",
            ));
        }
        let rate = normal_form(differentiate(phase, x)?)?;
        validate_parameter(&rate, coordinates)?;
        frequency = Some(rate);
    }
    Ok(frequency.unwrap_or_else(|| Expr::integer(0)))
}

fn polynomial_primitive(velocity: &Expr, variable: &Symbol) -> Result<Expr, PdeAnalysisError> {
    let expanded = normal_form(velocity.clone())?;
    let polynomial = Polynomial::from_expr(&expanded)?;
    let index = polynomial
        .variables()
        .iter()
        .position(|symbol| symbol == variable);
    let mut terms = Vec::new();
    for (powers, coefficient) in polynomial.terms() {
        let order = index.map_or(1, |i| powers[i] + 1);
        let mut factors = vec![
            Expr::from_normalized_rational(coefficient / BigRational::from_integer(order.into())),
            Expr::pow(Expr::symbol(variable.name()), order)?,
        ];
        for (i, (symbol, power)) in polynomial.variables().iter().zip(powers.iter()).enumerate() {
            if Some(i) != index && *power != 0 {
                factors.push(Expr::pow(Expr::symbol(symbol.name()), *power)?);
            }
        }
        terms.push(Expr::mul(factors));
    }
    let primitive = Expr::add(terms);
    symrs_core::check_cancelled()?;
    Ok(primitive)
}

fn certify_initial_value(
    coordinates: &[Symbol; 2],
    equation: SeparablePde,
    candidate: Expr,
    profile: &Expr,
    velocity: Option<&Expr>,
) -> Result<PdeSolution, PdeAnalysisError> {
    let t = &coordinates[1];
    let displacement_error =
        Expr::add([at(&candidate, t, Expr::integer(0))?, neg(profile.clone())]);
    certify_zero(displacement_error, "initial profile")?;
    if let Some(velocity) = velocity {
        let at_zero = at(&differentiate(&candidate, t)?, t, Expr::integer(0))?;
        certify_zero(
            Expr::add([at_zero, neg(velocity.clone())]),
            "initial velocity",
        )?;
    }
    let residual = equation.residual(coordinates, &candidate)?;
    if !zero(&residual) {
        return Err(PdeAnalysisError::VerificationFailed("PDE residual"));
    }
    Ok(PdeSolution::verified_initial_value(
        candidate,
        residual,
        profile.clone(),
        velocity.cloned(),
    ))
}

fn certify_zero(expression: Expr, label: &'static str) -> Result<(), PdeAnalysisError> {
    if !zero(&elementary_normal_form(expression)?) {
        return Err(PdeAnalysisError::VerificationFailed(label));
    }
    Ok(())
}

fn at(expression: &Expr, variable: &Symbol, point: Expr) -> Result<Expr, PdeAnalysisError> {
    Ok(substitute(
        expression,
        &HashMap::from([(Expr::symbol(variable.name()), point)]),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DomainCondition;

    #[test]
    fn heat_mode_sum_retains_cancelled_parameter_and_term_guards() {
        let [a, b, x] = ["a", "b", "x"].map(Expr::symbol);
        let ratio = Expr::mul([a.clone(), Expr::pow(a.clone(), -1).unwrap()]);
        let sine = Expr::apply("sin", [x.clone()]);
        let cosine = Expr::apply("cos", [x]);
        let guard = DomainCondition::NonZero(b);
        for term in [sine.clone(), sine.with_domain_condition(guard)] {
            let profile = Expr::mul([ratio.clone(), Expr::add([term, cosine.clone()])]);
            assert!(
                profile
                    .domain_conditions()
                    .contains(&DomainCondition::NonZero(a.clone()))
            );
            let solution = solve_heat_initial_value(
                ["x", "t"].map(Symbol::new),
                Expr::integer(1),
                &profile,
                None,
            )
            .unwrap();
            assert_eq!(solution.domain_conditions(), profile.domain_conditions());
            assert_eq!(
                solution.expression().domain_conditions(),
                profile.domain_conditions()
            );
            assert!(zero(solution.verification_residual()));
        }
    }
}
