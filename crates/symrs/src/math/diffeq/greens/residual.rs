use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

use super::{GreenError, GreenLimits, at, difference, normalized, quotient, sym};
use crate::math::{
    BesselError, bessel_j, bessel_j_recurrence_rhs, bessel_y, bessel_y_recurrence_rhs,
};
use crate::{Expr, ExprView, Symbol, differentiate, free_symbols, substitute};

pub(super) fn reduce_classical_residual(
    value: &Expr,
    radius: &Symbol,
    limits: GreenLimits,
) -> Result<Expr, GreenError> {
    let ordinary = normalized(value, limits)?;
    if ordinary.as_rational().is_some() {
        return Ok(ordinary);
    }
    let mut candidates = BTreeSet::new();
    ordinary.visit_unique(|node| {
        if bessel_order(node).is_some_and(|(_, _, arg)| arg.contains_symbol(radius)) {
            candidates.insert(node.clone());
        }
    });
    if candidates.is_empty() {
        return Ok(ordinary);
    }
    let mut replacements = HashMap::new();
    for node in candidates {
        let (family, order, argument) = bessel_order(&node).expect("selected Bessel nodes");
        let (function, recurrence): (BesselConstructor, BesselConstructor) = match family {
            "BesselJ" => (bessel_j, bessel_j_recurrence_rhs),
            "BesselY" => (bessel_y, bessel_y_recurrence_rhs),
            _ => unreachable!("selected Bessel families"),
        };
        let second = difference(
            recurrence(1, argument.clone())?,
            function(0, argument.clone())?,
        );
        let lower_orders = if order == 2 {
            second
        } else {
            // The same J/Y recurrence at n = 2, using the already-lowered order two.
            let right = Expr::mul([quotient(Expr::integer(4), argument.clone())?, second]);
            difference(right, function(1, argument.clone())?)
        };
        replacements.insert(node, lower_orders);
    }
    let reduced = normalized(&substitute(&ordinary, &replacements)?, limits)?;
    if reduced.as_rational().is_some_and(Zero::is_zero) {
        // Y is only evaluated at positive argument. For J the recurrence may
        // divide by a mass-dependent argument, but the original residual is
        // continuous in the mass at zero (its J factors are entire).
        return Ok(Expr::integer(0).with_conditions(ordinary.domain_conditions().iter().cloned()));
    }
    Ok(ordinary)
}

type BesselConstructor = fn(i32, Expr) -> Result<Expr, BesselError>;

fn bessel_order(node: &Expr) -> Option<(&str, i32, &Expr)> {
    let ExprView::Function {
        function,
        args: [order, argument],
    } = node.view()
    else {
        return None;
    };
    let family = function.name();
    if !matches!(family, "BesselJ" | "BesselY") {
        return None;
    }
    let order = order.as_rational()?;
    let order = order.is_integer().then(|| order.to_integer().to_i32())??;
    if !matches!(order, 2 | 3) {
        return None;
    }
    Some((family, order, argument))
}

pub(super) fn radial_laplacian(
    body: &Expr,
    r: &Symbol,
    dimension: u32,
) -> Result<Expr, GreenError> {
    let dr = differentiate(body, r)?;
    let drr = differentiate(&dr, r)?;
    if dimension == 1 {
        return Ok(drr);
    }
    Ok(Expr::add([
        drr,
        super::quotient(Expr::mul([Expr::integer(dimension - 1), dr]), sym(r))?,
    ]))
}

pub(super) fn smooth_radial_laplacian(
    body: &Expr,
    r: &Symbol,
    dimension: u32,
) -> Result<Expr, GreenError> {
    // The retarded regular parts are functions of ρ = r². In that coordinate
    // Δ = 4ρ∂ρ² + 2d∂ρ, so verification never adds an artificial pole at r = 0.
    let squared_radius = Expr::pow(sym(r), 2)?;
    let occupied = free_symbols(body);
    let rho = (0..)
        .map(|id| Symbol::new(format!("__green_rho_{id}")))
        .find(|name| !occupied.contains(name))
        .expect("unbounded fresh names");
    let radial = substitute(body, &HashMap::from([(squared_radius.clone(), sym(&rho))]))?;
    if radial.contains_symbol(r) {
        return Err(GreenError::Undecidable(
            "regular branch is not in squared-radius form",
        ));
    }
    let first = differentiate(&radial, &rho)?;
    let second = differentiate(&first, &rho)?;
    let laplacian = Expr::add([
        Expr::mul([Expr::integer(4), sym(&rho), second]),
        Expr::mul([Expr::integer(2 * u64::from(dimension)), first]),
    ]);
    at(&laplacian, &rho, &squared_radius)
}

pub(super) fn proper_time(r: Expr, t: Expr, speed_squared: Expr) -> Result<Expr, GreenError> {
    let tau_squared = difference(Expr::pow(t, 2)?, quotient(Expr::pow(r, 2)?, speed_squared)?);
    Ok(Expr::pow_rational(
        tau_squared,
        BigRational::new(1.into(), 2.into()),
    )?)
}

pub(super) fn lorentz_residual(
    body: &Expr,
    [r, t]: [&Symbol; 2],
    dimension: u32,
    speed: &Expr,
    mass: Option<&Expr>,
    limits: GreenLimits,
) -> Result<Expr, GreenError> {
    // On τ = sqrt(t² - r²/c²) > 0, the wave operator on F(τ) is
    // F″(τ) + d F′(τ)/τ. Verify the actual stored branch has this form.
    let argument = proper_time(sym(r), sym(t), Expr::pow(speed.clone(), 2)?)?;
    let mut occupied = free_symbols(body);
    occupied.extend(mass.into_iter().flat_map(free_symbols));
    let tau = (0..)
        .map(|id| Symbol::new(format!("__green_tau_{id}")))
        .find(|name| !occupied.contains(name))
        .expect("unbounded fresh names");
    let profile = substitute(
        &body.without_conditions(),
        &HashMap::from([(argument.without_conditions(), sym(&tau))]),
    )?;
    if [r, t]
        .into_iter()
        .any(|name| profile.without_conditions().contains_symbol(name))
    {
        return Err(GreenError::Undecidable(
            "regular branch is not in proper-time form",
        ));
    }
    let wave = radial_laplacian(&profile, &tau, dimension + 1)?;
    let residual = match mass {
        Some(m) => Expr::add([wave, Expr::mul([Expr::pow(m.clone(), 2)?, profile])]),
        None => wave,
    };
    let reduced = reduce_classical_residual(&residual, &tau, limits)?;
    Ok(at(&reduced, &tau, &argument)?.with_conditions(body.domain_conditions().iter().cloned()))
}
