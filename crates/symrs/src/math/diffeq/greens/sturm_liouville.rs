use std::collections::HashMap;

use super::{
    GreenError, GreenLimits, at, difference, neg, normalized, quotient, sym, validate_assumptions,
    zero_decision,
};
use crate::math::PredicateDecision::{self, False, True, Unknown};
use crate::math::numeric_predicates::is_real_expression;
use crate::{Assumptions, Expr, ExprError, ExprView, Predicate, Symbol, differentiate, substitute};

/// One separated homogeneous condition, using the ordinary derivative at either endpoint.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BoundaryCondition {
    /// `y = 0`.
    Dirichlet,
    /// `y′ = 0` (equivalent to zero flux when `p` is nonzero).
    Neumann,
    /// `value*y + derivative*y′ = 0`. The coefficients cannot both vanish.
    Robin { value: Expr, derivative: Expr },
}

/// Inputs for `L[y] = (p y′)′ + q y` on a closed finite real interval.
/// Supplied expressions must represent the stated real functions on the interval;
/// the verifier checks the domain guards carried by `Expr` and its derivatives.
#[derive(Clone, Debug)]
pub struct SturmLiouvilleProblem {
    /// The field coordinate in `p`, `q`, and the fundamental solutions.
    pub coordinate: Symbol,
    /// Endpoints `[a, b]`, with `a < b`.
    pub interval: [Expr; 2],
    pub p: Expr,
    pub q: Expr,
    /// Boundary conditions at `[a, b]`.
    pub boundary: [BoundaryCondition; 2],
    /// Two exact real, independent homogeneous solutions.
    pub basis: [Expr; 2],
}

/// Verified branches of the Green kernel for an interior source `s`, so `LₓG = δ(x−s)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GreenKernel {
    /// The branch for `a <= x <= s`.
    pub x_le_source: Expr,
    /// The branch for `s <= x <= b`. Both branches agree at `s`.
    pub x_ge_source: Expr,
    /// The constant `p W(left, right)` of the endpoint-adapted solutions.
    pub normalization: Expr,
}

/// Constructs and verifies a Green kernel from the supplied homogeneous pair.
///
/// Verifies regularity on the closed interval, both homogeneous equations, independence,
/// endpoint conditions, continuity, symmetry, and the unit flux jump. Assumptions
/// apply only to real scalar parameters, not to the field or a fresh source coordinate.
///
/// # Errors
/// Returns a typed error for singular or resonant problems, invalid data, or symbolic
/// obligations that cannot be decided by the bounded verifier.
pub fn sturm_liouville_green(
    problem: &SturmLiouvilleProblem,
    source: &Symbol,
    assumptions: &Assumptions,
    limits: GreenLimits,
) -> Result<GreenKernel, GreenError> {
    let interval_facts = validate_problem(problem, source, assumptions, limits)?;
    let [u, v] = &problem.basis;
    let x = &problem.coordinate;
    let [a, b] = &problem.interval;
    let derivatives = [differentiate(u, x)?, differentiate(v, x)?];
    let [du, dv] = &derivatives;
    let p_at_a = at_endpoint(&problem.p, x, a)?;
    let p_at_b = at_endpoint(&problem.p, x, b)?;
    verify_endpoint_regularity(&p_at_a, &p_at_b, assumptions)?;
    for (basis, derivative) in [(u, du), (v, dv)] {
        let flux = Expr::mul([problem.p.clone(), derivative.clone()]);
        let residual = Expr::add([
            differentiate(&flux, x)?,
            Expr::mul([problem.q.clone(), basis.clone()]),
        ]);
        verify_regular(&residual, &interval_facts)?;
        require_zero(
            &residual,
            &interval_facts,
            limits,
            "homogeneous basis equation",
        )?;
    }
    let weighted_basis_w = Expr::mul([problem.p.clone(), determinant(u, v, du, dv)]);
    let initial_w = normalized(&at_endpoint(&weighted_basis_w, x, a)?, limits)?;
    match zero_decision(&initial_w, assumptions) {
        True => return Err(GreenError::Singular("dependent fundamental solutions")),
        Unknown => {
            return Err(GreenError::Undecidable(
                "initial weighted Wronskian is nonzero",
            ));
        }
        False => {}
    }
    // Abel’s identity: (p W(u,v))′ = u L[v] − v L[u] = 0. Since the regular
    // derivatives are finite, a nonzero pW(a) also rules out interior zeros of p.
    let [left_bc, right_bc] = &problem.boundary;
    let [left_row, right_row] = [
        boundary_row(left_bc, &problem.basis, &derivatives, x, a, limits)?,
        boundary_row(right_bc, &problem.basis, &derivatives, x, b, limits)?,
    ];
    let [au, av] = &left_row;
    let [bu, bv] = &right_row;
    let boundary_det = normalized(&determinant(au, av, bu, bv), limits)?;
    match determinant_zero(&boundary_det, assumptions) {
        True => return Err(GreenError::Resonant),
        Unknown => return Err(GreenError::Undecidable("boundary determinant is nonzero")),
        False => {}
    }
    let left = adapted_solution(u, v, au, av);
    let right = adapted_solution(u, v, bu, bv);
    let normalization = normalized(&Expr::mul([initial_w, boundary_det]), limits)?;
    verify_boundary_and_jump(
        problem,
        [&left, &right],
        &p_at_a,
        &normalization,
        assumptions,
        limits,
    )?;
    let left_at_source = at(&left, x, &sym(source))?;
    let right_at_source = at(&right, x, &sym(source))?;
    let kernel = GreenKernel {
        x_le_source: quotient(Expr::mul([left, right_at_source]), normalization.clone())?,
        x_ge_source: quotient(Expr::mul([right, left_at_source]), normalization.clone())?,
        normalization,
    };
    verify_branch_gluing(&kernel, x, source, limits)?;
    Ok(kernel)
}

fn validate_problem(
    problem: &SturmLiouvilleProblem,
    source: &Symbol,
    assumptions: &Assumptions,
    limits: GreenLimits,
) -> Result<Assumptions, GreenError> {
    limits.validate()?;
    let x = &problem.coordinate;
    validate_assumptions(assumptions, &[x, source], limits)?;
    let robin_coefficients = problem
        .boundary
        .iter()
        .filter_map(|condition| match condition {
            BoundaryCondition::Robin { value, derivative } => Some([value, derivative]),
            _ => None,
        })
        .flatten();
    let constants = problem.interval.iter().chain(robin_coefficients);
    let functions = [&problem.p, &problem.q].into_iter().chain(&problem.basis);
    limits.expressions(constants.clone().chain(functions.clone()))?;
    if x == source
        || constants.clone().any(|e| e.contains_symbol(x))
        || constants
            .clone()
            .chain(functions.clone())
            .any(|e| e.contains_symbol(source))
    {
        return Err(GreenError::InvalidCoordinates);
    }
    if constants
        .clone()
        .chain(functions.clone())
        .any(|e| !is_real_expression(e))
    {
        return Err(GreenError::InvalidParameter(
            "non-real Sturm–Liouville input",
        ));
    }
    for expr in constants {
        verify_regular(expr, assumptions)?;
    }
    for bc in &problem.boundary {
        if let BoundaryCondition::Robin { value, derivative } = bc {
            match (
                zero_decision(value, assumptions),
                zero_decision(derivative, assumptions),
            ) {
                (True, True) => return Err(GreenError::Singular("zero Robin boundary functional")),
                (False, _) | (_, False) => {}
                _ => return Err(GreenError::Undecidable("Robin functional is nonzero")),
            }
        }
    }
    let [a, b] = &problem.interval;
    match assumptions.decide(&Predicate::positive(difference(b.clone(), a.clone()))) {
        False => {
            return Err(GreenError::InvalidParameter(
                "interval endpoints must satisfy a < b",
            ));
        }
        Unknown => return Err(GreenError::Undecidable("interval endpoints are ordered")),
        True => {}
    }
    let mut interval_facts = assumptions.clone();
    interval_facts.assume(Predicate::nonnegative(difference(sym(x), a.clone())), true)?;
    interval_facts.assume(Predicate::nonnegative(difference(b.clone(), sym(x))), true)?;
    for e in functions {
        for endpoint in [a, b] {
            if at_endpoint(e, x, endpoint)?
                .domain_conditions()
                .iter()
                .any(|c| assumptions.decide_domain_condition(c) == False)
            {
                return Err(GreenError::Singular("violated endpoint domain restriction"));
            }
        }
        verify_regular(e, &interval_facts)?;
    }
    Ok(interval_facts)
}

fn at_endpoint(value: &Expr, x: &Symbol, point: &Expr) -> Result<Expr, GreenError> {
    match at(value, x, point) {
        Err(GreenError::Expression(
            ExprError::UndefinedZeroPower | ExprError::NegativeBaseEvenDenominator,
        )) => Err(GreenError::Singular("undefined endpoint expression")),
        result => result,
    }
}

fn verify_regular(value: &Expr, facts: &Assumptions) -> Result<(), GreenError> {
    for condition in value.domain_conditions() {
        match facts.decide_domain_condition(condition) {
            True => {}
            False => {
                return Err(GreenError::Singular(
                    "violated expression domain restriction",
                ));
            }
            Unknown => {
                return Err(GreenError::Undecidable(
                    "expression regular on the closed interval",
                ));
            }
        }
    }
    Ok(())
}

fn verify_endpoint_regularity(a: &Expr, b: &Expr, facts: &Assumptions) -> Result<(), GreenError> {
    for value in [a, b] {
        verify_regular(value, facts)?;
        if zero_decision(value, facts) == True {
            return Err(GreenError::Singular(
                "leading coefficient vanishes at an endpoint",
            ));
        }
    }
    if facts.decide(&Predicate::negative(Expr::mul([a.clone(), b.clone()]))) == True {
        return Err(GreenError::Singular("leading coefficient changes sign"));
    }
    Ok(())
}

fn require_zero(
    value: &Expr,
    facts: &Assumptions,
    limits: GreenLimits,
    check: &'static str,
) -> Result<(), GreenError> {
    match zero_decision(&normalized(value, limits)?, facts) {
        True => Ok(()),
        False => Err(GreenError::VerificationFailed(check)),
        Unknown => Err(GreenError::Undecidable(check)),
    }
}

fn determinant(a: &Expr, b: &Expr, c: &Expr, d: &Expr) -> Expr {
    difference(
        Expr::mul([a.clone(), d.clone()]),
        Expr::mul([b.clone(), c.clone()]),
    )
}

fn boundary_row(
    bc: &BoundaryCondition,
    basis: &[Expr; 2],
    derivatives: &[Expr; 2],
    x: &Symbol,
    endpoint: &Expr,
    limits: GreenLimits,
) -> Result<[Expr; 2], GreenError> {
    let coefficient = |i| -> Result<Expr, GreenError> {
        normalized(
            &at_endpoint(&boundary_value(bc, &basis[i], &derivatives[i]), x, endpoint)?,
            limits,
        )
    };
    Ok([coefficient(0)?, coefficient(1)?])
}

fn boundary_value(bc: &BoundaryCondition, y: &Expr, dy: &Expr) -> Expr {
    match bc {
        BoundaryCondition::Dirichlet => y.clone(),
        BoundaryCondition::Neumann => dy.clone(),
        BoundaryCondition::Robin { value, derivative } => Expr::add([
            Expr::mul([value.clone(), y.clone()]),
            Expr::mul([derivative.clone(), dy.clone()]),
        ]),
    }
}

fn determinant_zero(value: &Expr, facts: &Assumptions) -> PredicateDecision {
    let decision = zero_decision(value, facts);
    if decision != Unknown
        || value
            .domain_conditions()
            .iter()
            .any(|c| facts.decide_domain_condition(c) != True)
    {
        return decision;
    }
    // For the exponential pair, AB often leaves h(exp(a)-exp(b)).
    // Injectivity on real arguments avoids a numerical sign check.
    let ExprView::Add(terms) = value.view() else {
        return Unknown;
    };
    let [left, right] = terms else { return Unknown };
    let Some((a, h)) = split_exponential(left) else {
        return Unknown;
    };
    let Some((b, opposite_h)) = split_exponential(right) else {
        return Unknown;
    };
    if zero_decision(&Expr::add([h.clone(), opposite_h]), facts) != True
        || zero_decision(&h, facts) != False
    {
        return Unknown;
    }
    zero_decision(&difference(a, b), facts)
}

fn split_exponential(term: &Expr) -> Option<(Expr, Expr)> {
    let factors = match term.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(term),
    };
    let mut exponent = None;
    let mut coefficient = Vec::new();
    for factor in factors {
        if let ExprView::Function {
            function,
            args: [argument],
        } = factor.view()
            && function.name() == "exp"
        {
            if exponent.replace(argument.clone()).is_some() {
                return None;
            }
        } else {
            coefficient.push(factor.clone());
        }
    }
    Some((
        exponent.unwrap_or_else(|| Expr::integer(0)),
        Expr::mul(coefficient),
    ))
}

fn adapted_solution(u: &Expr, v: &Expr, bu: &Expr, bv: &Expr) -> Expr {
    Expr::add([
        Expr::mul([bv.clone(), u.clone()]),
        neg(Expr::mul([bu.clone(), v.clone()])),
    ])
}

fn verify_boundary_and_jump(
    problem: &SturmLiouvilleProblem,
    adapted: [&Expr; 2],
    p_at_a: &Expr,
    normalization: &Expr,
    assumptions: &Assumptions,
    limits: GreenLimits,
) -> Result<(), GreenError> {
    let x = &problem.coordinate;
    let [a, b] = &problem.interval;
    let [left, right] = adapted;
    let dl = differentiate(left, x)?;
    let dr = differentiate(right, x)?;
    for (i, (value, derivative, endpoint)) in
        [(left, &dl, a), (right, &dr, b)].into_iter().enumerate()
    {
        let bc = at_endpoint(
            &boundary_value(&problem.boundary[i], value, derivative),
            x,
            endpoint,
        )?;
        require_zero(&bc, assumptions, limits, "adapted endpoint condition")?;
    }
    // The adapted pair is a constant linear combination of the verified pair:
    // its weighted Wronskian is constant as well, so testing at a proves the jump.
    let flux_jump_numerator = Expr::mul([
        p_at_a.clone(),
        at_endpoint(&determinant(left, right, &dl, &dr), x, a)?,
    ]);
    require_zero(
        &difference(flux_jump_numerator, normalization.clone()),
        assumptions,
        limits,
        "unit flux jump",
    )
}

fn verify_branch_gluing(
    kernel: &GreenKernel,
    x: &Symbol,
    source: &Symbol,
    limits: GreenLimits,
) -> Result<(), GreenError> {
    limits.expressions([&kernel.x_le_source, &kernel.x_ge_source])?;
    let left_trace = at(&kernel.x_le_source, x, &sym(source))?;
    let right_trace = at(&kernel.x_ge_source, x, &sym(source))?;
    if left_trace != right_trace {
        return Err(GreenError::VerificationFailed("continuity"));
    }
    let swap = HashMap::from([(sym(x), sym(source)), (sym(source), sym(x))]);
    if substitute(&kernel.x_le_source, &swap)? != kernel.x_ge_source {
        return Err(GreenError::VerificationFailed("symmetry"));
    }
    Ok(())
}
