//! Pole bounds, polynomial reduction and coefficient descent for Risch equations.

mod dlog;
mod limited;
mod poles;

pub use dlog::parametric_log_derivative;
pub use limited::limited_integrate;

use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_algebra::{ParametricPolynomial as Poly, UniPolynomial};

use crate::{RationalFunction as Function, Symbol};

use super::polynomial::{
    as_function, base_coordinates, base_pair, fraction, inverse_mod, monomial, rational_factors,
    scalar, split,
};
use super::tower::{DifferentialTower, ExtensionKind, TowerExtension};
use super::{Result, RischError, RischUnsupported, hermite};

/// An exact obstruction to solving D(y) + f y = g in the indicated field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RdeObstruction {
    /// The complete finite-degree ansatz is inconsistent after bounding all poles.
    InconsistentCoefficientSystem { numerator_degree_bound: usize },
    /// A pole of order one remained after normal-pole reduction.
    NormalSimplePole { generator: Symbol },
    /// Polynomial descent found a nonintegrable positive mode.
    PrimitivePolynomial { generator: Symbol, degree: usize },
}

/// A rational solution or an exact obstruction, not a heuristic search result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RdeOutcome {
    Solved(Function),
    NoSolution(RdeObstruction),
}

pub(super) fn solve(
    tower: &DifferentialTower,
    level: usize,
    f: &Function,
    g: &Function,
) -> Result<RdeOutcome> {
    symrs_core::check_cancelled()?;
    if g.is_zero() {
        return Ok(RdeOutcome::Solved(Function::zero()));
    }
    let outcome = if level == 0 {
        let (solution, bound) = solve_base(tower, f, g)?;
        solution.map_or_else(|| inconsistent(bound), RdeOutcome::Solved)
    } else if tower.level(f) == level {
        let extension = &tower.extensions()[level - 1];
        let t = extension.generator();
        let (a, b) = split(f, t)?;
        let (c, d) = split(g, t)?;
        let (lower, upper) = match extension.kind() {
            ExtensionKind::Logarithm => (
                0,
                primitive_bound(tower, extension, &a, &b, degree(&c) - degree(&d))?,
            ),
            ExtensionKind::Exponential => {
                let lower =
                    exponential_bound(tower, level, &a, &b, valuation(&c) - valuation(&d), false)?;
                let upper = exponential_bound(tower, level, &a, &b, degree(&c) - degree(&d), true)?;
                (lower, upper)
            }
        };
        match reduce_coupled(tower, level, f, g, lower, upper)? {
            PolynomialReduction::Inconsistent(bound) => inconsistent(bound),
            PolynomialReduction::Reduced(mut reduced) => {
                if !reduced.g.is_zero() {
                    let RdeOutcome::Solved(tail) =
                        solve_extension(tower, level, &reduced.f, &reduced.g)?
                    else {
                        return Ok(inconsistent(reduced.bound));
                    };
                    reduced.answer = reduced.answer.add(&reduced.scale.mul(&tail)?)?;
                }
                RdeOutcome::Solved(reduced.answer)
            }
        }
    } else {
        solve_extension(tower, level, f, g)?
    };
    if let RdeOutcome::Solved(solution) = &outcome
        && tower.derive(solution)?.add(&f.mul(solution)?)? != *g
    {
        return Err(RischError::Invariant(
            "differential equation solution mismatch",
        ));
    }
    Ok(outcome)
}

fn solve_extension(
    tower: &DifferentialTower,
    level: usize,
    f: &Function,
    g: &Function,
) -> Result<RdeOutcome> {
    let extension = &tower.extensions()[level - 1];
    let variable = extension.generator();
    let reduced = hermite::reduce(tower, level, g, f)?;
    if !reduced.normal_numerator.is_zero() {
        return Ok(RdeOutcome::NoSolution(RdeObstruction::NormalSimplePole {
            generator: variable.clone(),
        }));
    }
    let result = match extension.kind() {
        ExtensionKind::Exponential => {
            let mut answer = reduced.rational;
            for (exponent, coefficient) in reduced.modes {
                let multiplier = extension.growth().mul(&scalar(exponent))?.add(f)?;
                match solve(tower, level - 1, &multiplier, &coefficient)? {
                    RdeOutcome::Solved(solution) => {
                        answer = answer.add(&monomial(variable, exponent, &solution)?)?
                    }
                    no_solution => return Ok(no_solution),
                }
            }
            return Ok(RdeOutcome::Solved(answer));
        }
        ExtensionKind::Logarithm if f.is_zero() => {
            match primitive_polynomial(tower, extension, reduced.modes)? {
                PrimitiveReduction::Reduced { rational, constant } => {
                    match modulo_growth(tower, extension, &constant)? {
                        Some((solution, multiple)) => RdeOutcome::Solved(
                            rational
                                .add(&solution)?
                                .add(&monomial(variable, 1, &multiple)?)?,
                        ),
                        None => RdeOutcome::NoSolution(RdeObstruction::PrimitivePolynomial {
                            generator: variable.clone(),
                            degree: 0,
                        }),
                    }
                }
                PrimitiveReduction::Obstruction(degree) => {
                    RdeOutcome::NoSolution(RdeObstruction::PrimitivePolynomial {
                        generator: variable.clone(),
                        degree,
                    })
                }
            }
        }
        ExtensionKind::Logarithm => solve_primitive_equation(tower, level, f, reduced.modes)?,
    };
    Ok(match result {
        RdeOutcome::Solved(solution) => RdeOutcome::Solved(reduced.rational.add(&solution)?),
        no_solution => no_solution,
    })
}

fn solve_primitive_equation(
    tower: &DifferentialTower,
    level: usize,
    f: &Function,
    modes: Vec<(i64, Function)>,
) -> Result<RdeOutcome> {
    let extension = &tower.extensions()[level - 1];
    let variable = extension.generator();
    if let Some(homogeneous) = dlog::homogeneous(tower, level - 1, f)? {
        let mut forcing = Function::zero();
        for (exponent, coefficient) in modes {
            forcing = forcing.add(&monomial(variable, exponent, &coefficient)?)?;
        }
        return Ok(
            match solve(tower, level, &Function::zero(), &forcing.div(&homogeneous)?)? {
                RdeOutcome::Solved(solution) => RdeOutcome::Solved(solution.mul(&homogeneous)?),
                no_solution => no_solution,
            },
        );
    }
    // Without a homogeneous solution below t, the operator preserves t-degree.
    let mut lifted = Function::zero();
    let mut answer = Function::zero();
    for (exponent, coefficient) in modes.into_iter().rev() {
        match solve(tower, level - 1, f, &coefficient.sub(&lifted)?)? {
            RdeOutcome::Solved(solution) => {
                lifted = extension.growth().mul(&solution)?.mul(&scalar(exponent))?;
                answer = answer.add(&monomial(variable, exponent, &solution)?)?;
            }
            no_solution => return Ok(no_solution),
        }
    }
    Ok(RdeOutcome::Solved(answer))
}

enum PolynomialReduction {
    Inconsistent(usize),
    Reduced(Box<PolynomialTail>),
}

// Original solution = answer + scale * z, with Dz + f z = g over the lower field.
struct PolynomialTail {
    answer: Function,
    scale: Function,
    bound: usize,
    f: Function,
    g: Function,
}

fn reduce_coupled(
    tower: &DifferentialTower,
    level: usize,
    f: &Function,
    g: &Function,
    lower: i64,
    upper: i64,
) -> Result<PolynomialReduction> {
    let extension = &tower.extensions()[level - 1];
    let t = extension.generator();
    let denominator = poles::denominator(tower, level, f, g)?;
    // y = t^lower w/H, where w is polynomial; the bounds include resonances
    // at both special places of an exponential extension.
    let span = i128::from(upper) - i128::from(lower) + i128::from(degree(&denominator));
    if span < 0 {
        return Ok(PolynomialReduction::Inconsistent(0));
    }
    let bound = usize::try_from(span).map_err(|_| RischUnsupported::Limit("RDE degree"))?;
    if bound > tower.limits().max_rde_degree || bound > u32::MAX as usize {
        return Err(RischUnsupported::Limit("RDE degree").into());
    }
    let scale = monomial(t, lower, &as_function(&denominator)?.reciprocal()?)?;
    let multiplier = f.add(&tower.derive(&scale)?.div(&scale)?)?;
    let rhs = g.div(&scale)?;
    reduce_polynomial(tower, level, multiplier, rhs, scale, bound)
}

fn inconsistent(numerator_degree_bound: usize) -> RdeOutcome {
    RdeOutcome::NoSolution(RdeObstruction::InconsistentCoefficientSystem {
        numerator_degree_bound,
    })
}

fn degree(p: &Poly) -> i64 {
    p.degree().expect("nonzero polynomial") as i64
}
fn valuation(p: &Poly) -> i64 {
    super::tower::valuation_at_zero(p) as i64
}

fn exponential_bound(
    tower: &DifferentialTower,
    level: usize,
    a: &Poly,
    b: &Poly,
    order: i64,
    infinity: bool,
) -> Result<i64> {
    let (i, j) = if infinity {
        (degree(a), degree(b))
    } else {
        (valuation(a), valuation(b))
    };
    if (infinity && i > j) || (!infinity && i < j) {
        return Ok(order - (i - j));
    }
    // Cancellation in the extremal mode requires D(u)/u + m Dt/t = -f₀.
    let resonance = if i == j {
        let target = a
            .coefficient(i as usize)
            .neg()
            .div(&b.coefficient(j as usize))?;
        dlog::exponential_index(tower, level, &target)?.unwrap_or(order)
    } else {
        0
    };
    Ok(if infinity {
        order.max(resonance)
    } else {
        order.min(resonance)
    })
}

fn primitive_bound(
    tower: &DifferentialTower,
    extension: &TowerExtension,
    a: &Poly,
    b: &Poly,
    order: i64,
) -> Result<i64> {
    let delta = degree(a) - degree(b);
    if delta > 0 {
        return Ok(order - delta);
    }
    // If both top modes cancel, their ratio v satisfies Dv = -m Dt - f₋₁.
    // Regularity makes this possible at most at one integer m.
    let n = degree(b) as usize;
    let mut bound = order + 1;
    if n == 0 {
        return Ok(bound.max(0));
    }
    let lead = a.coefficient(n).div(&b.coefficient(n))?;
    let minus_next = lead
        .mul(&b.coefficient(n - 1))?
        .sub(&a.coefficient(n - 1))?
        .div(&b.coefficient(n))?;
    if let Some((_, multiple)) = modulo_growth(tower, extension, &minus_next)?
        && let Some(m) = multiple.as_rational()
        && m.is_integer()
        && m > BigRational::from_integer(bound.into())
    {
        bound = m.to_i64().ok_or(RischUnsupported::Limit("RDE degree"))?;
    }
    Ok(bound)
}

// Solve A Dw + B w = C for polynomial w. For nonconstant A, the equation
// fixes w mod A. Otherwise a positive-degree B fixes the leading coefficient.
// Each substitution decreases the remaining degree before the next iteration.
fn reduce_polynomial(
    tower: &DifferentialTower,
    level: usize,
    mut f: Function,
    mut g: Function,
    mut scale: Function,
    bound: usize,
) -> Result<PolynomialReduction> {
    let mut remaining = bound;
    let t = if level == 0 {
        tower.base_variable()
    } else {
        tower.extensions()[level - 1].generator()
    };
    let mut answer = Function::zero();
    while !g.is_zero() {
        symrs_core::check_cancelled()?;
        if level == 0 && f.denominator().variables().is_empty() {
            let Some(tail) = base_polynomial(&f, &g, t)? else {
                return Ok(PolynomialReduction::Inconsistent(bound));
            };
            answer = answer.add(&scale.mul(&tail)?)?;
            g = Function::zero();
            break;
        }
        let (b, a) = split(&f, t)?;
        let (c, d) = split(&g, t)?;
        let (c, remainder) = c.mul(&a)?.div_rem(&d)?;
        if !remainder.is_zero() {
            return Ok(PolynomialReduction::Inconsistent(bound));
        }
        if degree(&a) > 0 {
            let residue = c.mul(&inverse_mod(&b, &a)?)?.div_rem(&a)?.1;
            if residue.degree().is_some_and(|k| k > remaining) {
                return Ok(PolynomialReduction::Inconsistent(bound));
            }
            let part = as_function(&residue)?;
            answer = answer.add(&scale.mul(&part)?)?;
            let step = degree(&a) as usize;
            let a = as_function(&a)?;
            g = g.sub(&tower.derive(&part)?)?.sub(&f.mul(&part)?)?.div(&a)?;
            if g.is_zero() {
                break;
            }
            let Some(next) = remaining.checked_sub(step) else {
                return Ok(PolynomialReduction::Inconsistent(bound));
            };
            remaining = next;
            f = f.add(&tower.derive(&a)?.div(&a)?)?;
            scale = scale.mul(&a)?;
        } else if b.degree().is_some_and(|k| k > 0) {
            let k = degree(&c) - degree(&b);
            if k < 0 || k as usize > remaining {
                return Ok(PolynomialReduction::Inconsistent(bound));
            }
            let part = monomial(t, k, &c.content().div(&b.content())?)?;
            answer = answer.add(&scale.mul(&part)?)?;
            g = g.sub(&tower.derive(&part)?)?.sub(&f.mul(&part)?)?;
            if g.is_zero() {
                break;
            }
            let Some(next) = (k as usize).checked_sub(1) else {
                return Ok(PolynomialReduction::Inconsistent(bound));
            };
            remaining = next;
        } else {
            break;
        }
    }
    Ok(PolynomialReduction::Reduced(Box::new(PolynomialTail {
        answer,
        scale,
        bound,
        f,
        g,
    })))
}

fn solve_base(
    tower: &DifferentialTower,
    f: &Function,
    g: &Function,
) -> Result<(Option<Function>, usize)> {
    let variable = tower.base_variable();
    let (a, b) = base_pair(f, variable)?;
    let (c, d) = base_pair(g, variable)?;
    let max_degree = tower.limits().max_rde_degree;
    let denominator = pole_denominator(&a, &b, &d, variable, max_degree)?;
    let infinity = infinity_bound(&a, &b, &c, &d)?;
    let bound = infinity
        .checked_add(denominator.degree().expect("nonzero denominator") as i64)
        .ok_or(RischUnsupported::Limit("RDE degree"))?;
    if bound < 0 {
        return Ok((None, 0));
    }
    let degree = usize::try_from(bound).map_err(|_| RischUnsupported::Limit("RDE degree"))?;
    if degree > max_degree || degree > u32::MAX as usize {
        return Err(RischUnsupported::Limit("RDE degree").into());
    }

    // y=w/H transforms the RDE into w' + (f-H'/H)w = Hg.
    let adjusted_f = f.sub(
        &denominator
            .derivative()
            .to_rational_function(&denominator, variable)?,
    )?;
    let scale = UniPolynomial::one().to_rational_function(&denominator, variable)?;
    let adjusted_g = g.div(&scale)?;
    let answer = match reduce_polynomial(tower, 0, adjusted_f, adjusted_g, scale, degree)? {
        PolynomialReduction::Inconsistent(_) => None,
        PolynomialReduction::Reduced(reduced) => Some(reduced.answer),
    };
    Ok((answer, degree))
}

fn pole_denominator(
    a: &UniPolynomial,
    b: &UniPolynomial,
    d: &UniPolynomial,
    variable: &Symbol,
    max_degree: usize,
) -> Result<UniPolynomial> {
    let mut denominator = UniPolynomial::one();
    for (prime, multiplicity) in rational_factors(&b.mul(d), variable)? {
        let (a_order, other) = multiplicity_at(b.clone(), &prime, multiplicity);
        let g_order = multiplicity - a_order;
        // For pole order m of y, D(y) has order m+1, while f*y has m+a.
        // Only a=1 permits cancellation, at the integer residue m of f.
        let exponent = match a_order {
            0 => g_order.saturating_sub(1),
            1 => {
                let residue = simple_residue(a, &other, &prime)?;
                let resonance = match residue {
                    Some(r) if r.is_integer() && r > BigRational::zero() => r
                        .to_u32()
                        .ok_or(RischUnsupported::Limit("RDE pole order"))?,
                    _ => 0,
                };
                resonance.max(g_order.saturating_sub(1))
            }
            n => g_order.saturating_sub(n),
        };
        let degree = denominator
            .degree()
            .expect("nonzero denominator")
            .saturating_add(
                (exponent as usize).saturating_mul(prime.degree().expect("prime is nonconstant")),
            );
        if degree > max_degree || degree > u32::MAX as usize {
            return Err(RischUnsupported::Limit("RDE pole denominator").into());
        }
        let factor = prime
            .try_pow(exponent as usize)
            .map_err(crate::math::RationalFunctionError::from)?;
        denominator = denominator
            .try_mul(&factor)
            .map_err(crate::math::RationalFunctionError::from)?;
    }
    Ok(denominator)
}

fn multiplicity_at(
    mut polynomial: UniPolynomial,
    prime: &UniPolynomial,
    bound: u32,
) -> (u32, UniPolynomial) {
    let mut order = 0;
    while order < bound {
        let Some(quotient) = polynomial.exact_quotient(prime) else {
            break;
        };
        polynomial = quotient;
        order += 1;
    }
    (order, polynomial)
}

fn simple_residue(
    a: &UniPolynomial,
    other: &UniPolynomial,
    prime: &UniPolynomial,
) -> Result<Option<BigRational>> {
    let lead = other
        .mul(&prime.derivative())
        .div_rem(prime)
        .expect("nonzero prime")
        .1;
    let reduced = a.div_rem(prime).expect("nonzero prime").1;
    let index = lead.degree().ok_or(RischError::Invariant(
        "simple pole residue denominator vanished",
    ))?;
    let residue = reduced.coefficient(index) / lead.coefficient(index);
    Ok((lead.scale(&residue) == reduced).then_some(residue))
}

fn infinity_bound(
    a: &UniPolynomial,
    b: &UniPolynomial,
    c: &UniPolynomial,
    d: &UniPolynomial,
) -> Result<i64> {
    let order = |numerator: &UniPolynomial, denominator: &UniPolynomial| {
        numerator
            .degree()
            .map(|n| n as i64 - denominator.degree().expect("nonzero denominator") as i64)
    };
    let g_order = order(c, d);
    Ok(match order(a, b) {
        Some(f_order) if f_order >= 0 => g_order.map_or(0, |g_order| g_order - f_order),
        Some(-1) => {
            let f_lead = a.leading_coefficient().expect("nonzero numerator")
                / b.leading_coefficient().expect("nonzero denominator");
            let resonant = -f_lead;
            let natural = g_order.map_or(0, |value| value + 1);
            if resonant.is_integer() && resonant > BigRational::from_integer(natural.into()) {
                resonant
                    .to_i64()
                    .ok_or(RischUnsupported::Limit("RDE degree"))?
            } else {
                natural
            }
        }
        _ => g_order.map_or(0, |value| (value + 1).max(0)),
    })
}

// Once the base multiplier has no denominator the coefficient equations
// are triangular. Solve from infinity in-place, without materializing a
// dense polynomial for each monomial of the ansatz.
fn base_polynomial(multiplier: &Function, rhs: &Function, x: &Symbol) -> Result<Option<Function>> {
    let (a, b) = base_pair(multiplier, x)?;
    let (c, d) = base_pair(rhs, x)?;
    if d.degree() != Some(0) {
        return Ok(None);
    }
    let c = c.scale(&d.coefficient(0).recip());
    let Some(degree) = a.degree() else {
        let mut primitive = vec![BigRational::zero()];
        for (i, coefficient) in c.coefficients().iter().enumerate() {
            symrs_core::check_cancelled()?;
            primitive.push(coefficient / num_bigint::BigInt::from(i + 1));
        }
        return Ok(Some(
            UniPolynomial::from_coefficients(primitive)
                .to_rational_function(&UniPolynomial::one(), x)?,
        ));
    };
    let a = a.scale(&b.coefficient(0).recip());
    let mut residual = c.coefficients().to_vec();
    let mut solution = vec![BigRational::zero(); residual.len().saturating_sub(degree)];
    for k in (0..solution.len()).rev() {
        symrs_core::check_cancelled()?;
        let coefficient =
            &residual[k + degree] / a.leading_coefficient().expect("nonzero multiplier");
        if coefficient.is_zero() {
            continue;
        }
        for (i, value) in a.coefficients().iter().enumerate() {
            residual[k + i] -= &coefficient * value;
        }
        if k > 0 {
            residual[k - 1] -= &coefficient * num_bigint::BigInt::from(k);
        }
        solution[k] = coefficient;
    }
    if residual.iter().any(|c| !c.is_zero()) {
        return Ok(None);
    }
    Ok(Some(
        UniPolynomial::from_coefficients(solution)
            .to_rational_function(&UniPolynomial::one(), x)?,
    ))
}

pub(super) enum PrimitiveReduction {
    Reduced {
        rational: Function,
        constant: Function,
    },
    Obstruction(usize),
}

pub(super) fn primitive_polynomial(
    tower: &DifferentialTower,
    extension: &TowerExtension,
    modes: Vec<(i64, Function)>,
) -> Result<PrimitiveReduction> {
    let variable = extension.generator();
    let mut rational = Function::zero();
    let mut constant = Function::zero();
    let mut lifted = Function::zero();
    for (degree, coefficient) in modes.into_iter().rev() {
        let coefficient = coefficient.sub(&lifted)?;
        if degree == 0 {
            constant = coefficient;
            break;
        }
        // For positive modes, Liouville log derivatives cannot contribute, and
        // the next coefficient of a rational primitive is adjustable by a constant.
        let Some((primitive, growth_multiple)) = modulo_growth(tower, extension, &coefficient)?
        else {
            return Ok(PrimitiveReduction::Obstruction(degree as usize));
        };
        rational = rational
            .add(&monomial(variable, degree, &primitive)?)?
            .add(&monomial(
                variable,
                degree + 1,
                &growth_multiple.div(&scalar(degree + 1))?,
            )?)?;
        lifted = primitive.mul(extension.growth())?.mul(&scalar(degree))?;
    }
    Ok(PrimitiveReduction::Reduced { rational, constant })
}

fn modulo_growth(
    tower: &DifferentialTower,
    extension: &TowerExtension,
    coefficient: &Function,
) -> Result<Option<(Function, Function)>> {
    let growth = extension.growth();
    let ratio = coefficient.div(growth)?;
    if ratio.as_rational().is_some() {
        return Ok(Some((Function::zero(), ratio)));
    }
    let level = tower
        .extensions()
        .iter()
        .position(|candidate| candidate.generator() == extension.generator())
        .expect("extension is in the tower");
    let pole_level = tower.level(growth);
    let ratio = if pole_level == 0 {
        let Some(multiple) = base_growth_coefficient(tower, level, coefficient)? else {
            return Ok(None);
        };
        multiple
    } else {
        let mut projection = coefficient.clone();
        // The regularity check guarantees only exponential layers intervene above
        // the growth pole. Their Laurent constant projections commute with D.
        for layer in tower.extensions()[pole_level..level].iter().rev() {
            let (numerator, denominator) = split(&projection, layer.generator())?;
            projection = numerator.div_rem(&denominator)?.0.coefficient(0);
        }
        let normal_remainder = |value| {
            let reduced = hermite::reduce(tower, pole_level, value, &Function::zero())?;
            fraction(&reduced.normal_numerator, &reduced.normal_denominator)
        };
        // The normal remainder vanishes for derivatives and is nonzero for growth.
        // Thus it determines the only possible constant before lower RDE descent.
        let ratio = normal_remainder(&projection)?.div(&normal_remainder(growth)?)?;
        if ratio.as_rational().is_none() {
            return Ok(None);
        }
        ratio
    };
    let forcing = coefficient.sub(&ratio.mul(growth)?)?;
    Ok(match solve(tower, level, &Function::zero(), &forcing)? {
        RdeOutcome::Solved(primitive) => Some((primitive, ratio)),
        RdeOutcome::NoSolution(_) => None,
    })
}

// Reduce modulo derivatives to the base field. Exponential Laurent projection
// commutes with D, whereas primitive powers feed lower modes through D(t).
fn base_growth_coefficient(
    tower: &DifferentialTower,
    level: usize,
    coefficient: &Function,
) -> Result<Option<Function>> {
    let mut projection = coefficient.clone();
    let mut growths = vec![tower.extensions()[level].growth()];
    for (index, layer) in tower.extensions()[..level].iter().enumerate().rev() {
        symrs_core::check_cancelled()?;
        if layer.kind() == ExtensionKind::Exponential {
            let (n, d) = split(&projection, layer.generator())?;
            projection = n.div_rem(&d)?.0.coefficient(0);
            continue;
        }
        growths.push(layer.growth());
        if tower.level(&projection) <= index {
            continue;
        }
        let reduced = hermite::reduce(tower, index + 1, &projection, &Function::zero())?;
        if !reduced.normal_numerator.is_zero() {
            return Ok(None);
        }
        let PrimitiveReduction::Reduced { constant, .. } =
            primitive_polynomial(tower, layer, reduced.modes)?
        else {
            return Ok(None);
        };
        projection = constant;
    }
    let reduced = hermite::reduce(tower, 0, &projection, &Function::zero())?;
    let remainder = fraction(&reduced.normal_numerator, &reduced.normal_denominator)?;
    Ok(
        base_coordinates(&growths, &remainder, tower.base_variable())?
            .map(|coordinates| Function::from_rational(coordinates[0].clone())),
    )
}
