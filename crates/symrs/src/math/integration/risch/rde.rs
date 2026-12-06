use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_algebra::UniPolynomial;

use crate::{RationalFunction as Function, Symbol};

use super::polynomial::{
    base_pair, coefficient_solution, fraction, monomial, rational_factors, scalar, split,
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
    if g.is_zero() {
        return Ok(RdeOutcome::Solved(Function::zero()));
    }
    let outcome = if level == 0 {
        let (solution, bound) = solve_base(tower, f, g, false)?;
        solution.map_or(
            RdeOutcome::NoSolution(RdeObstruction::InconsistentCoefficientSystem {
                numerator_degree_bound: bound,
            }),
            RdeOutcome::Solved,
        )
    } else {
        if tower.level(f) == level {
            return Err(RischUnsupported::CoupledEquation.into());
        }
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
        ExtensionKind::Logarithm if tower.level(f) == 0 => {
            solve_primitive_equation(tower, level, f, reduced.modes)?
        }
        ExtensionKind::Logarithm => return Err(RischUnsupported::CoupledEquation.into()),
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
    if let (Some(homogeneous), _) = solve_base(tower, f, &Function::zero(), true)? {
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
    // The test over Q(x) also excludes homogeneous solutions in intervening
    // primitive extensions, but not resonant exponential modes.
    if tower
        .extensions()
        .iter()
        .take_while(|candidate| candidate.generator() != variable)
        .any(|candidate| candidate.kind() == ExtensionKind::Exponential)
    {
        return Err(RischUnsupported::CoupledEquation.into());
    }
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

fn solve_base(
    tower: &DifferentialTower,
    f: &Function,
    g: &Function,
    homogeneous: bool,
) -> Result<(Option<Function>, usize)> {
    let variable = tower.base_variable();
    let (a, b) = base_pair(f, variable)?;
    let (c, d) = base_pair(g, variable)?;
    let max_degree = tower.limits().max_rde_degree;
    let denominator = pole_denominator(&a, &b, &d, variable, max_degree)?;
    let infinity = infinity_bound(&a, &b, &c, &d);
    let bound = infinity + denominator.degree().expect("nonzero denominator") as i64;
    if bound < 0 {
        return Ok((None, 0));
    }
    let degree = usize::try_from(bound).map_err(|_| RischUnsupported::Limit("RDE degree"))?;
    if degree > max_degree {
        return Err(RischUnsupported::Limit("RDE degree").into());
    }

    // y=w/H transforms the RDE into w' + (f-H'/H)w = Hg.
    let adjusted_f = f.sub(
        &denominator
            .derivative()
            .to_rational_function(&denominator, variable)?,
    )?;
    let adjusted_g = g.mul(&denominator.to_rational_function(&UniPolynomial::one(), variable)?)?;
    let (a, b) = base_pair(&adjusted_f, variable)?;
    let (c, d) = base_pair(&adjusted_g, variable)?;
    let columns = polynomial_columns(&b.mul(&d), &a.mul(&d), degree);
    let rhs = c.mul(&b);
    let numerator = coefficient_solution(&columns, &rhs, homogeneous)?;
    Ok((
        numerator
            .map(|numerator| numerator.to_rational_function(&denominator, variable))
            .transpose()?,
        degree,
    ))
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
        if degree > max_degree {
            return Err(RischUnsupported::Limit("RDE pole denominator").into());
        }
        for _ in 0..exponent {
            denominator *= &prime;
        }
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
) -> i64 {
    let order = |numerator: &UniPolynomial, denominator: &UniPolynomial| {
        numerator
            .degree()
            .map(|n| n as i64 - denominator.degree().expect("nonzero denominator") as i64)
    };
    let g_order = order(c, d);
    match order(a, b) {
        Some(f_order) if f_order >= 0 => g_order.map_or(0, |g_order| g_order - f_order),
        Some(-1) => {
            let f_lead = a.leading_coefficient().expect("nonzero numerator")
                / b.leading_coefficient().expect("nonzero denominator");
            let resonant = -f_lead;
            let natural = g_order.map_or(0, |value| value + 1);
            if resonant.is_integer() {
                // A larger positive resonance cannot be dropped even if it exceeds i64.
                natural.max(
                    resonant
                        .to_i64()
                        .unwrap_or(if resonant < BigRational::zero() {
                            i64::MIN
                        } else {
                            i64::MAX / 2
                        }),
                )
            } else {
                natural
            }
        }
        _ => g_order.map_or(0, |value| (value + 1).max(0)),
    }
}

fn polynomial_columns(dy: &UniPolynomial, y: &UniPolynomial, degree: usize) -> Vec<UniPolynomial> {
    (0..=degree)
        .map(|k| {
            let basis = UniPolynomial::monomial(k, BigRational::from_integer(1.into()));
            dy.mul(&basis.derivative()) + y.mul(&basis)
        })
        .collect()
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
    let forcing = coefficient.sub(&ratio.mul(growth)?)?;
    Ok(match solve(tower, level, &Function::zero(), &forcing)? {
        RdeOutcome::Solved(primitive) => Some((primitive, ratio)),
        RdeOutcome::NoSolution(_) => None,
    })
}
