//! Inversion and calculus for separable rational-affine elementary atoms.

use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_core::{DomainCondition, Expr, ExprView, Symbol};

use super::{ConvexBranch, ConvexError, ConvexLimits, ConvexResource, sqrt, square, subtract};
use crate::math::solving::real_geometry::formula::RealFormula;
use crate::math::{REAL_POSITIVE_DOMAIN_PREDICATE, simplify_full};

pub(super) struct Univariate {
    primitive: Primitive,
    weight: BigRational,
    slope: BigRational,
    shift: BigRational,
    linear: BigRational,
    constant: BigRational,
}

enum Primitive {
    Affine,
    Exponential,
    NegativeLog,
    Entropy,
    Absolute,
    Power {
        exponent: BigRational,
        one_sided: bool,
    },
}

pub(super) fn separate(
    expression: &Expr,
    variables: &[Symbol],
    limits: ConvexLimits,
) -> Result<Option<Vec<Univariate>>, ConvexError> {
    let mut groups = vec![Vec::new(); variables.len()];
    let terms = sum_terms(expression);
    for term in terms {
        symrs_core::check_cancelled()?;
        let mut active = term.free_symbols_iter();
        let index = active.next().map(|symbol| {
            variables
                .iter()
                .position(|v| v == symbol)
                .expect("source symbols were validated")
        });
        if let Some(i) = index
            && active.any(|symbol| symbol != &variables[i])
        {
            return Ok(None);
        }
        groups[index.unwrap_or(0)].push(term.without_conditions());
    }
    let mut allowed = BTreeSet::new();
    let mut output = Vec::with_capacity(variables.len());
    for (group, variable) in groups.into_iter().zip(variables) {
        symrs_core::check_cancelled()?;
        let Some(univariate) = parse(Expr::add(group), variable, &mut allowed, limits)? else {
            return Ok(None);
        };
        output.push(univariate);
    }
    if expression
        .subexprs()
        .flat_map(Expr::domain_conditions)
        .any(|guard| !allowed.contains(guard))
    {
        return Ok(None);
    }
    if output.iter().any(|atom| !atom.weight.is_positive()) {
        return Err(ConvexError::NonConvex);
    }
    Ok(Some(output))
}

impl Univariate {
    pub(super) fn conjugate(&self, dual: Expr) -> Result<Vec<ConvexBranch>, ConvexError> {
        let linear = number(&self.linear);
        let displacement = subtract(dual, linear);
        let argument = Expr::mul([
            number(&(&self.weight * &self.slope).recip()),
            displacement.clone(),
        ]);
        let translation = Expr::add([
            number(&-&self.constant),
            Expr::mul([number(&(-&self.shift / &self.slope)), displacement]),
        ]);
        let zero = Expr::integer(0);
        let branches = match &self.primitive {
            Primitive::Affine => vec![(RealFormula::expr_eq(&argument, &zero)?, zero)],
            Primitive::Exponential => vec![
                (
                    RealFormula::expr_gt(&argument, &zero)?,
                    Expr::mul([
                        argument.clone(),
                        subtract(log(argument.clone()), Expr::integer(1)),
                    ]),
                ),
                (RealFormula::expr_eq(&argument, &zero)?, zero),
            ],
            Primitive::NegativeLog => vec![(
                RealFormula::expr_lt(&argument, &zero)?,
                subtract(
                    Expr::integer(-1),
                    log(Expr::mul([Expr::integer(-1), argument])),
                ),
            )],
            Primitive::Entropy => {
                vec![(RealFormula::True, exp(subtract(argument, Expr::integer(1))))]
            }
            Primitive::Absolute => vec![(
                RealFormula::expr_le(&square(argument), &Expr::integer(1))?,
                zero,
            )],
            Primitive::Power {
                exponent,
                one_sided,
            } => {
                let q = exponent / (exponent - BigRational::one());
                let base = if *one_sided {
                    argument.clone()
                } else {
                    absolute(argument.clone())
                };
                let value = Expr::mul([
                    number(&(exponent - BigRational::one())),
                    Expr::pow_rational(Expr::mul([base, number(&exponent.recip())]), q)?,
                ]);
                if *one_sided {
                    vec![
                        (RealFormula::expr_gt(&argument, &zero)?, value),
                        (RealFormula::expr_le(&argument, &zero)?, zero),
                    ]
                } else {
                    vec![(RealFormula::True, value)]
                }
            }
        };
        Ok(branches
            .into_iter()
            .map(|(guard, value)| ConvexBranch {
                guard,
                value: simplify_full(
                    &Expr::add([
                        translation.clone(),
                        Expr::mul([number(&self.weight), value]),
                    ]),
                    None,
                ),
            })
            .collect())
    }

    /// Finite endpoints of the coordinate subdifferential; None on an end is unbounded.
    pub(super) fn subgradient(
        &self,
        point: &BigRational,
    ) -> Result<Option<[Option<Expr>; 2]>, ConvexError> {
        let x = &self.slope * point + &self.shift;
        let w = &self.weight * &self.slope;
        let scale = |derivative| {
            simplify_full(
                &Expr::add([number(&self.linear), Expr::mul([number(&w), derivative])]),
                None,
            )
        };
        let gradient = match &self.primitive {
            Primitive::Affine => Expr::integer(0),
            Primitive::Exponential => exp(number(&x)),
            Primitive::NegativeLog if x.is_positive() => number(&-x.recip()),
            Primitive::Entropy if x.is_positive() => Expr::add([log(number(&x)), Expr::integer(1)]),
            Primitive::NegativeLog | Primitive::Entropy => return Ok(None),
            Primitive::Absolute if x.is_zero() => {
                let radius = w.abs();
                return Ok(Some([
                    Some(number(&(&self.linear - &radius))),
                    Some(number(&(&self.linear + radius))),
                ]));
            }
            Primitive::Absolute => number(&x.signum()),
            Primitive::Power {
                exponent,
                one_sided,
            } => {
                if *one_sided && !x.is_positive() {
                    if x.is_negative() {
                        return Ok(None);
                    }
                    let bound = Some(number(&self.linear));
                    return Ok(Some(if w.is_positive() {
                        [None, bound]
                    } else {
                        [bound, None]
                    }));
                }
                Expr::mul([
                    number(&(x.signum() * exponent)),
                    Expr::pow_rational(number(&x.abs()), exponent - BigRational::one())?,
                ])
            }
        };
        let gradient = Some(scale(gradient));
        Ok(Some([gradient.clone(), gradient]))
    }

    pub(super) fn proximal(
        &self,
        point: &BigRational,
        step: &BigRational,
    ) -> Result<Option<Expr>, ConvexError> {
        let shifted = point - step * &self.linear;
        let r = &self.slope * shifted + &self.shift;
        let tau = step * &self.weight * &self.slope * &self.slope;
        let t = match &self.primitive {
            Primitive::Affine => number(&r),
            Primitive::Absolute => number(&(r.signum() * (r.abs() - tau).max(BigRational::zero()))),
            Primitive::Exponential => subtract(
                number(&r),
                product_log(Expr::mul([number(&tau), exp(number(&r))])),
            ),
            Primitive::NegativeLog => Expr::mul([
                number(&BigRational::new(1.into(), 2.into())),
                Expr::add([
                    number(&r),
                    sqrt(number(
                        &(&r * &r + BigRational::from_integer(4.into()) * tau),
                    )),
                ]),
            ]),
            Primitive::Entropy => Expr::mul([
                number(&tau),
                product_log(Expr::mul([
                    number(&tau.recip()),
                    exp(number(&(r / &tau - BigRational::one()))),
                ])),
            ]),
            Primitive::Power { exponent, .. }
                if exponent == &BigRational::from_integer(2.into()) =>
            {
                number(&(r / (BigRational::one() + &tau + &tau)))
            }
            Primitive::Power { .. } => return Ok(None),
        };
        Ok(Some(simplify_full(
            &Expr::mul([
                number(&self.slope.recip()),
                subtract(t, number(&self.shift)),
            ]),
            None,
        )))
    }
}

fn parse(
    expression: Expr,
    variable: &Symbol,
    allowed: &mut BTreeSet<DomainCondition>,
    limits: ConvexLimits,
) -> Result<Option<Univariate>, ConvexError> {
    let mut output = Univariate {
        primitive: Primitive::Affine,
        weight: BigRational::one(),
        slope: BigRational::one(),
        shift: BigRational::zero(),
        linear: BigRational::zero(),
        constant: BigRational::zero(),
    };
    let mut nonlinear = None;
    for term in sum_terms(&expression) {
        symrs_core::check_cancelled()?;
        if let Some((slope, shift)) = affine(term, variable) {
            output.linear += slope;
            output.constant += shift;
        } else if nonlinear.replace(term).is_some() {
            return Ok(None);
        }
    }
    if let Some(term) = nonlinear {
        let (weight, parts) = match term.view() {
            ExprView::Mul(factors) => factors.iter().fold(
                (BigRational::one(), Vec::new()),
                |(mut weight, mut rest), factor| {
                    if let Some(rational) = factor.as_rational() {
                        weight *= rational;
                    } else {
                        rest.push(factor);
                    }
                    (weight, rest)
                },
            ),
            _ => (BigRational::one(), vec![term]),
        };
        let (primitive, argument, weight) = match parts.as_slice() {
            [term] => {
                let Some((primitive, argument, polarity)) = primitive(term, allowed, limits)?
                else {
                    return Ok(None);
                };
                (
                    primitive,
                    argument,
                    weight * BigRational::from_integer(polarity.into()),
                )
            }
            [a, b] if unary(a, "log", "Log") == Some(*b) => {
                mark_log(b, allowed);
                (Primitive::Entropy, *b, weight)
            }
            [a, b] if unary(b, "log", "Log") == Some(*a) => {
                mark_log(a, allowed);
                (Primitive::Entropy, *a, weight)
            }
            _ => return Ok(None),
        };
        let Some((slope, shift)) = affine(argument, variable) else {
            return Ok(None);
        };
        if slope.is_zero() {
            return Ok(None);
        }
        output.primitive = primitive;
        output.weight = weight;
        output.slope = slope;
        output.shift = shift;
    }
    Ok(Some(output))
}

fn primitive<'a>(
    term: &'a Expr,
    allowed: &mut BTreeSet<DomainCondition>,
    limits: ConvexLimits,
) -> Result<Option<(Primitive, &'a Expr, i32)>, ConvexError> {
    if let Some(arg) = unary(term, "exp", "Exp") {
        return Ok(Some((Primitive::Exponential, arg, 1)));
    }
    if let Some(arg) = unary(term, "log", "Log") {
        mark_log(arg, allowed);
        return Ok(Some((Primitive::NegativeLog, arg, -1)));
    }
    if let Some(arg) = unary(term, "abs", "Abs") {
        return Ok(Some((Primitive::Absolute, arg, 1)));
    }
    let (base, exponent) = match term.view() {
        ExprView::Pow { base, exponent } => (base, BigRational::from_integer(exponent.clone())),
        ExprView::RationalPow { base, exponent } => {
            allowed.extend(
                Expr::pow_rational(base.clone(), exponent.clone())?
                    .domain_conditions()
                    .iter()
                    .cloned(),
            );
            (base, exponent.clone())
        }
        _ => return Ok(None),
    };
    if exponent <= BigRational::one() {
        return Ok(None);
    }
    if [exponent.numer(), exponent.denom()]
        .into_iter()
        .any(|part| {
            part.to_usize()
                .is_none_or(|value| value > limits.max_degree)
        })
    {
        return Err(ConvexError::ResourceLimit(ConvexResource::Degree));
    }
    let (argument, one_sided) = if let Some(arg) = unary(base, "abs", "Abs") {
        (arg, false)
    } else if (exponent.denom() % 2u8).is_zero() {
        (base, true)
    } else if (exponent.numer() % 2u8).is_zero() {
        (base, false)
    } else {
        return Ok(None);
    };
    Ok(Some((
        Primitive::Power {
            exponent,
            one_sided,
        },
        argument,
        1,
    )))
}

fn affine(expression: &Expr, variable: &Symbol) -> Option<(BigRational, BigRational)> {
    match expression.view() {
        ExprView::Rational(q) => Some((BigRational::zero(), q.clone())),
        ExprView::Symbol(s) if s == variable => Some((BigRational::one(), BigRational::zero())),
        ExprView::Add(terms) => terms.iter().try_fold(
            (BigRational::zero(), BigRational::zero()),
            |(a, b), term| {
                let (slope, shift) = affine(term, variable)?;
                Some((a + slope, b + shift))
            },
        ),
        ExprView::Mul(factors) => factors.iter().try_fold(
            (BigRational::zero(), BigRational::one()),
            |(a, b), factor| {
                let (slope, shift) = affine(factor, variable)?;
                if !a.is_zero() && !slope.is_zero() {
                    return None;
                }
                Some((a * &shift + &b * slope, b * shift))
            },
        ),
        _ => None,
    }
}

fn sum_terms(expression: &Expr) -> &[Expr] {
    match expression.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(expression),
    }
}

fn unary<'a>(expression: &'a Expr, lower: &str, upper: &str) -> Option<&'a Expr> {
    match expression.view() {
        ExprView::Function {
            function,
            args: [argument],
        } if function.name() == lower || function.name() == upper => Some(argument),
        _ => None,
    }
}

fn mark_log(argument: &Expr, allowed: &mut BTreeSet<DomainCondition>) {
    allowed.insert(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [argument.clone()],
    ));
}

fn number(q: &BigRational) -> Expr {
    Expr::from_normalized_rational(q.clone())
}
fn log(value: Expr) -> Expr {
    Expr::apply("log", [value])
}
fn exp(value: Expr) -> Expr {
    Expr::apply("exp", [value])
}
fn product_log(value: Expr) -> Expr {
    crate::math::product_log(value).expect("closed form uses a positive real argument")
}

pub(super) fn absolute(value: Expr) -> Expr {
    sqrt(square(value))
}
