use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs_algebra::extension::{AlgExtElem, AlgebraicExtension, ExtPoly, ExtensionError};

use super::local::{Infinity, Pole, Singularities, discriminant, rational_sqrt};
use super::rational::Rat;
use super::symmetric::{polynomial_solution, riccati_polynomial};
use super::{KovacicCase, KovacicError, ratio};

struct Choice {
    theta: Rat,
    residue: AlgExtElem,
}

pub(super) struct Witness {
    pub(super) case: KovacicCase,
    pub(super) field: AlgebraicExtension,
    pub(super) polynomial: Vec<Rat>,
}

impl Witness {
    fn new(case: KovacicCase, field: &AlgebraicExtension, polynomial: Vec<Rat>) -> Self {
        Self {
            case,
            field: field.clone(),
            polynomial,
        }
    }
}

pub(super) fn solve(sites: &Singularities) -> Result<Option<Witness>, KovacicError> {
    if let Some(witness) = case_one(sites)? {
        return Ok(Some(witness));
    }
    if let Some(polynomial) = case_two(sites)? {
        return Ok(Some(Witness::new(
            KovacicCase::QuadraticRiccati,
            sites.field(),
            polynomial,
        )));
    }
    for n in [4, 6, 12] {
        if let Some(polynomial) = case_three(sites, n)? {
            return Ok(Some(Witness::new(
                KovacicCase::FiniteGroup { symmetric_power: n },
                sites.field(),
                polynomial,
            )));
        }
    }
    Ok(None)
}

fn case_one(sites: &Singularities) -> Result<Option<Witness>, KovacicError> {
    if sites
        .poles()
        .iter()
        .any(|pole| pole.order() > 2 && pole.order() % 2 == 1)
        || matches!(sites.infinity(), Infinity::Irregular { order, .. } if order % 2 != 0)
    {
        return Ok(None);
    }
    let mut radicands = sites
        .poles()
        .iter()
        .map(|pole| match pole.order() {
            1 => Ok(pole.leading()[0].field().one()),
            2 => discriminant(&pole.leading()[0]),
            _ => Ok(pole.leading()[0].clone()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    radicands.push(match sites.infinity() {
        Infinity::Regular(c) => discriminant(c)?,
        Infinity::Irregular { leading, .. } => leading[0].clone(),
    });
    let (sites, roots) = sites.with_square_roots(radicands)?;
    let (root_at_infinity, roots) = roots.split_last().expect("infinity radicand");
    let local = sites
        .poles()
        .iter()
        .zip(roots)
        .map(|(pole, root)| case_one_finite(pole, root))
        .collect::<Result<Vec<_>, _>>()?;
    let infinity = case_one_infinity(sites.infinity(), root_at_infinity)?;
    let solution = search(&sites, 1, &local, &infinity)?;
    Ok(solution.map(|p| Witness::new(KovacicCase::RationalRiccati, sites.field(), p)))
}

fn case_one_finite(pole: &Pole, root: &AlgExtElem) -> Result<Vec<Choice>, KovacicError> {
    if pole.order() == 1 {
        return Ok(vec![finite_choice(pole, vec![root.field().one()])?]);
    }
    signs(root)
        .into_iter()
        .map(|sign| {
            let coefficients = if pole.order() == 2 {
                vec![indicial_root(&sign)?]
            } else {
                let k =
                    i64::try_from(pole.order() / 2).map_err(|_| KovacicError::DegreeOverflow)?;
                square_series(pole.leading(), &sign, -k)?
            };
            finite_choice(pole, coefficients)
        })
        .collect()
}

fn case_one_infinity(infinity: &Infinity, root: &AlgExtElem) -> Result<Vec<Choice>, KovacicError> {
    let field = root.field();
    signs(root)
        .into_iter()
        .map(|sign| match infinity {
            Infinity::Regular(_) => Ok(infinity_choice(indicial_root(&sign)?)),
            Infinity::Irregular { order, leading } => {
                let terms = square_series(leading, &sign, -order / 2)?;
                let (last, polynomial) = terms.split_last().expect("infinity residue");
                let theta = Rat::from_poly(
                    field,
                    ExtPoly::new(field, polynomial.iter().rev().cloned().collect())?,
                );
                Ok(Choice {
                    theta,
                    residue: last.clone(),
                })
            }
        })
        .collect()
}

fn case_two(sites: &Singularities) -> Result<Option<Vec<Rat>>, KovacicError> {
    let field = sites.field();
    let exponent_options = |leading: &AlgExtElem| -> Result<Vec<BigRational>, KovacicError> {
        let mut exponents = vec![ratio(1, 1)];
        if let Some(root) = rational_sqrt(&discriminant(leading)?)
            && !root.is_zero()
            && (&root * ratio(2, 1)).is_integer()
        {
            exponents.extend([ratio(1, 1) + &root, ratio(1, 1) - &root]);
        }
        Ok(exponents)
    };
    let local = sites
        .poles()
        .iter()
        .map(|pole| {
            let exponents = match pole.order() {
                1 => vec![ratio(2, 1)],
                2 => exponent_options(&pole.leading()[0])?,
                order => vec![BigRational::new(order.into(), 2.into())],
            };
            exponents
                .into_iter()
                .map(|value| finite_choice(pole, vec![field.from_rational(value)]))
                .collect()
        })
        .collect::<Result<Vec<Vec<_>>, _>>()?;
    let exponents = match sites.infinity() {
        Infinity::Regular(leading) => exponent_options(leading)?,
        Infinity::Irregular { order, .. } => vec![ratio(*order, 2)],
    };
    let infinity = exponents
        .into_iter()
        .map(|value| infinity_choice(field.from_rational(value)))
        .collect::<Vec<_>>();
    search(sites, 2, &local, &infinity)
}

fn case_three(sites: &Singularities, n: usize) -> Result<Option<Vec<Rat>>, KovacicError> {
    let Infinity::Regular(infinity) = sites.infinity() else {
        return Ok(None);
    };
    if sites.poles().iter().any(|pole| pole.order() != 2) {
        return Ok(None);
    }
    let field = sites.field();
    // A finite group has finite local monodromy. The symmetric power has
    // indicial roots (n−j)α+jβ, with α+β=1 and rational α−β.
    let exponent_options = |leading: &AlgExtElem| -> Result<Option<Vec<AlgExtElem>>, KovacicError> {
        let Some(root) = rational_sqrt(&discriminant(leading)?) else {
            return Ok(None);
        };
        let half = i64::try_from(n / 2).expect("fixed symmetric power");
        let mid = ratio(half, 1);
        if root.is_zero() {
            return Ok(Some(vec![field.from_rational(mid)]));
        }
        Ok(Some(
            (-half..=half)
                .map(|j| field.from_rational(&mid + &root * ratio(j, 1)))
                .collect(),
        ))
    };
    let Some(infinity) = exponent_options(infinity)? else {
        return Ok(None);
    };
    let infinity = infinity
        .into_iter()
        .map(infinity_choice)
        .collect::<Vec<_>>();
    let mut local = Vec::with_capacity(sites.poles().len());
    for pole in sites.poles() {
        let Some(options) = exponent_options(&pole.leading()[0])? else {
            return Ok(None);
        };
        local.push(
            options
                .into_iter()
                .map(|value| finite_choice(pole, vec![value]))
                .collect::<Result<_, _>>()?,
        );
    }
    search(sites, n, &local, &infinity)
}

fn search(
    problem: &Singularities,
    n: usize,
    local: &[Vec<Choice>],
    infinity: &[Choice],
) -> Result<Option<Vec<Rat>>, KovacicError> {
    for choice in infinity {
        if let Some(polynomial) = enumerate(
            problem,
            n,
            local,
            &choice.residue,
            &choice.theta,
            &mut Vec::with_capacity(local.len()),
        )? {
            return Ok(Some(polynomial));
        }
    }
    Ok(None)
}

fn enumerate<'a>(
    problem: &Singularities,
    n: usize,
    sites: &'a [Vec<Choice>],
    degree: &AlgExtElem,
    infinity: &Rat,
    chosen: &mut Vec<&'a Rat>,
) -> Result<Option<Vec<Rat>>, KovacicError> {
    if let Some((site, rest)) = sites.split_first() {
        for choice in site {
            chosen.push(&choice.theta);
            let trial = enumerate(
                problem,
                n,
                rest,
                &degree.sub(&choice.residue)?,
                infinity,
                chosen,
            )?;
            chosen.pop();
            if trial.is_some() {
                return Ok(trial);
            }
        }
        return Ok(None);
    }
    let Some(degree) = degree
        .as_rational()
        .filter(|d| d.is_integer() && !d.is_negative())
    else {
        return Ok(None);
    };
    let degree = degree
        .to_integer()
        .to_usize()
        .filter(|&d| d < usize::MAX)
        .ok_or(KovacicError::DegreeOverflow)?;
    let theta = chosen
        .iter()
        .try_fold(infinity.clone(), |theta, site| theta.add(site))?;
    let r = problem.potential();
    let field = problem.field();
    let Some(p) = polynomial_solution(field, r, &theta, n, degree)? else {
        return Ok(None);
    };
    let lambda = theta.add(&Rat::new(p.derivative(), p)?)?;
    Ok(Some(riccati_polynomial(field, r, &lambda, n)?))
}

fn finite_choice(pole: &Pole, coefficients: Vec<AlgExtElem>) -> Result<Choice, KovacicError> {
    let theta = pole.principal_part(&coefficients)?;
    let residue = coefficients
        .last()
        .expect("principal part includes residue")
        .clone();
    Ok(Choice { theta, residue })
}

fn infinity_choice(residue: AlgExtElem) -> Choice {
    Choice {
        theta: Rat::zero(residue.field()),
        residue,
    }
}

fn indicial_root(delta: &AlgExtElem) -> Result<AlgExtElem, ExtensionError> {
    delta
        .add(&delta.field().one())?
        .mul(&delta.field().from_rational(ratio(1, 2)))
}

fn signs(root: &AlgExtElem) -> Vec<AlgExtElem> {
    if root.is_zero() {
        vec![root.clone()]
    } else {
        vec![root.clone(), root.neg()]
    }
}

fn square_series(
    source: &[AlgExtElem],
    root: &AlgExtElem,
    top_power: i64,
) -> Result<Vec<AlgExtElem>, ExtensionError> {
    let field = root.field();
    let inverse = root.mul(&field.from_rational(ratio(2, 1)))?.inverse()?;
    let mut coefficients = vec![root.clone()];
    for (j, value) in source.iter().enumerate().skip(1) {
        let mut remainder = (1..j).try_fold(value.clone(), |a, k| {
            a.sub(&coefficients[k].mul(&coefficients[j - k])?)
        })?;
        if j == source.len() - 1 {
            // The first derivative term enters exactly at the residue-matching order.
            remainder = remainder.sub(&root.mul(&field.from_rational(ratio(top_power, 1)))?)?;
        }
        coefficients.push(remainder.mul(&inverse)?);
    }
    Ok(coefficients)
}
