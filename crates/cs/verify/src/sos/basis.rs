use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::solving::linear_program::{
    LinearProgramError, LinearProgramOutcome, StandardFormLinearProgram,
};
use symrs::{Expr, Polynomial, Symbol};

use crate::polynomial::Work;

use super::{Result, SosError};

pub(super) fn validate_variables(variables: &[Symbol]) -> Result<()> {
    if variables.len() > 12 {
        return Err(SosError::Input("at most twelve variables are supported"));
    }
    if variables.iter().collect::<BTreeSet<_>>().len() != variables.len() {
        return Err(SosError::Input("variables must be distinct"));
    }
    Ok(())
}

pub(super) fn validate_polynomial(polynomial: &Polynomial, work: &mut Work) -> Result<()> {
    work.validate(polynomial)?;
    let variables = polynomial.variables();
    if variables.windows(2).any(|pair| pair[0] >= pair[1])
        || polynomial
            .terms()
            .any(|(powers, c)| powers.len() != variables.len() || c.is_zero())
    {
        return Err(SosError::Input("malformed sparse polynomial"));
    }
    if polynomial.terms().any(|(_, c)| !c.denom().is_positive()) {
        return Err(SosError::Input("rational denominators must be positive"));
    }
    Ok(())
}

pub(super) type Terms = BTreeMap<Vec<u32>, BigRational>;

pub(super) fn degree(terms: &Terms) -> u32 {
    terms
        .keys()
        .map(|powers| powers.iter().sum())
        .max()
        .unwrap_or(0)
}

pub(super) fn polynomial_degree(p: &Polynomial) -> u32 {
    p.terms()
        .map(|(powers, _)| powers.iter().sum())
        .max()
        .unwrap_or(0)
}

pub(super) fn terms_in(polynomial: &Polynomial, variables: &[Symbol]) -> Terms {
    let indices: Vec<_> = polynomial
        .variables()
        .iter()
        .map(|variable| {
            variables
                .iter()
                .position(|v| v == variable)
                .expect("validated ring")
        })
        .collect();
    polynomial
        .terms()
        .map(|(powers, coefficient)| {
            let mut lifted = vec![0; variables.len()];
            for (&index, &power) in indices.iter().zip(powers) {
                lifted[index] = power;
            }
            (lifted, coefficient.clone())
        })
        .collect()
}

pub(super) fn polynomial_from_terms(variables: &[Symbol], terms: Terms) -> Polynomial {
    let expression = Expr::add(terms.into_iter().filter(|(_, c)| !c.is_zero()).map(
        |(powers, coefficient)| {
            assert_eq!(powers.len(), variables.len());
            Expr::mul(
                std::iter::once(Expr::from_normalized_rational(coefficient)).chain(
                    variables
                        .iter()
                        .zip(powers)
                        .filter(|(_, p)| *p != 0)
                        .map(|(s, p)| {
                            Expr::pow(Expr::symbol(s.name()), p).expect("positive integer power")
                        }),
                ),
            )
        },
    ));
    Polynomial::from_expr(&expression).expect("exact polynomial constructed from monomials")
}

pub(super) fn add_powers(lhs: &[u32], rhs: &[u32]) -> Vec<u32> {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter().zip(rhs).map(|(&a, &b)| a + b).collect()
}

pub(super) fn bounded(
    arity: usize,
    minimum: u32,
    maximum: u32,
    limit: usize,
    work: &mut Work,
) -> Result<Vec<Vec<u32>>> {
    enumerate(
        &vec![0; arity],
        &vec![maximum; arity],
        minimum,
        maximum,
        work,
        |_, _| Ok(true),
        limit,
    )
}

pub(super) fn newton(target: &Terms, limit: usize, work: &mut Work) -> Result<Vec<Vec<u32>>> {
    let Some(first) = target.keys().next() else {
        return Ok(Vec::new());
    };
    let mut lower = first.clone();
    let mut upper = first.clone();
    let mut minimum = u32::MAX;
    let mut maximum = 0;
    let support: BTreeSet<_> = target.keys().collect();
    for powers in &support {
        let total = powers.iter().sum();
        minimum = minimum.min(total);
        maximum = maximum.max(total);
        for ((lo, hi), &p) in lower.iter_mut().zip(&mut upper).zip(*powers) {
            *lo = (*lo).min(p);
            *hi = (*hi).max(p);
        }
    }
    for p in &mut lower {
        *p = p.div_ceil(2);
    }
    for p in &mut upper {
        *p /= 2;
    }
    let mut matrix = vec![vec![BigRational::one(); support.len()]];
    matrix.extend((0..lower.len()).map(|i| support.iter().map(|p| rational(p[i])).collect()));
    enumerate(
        &lower,
        &upper,
        minimum.div_ceil(2),
        maximum / 2,
        work,
        |powers, work| {
            let doubled = add_powers(powers, powers);
            if support.contains(&doubled) {
                return Ok(true);
            }
            work.charge(matrix.len() * support.len())?;
            let rhs = std::iter::once(BigRational::one())
                .chain(doubled.into_iter().map(rational))
                .collect();
            let lp = StandardFormLinearProgram::new(
                matrix.clone(),
                rhs,
                vec![BigRational::zero(); support.len()],
            )
            .expect("convex combination has rectangular dimensions");
            match lp.solve() {
                Ok(LinearProgramOutcome::Optimal(_)) => Ok(true),
                Ok(LinearProgramOutcome::Infeasible(_)) => Ok(false),
                Ok(LinearProgramOutcome::Unbounded(_)) => unreachable!("zero objective is bounded"),
                Err(e @ LinearProgramError::ResourceLimit { .. }) => {
                    Err(SosError::NewtonPolytope(e))
                }
                Err(e) => panic!("internal Newton-polytope LP error: {e}"),
            }
        },
        limit,
    )
}

fn enumerate(
    lower: &[u32],
    upper: &[u32],
    minimum: u32,
    maximum: u32,
    work: &mut Work,
    mut keep: impl FnMut(&[u32], &mut Work) -> Result<bool>,
    limit: usize,
) -> Result<Vec<Vec<u32>>> {
    struct Search<'a, F> {
        lower: &'a [u32],
        upper: &'a [u32],
        minimum: u32,
        keep: F,
        limit: usize,
        result: Vec<Vec<u32>>,
    }
    impl<F: FnMut(&[u32], &mut Work) -> Result<bool>> Search<'_, F> {
        fn visit(
            &mut self,
            remaining: u32,
            path: &mut Vec<u32>,
            minimum: u32,
            work: &mut Work,
        ) -> Result<()> {
            work.charge(1)?;
            let i = path.len();
            if i == self.lower.len() {
                if minimum == 0 && (self.keep)(path, work)? {
                    if self.result.len() == self.limit {
                        return Err(SosError::ColumnLimit(self.limit));
                    }
                    self.result.push(path.clone());
                }
                return Ok(());
            }
            for exponent in self.lower[i]..=self.upper[i].min(remaining) {
                path.push(exponent);
                self.visit(
                    remaining - exponent,
                    path,
                    minimum.saturating_sub(exponent),
                    work,
                )?;
                path.pop();
            }
            Ok(())
        }
    }
    if minimum > maximum {
        return Ok(Vec::new());
    }
    let mut search = Search {
        lower,
        upper,
        minimum,
        keep: &mut keep,
        limit,
        result: Vec::new(),
    };
    search.visit(
        maximum,
        &mut Vec::with_capacity(lower.len()),
        search.minimum,
        work,
    )?;
    Ok(search.result)
}

pub(super) fn rational(value: u32) -> BigRational {
    BigRational::from_integer(value.into())
}
