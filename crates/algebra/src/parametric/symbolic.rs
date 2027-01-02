//! Sparse univariate arithmetic with opaque expression coefficients.
//! The caller selects the indeterminate, zero test and generalized powers.

use std::collections::{BTreeMap, HashSet};
use std::ops::{Add, Sub};
use symrs_core::TryFold;

use symrs_core::{Cancelled, Expr, ExprView, Symbol, check_cancelled};
use thiserror::Error;

use crate::polynomial::ExprLowerer;
use crate::series::pow_by;

type Terms<D> = BTreeMap<D, Expr>;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ExpansionError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("not a polynomial in the selected variable")]
    NotPolynomial,
    #[error("symbolic expansion budget exhausted")]
    Limit,
    #[error("symbolic degree overflow")]
    DegreeOverflow,
    #[error("division by the zero polynomial")]
    ZeroDivisor,
}

/// Operations on formal coefficient expressions. Work counts visited nodes,
/// coefficient products and division updates, not the degree of a monomial.
#[derive(Clone, Copy)]
pub struct SymbolicExpansion<'a> {
    variable: &'a Symbol,
    is_variable: fn(&Expr, &Symbol) -> bool,
    zero: fn(&Expr) -> bool,
    work: usize,
    bits: u64,
}

impl<'a> SymbolicExpansion<'a> {
    pub fn new(
        variable: &'a Symbol,
        is_variable: fn(&Expr, &Symbol) -> bool,
        zero: fn(&Expr) -> bool,
    ) -> Self {
        Self {
            variable,
            is_variable,
            zero,
            work: usize::MAX,
            bits: u64::MAX,
        }
    }

    #[must_use]
    pub const fn with_work(mut self, work: usize) -> Self {
        self.work = work;
        self
    }

    #[must_use]
    pub const fn with_coefficient_bits(mut self, bits: u64) -> Self {
        self.bits = bits;
        self
    }

    /// Expand without allowing variable-dependent denominators.
    pub fn polynomial(self, expr: &Expr) -> Result<Terms<usize>, ExpansionError> {
        self.expand(expr, variable_power)
    }

    /// Generalized powers are atoms; multiplication adds their symbolic degrees.
    pub fn generalized(
        self,
        expr: &Expr,
        degree: fn(&Expr, &Symbol) -> Option<Expr>,
    ) -> Result<Terms<Expr>, ExpansionError> {
        self.expand(expr, degree)
    }

    /// Permit rational inputs only when the denominator divides exactly.
    pub fn together(self, expr: &Expr) -> Result<Terms<usize>, ExpansionError> {
        let mut ring = Ring {
            config: self,
            dependent: self.dependencies(expr)?,
            degree: variable_power,
            fractions: true,
        };
        let Fraction { mut num, den } = ring.lower(expr)?;
        let Some(mut den) = den else {
            self.prune(&mut num);
            return Ok(num);
        };
        self.prune(&mut den);
        let quotient = ring.config.divide(&mut num, &den)?;
        if num.is_empty() {
            Ok(quotient)
        } else {
            Err(ExpansionError::NotPolynomial)
        }
    }

    pub fn div_rem(mut self, p: &Expr, q: &Expr) -> Result<(Expr, Expr), ExpansionError> {
        let mut remainder = self.polynomial(p)?;
        let divisor = self.polynomial(q)?;
        let quotient = self.divide(&mut remainder, &divisor)?;
        let quotient = self.expression(quotient).with_conditions(
            p.domain_conditions()
                .iter()
                .chain(q.domain_conditions())
                .cloned(),
        );
        let remainder = self
            .expression(remainder)
            .with_conditions(quotient.domain_conditions().iter().cloned());
        Ok((quotient, remainder))
    }

    pub fn expression(self, terms: Terms<usize>) -> Expr {
        let x = Expr::from(self.variable.clone());
        Expr::add(terms.into_iter().map(|(degree, coefficient)| {
            if degree == 0 {
                coefficient
            } else {
                Expr::mul([
                    coefficient,
                    Expr::pow(x.clone(), degree).expect("positive degree"),
                ])
            }
        }))
    }

    fn dependencies(&self, expr: &Expr) -> Result<HashSet<usize>, Cancelled> {
        dependent_nodes(expr, |node| (self.is_variable)(node, self.variable))
    }

    fn expand<D: Degree>(
        self,
        expr: &Expr,
        degree: fn(&Expr, &Symbol) -> Option<D>,
    ) -> Result<Terms<D>, ExpansionError> {
        let mut result = Ring {
            config: self,
            dependent: self.dependencies(expr)?,
            degree,
            fractions: false,
        }
        .lower(expr)?
        .num;
        self.prune(&mut result);
        Ok(result)
    }

    fn prune<D: Ord>(&self, terms: &mut Terms<D>) {
        terms.retain(|_, value| !(self.zero)(value));
    }

    fn divide(
        &mut self,
        remainder: &mut Terms<usize>,
        divisor: &Terms<usize>,
    ) -> Result<Terms<usize>, ExpansionError> {
        let (_, leading) = divisor
            .last_key_value()
            .ok_or(ExpansionError::ZeroDivisor)?;
        let inverse = Expr::pow(leading.clone(), -1).map_err(|_| ExpansionError::ZeroDivisor)?;
        let bits = self.bits;
        let quotient = divide_sparse(
            remainder,
            divisor,
            |value| {
                self.spend(divisor.len())?;
                if (self.zero)(&value) {
                    return Ok(None);
                }
                multiply(&value, &inverse, bits).map(Some)
            },
            |terms, degree, scale, value| {
                insert(terms, degree, -multiply(scale, value, bits)?);
                Ok(())
            },
        )?;
        self.prune(remainder);
        Ok(quotient)
    }

    fn spend(&mut self, cost: usize) -> Result<(), ExpansionError> {
        check_cancelled()?;
        self.work = self.work.checked_sub(cost).ok_or(ExpansionError::Limit)?;
        Ok(())
    }

    fn mul<D: Degree>(
        &mut self,
        lhs: &Terms<D>,
        rhs: &Terms<D>,
    ) -> Result<Terms<D>, ExpansionError> {
        self.spend(
            lhs.len()
                .checked_mul(rhs.len())
                .ok_or(ExpansionError::Limit)?,
        )?;
        let mut result = Terms::new();
        for (i, a) in lhs {
            for (j, b) in rhs {
                check_cancelled()?;
                insert(&mut result, i.sum(j)?, multiply(a, b, self.bits)?);
            }
        }
        Ok(result)
    }

    fn scale<D: Degree>(
        &mut self,
        num: Terms<D>,
        den: &Option<Terms<D>>,
    ) -> Result<Terms<D>, ExpansionError> {
        match den {
            Some(other) => self.mul(&num, other),
            None => Ok(num),
        }
    }

    fn denominator<D: Degree>(
        &mut self,
        a: Option<Terms<D>>,
        b: Option<Terms<D>>,
    ) -> Result<Option<Terms<D>>, ExpansionError> {
        match (a, b) {
            (Some(a), Some(b)) => self.mul(&a, &b).map(Some),
            (a, b) => Ok(a.or(b)),
        }
    }
}

fn variable_power(expr: &Expr, x: &Symbol) -> Option<usize> {
    (expr.as_symbol() == Some(x)).then_some(1)
}

trait Degree: Clone + Ord {
    fn zero() -> Self;
    fn sum(&self, rhs: &Self) -> Result<Self, ExpansionError>;
}

impl Degree for usize {
    fn zero() -> Self {
        0
    }
    fn sum(&self, rhs: &Self) -> Result<Self, ExpansionError> {
        self.checked_add(*rhs).ok_or(ExpansionError::DegreeOverflow)
    }
}

impl Degree for Expr {
    fn zero() -> Self {
        Expr::integer(0)
    }
    fn sum(&self, rhs: &Self) -> Result<Self, ExpansionError> {
        Ok(self + rhs)
    }
}

#[derive(Clone)]
struct Fraction<D> {
    num: Terms<D>,
    // None represents one: ordinary polynomials incur no denominator work.
    den: Option<Terms<D>>,
}

struct Ring<'a, D> {
    config: SymbolicExpansion<'a>,
    dependent: HashSet<usize>,
    degree: fn(&Expr, &Symbol) -> Option<D>,
    fractions: bool,
}

impl<D: Degree> ExprLowerer for Ring<'_, D> {
    type Value = Fraction<D>;
    type Error = ExpansionError;
    type Power = usize;
    const SIGNED_POWERS: bool = true;

    fn atom(&mut self, node: &Expr) -> Result<Option<Self::Value>, Self::Error> {
        self.config.spend(1)?;
        let x = self.config.variable;
        let mut num = Terms::new();
        if let Some(power) = (self.degree)(node, x) {
            num.insert(power, Expr::integer(1));
        } else if !self.dependent.contains(&node.value_node_id()) {
            insert(&mut num, D::zero(), node.clone());
        } else {
            return Ok(None);
        }
        Ok(Some(Fraction { num, den: None }))
    }

    fn unsupported(&self, _: &Expr) -> Self::Error {
        ExpansionError::NotPolynomial
    }
    fn overflow(&self, _: &Expr) -> Self::Error {
        ExpansionError::DegreeOverflow
    }

    fn sum(&mut self, terms: Vec<Self::Value>) -> Result<Self::Value, Self::Error> {
        let mut result = Fraction {
            num: Terms::new(),
            den: None,
        };
        for term in terms {
            result.num = self.config.scale(result.num, &term.den)?;
            for (d, value) in self.config.scale(term.num, &result.den)? {
                check_cancelled()?;
                insert(&mut result.num, d, value);
            }
            result.den = self.config.denominator(result.den, term.den)?;
        }
        Ok(result)
    }

    fn product(&mut self, factors: Vec<Self::Value>) -> Result<Self::Value, Self::Error> {
        let mut factors = factors.into_iter();
        let mut result = factors.next().expect("nonempty product");
        for factor in factors {
            result.num = self.config.mul(&result.num, &factor.num)?;
            result.den = self.config.denominator(result.den, factor.den)?;
        }
        Ok(result)
    }

    fn power(
        &mut self,
        base: Self::Value,
        n: usize,
        inverse: bool,
    ) -> Result<Self::Value, Self::Error> {
        if inverse && !self.fractions {
            return Err(ExpansionError::NotPolynomial);
        }
        let one = || Terms::from([(D::zero(), Expr::integer(1))]);
        let mut raise = |terms| pow_by(one(), terms, n, |a, b| self.config.mul(a, b));
        let num = raise(base.num)?;
        let den = base.den.map(raise).transpose()?;
        if inverse {
            Ok(Fraction {
                num: den.unwrap_or_else(one),
                den: Some(num),
            })
        } else {
            Ok(Fraction { num, den })
        }
    }
}

fn insert<D: Ord>(terms: &mut Terms<D>, degree: D, value: Expr) {
    let value = match terms.remove(&degree) {
        Some(previous) => previous + value,
        None => value,
    };
    if !value.is_zero() {
        terms.insert(degree, value);
    }
}

fn multiply(a: &Expr, b: &Expr, bits: u64) -> Result<Expr, ExpansionError> {
    if rational_factor_bits(a).saturating_add(rational_factor_bits(b)) > bits {
        return Err(ExpansionError::Limit);
    }
    Ok(a * b)
}

fn rational_factor_bits(expr: &Expr) -> u64 {
    let rational = match expr.view() {
        ExprView::Mul(factors) => factors.iter().find_map(Expr::as_rational),
        _ => expr.as_rational(),
    };
    rational.map_or(0, |value| value.numer().bits().max(value.denom().bits()))
}

/// Cancel one leading term per iteration. Removing the pivot explicitly also
/// works for opaque coefficients whose inverses need not simplify syntactically.
pub(super) fn divide_sparse<D, C, E>(
    remainder: &mut BTreeMap<D, C>,
    divisor: &BTreeMap<D, C>,
    mut quotient_term: impl FnMut(C) -> Result<Option<C>, E>,
    mut subtract_product: impl FnMut(&mut BTreeMap<D, C>, D, &C, &C) -> Result<(), E>,
) -> Result<BTreeMap<D, C>, E>
where
    D: Copy + Ord + Add<Output = D> + Sub<Output = D>,
    E: From<Cancelled>,
{
    let (&degree, _) = divisor.last_key_value().expect("validated divisor");
    let mut quotient = BTreeMap::new();
    while let Some((&current, _)) = remainder.last_key_value()
        && current >= degree
    {
        check_cancelled()?;
        let (_, value) = remainder.pop_last().expect("nonempty remainder");
        let Some(factor) = quotient_term(value)? else {
            continue;
        };
        let shift = current - degree;
        for (&power, coefficient) in divisor.range(..degree) {
            check_cancelled()?;
            // power < degree, so power + shift < current.
            subtract_product(remainder, power + shift, &factor, coefficient)?;
        }
        quotient.insert(shift, factor);
    }
    Ok(quotient)
}

/// Mark value nodes that contain an indeterminate once, rather than rescanning
/// the entire subtree for every candidate coefficient. The index is local to
/// the borrowed expression; guards are not value edges.
pub(super) fn dependent_nodes(
    expr: &Expr,
    matches: impl Fn(&Expr) -> bool,
) -> Result<HashSet<usize>, Cancelled> {
    struct Mark<F> {
        matches: F,
        nodes: HashSet<usize>,
    }
    impl<F: Fn(&Expr) -> bool> TryFold for Mark<F> {
        type Output = bool;
        type Error = Cancelled;
        fn fold(&mut self, node: &Expr, children: Vec<bool>) -> Result<bool, Cancelled> {
            let dependent = (self.matches)(node) || children.contains(&true);
            if dependent {
                self.nodes.insert(node.value_node_id());
            }
            Ok(dependent)
        }
    }
    let mut mark = Mark {
        matches,
        nodes: HashSet::new(),
    };
    mark.try_fold(expr)?;
    Ok(mark.nodes)
}
