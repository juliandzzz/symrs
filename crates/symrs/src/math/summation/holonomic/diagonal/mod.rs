//! Rational and quadratic-algebraic diagonals by residue creative telescoping.

mod expansion;
mod macaulay;
mod multivariate;
#[cfg(test)]
mod tests;

pub use multivariate::{
    MultivariateDiagonalCertificate, diagonal_multivariate, diagonal_multivariate_certificate,
};

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::RationalFunctionMatrix;
use symrs_algebra::linear::CanonicalRing;
use symrs_algebra::series::product_coefficient;

use crate::math::rational_function::RationalFunction as Rat;
use crate::{Expr, Polynomial, Symbol};

use super::super::ore::DifferentialOreOperator;
use super::closure::clear_denominators;
use super::series::HolonomicFunction;
use super::support::{HolonomicError, HolonomicLimits, check_storage, integer};

/// Extracts `sum_n [x^n y^n] F(x,y) x^n` for a rational `F` regular at the origin.
pub fn diagonal(
    f: &Rat,
    x: &Symbol,
    y: &Symbol,
    limits: HolonomicLimits,
) -> Result<HolonomicFunction, HolonomicError> {
    extract_diagonal(f, None, BigRational::one(), x, y, limits)
}

/// Extracts the diagonal of `F(x,y) sqrt(C(x,y))`, with the positive branch at the origin.
///
/// Both rational inputs must be regular at the origin. The constant term of
/// `C` must be a positive rational square; the radicand is normalized to
/// constant term one and the diagonal is scaled by its exact square root.
pub fn diagonal_square_root(
    f: &Rat,
    radicand: &Rat,
    x: &Symbol,
    y: &Symbol,
    limits: HolonomicLimits,
) -> Result<HolonomicFunction, HolonomicError> {
    let constant = rational_constant(radicand)?;
    let scale = rational_square_root(&constant).ok_or(HolonomicError::InvalidAlgebraicBranch)?;
    let normalized = radicand.div(&Rat::from_rational(constant))?;
    extract_diagonal(f, Some(&normalized), scale, x, y, limits)
}

fn extract_diagonal(
    f: &Rat,
    radicand: Option<&Rat>,
    scaling: BigRational,
    x: &Symbol,
    y: &Symbol,
    limits: HolonomicLimits,
) -> Result<HolonomicFunction, HolonomicError> {
    crate::check_cancelled()?;
    if x == y {
        return Err(HolonomicError::InvalidAnnihilator);
    }
    let expansion = BivariateExpansion::new(f, x, y, limits)?;
    let radical = radicand
        .map(|c| BivariateExpansion::new(c, x, y, limits))
        .transpose()?;
    if radical
        .as_ref()
        .is_some_and(|c| !c.value_at_origin().is_one())
    {
        return Err(HolonomicError::InvalidAlgebraicBranch);
    }
    let t = Rat::variable(x.clone());
    let z = Rat::variable(y.clone());
    let substitution = HashMap::from([(x.clone(), t.div(&z)?)]);
    let integrand = f.substitute(&substitution)?.div(&z)?;
    let radicand = radicand
        .map(|value| value.substitute(&substitution))
        .transpose()?;
    let problem = ResidueProblem { x, y, limits };
    let operator = problem.telescope(&integrand, radicand.as_ref())?;
    HolonomicFunction::from_taylor(operator, BigRational::zero(), limits, |count| {
        limits.check_matrix(count, count)?;
        check_storage::<BigRational>(count * count)?;
        let values = expansion.coefficients(count)?;
        let Some(radical) = radical else {
            return Ok(values
                .into_iter()
                .enumerate()
                .map(|(i, mut row)| &scaling * std::mem::take(&mut row[i]))
                .collect());
        };
        if count == 0 {
            return Ok(Vec::new());
        }
        limits.check_matrix(count.checked_pow(3).ok_or(HolonomicError::SizeOverflow)?, 1)?;
        let root = square_root(radical.coefficients(count)?, limits)?;
        (0..count)
            .map(|n| {
                crate::check_cancelled()?;
                let mut coefficient = BigRational::zero();
                for (left, right) in values[..=n].iter().zip(root[..=n].iter().rev()) {
                    coefficient += product_coefficient(left, right, n, &CanonicalRing)?;
                }
                Ok(&scaling * coefficient)
            })
            .collect()
    })
}

fn rational_constant(value: &Rat) -> Result<BigRational, HolonomicError> {
    let denominator = constant_term(value.denominator());
    if denominator.is_zero() {
        return Err(HolonomicError::NonOrdinaryPoint);
    }
    Ok(constant_term(value.numerator()) / denominator)
}

fn constant_term(polynomial: &Polynomial) -> BigRational {
    polynomial
        .terms()
        .find(|(exponents, _)| exponents.iter().all(|exponent| *exponent == 0))
        .map_or_else(BigRational::zero, |(_, coefficient)| coefficient.clone())
}

fn rational_square_root(value: &BigRational) -> Option<BigRational> {
    if value.is_negative() {
        return None;
    }
    let numerator = value.numer().sqrt();
    let denominator = value.denom().sqrt();
    if &numerator * &numerator != *value.numer() || &denominator * &denominator != *value.denom() {
        return None;
    }
    Some(BigRational::new(numerator, denominator))
}

struct ResidueProblem<'a> {
    x: &'a Symbol,
    y: &'a Symbol,
    limits: HolonomicLimits,
}

impl ResidueProblem<'_> {
    fn telescope(
        &self,
        integrand: &Rat,
        radicand: Option<&Rat>,
    ) -> Result<DifferentialOreOperator, HolonomicError> {
        let initial_den = Rat::from_polynomial(integrand.denominator().clone());
        let initial_num = Rat::from_polynomial(integrand.numerator().clone());
        let (num, den, dx_log, dy_log, infinity) = if let Some(radical) = radicand {
            let a = Rat::from_polynomial(radical.numerator().clone());
            let b = Rat::from_polynomial(radical.denominator().clone());
            let correction = |variable| {
                let ax = derivative(a.numerator(), variable, self.x, self.y, self.limits)?;
                let bx = derivative(b.numerator(), variable, self.x, self.y, self.limits)?;
                Ok::<_, HolonomicError>(
                    ax.mul(&b)?
                        .sub(&bx.mul(&a)?)?
                        .mul(&initial_den)?
                        .div(&Rat::from_rational(integer(2)))?,
                )
            };
            let extra = a.mul(&b)?;
            let infinity =
                degree_in(a.numerator(), self.y).abs_diff(degree_in(b.numerator(), self.y)) / 2;
            (
                initial_num.mul(&extra)?,
                initial_den.mul(&extra)?,
                correction(self.x)?,
                correction(self.y)?,
                infinity,
            )
        } else {
            (initial_num, initial_den, Rat::zero(), Rat::zero(), 0)
        };
        let dx = derivative(den.numerator(), self.x, self.x, self.y, self.limits)?;
        let dy = derivative(den.numerator(), self.y, self.x, self.y, self.limits)?;
        let max_order = degree_in(den.numerator(), self.y) + usize::from(radicand.is_some());
        let mut numerators = vec![num];
        for j in 0..=max_order {
            crate::check_cancelled()?;
            let mut common = Vec::with_capacity(numerators.len());
            let mut power = den.clone();
            for n in numerators.iter().rev() {
                crate::check_cancelled()?;
                common.push(n.mul(&power)?);
                power = power.mul(&den)?;
            }
            common.reverse();
            let dy_factor = dy_log.sub(&dy.mul(&Rat::from_rational(integer(j + 1)))?)?;
            if let Some(operator) = self.relation(&common, &den, &dy_factor, infinity)? {
                return Ok(operator);
            }
            if j != max_order {
                let last = &numerators[j];
                let dx_factor = dx_log.sub(&dx.mul(&Rat::from_rational(integer(j + 1)))?)?;
                let next = derivative(last.numerator(), self.x, self.x, self.y, self.limits)?
                    .mul(&den)?
                    .add(&last.mul(&dx_factor)?)?;
                numerators.push(next);
            }
        }
        Err(HolonomicError::InvalidAnnihilator)
    }

    fn relation(
        &self,
        common: &[Rat],
        den: &Rat,
        dy_factor: &Rat,
        infinity: usize,
    ) -> Result<Option<DifferentialOreOperator>, HolonomicError> {
        let degree_b = degree_in(den.numerator(), self.y);
        let max_n = common
            .iter()
            .map(|n| degree_in(n.numerator(), self.y))
            .max()
            .expect("nonempty derivatives");
        let max_g = common
            .len()
            .checked_mul(degree_b)
            .and_then(|n| n.checked_add(infinity))
            .ok_or(HolonomicError::SizeOverflow)?
            .max(max_n.saturating_add(1).saturating_sub(degree_b));
        let degree = max_n.max(
            max_g
                .checked_add(degree_b)
                .ok_or(HolonomicError::SizeOverflow)?
                .saturating_sub(1),
        );
        self.limits.check_degree(degree)?;
        let rows = degree.checked_add(1).ok_or(HolonomicError::SizeOverflow)?;
        let cols = max_g
            .checked_add(common.len() + 1)
            .ok_or(HolonomicError::SizeOverflow)?;
        self.limits.check_matrix(rows, cols)?;
        check_storage::<Rat>(rows * cols)?;
        let split = |r: &Rat| coefficients_in(r.numerator(), self.x, self.y, degree, self.limits);
        let mut columns = common.iter().map(split).collect::<Result<Vec<_>, _>>()?;
        let z = Rat::variable(self.y.clone());
        for i in 0..=max_g {
            crate::check_cancelled()?;
            let right = z.pow(i as u32)?.mul(dy_factor)?;
            let left = if i == 0 {
                Rat::zero()
            } else {
                z.pow((i - 1) as u32)?
                    .mul(den)?
                    .mul(&Rat::from_rational(integer(i)))?
            };
            columns.push(split(&left.add(&right)?)?);
        }
        let kernel = RationalFunctionMatrix::from_rows(columns)?
            .transpose()?
            .nullspace_basis()?;
        for k in 0..kernel.columns() {
            crate::check_cancelled()?;
            let leading = (0..common.len())
                .map(|i| &kernel[(i, k)])
                .collect::<Vec<_>>();
            if leading.iter().all(|c| c.is_zero()) {
                continue;
            }
            let coeffs = clear_denominators(leading, self.x, self.limits)?;
            let operator =
                DifferentialOreOperator::from_terms(coeffs.into_iter().enumerate().flat_map(
                    |(j, p)| (0..=p.degree().unwrap_or(0)).map(move |i| (i, j, p.coefficient(i))),
                ))?;
            return Ok(Some(operator));
        }
        Ok(None)
    }
}

fn degree_in(poly: &Polynomial, v: &Symbol) -> usize {
    poly.variables().iter().position(|x| x == v).map_or(0, |i| {
        poly.terms()
            .map(|(exps, _)| exps[i] as usize)
            .max()
            .unwrap_or(0)
    })
}

fn coefficients_in(
    poly: &Polynomial,
    x: &Symbol,
    y: &Symbol,
    degree: usize,
    limits: HolonomicLimits,
) -> Result<Vec<Rat>, HolonomicError> {
    let mut columns = vec![Vec::new(); degree + 1];
    for (i, j, c) in bivariate_terms(poly, x, y, limits)? {
        columns[j].push(monomial(x, i, c));
    }
    columns
        .into_iter()
        .map(|c| Rat::from_expr_algebraic(&Expr::add(c)).map_err(Into::into))
        .collect()
}

fn derivative(
    poly: &Polynomial,
    variable: &Symbol,
    x: &Symbol,
    y: &Symbol,
    limits: HolonomicLimits,
) -> Result<Rat, HolonomicError> {
    let mut terms = Vec::new();
    for (i, j, c) in bivariate_terms(poly, x, y, limits)? {
        if variable == x && i > 0 {
            terms.push(Expr::mul([
                monomial(x, i - 1, &(c * integer(i))),
                power(y, j),
            ]));
        }
        if variable == y && j > 0 {
            terms.push(Expr::mul([
                power(x, i),
                monomial(y, j - 1, &(c * integer(j))),
            ]));
        }
    }
    Ok(Rat::from_expr_algebraic(&Expr::add(terms))?)
}

fn monomial(variable: &Symbol, power_degree: usize, c: &BigRational) -> Expr {
    if power_degree == 0 {
        return Expr::from_normalized_rational(c.clone());
    }
    Expr::mul([
        Expr::from_normalized_rational(c.clone()),
        power(variable, power_degree),
    ])
}

fn power(variable: &Symbol, degree: usize) -> Expr {
    if degree == 0 {
        Expr::integer(1)
    } else {
        Expr::pow(Expr::symbol(variable.name()), degree).expect("nonnegative power")
    }
}

fn bivariate_terms<'a>(
    poly: &'a Polynomial,
    x: &Symbol,
    y: &Symbol,
    limits: HolonomicLimits,
) -> Result<Vec<(usize, usize, &'a BigRational)>, HolonomicError> {
    let variables = poly.variables();
    if variables.iter().any(|v| v != x && v != y) {
        return Err(HolonomicError::InvalidAnnihilator);
    }
    let ix = variables.iter().position(|v| v == x);
    let iy = variables.iter().position(|v| v == y);
    limits.check_matrix(poly.term_count(), 1)?;
    poly.terms()
        .map(|(e, c)| {
            crate::check_cancelled()?;
            let i = ix.map_or(0, |k| e[k] as usize);
            let j = iy.map_or(0, |k| e[k] as usize);
            limits.check_degree(i.max(j))?;
            limits.check_rational(c)?;
            Ok((i, j, c))
        })
        .collect()
}

struct BivariateExpansion<'a> {
    numerator: Vec<(usize, usize, &'a BigRational)>,
    denominator: Vec<(usize, usize, &'a BigRational)>,
    constant: &'a BigRational,
    limits: HolonomicLimits,
}

impl<'a> BivariateExpansion<'a> {
    fn new(
        f: &'a Rat,
        x: &Symbol,
        y: &Symbol,
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        let numerator = bivariate_terms(f.numerator(), x, y, limits)?;
        let denominator = bivariate_terms(f.denominator(), x, y, limits)?;
        let constant = denominator
            .iter()
            .find(|(i, j, _)| *i == 0 && *j == 0)
            .ok_or(HolonomicError::NonOrdinaryPoint)?
            .2;
        Ok(Self {
            numerator,
            denominator,
            constant,
            limits,
        })
    }

    fn value_at_origin(&self) -> BigRational {
        self.numerator
            .iter()
            .find(|(i, j, _)| *i == 0 && *j == 0)
            .map_or_else(BigRational::zero, |(_, _, c)| *c / self.constant)
    }

    fn coefficients(&self, count: usize) -> Result<Vec<Vec<BigRational>>, HolonomicError> {
        let mut table = vec![vec![BigRational::zero(); count]; count];
        for &(i, j, value) in &self.numerator {
            if i < count && j < count {
                table[i][j] = value.clone();
            }
        }
        for i in 0..count {
            crate::check_cancelled()?;
            for j in 0..count {
                let mut value = std::mem::take(&mut table[i][j]);
                for &(a, b, d) in &self.denominator {
                    if (a != 0 || b != 0) && a <= i && b <= j {
                        value -= d * &table[i - a][j - b];
                    }
                }
                value /= self.constant;
                self.limits.check_rational(&value)?;
                table[i][j] = value;
            }
        }
        Ok(table)
    }
}

fn square_root(
    mut input: Vec<Vec<BigRational>>,
    limits: HolonomicLimits,
) -> Result<Vec<Vec<BigRational>>, HolonomicError> {
    let count = input.len();
    let two = integer(2);
    for i in 0..count {
        for j in 0..count {
            crate::check_cancelled()?;
            if (i, j) == (0, 0) {
                continue;
            }
            let mut value = std::mem::take(&mut input[i][j]);
            // Taking (i,j) above zeroes the two unknown endpoint terms.
            for (left, right) in input[..=i].iter().zip(input[..=i].iter().rev()) {
                value -= product_coefficient(left, right, j, &CanonicalRing)?;
            }
            value /= &two;
            limits.check_rational(&value)?;
            input[i][j] = value;
        }
    }
    Ok(input)
}

#[cfg(test)]
mod bivariate_tests {
    use num_rational::BigRational;

    use crate::math::rational_function::RationalFunction as Rat;
    use crate::{Expr, Symbol};

    use super::super::support::HolonomicLimits;
    use super::diagonal_square_root;

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    #[test]
    fn square_root_diagonal_normalizes_a_rational_constant_term() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let radicand = Rat::from_expr_algebraic(&Expr::add([
            Expr::integer(4),
            Expr::mul([Expr::integer(-1), Expr::symbol(x.name())]),
            Expr::mul([Expr::integer(-1), Expr::symbol(y.name())]),
        ]))
        .unwrap();
        let diagonal =
            diagonal_square_root(&Rat::one(), &radicand, &x, &y, HolonomicLimits::default())
                .unwrap();
        assert_eq!(
            diagonal.coefficients(5).unwrap(),
            vec![
                BigRational::from_integer(2.into()),
                rational(-1, 32),
                rational(-15, 8192),
                rational(-105, 524288),
                rational(-15015, 536870912),
            ]
        );
    }
}
