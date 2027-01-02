//! Rational arithmetic on descending lexicographic integer term streams.

use num_rational::BigRational;
use rayon::prelude::*;

use crate::compact::CoefficientScale;
use crate::polynomial::{ExprLowerer, Term, canonical_support};
use crate::{CompactPoly, Expr, ExprView, Monomial, PackedMonomial, Polynomial, SmallInt, Symbol};

use super::RationalFunctionError;
use super::polynomial_ops::polynomial_is_one;

/// Coprime over Z[x], including integer content. The sign of the nonzero
/// denominator is immaterial until both streams are divided by its lex lead.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) struct CompactFrac {
    num: CompactPoly,
    den: CompactPoly,
}

impl CompactFrac {
    pub(super) fn new(
        numerator: &Polynomial,
        denominator: &Polynomial,
    ) -> Result<Self, RationalFunctionError> {
        let (num, den) = clear_denominators(numerator, denominator);
        if den.is_zero() {
            return Err(RationalFunctionError::ZeroDenominator);
        }
        let (num, den) = cancel(num, den)?;
        Ok(Self { num, den })
    }

    pub(super) fn polynomial(polynomial: &Polynomial) -> Self {
        // Clearing by the least common denominator introduces no shared content.
        let (num, denominator) = CompactPoly::from_polynomial(polynomial);
        Self {
            num,
            den: constant(SmallInt::from(denominator)),
        }
    }

    pub(super) fn rational(value: &BigRational) -> Self {
        Self {
            num: constant(SmallInt::from(value.numer().clone())),
            den: constant(SmallInt::from(value.denom().clone())),
        }
    }

    pub(super) fn variable(symbol: &Symbol, variables: &[Symbol]) -> Self {
        let mut exponents = vec![0; variables.len()];
        let index = variables.binary_search(symbol).expect("collected symbol");
        exponents[index] = 1;
        Self {
            num: CompactPoly {
                variables: variables.to_vec(),
                terms: vec![Term {
                    monomial: PackedMonomial::new(&exponents),
                    coefficient: SmallInt::from(1),
                }],
            },
            den: unit(),
        }
    }

    pub(super) fn canonical(mut self) -> Self {
        if self.num.is_zero() {
            return Self {
                num: CompactPoly::default(),
                den: unit(),
            };
        }
        // Cancellation can leave different supports on each side. Trim both
        // before equality and hashing, without materializing sparse views.
        self.num = self.num.trim_unused_variables();
        self.den = self.den.trim_unused_variables();
        if self
            .den
            .terms
            .first()
            .is_some_and(|term| term.coefficient.is_negative())
        {
            self.num = self.num.neg();
            self.den = self.den.neg();
        }
        self
    }

    pub(super) fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    pub(super) fn is_one(&self) -> bool {
        is_one(&self.num) && is_one(&self.den)
    }

    pub(super) fn is_polynomial(&self) -> bool {
        self.den.variables().is_empty()
    }

    pub(super) fn as_rational(&self) -> Option<BigRational> {
        if !self.is_polynomial() || !self.num.variables().is_empty() {
            return None;
        }
        let numerator = self
            .num
            .leading_coefficient()
            .map(SmallInt::to_bigint)
            .unwrap_or_default();
        let denominator = self.den.terms.first()?.coefficient.to_bigint();
        Some(BigRational::new(numerator, denominator))
    }

    pub(super) fn neg(&self) -> Self {
        Self {
            num: self.num.neg(),
            den: self.den.clone(),
        }
    }

    pub(super) fn estimated_size_bytes(&self) -> usize {
        self.num
            .estimated_size_bytes()
            .saturating_add(self.den.estimated_size_bytes())
    }

    pub(super) fn from_expr(expression: &Expr) -> Result<Self, RationalFunctionError> {
        let variables = crate::free_symbols(expression)
            .into_iter()
            .collect::<Vec<_>>();
        FractionField(&variables).lower(expression)
    }

    pub(super) fn add(self, other: Self, subtract: bool) -> Result<Self, RationalFunctionError> {
        let combine = |a: &CompactPoly, b: &CompactPoly| {
            if subtract { a.sub(b) } else { a.add(b) }
        };
        if self.den == other.den {
            let (num, den) = cancel(combine(&self.num, &other.num), self.den)?;
            return Ok(Self { num, den });
        }

        // For b = g*u and d = g*v, a*v +/- c*u is coprime to u*v.
        // Only g can cancel; never compute a GCD on the expanded cross-products.
        let g = common_factor(&self.den, &other.den)?;
        let u = divide(self.den, &g)?;
        let v = divide(other.den, &g)?;
        let sum = combine(&self.num.mul(&v)?, &other.num.mul(&u)?);
        let (num, remaining) = cancel(sum, g)?;
        let den = product(product(u, v)?, remaining)?;
        Ok(Self { num, den })
    }

    pub(super) fn mul(self, other: Self) -> Result<Self, RationalFunctionError> {
        let (a, d) = cancel(self.num, other.den)?;
        let (c, b) = cancel(other.num, self.den)?;
        Ok(Self {
            num: product(a, c)?,
            den: product(b, d)?,
        })
    }

    pub(super) fn reciprocal(self) -> Result<Self, RationalFunctionError> {
        if self.num.is_zero() {
            return Err(RationalFunctionError::ZeroDenominator);
        }
        Ok(Self {
            num: self.den,
            den: self.num,
        })
    }

    pub(super) fn pow(&self, exponent: u32) -> Result<Self, RationalFunctionError> {
        Ok(Self {
            num: self.num.pow(exponent)?,
            den: self.den.pow(exponent)?,
        })
    }

    pub(super) fn polynomials(&self) -> (Polynomial, Polynomial) {
        let Some(lead) = self.den.terms.first() else {
            return (
                decode_polynomial(&self.num, &CoefficientScale::Unit),
                Polynomial::zero(),
            );
        };
        let divisor = lead.coefficient.to_bigint();
        let scale = CoefficientScale::new(&divisor);
        (
            decode_polynomial(&self.num, &scale),
            decode_polynomial(&self.den, &scale),
        )
    }

    pub(super) fn expr_parts(&self) -> (Expr, Expr) {
        let Some(lead) = self.den.terms.first() else {
            return (self.num.to_expr(), Expr::integer(0));
        };
        if lead.coefficient.is_one() {
            return (self.num.to_expr(), self.den.to_expr());
        }
        let divisor = lead.coefficient.to_bigint();
        (
            self.num.to_expr_scaled(&divisor),
            self.den.to_expr_scaled(&divisor),
        )
    }
}

struct FractionField<'a>(&'a [Symbol]);

impl ExprLowerer for FractionField<'_> {
    type Value = CompactFrac;
    type Error = RationalFunctionError;
    type Power = u32;
    const SIGNED_POWERS: bool = true;

    fn atom(&mut self, node: &Expr) -> Result<Option<CompactFrac>, Self::Error> {
        Ok(match node.view() {
            ExprView::Rational(r) => Some(CompactFrac::rational(r)),
            ExprView::Symbol(s) => Some(CompactFrac::variable(s, self.0)),
            _ => None,
        })
    }

    fn unsupported(&self, node: &Expr) -> Self::Error {
        RationalFunctionError::UnsupportedExpression(crate::polynomial::format_expr_bounded(
            node, 256,
        ))
    }

    fn overflow(&self, _: &Expr) -> Self::Error {
        RationalFunctionError::ExponentOverflow
    }

    fn sum(&mut self, terms: Vec<CompactFrac>) -> Result<CompactFrac, Self::Error> {
        // Balanced merges avoid repeatedly copying an expanded prefix.
        fn merge(
            terms: &mut std::vec::IntoIter<CompactFrac>,
            n: usize,
        ) -> Result<CompactFrac, RationalFunctionError> {
            symrs_core::check_cancelled()?;
            if n == 1 {
                return Ok(terms.next().expect("nonempty sum"));
            }
            merge(terms, n / 2)?.add(merge(terms, n - n / 2)?, false)
        }
        let n = terms.len();
        merge(&mut terms.into_iter(), n)
    }

    fn product(&mut self, factors: Vec<CompactFrac>) -> Result<CompactFrac, Self::Error> {
        let mut factors = factors.into_iter();
        let first = factors.next().expect("nonempty product");
        factors.try_fold(first, |product, factor| {
            symrs_core::check_cancelled()?;
            product.mul(factor)
        })
    }

    fn power(
        &mut self,
        base: CompactFrac,
        exponent: u32,
        inverse: bool,
    ) -> Result<CompactFrac, Self::Error> {
        let power = base.pow(exponent)?;
        if inverse {
            power.reciprocal()
        } else {
            Ok(power)
        }
    }
}

fn constant(value: SmallInt) -> CompactPoly {
    CompactPoly::constant(Vec::new(), value)
}

fn unit() -> CompactPoly {
    constant(SmallInt::from(1))
}

fn is_one(poly: &CompactPoly) -> bool {
    matches!(poly.terms.as_slice(), [t] if t.coefficient.is_one() && t.monomial.total_degree() == 0)
}

fn product(left: CompactPoly, right: CompactPoly) -> Result<CompactPoly, RationalFunctionError> {
    if is_one(&left) {
        return Ok(right);
    }
    if is_one(&right) {
        return Ok(left);
    }
    Ok(left.mul(&right)?)
}

fn common_factor(
    left: &CompactPoly,
    right: &CompactPoly,
) -> Result<CompactPoly, RationalFunctionError> {
    if is_one(left) || is_one(right) {
        return Ok(unit());
    }
    Ok(left.gcd_zp64(right)?)
}

fn cancel(
    left: CompactPoly,
    right: CompactPoly,
) -> Result<(CompactPoly, CompactPoly), RationalFunctionError> {
    if left.is_zero() {
        return Ok((left, unit()));
    }
    if is_one(&left) || is_one(&right) {
        return Ok((left, right));
    }
    let common = left.gcd_zp64(&right)?;
    Ok((divide(left, &common)?, divide(right, &common)?))
}

fn divide(poly: CompactPoly, divisor: &CompactPoly) -> Result<CompactPoly, RationalFunctionError> {
    if is_one(divisor) {
        return Ok(poly);
    }
    poly.div_exact(divisor)?
        .ok_or(RationalFunctionError::GcdInvariant(
            "exact quotient leading monomial is not divisible",
        ))
}

fn clear_denominators(num: &Polynomial, den: &Polynomial) -> (CompactPoly, CompactPoly) {
    let (a, u) = CompactPoly::from_polynomial(num);
    let (b, v) = CompactPoly::from_polynomial(den);
    if u == v {
        return (a, b);
    }
    let u = SmallInt::from(u);
    let v = SmallInt::from(v);
    let gcd = u.gcd(&v);
    let scale = |poly: CompactPoly, factor: SmallInt| {
        if factor == gcd {
            poly
        } else {
            poly.scale(&factor.div_exact(&gcd).expect("GCD divides both scales"))
        }
    };
    (scale(a, v), scale(b, u))
}

pub(crate) fn exact_quotient(
    dividend: &Polynomial,
    divisor: &Polynomial,
) -> Result<Polynomial, RationalFunctionError> {
    if divisor.is_zero() {
        return Err(RationalFunctionError::ZeroDenominator);
    }
    if dividend.is_zero() {
        return Ok(Polynomial::zero());
    }
    if polynomial_is_one(divisor) {
        return Ok(canonical_support(dividend.clone()));
    }
    // Gauss: a primitive integer divisor of an integer polynomial over Q
    // also divides it over Z. Restore its scalar content only during decoding.
    let (num, den) = clear_denominators(dividend, divisor);
    let content = den.content();
    let primitive = if content.is_one() {
        den
    } else {
        den.remove_content(&content)
    };
    let quotient = divide(num, &primitive)?.trim_unused_variables();
    Ok(decode_polynomial(
        &quotient,
        &CoefficientScale::new(&content.to_bigint()),
    ))
}

fn decode_polynomial(poly: &CompactPoly, scale: &CoefficientScale<'_>) -> Polynomial {
    let decode = |term: &Term| {
        (
            Monomial(term.monomial.exponents().collect()),
            scale.apply(&term.coefficient),
        )
    };
    let terms = if poly.terms.len() >= 16_384 {
        poly.terms
            .par_iter()
            .rev()
            .map(decode)
            .collect::<Vec<_>>()
            .into_iter()
            .collect()
    } else {
        poly.terms.iter().rev().map(decode).collect()
    };
    Polynomial {
        variables: poly.variables.clone(),
        terms,
    }
}
