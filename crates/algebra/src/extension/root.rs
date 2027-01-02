//! Certified real roots indexed in increasing order.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;

use super::ExtensionError;
use super::rational::{coefficients, validated_modulus};
use crate::rational::univariate_prs::{
    BracketError, IntUniPoly, bisect_bracket, cauchy_bound_power_of_two,
    count_real_roots_in_interval, sign_variations, sign_variations_inf, sturm_chain,
    try_refine_bracket,
};
use crate::univariate::UniPolynomial;
use crate::{Expr, Symbol};

/// A certified real root of an irreducible polynomial over Q.
///
/// Roots are indexed from zero in strictly increasing real order. The stored
/// rational interval contains exactly the selected root and no other root.
#[derive(Clone, Debug)]
pub struct AlgebraicRoot {
    minimal_polynomial: UniPolynomial,
    index: usize,
    lower: BigRational,
    upper: BigRational,
}

impl AlgebraicRoot {
    /// Certifies that `index` selects one of the real roots of `min_poly`.
    ///
    /// Coefficients are supplied in ascending degree order. The polynomial is
    /// normalized to a monic irreducible polynomial over Q. Real roots are
    /// numbered in increasing order; an out-of-range index is rejected.
    ///
    /// # Errors
    ///
    /// Returns [`ExtensionError::InvalidMinimalPolynomial`] for a nonpositive
    /// degree, [`ExtensionError::ReducibleMinimalPolynomial`] when the polynomial
    /// is reducible over Q, and [`ExtensionError::RootIndexOutOfBounds`] when
    /// `index` does not name a real root.
    pub fn new(
        min_poly: impl IntoIterator<Item = BigRational>,
        index: usize,
    ) -> Result<Self, ExtensionError> {
        let minimal_polynomial = validated_modulus(
            min_poly.into_iter().collect(),
            crate::factorization::FactorizationLimits::unbounded(),
        )?;
        Self::from_certified(minimal_polynomial, index)
    }

    pub(super) fn from_certified(
        minimal_polynomial: UniPolynomial,
        index: usize,
    ) -> Result<Self, ExtensionError> {
        let (lower, upper) = isolate(&minimal_polynomial, index)?;
        Ok(Self {
            minimal_polynomial,
            index,
            lower,
            upper,
        })
    }

    /// Ascending coefficients of the normalized monic minimal polynomial.
    pub fn minimal_polynomial(&self) -> impl Iterator<Item = BigRational> + '_ {
        coefficients(&self.minimal_polynomial)
    }

    /// Zero-based position among the real roots in increasing order.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Rational interval certified to contain exactly the selected root.
    pub fn interval(&self) -> (&BigRational, &BigRational) {
        (&self.lower, &self.upper)
    }

    /// Narrows the isolating interval to width at most `10^-decimal_digits`.
    ///
    /// The interval never widens. Exact rational roots have equal endpoints.
    pub fn refine(&mut self, decimal_digits: u32) -> (&BigRational, &BigRational) {
        if self.lower != self.upper {
            let polynomial = &self.minimal_polynomial;
            let left = polynomial.evaluate(&self.lower).numer().sign();
            let Ok(()) = bisect_bracket(
                &mut self.lower,
                &mut self.upper,
                &refinement_width(decimal_digits),
                left,
                |point| {
                    Ok::<_, std::convert::Infallible>(polynomial.evaluate(point).numer().sign())
                },
            );
        }
        self.interval()
    }

    /// Refines as in [`Self::refine`], polling the active cancellation scope.
    /// An interruption leaves a certified, possibly narrower, interval.
    /// Rejects precisions that would require an excessive decimal target.
    pub fn try_refine(
        &mut self,
        decimal_digits: u32,
    ) -> Result<(&BigRational, &BigRational), ExtensionError> {
        check_refinement_digits(decimal_digits)?;
        if self.lower != self.upper {
            try_refine_bracket(
                &self.minimal_polynomial,
                &mut self.lower,
                &mut self.upper,
                &refinement_width(decimal_digits),
            )
            .map_err(|error| match error {
                BracketError::Cancelled(cancelled) => ExtensionError::Cancelled(cancelled),
                BracketError::InvalidBracket | BracketError::NonPositiveWidth => {
                    ExtensionError::CertificationFailed
                }
            })?;
        }
        Ok(self.interval())
    }

    /// Renders the generator convention `Root(poly, index)` with `t` as the
    /// polynomial variable.
    pub fn to_expr(&self) -> Expr {
        self.to_expr_in(&Symbol::new("t"))
    }

    /// Renders `Root(poly, index)` in the caller’s polynomial variable.
    pub fn to_expr_in(&self, var: &Symbol) -> Expr {
        let polynomial = self.minimal_polynomial.to_polynomial(var);
        Expr::apply("Root", [polynomial.to_expr(), Expr::integer(self.index)])
    }

    pub(super) fn presentation(&self) -> (UniPolynomial, usize, Expr) {
        (self.minimal_polynomial.clone(), self.index, self.to_expr())
    }
}

impl PartialEq for AlgebraicRoot {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.minimal_polynomial == other.minimal_polynomial
    }
}

impl Eq for AlgebraicRoot {}

/// Counts real roots of a certified minimal polynomial.
pub(super) fn real_root_count(polynomial: &UniPolynomial) -> Result<usize, ExtensionError> {
    let integer = IntUniPoly::try_from_uni_polynomial(polynomial)?;
    Ok(count_real_roots_in_interval(&integer, None, None)?)
}

fn isolate(
    polynomial: &UniPolynomial,
    mut index: usize,
) -> Result<(BigRational, BigRational), ExtensionError> {
    if polynomial.degree() == Some(1) {
        if index != 0 {
            return Err(ExtensionError::RootIndexOutOfBounds {
                index,
                root_count: 1,
            });
        }
        let root = -polynomial.coefficient(0) / polynomial.coefficient(1);
        return Ok((root.clone(), root));
    }

    let polynomial = IntUniPoly::try_from_uni_polynomial(polynomial)?;
    let sequence = sturm_chain(&polynomial)?;
    let mut lower_variations = sign_variations_inf(&sequence, false)?;
    let mut upper_variations = sign_variations_inf(&sequence, true)?;
    let root_count = lower_variations - upper_variations;
    if index >= root_count {
        return Err(ExtensionError::RootIndexOutOfBounds { index, root_count });
    }

    let mut upper =
        BigRational::from_integer(BigInt::one() << cauchy_bound_power_of_two(&polynomial));
    let mut lower = -&upper;
    // All rational subdivision points are nonroots: the polynomial is
    // irreducible of degree greater than one.
    while lower_variations - upper_variations > 1 {
        symrs_core::check_cancelled()?;
        let midpoint = midpoint(&lower, &upper);
        let midpoint_variations = sign_variations(&sequence, &midpoint)?;
        let left_count = lower_variations - midpoint_variations;
        if index < left_count {
            upper = midpoint;
            upper_variations = midpoint_variations;
        } else {
            index -= left_count;
            lower = midpoint;
            lower_variations = midpoint_variations;
        }
    }
    Ok((lower, upper))
}

pub(super) fn refinement_width(decimal_digits: u32) -> BigRational {
    BigRational::new(BigInt::one(), BigInt::from(10).pow(decimal_digits))
}

pub(super) fn check_refinement_digits(decimal_digits: u32) -> Result<(), ExtensionError> {
    symrs_core::check_cancelled()?;
    // Four bits per decimal digit bounds the denominator of the target by 256 MiB.
    if decimal_digits > 1 << 29 {
        return Err(ExtensionError::ResourceLimit);
    }
    Ok(())
}

fn midpoint(lower: &BigRational, upper: &BigRational) -> BigRational {
    (lower + upper) / BigInt::from(2)
}

#[cfg(test)]
mod tests {
    use super::{AlgebraicRoot, BigInt, BigRational, ExtensionError, UniPolynomial, midpoint};
    use crate::{Expr, ExprView, Symbol};
    use num_traits::{One, Zero};

    fn rationals(values: &[i64]) -> impl Iterator<Item = BigRational> + '_ {
        values
            .iter()
            .map(|&value| BigRational::from_integer(BigInt::from(value)))
    }

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    #[test]
    fn checked_refinement_can_be_interrupted_and_resumed() {
        let mut root = AlgebraicRoot::new(rationals(&[-2, 0, 1]), 1).unwrap();
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || root.try_refine(80));
        assert_eq!(
            result,
            Err(ExtensionError::Cancelled(symrs_core::Cancelled::timeout()))
        );
        assert_eq!(
            root.try_refine(u32::MAX),
            Err(ExtensionError::ResourceLimit)
        );
        let (lower, upper) = root.try_refine(40).unwrap();
        assert!(upper - lower <= BigRational::new(BigInt::one(), BigInt::from(10).pow(40)));
    }

    #[test]
    fn cube_root_of_two_refines_beyond_sixty_five_digits() {
        let mut root = AlgebraicRoot::new(rationals(&[-2, 0, 0, 1]), 0).unwrap();
        assert_eq!(root.index(), 0);
        let (lower, upper) = root.refine(70);
        assert!(upper - lower <= BigRational::new(BigInt::one(), BigInt::from(10).pow(70)));
        let polynomial = UniPolynomial::from_coefficients(rationals(&[-2, 0, 0, 1]));
        assert!(polynomial.evaluate(lower) < BigRational::zero());
        assert!(polynomial.evaluate(upper) > BigRational::zero());
        let midpoint = midpoint(lower, upper);
        let digits = midpoint.numer() * BigInt::from(10).pow(65) / midpoint.denom();
        assert_eq!(
            digits.to_string(),
            "125992104989487316476721060727822835057025146470150798008197511215"
        );
    }

    #[test]
    fn real_roots_are_indexed_in_ascending_order() {
        let mut roots = Vec::new();
        for index in 0..3 {
            let mut root = AlgebraicRoot::new(rationals(&[1, -3, 0, 1]), index).unwrap();
            assert_eq!(root.index(), index);
            let (lower, upper) = root.refine(40);
            roots.push((lower.clone(), upper.clone()));
        }
        assert!(roots[0].1 < roots[1].0);
        assert!(roots[1].1 < roots[2].0);
        let polynomial = UniPolynomial::from_coefficients(rationals(&[1, -3, 0, 1]));
        for (lower, upper) in &roots {
            let left = polynomial.evaluate(lower);
            let right = polynomial.evaluate(upper);
            assert!((left < BigRational::zero()) != (right < BigRational::zero()));
        }
    }

    #[test]
    fn out_of_range_index_reports_the_real_root_count() {
        let error = AlgebraicRoot::new(rationals(&[-2, 0, 0, 1]), 1).unwrap_err();
        assert_eq!(
            error,
            ExtensionError::RootIndexOutOfBounds {
                index: 1,
                root_count: 1,
            }
        );
        let error = AlgebraicRoot::new(rationals(&[1, -3, 0, 1]), 3).unwrap_err();
        assert_eq!(
            error,
            ExtensionError::RootIndexOutOfBounds {
                index: 3,
                root_count: 3,
            }
        );
        let error = AlgebraicRoot::new(rationals(&[1, 0, 1]), 0).unwrap_err();
        assert_eq!(
            error,
            ExtensionError::RootIndexOutOfBounds {
                index: 0,
                root_count: 0,
            }
        );
    }

    #[test]
    fn linear_polynomials_expose_an_exact_rational_root() {
        let mut root = AlgebraicRoot::new(rationals(&[-1, 2]), 0).unwrap();
        let expected = rational(1, 2);
        assert_eq!(root.interval(), (&expected, &expected));
        assert_eq!(root.refine(100), (&expected, &expected));
        assert_eq!(
            root.minimal_polynomial().collect::<Vec<_>>(),
            vec![rational(-1, 2), rational(1, 1)]
        );
        let mut negative = AlgebraicRoot::new(rationals(&[2, 3]), 0).unwrap();
        let expected = rational(-2, 3);
        assert_eq!(negative.interval(), (&expected, &expected));
        assert_eq!(negative.refine(100), (&expected, &expected));
    }

    #[test]
    fn refinement_and_input_scaling_preserve_root_identity() {
        let mut root = AlgebraicRoot::new(rationals(&[-4, 0, 0, 2]), 0).unwrap();
        let same = AlgebraicRoot::new(rationals(&[-2, 0, 0, 1]), 0).unwrap();
        assert_eq!(
            root.minimal_polynomial().collect::<Vec<_>>(),
            rationals(&[-2, 0, 0, 1]).collect::<Vec<_>>()
        );
        let tightened = {
            let (lower, upper) = root.refine(20);
            (lower.clone(), upper.clone())
        };
        assert_eq!(root.refine(1), (&tightened.0, &tightened.1));
        assert_eq!(root, same);
    }

    #[test]
    fn to_expr_uses_the_root_convention_with_fixed_variable() {
        let root = AlgebraicRoot::new(rationals(&[-2, 0, 0, 1]), 0).unwrap();
        let expected_polynomial = Expr::add([
            Expr::integer(-2),
            Expr::pow(Expr::symbol("t"), 3).expect("integer power of a symbol"),
        ]);
        let expression = root.to_expr();
        let ExprView::Function { function, args } = expression.view() else {
            panic!("expected a Root function expression");
        };
        assert_eq!(function.name(), "Root");
        assert_eq!(args.len(), 2);
        assert_eq!(args[0], expected_polynomial);
        assert_eq!(args[1], Expr::integer(0));
    }

    #[test]
    fn to_expr_in_preserves_the_index_and_uses_the_supplied_variable() {
        let root = AlgebraicRoot::new(rationals(&[-2, 0, 1]), 1).unwrap();
        let polynomial = Expr::add([Expr::pow(Expr::symbol("u"), 2).unwrap(), Expr::integer(-2)]);
        assert_eq!(
            root.to_expr_in(&Symbol::new("u")),
            Expr::apply("Root", [polynomial, Expr::integer(1)])
        );
    }

    #[test]
    fn root_requires_a_nonconstant_irreducible_polynomial() {
        assert_eq!(
            AlgebraicRoot::new(rationals(&[2]), 0),
            Err(ExtensionError::InvalidMinimalPolynomial)
        );
        assert_eq!(
            AlgebraicRoot::new(rationals(&[-1, 0, 1]), 0),
            Err(ExtensionError::ReducibleMinimalPolynomial)
        );
    }
}
