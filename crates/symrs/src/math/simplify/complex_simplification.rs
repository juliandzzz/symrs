//! Cartesian decomposition of exact scalar expressions.

use std::collections::{BTreeSet, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::math::GaussianRational;
use crate::{Assumptions, ExactConstant, Expr, ExprView, Predicate};

const MAX_DEPTH: usize = 96;
const MAX_VISITS: usize = 4_096;
const MAX_EXPANDED_POWER: u32 = 32;
const MAX_POWER_COEFFICIENT_BITS: u64 = 8_192;

/// Returns the real part, leaving unsupported subexpressions under `Re`.
#[must_use]
pub fn complex_re(expr: &Expr, assumptions: Option<&Assumptions>) -> Expr {
    project(expr, assumptions, |p| p.real, |e| unary("Re", e))
}

/// Returns the imaginary coefficient (without `I`), leaving unsupported subexpressions under `Im`.
#[must_use]
pub fn complex_im(expr: &Expr, assumptions: Option<&Assumptions>) -> Expr {
    project(expr, assumptions, |p| p.imaginary, |e| unary("Im", e))
}

/// Returns the complex conjugate in Cartesian form when possible, or an opaque `Conjugate`.
#[must_use]
pub fn complex_conjugate(expr: &Expr, assumptions: Option<&Assumptions>) -> Expr {
    if let ExprView::Function {
        function,
        args: [argument],
    } = expr.view()
        && function.name() == "Conjugate"
    {
        return preserve_guards(expr, Some(argument.clone()), || unary("Conjugate", expr));
    }
    project(
        expr,
        assumptions,
        |p| p.conjugate().into_expr(),
        |e| unary("Conjugate", e),
    )
}

/// Rewrites an expression as `real + I*imaginary` through supported operations.
///
/// Unknown symbols and unsupported subexpressions contribute explicit `Re` and
/// `Im` heads; they are not presumed real. Optional assumptions are used only
/// to prove realness from asserted signs or equalities connecting to real
/// witnesses. This is a Cartesian decomposition, not general expansion or
/// numerical evaluation. Mixed powers outside the work budget retain opaque
/// projections unless their phase proves a component zero. Projections requiring
/// a new symbolic denominator guard remain opaque.
#[must_use]
pub fn complex_expand(expr: &Expr, assumptions: Option<&Assumptions>) -> Expr {
    project(expr, assumptions, Parts::into_expr, |e| {
        Parts::opaque(e).into_expr()
    })
}

fn project(
    expr: &Expr,
    assumptions: Option<&Assumptions>,
    projection: impl FnOnce(Parts) -> Expr,
    opaque: impl FnOnce(&Expr) -> Expr,
) -> Expr {
    let mut decomposer = Decomposer {
        assumed_real: assumed_real_expressions(assumptions),
        memo: HashMap::new(),
        remaining: MAX_VISITS,
    };
    let candidate = decomposer.parts(expr, 0).map(projection);
    preserve_guards(expr, candidate, || opaque(expr))
}

struct Decomposer<'a, 'facts> {
    assumed_real: BTreeSet<&'facts Expr>,
    memo: HashMap<&'a Expr, Option<Parts>>,
    remaining: usize,
}

impl<'a> Decomposer<'a, '_> {
    fn parts(&mut self, expr: &'a Expr, depth: usize) -> Option<Parts> {
        if depth > MAX_DEPTH {
            return None;
        }
        if let Some(cached) = self.memo.get(expr) {
            return cached.clone();
        }
        self.remaining = self.remaining.checked_sub(1)?;
        let result = self.decompose(expr, depth + 1);
        self.memo.insert(expr, result.clone());
        result
    }

    fn cartesian(&mut self, expr: &'a Expr, depth: usize) -> Parts {
        self.parts(expr, depth)
            .unwrap_or_else(|| Parts::opaque(expr))
    }

    fn decompose(&mut self, expr: &'a Expr, depth: usize) -> Option<Parts> {
        if intrinsically_real(expr)
            || self.assumed_real.contains(expr)
            || expr
                .as_symbol()
                .is_some_and(|s| self.assumed_real.contains(&Expr::symbol(s.name())))
        {
            return Some(Parts::real(expr.clone()));
        }
        match expr.view() {
            ExprView::Add(terms) => {
                let (real, imaginary): (Vec<_>, Vec<_>) = terms
                    .iter()
                    .map(|term| {
                        let parts = self.cartesian(term, depth);
                        (parts.real, parts.imaginary)
                    })
                    .unzip();
                Some(Parts {
                    real: Expr::add(real),
                    imaginary: Expr::add(imaginary),
                })
            }
            ExprView::Mul(factors) => Some(
                factors
                    .iter()
                    .fold(Parts::real(Expr::integer(1)), |product, factor| {
                        product.multiply(self.cartesian(factor, depth))
                    }),
            ),
            ExprView::Pow { base, exponent } => self
                .cartesian(base, depth)
                .integer_power(expr, base, exponent),
            ExprView::Function { function, args } => match (function.name(), args) {
                ("I", []) => Some(Parts {
                    real: Expr::integer(0),
                    imaginary: Expr::integer(1),
                }),
                ("Conjugate", [argument]) => Some(self.cartesian(argument, depth).conjugate()),
                ("Exp" | "exp", [argument]) => Some(self.cartesian(argument, depth).exponential()),
                ("Sin" | "sin" | "Cos" | "cos", [argument]) => {
                    let parts = self.cartesian(argument, depth);
                    is_zero(&parts.imaginary)
                        .then(|| Parts::real(Expr::apply(function.name(), [parts.real])))
                }
                _ => None,
            },
            _ => None,
        }
    }
}

#[derive(Clone)]
struct Parts {
    real: Expr,
    imaginary: Expr,
}

impl Parts {
    fn real(real: Expr) -> Self {
        Self {
            real,
            imaginary: Expr::integer(0),
        }
    }

    fn opaque(expr: &Expr) -> Self {
        Self {
            real: unary("Re", expr),
            imaginary: unary("Im", expr),
        }
    }

    fn into_expr(self) -> Expr {
        if is_zero(&self.imaginary) {
            return self.real;
        }
        Expr::add([
            self.real,
            Expr::mul([
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
                self.imaginary,
            ]),
        ])
    }

    fn conjugate(self) -> Self {
        Self {
            real: self.real,
            imaginary: negate(self.imaginary),
        }
    }

    fn scale(self, factor: Expr) -> Self {
        if factor.as_rational().is_some_and(One::is_one) {
            return self;
        }
        Self {
            real: Expr::mul([self.real, factor.clone()]),
            imaginary: Expr::mul([self.imaginary, factor]),
        }
    }

    fn multiply(self, rhs: Self) -> Self {
        if is_zero(&self.imaginary) {
            return rhs.scale(self.real);
        }
        if is_zero(&rhs.imaginary) {
            return self.scale(rhs.real);
        }
        let real = Expr::add([
            Expr::mul([self.real.clone(), rhs.real.clone()]),
            negate(Expr::mul([self.imaginary.clone(), rhs.imaginary.clone()])),
        ]);
        let imaginary = Expr::add([
            Expr::mul([self.real, rhs.imaginary]),
            Expr::mul([self.imaginary, rhs.real]),
        ]);
        Self { real, imaginary }
    }

    fn integer_power(mut self, source: &Expr, base: &Expr, exponent: &BigInt) -> Option<Self> {
        if is_zero(&self.imaginary) {
            // Keeping the existing power avoids introducing a new base guard for a reciprocal.
            let real = if exponent.is_positive() && self.real != *base {
                positive_real_power(self.real, exponent).unwrap_or_else(|| source.clone())
            } else {
                source.clone()
            };
            return Some(Self::real(real));
        }
        if is_zero(&self.real) {
            let turn = quarter_turn(exponent);
            if let Some(value) = self.imaginary.as_rational()
                && value.is_integer()
                && value.numer().bits() == 1
            {
                return Some(unit_phase(if value.is_negative() {
                    (4 - turn) % 4
                } else {
                    turn
                }));
            }
            if exponent.is_positive() {
                let magnitude = positive_real_power(self.imaginary, exponent)?;
                return Some(unit_phase(turn).scale(magnitude));
            }
        }
        // Limit both expression work and coefficient growth in nested powers.
        let Some(mut power) = exponent
            .magnitude()
            .to_u32()
            .filter(|n| *n <= MAX_EXPANDED_POWER)
        else {
            return self.unexpanded_power(source, exponent);
        };
        let coefficient_bits = [&self.real, &self.imaginary]
            .into_iter()
            .filter_map(Expr::as_rational)
            .map(rational_bits)
            .sum::<u64>();
        // Gaussian inversion squares the numerator and denominator components.
        let growth = u64::from(power) * if exponent.is_negative() { 2 } else { 1 };
        if coefficient_bits.saturating_mul(growth) > MAX_POWER_COEFFICIENT_BITS {
            return self.unexpanded_power(source, exponent);
        }
        if exponent.is_negative() {
            let value = GaussianRational::new(
                self.real.as_rational()?.clone(),
                self.imaginary.as_rational()?.clone(),
            )
            .expect("Expr rational components have valid denominators");
            let inverse = GaussianRational::one()
                .try_div(&value)
                .expect("a nonzero imaginary component gives a nonzero Gaussian norm");
            self = Self {
                real: Expr::from_normalized_rational(inverse.real_part().clone()),
                imaginary: Expr::from_normalized_rational(inverse.imaginary_part().clone()),
            };
        }
        let mut result = Self::real(Expr::integer(1));
        while power != 0 {
            if power & 1 != 0 {
                result = result.multiply(self.clone());
            }
            power >>= 1;
            if power != 0 {
                self = self.clone().multiply(self);
            }
        }
        Some(result)
    }

    fn unexpanded_power(&self, source: &Expr, exponent: &BigInt) -> Option<Self> {
        let real = self.real.as_rational()?;
        let imaginary = self.imaginary.as_rational()?;
        if real.denom() != imaginary.denom()
            || real.numer().magnitude() != imaginary.numer().magnitude()
        {
            return None;
        }
        // Equal magnitudes make the square purely imaginary and the fourth power real.
        match quarter_turn(exponent) {
            0 => Some(Self::real(source.clone())),
            2 => Some(Self {
                real: Expr::integer(0),
                imaginary: unary("Im", source),
            }),
            _ => None,
        }
    }

    fn exponential(self) -> Self {
        let magnitude = if is_zero(&self.real) {
            Expr::integer(1)
        } else {
            Expr::apply("exp", [self.real])
        };
        if is_zero(&self.imaginary) {
            return Self::real(magnitude);
        }
        let phase = pi_quarter_turn(&self.imaginary).map_or_else(
            || Self {
                real: unary("cos", &self.imaginary),
                imaginary: Expr::apply("sin", [self.imaginary]),
            },
            unit_phase,
        );
        phase.scale(magnitude)
    }
}

fn positive_real_power(base: Expr, exponent: &BigInt) -> Option<Expr> {
    debug_assert!(exponent.is_positive());
    if let Some(value) = base.as_rational()
        && rational_bits(value).saturating_mul(u64::from(exponent.to_u32()?))
            > MAX_POWER_COEFFICIENT_BITS
    {
        return None;
    }
    Some(Expr::pow(base, exponent.clone()).expect("positive integer powers are defined"))
}

fn rational_bits(value: &BigRational) -> u64 {
    value.numer().bits().saturating_add(value.denom().bits())
}

fn quarter_turn(exponent: &BigInt) -> u8 {
    (exponent % BigInt::from(4))
        .to_i8()
        .expect("the remainder modulo four fits in i8")
        .rem_euclid(4) as u8
}

fn unit_phase(turn: u8) -> Parts {
    match turn {
        0 => Parts::real(Expr::integer(1)),
        1 => Parts {
            real: Expr::integer(0),
            imaginary: Expr::integer(1),
        },
        2 => Parts::real(Expr::integer(-1)),
        3 => Parts {
            real: Expr::integer(0),
            imaginary: Expr::integer(-1),
        },
        _ => unreachable!("quarter turns are reduced modulo four"),
    }
}

fn pi_quarter_turn(angle: &Expr) -> Option<u8> {
    let is_pi = |expr: &Expr| matches!(expr.view(), ExprView::Function {function, args: [] } if function.name() == "Pi");
    if is_pi(angle) {
        return Some(2);
    }
    if let ExprView::Mul([coefficient, pi]) = angle.view()
        && is_pi(pi)
    {
        let doubled = coefficient.as_rational()? * BigInt::from(2);
        if doubled.is_integer() {
            return Some(quarter_turn(doubled.numer()));
        }
    }
    None
}

fn intrinsically_real(expr: &Expr) -> bool {
    match expr.view() {
        ExprView::Rational(_) | ExprView::RationalPow { .. } => true,
        ExprView::Function { function, args } => matches!(
            (function.name(), args),
            ("E" | "Pi", []) | ("Re" | "Im", [_])
        ),
        _ => false,
    }
}

fn assumed_real_expressions(assumptions: Option<&Assumptions>) -> BTreeSet<&Expr> {
    let mut real = BTreeSet::new();
    let Some(assumptions) = assumptions else {
        return real;
    };
    let mut equalities = Vec::new();
    // The sign engine reasons on a real domain. Only asserted sign facts, not default-real sign inference, are evidence here.
    for (predicate, truth) in assumptions.facts() {
        match (predicate, truth) {
            (
                Predicate::Real(e)
                | Predicate::Integer(e)
                | Predicate::PositiveInteger(e)
                | Predicate::Even(e)
                | Predicate::Odd(e)
                | Predicate::Positive(e)
                | Predicate::NonNegative(e)
                | Predicate::Negative(e)
                | Predicate::NonPositive(e),
                true,
            ) => {
                real.insert(e);
            }
            (
                Predicate::Greater(a, b)
                | Predicate::GreaterOrEqual(a, b)
                | Predicate::Less(a, b)
                | Predicate::LessOrEqual(a, b),
                _,
            ) => {
                real.insert(a);
                real.insert(b);
            }
            (Predicate::Equal { left, right }, true)
            | (Predicate::NotEqual { left, right }, false) => equalities.push((left, right)),
            _ => {}
        }
    }
    loop {
        let previous = real.len();
        for &(left, right) in &equalities {
            if intrinsically_real(left) || real.contains(left) {
                real.insert(right);
            }
            if intrinsically_real(right) || real.contains(right) {
                real.insert(left);
            }
        }
        if real.len() == previous {
            return real;
        }
    }
}

fn preserve_guards(source: &Expr, candidate: Option<Expr>, opaque: impl FnOnce() -> Expr) -> Expr {
    let mut conditions = BTreeSet::new();
    source.visit_unique(|node| conditions.extend(node.domain_conditions().iter().cloned()));
    let result = candidate
        .filter(|candidate| {
            let mut has_new_guard = false;
            candidate.visit_unique(|node| {
                has_new_guard |= node
                    .domain_conditions()
                    .iter()
                    .any(|guard| !conditions.contains(guard));
            });
            !has_new_guard
        })
        .unwrap_or_else(opaque);
    result.with_conditions(conditions)
}

fn is_zero(expr: &Expr) -> bool {
    expr.as_rational().is_some_and(Zero::is_zero)
}

fn negate(expr: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expr])
}

fn unary(name: &str, expr: &Expr) -> Expr {
    Expr::apply(name, [expr.clone()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DomainCondition;
    use crate::math::{COMPLEX_LOG_BRANCH_PREDICATE, principal_log};

    fn i() -> Expr {
        Expr::exact_constant(ExactConstant::ImaginaryUnit)
    }

    fn with_i(real: Expr, imaginary: Expr) -> Expr {
        Expr::add([real, Expr::mul([i(), imaginary])])
    }

    #[test]
    fn constants_are_heads_and_not_special_symbol_names() {
        for constant in [ExactConstant::EulerNumber, ExactConstant::Pi] {
            let expr = Expr::exact_constant(constant);
            assert_eq!(complex_re(&expr, None), expr);
            assert_eq!(complex_im(&expr, None), Expr::integer(0));
        }
        for name in ["E", "I", "Pi"] {
            let symbol = Expr::symbol(name);
            assert_eq!(complex_re(&symbol, None), unary("Re", &symbol));
            assert_eq!(complex_im(&symbol, None), unary("Im", &symbol));
            assert_eq!(
                complex_conjugate(&symbol, None),
                unary("Conjugate", &symbol)
            );
        }
        assert_eq!(complex_re(&i(), None), Expr::integer(0));
        assert_eq!(complex_im(&i(), None), Expr::integer(1));
        assert_eq!(complex_conjugate(&i(), None), negate(i()));
    }

    #[test]
    fn exact_arithmetic_and_integer_powers() {
        let base = with_i(Expr::integer(1), Expr::integer(2));
        let product = Expr::mul([base.clone(), with_i(Expr::integer(3), Expr::integer(-4))]);
        assert_eq!(
            complex_expand(&product, None),
            with_i(Expr::integer(11), Expr::integer(2))
        );
        let square = Expr::pow(base.clone(), 2).unwrap();
        assert_eq!(
            complex_conjugate(&square, None),
            with_i(Expr::integer(-3), Expr::integer(-4))
        );
        let inverse = Expr::pow(base, -1).unwrap();
        assert_eq!(
            complex_expand(&inverse, None),
            with_i(
                Expr::rational(1, 5).unwrap(),
                Expr::rational(-2, 5).unwrap()
            )
            .with_conditions(inverse.domain_conditions().iter().cloned())
        );
        let wide_power = Expr::pow(i(), -(BigInt::from(1u8) << 128usize) - 1).unwrap();
        assert_eq!(
            complex_im(&wide_power, None),
            Expr::integer(-1).with_conditions(wide_power.domain_conditions().iter().cloned())
        );
    }

    #[test]
    fn exact_growth_is_bounded_even_for_nested_powers() {
        let mut source = with_i(Expr::integer(1), Expr::integer(1));
        for _ in 0..5 {
            source = Expr::pow(source, 32).unwrap();
        }
        let real = complex_re(&source, None);
        assert!(matches!(real.view(), ExprView::Pow { .. }));
        assert_eq!(complex_im(&source, None), Expr::integer(0));
    }

    #[test]
    fn large_gaussian_powers_only_drop_provably_zero_components() {
        let diagonal = with_i(Expr::integer(2), Expr::integer(-2));
        let huge = BigInt::one() << 128usize;
        let real = Expr::pow(diagonal.clone(), huge.clone()).unwrap();
        assert_eq!(complex_re(&real, None), real);
        assert_eq!(complex_im(&real, None), Expr::integer(0));
        let imaginary = Expr::pow(diagonal.clone(), -&huge - 2).unwrap();
        assert_eq!(
            complex_re(&imaginary, None),
            Expr::integer(0).with_conditions(imaginary.domain_conditions().iter().cloned())
        );
        assert_eq!(complex_im(&imaginary, None), unary("Im", &imaginary));
        let odd = Expr::pow(diagonal, &huge + 1).unwrap();
        let unequal = Expr::pow(with_i(Expr::integer(1), Expr::integer(2)), huge).unwrap();
        for mixed in [odd, unequal] {
            assert_eq!(complex_re(&mixed, None), unary("Re", &mixed));
            assert_eq!(complex_im(&mixed, None), unary("Im", &mixed));
        }
    }

    #[test]
    fn unknowns_expand_to_explicit_projections() {
        let z = Expr::symbol("z");
        let expected = with_i(unary("Re", &z), unary("Im", &z));
        assert_eq!(complex_expand(&z, None), expected);
        assert_eq!(complex_expand(&expected, None), expected);
        assert_eq!(complex_conjugate(&unary("Conjugate", &z), None), z);
        let iz = Expr::mul([i(), z.clone()]);
        assert_eq!(complex_re(&iz, None), negate(unary("Im", &z)));
        assert_eq!(complex_im(&iz, None), unary("Re", &z));
        let opaque = Expr::apply("exp", [z.clone(), z]);
        assert_eq!(complex_im(&opaque, None), unary("Im", &opaque));
    }

    #[test]
    fn explicit_facts_prove_realness_but_the_default_real_sign_engine_does_not() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let mut facts = Assumptions::new();
        facts
            .assume(Predicate::equal(y.clone(), z.clone()), true)
            .unwrap();
        facts
            .assume(Predicate::equal(x.clone(), y.clone()), true)
            .unwrap();
        facts.assume(Predicate::positive(x), true).unwrap();
        let angle = Expr::mul([i(), z.clone()]);
        assert_eq!(complex_expand(&angle, Some(&facts)), angle);
        assert_eq!(complex_re(&z, Some(&facts)), z);
        assert_eq!(complex_im(&z, Some(&facts)), Expr::integer(0));
        let square = Expr::pow(z.clone(), 2).unwrap();
        assert_ne!(
            complex_im(&square, Some(&Assumptions::new())),
            Expr::integer(0)
        );
        let mut negative_information = Assumptions::new();
        negative_information
            .assume(Predicate::positive(z.clone()), false)
            .unwrap();
        assert_eq!(complex_im(&z, Some(&negative_information)), unary("Im", &z));
    }

    #[test]
    fn euler_exp_uses_the_real_and_imaginary_arguments() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let mut facts = Assumptions::new();
        facts.assume(Predicate::positive(x.clone()), true).unwrap();
        facts
            .assume(Predicate::nonnegative(y.clone()), true)
            .unwrap();
        let phase = Expr::apply("Exp", [Expr::mul([i(), y.clone()])]);
        assert_eq!(
            complex_expand(&phase, Some(&facts)),
            with_i(unary("cos", &y), unary("sin", &y))
        );
        let source = Expr::apply("exp", [with_i(x.clone(), y.clone())]);
        let scale = unary("exp", &x);
        assert_eq!(
            complex_re(&source, Some(&facts)),
            Expr::mul([scale.clone(), unary("cos", &y)])
        );
        assert_eq!(
            complex_im(&source, Some(&facts)),
            Expr::mul([scale, unary("sin", &y)])
        );
        let pi_angle = Expr::mul([i(), Expr::exact_constant(ExactConstant::Pi)]);
        assert_eq!(
            complex_expand(&unary("exp", &pi_angle), None),
            Expr::integer(-1)
        );
        let half_pi_angle = Expr::mul([Expr::rational(-1, 2).unwrap(), pi_angle]);
        assert_eq!(
            complex_expand(&unary("exp", &half_pi_angle), None),
            negate(i())
        );
    }

    #[test]
    fn guards_survive_cancellation_and_symbolic_reciprocals_add_no_domains() {
        let x = Expr::symbol("x");
        let zero = Expr::integer(0);
        let condition = DomainCondition::predicate("test::guard", [x.clone()]);
        let guarded_i = i().with_domain_condition(condition.clone());
        assert_eq!(
            complex_re(&guarded_i, None),
            zero.with_domain_condition(condition.clone())
        );
        let mut facts = Assumptions::new();
        facts
            .assume(Predicate::nonnegative(x.clone()), true)
            .unwrap();
        let real_reciprocal = Expr::pow(x.clone(), -1)
            .unwrap()
            .with_domain_condition(condition);
        assert_eq!(complex_re(&real_reciprocal, Some(&facts)), real_reciprocal);
        let reciprocal = Expr::pow(with_i(x, Expr::integer(1)), -1).unwrap();
        assert_eq!(
            complex_expand(&reciprocal, Some(&facts)).domain_conditions(),
            reciprocal.domain_conditions()
        );
        assert_eq!(
            complex_re(&reciprocal, Some(&facts)),
            unary("Re", &reciprocal)
        );
    }

    #[test]
    fn principal_branch_arguments_keep_their_opaque_guards() {
        let z = Expr::symbol("z");
        let log = principal_log(z.clone()).unwrap();
        let branch = DomainCondition::predicate(COMPLEX_LOG_BRANCH_PREDICATE, [z]);
        let power = unary("exp", &log);
        assert_eq!(complex_conjugate(&log, None), unary("Conjugate", &log));
        assert_eq!(complex_expand(&power, None).domain_conditions(), &[branch]);
    }
}
