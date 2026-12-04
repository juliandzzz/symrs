//! Mellin transforms on the positive real axis.

use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use crate::math::{
    PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE, complex_im, complex_re,
};
use crate::{Assumptions, DomainCondition, ExactConstant, Expr, ExprView, Predicate, Symbol};

use super::{affine, constant_factor};

#[path = "mellin_inverse.rs"]
mod inverse;

pub use inverse::{inverse_mellin_transform, inverse_mellin_transform_with_strip};

const MAX_LOG_POWER: usize = 16;

/// An open convergence strip `lower < Re(s) < upper`.
///
/// Missing bounds denote negative or positive infinity, respectively. Finite
/// bounds are expressions in the real numbers; endpoints are never included.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ConvergenceStrip {
    lower: Option<Expr>,
    upper: Option<Expr>,
}

impl ConvergenceStrip {
    /// Constructs an open strip, requiring provable ordering of two finite bounds.
    /// Symbolic bounds must represent real values.
    pub fn new(lower: Option<Expr>, upper: Option<Expr>) -> Option<Self> {
        let facts = Assumptions::new();
        for bound in lower.iter().chain(&upper) {
            let imaginary = complex_im(bound, None);
            if facts.decide(&Predicate::not_equal(imaginary, Expr::integer(0)))
                == PredicateDecision::True
            {
                return None;
            }
        }
        Self { lower, upper }.nonempty(&facts)
    }

    /// The finite lower bound, or `None` for negative infinity.
    pub fn lower_bound(&self) -> Option<&Expr> {
        self.lower.as_ref()
    }

    /// The finite upper bound, or `None` for positive infinity.
    pub fn upper_bound(&self) -> Option<&Expr> {
        self.upper.as_ref()
    }

    fn shifted(self, shift: Expr) -> Self {
        let subtract = |bound| Expr::add([bound, neg(shift.clone())]);
        Self {
            lower: self.lower.map(subtract),
            upper: self.upper.map(subtract),
        }
    }

    fn nonempty(self, facts: &Assumptions) -> Option<Self> {
        if let (Some(lower), Some(upper)) = (&self.lower, &self.upper)
            && !positive(&Expr::add([upper.clone(), neg(lower.clone())]), facts)
        {
            return None;
        }
        Some(self)
    }

    fn intersect(self, other: Self, facts: &Assumptions) -> Option<Self> {
        let extreme =
            |left: Option<Expr>, right: Option<Expr>, choose_higher: bool| match (left, right) {
                (Some(left), Some(right)) => {
                    if at_or_above(&left, &right, facts) {
                        Some(Some(if choose_higher { left } else { right }))
                    } else if at_or_above(&right, &left, facts) {
                        Some(Some(if choose_higher { right } else { left }))
                    } else {
                        None
                    }
                }
                (left, right) => Some(left.or(right)),
            };
        Self {
            lower: extreme(self.lower, other.lower, true)?,
            upper: extreme(self.upper, other.upper, false)?,
        }
        .nonempty(facts)
    }

    fn contains_strip(&self, inner: &Self) -> bool {
        let facts = Assumptions::new();
        self.lower_bound().is_none_or(|bound| {
            inner
                .lower_bound()
                .is_some_and(|inner| at_or_above(inner, bound, &facts))
        }) && self.upper_bound().is_none_or(|bound| {
            inner
                .upper_bound()
                .is_some_and(|inner| at_or_above(bound, inner, &facts))
        })
    }
}

/// Computes `∫₀^∞ x^(s−1) f(x) dx` and a strip on which the integral converges.
///
/// Unknown parameter signs, unsupported inputs, and uncertified source guards
/// return `None`; use [`mellin_transform_with_assumptions`] for parameter facts.
/// For sums, the result guarantees the common strip but need not find a larger
/// strip created by cancellation. Trigonometric strips include conditional
/// convergence, not just absolute convergence.
pub fn mellin_transform(expr: &Expr, x: &Symbol, s: &Symbol) -> Option<(Expr, ConvergenceStrip)> {
    mellin_transform_with_assumptions(expr, x, s, &Assumptions::new())
}

/// Computes the Mellin transform under explicit real sign or equality facts.
///
/// Facts may only concern parameters, not the integration or transform symbol.
/// The result is valid under those facts. Independent source domain conditions
/// are retained; conditions involving `x` must hold on the positive real axis.
pub fn mellin_transform_with_assumptions(
    expr: &Expr,
    x: &Symbol,
    s: &Symbol,
    facts: &Assumptions,
) -> Option<(Expr, ConvergenceStrip)> {
    if x == s
        || expr.contains_symbol(s)
        || facts.facts().any(|(fact, _)| {
            fact.operands()
                .into_iter()
                .any(|operand| operand.free_symbols_iter().any(|sym| sym == x || sym == s))
        })
    {
        return None;
    }
    let mut parameters = facts.clone();
    for condition in expr.domain_conditions() {
        if !condition_depends_on(condition, x)
            && let DomainCondition::Predicate { name, args } = condition
            && let [value] = args.as_ref()
        {
            let predicate = match name.as_ref() {
                REAL_POSITIVE_DOMAIN_PREDICATE | "real.positive" => {
                    Predicate::positive(value.clone())
                }
                "real.negative" => Predicate::negative(value.clone()),
                _ => continue,
            };
            parameters.assume(predicate, true).ok()?;
        }
    }
    let domain = parameters
        .with_assumption(Predicate::positive(Expr::symbol(x.name())), true)
        .ok()?;
    let conditions = forward_conditions(expr, x, &domain)?;
    let (result, strip) = forward(expr, x, &Expr::symbol(s.name()), &parameters)?;
    Some((result.with_conditions(conditions), strip))
}

fn forward(
    expr: &Expr,
    x: &Symbol,
    s: &Expr,
    facts: &Assumptions,
) -> Option<(Expr, ConvergenceStrip)> {
    if expr.as_rational().is_some_and(Zero::is_zero) {
        return Some((Expr::integer(0), ConvergenceStrip::default()));
    }
    let (constant, dependent) = constant_factor(expr, x);
    if let ExprView::Add(terms) = dependent.view() {
        let mut strip = ConvergenceStrip::default();
        let mut values = Vec::with_capacity(terms.len());
        for term in terms {
            let (value, term_strip) = forward(term, x, s, facts)?;
            strip = strip.intersect(term_strip, facts)?;
            values.push(value);
        }
        return Some((Expr::mul([constant, Expr::add(values)]), strip));
    }
    let mut shift = Vec::new();
    let mut log_power = 0;
    let mut kernel = None;
    for factor in product_factors(&dependent) {
        if let Some(exponent) = variable_power(factor, x) {
            shift.push(exponent);
        } else if let Some(degree) = logarithm_power(factor, x) {
            log_power += degree;
            if log_power > MAX_LOG_POWER {
                return None;
            }
        } else if kernel.replace(factor).is_some() {
            return None;
        }
    }
    let shift = Expr::add(shift);
    let z = Expr::add([s.clone(), shift.clone()]);
    let (value, strip) = kernel_transform(kernel?, x, z, log_power, facts)?;
    Some((
        Expr::mul([constant, value]),
        strip.shifted(complex_re(&shift, Some(facts))),
    ))
}

fn kernel_transform(
    kernel: &Expr,
    x: &Symbol,
    z: Expr,
    log_power: usize,
    facts: &Assumptions,
) -> Option<(Expr, ConvergenceStrip)> {
    if let Some((head, argument)) = unary(kernel) {
        if matches!(head, "Exp" | "exp") {
            return exponential(argument, x, z, log_power, facts);
        }
        if log_power != 0 {
            return None;
        }
        return match head {
            "Heaviside" | "heaviside" => cutoff(argument, x, z, facts),
            "sin" | "Sin" => trigonometric(argument, x, z, true, facts),
            "cos" | "Cos" => trigonometric(argument, x, z, false, facts),
            _ => None,
        };
    }
    if log_power == 0 {
        beta_power(kernel, x, z, facts)
    } else {
        None
    }
}

fn exponential(
    argument: &Expr,
    x: &Symbol,
    z: Expr,
    log_power: usize,
    facts: &Assumptions,
) -> Option<(Expr, ConvergenceStrip)> {
    let (rate, c) = monomial(argument, x)?;
    let b = neg(rate);
    if !positive(&b, facts) {
        return None;
    }
    let exponent_sign = sign(&c, facts)?;
    let inv_c = reciprocal(c);
    let u = Expr::mul([inv_c.clone(), z]);
    let weight = if exponent_sign {
        inv_c.clone()
    } else {
        neg(inv_c.clone())
    };
    let mut factors = vec![
        weight,
        gamma(u.clone()),
        positive_power(b.clone(), neg(u.clone())),
    ];
    if log_power != 0 {
        factors.push(log_moment(&u, &b, log_power));
        factors.push(Expr::pow(inv_c, log_power).expect("nonnegative moment order"));
    }
    Some((
        Expr::mul(factors),
        half_strip(Expr::integer(0), exponent_sign),
    ))
}

fn log_moment(u: &Expr, b: &Expr, degree: usize) -> Expr {
    let log_b = if is_one(b) {
        Expr::integer(0)
    } else {
        Expr::apply("log", [b.clone()])
    };
    let mut derivatives = (0..degree)
        .map(|k| Expr::apply("PolyGamma", [Expr::integer(k), u.clone()]))
        .collect::<Vec<_>>();
    derivatives[0] = Expr::add([derivatives[0].clone(), neg(log_b)]);
    let mut moments = vec![Expr::integer(1)];
    for n in 0..degree {
        let mut binomial = 1;
        moments.push(Expr::add((0..=n).map(|j| {
            let term = Expr::mul([
                Expr::integer(binomial),
                derivatives[j].clone(),
                moments[n - j].clone(),
            ]);
            binomial = binomial * (n - j) / (j + 1);
            term
        })));
    }
    moments.pop().expect("there is at least one moment")
}

fn beta_power(
    kernel: &Expr,
    x: &Symbol,
    z: Expr,
    facts: &Assumptions,
) -> Option<(Expr, ConvergenceStrip)> {
    let (base, exponent) = power_parts(kernel)?;
    let d = neg(exponent);
    if d.contains_symbol(x) || !positive(&d, facts) {
        return None;
    }
    let ExprView::Add(terms) = base.view() else {
        return None;
    };
    let (constants, others): (Vec<_>, Vec<_>) =
        terms.iter().partition(|term| !term.contains_symbol(x));
    let [monomial_term] = others.as_slice() else {
        return None;
    };
    let a = constants.into_iter().sum::<Expr>();
    let (b, c) = monomial(monomial_term, x)?;
    if !positive(&a, facts) || !positive(&b, facts) {
        return None;
    }
    let exponent_sign = sign(&c, facts)?;
    let width = Expr::mul([c.clone(), d.clone()]);
    let inv_c = reciprocal(c);
    let u = Expr::mul([inv_c.clone(), z]);
    let weight = if exponent_sign { inv_c } else { neg(inv_c) };
    let value = Expr::mul([
        weight,
        positive_power(a.clone(), neg(d.clone())),
        positive_power(Expr::mul([a, reciprocal(b)]), u.clone()),
        gamma(u.clone()),
        gamma(Expr::add([d.clone(), neg(u)])),
        reciprocal(gamma(d)),
    ]);
    let zero = Expr::integer(0);
    let (lower, upper) = if exponent_sign {
        (zero, width)
    } else {
        (width, zero)
    };
    Some((
        value,
        ConvergenceStrip {
            lower: Some(lower),
            upper: Some(upper),
        },
    ))
}

fn cutoff(
    argument: &Expr,
    x: &Symbol,
    z: Expr,
    facts: &Assumptions,
) -> Option<(Expr, ConvergenceStrip)> {
    let (slope, intercept) = affine(argument, x)?;
    let left = !sign(&slope, facts)?;
    if sign(&intercept, facts)? != left {
        return None;
    }
    let end = Expr::mul([neg(intercept), reciprocal(slope)]);
    let value = Expr::mul([positive_power(end, z.clone()), reciprocal(z)]);
    Some((
        if left { value } else { neg(value) },
        half_strip(Expr::integer(0), left),
    ))
}

fn trigonometric(
    argument: &Expr,
    x: &Symbol,
    z: Expr,
    sine: bool,
    facts: &Assumptions,
) -> Option<(Expr, ConvergenceStrip)> {
    let (frequency, offset) = affine(argument, x)?;
    if !offset.as_rational().is_some_and(Zero::is_zero) {
        return None;
    }
    let frequency_positive = sign(&frequency, facts)?;
    let frequency = if frequency_positive {
        frequency
    } else {
        neg(frequency)
    };
    let half = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
    let half_z = Expr::mul([half.clone(), z.clone()]);
    let pi = Expr::exact_constant(ExactConstant::Pi);
    let value = if sine {
        // Unlike Γ(z) sin(πz/2), this formula has no removable pole inside the strip.
        Expr::mul([
            Expr::integer(if frequency_positive { 1 } else { -1 }),
            positive_power(Expr::integer(2), Expr::add([z.clone(), Expr::integer(-1)])),
            positive_power(pi, half.clone()),
            gamma(Expr::add([half_z.clone(), half])),
            reciprocal(gamma(Expr::add([Expr::integer(1), neg(half_z)]))),
        ])
    } else {
        Expr::mul([
            gamma(z.clone()),
            Expr::apply("cos", [Expr::mul([pi, half_z])]),
        ])
    };
    Some((
        Expr::mul([positive_power(frequency, neg(z)), value]),
        ConvergenceStrip {
            lower: Some(Expr::integer(if sine { -1 } else { 0 })),
            upper: Some(Expr::integer(1)),
        },
    ))
}

fn forward_conditions(
    expr: &Expr,
    x: &Symbol,
    facts: &Assumptions,
) -> Option<Vec<DomainCondition>> {
    let mut parameters = Vec::new();
    for condition in expr.domain_conditions() {
        if !condition_depends_on(condition, x) {
            if facts.decide_domain_condition(condition) == PredicateDecision::False {
                return None;
            }
            parameters.push(condition.clone());
        } else if !match condition {
            DomainCondition::NonZero(value) => {
                (is_real(value, facts)
                    && facts.decide_domain_condition(condition) == PredicateDecision::True)
                    || positive_on_axis(value, facts)
                    || power_parts(value).is_some_and(|(base, _)| positive_on_axis(base, facts))
            }
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (
                    REAL_POWER_DOMAIN_PREDICATE | REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
                    [base, exponent],
                ) if !exponent.contains_symbol(x) => positive_on_axis(base, facts),
                (REAL_POSITIVE_DOMAIN_PREDICATE | "real.positive", [value]) => {
                    positive_on_axis(value, facts)
                }
                ("real.negative", [value]) => sign(value, facts) == Some(false),
                ("real.nonzero" | "real.nonnegative" | "real.nonpositive", [value]) => {
                    is_real(value, facts)
                        && facts.decide_domain_condition(condition) == PredicateDecision::True
                }
                _ => false,
            },
        } {
            return None;
        }
    }
    Some(parameters)
}

fn positive_on_axis(value: &Expr, facts: &Assumptions) -> bool {
    positive(value, facts)
        || match value.view() {
            ExprView::Add(children) | ExprView::Mul(children) => {
                children.iter().all(|child| positive_on_axis(child, facts))
            }
            ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
                positive_on_axis(base, facts)
            }
            _ => power_parts(value).is_some_and(|(base, exponent)| {
                positive_on_axis(base, facts)
                    && (exponent.as_rational().is_some() || sign(&exponent, facts).is_some())
            }),
        }
}

fn condition_depends_on(condition: &DomainCondition, variable: &Symbol) -> bool {
    let args = match condition {
        DomainCondition::NonZero(expr) => std::slice::from_ref(expr),
        DomainCondition::Predicate { args, .. } => args,
    };
    args.iter().any(|arg| arg.contains_symbol(variable))
}

fn half_strip(bound: Expr, right: bool) -> ConvergenceStrip {
    if right {
        ConvergenceStrip {
            lower: Some(bound),
            upper: None,
        }
    } else {
        ConvergenceStrip {
            lower: None,
            upper: Some(bound),
        }
    }
}

fn monomial(expr: &Expr, variable: &Symbol) -> Option<(Expr, Expr)> {
    let (constant, dependent) = constant_factor(expr, variable);
    Some((constant, variable_power(&dependent, variable)?))
}

fn variable_power(expr: &Expr, variable: &Symbol) -> Option<Expr> {
    if expr.as_symbol() == Some(variable) {
        return Some(Expr::integer(1));
    }
    let (base, exponent) = power_parts(expr)?;
    (base.as_symbol() == Some(variable) && !exponent.contains_symbol(variable)).then_some(exponent)
}

fn logarithm_power(expr: &Expr, variable: &Symbol) -> Option<usize> {
    let (base, degree) = match expr.view() {
        ExprView::Pow { base, exponent } => (base, exponent.to_usize()?),
        _ => (expr, 1),
    };
    let (head, arg) = unary(base)?;
    (matches!(head, "log" | "Log" | "ln" | "log_abs") && arg.as_symbol() == Some(variable))
        .then_some(degree)
}

fn product_factors(expr: &Expr) -> &[Expr] {
    match expr.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expr),
    }
}

fn power_parts(expr: &Expr) -> Option<(&Expr, Expr)> {
    match expr.view() {
        ExprView::Pow { base, exponent } => Some((base, Expr::integer(exponent.clone()))),
        ExprView::RationalPow { base, exponent } => {
            Some((base, Expr::from_normalized_rational(exponent.clone())))
        }
        ExprView::Function {
            function,
            args: [base, exponent],
        } if matches!(function.name(), "Power" | "pow" | "real_power") => {
            Some((base, exponent.clone()))
        }
        _ => None,
    }
}

fn unary(expr: &Expr) -> Option<(&str, &Expr)> {
    match expr.view() {
        ExprView::Function {
            function,
            args: [arg],
        } => Some((function.name(), arg)),
        _ => None,
    }
}

fn is_real(expr: &Expr, facts: &Assumptions) -> bool {
    complex_im(expr, Some(facts))
        .as_rational()
        .is_some_and(Zero::is_zero)
}

fn positive(expr: &Expr, facts: &Assumptions) -> bool {
    sign(expr, facts) == Some(true)
}

fn sign(expr: &Expr, facts: &Assumptions) -> Option<bool> {
    if !is_real(expr, facts) {
        return None;
    }
    if facts.decide(&Predicate::positive(expr.clone())) == PredicateDecision::True {
        Some(true)
    } else if facts.decide(&Predicate::negative(expr.clone())) == PredicateDecision::True {
        Some(false)
    } else {
        None
    }
}

fn at_or_above(expr: &Expr, bound: &Expr, facts: &Assumptions) -> bool {
    let difference = Expr::add([expr.clone(), neg(bound.clone())]);
    is_real(&difference, facts)
        && facts.decide(&Predicate::nonnegative(difference)) == PredicateDecision::True
}

fn is_one(expr: &Expr) -> bool {
    expr.as_rational().is_some_and(One::is_one)
}

fn gamma(arg: Expr) -> Expr {
    if arg.as_rational().is_some_and(|value| {
        value.is_integer()
            && value
                .to_integer()
                .to_u32()
                .is_some_and(|value| (1..=crate::math::MAX_GAMMA_INTEGER_ARGUMENT).contains(&value))
    }) {
        crate::math::gamma(&arg).expect("small positive integer Gamma argument")
    } else {
        Expr::apply("Gamma", [arg])
    }
}

fn neg(expr: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expr])
}

fn reciprocal(expr: Expr) -> Expr {
    Expr::pow(expr, -1).expect("Mellin formula denominator is nonzero on its domain")
}

fn positive_power(base: Expr, exponent: Expr) -> Expr {
    if is_one(&base) {
        return base.with_conditions(exponent.domain_conditions().iter().cloned());
    }
    if let Some(exact) = exponent.as_rational() {
        if exact.is_zero() {
            return Expr::integer(1).with_conditions(
                base.domain_conditions()
                    .iter()
                    .chain(exponent.domain_conditions())
                    .cloned(),
            );
        }
        return Expr::pow_rational(base, exact.clone())
            .expect("positive base of Mellin power")
            .with_conditions(exponent.domain_conditions().iter().cloned());
    }
    Expr::apply("Power", [base, exponent])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::integral_transforms::heaviside;

    #[test]
    fn decay_sign_requires_real_parameter_evidence() {
        let x = Symbol::new("x");
        let s = Symbol::new("s");
        let b = Expr::apply("exp", [Expr::symbol("u")]);
        let input = Expr::apply("exp", [Expr::mul([neg(b.clone()), Expr::symbol("x")])]);
        assert!(mellin_transform(&input, &x, &s).is_none());

        let positive_b = Predicate::positive(b.clone());
        let facts = Assumptions::new()
            .with_assumption(positive_b, true)
            .unwrap();
        let (value, strip) = mellin_transform_with_assumptions(&input, &x, &s, &facts).unwrap();
        assert_eq!(strip, half_strip(Expr::integer(0), true));
        assert_eq!(
            value,
            Expr::mul([
                gamma(Expr::symbol("s")),
                positive_power(b.clone(), neg(Expr::symbol("s")))
            ])
        );

        let guard = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [b]);
        let (guarded, _) =
            mellin_transform(&input.with_domain_condition(guard.clone()), &x, &s).unwrap();
        assert_eq!(guarded, value.with_domain_condition(guard));
    }

    #[test]
    fn forward_checks_source_guards_on_the_entire_positive_axis() {
        let x = Expr::symbol("x");
        let s = Symbol::new("s");
        let input = Expr::apply("exp", [neg(x.clone())]);
        let excluded_point = Expr::add([x.clone(), Expr::integer(-1)]);
        let invalid = input.with_domain_condition(DomainCondition::NonZero(excluded_point));
        assert!(mellin_transform(&invalid, x.as_symbol().unwrap(), &s).is_none());
        let valid = input.with_domain_condition(DomainCondition::NonZero(x.clone()));
        assert_eq!(
            mellin_transform(&valid, x.as_symbol().unwrap(), &s)
                .unwrap()
                .0,
            gamma(Expr::symbol("s"))
        );
    }

    #[test]
    fn gamma_inverse_accepts_only_substrips_of_its_natural_strip() {
        let x = Symbol::new("x");
        let s = Expr::symbol("s");
        let transform = Expr::mul([
            gamma(s.clone()),
            gamma(Expr::add([Expr::integer(1), neg(s.clone())])),
        ]);
        let expected = inverse_mellin_transform(&transform, s.as_symbol().unwrap(), &x).unwrap();
        let valid = ConvergenceStrip::new(Some(Expr::integer(0)), Some(Expr::integer(1))).unwrap();
        assert_eq!(
            inverse_mellin_transform_with_strip(&transform, s.as_symbol().unwrap(), &x, &valid),
            Some(expected)
        );
        let above = ConvergenceStrip::new(Some(Expr::integer(0)), Some(Expr::integer(2))).unwrap();
        assert!(
            inverse_mellin_transform_with_strip(&transform, s.as_symbol().unwrap(), &x, &above)
                .is_none()
        );
        let unbounded = ConvergenceStrip::new(Some(Expr::integer(0)), None).unwrap();
        assert!(
            inverse_mellin_transform_with_strip(&transform, s.as_symbol().unwrap(), &x, &unbounded)
                .is_none()
        );
    }

    #[test]
    fn repeated_conjugate_poles_produce_real_residue_terms() {
        let s = Expr::symbol("s");
        let x = Expr::symbol("x");
        let quadratic = Expr::add([Expr::integer(1), Expr::pow(s.clone(), 2).unwrap()]);
        let transform = Expr::pow(quadratic, -2).unwrap();
        let result =
            inverse_mellin_transform(&transform, s.as_symbol().unwrap(), x.as_symbol().unwrap())
                .unwrap();
        let t = neg(Expr::apply("log", [x.clone()]));
        let positive_half = Expr::rational(1, 2).unwrap();
        let negative_half = neg(positive_half.clone());
        let expected = Expr::mul([
            heaviside(Expr::add([Expr::integer(1), neg(x)])),
            Expr::add([
                Expr::mul([positive_half, Expr::apply("sin", [t.clone()])]),
                Expr::mul([negative_half, t.clone(), Expr::apply("cos", [t])]),
            ]),
        ]);
        assert_eq!(result, expected);
    }
}
