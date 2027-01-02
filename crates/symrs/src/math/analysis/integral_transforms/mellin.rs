//! Mellin transforms on the positive real axis.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::{
    FactorizationOutcome, GaussianRational, Polynomial, RationalFunction, UniPolynomial,
    factor_univariate_polynomial,
};

use crate::math::{
    PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE, complex_im, complex_re,
};
use crate::{Assumptions, DomainCondition, ExactConstant, Expr, ExprView, Predicate, Symbol};

use super::{affine, constant_factor, heaviside};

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
    crate::check_cancelled().ok()?;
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
    let mut log_power = 0usize;
    let mut kernel = None;
    for factor in product_factors(&dependent) {
        crate::check_cancelled().ok()?;
        if let Some(exponent) = variable_power(factor, x) {
            shift.push(exponent);
        } else if let Some(degree) = logarithm_power(factor, x) {
            log_power = log_power.checked_add(degree)?;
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
        gamma(u.clone())?,
        positive_power(b.clone(), neg(u.clone())),
    ];
    if log_power != 0 {
        factors.push(log_moment(&u, &b, log_power)?);
        factors.push(Expr::pow(inv_c, log_power).expect("nonnegative moment order"));
    }
    Some((
        Expr::mul(factors),
        half_strip(Expr::integer(0), exponent_sign),
    ))
}

fn log_moment(u: &Expr, b: &Expr, degree: usize) -> Option<Expr> {
    let log_b = if is_one(b) {
        Expr::integer(0)
    } else {
        Expr::apply("log", [b.clone()])
    };
    if degree >= isize::MAX as usize / size_of::<Expr>() {
        return None;
    }
    let mut moments = vec![Expr::integer(1)];
    let mut derivatives = Vec::new();
    for n in 0..degree {
        crate::check_cancelled().ok()?;
        let mut derivative = Expr::apply("PolyGamma", [Expr::integer(n), u.clone()]);
        if n == 0 {
            derivative = Expr::add([derivative, neg(log_b.clone())]);
        }
        derivatives.push(derivative);
        let mut binomial = BigInt::one();
        let mut terms = Vec::new();
        for j in 0..=n {
            crate::check_cancelled().ok()?;
            terms.push(Expr::mul([
                Expr::integer(binomial.clone()),
                derivatives[j].clone(),
                moments[n - j].clone(),
            ]));
            binomial = binomial * (n - j) / (j + 1);
        }
        moments.push(Expr::add(terms));
    }
    moments.pop()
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
        gamma(u.clone())?,
        gamma(Expr::add([d.clone(), neg(u)]))?,
        reciprocal(gamma(d)?),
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
            gamma(Expr::add([half_z.clone(), half]))?,
            reciprocal(gamma(Expr::add([Expr::integer(1), neg(half_z)]))?),
        ])
    } else {
        Expr::mul([
            gamma(z.clone())?,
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
        ExprView::Pow { base, exponent } => {
            if let ExprView::Pow {
                base: inner,
                exponent: inner_exponent,
            } = base.view()
            {
                return Some((inner, Expr::integer(inner_exponent * exponent)));
            }
            Some((base, Expr::integer(exponent.clone())))
        }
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

fn gamma(arg: Expr) -> Option<Expr> {
    if arg.as_rational().is_some_and(|value| {
        value.is_integer() && value.is_positive() && value.to_integer().to_u32().is_some()
    }) {
        crate::math::gamma(&arg).ok()
    } else {
        Some(Expr::apply("Gamma", [arg]))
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

const MAX_RATIONAL_DEGREE: usize = isize::MAX as usize / size_of::<GaussianRational>() - 1;

/// Inverts a supported Mellin transform on `x > 0`.
///
/// Gamma products use their natural strip. For proper rational functions over
/// the rationals with poles in Q(i), the default contour is to the right of
/// all poles and excluded values. A rational expression alone does not determine
/// its inverse: use [`inverse_mellin_transform_with_strip`] to choose another
/// strip. Values at jump discontinuities use the symmetric Heaviside convention.
pub fn inverse_mellin_transform(expr: &Expr, s: &Symbol, x: &Symbol) -> Option<Expr> {
    inverse(expr, s, x, None)
}

/// Inverts a supported Mellin transform on an explicitly selected open strip.
///
/// The supplied strip must be within the natural strip of a Gamma product. A
/// rational pole must lie outside the open strip; its side determines the
/// support of the corresponding inverse term. Endpoint poles are allowed.
pub fn inverse_mellin_transform_with_strip(
    expr: &Expr,
    s: &Symbol,
    x: &Symbol,
    strip: &ConvergenceStrip,
) -> Option<Expr> {
    inverse(expr, s, x, Some(strip))
}

fn inverse(expr: &Expr, s: &Symbol, x: &Symbol, strip: Option<&ConvergenceStrip>) -> Option<Expr> {
    if s == x
        || expr.contains_symbol(x)
        || strip.is_some_and(|strip| {
            strip
                .lower_bound()
                .into_iter()
                .chain(strip.upper_bound())
                .any(|bound| bound.free_symbols_iter().any(|sym| sym == s || sym == x))
        })
    {
        return None;
    }
    let facts = Assumptions::new();
    let mut parameters = Vec::new();
    let mut restrictions = Vec::new();
    for condition in expr.domain_conditions() {
        if condition_depends_on(condition, s) {
            let DomainCondition::NonZero(value) = condition else {
                return None;
            };
            restrictions.push(value);
        } else {
            if facts.decide_domain_condition(condition) == PredicateDecision::False {
                return None;
            }
            parameters.push(condition.clone());
        }
    }
    let x_symbol = x.clone();
    let x = Expr::symbol(x.name());
    let (constant, dependent) = constant_factor(expr, s);
    let result = if restrictions.is_empty()
        && let ExprView::Add(terms) = dependent.view()
    {
        Expr::add(
            terms
                .iter()
                .map(|term| inverse(term, s, &x_symbol, strip))
                .collect::<Option<Vec<_>>>()?,
        )
    } else if restrictions.is_empty()
        && let Some((result, natural)) = gamma_product(&dependent, s, x.clone(), &facts)
    {
        if strip.is_some_and(|strip| !natural.contains_strip(strip)) {
            return None;
        }
        result
    } else {
        for restriction in restrictions {
            crate::check_cancelled().ok()?;
            let value = bounded_rational(restriction, s)?;
            for polynomial in [value.numerator(), value.denominator()] {
                for (pole, _) in rational_poles(polynomial, s)? {
                    pole_side(pole.real_part(), strip, &facts)?;
                }
            }
        }
        if expr.as_rational().is_some_and(Zero::is_zero) {
            Expr::integer(0)
        } else {
            rational_inverse(&dependent, s, x, strip, &facts)?
        }
    };
    Some(Expr::mul([constant, result]).with_conditions(parameters))
}

fn gamma_product(
    expr: &Expr,
    s: &Symbol,
    x: Expr,
    facts: &Assumptions,
) -> Option<(Expr, ConvergenceStrip)> {
    let mut gammas = Vec::new();
    let mut scale = Vec::new();
    let mut constant = Vec::new();
    for factor in product_factors(expr) {
        if let Some(argument) = gamma_argument(factor) {
            gammas.push(affine(argument, s)?);
        } else {
            let (base, exponent) = power_parts(factor)?;
            if let Some(argument) = gamma_argument(base) {
                if exponent.as_rational() != Some(&BigRational::from_integer(2.into())) {
                    return None;
                }
                let gamma = affine(argument, s)?;
                gammas.extend([gamma.clone(), gamma]);
            } else {
                if base.contains_symbol(s) || !positive(base, facts) {
                    return None;
                }
                let (slope, intercept) = affine(&exponent, s)?;
                if sign(&slope, facts).is_none() && !slope.as_rational().is_some_and(Zero::is_zero)
                {
                    return None;
                }
                scale.push(positive_power(base.clone(), slope));
                constant.push(positive_power(base.clone(), intercept));
            }
        }
    }
    let mut y = Vec::with_capacity(scale.len() + 1);
    y.push(x);
    y.extend(scale.into_iter().map(reciprocal));
    let y = Expr::mul(y);
    let (value, strip) = match gammas.as_slice() {
        [(slope, offset)] => {
            let (weight, inv_slope, strip) = gamma_strip(slope, offset, facts)?;
            let t = positive_power(y, inv_slope);
            (
                Expr::mul([
                    weight,
                    positive_power(t.clone(), offset.clone()),
                    Expr::apply("exp", [neg(t)]),
                ]),
                strip,
            )
        }
        [(left_slope, left_offset), (right_slope, right_offset)] => gamma_pair(
            (left_slope, left_offset),
            (right_slope, right_offset),
            y,
            facts,
        )?,
        _ => return None,
    };
    constant.push(value);
    Some((Expr::mul(constant), strip))
}

fn gamma_pair(
    (first_slope, first_offset): (&Expr, &Expr),
    (second_slope, second_offset): (&Expr, &Expr),
    y: Expr,
    facts: &Assumptions,
) -> Option<(Expr, ConvergenceStrip)> {
    let (weight, inv_slope, first_strip) = gamma_strip(first_slope, first_offset, facts)?;
    let (_, _, second_strip) = gamma_strip(second_slope, second_offset, facts)?;
    let sum = Expr::add([first_offset.clone(), second_offset.clone()]);
    let t = positive_power(y, inv_slope);
    let value = if equal(first_slope, second_slope, facts) {
        let half = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
        let order = Expr::add([first_offset.clone(), neg(second_offset.clone())]);
        let argument = Expr::mul([Expr::integer(2), positive_power(t.clone(), half.clone())]);
        Expr::mul([
            Expr::integer(2),
            positive_power(t, Expr::mul([half, sum])),
            Expr::apply("BesselK", [order, argument]),
        ])
    } else if equal(first_slope, &neg(second_slope.clone()), facts) {
        if !positive(&complex_re(&sum, Some(facts)), facts) {
            return None;
        }
        Expr::mul([
            gamma(sum.clone())?,
            positive_power(t.clone(), first_offset.clone()),
            positive_power(Expr::add([Expr::integer(1), t]), neg(sum)),
        ])
    } else {
        return None;
    };
    Some((
        Expr::mul([weight, value]),
        first_strip.intersect(second_strip, facts)?,
    ))
}

fn gamma_argument(expr: &Expr) -> Option<&Expr> {
    let (head, arg) = unary(expr)?;
    matches!(head, "Gamma" | "gamma").then_some(arg)
}

fn gamma_strip(
    slope: &Expr,
    offset: &Expr,
    facts: &Assumptions,
) -> Option<(Expr, Expr, ConvergenceStrip)> {
    let slope_positive = sign(slope, facts)?;
    let inv_slope = reciprocal(slope.clone());
    let weight = if slope_positive {
        inv_slope.clone()
    } else {
        neg(inv_slope.clone())
    };
    let bound = Expr::mul([neg(inv_slope.clone()), complex_re(offset, Some(facts))]);
    Some((weight, inv_slope, half_strip(bound, slope_positive)))
}

fn equal(left: &Expr, right: &Expr, facts: &Assumptions) -> bool {
    facts.decide(&Predicate::equal(left.clone(), right.clone())) == PredicateDecision::True
}

fn rational_inverse(
    expr: &Expr,
    s: &Symbol,
    x: Expr,
    strip: Option<&ConvergenceStrip>,
    facts: &Assumptions,
) -> Option<Expr> {
    let rational = bounded_rational(expr, s)?;
    if rational.is_zero() {
        return Some(Expr::integer(0));
    }
    let numerator = dense(rational.numerator(), s)?;
    let denominator = dense(rational.denominator(), s)?;
    if numerator.degree() >= denominator.degree() {
        return None;
    }
    let log_x = neg(Expr::apply("log", [x.clone()]));
    let cutoff = Expr::add([Expr::integer(1), neg(x.clone())]);
    let mut terms = Vec::new();
    for (pole, multiplicity) in rational_poles(rational.denominator(), s)? {
        crate::check_cancelled().ok()?;
        let real_pole = Expr::from_normalized_rational(-pole.real_part());
        let right = pole_side(pole.real_part(), strip, facts)?;
        let support = if right {
            heaviside(cutoff.clone())
        } else {
            neg(heaviside(neg(cutoff.clone())))
        };
        let coefficients = quotient_series(&numerator, &denominator, &pole, multiplicity)?;
        let mut factorial = BigInt::one();
        let envelope = Expr::mul([support, positive_power(x.clone(), real_pole)]);
        let polynomial = Expr::add(coefficients.into_iter().rev().enumerate().map(
            |(degree, coefficient)| {
                let term = real_residue_term(&coefficient, &pole, &log_x, &factorial);
                factorial *= degree + 1;
                if degree == 0 {
                    term
                } else {
                    Expr::mul([
                        term,
                        Expr::pow(log_x.clone(), degree).expect("positive log power"),
                    ])
                }
            },
        ));
        terms.push(Expr::mul([envelope, polynomial]));
    }
    Some(Expr::add(terms))
}

fn real_residue_term(
    coefficient: &GaussianRational,
    pole: &GaussianRational,
    log_x: &Expr,
    factorial: &BigInt,
) -> Expr {
    if pole.is_real() {
        return Expr::from_normalized_rational(coefficient.real_part() / factorial);
    }
    let angle = Expr::mul([
        Expr::from_normalized_rational(pole.imaginary_part().clone()),
        log_x.clone(),
    ]);
    // Sum conjugate terms: 2 Re((a + ib) exp(i angle)).
    let twice_real =
        Expr::from_normalized_rational((coefficient.real_part() * BigInt::from(2)) / factorial);
    let minus_twice_imaginary = Expr::from_normalized_rational(
        (coefficient.imaginary_part() * BigInt::from(-2)) / factorial,
    );
    Expr::add([
        Expr::mul([twice_real, Expr::apply("cos", [angle.clone()])]),
        Expr::mul([minus_twice_imaginary, Expr::apply("sin", [angle])]),
    ])
}

fn bounded_rational(expr: &Expr, s: &Symbol) -> Option<RationalFunction> {
    fn degrees(expr: &Expr, s: &Symbol, remaining: &mut usize) -> Option<(usize, usize)> {
        crate::check_cancelled().ok()?;
        *remaining = remaining.checked_sub(1)?;
        let (num, den) = match expr.view() {
            ExprView::Rational(_) => (0, 0),
            ExprView::Symbol(symbol) if symbol == s => (1, 0),
            ExprView::Add(terms) => terms.iter().try_fold((0usize, 0usize), |(n, d), term| {
                let (u, v) = degrees(term, s, remaining)?;
                Some((n.checked_add(v)?.max(u.checked_add(d)?), d.checked_add(v)?))
            })?,
            ExprView::Mul(factors) => {
                factors.iter().try_fold((0usize, 0usize), |(n, d), term| {
                    let (u, v) = degrees(term, s, remaining)?;
                    Some((n.checked_add(u)?, d.checked_add(v)?))
                })?
            }
            ExprView::Pow { base, exponent } => {
                let (n, d) = degrees(base, s, remaining)?;
                let magnitude = exponent
                    .abs()
                    .to_usize()
                    .filter(|n| *n <= MAX_RATIONAL_DEGREE)?;
                if exponent.is_negative() {
                    (d.checked_mul(magnitude)?, n.checked_mul(magnitude)?)
                } else {
                    (n.checked_mul(magnitude)?, d.checked_mul(magnitude)?)
                }
            }
            _ => return None,
        };
        (num.max(den) <= MAX_RATIONAL_DEGREE).then_some((num, den))
    }
    degrees(expr, s, &mut 512)?;
    RationalFunction::from_expr_algebraic(expr).ok()
}

fn dense(polynomial: &Polynomial, s: &Symbol) -> Option<UniPolynomial> {
    UniPolynomial::from_polynomial(polynomial, s, MAX_RATIONAL_DEGREE).ok()
}

/// Returns all real poles and the positive-imaginary member of each conjugate pair.
fn rational_poles(polynomial: &Polynomial, s: &Symbol) -> Option<Vec<(GaussianRational, usize)>> {
    let FactorizationOutcome::Complete(factorization) =
        factor_univariate_polynomial(polynomial).ok()?
    else {
        return None;
    };
    factorization
        .factors()
        .iter()
        .map(|factor| {
            let polynomial = dense(factor.polynomial(), s)?;
            let pole = match polynomial.degree() {
                Some(1) => gaussian_real(-polynomial.coefficient(0)),
                Some(2) => {
                    let center = -polynomial.coefficient(1) / BigInt::from(2);
                    let imaginary_squared = polynomial.coefficient(0) - &center * &center;
                    if !imaginary_squared.is_positive() {
                        return None;
                    }
                    let (num, den) = (
                        imaginary_squared.numer().sqrt(),
                        imaginary_squared.denom().sqrt(),
                    );
                    if &num * &num != *imaginary_squared.numer()
                        || &den * &den != *imaginary_squared.denom()
                    {
                        return None;
                    }
                    GaussianRational::new(center, BigRational::new(num, den))
                        .expect("normalized pole")
                }
                _ => return None,
            };
            Some((pole, factor.multiplicity() as usize))
        })
        .collect()
}

fn pole_side(
    pole: &BigRational,
    strip: Option<&ConvergenceStrip>,
    facts: &Assumptions,
) -> Option<bool> {
    let Some(strip) = strip else {
        return Some(true);
    };
    let pole = Expr::from_normalized_rational(pole.clone());
    if strip
        .lower_bound()
        .is_some_and(|bound| at_or_above(bound, &pole, facts))
    {
        Some(true)
    } else if strip
        .upper_bound()
        .is_some_and(|bound| at_or_above(&pole, bound, facts))
    {
        Some(false)
    } else {
        None
    }
}

fn quotient_series(
    numerator: &UniPolynomial,
    denominator: &UniPolynomial,
    pole: &GaussianRational,
    order: usize,
) -> Option<Vec<GaussianRational>> {
    let numerator = taylor_coefficients(numerator.clone(), pole, 0, order)?;
    // A multiplicity-m zero contributes exactly m zero Taylor coefficients.
    let denominator = taylor_coefficients(denominator.clone(), pole, order, order)?;
    let mut coefficients: Vec<GaussianRational> = Vec::with_capacity(order);
    for (j, value) in numerator.into_iter().enumerate() {
        crate::check_cancelled().ok()?;
        let mut convolution = GaussianRational::zero();
        for (a, b) in denominator[1..=j].iter().zip(coefficients.iter().rev()) {
            crate::check_cancelled().ok()?;
            convolution = convolution + a.clone() * b.clone();
        }
        coefficients.push(
            (value - convolution)
                .try_div(&denominator[0])
                .expect("exact pole multiplicity"),
        );
    }
    Some(coefficients)
}

fn taylor_coefficients(
    mut polynomial: UniPolynomial,
    pole: &GaussianRational,
    start: usize,
    count: usize,
) -> Option<Vec<GaussianRational>> {
    let mut factorial = BigInt::one();
    for n in 0..start {
        crate::check_cancelled().ok()?;
        polynomial = polynomial.derivative();
        factorial *= n + 1;
    }
    (start..start.checked_add(count)?)
        .map(|degree| {
            crate::check_cancelled().ok()?;
            let value = if let Some(real) = pole.as_rational() {
                gaussian_real(polynomial.evaluate(real) / &factorial)
            } else {
                let value = polynomial
                    .degree()
                    .map_or_else(GaussianRational::zero, |n| {
                        (0..=n).rev().fold(GaussianRational::zero(), |sum, i| {
                            sum * pole.clone() + gaussian_real(polynomial.coefficient(i))
                        })
                    });
                value
                    .try_div(&GaussianRational::from_integer(factorial.clone()))
                    .expect("factorials are nonzero")
            };
            polynomial = polynomial.derivative();
            factorial *= degree + 1;
            Some(value)
        })
        .collect()
}

fn gaussian_real(value: BigRational) -> GaussianRational {
    GaussianRational::from_rational(value).expect("normalized rational")
}

#[cfg(test)]
mod tests {
    use super::super::assert_formula;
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
                gamma(Expr::symbol("s")).unwrap(),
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
            gamma(Expr::symbol("s")).unwrap()
        );
    }

    #[test]
    fn gamma_inverse_accepts_only_substrips_of_its_natural_strip() {
        let x = Symbol::new("x");
        let s = Expr::symbol("s");
        let transform = Expr::mul([
            gamma(s.clone()).unwrap(),
            gamma(Expr::add([Expr::integer(1), neg(s.clone())])).unwrap(),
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
    #[test]
    fn nested_denominator_power_matches_the_beta_pair() {
        let (x, s) = (Symbol::new("x"), Symbol::new("s"));
        let denominator = Expr::pow(Expr::add([Expr::integer(1), Expr::symbol("x")]), 2).unwrap();
        let input = Expr::pow(denominator, -1).unwrap();
        let (image, strip) = mellin_transform(&input, &x, &s).unwrap();
        assert_formula(&image, &crate::parse_expr("Gamma(s)*Gamma(2-s)").unwrap());
        assert_eq!(strip.lower_bound(), Some(&Expr::integer(0)));
        assert_eq!(strip.upper_bound(), Some(&Expr::integer(2)));
    }

    #[test]
    fn inverse_distributes_over_a_difference_of_gamma_images() {
        let (x, s) = (Symbol::new("x"), Symbol::new("s"));
        let signal = Expr::add([
            Expr::apply("exp", [Expr::mul([Expr::integer(-1), Expr::symbol("x")])]),
            Expr::mul([
                Expr::integer(-1),
                Expr::apply("exp", [Expr::mul([Expr::integer(-2), Expr::symbol("x")])]),
            ]),
        ]);
        let (image, _) = mellin_transform(&signal, &x, &s).unwrap();
        let strip = ConvergenceStrip::new(Some(Expr::integer(0)), None).unwrap();
        assert_formula(
            &inverse_mellin_transform_with_strip(&image, &s, &x, &strip).unwrap(),
            &signal,
        );
    }
}
