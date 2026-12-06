use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use symrs::math::{
    cos_integral, cosh_integral, erf, erfi, exp_integral_ei, fresnel_c, fresnel_s, log_integral,
    polylog, sin_integral, sinh_integral,
};
use symrs_core::{ExactConstant, Expr, ExprView, Symbol, pattern::Pattern};

use super::shape::{
    add, affine, call, capture, linear_parts, literal, mul, neg, pow, power, q, ratio, root, unary,
    variable,
};
use crate::{CompiledRule, RuleInput, RulePlan, integ_rule};

pub(super) const RULES: &[CompiledRule] = &[
    integ_rule!(
        "elliptic-first-kind-factored-quartic",
        710,
        elliptic_first_kind_pattern,
        elliptic_first_kind
    ),
    integ_rule!("ei-logarithmic-pole", 700, logarithmic_pole_pattern, |i| {
        logarithmic_pole(i, true)
    }),
    integ_rule!(
        "logarithmic-pole-reduction",
        700,
        logarithmic_pole_pattern,
        |i| logarithmic_pole(i, false)
    ),
    integ_rule!("gaussian-decay", 595, |x| quadratic_call(x, "exp"), |i| {
        gaussian(i, false, true)
    }),
    integ_rule!("gaussian-growth", 595, |x| quadratic_call(x, "exp"), |i| {
        gaussian(i, false, false)
    }),
    integ_rule!(
        "shifted-gaussian-decay",
        595,
        |x| quadratic_call(x, "exp"),
        |i| gaussian(i, true, true)
    ),
    integ_rule!(
        "shifted-gaussian-growth",
        595,
        |x| quadratic_call(x, "exp"),
        |i| gaussian(i, true, false)
    ),
    integ_rule!(
        "quadratic-exp-times-linear",
        690,
        gaussian_moment_pattern,
        |i| gaussian_moment(i, Moment::Linear)
    ),
    integ_rule!(
        "even-moment-of-centered-gaussian",
        687,
        gaussian_moment_pattern,
        |i| gaussian_moment(i, Moment::CenteredEven)
    ),
    integ_rule!(
        "odd-moment-of-centered-gaussian",
        687,
        gaussian_moment_pattern,
        |i| gaussian_moment(i, Moment::CenteredOdd)
    ),
    integ_rule!(
        "shifted-quadratic-exponential-moment",
        687,
        gaussian_moment_pattern,
        |i| gaussian_moment(i, Moment::Shifted)
    ),
    integ_rule!("fresnel-sine", 590, |x| quadratic_call(x, "sin"), |i| {
        fresnel(i, true)
    }),
    integ_rule!("fresnel-cosine", 590, |x| quadratic_call(x, "cos"), |i| {
        fresnel(i, false)
    }),
    integ_rule!(
        "exponential-integral",
        695,
        |x| over_x(x, "exp", true),
        exponential_over_x
    ),
    integ_rule!("sine-integral", 695, |x| over_x(x, "sin", false), |i| {
        scaled_integral(i, sin_integral)
    }),
    integ_rule!("cosine-integral", 695, |x| over_x(x, "cos", false), |i| {
        scaled_integral(i, cos_integral)
    }),
    integ_rule!(
        "hyperbolic-sine-integral",
        695,
        |x| over_x(x, "sinh", false),
        |i| scaled_integral(i, sinh_integral)
    ),
    integ_rule!(
        "hyperbolic-cosine-integral",
        695,
        |x| over_x(x, "cosh", false),
        |i| scaled_integral(i, cosh_integral)
    ),
    integ_rule!(
        "logarithmic-integral",
        615,
        |x| power(call("log", affine(x)), literal(-1)),
        reciprocal_log
    ),
    integ_rule!(
        "dilogarithm-unit-affine-log-over-x",
        695,
        |x| over_x(x, "log", true),
        dilogarithm
    ),
];

fn elliptic_first_kind_pattern(x: &Symbol) -> Pattern {
    let quadratic = |constant: &str, coefficient: &str| {
        add([
            mul([power(variable(x), literal(2)), capture(coefficient)]),
            Pattern::opt_add_term(constant),
        ])
    };
    let product = mul([quadratic("a", "b"), quadratic("c", "d")]);
    Pattern::Alt(vec![
        power(
            product.clone(),
            Pattern::Literal(Expr::rational(-1, 2).expect("one half is a valid exponent")),
        ),
        power(
            power(
                product,
                Pattern::Literal(Expr::rational(1, 2).expect("one half is a valid exponent")),
            ),
            literal(-1),
        ),
    ])
}

fn elliptic_first_kind(input: &RuleInput<'_>) -> Option<RulePlan> {
    let rational = |name| input.binding(name).as_rational().cloned();
    let (a, b) = (rational("a")?, rational("b")?);
    let (c, d) = (rational("c")?, rational("d")?);
    if !a.is_positive() || !c.is_positive() || !b.is_negative() || !d.is_negative() {
        return None;
    }
    let first_scale = -b;
    let second_scale = -d;
    let first_ratio = &a / &first_scale;
    let second_ratio = &c / &second_scale;
    let (first_ratio, first_scale, second_constant, second_ratio) = if first_ratio < second_ratio {
        (first_ratio, first_scale, c, second_ratio)
    } else if first_ratio > second_ratio {
        (second_ratio, second_scale, a, first_ratio)
    } else {
        return None;
    };
    let parameter = &first_ratio / &second_ratio;
    let inverse_root = Expr::pow_rational(
        Expr::from_normalized_rational(first_ratio),
        BigRational::new((-1).into(), 2.into()),
    )
    .ok()?;
    let amplitude = Expr::apply("ArcSin", [Expr::mul([inverse_root, input.x()])]);
    let elliptic = symrs::math::rubi_function(
        "EllipticF",
        vec![amplitude, Expr::from_normalized_rational(parameter)],
    )
    .ok()?;
    let coefficient = Expr::pow_rational(
        Expr::from_normalized_rational(&first_scale * &second_constant),
        BigRational::new((-1).into(), 2.into()),
    )
    .ok()?;
    Some(RulePlan::new(Expr::mul([coefficient, elliptic])))
}

fn logarithmic_pole_pattern(x: &Symbol) -> Pattern {
    mul([
        power(variable(x), Pattern::opt_pow_exp("m")),
        power(call("log", variable(x)), super::shape::capture("n")),
    ])
}

fn logarithmic_pole(input: &RuleInput<'_>, simple: bool) -> Option<RulePlan> {
    let integer = |name| {
        let value = input.binding(name).as_rational()?;
        value
            .is_integer()
            .then(|| value.to_integer().to_i64())
            .flatten()
    };
    let m = integer("m")?;
    let n = integer("n")?;
    if m == -1 || m.unsigned_abs() > 16 || !(-16..=-1).contains(&n) || (n == -1) != simple {
        return None;
    }
    let x = input.x();
    let logarithm = unary("log", x.clone());
    if simple {
        return Some(RulePlan::new(exp_integral_ei(Expr::mul([
            Expr::integer(m + 1),
            logarithm,
        ]))));
    }
    let lower = pow(logarithm, n + 1);
    Some(
        RulePlan::new(Expr::mul([
            q(1, n + 1),
            pow(x.clone(), m + 1),
            lower.clone(),
        ]))
        .with_integral(q(m + 1, -n - 1), Expr::mul([pow(x, m), lower])),
    )
}

fn quadratic_call(x: &Symbol, head: &str) -> Pattern {
    call(
        head,
        super::shape::add([
            mul([power(variable(x), literal(2)), Pattern::opt_mul_factor("a")]),
            Pattern::opt_add_term("lower"),
        ]),
    )
}

fn gaussian_moment_pattern(x: &Symbol) -> Pattern {
    mul([
        power(variable(x), Pattern::opt_pow_exp("m")),
        quadratic_call(x, "exp"),
    ])
}

struct Quadratic {
    square: Expr,
    linear: Expr,
    constant: Expr,
}

impl Quadratic {
    fn from_match(input: &RuleInput<'_>) -> Option<Self> {
        let square = input.binding("a");
        if zero(square) || !input.is_constant(square) {
            return None;
        }
        let lower = input.binding("lower");
        let terms = match lower.view() {
            ExprView::Add(terms) => terms,
            _ => std::slice::from_ref(lower),
        };
        let x = input.x();
        let mut linear = Vec::new();
        let mut constant = Vec::new();
        for term in terms {
            if input.is_constant(term) {
                constant.push(term.clone());
                continue;
            }
            let factors = match term.view() {
                ExprView::Mul(factors) => factors,
                _ => std::slice::from_ref(term),
            };
            let mut coefficient = Vec::new();
            let mut variable_seen = false;
            for factor in factors {
                if !variable_seen && factor == &x {
                    variable_seen = true;
                } else if input.is_constant(factor) {
                    coefficient.push(factor.clone());
                } else {
                    return None;
                }
            }
            if !variable_seen {
                return None;
            }
            linear.push(Expr::mul(coefficient));
        }
        Some(Self {
            square: square.clone(),
            linear: Expr::add(linear),
            constant: Expr::add(constant),
        })
    }

    fn evaluate(&self, x: &Expr) -> Expr {
        Expr::add([
            Expr::mul([self.square.clone(), pow(x.clone(), 2)]),
            Expr::mul([self.linear.clone(), x.clone()]),
            self.constant.clone(),
        ])
    }

    fn gaussian(self, x: Expr, shifted: bool, decay: bool) -> Option<RulePlan> {
        let Self {
            square: a,
            linear: b,
            constant: c,
        } = self;
        if shifted == zero(&b) || negative_orientation(&a) != decay {
            return None;
        }
        let scale = root(if decay { neg(a.clone()) } else { a.clone() });
        let center = Expr::add([
            x,
            ratio(b.clone(), Expr::mul([Expr::integer(2), a.clone()]))?,
        ]);
        let offset = Expr::add([c, neg(ratio(pow(b, 2), Expr::mul([Expr::integer(4), a]))?)]);
        let argument = Expr::mul([scale.clone(), center]);
        let value = if decay { erf(argument) } else { erfi(argument) };
        let primitive = ratio(
            Expr::mul([
                q(1, 2),
                root(Expr::exact_constant(ExactConstant::Pi)),
                exp(offset),
                value,
            ]),
            scale,
        )?;
        Some(RulePlan::new(primitive))
    }

    fn moment(self, x: &Expr, m: i64, kind: Moment) -> Option<RulePlan> {
        let centered = zero(&self.linear);
        let applicable = match kind {
            Moment::Linear => m == 1,
            Moment::CenteredEven => centered && m % 2 == 0,
            Moment::CenteredOdd => centered && m > 1 && m % 2 != 0,
            Moment::Shifted => !centered && m > 1,
        };
        if !applicable {
            return None;
        }
        let exponential = exp(self.evaluate(x));
        let term = |degree| Expr::mul([pow(x.clone(), degree), exponential.clone()]);
        let divisor = Expr::mul([Expr::integer(2), self.square]);
        if matches!(kind, Moment::Shifted) {
            return shifted_moment(m, x, exponential, &divisor, self.linear);
        }
        // Integration by parts with d(exp(Q)) = (2ax + b) exp(Q) dx.
        let mut plan = RulePlan::new(ratio(term(m - 1), divisor.clone())?);
        if !centered {
            plan = plan.with_integral(ratio(neg(self.linear), divisor.clone())?, term(m - 1));
        }
        if m > 1 {
            plan = plan.with_integral(ratio(Expr::integer(1 - m), divisor)?, term(m - 2));
        }
        Some(plan)
    }

    fn fresnel(self, x: Expr, sine: bool) -> Option<RulePlan> {
        if !zero(&self.linear) || !zero(&self.constant) {
            return None;
        }
        let negative = negative_orientation(&self.square);
        let magnitude = if negative {
            neg(self.square)
        } else {
            self.square
        };
        let scale = root(ratio(
            Expr::mul([Expr::integer(2), magnitude]),
            Expr::exact_constant(ExactConstant::Pi),
        )?);
        let argument = Expr::mul([scale.clone(), x]);
        let value = if sine && negative {
            neg(fresnel_s(argument))
        } else if sine {
            fresnel_s(argument)
        } else {
            fresnel_c(argument)
        };
        Some(RulePlan::new(ratio(value, scale)?))
    }
}

fn gaussian(input: &RuleInput<'_>, shifted: bool, decay: bool) -> Option<RulePlan> {
    Quadratic::from_match(input)?.gaussian(input.x(), shifted, decay)
}

#[derive(Clone, Copy)]
enum Moment {
    Linear,
    CenteredEven,
    CenteredOdd,
    Shifted,
}

fn gaussian_moment(input: &RuleInput<'_>, kind: Moment) -> Option<RulePlan> {
    let order = input.binding("m").as_rational()?;
    let m = order.to_integer().to_i64()?;
    if !order.is_integer() || !(1..=24).contains(&m) {
        return None;
    }
    Quadratic::from_match(input)?.moment(&input.x(), m, kind)
}

fn shifted_moment(
    m: i64,
    x: &Expr,
    exponential: Expr,
    divisor: &Expr,
    b: Expr,
) -> Option<RulePlan> {
    // J_n = exp(Q) P_n + c_n J_0. Evolve the polynomial coefficients and
    // the single recursive weight together, rather than building a branching tree.
    let reciprocal = pow(divisor.clone(), -1);
    let previous_weight = Expr::mul([neg(b), reciprocal.clone()]);
    let zero = Expr::integer(0);
    let mut older = vec![Expr::integer(1)];
    let mut previous = vec![previous_weight.clone(), reciprocal.clone()];
    for n in 2..=m {
        let older_weight = Expr::mul([Expr::integer(1 - n), reciprocal.clone()]);
        let mut current: Vec<_> = (0..n as usize)
            .map(|degree| {
                Expr::add([
                    Expr::mul([previous_weight.clone(), previous[degree].clone()]),
                    Expr::mul([
                        older_weight.clone(),
                        older.get(degree).unwrap_or(&zero).clone(),
                    ]),
                ])
            })
            .collect();
        current.push(reciprocal.clone());
        older = previous;
        previous = current;
    }
    let polynomial = Expr::add(
        previous
            .iter()
            .skip(1)
            .zip(0..)
            .map(|(coefficient, degree)| Expr::mul([coefficient.clone(), pow(x.clone(), degree)])),
    );
    Some(
        RulePlan::new(Expr::mul([exponential.clone(), polynomial]))
            .with_integral(previous[0].clone(), exponential),
    )
}

fn fresnel(input: &RuleInput<'_>, sine: bool) -> Option<RulePlan> {
    Quadratic::from_match(input)?.fresnel(input.x(), sine)
}

fn over_x(x: &Symbol, head: &str, offset: bool) -> Pattern {
    let argument = if offset {
        affine(x)
    } else {
        mul([variable(x), Pattern::opt_mul_factor("b")])
    };
    mul([power(variable(x), literal(-1)), call(head, argument)])
}

fn exponential_over_x(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    let argument = Expr::mul([b.clone(), input.x()]);
    Some(RulePlan::new(Expr::mul([
        exp(a.clone()),
        exp_integral_ei(argument),
    ])))
}

fn scaled_integral(input: &RuleInput<'_>, special: fn(Expr) -> Expr) -> Option<RulePlan> {
    let b = input.binding("b");
    if zero(b) || !input.is_constant(b) {
        return None;
    }
    Some(RulePlan::new(special(Expr::mul([b.clone(), input.x()]))))
}

fn reciprocal_log(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    let argument = Expr::add([a.clone(), Expr::mul([b.clone(), input.x()])]);
    Some(RulePlan::new(ratio(
        log_integral(argument).ok()?,
        b.clone(),
    )?))
}

fn dilogarithm(input: &RuleInput<'_>) -> Option<RulePlan> {
    let (a, b) = linear_parts(input)?;
    if a != &Expr::integer(1) {
        return None;
    }
    let argument = neg(Expr::mul([b.clone(), input.x()]));
    Some(RulePlan::new(neg(polylog(2, argument).ok()?)))
}

fn exp(argument: Expr) -> Expr {
    if zero(&argument) {
        Expr::integer(1)
    } else {
        unary("exp", argument)
    }
}

fn zero(expression: &Expr) -> bool {
    expression.as_rational().is_some_and(Zero::is_zero)
}

// An unproved symbolic sign selects a local real branch where the root exists.
fn negative_orientation(expression: &Expr) -> bool {
    match expression.view() {
        ExprView::Rational(r) => r.is_negative(),
        ExprView::Mul(factors) => factors
            .iter()
            .any(|factor| factor.as_rational().is_some_and(Signed::is_negative)),
        _ => false,
    }
}
