//! Exact scalar arithmetic for the fusion coherence checks.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
    simplify_full,
};
use symrs_algebra::ball::{ComplexBall, RealBall};
use symrs_algebra::extension::{
    AlgExtElem, AlgebraicExtension, ExtPoly, QuadraticRoot, RelativeAdjunction, merge_extensions,
    resolve_quadratic_root,
};
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_algebra::ntheory::{continued_fraction_rational, convergents};
use symrs_core::expr::exact_rational_sqrt;
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprView, check_cancelled, substitute};

const MAX_CONDUCTOR: usize = 256;
const MAX_RADICALS: usize = 12;
const MAX_DEPTH: usize = 96;
const MAX_WORK: usize = 32_768;
const MAX_BITS: u64 = 8_192;
const EMBEDDING_PRECISIONS: [u32; 4] = [32, 64, 128, 256];

/// Tests whether a defined scalar is provably zero. Unsupported inputs return `false`.
#[must_use]
pub fn expr_is_zero(expression: &Expr) -> bool {
    expr_zero_status(expression) == Some(true)
}

/// Simplifies exact scalars without assuming unproved domain conditions.
#[must_use]
pub fn expr_simplify(expression: &Expr) -> Expr {
    if expression.as_rational().is_some() && expression.domain_conditions().is_empty() {
        return expression.clone();
    }
    reduce_scalar(expression)
        .map(|result| result.expression)
        .or_else(|| symbolic_fallback(expression))
        .unwrap_or_else(|| expression.clone())
}

/// Conjugates exact scalars, leaving unsupported subexpressions under `Conjugate`.
#[must_use]
pub fn expr_conj(expression: &Expr) -> Expr {
    conjugate_expr(expression, 0, &mut HashMap::new())
}

pub(crate) fn expr_zero_status(expression: &Expr) -> Option<bool> {
    exact_zero_status(expression).or_else(|| exact_zero_status(&symbolic_fallback(expression)?))
}

fn symbolic_fallback(expression: &Expr) -> Option<Expr> {
    let candidate = simplify_full(expression, None)
        .with_conditions(expression.domain_conditions().iter().cloned());
    (candidate != *expression).then_some(candidate)
}

fn exact_zero_status(expression: &Expr) -> Option<bool> {
    if let Some(value) = expression
        .as_rational()
        .filter(|_| expression.domain_conditions().is_empty())
    {
        return Some(value.is_zero());
    }
    Some(reduce_scalar(expression)?.is_zero)
}

#[derive(Clone)]
struct Reduction {
    expression: Expr,
    is_zero: bool,
}

// Coherence and plaquette products repeatedly request the same guarded scalars.
// Keep only successful certificates, with a per-thread budget in DAG nodes.
struct Reductions {
    memo: HashMap<Expr, Reduction>,
    nodes: usize,
}

impl Reductions {
    fn get(&self, input: &Expr) -> Option<Reduction> {
        self.memo.get(input).cloned()
    }

    fn insert(&mut self, input: &Expr, reduced: Reduction) {
        let cost = input
            .node_count()
            .checked_add(reduced.expression.node_count());
        let Some(cost) = cost.filter(|&n| n <= MAX_WORK) else {
            return;
        };
        if self.nodes > MAX_WORK - cost {
            self.memo.clear();
            self.nodes = 0;
        }
        self.nodes += cost;
        self.memo.insert(input.clone(), reduced);
    }
}

fn reduce_scalar(expression: &Expr) -> Option<Reduction> {
    thread_local! {
        static REDUCTIONS: RefCell<Reductions> = RefCell::new(Reductions { memo: HashMap::new(), nodes: 0 });
    }
    check_cancelled().ok()?;
    if let Some(result) = REDUCTIONS.with_borrow(|cache| cache.get(expression)) {
        return Some(result);
    }
    let result =
        ScalarEvaluator::with_context(expression, |evaluator| evaluator.reduce(expression))?;
    REDUCTIONS.with_borrow_mut(|cache| cache.insert(expression, result.clone()));
    Some(result)
}

/// The angle divided by π, modulo two, for a syntactically recognized unit phase.
pub(crate) fn phase_argument(expression: &Expr) -> Option<BigRational> {
    let mut work = MAX_WORK;
    let angle = unit_phase(expression, 0, &mut work)?;
    if !expression.domain_conditions().is_empty() {
        ScalarEvaluator::with_context(expression, |evaluator| {
            evaluator.check_guards(expression, 1)
        })?;
    }
    let period = angle.denom() * BigInt::from(2);
    let remainder = angle.numer() % &period;
    let representative = if remainder.is_negative() {
        remainder + period
    } else {
        remainder
    };
    Some(BigRational::new(representative, angle.denom().clone()))
}

/// The angle divided by π for a root of unity presented by exact radicals.
pub(in crate::topological_order) fn algebraic_phase_argument(
    expression: &Expr,
) -> Option<BigRational> {
    ScalarEvaluator::with_context(expression, |evaluator| {
        let value = evaluator.evaluate(expression, 0)?;
        evaluator.identify_phase(&value)
    })
}

fn primitive_phase_ball(order: usize, precision: BinaryPrecision) -> Option<ComplexBall> {
    let angle = ComplexBall::from_rationals(&BigRational::zero(), &ratio(2, order), precision);
    ComplexBall::pi(precision).ok()?.mul(&angle).exp().ok()
}

fn conjugate_expr(expression: &Expr, depth: usize, memo: &mut HashMap<Expr, Expr>) -> Expr {
    let opaque = || Expr::apply("conjugate", [expression.clone()]);
    if depth > MAX_DEPTH || memo.len() > MAX_WORK {
        return opaque();
    }
    if let Some(value) = memo.get(expression) {
        return value.clone();
    }
    let mut conj = |value: &Expr| conjugate_expr(value, depth + 1, memo);
    let value = match expression.view() {
        ExprView::Rational(_) | ExprView::RationalPow { .. } => expression.clone(),
        ExprView::Add(terms) => Expr::add(terms.iter().map(&mut conj)),
        ExprView::Mul(factors) => Expr::mul(factors.iter().map(&mut conj)),
        ExprView::Pow { base, exponent } => {
            Expr::pow(conj(base), exponent.clone()).unwrap_or_else(|_| opaque())
        }
        ExprView::Function { function, args } => match (function.name(), args) {
            ("I", []) => -expression.clone(),
            ("Pi" | "E", []) => expression.clone(),
            ("Conjugate" | "conjugate", [arg]) => arg.clone(),
            ("Exp" | "exp", [arg]) if phase_angle(arg, true).is_some() => {
                Expr::apply(function.name(), [-arg.clone()])
            }
            ("Cos" | "cos" | "Sin" | "sin", [arg]) if phase_angle(arg, false).is_some() => {
                expression.clone()
            }
            ("Exp" | "exp" | "Cos" | "cos" | "Sin" | "sin", [arg]) => {
                Expr::apply(function.name(), [conj(arg)])
            }
            ("Sqrt" | "sqrt", [_]) if reduce_scalar(expression).is_some() => expression.clone(),
            _ => opaque(),
        },
        ExprView::Symbol(_) => opaque(),
    }
    .with_conditions(expression.domain_conditions().iter().cloned());
    memo.insert(expression.clone(), value.clone());
    value
}

// The ordered, guarded radicands fix the primitive element and its positive
// embedding. Never mix unrelated towers just because the conductors coincide.
#[derive(Eq, Hash, PartialEq)]
struct ScalarBasis {
    conductor: usize,
    radicands: Vec<Expr>,
}

#[derive(Default)]
struct ScalarContexts {
    fields: HashMap<ScalarBasis, ScalarEvaluator>,
    nodes: usize,
}

// Scalar arithmetic lives in one certified simple field. Each adjunction records
// how to transport earlier values and which real embedding its new root denotes.
struct ScalarEvaluator {
    conductor: usize,
    zeta: AlgExtElem,
    generator: Expr,
    roots: Vec<(AlgExtElem, RelativeAdjunction)>,
    memo: HashMap<Expr, AlgExtElem>,
    guards: HashSet<DomainCondition>,
    work: usize,
}

impl ScalarEvaluator {
    fn with_context<T>(
        expression: &Expr,
        evaluate: impl FnOnce(&mut ScalarEvaluator) -> Option<T>,
    ) -> Option<T> {
        thread_local! {
            static CONTEXTS: RefCell<ScalarContexts> = RefCell::default();
        }
        let basis = required_basis(expression)?;
        // Check the evaluator out: failed or cancelled partial towers must not
        // be retained, and scalar evaluation must not hold a cache borrow.
        let cached = CONTEXTS.with_borrow_mut(|cache| {
            let evaluator = cache.fields.remove(&basis)?;
            cache.nodes -= evaluator.retained_nodes();
            Some(evaluator)
        });
        let mut evaluator = cached.or_else(|| Self::new(basis.conductor))?;
        evaluator.work = MAX_WORK;
        let result = evaluate(&mut evaluator)?;
        let cost = evaluator.retained_nodes();
        if cost <= MAX_WORK {
            CONTEXTS.with_borrow_mut(|cache| {
                if cache.nodes > MAX_WORK - cost {
                    *cache = ScalarContexts::default();
                }
                cache.nodes += cost;
                cache.fields.insert(basis, evaluator);
            });
        }
        Some(result)
    }

    fn retained_nodes(&self) -> usize {
        // Charge the field even when the caller only checked guards.
        1 + self.memo.len() + self.guards.len()
    }

    fn new(conductor: usize) -> Option<Self> {
        let zeta = if conductor <= 2 {
            let (rationals, _) = merge_extensions(&[]).ok()?;
            if conductor == 1 {
                rationals.one()
            } else {
                rationals.one().neg()
            }
        } else {
            cyclotomic_field(conductor)?.generator()
        };
        Some(Self {
            conductor,
            generator: zeta.field().generator_expr().clone(),
            zeta,
            roots: Vec::new(),
            memo: HashMap::new(),
            guards: HashSet::new(),
            work: MAX_WORK,
        })
    }

    fn reduce(&mut self, expression: &Expr) -> Option<Reduction> {
        let value = self.evaluate(expression, 0)?;
        let reduced = if let Some(rational) = value.as_rational() {
            Expr::from(rational)
        } else {
            let normal = self.to_expr(&value)?;
            // Keep Q(i) in Cartesian form even for a shorter reciprocal like I⁻¹.
            let gaussian = self.conductor == 4 && self.roots.is_empty();
            if gaussian || normal.node_count() < expression.node_count() {
                normal
            } else {
                expression.clone()
            }
        };
        Some(Reduction {
            expression: reduced,
            is_zero: value.is_zero(),
        })
    }

    fn evaluate(&mut self, expression: &Expr, depth: usize) -> Option<AlgExtElem> {
        check_cancelled().ok()?;
        if depth > MAX_DEPTH {
            return None;
        }
        if let Some(value) = self.memo.get(expression) {
            if value.field().degree() == self.zeta.field().degree() {
                return Some(value.clone());
            }
            let lifted = self.lift(value.clone())?;
            self.memo.insert(expression.clone(), lifted.clone());
            return Some(lifted);
        }
        self.work = self.work.checked_sub(1)?;
        let next = depth.checked_add(1)?;
        self.check_guards(expression, next)?;
        let value = match expression.view() {
            ExprView::Rational(value) => self.zeta.field().from_rational(value.clone()),
            ExprView::Add(terms) => {
                let mut sum = self.zeta.field().zero();
                for term in terms {
                    let value = self.evaluate(term, next)?;
                    sum = bounded(self.lift(sum)?.add(&value).ok()?)?;
                }
                sum
            }
            ExprView::Mul(factors) => {
                let mut product = self.zeta.field().one();
                for factor in factors {
                    let value = self.evaluate(factor, next)?;
                    product = bounded(self.lift(product)?.mul(&value).ok()?)?;
                }
                product
            }
            ExprView::Pow { base, exponent } => {
                bounded_power(self.evaluate(base, next)?, exponent.to_i32()?)?
            }
            ExprView::RationalPow { base, exponent } if exponent.denom() == &BigInt::from(2) => {
                bounded_power(self.sqrt(base, next)?, exponent.numer().to_i32()?)?
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("Sqrt" | "sqrt", [arg]) => self.sqrt(arg, next)?,
                ("I", []) => self.phase(&ratio(1, 2))?,
                ("Exp" | "exp", [arg]) => self.phase(&phase_angle(arg, true)?)?,
                ("Cos" | "cos" | "Sin" | "sin", [arg]) => {
                    let root = self.phase(&phase_angle(arg, false)?)?;
                    let inverse = root.inverse().ok()?;
                    let twice = if matches!(function.name(), "Cos" | "cos") {
                        root.add(&inverse).ok()?
                    } else {
                        root.sub(&inverse)
                            .ok()?
                            .mul(&self.phase(&ratio(-1, 2))?)
                            .ok()?
                    };
                    twice
                        .mul(&self.zeta.field().from_rational(ratio(1, 2)))
                        .ok()?
                }
                ("Conjugate" | "conjugate", [arg]) => {
                    let value = self.evaluate(arg, next)?;
                    self.conjugate(&value)?
                }
                _ => return None,
            },
            _ => return None,
        };
        let value = bounded(value)?;
        self.memo.insert(expression.clone(), value.clone());
        Some(value)
    }

    fn check_guards(&mut self, expression: &Expr, depth: usize) -> Option<()> {
        for guard in expression.domain_conditions() {
            if !self.guards.contains(guard) {
                self.check_guard(guard, depth)?;
                self.guards.insert(guard.clone());
            }
        }
        Some(())
    }

    fn check_guard(&mut self, guard: &DomainCondition, depth: usize) -> Option<()> {
        match guard {
            DomainCondition::NonZero(arg) => {
                let value = self.evaluate(arg, depth)?;
                (!value.is_zero()).then_some(())
            }
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [arg]) => {
                    let value = self.evaluate(arg, depth)?;
                    (self.real_sign(&value)? != Ordering::Less).then_some(())
                }
                (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                    let exponent = exponent.as_rational()?;
                    if exponent.denom() != &BigInt::from(2) {
                        return None;
                    }
                    let value = self.evaluate(base, depth)?;
                    let sign = self.real_sign(&value)?;
                    (sign == Ordering::Greater
                        || (sign == Ordering::Equal && exponent.is_positive()))
                    .then_some(())
                }
                _ => None,
            },
        }
    }

    fn sqrt(&mut self, arg: &Expr, depth: usize) -> Option<AlgExtElem> {
        let radicand = self.evaluate(arg, depth)?;
        match self.real_sign(&radicand)? {
            Ordering::Less => return None,
            Ordering::Equal => return Some(radicand),
            Ordering::Greater => {}
        }
        let field = radicand.field();
        if let Some(rational) = radicand.as_rational()
            && let Some(root) = exact_rational_sqrt(&rational)
        {
            return Some(field.from_rational(root));
        }
        if self.roots.len() >= MAX_RADICALS {
            return None;
        }
        let quadratic =
            ExtPoly::new(field, vec![radicand.neg(), field.zero(), field.one()]).ok()?;
        let step =
            match resolve_quadratic_root(&quadratic, Expr::symbol("_fusion_primitive")).ok()? {
                QuadraticRoot::Adjoined(step) => step,
                QuadraticRoot::Split(root) => {
                    return match self.real_sign(&root)? {
                        Ordering::Less => Some(root.neg()),
                        Ordering::Greater => Some(root),
                        Ordering::Equal => None,
                    };
                }
            };
        self.zeta = step.lift(&self.zeta).ok()?;
        let root = step.new_root().clone();
        self.generator = &self.generator
            + Expr::from(step.scale().clone()) * Expr::apply("sqrt", [arg.without_conditions()]);
        self.roots.push((radicand, step));
        Some(root)
    }

    fn lift(&self, mut value: AlgExtElem) -> Option<AlgExtElem> {
        // Each irreducible quadratic doubles the degree. Only the suffix added
        // after this memo entry or partial sum was computed needs replaying.
        for (_, step) in &self.roots {
            if step.field().degree() > value.field().degree() {
                value = step.lift(&value).ok()?;
            }
        }
        Some(value)
    }

    fn phase(&self, angle: &BigRational) -> Option<AlgExtElem> {
        let phase = angle / BigInt::from(2);
        let p = (phase.numer() % phase.denom()).to_i64()?;
        let order = phase.denom().to_usize()?;
        let stride = i64::try_from(self.conductor.checked_div(order)?).ok()?;
        self.zeta.pow(p.checked_mul(stride)?).ok()
    }

    fn conjugate(&self, value: &AlgExtElem) -> Option<AlgExtElem> {
        if self.conductor <= 2 {
            return Some(value.clone());
        }
        // θ = ζ + Σ cⱼ√rⱼ and all adjoined roots are real.
        let field = self.zeta.field();
        let image = field
            .generator()
            .sub(&self.zeta)
            .ok()?
            .add(&self.zeta.inverse().ok()?)
            .ok()?;
        ExtPoly::from_rationals(field, value.power_basis().coefficients().iter().cloned())
            .evaluate(&image)
            .ok()
    }

    fn real_sign(&self, value: &AlgExtElem) -> Option<Ordering> {
        if let Some(rational) = value.as_rational() {
            return Some(rational.cmp(&BigRational::zero()));
        }
        if self.conductor > 2 && self.conjugate(value)? != *value {
            return None;
        }
        // Equality and reality are field identities. Only strict sign uses
        // interval separation in the embedding fixed by the positive roots.
        for bits in EMBEDDING_PRECISIONS {
            check_cancelled().ok()?;
            let Some(generator) = self.generator_ball(BinaryPrecision::new(bits).ok()?) else {
                continue;
            };
            let ball = value_ball(value, &generator)?;
            if ball.real().is_strictly_positive() {
                return Some(Ordering::Greater);
            }
            if ball.real().is_strictly_negative() {
                return Some(Ordering::Less);
            }
        }
        None
    }

    fn generator_ball(&self, precision: BinaryPrecision) -> Option<ComplexBall> {
        let mut generator = if self.conductor <= 2 {
            ComplexBall::zero(precision)
        } else {
            primitive_phase_ball(self.conductor, precision)?
        };
        for (radicand, step) in &self.roots {
            let root = value_ball(radicand, &generator)?.real().sqrt().ok()?;
            let scaled = root.mul(&RealBall::from_rational(step.scale(), precision));
            generator = generator.add(&ComplexBall::from_real(scaled));
        }
        Some(generator)
    }

    fn identify_phase(&self, value: &AlgExtElem) -> Option<BigRational> {
        if let Some(real) = value.as_rational() {
            return if real.is_one() {
                Some(BigRational::zero())
            } else if (-real).is_one() {
                Some(BigRational::one())
            } else {
                None
            };
        }
        for bits in EMBEDDING_PRECISIONS {
            check_cancelled().ok()?;
            let precision = BinaryPrecision::new(bits).ok()?;
            let Some(generator) = self.generator_ball(precision) else {
                continue;
            };
            let target = value_ball(value, &generator)?;
            if !target.norm_squared().contains(&BigRational::one()) {
                return None;
            }
            let Ok(log) = target.ln() else {
                continue;
            };
            let turns = log
                .imaginary()
                .div(&RealBall::pi(precision).ok()?.mul_int(2))
                .ok()?;
            // Fractions with denominator ≤ Q are separated by at least 1/Q².
            // A narrower argument enclosure isolates at most one, and by
            // Legendre it must be a continued-fraction convergent of the center.
            if turns.radius() >= &ratio(1, 2 * MAX_CONDUCTOR * MAX_CONDUCTOR) {
                continue;
            }
            let terms = continued_fraction_rational(turns.midpoint());
            let candidate = convergents(&terms)
                .into_iter()
                .take_while(|x| x.denom() <= &BigInt::from(MAX_CONDUCTOR))
                .find(|x| turns.contains(x))?;
            let q = candidate.denom().to_i32()?;
            if !bounded_power(value.clone(), q)?.is_one() {
                return None;
            }
            let positive = if candidate.is_negative() {
                candidate + BigRational::one()
            } else {
                candidate
            };
            return Some(positive * BigInt::from(2));
        }
        None
    }

    fn to_expr(&self, value: &AlgExtElem) -> Option<Expr> {
        if self.roots.is_empty() {
            return Some(value.to_expr());
        }
        let generator = value.field().generator_expr().clone();
        substitute(
            &value.to_expr(),
            &HashMap::from([(generator, self.generator.clone())]),
        )
        .ok()
    }
}

fn value_ball(value: &AlgExtElem, generator: &ComplexBall) -> Option<ComplexBall> {
    let precision = generator.precision();
    let mut result = ComplexBall::zero(precision);
    for coefficient in value.power_basis().coefficients().iter().rev() {
        check_cancelled().ok()?;
        let term = RealBall::from_rational(coefficient, precision);
        result = result.mul(generator).add(&ComplexBall::from_real(term));
    }
    Some(result)
}

fn bounded(value: AlgExtElem) -> Option<AlgExtElem> {
    (value.coefficient_bits() <= MAX_BITS).then_some(value)
}

// AlgExtElem::pow has no intermediate height budget. Check after each
// multiplication so a large exponent cannot allocate an unbounded coefficient.
fn bounded_power(mut value: AlgExtElem, exponent: i32) -> Option<AlgExtElem> {
    if exponent == 0 {
        return (!value.is_zero()).then(|| value.field().one());
    }
    if exponent < 0 {
        value = bounded(value.inverse().ok()?)?;
    }
    let mut result = value.field().one();
    let mut power = exponent.unsigned_abs();
    while power != 0 {
        check_cancelled().ok()?;
        if power & 1 != 0 {
            result = bounded(result.mul(&value).ok()?)?;
        }
        power >>= 1;
        if power != 0 {
            value = bounded(value.mul(&value).ok()?)?;
        }
    }
    Some(result)
}

fn exceeded_bits(value: &BigRational) -> bool {
    value.numer().bits().max(value.denom().bits()) > MAX_BITS
}

fn ratio(numerator: i64, denominator: usize) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn unit_phase(expression: &Expr, depth: usize, work: &mut usize) -> Option<BigRational> {
    if depth > MAX_DEPTH {
        return None;
    }
    check_cancelled().ok()?;
    *work = work.checked_sub(1)?;
    let next = depth + 1;
    let result = match expression.view() {
        ExprView::Rational(r) if r.is_one() => BigRational::zero(),
        ExprView::Rational(r) if r == &ratio(-1, 1) => BigRational::one(),
        ExprView::Mul(factors) => factors
            .iter()
            .try_fold(BigRational::zero(), |sum, factor| {
                Some(sum + unit_phase(factor, next, work)?)
            })?,
        ExprView::Pow { base, exponent } if exponent.bits() <= MAX_BITS => {
            unit_phase(base, next, work)? * exponent
        }
        ExprView::Function { function, args } => match (function.name(), args) {
            ("I", []) => ratio(1, 2),
            ("Exp" | "exp", [arg]) => phase_angle(arg, true)?,
            ("Conjugate" | "conjugate", [arg]) => -unit_phase(arg, next, work)?,
            _ => return None,
        },
        _ => return None,
    };
    (!exceeded_bits(&result)).then_some(result)
}

fn phase_angle(expression: &Expr, imaginary: bool) -> Option<BigRational> {
    if expression.is_zero() {
        return Some(BigRational::zero());
    }
    let factors = match expression.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expression),
    };
    let mut seen_pi = false;
    let mut seen_i = false;
    let mut rational = BigRational::one();
    for factor in factors {
        match factor.view() {
            ExprView::Rational(value) => rational *= value,
            ExprView::Function { function, args: [] } => match function.name() {
                "Pi" if !seen_pi => seen_pi = true,
                "I" if imaginary && !seen_i => seen_i = true,
                _ => return None,
            },
            _ => return None,
        }
    }
    (seen_pi && seen_i == imaginary && !exceeded_bits(&rational)).then_some(rational)
}

fn phase_order(angle: &BigRational) -> Option<usize> {
    (angle / BigInt::from(2)).denom().to_usize()
}

fn bounded_lcm(left: usize, right: usize) -> Option<usize> {
    let (mut a, mut b) = (left, right);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let result = (left / a).checked_mul(right)?;
    (result <= MAX_CONDUCTOR).then_some(result)
}

fn required_basis(expression: &Expr) -> Option<ScalarBasis> {
    enum Visit<'a> {
        Expression(&'a Expr),
        Root(&'a Expr),
    }
    let mut conductor = 1;
    let mut radicands = Vec::new();
    let mut seen = HashSet::new();
    let mut pending = vec![Visit::Expression(expression)];
    while let Some(visit) = pending.pop() {
        check_cancelled().ok()?;
        let node = match visit {
            Visit::Expression(node) => node,
            Visit::Root(arg) => {
                radicands.push(arg.clone());
                continue;
            }
        };
        if !seen.insert(node) {
            continue;
        }
        if seen.len() > MAX_WORK {
            return None;
        }
        // Follow evaluation order: guards and nested roots precede the root
        // they qualify, so the generator presentation is independent of cache history.
        let order = match node.view() {
            ExprView::RationalPow { base, .. } => {
                pending.push(Visit::Root(base));
                None
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("Sqrt" | "sqrt", [arg]) => {
                    pending.push(Visit::Root(arg));
                    None
                }
                ("I", []) => Some(4),
                ("Exp" | "exp", [arg]) => Some(phase_order(&phase_angle(arg, true)?)?),
                ("Cos" | "cos", [arg]) => Some(phase_order(&phase_angle(arg, false)?)?),
                ("Sin" | "sin", [arg]) => {
                    Some(bounded_lcm(phase_order(&phase_angle(arg, false)?)?, 4)?)
                }
                _ => None,
            },
            _ => None,
        };
        if let Some(order) = order {
            conductor = bounded_lcm(conductor, order)?;
        } else {
            pending.extend(node.children().iter().rev().map(Visit::Expression));
        }
        for guard in node.domain_conditions().iter().rev() {
            match guard {
                DomainCondition::NonZero(arg) => pending.push(Visit::Expression(arg)),
                DomainCondition::Predicate { args, .. } => {
                    pending.extend(args.iter().rev().map(Visit::Expression))
                }
            }
        }
    }
    Some(ScalarBasis {
        conductor,
        radicands,
    })
}

fn cyclotomic_field(order: usize) -> Option<AlgebraicExtension> {
    let generator = match order {
        4 => Expr::exact_constant(ExactConstant::ImaginaryUnit),
        _ => Expr::apply(
            "exp",
            [Expr::mul([
                Expr::from(ratio(2, order)),
                Expr::exact_constant(ExactConstant::Pi),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            ])],
        ),
    };
    AlgebraicExtension::cyclotomic(order, generator).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root(value: Expr) -> Expr {
        Expr::pow_rational(value, ratio(1, 2)).unwrap()
    }

    fn phase(numerator: i64, denominator: usize) -> Expr {
        Expr::apply(
            "exp",
            [Expr::mul([
                Expr::from(ratio(numerator, denominator)),
                Expr::exact_constant(ExactConstant::Pi),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            ])],
        )
    }

    #[test]
    fn certifies_the_selected_branch_in_dependent_radical_towers() {
        let a = root(Expr::integer(2)) * root(Expr::integer(3));
        let b = root(Expr::integer(6));
        assert_eq!(expr_zero_status(&(&b - &a)), Some(true));
        assert_eq!(expr_zero_status(&(&b + &a)), Some(false));
        let reciprocal = Expr::pow(&b + &a, -1).unwrap();
        assert!(expr_is_zero(
            &(Expr::integer(2) * &a * reciprocal - Expr::integer(1))
        ));
        let reciprocal = Expr::pow(&b - &a, -1).unwrap();
        assert_eq!(expr_zero_status(&reciprocal), None);
        let b = root(Expr::integer(8));
        assert_eq!(
            expr_simplify(&(root(Expr::integer(2)) * b)),
            Expr::integer(4)
        );
    }

    #[test]
    fn certifies_nested_positive_and_inverse_radicals() {
        let x = (root(Expr::integer(5)) - Expr::integer(1)) * Expr::from(ratio(1, 2));
        let y = root(x.clone());
        assert_eq!(expr_conj(&y), y);
        assert!(expr_is_zero(&(&x * &x + &y * &y - Expr::integer(1))));
        let y_inverse = Expr::pow_rational(x, ratio(-1, 2)).unwrap();
        assert_eq!(expr_simplify(&(y * y_inverse)), Expr::integer(1));
    }

    #[test]
    fn certifies_cyclotomic_sums_products_and_conjugates() {
        let zeta = phase(2, 5);
        let sum = Expr::add((0..5).map(|i| phase(2 * i, 5)));
        assert!(expr_is_zero(&sum));
        assert!(expr_is_zero(&(&zeta * expr_conj(&zeta) - Expr::integer(1))));
        assert!(expr_is_zero(
            &(phase(1, 6) * phase(1, 3) - Expr::exact_constant(ExactConstant::ImaginaryUnit))
        ));
        assert_eq!(expr_zero_status(&(phase(2, 7) - phase(2, 5))), Some(false));
    }

    #[test]
    fn extracts_phase_angles_from_signed_products_powers_and_conjugates() {
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let inverse = Expr::pow(phase(1, 3), -1).unwrap();
        let value = -i * inverse;
        assert_eq!(phase_argument(&value), Some(ratio(7, 6)));
        assert_eq!(phase_argument(&expr_conj(&value)), Some(ratio(5, 6)));
        assert!(phase_argument(&Expr::integer(2)).is_none());
    }

    #[test]
    fn combines_cyclotomic_and_radical_values_without_a_false_branch() {
        let a = phase(1, 4) + phase(-1, 4);
        let b = root(Expr::integer(2));
        assert_eq!(expr_zero_status(&(&a - &b)), Some(true));
        assert_eq!(expr_zero_status(&(&a + &b)), Some(false));
        let cos = Expr::apply(
            "cos",
            [Expr::from(ratio(1, 4)) * Expr::exact_constant(ExactConstant::Pi)],
        );
        assert!(expr_is_zero(&(Expr::integer(2) * cos - b)));
    }

    #[test]
    fn phase_isolation_handles_the_cut_and_conductor_boundary() {
        assert_eq!(
            algebraic_phase_argument(&Expr::integer(-1)),
            Some(ratio(1, 1))
        );
        assert_eq!(
            algebraic_phase_argument(&Expr::integer(1)),
            Some(ratio(0, 1))
        );
        assert_eq!(
            algebraic_phase_argument(&phase(-1, 128)),
            Some(ratio(255, 128))
        );
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let non_root = Expr::from(ratio(3, 5)) + i * Expr::from(ratio(4, 5));
        assert_eq!(algebraic_phase_argument(&non_root), None);
    }

    #[test]
    fn algebraic_phase_requires_a_proven_root_of_unity() {
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let eighth = (Expr::integer(1) - i) * root(Expr::from(ratio(1, 2)));
        assert_eq!(algebraic_phase_argument(&eighth), Some(ratio(7, 4)));
        let nearby = eighth + Expr::from(BigRational::new(1.into(), BigInt::one() << 48));
        assert_eq!(algebraic_phase_argument(&nearby), None);
    }

    #[test]
    fn conjugation_fixes_real_adjunctions_but_inverts_the_cyclotomic_generator() {
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let z = i + root(Expr::integer(2));
        let conjugate = Expr::apply("conjugate", [z.clone()]);
        assert_eq!(
            exact_zero_status(&(z * conjugate - Expr::integer(3))),
            Some(true)
        );
    }

    #[test]
    fn square_root_of_a_square_selects_the_nonnegative_element() {
        let sqrt_two = root(Expr::integer(2));
        let radicand = Expr::integer(3) - Expr::integer(2) * &sqrt_two;
        let positive = Expr::apply("sqrt", [radicand]);
        assert_eq!(
            exact_zero_status(&(positive - &sqrt_two + Expr::integer(1))),
            Some(true)
        );
        let negative = Expr::apply("sqrt", [sqrt_two - Expr::integer(2)]);
        assert_eq!(exact_zero_status(&negative), None);
    }

    #[test]
    fn conjugation_commutes_with_entire_functions_and_preserves_guards() {
        let theta = Expr::symbol("theta");
        let theta = theta.with_domain_condition(DomainCondition::NonZero(theta.clone()));
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        let arg = &i * &theta;
        let conjugated_arg = -i * Expr::apply("conjugate", [theta]);
        for head in ["exp", "Cos", "sin"] {
            let expression = Expr::apply(head, [arg.clone()]);
            assert_eq!(
                expr_conj(&expression),
                Expr::apply(head, [conjugated_arg.clone()])
            );
            assert!(expr_zero_status(&expression).is_none());
        }
    }

    #[test]
    fn repeated_reductions_keep_their_own_domain_conditions() {
        let root_two = root(Expr::integer(2));
        let identity = root_two * root(Expr::integer(8)) - Expr::integer(4);
        let guarded = identity.with_domain_condition(DomainCondition::NonZero(Expr::symbol("u")));
        assert_eq!(exact_zero_status(&identity), Some(true));
        assert_eq!(exact_zero_status(&guarded), None);
        assert_eq!(exact_zero_status(&identity), Some(true));
    }

    #[test]
    fn cached_scalar_certificates_still_observe_cancellation() {
        let value = phase(1, 4);
        assert_eq!(exact_zero_status(&value), Some(false));
        assert_eq!(algebraic_phase_argument(&value), Some(ratio(1, 4)));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert_eq!(exact_zero_status(&value), None);
            assert_eq!(algebraic_phase_argument(&value), None);
        });
    }

    #[test]
    fn shared_towers_keep_radical_signs_and_guards_separate() {
        let r = root(Expr::integer(2));
        let a = Expr::apply("sqrt", [Expr::integer(3) - Expr::integer(2) * &r]);
        let b = Expr::apply("sqrt", [Expr::integer(3) + Expr::integer(2) * &r]);
        let identity = &a * &b - Expr::integer(1);
        assert_eq!(exact_zero_status(&identity), Some(true));
        let invalid = a.with_domain_condition(DomainCondition::NonZero(Expr::integer(0)));
        assert_eq!(exact_zero_status(&(invalid * &b - Expr::integer(1))), None);
        assert_eq!(exact_zero_status(&(&b - &r - Expr::integer(1))), Some(true));
        assert_eq!(exact_zero_status(&identity), Some(true));
    }

    #[test]
    fn symbolic_fallback_proves_identities_without_dropping_source_guards() {
        let x = Expr::symbol("x");
        let sin = Expr::pow(Expr::apply("sin", [x.clone()]), 2).unwrap();
        let cos = Expr::pow(Expr::apply("cos", [x.clone()]), 2).unwrap();
        let residual = sin + cos - Expr::integer(1);
        assert_eq!(exact_zero_status(&residual), None);
        assert_eq!(expr_zero_status(&residual), Some(true));
        let guard = DomainCondition::NonZero(x);
        let guarded = residual.with_domain_condition(guard.clone());
        assert_eq!(
            expr_simplify(&guarded),
            Expr::integer(0).with_domain_condition(guard)
        );
        assert_eq!(expr_zero_status(&guarded), None);
    }

    #[test]
    fn unknown_and_invalid_domains_do_not_certify_zero() {
        let x = Expr::symbol("x");
        let zero = Expr::integer(0).with_domain_condition(DomainCondition::NonZero(x.clone()));
        assert!(!expr_is_zero(&zero));
        assert_eq!(expr_simplify(&zero), zero);
        assert_eq!(expr_conj(&x), Expr::apply("conjugate", [x]));
        let singular = Expr::apply("sqrt", [Expr::integer(-1)]);
        assert!(expr_zero_status(&singular).is_none());
        let hidden_guard =
            Expr::integer(0).with_domain_condition(DomainCondition::NonZero(Expr::integer(0)));
        assert!(expr_zero_status(&hidden_guard).is_none());
    }
}
