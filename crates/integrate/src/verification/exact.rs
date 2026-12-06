use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::Polynomial;
use symrs_core::{Expr, ExprView, Symbol, traversal::free_symbols};

use phase::{Atom, Basis, PhaseGrid};

/// Prove zero in the rational-function field after exact local identities.
/// Non-arithmetic subexpressions are atoms, not numerical approximations.
pub(crate) fn proves_zero(residual: &Expr) -> bool {
    let mut normalizer = Normalizer {
        fuel: 16_384,
        memo: HashMap::new(),
    };
    let Some(normalized) = normalizer.expression(residual, 0) else {
        return false;
    };
    if is_zero(&normalized) {
        return true;
    }
    let occupied = free_symbols(&normalized);
    let proves = |phase| {
        Field::new(occupied.clone(), phase)
            .convert(&normalized)
            .is_some_and(|f| f.numerator.is_zero())
    };
    proves(None)
        || [Basis::Rays, Basis::Terms].into_iter().any(|basis| {
            PhaseGrid::for_expression(&normalized, basis).is_some_and(|grid| proves(Some(grid)))
        })
}

struct Normalizer {
    fuel: usize,
    memo: HashMap<Expr, Expr>,
}

impl Normalizer {
    fn use_fuel(&mut self, cost: usize) -> Option<()> {
        self.fuel = self.fuel.checked_sub(cost)?;
        Some(())
    }

    fn expression(&mut self, expression: &Expr, depth: usize) -> Option<Expr> {
        if depth > 128 {
            return None;
        }
        if let Some(cached) = self.memo.get(expression) {
            return Some(cached.clone());
        }
        self.use_fuel(1)?;
        let result = match expression.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => expression.clone(),
            ExprView::Add(terms) => {
                let terms = terms
                    .iter()
                    .map(|arg| self.expression(arg, depth + 1))
                    .collect::<Option<Vec<_>>>()?;
                Expr::add(terms)
            }
            ExprView::Mul(factors) => {
                let factors = factors
                    .iter()
                    .map(|arg| self.expression(arg, depth + 1))
                    .collect::<Option<Vec<_>>>()?;
                self.product(factors)?
            }
            ExprView::Pow { base, exponent } => {
                let base = self.expression(base, depth + 1)?;
                self.power(base, exponent.to_i64()?)?
            }
            ExprView::RationalPow { base, exponent } => {
                let base = self.expression(base, depth + 1)?;
                self.fractional_power(base, exponent)?
            }
            ExprView::Function { function, args } => {
                let args = args
                    .iter()
                    .map(|arg| self.expression(arg, depth + 1))
                    .collect::<Option<Vec<_>>>()?;
                if let [argument] = args.as_slice() {
                    self.unary(function.name(), argument.clone())?
                } else {
                    Expr::apply(function.name(), args)
                }
            }
        };
        self.memo.insert(expression.clone(), result.clone());
        Some(result)
    }

    fn unary(&mut self, name: &str, argument: Expr) -> Option<Expr> {
        match name {
            "exp" | "Exp" => Some(exp(argument)),
            "sin" | "cos" | "sinh" | "cosh" => {
                let negative = self.product(vec![Expr::integer(-1), argument.clone()])?;
                if negative < argument {
                    let call = Expr::apply(name, [negative]);
                    if matches!(name, "sin" | "sinh") {
                        return Some(Expr::mul([Expr::integer(-1), call]));
                    }
                    return Some(call);
                }
                Some(Expr::apply(name, [argument]))
            }
            _ => Some(Expr::apply(name, [argument])),
        }
    }

    fn fractional_power(&mut self, base: Expr, exponent: &BigRational) -> Option<Expr> {
        if exponent.denom() != &2.into() {
            return Expr::pow_rational(base, exponent.clone()).ok();
        }
        if let Some(value) = base.as_rational() {
            if let Some(root) = rational_square_root(value.clone()) {
                return self.power(root, exponent.numer().to_i64()?);
            }
            return Expr::pow_rational(base, exponent.clone()).ok();
        }
        let ExprView::Add(terms) = base.view() else {
            return Expr::pow_rational(base, exponent.clone()).ok();
        };
        let mut parts: Vec<_> = terms.iter().map(coefficient).collect();
        parts.sort_unstable_by(|(_, a), (_, b)| a.cmp(b));
        let scale = parts[0].0.abs();
        if scale.is_one() {
            return Expr::pow_rational(base, exponent.clone()).ok();
        }
        let normalized = Expr::add(parts.into_iter().map(|(coefficient, term)| {
            Expr::mul([Expr::from_normalized_rational(coefficient / &scale), term])
        }));
        let scale = self.fractional_power(Expr::from_normalized_rational(scale), exponent)?;
        self.product(vec![
            scale,
            Expr::pow_rational(normalized, exponent.clone()).ok()?,
        ])
    }

    fn power(&mut self, base: Expr, exponent: i64) -> Option<Expr> {
        if exponent == 1 {
            return Some(base);
        }
        if exponent.unsigned_abs() > 64 {
            return None;
        }
        match base.view() {
            ExprView::RationalPow {
                base,
                exponent: rational,
            } => Expr::pow_rational(
                base.clone(),
                rational * BigRational::from_integer(exponent.into()),
            )
            .ok(),
            ExprView::Mul(factors) => {
                let factors = factors
                    .iter()
                    .map(|factor| self.power(factor.clone(), exponent))
                    .collect::<Option<Vec<_>>>()?;
                self.product(factors)
            }
            ExprView::Add(_) if (2..=4).contains(&exponent) => {
                self.product(vec![base; exponent as usize])
            }
            ExprView::Function { function, args }
                if function.name() == "exp" && args.len() == 1 =>
            {
                Some(exp(
                    self.product(vec![Expr::integer(exponent), args[0].clone()])?
                ))
            }
            _ => Expr::pow(base, exponent).ok(),
        }
    }

    fn product(&mut self, factors: Vec<Expr>) -> Option<Expr> {
        let mut monomials = vec![vec![]];
        for factor in factors {
            if let ExprView::Add(terms) = factor.view() {
                self.use_fuel(monomials.len().checked_mul(terms.len())?)?;
                monomials = monomials
                    .into_iter()
                    .flat_map(|row| {
                        terms.iter().map(move |term| {
                            let mut row = row.clone();
                            row.push(term.clone());
                            row
                        })
                    })
                    .collect();
            } else {
                self.use_fuel(monomials.len())?;
                for row in &mut monomials {
                    row.push(factor.clone());
                }
            }
        }
        Some(Expr::add(monomials.into_iter().map(monomial)))
    }
}

fn coefficient(term: &Expr) -> (BigRational, Expr) {
    if let Some(value) = term.as_rational() {
        return (value.clone(), Expr::integer(1));
    }
    if let ExprView::Mul(factors) = term.view()
        && let Some((first, rest)) = factors.split_first()
        && let Some(value) = first.as_rational()
    {
        return (value.clone(), Expr::mul(rest.iter().cloned()));
    }
    (BigRational::one(), term.clone())
}

// Move square factors out of a small positive rational square root. Larger
// constants stay exact opaque roots rather than requiring factorization.
fn rational_square_root(value: BigRational) -> Option<Expr> {
    let denominator = value.denom().to_u64()?;
    let mut remainder = value.numer().to_u64()?.checked_mul(denominator)?;
    if remainder == 0 {
        return Some(Expr::integer(0));
    }
    if remainder > 1_000_000 {
        return None;
    }
    let mut extracted = 1u64;
    let mut radicand = 1u64;
    let mut divisor = 2u64;
    while divisor * divisor <= remainder {
        let mut odd = false;
        while remainder % divisor == 0 {
            remainder /= divisor;
            if odd {
                extracted *= divisor;
            }
            odd = !odd;
        }
        if odd {
            radicand *= divisor;
        }
        divisor += 1;
    }
    Some(Expr::mul([
        Expr::rational(extracted, denominator).ok()?,
        Expr::pow_rational(
            Expr::integer(radicand * remainder),
            BigRational::new(1.into(), 2.into()),
        )
        .ok()?,
    ]))
}

fn monomial(mut factors: Vec<Expr>) -> Expr {
    let mut phase = Vec::new();
    let mut arithmetic = Vec::new();
    while let Some(factor) = factors.pop() {
        match factor.view() {
            ExprView::Mul(children) => factors.extend(children.iter().cloned()),
            ExprView::Function { function, args }
                if function.name() == "exp" && args.len() == 1 =>
            {
                phase.push(args[0].clone())
            }
            _ => arithmetic.push(factor),
        }
    }
    if !phase.is_empty() {
        arithmetic.push(exp(Expr::add(phase)));
    }
    Expr::mul(arithmetic)
}

fn exp(argument: Expr) -> Expr {
    let (scalar, term) = coefficient(&argument);
    if scalar.is_integer()
        && let ExprView::Function { function, args } = term.view()
        && matches!(function.name(), "log" | "Log")
        && let [base] = args
        && let Some(power) = scalar.to_integer().to_i64()
        && power.unsigned_abs() <= 64
        && let Ok(value) = Expr::pow(base.clone(), power)
    {
        return value;
    }
    if is_zero(&argument) {
        Expr::integer(1)
    } else {
        Expr::apply("exp", [argument])
    }
}

fn is_zero(expression: &Expr) -> bool {
    expression.as_rational().is_some_and(Zero::is_zero)
}

struct Fraction {
    numerator: Polynomial,
    denominator: Polynomial,
}

impl Fraction {
    fn polynomial(numerator: Polynomial) -> Self {
        Self {
            numerator,
            denominator: Polynomial::one(),
        }
    }

    fn invert(self) -> Option<Self> {
        (!self.numerator.is_zero()).then_some(Self {
            numerator: self.denominator,
            denominator: self.numerator,
        })
    }
}

struct Field {
    atoms: BTreeMap<Atom, Symbol>,
    occupied: BTreeSet<Symbol>,
    next: usize,
    fuel: usize,
    phase: Option<PhaseGrid>,
}

impl Field {
    fn new(occupied: BTreeSet<Symbol>, phase: Option<PhaseGrid>) -> Self {
        Self {
            atoms: BTreeMap::new(),
            occupied,
            next: 0,
            fuel: 16_384,
            phase,
        }
    }

    fn multiply(&mut self, a: &Polynomial, b: &Polynomial) -> Option<Polynomial> {
        self.fuel = self
            .fuel
            .checked_sub(a.term_count().max(1).checked_mul(b.term_count().max(1))?)?;
        a.mul(b).ok()
    }

    fn add(&mut self, a: Fraction, b: Fraction) -> Option<Fraction> {
        if a.numerator.is_zero() {
            return Some(b);
        }
        if b.numerator.is_zero() {
            return Some(a);
        }
        if a.denominator == b.denominator {
            return Some(Fraction {
                numerator: a.numerator.add(&b.numerator),
                denominator: a.denominator,
            });
        }
        let left = self.multiply(&a.numerator, &b.denominator)?;
        let right = self.multiply(&b.numerator, &a.denominator)?;
        Some(Fraction {
            numerator: left.add(&right),
            denominator: self.multiply(&a.denominator, &b.denominator)?,
        })
    }

    fn product(&mut self, a: &Fraction, b: &Fraction) -> Option<Fraction> {
        Some(Fraction {
            numerator: self.multiply(&a.numerator, &b.numerator)?,
            denominator: self.multiply(&a.denominator, &b.denominator)?,
        })
    }

    fn power(&mut self, mut value: Fraction, exponent: i64) -> Option<Fraction> {
        let mut result = Fraction::polynomial(Polynomial::one());
        if exponent < 0 {
            value = value.invert()?;
        }
        let mut remaining = exponent.unsigned_abs();
        while remaining != 0 {
            if remaining % 2 == 1 {
                result = self.product(&result, &value)?;
            }
            remaining /= 2;
            if remaining != 0 {
                value = self.product(&value, &value)?;
            }
        }
        Some(result)
    }

    fn convert(&mut self, expression: &Expr) -> Option<Fraction> {
        match expression.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => Some(Fraction::polynomial(
                Polynomial::from_expr(expression).ok()?,
            )),
            ExprView::Function { function, args } => {
                if let (Some(grid), [arg]) = (self.phase, args)
                    && let Some(head) = phase::Head::from_name(function.name())
                {
                    return self.angle(head, arg, grid);
                }
                self.opaque(expression)
            }
            ExprView::RationalPow { base, exponent } => self.radical(base, exponent),
            ExprView::Add(terms) => {
                terms
                    .iter()
                    .try_fold(Fraction::polynomial(Polynomial::zero()), |sum, term| {
                        let term = self.convert(term)?;
                        self.add(sum, term)
                    })
            }
            ExprView::Mul(factors) => factors.iter().try_fold(
                Fraction::polynomial(Polynomial::one()),
                |product, factor| {
                    let factor = self.convert(factor)?;
                    self.product(&product, &factor)
                },
            ),
            ExprView::Pow { base, exponent } => {
                let base = self.convert(base)?;
                self.power(base, exponent.to_i64()?)
            }
        }
    }

    fn radical(&mut self, base: &Expr, exponent: &BigRational) -> Option<Fraction> {
        let numerator = exponent.numer().to_i64()?;
        let denominator = exponent.denom().to_i64()?;
        if numerator.unsigned_abs() > 64 || denominator > 24 {
            return None;
        }
        let integer = numerator.div_euclid(denominator);
        let remainder = numerator.rem_euclid(denominator);
        let root = Expr::pow_rational(base.clone(), BigRational::new(1.into(), denominator.into()))
            .ok()?;
        let root = if root.as_rational().is_some() {
            self.convert(&root)?
        } else {
            self.opaque(&root)?
        };
        let radical = self.power(root, remainder)?;
        if integer == 0 {
            return Some(radical);
        }
        let base = self.convert(base)?;
        let power = self.power(base, integer)?;
        self.product(&radical, &power)
    }

    fn opaque(&mut self, value: &Expr) -> Option<Fraction> {
        Some(Fraction::polynomial(self.atom(Atom::Opaque(value.clone()))))
    }

    fn atom(&mut self, atom: Atom) -> Polynomial {
        let symbol = self.atoms.entry(atom).or_insert_with(|| {
            loop {
                let candidate = Symbol::new(format!("__cas_integration_atom{}", self.next));
                self.next += 1;
                if !self.occupied.contains(&candidate) {
                    break candidate;
                }
            }
        });
        Polynomial::from_expr(&Expr::symbol(symbol.name())).expect("formal atom is a polynomial")
    }
}

mod phase {
    use num_rational::BigRational;
    use num_traits::ToPrimitive;
    use symrs::Polynomial;
    use symrs_core::{Expr, ExprView};

    use super::{Field, Fraction, coefficient};

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    pub(super) enum Axis {
        Circular,
        Hyperbolic,
    }

    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    pub(super) enum Atom {
        Opaque(Expr),
        HalfAngle(Axis, Expr),
    }

    #[derive(Clone, Copy)]
    enum Projection {
        Sine,
        Cosine,
        Tangent,
        Cotangent,
        Secant,
        Cosecant,
        Exponential,
    }

    pub(super) struct Head(Axis, Projection);

    impl Head {
        pub(super) fn from_name(name: &str) -> Option<Self> {
            use Axis::{Circular, Hyperbolic};
            use Projection::*;
            let (axis, projection) = match name {
                "sin" | "Sin" => (Circular, Sine),
                "cos" | "Cos" => (Circular, Cosine),
                "tan" | "Tan" => (Circular, Tangent),
                "cot" | "Cot" => (Circular, Cotangent),
                "sec" | "Sec" => (Circular, Secant),
                "csc" | "Csc" => (Circular, Cosecant),
                "sinh" | "Sinh" => (Hyperbolic, Sine),
                "cosh" | "Cosh" => (Hyperbolic, Cosine),
                "tanh" | "Tanh" => (Hyperbolic, Tangent),
                "coth" | "Coth" => (Hyperbolic, Cotangent),
                "sech" | "Sech" => (Hyperbolic, Secant),
                "csch" | "Csch" => (Hyperbolic, Cosecant),
                "exp" | "Exp" => (Hyperbolic, Exponential),
                _ => return None,
            };
            Some(Self(axis, projection))
        }
    }

    #[derive(Clone, Copy)]
    pub(super) struct PhaseGrid {
        denominator: i64,
        basis: Basis,
    }

    #[derive(Clone, Copy)]
    pub(super) enum Basis {
        Rays,
        Terms,
    }

    impl Basis {
        fn coordinates(self, argument: &Expr) -> Vec<(BigRational, Expr)> {
            let mut parts: Vec<_> = terms(argument).iter().map(coefficient).collect();
            if matches!(self, Self::Rays) && parts.len() > 1 {
                parts.sort_unstable_by(|(_, a), (_, b)| a.cmp(b));
                let scale = parts[0].0.clone();
                let ray = Expr::add(parts.into_iter().map(|(value, term)| {
                    Expr::mul([Expr::from_normalized_rational(value / &scale), term])
                }));
                return vec![(scale, ray)];
            }
            parts
        }
    }

    impl PhaseGrid {
        pub(super) fn for_expression(expr: &Expr, basis: Basis) -> Option<Self> {
            let mut common = 1;
            let mut seen = false;
            let mut remaining = vec![expr];
            while let Some(node) = remaining.pop() {
                if let ExprView::Function { function, args } = node.view()
                    && Head::from_name(function.name()).is_some()
                    && let [argument] = args
                {
                    seen = true;
                    for (scale, _) in basis.coordinates(argument) {
                        let denominator = scale.denom().to_i64()?;
                        common = (common / gcd(common, denominator)).checked_mul(denominator)?;
                        if common > 256 {
                            return None;
                        }
                    }
                }
                remaining.extend(node.children());
            }
            seen.then_some(Self {
                denominator: common,
                basis,
            })
        }
    }

    fn gcd(mut a: i64, mut b: i64) -> i64 {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }

    fn terms(argument: &Expr) -> &[Expr] {
        match argument.view() {
            ExprView::Add(terms) => terms,
            _ => std::slice::from_ref(argument),
        }
    }

    // These are homogeneous coordinates for an angle: (sin, cos) or (sinh,
    // cosh) share one denominator. A common rational phase grid ensures that
    // x, x/2, and 2*x use powers of the same formal half-angle generator.
    struct Rotation {
        sine: Polynomial,
        cosine: Polynomial,
        denominator: Polynomial,
    }

    impl Rotation {
        fn identity() -> Self {
            Self {
                sine: Polynomial::zero(),
                cosine: Polynomial::one(),
                denominator: Polynomial::one(),
            }
        }

        fn project(self, head: Projection) -> Option<Fraction> {
            use Projection::*;
            let (numerator, denominator) = match head {
                Sine => (self.sine, self.denominator),
                Cosine => (self.cosine, self.denominator),
                Tangent => (self.sine, self.cosine),
                Cotangent => (self.cosine, self.sine),
                Secant => (self.denominator, self.cosine),
                Cosecant => (self.denominator, self.sine),
                Exponential => (self.cosine.add(&self.sine), self.denominator),
            };
            (!denominator.is_zero()).then_some(Fraction {
                numerator,
                denominator,
            })
        }
    }

    impl Field {
        pub(super) fn angle(
            &mut self,
            head: Head,
            argument: &Expr,
            grid: PhaseGrid,
        ) -> Option<Fraction> {
            let Head(axis, projection) = head;
            let mut total = Rotation::identity();
            for (scale, key) in grid.basis.coordinates(argument) {
                let power = scale
                    .numer()
                    .to_i64()?
                    .checked_mul(grid.denominator / scale.denom().to_i64()?)?;
                if power.unsigned_abs() > 32 {
                    return None;
                }
                if power != 0 {
                    let base = self.atom(Atom::HalfAngle(axis, key));
                    let mut angle = self.rotation(base, axis)?;
                    if power < 0 {
                        angle.sine = self.negate(&angle.sine)?;
                    }
                    let mut remaining = power.unsigned_abs();
                    while remaining != 0 {
                        if remaining % 2 == 1 {
                            total = self.compose(&total, &angle, axis)?;
                        }
                        remaining /= 2;
                        if remaining != 0 {
                            angle = self.compose(&angle, &angle, axis)?;
                        }
                    }
                }
            }
            total.project(projection)
        }

        fn rotation(&mut self, t: Polynomial, axis: Axis) -> Option<Rotation> {
            let square = self.multiply(&t, &t)?;
            let sum = Polynomial::one().add(&square);
            let difference = Polynomial::one().add(&self.negate(&square)?);
            let (cosine, denominator) = match axis {
                Axis::Circular => (difference, sum),
                Axis::Hyperbolic => (sum, difference),
            };
            Some(Rotation {
                sine: t.add(&t),
                cosine,
                denominator,
            })
        }

        fn compose(&mut self, a: &Rotation, b: &Rotation, axis: Axis) -> Option<Rotation> {
            let ss = self.multiply(&a.sine, &b.sine)?;
            let signed = match axis {
                Axis::Circular => self.negate(&ss)?,
                Axis::Hyperbolic => ss,
            };
            Some(Rotation {
                sine: self
                    .multiply(&a.sine, &b.cosine)?
                    .add(&self.multiply(&a.cosine, &b.sine)?),
                cosine: self.multiply(&a.cosine, &b.cosine)?.add(&signed),
                denominator: self.multiply(&a.denominator, &b.denominator)?,
            })
        }

        fn negate(&mut self, polynomial: &Polynomial) -> Option<Polynomial> {
            let minus_one = Polynomial::from_expr(&Expr::integer(-1)).expect("integer polynomial");
            self.multiply(polynomial, &minus_one)
        }
    }
}
