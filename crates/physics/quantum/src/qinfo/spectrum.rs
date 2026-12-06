//! Bounded Fourier arithmetic over the exact eighth-root coefficient field.

use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::math::is_exact_nonreal_gaussian;
use symrs_core::{ExactConstant, Expr, ExprView};
use thiserror::Error;

const MAX_ANGLE_BYTES: usize = 64 * 1024;

/// An inadmissible phase angle or one exceeding the input resource limit.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum AngleError {
    #[error("an exact angle must be real")]
    NonReal,
    #[error("phase angle exceeds the {MAX_ANGLE_BYTES}-byte expression budget")]
    InputLimit,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Phase(BTreeMap<Expr, BigRational>);

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Amplitude(BTreeMap<Phase, Cyclotomic>);

pub(super) struct Work(usize);

pub(super) struct WorkLimit;

impl Phase {
    pub(super) fn check_input(expr: &Expr) -> Result<(), AngleError> {
        if expr.estimated_size_bytes() > MAX_ANGLE_BYTES {
            return Err(AngleError::InputLimit);
        }
        if is_exact_nonreal_gaussian(expr) {
            return Err(AngleError::NonReal);
        }
        Ok(())
    }

    pub(super) fn from_expr(expr: &Expr) -> Self {
        let mut phase = Self::default();
        phase.collect(expr, BigRational::one());
        phase
    }

    pub(super) fn pi(numerator: i32, denominator: i32) -> Self {
        let coefficient = fraction(numerator, denominator);
        let mut phase = Self::default();
        phase.insert(pi(), coefficient);
        phase
    }

    pub(super) fn added(&self, rhs: &Self) -> Self {
        let mut phase = self.clone();
        for (atom, coefficient) in &rhs.0 {
            phase.insert(atom.clone(), coefficient.clone());
        }
        phase
    }

    pub(super) fn scaled(&self, numerator: i32, denominator: i32) -> Self {
        let scale = fraction(numerator, denominator);
        Self(
            self.0
                .iter()
                .map(|(atom, c)| (atom.clone(), c * &scale))
                .collect(),
        )
    }

    pub(super) fn modulo_pi_multiple(mut self, period: i32) -> Self {
        self.normalize_pi(period);
        self
    }

    pub(super) fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn to_expr(&self) -> Expr {
        Expr::add(
            self.0
                .iter()
                .map(|(atom, c)| Expr::mul([rational(c.clone()), atom.clone()])),
        )
    }

    fn collect(&mut self, expr: &Expr, coefficient: BigRational) {
        match expr.view() {
            ExprView::Add(terms) => {
                for term in terms {
                    self.collect(term, coefficient.clone());
                }
            }
            ExprView::Mul(factors) => {
                let mut nonnumeric = Vec::new();
                let mut coefficient = coefficient;
                for factor in factors {
                    if let Some(value) = factor.as_rational() {
                        coefficient *= value;
                    } else {
                        nonnumeric.push(factor.clone());
                    }
                }
                if let [factor] = nonnumeric.as_slice() {
                    self.collect(factor, coefficient);
                } else {
                    self.insert(Expr::mul(nonnumeric), coefficient);
                }
            }
            ExprView::Rational(value) => self.insert(Expr::integer(1), coefficient * value),
            _ => self.insert(expr.clone(), coefficient),
        }
    }

    fn insert(&mut self, atom: Expr, coefficient: BigRational) {
        if coefficient.is_zero() {
            return;
        }
        match self.0.entry(atom) {
            Entry::Vacant(slot) => {
                slot.insert(coefficient);
            }
            Entry::Occupied(mut slot) => {
                *slot.get_mut() += coefficient;
                if slot.get().is_zero() {
                    slot.remove();
                }
            }
        }
    }

    fn normalize_pi(&mut self, period: i32) {
        if let Some(turns) = self.0.remove(&pi()) {
            let period = BigInt::from(period);
            let rounded = (&turns / &period).floor().to_integer();
            self.insert(pi(), turns - BigRational::from_integer(rounded * period));
        }
    }

    fn reduce_root(&mut self) -> usize {
        self.normalize_pi(2);
        let Some(turns) = self.0.remove(&pi()) else {
            return 0;
        };
        let four = BigInt::from(4);
        let quarters = (&turns * &four + fraction(1, 2)).floor().to_integer();
        self.insert(pi(), turns - BigRational::new(quarters.clone(), four));
        quarters.to_usize().expect("normalized eighth-root index") % 8
    }
}

impl Amplitude {
    pub(super) fn cis(phase: Phase) -> Self {
        let mut result = Self::default();
        result.insert(phase, Cyclotomic::root(0));
        result
    }

    pub(super) fn real(value: i32) -> Self {
        let mut result = Self::default();
        result.insert(
            Phase::default(),
            Cyclotomic::root(0).scaled(&fraction(value, 1)),
        );
        result
    }

    pub(super) fn sqrt_two_power(power: i32) -> Self {
        let pair = power.div_euclid(2);
        let magnitude = BigInt::one() << pair.unsigned_abs();
        let dyadic = if pair < 0 {
            BigRational::new(1.into(), magnitude)
        } else {
            BigRational::from_integer(magnitude)
        };
        let root = if power.rem_euclid(2) == 0 {
            Cyclotomic::root(0)
        } else {
            Cyclotomic([
                BigRational::zero(),
                BigRational::one(),
                BigRational::zero(),
                -BigRational::one(),
            ])
        };
        let mut result = Self::default();
        result.insert(Phase::default(), root.scaled(&dyadic));
        result
    }

    pub(super) fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn add(&mut self, rhs: &Self) {
        for (phase, coefficient) in &rhs.0 {
            self.insert(phase.clone(), coefficient.clone());
        }
    }

    pub(super) fn scaled(&self, numerator: i32, denominator: i32) -> Self {
        let scale = fraction(numerator, denominator);
        let mut result = Self::default();
        for (phase, coefficient) in &self.0 {
            result.insert(phase.clone(), coefficient.clone().scaled(&scale));
        }
        result
    }

    pub(super) fn conjugate(&self) -> Self {
        let mut result = Self::default();
        for (phase, coefficient) in &self.0 {
            result.insert(phase.scaled(-1, 1), coefficient.conjugate());
        }
        result
    }

    pub(super) fn product(&self, rhs: &Self, work: &mut Work) -> Result<Self, WorkLimit> {
        let mut result = Self::default();
        result.add_product(self, rhs, work)?;
        Ok(result)
    }

    pub(super) fn add_product(
        &mut self,
        lhs: &Self,
        rhs: &Self,
        work: &mut Work,
    ) -> Result<(), WorkLimit> {
        work.spend(lhs.0.len().saturating_mul(rhs.0.len()))?;
        for (a, c) in &lhs.0 {
            for (b, d) in &rhs.0 {
                self.insert(a.added(b), c.product(d));
            }
        }
        Ok(())
    }

    pub(super) fn to_expr(&self) -> Expr {
        let (real, imaginary) = self.parts();
        Expr::add([
            real,
            Expr::mul([
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
                imaginary,
            ]),
        ])
    }

    pub(super) fn parts(&self) -> (Expr, Expr) {
        let mut real = Vec::new();
        let mut imaginary = Vec::new();
        for (phase, coefficient) in &self.0 {
            let (re, im) = coefficient.parts();
            if phase.is_zero() {
                real.push(re);
                imaginary.push(im);
            } else {
                let negative = phase.0.values().next().is_some_and(Signed::is_negative);
                let angle = if negative {
                    phase.scaled(-1, 1).to_expr()
                } else {
                    phase.to_expr()
                };
                let cos = Expr::apply("cos", [angle.clone()]);
                let sin = Expr::mul([
                    Expr::integer(if negative { -1 } else { 1 }),
                    Expr::apply("sin", [angle]),
                ]);
                real.extend([
                    Expr::mul([re.clone(), cos.clone()]),
                    Expr::mul([Expr::integer(-1), im.clone(), sin.clone()]),
                ]);
                imaginary.extend([Expr::mul([im, cos]), Expr::mul([re, sin])]);
            }
        }
        (Expr::add(real), Expr::add(imaginary))
    }

    fn insert(&mut self, mut phase: Phase, coefficient: Cyclotomic) {
        let coefficient = coefficient.shifted(phase.reduce_root());
        if coefficient.is_zero() {
            return;
        }
        match self.0.entry(phase) {
            Entry::Vacant(slot) => {
                slot.insert(coefficient);
            }
            Entry::Occupied(mut slot) => {
                for (a, b) in slot.get_mut().0.iter_mut().zip(coefficient.0) {
                    *a += b;
                }
                if slot.get().is_zero() {
                    slot.remove();
                }
            }
        }
    }
}

impl Work {
    pub(super) fn new(operations: usize) -> Self {
        Self(operations)
    }

    pub(super) fn spend(&mut self, operations: usize) -> Result<(), WorkLimit> {
        self.0 = self.0.checked_sub(operations).ok_or(WorkLimit)?;
        Ok(())
    }
}

// Coefficients in the basis 1, ζ, ζ², ζ³, with ζ = exp(iπ/4) and ζ⁴ = -1.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Cyclotomic([BigRational; 4]);

impl Cyclotomic {
    fn root(turns: usize) -> Self {
        let mut result = Self::default();
        result.0[turns % 4] = fraction(if turns % 8 < 4 { 1 } else { -1 }, 1);
        result
    }

    fn shifted(self, turns: usize) -> Self {
        let mut result = Self::default();
        for (index, value) in self.0.into_iter().enumerate() {
            let shifted = (index + turns) % 8;
            result.0[shifted % 4] = if shifted < 4 { value } else { -value };
        }
        result
    }

    fn scaled(mut self, scale: &BigRational) -> Self {
        for value in &mut self.0 {
            *value *= scale;
        }
        self
    }

    fn is_zero(&self) -> bool {
        self.0.iter().all(Zero::is_zero)
    }

    fn conjugate(&self) -> Self {
        let [a, b, c, d] = &self.0;
        Self([a.clone(), -d, -c, -b])
    }

    fn product(&self, rhs: &Self) -> Self {
        let mut result = Self::default();
        for (i, a) in self.0.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
            for (j, b) in rhs.0.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
                let index = i + j;
                let entry = &mut result.0[index % 4];
                if index < 4 {
                    *entry += a * b;
                } else {
                    *entry -= a * b;
                }
            }
        }
        result
    }

    fn parts(&self) -> (Expr, Expr) {
        let [a, b, c, d] = &self.0;
        let root = Expr::pow_rational(Expr::integer(2), fraction(1, 2)).expect("positive radicand");
        let half = fraction(1, 2);
        let real = Expr::add([
            rational(a.clone()),
            Expr::mul([rational((b - d) * &half), root.clone()]),
        ]);
        let imaginary = Expr::add([
            rational(c.clone()),
            Expr::mul([rational((b + d) * half), root]),
        ]);
        (real, imaginary)
    }
}

fn pi() -> Expr {
    Expr::exact_constant(ExactConstant::Pi)
}

fn fraction(numerator: i32, denominator: i32) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn rational(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}
