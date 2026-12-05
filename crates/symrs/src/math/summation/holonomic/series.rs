//! Local coefficient equations and the Taylor/recurrence correspondence.

use super::super::ore::DifferentialOreOperator;
use super::closure::{
    basis, compose_series, convolution, cover_singular_shifts, differential_annihilator,
    differential_system, differentiate_field, direct_sum, quotient_series, shift_product,
    tensor_system,
};
use super::support::{HolonomicError, HolonomicLimits, integer, order};
use crate::math::rational_function::RationalFunction as Rat;
use crate::{Expr, Symbol};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use std::collections::{BTreeMap, HashMap};
use symrs_algebra::{RationalFunctionMatrix, UniPolynomial};

/// A rational Taylor germ with a polynomial-coefficient differential annihilator.
/// The operator variable is the displacement from the stored center.
#[derive(Clone, Debug)]
pub struct HolonomicFunction {
    operator: DifferentialOreOperator,
    center: BigRational,
    equations: CoefficientEquations,
    seed: Vec<BigRational>,
    limits: HolonomicLimits,
}

/// The recurrence is `sum_j p_j(n) a_(n+j) = 0` for every integer `n >= 0`.
#[derive(Clone, Debug)]
pub struct PRecursiveSequence {
    equations: CoefficientEquations,
    seed: Vec<BigRational>,
    limits: HolonomicLimits,
}

impl HolonomicFunction {
    /// Creates a germ at zero from exact Taylor coefficients, not raw derivatives.
    /// Singular leading coefficients may require a longer prefix than the order.
    pub fn new(
        operator: DifferentialOreOperator,
        initial: Vec<BigRational>,
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        Self::from_taylor(operator, BigRational::zero(), limits, |required| {
            require_initial(required, &initial)?;
            Ok(initial)
        })
    }

    /// Creates a germ given derivatives at an ordinary rational point in the original coordinate.
    pub fn at_regular_point(
        operator: DifferentialOreOperator,
        center: BigRational,
        derivatives: Vec<BigRational>,
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        limits.check_rational(&center)?;
        limits.check_terms(derivatives.len())?;
        for value in &derivatives {
            limits.check_rational(value)?;
        }
        let mut terms = Vec::new();
        for (i, j, coefficient) in operator.terms() {
            let shifted = UniPolynomial::monomial(i, coefficient.clone());
            let x = UniPolynomial::from_coefficients([center.clone(), BigRational::one()]);
            let shifted = evaluate_polynomial(&shifted, &x);
            terms.extend((0..=i).filter_map(|k| {
                let value = shifted.coefficient(k);
                (!value.is_zero()).then_some((k, j, value))
            }));
        }
        let local = DifferentialOreOperator::from_terms(terms)?;
        let order = order(&local)?;
        if !local.terms().any(|(i, j, _)| i == 0 && j == order) {
            return Err(HolonomicError::NonOrdinaryPoint);
        }
        let mut factorial = BigInt::one();
        let initial: Vec<_> = derivatives
            .into_iter()
            .enumerate()
            .map(|(i, value)| {
                if i > 0 {
                    factorial *= i;
                }
                value / &factorial
            })
            .collect();
        Self::from_taylor(local, center, limits, |required| {
            require_initial(required, &initial)?;
            Ok(initial)
        })
    }

    pub fn annihilator(&self) -> &DifferentialOreOperator {
        &self.operator
    }

    pub fn center(&self) -> &BigRational {
        &self.center
    }

    /// Returns coefficients of `(x - center)^i` for `0 <= i < count`.
    pub fn coefficients(&self, count: usize) -> Result<Vec<BigRational>, HolonomicError> {
        self.equations.extend(&self.seed, count, self.limits)
    }

    /// Coefficientwise product in the common local Taylor variable.
    pub fn hadamard_product(&self, rhs: &Self) -> Result<Self, HolonomicError> {
        if self.center != rhs.center {
            return Err(HolonomicError::CenterMismatch);
        }
        let mut result = self
            .to_recurrence()?
            .hadamard_product(&rhs.to_recurrence()?)?
            .to_holonomic()?;
        result.center.clone_from(&self.center);
        Ok(result)
    }

    /// Extracts the P-recursive sequence of local Taylor coefficients.
    pub fn to_recurrence(&self) -> Result<PRecursiveSequence, HolonomicError> {
        let polys = &self.equations.polynomials;
        let order = polys.len() - 1;
        let degree_shift = order.max(self.equations.first);
        let index = i64::try_from(degree_shift).expect("bounded operator degree");
        let coefficients = (0..=degree_shift)
            .map(|j| {
                polys
                    .get(degree_shift - j)
                    .map_or_else(UniPolynomial::zero, |p| p.shift(index))
            })
            .collect();
        let equations = CoefficientEquations::from_shift(coefficients, self.limits)?;
        let seed = self.coefficients(equations.required_seed(self.limits)?)?;
        Ok(PRecursiveSequence {
            equations,
            seed,
            limits: self.limits,
        })
    }

    pub(super) fn limits(&self) -> HolonomicLimits {
        self.limits
    }

    pub(super) fn from_taylor(
        operator: DifferentialOreOperator,
        center: BigRational,
        limits: HolonomicLimits,
        supply: impl FnOnce(usize) -> Result<Vec<BigRational>, HolonomicError>,
    ) -> Result<Self, HolonomicError> {
        let equations = CoefficientEquations::from_differential(&operator, limits)?;
        let required = equations.required_seed(limits)?;
        let mut seed = supply(required)?;
        require_initial(required, &seed)?;
        equations.validate(&seed, limits)?;
        seed.truncate(required);
        Ok(Self {
            operator,
            center,
            equations,
            seed,
            limits,
        })
    }

    /// Addition by the cyclic vector in the direct sum of companion systems.
    pub fn add(&self, rhs: &Self) -> Result<Self, HolonomicError> {
        self.binary_closure(rhs, false)
    }

    /// Multiplication by the cyclic vector in the tensor product.
    pub fn mul(&self, rhs: &Self) -> Result<Self, HolonomicError> {
        self.binary_closure(rhs, true)
    }

    pub fn scale(&self, scalar: &BigRational) -> Result<Self, HolonomicError> {
        self.limits().check_rational(scalar)?;
        Self::from_taylor(
            self.annihilator().clone(),
            self.center().clone(),
            self.limits(),
            |count| {
                Ok(self
                    .coefficients(count)?
                    .into_iter()
                    .map(|x| x * scalar)
                    .collect())
            },
        )
    }

    pub fn differentiate(&self) -> Result<Self, HolonomicError> {
        let variable = Symbol::new("x");
        let system = differential_system(self.annihilator(), &variable)?;
        let start = system.first().cloned().unwrap_or_default();
        let annihilator = differential_annihilator(&system, start, &variable, self.limits())?;
        Self::from_taylor(annihilator, self.center().clone(), self.limits(), |count| {
            if count == 0 {
                return Ok(Vec::new());
            }
            Ok(self
                .coefficients(count + 1)?
                .into_iter()
                .enumerate()
                .skip(1)
                .map(|(i, a)| a * integer(i))
                .collect())
        })
    }

    /// Antiderivative with the prescribed value at the Taylor center.
    pub fn integrate(&self, value_at_center: BigRational) -> Result<Self, HolonomicError> {
        self.limits().check_rational(&value_at_center)?;
        let operator = self
            .annihilator()
            .multiply(&DifferentialOreOperator::derivative())?;
        Self::from_taylor(operator, self.center().clone(), self.limits(), |count| {
            if count == 0 {
                return Ok(Vec::new());
            }
            let terms = self.coefficients(count - 1)?;
            Ok(std::iter::once(value_at_center)
                .chain(
                    terms
                        .into_iter()
                        .enumerate()
                        .map(|(i, a)| a / integer(i + 1)),
                )
                .collect())
        })
    }

    /// Substitutes a rational (in particular, polynomial) germ, regular at zero.
    /// Its value at zero must equal the outer germ's center.
    pub fn compose_algebraic(
        &self,
        inner: &Rat,
        variable: &Symbol,
    ) -> Result<Self, HolonomicError> {
        let limits = self.limits();
        let displacement = inner.sub(&Rat::from_rational(self.center().clone()))?;
        let (num, den) = limits.univariate(&displacement, variable)?;
        if den.coefficient(0).is_zero() || !num.coefficient(0).is_zero() {
            return Err(HolonomicError::CenterMismatch);
        }
        let derivative = differentiate_field(&displacement, variable, limits)?;
        let size = order(self.annihilator())?;
        let system = if displacement.is_zero() {
            vec![vec![Rat::zero()]]
        } else {
            let replacements = HashMap::from([(variable.clone(), displacement)]);
            differential_system(self.annihilator(), variable)?
                .into_iter()
                .map(|row| {
                    row.into_iter()
                        .map(|entry| {
                            entry
                                .substitute(&replacements)?
                                .mul(&derivative)
                                .map_err(HolonomicError::from)
                        })
                        .collect()
                })
                .collect::<Result<_, _>>()?
        };
        let start = basis(system.len(), 0);
        let operator = if size == 0 {
            DifferentialOreOperator::one()
        } else {
            differential_annihilator(&system, start, variable, limits)?
        };
        Self::from_taylor(operator, BigRational::zero(), limits, |count| {
            if count == 0 {
                return Ok(Vec::new());
            }
            limits.check_matrix(count, count)?;
            let inner = quotient_series(&num, &den, count);
            Ok(compose_series(self.coefficients(count)?, &inner))
        })
    }

    /// Cauchy product of Taylor series (ordinary multiplication).
    pub fn cauchy_product(&self, rhs: &Self) -> Result<Self, HolonomicError> {
        self.mul(rhs)
    }

    fn binary_closure(&self, rhs: &Self, product: bool) -> Result<Self, HolonomicError> {
        if self.center() != rhs.center() {
            return Err(HolonomicError::CenterMismatch);
        }
        let limits = self.limits().intersect(rhs.limits());
        let variable = Symbol::new("x");
        let left = differential_system(self.annihilator(), &variable)?;
        let right = differential_system(rhs.annihilator(), &variable)?;
        let size = if product {
            left.len() * right.len()
        } else {
            left.len() + right.len()
        };
        limits.check_matrix(size, size + 1)?;
        let (system, start) = if product {
            (tensor_system(&left, &right, true)?, basis(size, 0))
        } else {
            let mut start = basis(left.len(), 0);
            start.extend(basis(right.len(), 0));
            (direct_sum(left, right), start)
        };
        let operator = differential_annihilator(&system, start, &variable, limits)?;
        Self::from_taylor(operator, self.center().clone(), limits, |count| {
            let a = self.coefficients(count)?;
            let b = rhs.coefficients(count)?;
            Ok(if product {
                convolution(&a, &b, count)
            } else {
                a.into_iter().zip(b).map(|(a, b)| a + b).collect()
            })
        })
    }

    /// Substitutes the branch of `z^m + sum_i coefficients[i](x) z^i = 0`
    /// with `z(0) = self.center()` and nonzero derivative with respect to z at the origin.
    /// Coefficients must be regular at zero. Quotient operations are over `Q(x)`;
    /// the implicit derivative and substituted denominators must be units in that quotient.
    pub fn compose_implicit(
        &self,
        coefficients: &[Rat],
        variable: &Symbol,
    ) -> Result<Self, HolonomicError> {
        let limits = self.limits();
        let extension = Extension::new(coefficients, variable, limits)?;
        let derivative_at_zero = extension.validate_branch(self.center())?;
        if order(self.annihilator())? == 0 {
            return Self::new(self.annihilator().clone(), Vec::new(), limits);
        }
        let system = extension.lift_system(
            &differential_system(self.annihilator(), variable)?,
            self.center(),
        )?;
        let mut start = vec![Rat::zero(); system.len()];
        start[0] = Rat::one();
        let operator = differential_annihilator(&system, start, variable, limits)?;
        Self::from_taylor(operator, BigRational::zero(), limits, |count| {
            if count == 0 {
                return Ok(Vec::new());
            }
            let mut inner = extension.branch_series(self.center(), &derivative_at_zero, count)?;
            inner[0].set_zero();
            Ok(compose_series(self.coefficients(count)?, &inner))
        })
    }

    pub fn exp(limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        Self::elementary([(0, 1, 1), (0, 0, -1)], [1], limits)
    }

    pub fn sin(limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        Self::elementary([(0, 2, 1), (0, 0, 1)], [0, 1], limits)
    }

    pub fn cos(limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        Self::elementary([(0, 2, 1), (0, 0, 1)], [1, 0], limits)
    }

    pub fn log_one_plus(limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        Self::elementary([(0, 2, 1), (1, 2, 1), (0, 1, 1)], [0, 1], limits)
    }

    pub fn power_one_plus(
        alpha: BigRational,
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        let one = BigRational::one();
        let operator = DifferentialOreOperator::from_terms([
            (0, 1, one.clone()),
            (1, 1, one.clone()),
            (0, 0, -alpha),
        ])?;
        Self::new(operator, vec![one], limits)
    }

    pub fn bessel_j(index: usize, limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        let count = index.saturating_add(1);
        limits.check_terms(count)?;
        let one = BigRational::one();
        let operator = DifferentialOreOperator::from_terms([
            (2, 2, one.clone()),
            (1, 1, one.clone()),
            (2, 0, one),
            (0, 0, -integer(index).pow(2)),
        ])?;
        let denominator = (1..=index).fold(BigInt::one(), |a, b| a * (2 * b));
        let mut initial = vec![BigRational::zero(); count];
        initial[index] = BigRational::new(BigInt::one(), denominator);
        Self::new(operator, initial, limits)
    }

    /// Returns the exact prefactor and rational germ whose product is `erf(x)`.
    pub fn erf(limits: HolonomicLimits) -> Result<(Expr, Self), HolonomicError> {
        let normalized = Self::elementary([(0, 2, 1), (1, 1, 2)], [0, 1], limits)?;
        let pi = Expr::exact_constant(symrs_core::ExactConstant::Pi);
        let inverse_root = Expr::pow_rational(pi, BigRational::new((-1).into(), 2.into()))
            .expect("pi is positive");
        let prefactor = Expr::mul([Expr::integer(2), inverse_root]);
        Ok((prefactor, normalized))
    }

    pub fn catalan_ogf(limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        Self::elementary(
            [(1, 2, 1), (2, 2, -4), (0, 1, 2), (1, 1, -10), (0, 0, -2)],
            [1],
            limits,
        )
    }

    /// Ordinary generating function of `F_0 = 0, F_1 = 1`.
    pub fn fibonacci_ogf(limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        let x = Symbol::new("x");
        let value = Rat::variable(x.clone());
        let denominator = Rat::one().sub(&value)?.sub(&value.pow(2)?)?;
        Self::rational_ogf(&value.div(&denominator)?, &x, limits)
    }

    /// A reduced rational function which is regular at the origin.
    pub fn rational_ogf(
        value: &Rat,
        variable: &Symbol,
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        let (p, q) = limits.univariate(value, variable)?;
        if q.coefficient(0).is_zero() {
            return Err(HolonomicError::NonOrdinaryPoint);
        }
        let operator = if p.is_zero() {
            DifferentialOreOperator::one()
        } else {
            let derivative = p.derivative().mul(&q).sub(&p.mul(&q.derivative()));
            let leading = p.mul(&q);
            DifferentialOreOperator::from_terms(
                (0..=derivative.degree().unwrap_or(0))
                    .map(|i| (i, 0, -derivative.coefficient(i)))
                    .chain(
                        (0..=leading.degree().expect("nonzero product"))
                            .map(|i| (i, 1, leading.coefficient(i))),
                    ),
            )?
        };
        Self::from_taylor(operator, BigRational::zero(), limits, |count| {
            Ok(quotient_series(&p, &q, count))
        })
    }

    fn elementary<const N: usize, const I: usize>(
        terms: [(usize, usize, i64); N],
        initial: [i64; I],
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        let rational = |n: i64| BigRational::from_integer(n.into());
        let operator =
            DifferentialOreOperator::from_terms(terms.map(|(i, j, c)| (i, j, rational(c))))?;
        Self::new(
            operator,
            initial.into_iter().map(rational).collect(),
            limits,
        )
    }
}

impl PRecursiveSequence {
    /// Builds a sequence from polynomials ordered by increasing shift.
    pub fn new(
        coefficients: Vec<UniPolynomial>,
        initial: Vec<BigRational>,
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        let equations = CoefficientEquations::from_shift(coefficients, limits)?;
        let required = equations.required_seed(limits)?;
        require_initial(required, &initial)?;
        equations.validate(&initial, limits)?;
        let seed = initial.into_iter().take(required).collect();
        Ok(Self {
            equations,
            seed,
            limits,
        })
    }

    /// Iterates the coefficient of each shift, in increasing order.
    pub fn shift_coefficients(&self) -> impl ExactSizeIterator<Item = UniPolynomial> + '_ {
        let order = i64::try_from(self.equations.first).expect("bounded order");
        self.equations
            .polynomials
            .iter()
            .rev()
            .map(move |p| p.shift(order))
    }

    pub fn terms(&self, count: usize) -> Result<Vec<BigRational>, HolonomicError> {
        self.equations.extend(&self.seed, count, self.limits)
    }

    /// Multiplies the generating series and extracts its recurrence.
    pub fn cauchy_product(&self, rhs: &Self) -> Result<Self, HolonomicError> {
        self.to_holonomic()?
            .mul(&rhs.to_holonomic()?)?
            .to_recurrence()
    }

    /// Returns the germ of the ordinary generating function at the origin.
    pub fn to_holonomic(&self) -> Result<HolonomicFunction, HolonomicError> {
        let len = self.equations.polynomials.len();
        let r = len - 1;
        let mut terms = Vec::new();
        for (j, p) in self.equations.polynomials.iter().rev().enumerate() {
            // x^(r-j) p_j(theta-j), initially allowing an inhomogeneity of degree < r.
            let p = p.shift(i64::try_from(r - j).expect("bounded order"));
            let mut residual = p;
            while let Some(d) = residual.degree() {
                let c = residual
                    .leading_coefficient()
                    .expect("nonzero polynomial")
                    .clone();
                residual = residual.sub(&falling_polynomial(d).scale(&c));
                terms.push((r - j + d, d, c));
            }
        }
        let operator = DifferentialOreOperator::from_terms(terms)?;
        let derivative = DifferentialOreOperator::from_terms([(0, r, BigRational::one())])?;
        HolonomicFunction::from_taylor(
            derivative.multiply(&operator)?,
            BigRational::zero(),
            self.limits,
            |required| self.terms(required),
        )
    }

    pub(super) fn limits(&self) -> HolonomicLimits {
        self.limits
    }

    pub(super) fn exceptional_prefix(&self) -> usize {
        self.seed.len() - self.equations.first
    }

    pub(super) fn from_recurrence(
        coefficients: Vec<UniPolynomial>,
        limits: HolonomicLimits,
        supply: impl FnOnce(usize) -> Result<Vec<BigRational>, HolonomicError>,
    ) -> Result<Self, HolonomicError> {
        let equations = CoefficientEquations::from_shift(coefficients, limits)?;
        let required = equations.required_seed(limits)?;
        let mut seed = supply(required)?;
        require_initial(required, &seed)?;
        equations.validate(&seed, limits)?;
        seed.truncate(required);
        Ok(Self {
            equations,
            seed,
            limits,
        })
    }
}

impl PRecursiveSequence {
    /// Coefficientwise product via the tensor product of two shift modules.
    pub fn hadamard_product(&self, rhs: &Self) -> Result<Self, HolonomicError> {
        let limits = self.limits().intersect(rhs.limits());
        let left: Vec<_> = self.shift_coefficients().collect();
        let right: Vec<_> = rhs.shift_coefficients().collect();
        let coefficients = if left.len() == 1 {
            left
        } else if right.len() == 1 {
            right
        } else {
            let mut relation = shift_product(left, right, limits)?;
            let exceptions = self.exceptional_prefix().max(rhs.exceptional_prefix());
            if exceptions != 0 {
                let terms = self.pointwise_terms(rhs, exceptions + relation.len() - 1)?;
                cover_singular_shifts(&mut relation, &terms, exceptions, limits)?;
            }
            relation
        };
        Self::from_recurrence(coefficients, limits, |count| {
            self.pointwise_terms(rhs, count)
        })
    }

    fn pointwise_terms(
        &self,
        rhs: &Self,
        count: usize,
    ) -> Result<Vec<BigRational>, HolonomicError> {
        Ok(self
            .terms(count)?
            .into_iter()
            .zip(rhs.terms(count)?)
            .map(|(a, b)| a * b)
            .collect())
    }
}

#[derive(Clone, Debug)]
struct CoefficientEquations {
    // polynomials[lag](i) multiplies the coefficient with index i-lag.
    polynomials: Vec<UniPolynomial>,
    first: usize,
}

impl CoefficientEquations {
    fn from_shift(
        mut coefficients: Vec<UniPolynomial>,
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        while coefficients.last().is_some_and(UniPolynomial::is_zero) {
            coefficients.pop();
        }
        let order = coefficients
            .len()
            .checked_sub(1)
            .ok_or(HolonomicError::ZeroOperator)?;
        limits.check_degree(order)?;
        let negative_order = -i64::try_from(order).expect("bounded order");
        let polynomials = coefficients
            .iter()
            .rev()
            .map(|p| {
                limits.check_polynomial(p)?;
                let shifted = p.shift(negative_order);
                limits.check_polynomial(&shifted)?;
                Ok(shifted)
            })
            .collect::<Result<_, HolonomicError>>()?;
        Ok(Self {
            polynomials,
            first: order,
        })
    }

    fn from_differential(
        operator: &DifferentialOreOperator,
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        let mut offsets = BTreeMap::<i64, UniPolynomial>::new();
        for (i, j, coefficient) in operator.terms() {
            limits.check_degree(i.max(j))?;
            limits.check_rational(coefficient)?;
            let offset = i64::try_from(j).expect("bounded order")
                - i64::try_from(i).expect("bounded degree");
            let entry = offsets.entry(offset).or_insert_with(UniPolynomial::zero);
            *entry = entry.sub(&falling_polynomial(j).scale(&-coefficient));
        }
        let (&leading, _) = offsets
            .last_key_value()
            .ok_or(HolonomicError::ZeroOperator)?;
        let trailing = *offsets.first_key_value().expect("nonzero operator").0;
        let polynomials = (trailing..=leading)
            .rev()
            .map(|offset| {
                let lag = leading - offset;
                let p = offsets
                    .remove(&offset)
                    .unwrap_or_else(UniPolynomial::zero)
                    .shift(-lag);
                limits.check_polynomial(&p)?;
                Ok(p)
            })
            .collect::<Result<_, HolonomicError>>()?;
        Ok(Self {
            polynomials,
            first: usize::try_from(leading.max(0)).expect("bounded order"),
        })
    }

    fn required_seed(&self, limits: HolonomicLimits) -> Result<usize, HolonomicError> {
        limits.check_terms(self.first)?;
        let leading = &self.polynomials[0];
        let tail = leading
            .shift(i64::try_from(limits.coefficient_limit()).expect("bounded coefficient count"));
        let sign = tail
            .leading_coefficient()
            .expect("nonzero leading polynomial")
            .is_positive();
        if tail.coefficient(0).is_zero()
            || (0..=tail.degree().expect("nonzero polynomial")).any(|i| {
                let c = tail.coefficient(i);
                !c.is_zero() && c.is_positive() != sign
            })
        {
            return Err(HolonomicError::InitialPrefixLimit);
        }
        let mut required = self.first;
        for i in (self.first..limits.coefficient_limit()).rev() {
            if leading.evaluate(&integer(i)).is_zero() {
                required = i + 1;
                break;
            }
        }
        Ok(required)
    }

    fn validate(
        &self,
        seed: &[BigRational],
        limits: HolonomicLimits,
    ) -> Result<(), HolonomicError> {
        limits.check_terms(seed.len())?;
        for value in seed {
            limits.check_rational(value)?;
        }
        for i in self.first..seed.len() {
            let index = integer(i);
            let lhs =
                self.polynomials[0].evaluate(&index) * &seed[i] + self.remainder(seed, i, &index);
            if !lhs.is_zero() {
                return Err(HolonomicError::InconsistentInitialValues(i));
            }
        }
        Ok(())
    }

    fn extend(
        &self,
        seed: &[BigRational],
        count: usize,
        limits: HolonomicLimits,
    ) -> Result<Vec<BigRational>, HolonomicError> {
        limits.check_terms(count)?;
        let mut result = seed[..seed.len().min(count)].to_vec();
        for i in result.len()..count {
            let index = integer(i);
            let divisor = self.polynomials[0].evaluate(&index);
            let value = -self.remainder(&result, i, &index) / divisor;
            limits.check_rational(&value)?;
            result.push(value);
        }
        Ok(result)
    }

    fn remainder(&self, values: &[BigRational], i: usize, index: &BigRational) -> BigRational {
        self.polynomials
            .iter()
            .enumerate()
            .skip(1)
            .take(i)
            .map(|(lag, p)| p.evaluate(index) * &values[i - lag])
            .sum()
    }
}

fn require_initial(required: usize, initial: &[BigRational]) -> Result<(), HolonomicError> {
    if initial.len() < required {
        return Err(HolonomicError::InsufficientInitialValues {
            required,
            actual: initial.len(),
        });
    }
    Ok(())
}

fn falling_polynomial(order: usize) -> UniPolynomial {
    (0..order).fold(UniPolynomial::one(), |p, i| {
        p.mul(&UniPolynomial::from_coefficients([
            -integer(i),
            BigRational::one(),
        ]))
    })
}

fn evaluate_polynomial(p: &UniPolynomial, x: &UniPolynomial) -> UniPolynomial {
    (0..=p.degree().unwrap_or(0))
        .rev()
        .fold(UniPolynomial::zero(), |a, i| {
            a.mul(x).sub(&UniPolynomial::constant(-p.coefficient(i)))
        })
}

struct Extension<'a> {
    modulus: &'a [Rat],
    variable: &'a Symbol,
    limits: HolonomicLimits,
    analytic_modulus: Vec<(UniPolynomial, UniPolynomial)>,
}

impl<'a> Extension<'a> {
    fn new(
        modulus: &'a [Rat],
        variable: &'a Symbol,
        limits: HolonomicLimits,
    ) -> Result<Self, HolonomicError> {
        if modulus.is_empty() {
            return Err(HolonomicError::InvalidAlgebraicBranch);
        }
        limits.check_degree(modulus.len())?;
        limits.check_matrix(modulus.len(), modulus.len())?;
        let analytic_modulus = modulus
            .iter()
            .map(|p| {
                let pair = limits.univariate(p, variable)?;
                if pair.1.coefficient(0).is_zero() {
                    return Err(HolonomicError::InvalidAlgebraicBranch);
                }
                Ok(pair)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            modulus,
            variable,
            limits,
            analytic_modulus,
        })
    }

    fn validate_branch(&self, value: &BigRational) -> Result<BigRational, HolonomicError> {
        let coefficients = self
            .analytic_modulus
            .iter()
            .map(|(p, q)| p.coefficient(0) / q.coefficient(0))
            .chain(std::iter::once(BigRational::one()));
        let fiber = UniPolynomial::from_coefficients(coefficients);
        let derivative = fiber.derivative().evaluate(value);
        if !fiber.evaluate(value).is_zero() || derivative.is_zero() {
            return Err(HolonomicError::InvalidAlgebraicBranch);
        }
        Ok(derivative)
    }

    fn lift_system(
        &self,
        system: &[Vec<Rat>],
        center: &BigRational,
    ) -> Result<Vec<Vec<Rat>>, HolonomicError> {
        let depth = self.modulus.len();
        let dim = system.len() * depth;
        self.limits.check_matrix(dim, dim + 1)?;
        let z = if depth == 1 {
            vec![self.modulus[0].neg()]
        } else {
            self.basis(1)
        };
        let mut displacement = z;
        displacement[0] = displacement[0].sub(&Rat::from_rational(center.clone()))?;
        let z_derivative = self.implicit_derivative()?;
        let mut rows = Vec::with_capacity(dim);
        for (i, row) in system.iter().enumerate() {
            let specialized = row
                .iter()
                .map(|value| self.substitute(value, &displacement))
                .collect::<Result<Vec<_>, _>>()?;
            for j in 0..depth {
                let power_times_derivative = self.product(&self.basis(j), &z_derivative)?;
                let mut out = specialized
                    .iter()
                    .map(|value| self.product(&power_times_derivative, value))
                    .collect::<Result<Vec<_>, _>>()?;
                if j != 0 {
                    let gradient = self.product(&self.basis(j - 1), &z_derivative)?;
                    let scale = Rat::from_rational(integer(j));
                    for (entry, addend) in out[i].iter_mut().zip(gradient) {
                        *entry = entry.add(&addend.mul(&scale)?)?;
                    }
                }
                rows.push(out.into_iter().flatten().collect());
            }
        }
        Ok(rows)
    }

    fn branch_series(
        &self,
        constant: &BigRational,
        derivative: &BigRational,
        count: usize,
    ) -> Result<Vec<BigRational>, HolonomicError> {
        self.limits.check_matrix(count, count)?;
        let polynomials: Vec<_> = self
            .analytic_modulus
            .iter()
            .map(|(p, q)| quotient_series(p, q, count))
            .collect();
        let mut root = vec![constant.clone()];
        for n in 1..count {
            let mut residual = vec![BigRational::one()];
            for p in polynomials.iter().rev() {
                residual = convolution(&residual, &root, n + 1);
                for (value, coefficient) in residual.iter_mut().zip(p) {
                    *value += coefficient;
                }
            }
            let value = -&residual[n] / derivative;
            self.limits.check_rational(&value)?;
            root.push(value);
        }
        Ok(root)
    }

    fn implicit_derivative(&self) -> Result<Vec<Rat>, HolonomicError> {
        let dx = self
            .modulus
            .iter()
            .map(|p| differentiate_field(p, self.variable, self.limits).map(|p| p.neg()))
            .collect::<Result<Vec<_>, _>>()?;
        let dz = self
            .modulus
            .iter()
            .skip(1)
            .chain(std::iter::once(&Rat::one()))
            .enumerate()
            .map(|(i, p)| Ok(p.mul(&Rat::from_rational(integer(i + 1)))?))
            .collect::<Result<Vec<_>, HolonomicError>>()?;
        self.divide(&dx, &dz)
    }

    fn substitute(&self, value: &Rat, displacement: &[Rat]) -> Result<Vec<Rat>, HolonomicError> {
        let (p, q) = self.limits.univariate(value, self.variable)?;
        let evaluate = |p: &UniPolynomial| {
            let mut value = vec![Rat::zero(); self.modulus.len()];
            for i in (0..=p.degree().unwrap_or(0)).rev() {
                value = self.product(&value, displacement)?;
                value[0] = value[0].add(&Rat::from_rational(p.coefficient(i)))?;
            }
            Ok::<_, HolonomicError>(value)
        };
        self.divide(&evaluate(&p)?, &evaluate(&q)?)
    }

    fn divide(&self, numerator: &[Rat], denominator: &[Rat]) -> Result<Vec<Rat>, HolonomicError> {
        let n = self.modulus.len();
        let columns = (0..n)
            .map(|j| self.product(denominator, &self.basis(j)))
            .collect::<Result<Vec<_>, _>>()?;
        let matrix = RationalFunctionMatrix::from_rows(columns)?.transpose()?;
        let rhs = RationalFunctionMatrix::new(n, 1, numerator.to_vec())?;
        let solution = matrix.solve(&rhs)?;
        for value in solution.entries() {
            self.limits.univariate(value, self.variable)?;
        }
        Ok(solution.entries().to_vec())
    }

    fn product(&self, a: &[Rat], b: &[Rat]) -> Result<Vec<Rat>, HolonomicError> {
        let n = self.modulus.len();
        let mut result = vec![Rat::zero(); 2 * n - 1];
        for (i, a) in a.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
            for (j, b) in b.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
                result[i + j] = result[i + j].add(&a.mul(b)?)?;
            }
        }
        for degree in (n..result.len()).rev() {
            let coefficient = result.pop().expect("nonempty product");
            if !coefficient.is_zero() {
                for (j, p) in self.modulus.iter().enumerate() {
                    let degree = degree - n + j;
                    result[degree] = result[degree].sub(&p.mul(&coefficient)?)?;
                }
            }
        }
        for value in &result {
            self.limits.univariate(value, self.variable)?;
        }
        Ok(result)
    }

    fn basis(&self, j: usize) -> Vec<Rat> {
        let mut value = vec![Rat::zero(); self.modulus.len()];
        value[j] = Rat::one();
        value
    }
}
