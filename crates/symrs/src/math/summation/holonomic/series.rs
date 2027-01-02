//! Local coefficient equations and the Taylor/recurrence correspondence.

use super::super::ore::DifferentialOreOperator;
use super::closure::{
    basis, cover_singular_shifts, differential_annihilator, differential_system,
    differentiate_field, direct_sum, shift_product, tensor_system,
};
use super::support::{HolonomicError, HolonomicLimits, check_storage, integer, order};
use crate::math::rational_function::RationalFunction as Rat;
use crate::{Expr, Symbol};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use symrs_algebra::linear::{CanonicalField, CanonicalRing, RingContext};
use symrs_algebra::series::{TruncatedPowerSeries, convolve, product_coefficient, quotient};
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
            crate::check_cancelled()?;
            limits.check_degree(i.max(j))?;
            check_storage::<BigRational>(i.saturating_add(1))?;
            let shifted = UniPolynomial::monomial(i, coefficient.clone());
            let x = UniPolynomial::from_coefficients([center.clone(), BigRational::one()]);
            let shifted = evaluate_polynomial(&shifted, &x)?;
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
        let initial = derivatives
            .into_iter()
            .enumerate()
            .map(|(i, value)| {
                crate::check_cancelled()?;
                if i > 0 {
                    factorial *= i;
                }
                Ok(value / &factorial)
            })
            .collect::<Result<Vec<_>, HolonomicError>>()?;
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

    /// Replay a proof against this germ at zero, requiring an independent
    /// check of generated coefficients beyond any exceptional initial seed.
    pub(super) fn verify_taylor(
        &self,
        margin: usize,
        identity: impl FnOnce(&DifferentialOreOperator) -> Result<bool, HolonomicError>,
        supply: impl FnOnce(usize) -> Result<Vec<BigRational>, HolonomicError>,
    ) -> Result<bool, HolonomicError> {
        if !self.center.is_zero() || !identity(&self.operator)? {
            return Ok(false);
        }
        let count = self
            .seed
            .len()
            .max(order(&self.operator)?)
            .saturating_add(margin);
        Ok(self.coefficients(count)? == supply(count)?)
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
                Ok(TruncatedPowerSeries::new(self.coefficients(count)?)
                    .scale(scalar, &CanonicalRing)?
                    .into_coefficients())
            },
        )
    }

    pub fn differentiate(&self) -> Result<Self, HolonomicError> {
        let variable = Symbol::new("x");
        let system = differential_system(self.annihilator(), &variable, self.limits())?;
        let start = system.first().cloned().unwrap_or_default();
        let annihilator = differential_annihilator(&system, start, &variable, self.limits())?;
        Self::from_taylor(annihilator, self.center().clone(), self.limits(), |count| {
            if count == 0 {
                return Ok(Vec::new());
            }
            let precision = count.checked_add(1).ok_or(HolonomicError::SizeOverflow)?;
            Ok(TruncatedPowerSeries::new(self.coefficients(precision)?)
                .diff(&CanonicalRing)?
                .into_coefficients())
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
            let terms = TruncatedPowerSeries::new(self.coefficients(count - 1)?);
            let mut integral = terms.integrate(&CanonicalField::new())?.into_coefficients();
            integral[0] = value_at_center;
            Ok(integral)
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
            differential_system(self.annihilator(), variable, limits)?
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
            let inner = quotient(
                num.coefficients(),
                den.coefficients(),
                count,
                &CanonicalField::new(),
            )?;
            Ok(TruncatedPowerSeries::new(self.coefficients(count)?)
                .compose(&TruncatedPowerSeries::new(inner), &CanonicalRing)?
                .into_coefficients())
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
        let left = differential_system(self.annihilator(), &variable, limits)?;
        let right = differential_system(rhs.annihilator(), &variable, limits)?;
        let size = if product {
            left.len()
                .checked_mul(right.len())
                .ok_or(HolonomicError::SizeOverflow)?
        } else {
            left.len() + right.len()
        };
        limits.check_dense_system(size)?;
        let (system, start) = if product {
            (tensor_system(&left, &right, true)?, basis(size, 0))
        } else {
            let mut start = basis(left.len(), 0);
            start.extend(basis(right.len(), 0));
            (direct_sum(left, right), start)
        };
        let operator = differential_annihilator(&system, start, &variable, limits)?;
        Self::from_taylor(operator, self.center().clone(), limits, |count| {
            let a = TruncatedPowerSeries::new(self.coefficients(count)?);
            let b = TruncatedPowerSeries::new(rhs.coefficients(count)?);
            let result = if product {
                a.mul(&b, &CanonicalRing)?
            } else {
                a.add(&b, &CanonicalRing)?
            };
            Ok(result.into_coefficients())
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
            &differential_system(self.annihilator(), variable, limits)?,
            self.center(),
        )?;
        let mut start = vec![Rat::zero(); system.len()];
        start[0] = Rat::one();
        let operator = differential_annihilator(&system, start, variable, limits)?;
        Self::from_taylor(operator, BigRational::zero(), limits, |count| {
            if count == 0 {
                return Ok(Vec::new());
            }
            let mut inner = extension.branch_series(
                self.center(),
                &derivative_at_zero,
                count,
                &CanonicalRing,
            )?;
            inner[0].set_zero();
            Ok(TruncatedPowerSeries::new(self.coefficients(count)?)
                .compose(&TruncatedPowerSeries::new(inner), &CanonicalRing)?
                .into_coefficients())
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
        let mut denominator = BigInt::one();
        for b in 1..=index {
            crate::check_cancelled()?;
            denominator *= 2 * b;
            super::support::limit(
                "coefficient bits",
                denominator.bits(),
                limits.coefficient_bits(),
            )?;
        }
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
            Ok(quotient(
                p.coefficients(),
                q.coefficients(),
                count,
                &CanonicalField::new(),
            )?)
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
            crate::check_cancelled()?;
            // x^(r-j) p_j(theta-j), initially allowing an inhomogeneity of degree < r.
            let p = p.shift(i64::try_from(r - j).expect("bounded order"));
            let mut residual = p;
            while let Some(d) = residual.degree() {
                let c = residual
                    .leading_coefficient()
                    .expect("nonzero polynomial")
                    .clone();
                residual = residual.sub(&falling_polynomial(d)?.scale(&c));
                terms.push((r - j + d, d, c));
            }
        }
        let mut operator = DifferentialOreOperator::from_terms(terms)?;
        // Only the nonzero prefix residual must be killed. A needless D^r
        // increases the rank of every subsequent tensor product.
        if let Some(i) = (0..r).rfind(|&i| !self.equations.residual(&self.seed, i).is_zero()) {
            let derivative = DifferentialOreOperator::from_terms([(0, i + 1, BigRational::one())])?;
            operator = derivative.multiply(&operator)?;
        }
        HolonomicFunction::from_taylor(operator, BigRational::zero(), self.limits, |required| {
            self.terms(required)
        })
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
            crate::check_cancelled()?;
            limits.check_degree(i.max(j))?;
            limits.check_rational(coefficient)?;
            let offset = i64::try_from(j).map_err(|_| HolonomicError::SizeOverflow)?
                - i64::try_from(i).map_err(|_| HolonomicError::SizeOverflow)?;
            let entry = offsets.entry(offset).or_insert_with(UniPolynomial::zero);
            *entry = entry.sub(&falling_polynomial(j)?.scale(&-coefficient));
        }
        let (&leading, _) = offsets
            .last_key_value()
            .ok_or(HolonomicError::ZeroOperator)?;
        let trailing = *offsets.first_key_value().expect("nonzero operator").0;
        let span = usize::try_from(leading.abs_diff(trailing))
            .map_err(|_| HolonomicError::SizeOverflow)?;
        check_storage::<UniPolynomial>(span.saturating_add(1))?;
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
        let sign = leading
            .leading_coefficient()
            .expect("nonzero leading polynomial")
            .is_positive();
        // A shift with constant sign certifies the whole tail. Grow only as far
        // as necessary so increasing a resource limit does not slow ordinary germs.
        let mut end = self.first;
        loop {
            crate::check_cancelled()?;
            let tail = leading.shift(i64::try_from(end).map_err(|_| HolonomicError::SizeOverflow)?);
            if !tail.coefficient(0).is_zero()
                && (0..=tail.degree().expect("nonzero polynomial")).all(|i| {
                    let c = tail.coefficient(i);
                    c.is_zero() || c.is_positive() == sign
                })
            {
                break;
            }
            if end == limits.terms() {
                return Err(HolonomicError::InitialPrefixLimit);
            }
            end = end.saturating_mul(2).saturating_add(1).min(limits.terms());
        }
        for i in (self.first..end).rev() {
            crate::check_cancelled()?;
            if leading.evaluate(&integer(i)).is_zero() {
                limits.check_terms(i + 1)?;
                return Ok(i + 1);
            }
        }
        Ok(self.first)
    }

    fn validate(
        &self,
        seed: &[BigRational],
        limits: HolonomicLimits,
    ) -> Result<(), HolonomicError> {
        limits.check_terms(seed.len())?;
        for value in seed {
            crate::check_cancelled()?;
            limits.check_rational(value)?;
        }
        for i in self.first..seed.len() {
            crate::check_cancelled()?;
            if !self.residual(seed, i).is_zero() {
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
            crate::check_cancelled()?;
            let index = integer(i);
            let divisor = self.polynomials[0].evaluate(&index);
            let value = -self.remainder(&result, i, &index) / divisor;
            limits.check_rational(&value)?;
            result.push(value);
        }
        Ok(result)
    }

    fn residual(&self, values: &[BigRational], i: usize) -> BigRational {
        let index = integer(i);
        self.polynomials[0].evaluate(&index) * &values[i] + self.remainder(values, i, &index)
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

fn falling_polynomial(order: usize) -> Result<UniPolynomial, HolonomicError> {
    check_storage::<BigRational>(order.saturating_add(1))?;
    (0..order).try_fold(UniPolynomial::one(), |p, i| {
        crate::check_cancelled()?;
        Ok(p.mul(&UniPolynomial::from_coefficients([
            -integer(i),
            BigRational::one(),
        ])))
    })
}

fn evaluate_polynomial(
    p: &UniPolynomial,
    x: &UniPolynomial,
) -> Result<UniPolynomial, HolonomicError> {
    (0..=p.degree().unwrap_or(0))
        .rev()
        .try_fold(UniPolynomial::zero(), |a, i| {
            crate::check_cancelled()?;
            Ok(a.mul(x).sub(&UniPolynomial::constant(-p.coefficient(i))))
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
        let dim = system
            .len()
            .checked_mul(depth)
            .ok_or(HolonomicError::SizeOverflow)?;
        self.limits.check_dense_system(dim)?;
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
                crate::check_cancelled()?;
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
        ring: &impl RingContext<BigRational, Error = Infallible>,
    ) -> Result<Vec<BigRational>, HolonomicError> {
        self.limits.check_matrix(count, count)?;
        let entries = count
            .checked_mul(self.modulus.len())
            .ok_or(HolonomicError::SizeOverflow)?;
        check_storage::<BigRational>(entries)?;
        let mut rows = self
            .analytic_modulus
            .iter()
            .rev()
            .map(|(p, q)| {
                quotient(
                    p.coefficients(),
                    q.coefficients(),
                    count,
                    &CanonicalField::new(),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Each row starts as p_i; its solved prefix is H_i = p_i + z H_{i+1}.
        // The coefficient of the unknown z_n in H_i[n] is ∂H_i/∂z at the origin.
        let one = BigRational::one();
        let mut suffix = &one;
        let mut slope = BigRational::zero();
        let mut slopes = Vec::with_capacity(rows.len());
        for row in &mut rows {
            crate::check_cancelled()?;
            slope = constant * slope + suffix;
            slopes.push(slope.clone());
            row[0] += constant * suffix;
            suffix = &row[0];
        }

        let mut root = Vec::with_capacity(count);
        root.push(constant.clone());
        for n in 1..count {
            crate::check_cancelled()?;
            let mut suffix = std::slice::from_ref(&one);
            for row in &mut rows {
                row[n] += product_coefficient(&root, suffix, n, ring)?;
                suffix = &row[..=n];
            }
            let value = -&suffix[n] / derivative;
            self.limits.check_rational(&value)?;
            for (row, slope) in rows.iter_mut().zip(&slopes) {
                row[n] += slope * &value;
            }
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
        let length = n.checked_add(n - 1).ok_or(HolonomicError::SizeOverflow)?;
        let mut result = convolve(a, b, length, &CanonicalRing)?;
        for degree in (n..result.len()).rev() {
            crate::check_cancelled()?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[derive(Default)]
    struct CountingRing(Cell<usize>);

    impl RingContext<BigRational> for CountingRing {
        type Error = Infallible;
        fn zero(&self) -> BigRational {
            BigRational::zero()
        }
        fn one(&self) -> BigRational {
            BigRational::one()
        }
        fn try_is_zero(&self, x: &BigRational) -> Result<bool, Infallible> {
            Ok(x.is_zero())
        }
        fn add(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, Infallible> {
            Ok(x + y)
        }
        fn sub(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, Infallible> {
            Ok(x - y)
        }
        fn mul(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, Infallible> {
            self.0.set(self.0.get() + 1);
            Ok(x * y)
        }
    }

    #[test]
    fn dense_implicit_branch_has_quadratic_product_growth() {
        // z³ = (1-x)^(-3) has a dense branch z = 1/(1-x) through z(0) = 1.
        let x = Symbol::new("x");
        let denominator = Rat::one()
            .sub(&Rat::variable(x.clone()))
            .unwrap()
            .pow(3)
            .unwrap();
        let modulus = [
            Rat::one().neg().div(&denominator).unwrap(),
            Rat::zero(),
            Rat::zero(),
        ];
        let extension = Extension::new(&modulus, &x, HolonomicLimits::default()).unwrap();
        let constant = BigRational::one();
        let derivative = extension.validate_branch(&constant).unwrap();
        let mut previous = None;
        for count in [16, 32, 64, 128] {
            let ring = CountingRing::default();
            let root = extension
                .branch_series(&constant, &derivative, count, &ring)
                .unwrap();
            assert_eq!(root, vec![constant.clone(); count]);
            let products = ring.0.get();
            assert!(products > 0 && products <= count * count);
            if let Some(last) = previous {
                assert!(products <= 5 * last, "{count} terms: {products} vs {last}");
            }
            previous = Some(products);
        }
    }
}
