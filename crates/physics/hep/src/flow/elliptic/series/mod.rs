//! Exact rational-exponent Frobenius solutions at finite centers and infinity.

mod euler;
mod exact;

use num_rational::BigRational;
use num_traits::Zero;
pub use symrs_algebra::series::frobenius::FrobeniusSeries;
use symrs_algebra::series::frobenius::{Coefficient, EulerEquation, FrobeniusError};
use symrs_algebra::series::{SeriesError, TruncatedPowerSeries, quotient};
use symrs_algebra::{AlgExtElem, ExtPoly, RationalFunction, UniPolynomial};
use symrs_core::Symbol;

use super::{EllipticError, PicardFuchsOperator, Result};
use crate::flow::de_system::spectator::spectator_symbols;

pub use exact::{Local, LocalBasis, LocalSeries, algebraic_center};

/// Bounds the dense input degree and output precision of an exact local expansion.
#[derive(Clone, Copy, Debug)]
pub struct FrobeniusLimits {
    max_order: usize,
    max_input_degree: usize,
}

impl Default for FrobeniusLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl FrobeniusLimits {
    /// No user-imposed degree or order limit. Dense storage checks still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_order: usize::MAX,
            max_input_degree: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_order(mut self, max_order: usize) -> Self {
        self.max_order = max_order;
        self
    }

    #[must_use]
    pub const fn with_max_input_degree(mut self, max_input_degree: usize) -> Self {
        self.max_input_degree = max_input_degree;
        self
    }

    pub(super) fn check<T>(self, order: usize) -> Result<()> {
        symrs_core::check_cancelled()?;
        if order > self.max_order
            || order
                .checked_add(1)
                .is_none_or(|n| std::alloc::Layout::array::<T>(n).is_err())
        {
            return Err(EllipticError::LimitExceeded("series order"));
        }
        Ok(())
    }
}

/// Rational local coordinate `t = s − center`, or `t = 1/s` at infinity.
/// For finite algebraic points use [`PicardFuchsOperator::frobenius_at_algebraic`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrobeniusCenter {
    Finite(BigRational),
    Infinity,
}

/// Solutions in increasing indicial-root order, then increasing leading log power.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrobeniusBasis<C = BigRational> {
    solutions: Vec<FrobeniusSeries<C>>,
}

impl<C> FrobeniusBasis<C> {
    pub fn solutions(&self) -> &[FrobeniusSeries<C>] {
        &self.solutions
    }

    pub fn first(&self) -> &FrobeniusSeries<C> {
        &self.solutions[0]
    }

    pub fn second(&self) -> Result<&FrobeniusSeries<C>> {
        self.solutions.get(1).ok_or(EllipticError::NoSecondSolution)
    }

    pub fn is_logarithmic(&self) -> bool {
        self.solutions
            .iter()
            .any(|series| !series.log_coefficients().is_empty())
    }
}

impl<C: Coefficient> FrobeniusBasis<C> {
    /// `scale * t * exp(second/first)` modulo the first omitted degree.
    /// The scale fixes the additive constant in the logarithmic period.
    pub fn nome(&self, scale: &BigRational) -> Result<Vec<C>> {
        symrs_core::check_cancelled()?;
        let (first, second) = self.logarithmic_periods()?;
        let field = &first[0];
        let mut nome = buffer(first.len())?;
        nome.push(field.zero());
        if first.len() == 1 {
            return Ok(nome);
        }
        let ratio = quotient(second, first, first.len() - 1, field).map_err(nome_error)?;
        let exponential = TruncatedPowerSeries::new(ratio)
            .exp(field)
            .map_err(nome_error)?;
        let scale = field.lift_rational(scale.clone());
        for coefficient in exponential.coefficients() {
            symrs_core::check_cancelled()?;
            nome.push(
                field
                    .mul(&scale, coefficient)
                    .map_err(Into::<FrobeniusError>::into)?,
            );
        }
        Ok(nome)
    }

    fn logarithmic_periods(&self) -> Result<(&[C], &[C])> {
        let first = self.first();
        let second = self.second()?;
        if !first.exponent().is_zero()
            || !second.exponent().is_zero()
            || !first.log_coefficients().is_empty()
            || second.log_coefficients().len() != 1
            || second.log_coefficients()[0] != first.coefficients()
        {
            return Err(EllipticError::NomeNeedsLogarithm);
        }
        Ok((first.coefficients(), second.coefficients()))
    }
}

impl PicardFuchsOperator {
    /// Clear a single LCM after making the operator monic. This removes scalar
    /// content, so common zeros cannot become spurious singularities.
    pub(in crate::flow) fn primitive_coefficients(&self) -> Result<Vec<UniPolynomial>> {
        let leading = &self.coefficients()[self.order()];
        let mut monic = Vec::with_capacity(self.coefficients().len());
        for coefficient in self.coefficients() {
            symrs_core::check_cancelled()?;
            monic.push(coefficient.div(leading)?);
        }
        euler::clear_denominators(self.variable(), &monic, FrobeniusLimits::unbounded())
    }

    /// Monic indicial polynomial in the local exponent, including irrational roots.
    /// For an indicial polynomial that still depends on spectators, convert
    /// the operator to `PicardFuchsOperator<AlgebraicScalar>` first.
    pub fn indicial_polynomial(
        &self,
        center: FrobeniusCenter,
        limits: FrobeniusLimits,
    ) -> Result<UniPolynomial> {
        if !spectator_symbols(self.coefficients().iter(), &[], self.variable())?.is_empty() {
            let point = match center {
                FrobeniusCenter::Finite(a) => Some(RationalFunction::from_rational(a)),
                FrobeniusCenter::Infinity => None,
            };
            let coefficients = euler::parametric_indicial(
                self.variable(),
                self.coefficients().iter(),
                point.as_ref(),
                limits.max_input_degree,
            )?;
            let rational = coefficients
                .iter()
                .map(RationalFunction::as_rational)
                .collect::<Option<Vec<_>>>()
                .ok_or(EllipticError::ParametricIndicial)?;
            return Ok(UniPolynomial::from_coefficients(rational));
        }
        let equation = euler::rational(self.variable(), self.coefficients(), &center, 0, limits)?;
        Ok(UniPolynomial::from_coefficients(equation.monic_indicial()?))
    }

    /// Monic indicial polynomial over the number field of the center.
    /// Does not require the indicial roots to be rational.
    pub fn indicial_polynomial_at_algebraic(
        &self,
        center: &AlgExtElem,
        limits: FrobeniusLimits,
    ) -> Result<ExtPoly> {
        let equation = euler::algebraic(
            self.variable(),
            self.coefficients(),
            center,
            false,
            None,
            0,
            limits,
        )?;
        Ok(ExtPoly::new(center.field(), equation.monic_indicial()?)?)
    }

    /// Full rational-exponent Frobenius basis through inclusive `order`, including
    /// higher logarithms at repeated roots and integer resonances.
    pub fn frobenius(
        &self,
        center: FrobeniusCenter,
        order: usize,
        limits: FrobeniusLimits,
    ) -> Result<FrobeniusBasis> {
        let eq = euler::rational(self.variable(), self.coefficients(), &center, order, limits)?;
        FrobeniusBasis::periods(&eq, self.variable())
    }

    /// Full rational-exponent basis in `t = s − center`, computed modulo the
    /// minimal polynomial of the center’s field generator, through inclusive `order`.
    pub fn frobenius_at_algebraic(
        &self,
        center: &AlgExtElem,
        order: usize,
        limits: FrobeniusLimits,
    ) -> Result<FrobeniusBasis<AlgExtElem>> {
        let eq = euler::algebraic(
            self.variable(),
            self.coefficients(),
            center,
            false,
            None,
            order,
            limits,
        )?;
        FrobeniusBasis::periods(&eq, self.variable())
    }

    /// Analytic particular solution of `L y = source` with a prescribed constant
    /// term. Other free Taylor coefficients are set to zero. A nonzero compatibility
    /// obstruction is an error; this method does not introduce logarithms.
    pub fn analytic_solution(
        &self,
        center: BigRational,
        source: &RationalFunction,
        constant: BigRational,
        order: usize,
        limits: FrobeniusLimits,
    ) -> Result<FrobeniusSeries> {
        euler::at_center(
            self.variable(),
            self.coefficients(),
            &center,
            false,
            Some(source),
            order,
            limits,
        )?
        .analytic(constant)
        .map_err(Into::into)
    }

    /// Analytic particular solution in the number field of `center` with the
    /// given constant in that same field. Other free coefficients are zero.
    pub fn analytic_solution_at_algebraic(
        &self,
        center: &AlgExtElem,
        source: &RationalFunction,
        constant: AlgExtElem,
        order: usize,
        limits: FrobeniusLimits,
    ) -> Result<FrobeniusSeries<AlgExtElem>> {
        euler::algebraic(
            self.variable(),
            self.coefficients(),
            center,
            false,
            Some(source),
            order,
            limits,
        )?
        .analytic(constant)
        .map_err(Into::into)
    }
}

fn nome_error<E: Into<FrobeniusError>>(error: SeriesError<E>) -> EllipticError {
    match error {
        SeriesError::Cancelled(e) => EllipticError::Cancelled(e),
        SeriesError::Scalar(e) => EllipticError::from(e.into()),
        SeriesError::Overflow => EllipticError::LimitExceeded("series storage"),
        _ => EllipticError::NomeNeedsLogarithm,
    }
}

fn buffer<T>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| EllipticError::LimitExceeded("series storage"))?;
    Ok(values)
}

impl From<FrobeniusError> for EllipticError {
    fn from(error: FrobeniusError) -> Self {
        match error {
            FrobeniusError::Cancelled(e) => Self::Cancelled(e),
            FrobeniusError::Extension(e) => Self::Extension(e),
            FrobeniusError::RationalFunction(e) => Self::Rational(e),
            FrobeniusError::Polynomial(e) => Self::Polynomial(e),
            FrobeniusError::InvalidOrder => Self::InvalidOrder,
            FrobeniusError::IrregularPoint => Self::IrregularPoint,
            FrobeniusError::InvalidRoot | FrobeniusError::IndicialFactorization => {
                Self::IndicialFactorization
            }
            FrobeniusError::IrrationalExponent => Self::IrrationalExponent,
            FrobeniusError::Resonance(n) => Self::Resonance(n),
            FrobeniusError::LimitExceeded(reason) => Self::LimitExceeded(reason),
        }
    }
}

impl<C: Coefficient> FrobeniusBasis<C> {
    fn periods(eq: &EulerEquation<C>, variable: &Symbol) -> Result<Self> {
        Ok(Self {
            solutions: eq.basis(variable)?,
        })
    }
}
