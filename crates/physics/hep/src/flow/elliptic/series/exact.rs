//! Select the smallest common coefficient field for a local calculation.

use crate::flow::de_system::{contains_symbol, spectator::spectator_symbols};
use num_rational::BigRational;
use num_traits::Zero;
use std::collections::HashSet;
use symrs::math::solving::algebraic_roots::algebraic_roots;
use symrs::math::structures::algebraic_field::AlgebraicScalar;
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationError, MultivariateFactorizationLimits,
    MultivariateFactorizationOutcome, factor_multivariate_polynomial_with_limits,
};
use symrs_algebra::{
    AlgExtElem, AlgebraicExtension, ExtPoly, ParametricPolynomial, Polynomial, RationalFunction,
    UniPolynomial, factor_over_extension, merge_extensions,
};
use symrs_core::{DomainCondition, Expr, Symbol};

use super::EulerEquation;
use super::euler::{self, algebraic_polynomials};
use super::{
    EllipticError, FrobeniusBasis, FrobeniusLimits, FrobeniusSeries, PicardFuchsOperator, Result,
};

/// Exact local data in Q or in the required coefficient field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Local<R, A, P = std::convert::Infallible> {
    Rational(R),
    Algebraic(A),
    Parametric(P),
}

/// Exact Frobenius basis over Q, Q(α), or Q(spectators).
pub type LocalBasis =
    Local<FrobeniusBasis, FrobeniusBasis<AlgExtElem>, FrobeniusBasis<RationalFunction>>;

/// Exact Frobenius series over Q, Q(α), or Q(spectators).
pub type LocalSeries =
    Local<FrobeniusSeries, FrobeniusSeries<AlgExtElem>, FrobeniusSeries<RationalFunction>>;

impl PicardFuchsOperator<AlgebraicScalar> {
    /// Ascending coefficients of the monic indicial polynomial; `None` denotes infinity.
    /// Rational functions in spectator symbols are retained without specialization.
    pub fn indicial_polynomial(
        &self,
        center: Option<&Expr>,
        limits: FrobeniusLimits,
    ) -> Result<Local<Vec<BigRational>, Vec<AlgebraicScalar>>> {
        if let Some(coefficients) = spectator_coefficients(self.variable(), self.coefficients())? {
            let point = center
                .map(RationalFunction::from_expr_algebraic)
                .transpose()?;
            if point
                .as_ref()
                .is_some_and(|p| contains_symbol(p, self.variable()))
            {
                return Err(EllipticError::InvalidCenter);
            }
            let values = euler::parametric_indicial(
                self.variable(),
                coefficients.into_iter(),
                point.as_ref(),
                limits.max_input_degree,
            )?;
            if let Some(rational) = values
                .iter()
                .map(RationalFunction::as_rational)
                .collect::<Option<Vec<_>>>()
            {
                return Ok(Local::Rational(rational));
            }
            return Ok(Local::Algebraic(
                values.into_iter().map(AlgebraicScalar::from).collect(),
            ));
        }
        match Local::from_coefficients(
            self.variable(),
            self.coefficients(),
            center,
            None,
            None,
            0,
            limits,
        )? {
            Local::Rational(eq) => Ok(Local::Rational(eq.monic_indicial()?)),
            Local::Algebraic(eq) => Ok(Local::Algebraic(
                eq.monic_indicial()?
                    .into_iter()
                    .map(AlgebraicScalar::constant)
                    .collect(),
            )),
            Local::Parametric(eq) => Ok(Local::Algebraic(
                eq.monic_indicial()?
                    .into_iter()
                    .map(AlgebraicScalar::from)
                    .collect(),
            )),
        }
    }

    /// Full rational-exponent Frobenius basis over the common field, including
    /// logarithms, through inclusive `order`. `None` denotes infinity.
    pub fn frobenius(
        &self,
        center: Option<&Expr>,
        order: usize,
        limits: FrobeniusLimits,
    ) -> Result<LocalBasis> {
        match Local::from_coefficients(
            self.variable(),
            self.coefficients(),
            center,
            None,
            None,
            order,
            limits,
        )? {
            Local::Rational(eq) => Ok(Local::Rational(FrobeniusBasis::periods(
                &eq,
                self.variable(),
            )?)),
            Local::Algebraic(eq) => Ok(Local::Algebraic(FrobeniusBasis::periods(
                &eq,
                self.variable(),
            )?)),
            Local::Parametric(eq) => Ok(Local::Parametric(FrobeniusBasis::periods(
                &eq,
                self.variable(),
            )?)),
        }
    }

    /// Solve `L y = source` analytically with the specified initial value.
    /// The source and initial value may introduce further algebraic constants.
    pub fn analytic_solution(
        &self,
        center: &Expr,
        source: &Expr,
        constant: &Expr,
        order: usize,
        limits: FrobeniusLimits,
    ) -> Result<LocalSeries> {
        let source = AlgebraicScalar::from_expr(source)?;
        let value = center_scalar(constant, self.variable())?;
        let equation = Local::from_coefficients(
            self.variable(),
            self.coefficients(),
            Some(center),
            Some(&source),
            Some(&value),
            order,
            limits,
        )?;
        equation.analytic(&value)
    }
}

impl Local<EulerEquation<BigRational>, EulerEquation<AlgExtElem>, EulerEquation<RationalFunction>> {
    fn analytic(&self, value: &AlgebraicScalar) -> Result<LocalSeries> {
        match self {
            Local::Rational(eq) => Ok(Local::Rational(eq.analytic(rational_value(value)?)?)),
            Local::Algebraic(eq) => {
                let value = embedded_value(value, eq.indicial()[0].field())?;
                Ok(Local::Algebraic(eq.analytic(value)?))
            }
            Local::Parametric(eq) => {
                let value = value
                    .as_rational_function()
                    .ok_or(EllipticError::SpectatorExtension)?;
                Ok(Local::Parametric(eq.analytic(value.clone())?))
            }
        }
    }

    fn from_coefficients(
        variable: &Symbol,
        coefficients: &[AlgebraicScalar],
        point: Option<&Expr>,
        source: Option<&AlgebraicScalar>,
        value: Option<&AlgebraicScalar>,
        order: usize,
        limits: FrobeniusLimits,
    ) -> Result<Self> {
        symrs_core::check_cancelled()?;
        let point = point.map(|p| center_scalar(p, variable)).transpose()?;
        let has_spectators = !spectator_symbols(
            coefficients
                .iter()
                .chain(point.as_ref())
                .chain(source)
                .chain(value)
                .flat_map(AlgebraicScalar::coordinates),
            &[],
            variable,
        )?
        .is_empty();
        if has_spectators {
            fn to_rf(c: &AlgebraicScalar) -> Result<&RationalFunction> {
                c.as_rational_function()
                    .ok_or(EllipticError::SpectatorExtension)
            }
            let rf_coeffs = coefficients.iter().map(to_rf).collect::<Result<Vec<_>>>()?;
            let rf_point = point.as_ref().map(to_rf).transpose()?;
            let rf_source = source.map(to_rf).transpose()?;
            if let Some(v) = value {
                to_rf(v)?;
            }
            let zero = RationalFunction::zero();
            let center = rf_point.unwrap_or(&zero);
            return Ok(Local::Parametric(euler::parametric(
                variable,
                rf_coeffs,
                center,
                rf_point.is_none(),
                rf_source,
                order,
                limits,
            )?));
        }
        let values = coefficients
            .iter()
            .chain(point.as_ref())
            .chain(source)
            .chain(value);
        if let Some(field) = AlgebraicScalar::common_extension(values)? {
            let center = match &point {
                Some(a) => embedded_value(a, &field)?,
                None => field.zero(),
            };
            return Ok(Local::Algebraic(euler::algebraic(
                variable,
                coefficients,
                &center,
                point.is_none(),
                source,
                order,
                limits,
            )?));
        }
        fn rational(c: &AlgebraicScalar) -> &RationalFunction {
            c.as_rational_function().expect("no extension required")
        }
        let center = point
            .as_ref()
            .map(rational_value)
            .transpose()?
            .unwrap_or_else(BigRational::zero);
        Ok(Local::Rational(euler::at_center(
            variable,
            coefficients.iter().map(rational),
            &center,
            point.is_none(),
            source.map(rational),
            order,
            limits,
        )?))
    }
}

impl<C: Clone + Into<AlgebraicScalar>> PicardFuchsOperator<C> {
    /// Distinct finite poles of the monic operator. Common polynomial factors
    /// and spurious conjugate roots of coordinate denominators are removed.
    pub fn singular_points(&self) -> Result<Vec<Expr>> {
        let coefficients = self
            .coefficients()
            .iter()
            .cloned()
            .map(Into::into)
            .collect::<Vec<AlgebraicScalar>>();
        if let Some(values) = spectator_coefficients(self.variable(), &coefficients)? {
            return parametric_poles(&values, self.variable());
        }
        let field = match AlgebraicScalar::common_extension(coefficients.iter())? {
            Some(field) => field,
            None => merge_extensions(&[])?.0,
        };
        let mut polynomials = algebraic_polynomials(
            self.variable(),
            coefficients.into_iter(),
            &field,
            FrobeniusLimits::unbounded(),
        )?;
        let leading = ExtPoly::new(&field, polynomials.pop().expect("positive order"))?;
        let mut gcd = leading.clone();
        for coefficients in polynomials {
            symrs_core::check_cancelled()?;
            if gcd.degree() == Some(0) {
                break;
            }
            gcd = gcd.gcd(&ExtPoly::new(&field, coefficients)?)?;
        }
        let poles = leading.exact_div(&gcd)?.monic()?;
        pole_roots(&poles, self.variable())
    }
}

fn spectator_coefficients<'a>(
    variable: &Symbol,
    coefficients: &'a [AlgebraicScalar],
) -> Result<Option<Vec<&'a RationalFunction>>> {
    let coordinates = coefficients.iter().flat_map(AlgebraicScalar::coordinates);
    if spectator_symbols(coordinates, &[], variable)?.is_empty() {
        return Ok(None);
    }
    let values = coefficients
        .iter()
        .map(AlgebraicScalar::as_rational_function)
        .collect::<Option<Vec<_>>>()
        .ok_or(EllipticError::SpectatorExtension)?;
    Ok(Some(values))
}

/// A denominator of a reduced coefficient a_k/a_n contributes exactly its
/// x-dependent irreducible factors. Parameter content is a unit in Q(S).
fn parametric_poles(coefficients: &[&RationalFunction], variable: &Symbol) -> Result<Vec<Expr>> {
    let (leading, lower) = coefficients.split_last().expect("positive order");
    let mut denominators = HashSet::new();
    let mut factors = HashSet::new();
    let mut roots = Vec::new();
    for coefficient in lower {
        symrs_core::check_cancelled()?;
        let ratio = coefficient.div(leading)?;
        let denominator = ratio.denominator();
        if !denominator.variables().contains(variable) || !denominators.insert(denominator.clone())
        {
            continue;
        }
        let factorization = match factor_multivariate_polynomial_with_limits(
            denominator,
            MultivariateFactorizationLimits::unbounded(),
        ) {
            Ok(MultivariateFactorizationOutcome::Complete(f)) => f,
            Err(MultivariateFactorizationError::Cancelled(e)) => return Err(e.into()),
            Err(e) => return Err(e.into()),
            Ok(_) => return Err(EllipticError::UnresolvedSingularPoints),
        };
        for factor in factorization.factors() {
            symrs_core::check_cancelled()?;
            let polynomial = factor.polynomial();
            if !polynomial.variables().contains(variable) || !factors.insert(polynomial.clone()) {
                continue;
            }
            roots.extend(factor_roots(polynomial, variable)?);
        }
    }
    Ok(roots)
}

fn factor_roots(polynomial: &Polynomial, variable: &Symbol) -> Result<Vec<Expr>> {
    if polynomial.variables().len() == 1 {
        return Ok(algebraic_roots(polynomial, variable)?
            .iter()
            .map(AlgExtElem::to_expr)
            .collect());
    }
    let values = ParametricPolynomial::from_polynomial(polynomial, variable)?
        .coefficients()
        .iter()
        .map(RationalFunction::to_expr)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    radical_roots(&values)
}

fn radical_roots(coefficients: &[Expr]) -> Result<Vec<Expr>> {
    let solved = symrs::math::radical_roots(coefficients);
    symrs_core::check_cancelled()?;
    let roots = solved
        .filter(|r| r.len() == coefficients.len() - 1)
        .ok_or(EllipticError::UnresolvedSingularPoints)?;
    Ok(roots.into_iter().map(|(root, _)| root).collect())
}

fn pole_roots(poles: &ExtPoly, variable: &Symbol) -> Result<Vec<Expr>> {
    if let Some(polynomial) = rational_polynomial(poles) {
        return rational_roots(&polynomial, variable);
    }
    let mut roots = Vec::new();
    for (factor, _) in factor_over_extension(poles)?.factors() {
        symrs_core::check_cancelled()?;
        if factor.degree() == Some(1) {
            roots.push(factor.coefficient(0).neg().to_expr());
        } else if let Some(poly) = rational_polynomial(factor) {
            roots.extend(rational_roots(&poly, variable)?);
        } else {
            let degree = factor.degree().expect("nonconstant irreducible factor");
            let coefficients = (0..=degree)
                .map(|i| factor.coefficient(i).to_expr())
                .collect::<Vec<_>>();
            roots.extend(radical_roots(&coefficients)?);
        }
    }
    Ok(roots)
}

fn rational_polynomial(poly: &ExtPoly) -> Option<UniPolynomial> {
    let coefficients = (0..=poly.degree()?)
        .map(|i| poly.coefficient(i).as_rational())
        .collect::<Option<Vec<_>>>()?;
    Some(UniPolynomial::from_coefficients(coefficients))
}

fn rational_roots(poly: &UniPolynomial, variable: &Symbol) -> Result<Vec<Expr>> {
    Ok(algebraic_roots(&poly.to_polynomial(variable), variable)?
        .iter()
        .map(AlgExtElem::to_expr)
        .collect())
}

/// Evaluate a closed radical or indexed algebraic root, preserving its embedding.
pub fn algebraic_center(expression: &Expr) -> Result<AlgExtElem> {
    let value = closed_constant(expression)?;
    let field = match AlgebraicScalar::common_extension(std::iter::once(&value))? {
        Some(field) => field,
        None => merge_extensions(&[])?.0,
    };
    embedded_value(&value, &field)
}

fn closed_constant(expression: &Expr) -> Result<AlgebraicScalar> {
    // Coefficients use field semantics, but a center must be defined as written.
    for condition in expression.domain_conditions() {
        match condition {
            DomainCondition::NonZero(x) if !closed_constant(x)?.is_zero() => {}
            _ => return Err(EllipticError::InvalidCenter),
        }
    }
    let value = AlgebraicScalar::from_expr(expression)?;
    if value.symbols().next().is_some() {
        return Err(EllipticError::InvalidCenter);
    }
    Ok(value)
}

fn center_scalar(expression: &Expr, variable: &Symbol) -> Result<AlgebraicScalar> {
    for condition in expression.domain_conditions() {
        match condition {
            DomainCondition::NonZero(x) if !center_scalar(x, variable)?.is_zero() => {}
            _ => return Err(EllipticError::InvalidCenter),
        }
    }
    let value = AlgebraicScalar::from_expr(expression)?;
    if value.symbols().any(|symbol| symbol == variable) {
        return Err(EllipticError::InvalidCenter);
    }
    Ok(value)
}

fn rational_value(value: &AlgebraicScalar) -> Result<BigRational> {
    value
        .as_rational_function()
        .and_then(RationalFunction::as_rational)
        .ok_or(EllipticError::InvalidCenter)
}

fn embedded_value(value: &AlgebraicScalar, field: &AlgebraicExtension) -> Result<AlgExtElem> {
    let coordinates = value
        .in_field(field)?
        .iter()
        .map(RationalFunction::as_rational)
        .collect::<Option<Vec<_>>>()
        .ok_or(EllipticError::InvalidCenter)?;
    Ok(field.from_coefficients(coordinates))
}
