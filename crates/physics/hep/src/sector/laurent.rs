//! Endpoint subtraction and exact Laurent coefficients.

#![allow(clippy::mutable_key_type)] // Expr keys only cache their derived hash.

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::CanonicalRing;
use symrs_algebra::series::{
    FormalExprField, SeriesError, TruncatedLaurentSeries, TruncatedPowerSeries, convolve, quotient,
};
use symrs_core::{ExactConstant, Expr, ExprView, Symbol, free_symbols, substitute};

use super::{EndpointExponent, Sector, SectorDecomposition, SectorError};

/// One coefficient integrand on the open unit cube of the listed variables.
/// The zero-dimensional cube denotes an ordinary scalar contribution.
#[derive(Clone, Debug)]
pub struct SectorIntegrand {
    variables: Vec<Symbol>,
    expression: Expr,
}

impl SectorIntegrand {
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    pub fn expression(&self) -> &Expr {
        &self.expression
    }
}

/// Laurent coefficients as sums of absolutely convergent integrals in the Euclidean region.
/// Absent orders denote zero; contributions are not simplified across charts.
#[derive(Clone, Debug, Default)]
pub struct SectorLaurent {
    pub(super) max_quadrature_points: usize,
    coefficients: BTreeMap<i32, Vec<SectorIntegrand>>,
    euclidean_coefficients: Vec<(Expr, bool)>,
}

impl SectorLaurent {
    pub fn coefficients(&self) -> &BTreeMap<i32, Vec<SectorIntegrand>> {
        &self.coefficients
    }

    pub(super) fn euclidean_coefficients(&self) -> &[(Expr, bool)] {
        &self.euclidean_coefficients
    }
}

impl SectorDecomposition {
    /// Expands through `max_order` (inclusive), including any more singular poles.
    ///
    /// Iterated subtraction removes every nonintegrable endpoint power. The
    /// resulting expressions may have integrable logarithms and removable
    /// singularities at boundary points; evaluate inside the unit cube.
    pub fn laurent(&self, max_order: i32) -> Result<SectorLaurent, SectorError> {
        symrs_core::check_cancelled()?;
        if self.sectors().is_empty() {
            return Ok(SectorLaurent::default());
        }
        let mut output = SectorLaurent {
            max_quadrature_points: self.options.max_quadrature_points,
            euclidean_coefficients: self
                .sectors()
                .iter()
                .flat_map(Sector::euclidean_coefficients)
                .map(|(coefficient, constant)| (coefficient.clone(), constant))
                .collect(),
            ..SectorLaurent::default()
        };
        output.euclidean_coefficients.sort_unstable();
        output.euclidean_coefficients.dedup();
        let (u_power, f_power) = self.residual_powers_twice();
        let loops = i64::from(self.loop_count());
        let mut expansions = BTreeMap::new();
        let mut budget = self.options.max_subtraction_branches;
        for sector in self.sectors() {
            symrs_core::check_cancelled()?;
            let endpoints = sector
                .variables()
                .iter()
                .zip(sector.exponents())
                .map(|(x, &exponent)| Endpoint::new(x, exponent))
                .collect::<Result<Vec<_>, _>>()?;
            let gamma_shift = -i32::from(f_power >= 0 && f_power % 2 == 0);
            let poles = i32::try_from(endpoints.iter().filter(|e| e.has_pole()).count())
                .map_err(|_| SectorError::Overflow)?;
            let first_order = gamma_shift
                .checked_sub(poles)
                .ok_or(SectorError::Overflow)?;
            let degree = i64::from(max_order) - i64::from(first_order);
            if degree < 0 {
                continue;
            }
            let degree = usize::try_from(degree).map_err(|_| SectorError::Overflow)?;
            // The normalization recurrence stores a triangular DAG of products.
            if !crate::fits_dense_buffer::<Expr>(&[degree, degree]) {
                return Err(SectorError::ResourceLimit("Laurent coefficient storage"));
            }
            let normalization = match expansions.entry(degree) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => entry.insert(normalization(
                    f_power.checked_neg().ok_or(SectorError::Overflow)?,
                    loops,
                    self.powers(),
                    degree,
                )?),
            };
            SectorExpansion {
                degree,
                max_order,
                endpoints: &endpoints,
            }
            .expand(
                sector,
                (u_power, f_power),
                loops,
                normalization,
                &mut output,
                &mut budget,
            )?;
        }
        Ok(output)
    }
}

struct Endpoint {
    symbol: Symbol,
    variable: Expr,
    exponent: EndpointExponent,
    subtraction_order: usize,
}

impl Endpoint {
    fn new(symbol: &Symbol, exponent: EndpointExponent) -> Result<Self, SectorError> {
        let subtraction_order = (-(i128::from(exponent.constant_twice())) / 2).max(0);
        let subtraction_order =
            usize::try_from(subtraction_order).map_err(|_| SectorError::Overflow)?;
        let endpoint = Self {
            symbol: symbol.clone(),
            variable: Expr::symbol(symbol.name()),
            exponent,
            subtraction_order,
        };
        if endpoint.has_pole() && exponent.epsilon() == 0 {
            return Err(SectorError::UnregulatedEndpoint(symbol.clone()));
        }
        Ok(endpoint)
    }

    fn has_pole(&self) -> bool {
        self.subtraction_order > 0 && self.exponent.constant_twice() % 2 == 0
    }

    fn moment(&self, k: usize, degree: usize) -> Result<TruncatedLaurentSeries<Expr>, SectorError> {
        let constant =
            half(self.exponent.constant_twice()) + BigRational::from_integer(BigInt::from(k) + 1);
        reciprocal_linear(constant, self.exponent.epsilon(), degree)
    }
}

struct SectorExpansion<'a> {
    degree: usize,
    max_order: i32,
    endpoints: &'a [Endpoint],
}

#[derive(Clone)]
struct SubtractedTerm {
    regular: Vec<Expr>,
    moments: TruncatedLaurentSeries<Expr>,
    measure: Vec<Expr>,
    logs: Vec<Expr>,
    variables: Vec<Symbol>,
}

impl SectorExpansion<'_> {
    fn expand(
        &self,
        sector: &Sector,
        (u_power, f_power): (i64, i64),
        loops: i64,
        normalization: &TruncatedLaurentSeries<Expr>,
        output: &mut SectorLaurent,
        budget: &mut usize,
    ) -> Result<(), SectorError> {
        let regular_at_zero = Expr::mul([
            Expr::pow_rational(sector.u().clone(), half(u_power))?,
            Expr::pow_rational(sector.f().clone(), half(f_power))?,
        ]);
        let logarithms = Expr::add([
            scale(log(sector.u().clone()), loops + 1),
            scale(log(sector.f().clone()), -loops),
        ]);
        let term = SubtractedTerm {
            regular: exp_linear(logarithms, self.degree)?
                .into_iter()
                .map(|factor| Expr::mul([regular_at_zero.clone(), factor]))
                .collect(),
            moments: normalization.clone(),
            measure: Vec::new(),
            logs: Vec::new(),
            variables: Vec::new(),
        };
        let mut used = free_symbols(sector.u());
        used.extend(sector.f().free_symbols_iter().cloned());
        used.extend(sector.variables().iter().cloned());
        let aux = self
            .endpoints
            .iter()
            .filter(|e| e.subtraction_order > 1)
            .map(|_| {
                let symbol = (0..)
                    .map(|n| Symbol::new(format!("sector_remainder_{n}")))
                    .find(|symbol| used.insert(symbol.clone()))
                    .expect("unbounded symbol names");
                Expr::symbol(symbol.name())
            })
            .collect::<Vec<_>>();
        let mut aux = aux.iter();
        let mut states = vec![term];
        for endpoint in self.endpoints {
            symrs_core::check_cancelled()?;
            let auxiliary =
                (endpoint.subtraction_order > 1).then(|| aux.next().expect("auxiliary count"));
            let previous = std::mem::take(&mut states);
            for mut term in previous {
                states.extend(term.subtract(endpoint, auxiliary, self.degree, budget)?);
                if term.regular.iter().any(|e| !e.is_zero()) {
                    states.push(term);
                }
            }
        }
        for term in states {
            term.emit(self.max_order, &mut output.coefficients)?;
        }
        Ok(())
    }
}

impl SubtractedTerm {
    fn subtract(
        &mut self,
        endpoint: &Endpoint,
        auxiliary: Option<&Expr>,
        degree: usize,
        budget: &mut usize,
    ) -> Result<Vec<Self>, SectorError> {
        let mut pinned = Vec::new();
        let mut derivatives = self.regular.clone();
        let order = endpoint.subtraction_order;
        let mut power = endpoint.exponent.constant_twice();
        for k in 0..order {
            symrs_core::check_cancelled()?;
            let at_zero = replace_all(&derivatives, &endpoint.variable, &Expr::integer(0))?;
            if at_zero.iter().any(|e| !e.is_zero()) {
                *budget = budget
                    .checked_sub(1)
                    .ok_or(SectorError::ResourceLimit("subtraction branches"))?;
                let mut moment = self.clone();
                moment.regular = at_zero
                    .iter()
                    .map(|value| divided_factorial(value.clone(), k))
                    .collect::<Result<_, _>>()?;
                moment.moments = endpoint
                    .moment(k, degree)?
                    .mul(&self.moments, &CanonicalRing)
                    .map_err(series_error)?;
                pinned.push(moment);
            }
            if order == 1 {
                for (value, constant) in self.regular.iter_mut().zip(at_zero) {
                    *value += scale(constant, -1);
                }
            } else {
                let mut memo = HashMap::new();
                derivatives = derivatives
                    .iter()
                    .map(|e| derivative(e, &endpoint.symbol, &mut memo))
                    .collect::<Result<_, _>>()?;
            }
        }
        if let Some(t) = auxiliary {
            // The integral Taylor remainder avoids cancellation from subtracting
            // nearly equal values before division by a high endpoint power.
            let scaled = Expr::mul([endpoint.variable.clone(), t.clone()]);
            self.regular = replace_all(&derivatives, &endpoint.variable, &scaled)?;
            let one_minus_t = Expr::add([Expr::integer(1), scale(t.clone(), -1)]);
            self.measure.push(divided_factorial(
                Expr::pow(one_minus_t, order - 1)?,
                order - 1,
            )?);
            self.variables
                .push(t.as_symbol().expect("auxiliary variable").clone());
            power %= 2;
        }
        self.variables.push(endpoint.symbol.clone());
        if power != 0 {
            self.measure
                .push(Expr::pow_rational(endpoint.variable.clone(), half(power))?);
        }
        if endpoint.exponent.epsilon() != 0 {
            self.logs.push(scale(
                log(endpoint.variable.clone()),
                endpoint.exponent.epsilon(),
            ));
        }
        Ok(pinned)
    }

    fn emit(
        self,
        max_order: i32,
        output: &mut BTreeMap<i32, Vec<SectorIntegrand>>,
    ) -> Result<(), SectorError> {
        let start = self.moments.start();
        let last = i64::from(max_order) - start;
        if last < 0 {
            return Ok(());
        }
        let degree = usize::try_from(last).map_err(|_| SectorError::Overflow)?;
        let width = degree.checked_add(1).ok_or(SectorError::Overflow)?;
        let logs = exp_linear(Expr::add(self.logs), degree)?;
        let weighted = convolve(&logs, self.moments.coefficients(), width, &CanonicalRing)
            .map_err(series_error)?;
        let coefficients =
            convolve(&self.regular, &weighted, width, &CanonicalRing).map_err(series_error)?;
        let measure = Expr::mul(self.measure);
        for (power, coefficient) in (start..=i64::from(max_order)).zip(coefficients) {
            if !coefficient.is_zero() {
                output
                    .entry(i32::try_from(power).map_err(|_| SectorError::Overflow)?)
                    .or_default()
                    .push(SectorIntegrand {
                        variables: self.variables.clone(),
                        expression: Expr::mul([measure.clone(), coefficient]),
                    });
            }
        }
        Ok(())
    }
}

fn reciprocal_linear(
    constant: BigRational,
    slope: i64,
    degree: usize,
) -> Result<TruncatedLaurentSeries<Expr>, SectorError> {
    // A pure regulator pole still has a full relative window of known zeros.
    let denominator = [constant, BigRational::from_integer(slope.into())];
    let pole = usize::from(denominator[0].is_zero());
    let width = degree.checked_add(1).ok_or(SectorError::Overflow)?;
    let coefficients = quotient(
        &[BigRational::one()],
        &denominator[pole..],
        width,
        &BigRational::one(),
    )
    .map_err(series_error)?;
    TruncatedLaurentSeries::new(
        -i64::from(pole != 0),
        coefficients
            .into_iter()
            .map(Expr::from_normalized_rational)
            .collect(),
    )
    .map_err(series_error)
}

fn series_error<E>(error: SeriesError<E>) -> SectorError {
    match error {
        SeriesError::Cancelled(e) => SectorError::Cancelled(e),
        SeriesError::NonUnit => SectorError::Expression(symrs_core::ExprError::ZeroDenominator),
        SeriesError::Overflow => SectorError::Overflow,
        _ => unreachable!(
            "sector exponentials have zero constant and only divide by positive integers"
        ),
    }
}

fn normalization(
    argument_twice: i64,
    loops: i64,
    powers: &[u32],
    degree: usize,
) -> Result<TruncatedLaurentSeries<Expr>, SectorError> {
    let half_integer = argument_twice % 2 != 0;
    let base_twice = if half_integer { 1 } else { 2 };
    let delta = argument_twice
        .checked_sub(base_twice)
        .ok_or(SectorError::Overflow)?
        / 2;
    let denominator = powers.iter().try_fold(BigInt::one(), |product, &power| {
        Ok::<_, SectorError>(product * factorial((power - 1) as usize)?)
    })?;
    let normalization_at_base = Expr::rational(1, denominator)?;
    let width = degree.checked_add(1).ok_or(SectorError::Overflow)?;
    let mut log_coefficients = vec![Expr::integer(0); width];
    let base_value = if half_integer {
        if degree > 0 {
            log_coefficients[1] = scale(log(Expr::integer(2)), -2 * loops);
        }
        Expr::mul([
            normalization_at_base,
            Expr::pow_rational(Expr::exact_constant(ExactConstant::Pi), half(1))?,
        ])
    } else {
        normalization_at_base
    };
    for (n, logarithm) in log_coefficients.iter_mut().enumerate().skip(2) {
        symrs_core::check_cancelled()?;
        let slope = BigInt::from(-loops).pow(u32::try_from(n).map_err(|_| SectorError::Overflow)?);
        let half_factor = if half_integer {
            (BigInt::one() << n) - 1
        } else {
            BigInt::one()
        };
        *logarithm = Expr::mul([
            Expr::rational(slope * half_factor, n)?,
            Expr::apply("Zeta", [Expr::integer(n)]),
        ]);
    }
    let exponential = TruncatedPowerSeries::new(log_coefficients)
        .exp(&FormalExprField)
        .map_err(series_error)?;
    let mut coefficients = exponential.into_coefficients();
    for coefficient in &mut coefficients {
        symrs_core::check_cancelled()?;
        *coefficient = Expr::mul([base_value.clone(), coefficient.clone()]);
    }
    for k in 0..delta {
        symrs_core::check_cancelled()?;
        let constant = Expr::from_normalized_rational(half(base_twice + 2 * k));
        coefficients = convolve(
            &[constant, Expr::integer(loops)],
            &coefficients,
            width,
            &CanonicalRing,
        )
        .map_err(series_error)?;
    }
    let mut result = TruncatedLaurentSeries::new(0, coefficients).map_err(series_error)?;
    for k in 0..-delta {
        symrs_core::check_cancelled()?;
        let factor = reciprocal_linear(half(argument_twice + 2 * k), loops, degree)?;
        result = factor.mul(&result, &CanonicalRing).map_err(series_error)?;
    }
    Ok(result)
}

fn derivative(
    expression: &Expr,
    variable: &Symbol,
    memo: &mut HashMap<Expr, Expr>,
) -> Result<Expr, SectorError> {
    if let Some(cached) = memo.get(expression) {
        return Ok(cached.clone());
    }
    let value = match expression.view() {
        ExprView::Rational(_) => Expr::integer(0),
        ExprView::Symbol(symbol) => Expr::integer(i32::from(symbol == variable)),
        ExprView::Add(terms) => Expr::add(
            terms
                .iter()
                .map(|e| derivative(e, variable, memo))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        ExprView::Mul(factors) => {
            let mut terms = Vec::new();
            for (i, factor) in factors.iter().enumerate() {
                let d = derivative(factor, variable, memo)?;
                if !d.is_zero() {
                    terms.push(Expr::mul(
                        factors[..i]
                            .iter()
                            .cloned()
                            .chain([d])
                            .chain(factors[i + 1..].iter().cloned()),
                    ));
                }
            }
            Expr::add(terms)
        }
        ExprView::Pow { base, exponent } => derivative_power(
            base,
            BigRational::from_integer(exponent.clone()),
            variable,
            memo,
        )?,
        ExprView::RationalPow { base, exponent } => {
            derivative_power(base, exponent.clone(), variable, memo)?
        }
        ExprView::Function {
            function,
            args: [argument],
        } if function.name() == "Log" => {
            let d = derivative(argument, variable, memo)?;
            if d.is_zero() {
                d
            } else {
                Expr::mul([d, Expr::pow(argument.clone(), -1)?])
            }
        }
        _ => unreachable!("regular factor built from rational polynomial powers and logarithms"),
    };
    memo.insert(expression.clone(), value.clone());
    Ok(value)
}

fn derivative_power(
    base: &Expr,
    exponent: BigRational,
    variable: &Symbol,
    memo: &mut HashMap<Expr, Expr>,
) -> Result<Expr, SectorError> {
    let d = derivative(base, variable, memo)?;
    if d.is_zero() {
        return Ok(d);
    }
    Ok(Expr::mul([
        d,
        Expr::pow_rational(base.clone(), &exponent - BigRational::one())?,
        Expr::from_normalized_rational(exponent),
    ]))
}

fn replace_all(values: &[Expr], variable: &Expr, value: &Expr) -> Result<Vec<Expr>, SectorError> {
    let substitutions = HashMap::from([(variable.clone(), value.clone())]);
    values
        .iter()
        .map(|e| Ok(substitute(e, &substitutions)?))
        .collect()
}

fn exp_linear(logarithm: Expr, degree: usize) -> Result<Vec<Expr>, SectorError> {
    if logarithm.is_zero() || degree == 0 {
        return Ok(vec![Expr::integer(1)]);
    }
    let width = degree.checked_add(1).ok_or(SectorError::Overflow)?;
    let mut coefficients = vec![Expr::integer(0); width];
    coefficients[1] = logarithm;
    Ok(TruncatedPowerSeries::new(coefficients)
        .exp(&FormalExprField)
        .map_err(series_error)?
        .into_coefficients())
}

fn divided_factorial(value: Expr, n: usize) -> Result<Expr, SectorError> {
    Ok(Expr::mul([value, Expr::rational(1, factorial(n)?)?]))
}

fn factorial(n: usize) -> Result<BigInt, SectorError> {
    // A factorial of 2^29 already needs more than a GiB of limbs.
    if n >= 1 << 29 {
        return Err(SectorError::ResourceLimit("factorial storage"));
    }
    let mut result = BigInt::one();
    for i in 2..=n {
        symrs_core::check_cancelled()?;
        result *= i;
    }
    Ok(result)
}

fn half(value: i64) -> BigRational {
    BigRational::new(value.into(), 2.into())
}

fn log(value: Expr) -> Expr {
    if value == Expr::integer(1) {
        Expr::integer(0)
    } else {
        Expr::apply("Log", [value])
    }
}

fn scale(value: Expr, factor: i64) -> Expr {
    Expr::mul([Expr::integer(factor), value])
}
