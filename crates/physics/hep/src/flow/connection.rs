use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_algebra::{Polynomial, RationalFunction};
use symrs_core::Symbol;

use super::{Complex64, DifferentialEquationSystem, FlowError};

/// Coefficient matrices of either `h M(c + ht)` or `t h M(c + ht)`,
/// expanded by Taylor degree and then regulator degree.
pub(super) type ConnectionJet<T = Complex64> = Vec<Vec<Vec<T>>>;

pub(super) trait JetArithmetic {
    type Value: Clone;

    fn zero(&self) -> Self::Value;
    fn coefficient(&self, value: &BigRational, imaginary: bool) -> Result<Self::Value, FlowError>;
    fn is_zero(&self, value: &Self::Value) -> bool;
    fn add(&self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, FlowError>;
    fn sub(&self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, FlowError>;
    fn mul(&self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, FlowError>;
    fn div(&self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, FlowError>;
    fn cancels(
        &self,
        terms: &[(u32, Self::Value)],
        center: &Self::Value,
        value: &Self::Value,
    ) -> Result<bool, FlowError>;
}

pub(super) struct Binary64;

pub(super) struct Connection<N: JetArithmetic = Binary64> {
    arithmetic: N,
    entries: Vec<Vec<Entry<N::Value>>>,
}

struct Entry<T> {
    numerator: Bivariate<T>,
    denominator: Bivariate<T>,
}

struct Bivariate<T> {
    epsilon_offset: u32,
    slices: BTreeMap<usize, Vec<(u32, T)>>,
}

impl<T> Bivariate<T> {
    fn degree(&self, epsilon_count: usize) -> usize {
        self.slices
            .range(..epsilon_count)
            .filter_map(|(_, terms)| terms.first())
            .map(|(power, _)| *power as usize)
            .max()
            .unwrap_or(0)
    }
}

struct Translation<T> {
    center: T,
    step: T,
    order: usize,
    epsilon_count: usize,
    frobenius: bool,
}

impl Connection<Binary64> {
    pub(super) fn new(system: &DifferentialEquationSystem) -> Result<Self, FlowError> {
        Self::compile(system, Binary64)
    }
}

impl<N: JetArithmetic> Connection<N> {
    pub(super) fn compile(
        system: &DifferentialEquationSystem,
        arithmetic: N,
    ) -> Result<Self, FlowError> {
        system.require_specialized()?;
        let parameter = system.parameter();
        let epsilon = system.epsilon();
        let mut entries = Vec::new();
        for (real, imaginary) in system.entries_with_imaginary() {
            symrs_core::check_cancelled()?;
            let mut parts = Vec::new();
            for (entry, imaginary) in [(Some(real), false), (imaginary, true)] {
                if let Some(entry) = entry.filter(|entry| !entry.is_zero()) {
                    parts.push(compile_entry(
                        &arithmetic,
                        entry,
                        &parameter,
                        &epsilon,
                        imaginary,
                    )?);
                }
            }
            entries.push(parts);
        }
        Ok(Self {
            arithmetic,
            entries,
        })
    }

    /// A width for the spatial recurrence after clearing the denominators.
    /// Probe at least this many omitted degrees to detect lacunary terms.
    pub(super) fn probe_order(
        &self,
        order: usize,
        epsilon_count: usize,
        minimum: usize,
    ) -> Result<usize, FlowError> {
        let mut numerator = 0;
        let mut denominator = 0_usize;
        for entry in self.entries.iter().flatten() {
            let offset =
                (entry.numerator.epsilon_offset - entry.denominator.epsilon_offset) as usize;
            let count = epsilon_count.saturating_sub(offset);
            numerator = numerator.max(entry.numerator.degree(count));
            denominator = denominator.saturating_add(entry.denominator.degree(count));
        }
        let lag = numerator.saturating_add(denominator).saturating_add(2);
        order
            .checked_add(lag.max(minimum))
            .ok_or_else(|| FlowError::InvalidInput("Taylor probe order overflow".into()))
    }

    pub(super) fn jet(
        &self,
        center: N::Value,
        step: N::Value,
        order: usize,
        epsilon_count: usize,
        frobenius: bool,
    ) -> Result<ConnectionJet<N::Value>, FlowError> {
        symrs_core::check_cancelled()?;
        if !crate::fits_dense_buffer::<N::Value>(&[
            order.saturating_add(2),
            epsilon_count,
            self.entries.len(),
        ]) {
            return Err(FlowError::InvalidInput(
                "connection jet exceeds dense coefficient storage".into(),
            ));
        }
        let arithmetic = &self.arithmetic;
        let translation = Translation {
            center,
            step,
            order,
            epsilon_count,
            frobenius,
        };
        let mut jet =
            vec![vec![vec![arithmetic.zero(); self.entries.len()]; epsilon_count]; order + 1];
        for (index, parts) in self.entries.iter().enumerate() {
            for part in parts {
                let quotient = expand_entry(arithmetic, part, &translation)?;
                for (epsilon, slice) in quotient.iter().enumerate() {
                    for (degree, value) in slice.iter().enumerate() {
                        let target = &mut jet[degree][epsilon][index];
                        *target = arithmetic.add(target, value)?;
                    }
                }
            }
        }
        Ok(jet)
    }
}

impl JetArithmetic for Binary64 {
    type Value = Complex64;

    fn zero(&self) -> Complex64 {
        Complex64::ZERO
    }

    fn coefficient(&self, value: &BigRational, imaginary: bool) -> Result<Complex64, FlowError> {
        let value = value
            .to_f64()
            .filter(|v| v.is_finite() && *v != 0.0)
            .ok_or_else(|| {
                FlowError::Numerical("rational coefficient is outside the f64 range".into())
            })?;
        Ok(if imaginary {
            Complex64::new(0.0, value)
        } else {
            value.into()
        })
    }

    fn is_zero(&self, value: &Complex64) -> bool {
        *value == Complex64::ZERO
    }
    fn add(&self, a: &Complex64, b: &Complex64) -> Result<Complex64, FlowError> {
        Ok(*a + *b)
    }
    fn sub(&self, a: &Complex64, b: &Complex64) -> Result<Complex64, FlowError> {
        Ok(*a - *b)
    }
    fn mul(&self, a: &Complex64, b: &Complex64) -> Result<Complex64, FlowError> {
        Ok(*a * *b)
    }
    fn div(&self, a: &Complex64, b: &Complex64) -> Result<Complex64, FlowError> {
        let quotient = *a / *b;
        if !quotient.is_finite() {
            return Err(FlowError::Numerical(
                "non-finite local connection coefficient".into(),
            ));
        }
        Ok(quotient)
    }

    fn cancels(
        &self,
        terms: &[(u32, Complex64)],
        center: &Complex64,
        value: &Complex64,
    ) -> Result<bool, FlowError> {
        let radius = center.norm();
        let scale: f64 = terms
            .iter()
            .map(|(power, coefficient)| coefficient.norm() * radius.powf(f64::from(*power)))
            .sum();
        Ok(scale.is_finite() && value.norm() <= 64.0 * f64::EPSILON * scale)
    }
}

fn compile_entry<N: JetArithmetic>(
    arithmetic: &N,
    entry: &RationalFunction,
    parameter: &Symbol,
    epsilon: &Symbol,
    imaginary: bool,
) -> Result<Entry<N::Value>, FlowError> {
    let numerator =
        compile_polynomial(arithmetic, entry.numerator(), parameter, epsilon, imaginary)?;
    let denominator =
        compile_polynomial(arithmetic, entry.denominator(), parameter, epsilon, false)?;
    if numerator.epsilon_offset < denominator.epsilon_offset {
        return Err(FlowError::InvalidInput(
            "connection has negative regulator powers; change to a regulator-regular basis".into(),
        ));
    }
    Ok(Entry {
        numerator,
        denominator,
    })
}

fn compile_polynomial<N: JetArithmetic>(
    arithmetic: &N,
    polynomial: &Polynomial,
    parameter: &Symbol,
    epsilon: &Symbol,
    imaginary: bool,
) -> Result<Bivariate<N::Value>, FlowError> {
    let variables = polynomial.variables();
    let rho_index = variables.iter().position(|v| v == parameter);
    let eps_index = variables.iter().position(|v| v == epsilon);
    let power = |monomial: &[u32], index: Option<usize>| index.map_or(0, |i| monomial[i]);
    let epsilon_offset = polynomial
        .terms()
        .map(|(m, _)| power(m, eps_index))
        .min()
        .unwrap_or(0);
    let mut slices = BTreeMap::<usize, Vec<_>>::new();
    for (monomial, coefficient) in polynomial.terms() {
        symrs_core::check_cancelled()?;
        let exponent = (power(monomial, eps_index) - epsilon_offset) as usize;
        let rho_power = power(monomial, rho_index);
        slices
            .entry(exponent)
            .or_default()
            .push((rho_power, arithmetic.coefficient(coefficient, imaginary)?));
    }
    for terms in slices.values_mut() {
        terms.sort_unstable_by_key(|(power, _)| std::cmp::Reverse(*power));
    }
    Ok(Bivariate {
        epsilon_offset,
        slices,
    })
}

fn expand_entry<N: JetArithmetic>(
    arithmetic: &N,
    entry: &Entry<N::Value>,
    translation: &Translation<N::Value>,
) -> Result<Vec<Vec<N::Value>>, FlowError> {
    let Translation {
        center,
        step,
        order,
        epsilon_count,
        frobenius,
    } = translation;
    let offset = (entry.numerator.epsilon_offset - entry.denominator.epsilon_offset) as usize;
    if offset >= *epsilon_count {
        return Ok(Vec::new());
    }
    let shift = usize::from(*frobenius);
    let slices =
        |polynomial: &Bivariate<N::Value>| -> Result<BTreeMap<usize, Vec<N::Value>>, FlowError> {
            polynomial
                .slices
                .range(..epsilon_count - offset)
                .map(|(&power, terms)| {
                    Ok((
                        power,
                        translate(arithmetic, terms, order + shift, center, step)?,
                    ))
                })
                .collect()
        };
    let num = slices(&entry.numerator)?;
    let den = slices(&entry.denominator)?;
    let valuation = if arithmetic.is_zero(&den[&0][0])
        || (*frobenius && arithmetic.cancels(&entry.denominator.slices[&0], center, &den[&0][0])?)
    {
        if !frobenius || arithmetic.is_zero(&den[&0][1]) {
            return Err(FlowError::Numerical(
                "connection is not regular at this Taylor center or has a higher-order pole".into(),
            ));
        }
        for (power, translated) in &den {
            if !arithmetic.cancels(&entry.denominator.slices[power], center, &translated[0])? {
                return Err(FlowError::Numerical(
                    "a regulator-dependent pole does not admit this Frobenius expansion".into(),
                ));
            }
        }
        1
    } else {
        0
    };
    let leading = &den[&0][valuation];
    let mut quotient = vec![vec![arithmetic.zero(); order + 1]; *epsilon_count];
    for epsilon in offset..*epsilon_count {
        for degree in 0..=*order {
            symrs_core::check_cancelled()?;
            let mut rhs = if degree + valuation >= shift {
                match num.get(&(epsilon - offset)) {
                    Some(slice) => arithmetic.mul(&slice[degree + valuation - shift], step)?,
                    None => arithmetic.zero(),
                }
            } else {
                arithmetic.zero()
            };
            for (&regulator, polynomial) in den.range(..=epsilon - offset) {
                for (delta, value) in polynomial
                    .iter()
                    .skip(valuation)
                    .enumerate()
                    .take(degree + 1)
                {
                    if (regulator != 0 || delta != 0) && !arithmetic.is_zero(value) {
                        let product = arithmetic
                            .mul(value, &quotient[epsilon - regulator][degree - delta])?;
                        rhs = arithmetic.sub(&rhs, &product)?;
                    }
                }
            }
            quotient[epsilon][degree] = arithmetic.div(&rhs, leading)?;
        }
    }
    Ok(quotient)
}

fn translate<N: JetArithmetic>(
    arithmetic: &N,
    terms: &[(u32, N::Value)],
    order: usize,
    center: &N::Value,
    step: &N::Value,
) -> Result<Vec<N::Value>, FlowError> {
    let mut coefficients = vec![arithmetic.zero(); order + 1];
    // Sparse descending Horner evaluation never allocates a degree-sized buffer.
    let mut terms = terms.iter().peekable();
    let Some(&(last, _)) = terms.peek() else {
        return Ok(coefficients);
    };
    for power in (0..=*last).rev() {
        symrs_core::check_cancelled()?;
        let degree = (*last - power) as usize;
        for i in (1..=order.min(degree)).rev() {
            let a = arithmetic.mul(&coefficients[i], center)?;
            let b = arithmetic.mul(&coefficients[i - 1], step)?;
            coefficients[i] = arithmetic.add(&a, &b)?;
        }
        coefficients[0] = arithmetic.mul(&coefficients[0], center)?;
        if let Some((_, coefficient)) = terms.next_if(|(p, _)| *p == power) {
            coefficients[0] = arithmetic.add(&coefficients[0], coefficient)?;
        }
    }
    Ok(coefficients)
}
