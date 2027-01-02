//! The two affine charts of the blowup of a plane curve at a rational point.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::Symbol;

use super::coordinates::{CoordinateOrder, total_degree};
use crate::curves::CurveError;
use crate::polynomial::{Monomial, Polynomial};

/// Bounds the support size in the translation to the blowup center.
#[derive(Clone, Copy, Debug)]
pub struct BlowupLimits {
    max_degree: usize,
}

impl Default for BlowupLimits {
    fn default() -> Self {
        Self { max_degree: 4_096 }
    }
}

impl BlowupLimits {
    /// Removes work budgets, subject to representation and allocation limits.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_degree: usize::MAX,
        }
    }

    /// Sets the maximum total degree of the input plane polynomial.
    #[must_use]
    pub const fn with_max_degree(mut self, max_degree: usize) -> Self {
        self.max_degree = max_degree;
        self
    }
}

/// The blowup of a plane curve at a rational center, in the two ordered charts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlaneBlowup {
    multiplicity: u32,
    charts: [BlowupChart; 2],
}

impl PlaneBlowup {
    /// Order of vanishing at the center, the exponent of the exceptional factor.
    pub fn multiplicity(&self) -> u32 {
        self.multiplicity
    }

    /// The chart in which the first input coordinate is exceptional, then the second.
    pub fn charts(&self) -> &[BlowupChart; 2] {
        &self.charts
    }
}

/// The strict transform and exceptional direction in one affine chart.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BlowupChart {
    strict_transform: Polynomial,
    exceptional_axis: usize,
}

impl BlowupChart {
    /// Chart coordinate vanishing on the exceptional divisor.
    pub fn exceptional_variable(&self) -> &Symbol {
        &self.strict_transform.variables()[self.exceptional_axis]
    }

    /// Chart coordinate along the exceptional divisor.
    pub fn direction_variable(&self) -> &Symbol {
        &self.strict_transform.variables()[1 - self.exceptional_axis]
    }

    /// Equation after removing the full exceptional monomial from the pullback.
    pub fn strict_transform(&self) -> &Polynomial {
        &self.strict_transform
    }

    /// Restriction of the strict transform to the exceptional divisor, as a
    /// polynomial in the chart direction coordinate.
    pub fn exceptional_section(&self) -> Polynomial {
        let terms = self
            .strict_transform
            .terms()
            .filter(|(powers, _)| powers[self.exceptional_axis] == 0)
            .map(|(powers, coefficient)| {
                (
                    Monomial(Box::new([powers[1 - self.exceptional_axis]])),
                    coefficient.clone(),
                )
            })
            .collect();
        Polynomial {
            variables: vec![self.direction_variable().clone()],
            terms,
        }
    }
}

/// Blows up the affine plane at `center = [a,b]` and transforms `polynomial`.
///
/// For input coordinates `[x,y]`, the returned charts reuse the symbols for
/// their chart variables. Their maps to the original plane are
/// `(x,y) ↦ (a+x,b+xy)` and `(x,y) ↦ (a+xy,b+y)`, respectively.
///
/// # Errors
///
/// Rejects the zero polynomial, repeated or undeclared coordinates, and input
/// exceeding the configured degree limit.
pub fn blowup_charts(
    polynomial: &Polynomial,
    variables: &[Symbol; 2],
    center: &[BigRational; 2],
) -> Result<PlaneBlowup, CurveError> {
    blowup_charts_with_limits(polynomial, variables, center, BlowupLimits::default())
}

/// Computes [`blowup_charts`] with an explicit input degree limit.
///
/// # Errors
///
/// Returns the same errors as [`blowup_charts`].
pub fn blowup_charts_with_limits(
    polynomial: &Polynomial,
    variables: &[Symbol; 2],
    center: &[BigRational; 2],
    limits: BlowupLimits,
) -> Result<PlaneBlowup, CurveError> {
    symrs_core::check_cancelled()?;
    if polynomial.is_zero() {
        return Err(CurveError::InvalidInput(
            "cannot blow up the zero polynomial",
        ));
    }
    let first_axis = usize::from(variables[0] > variables[1]);
    let sorted = [
        variables[first_axis].clone(),
        variables[1 - first_axis].clone(),
    ];
    let order = CoordinateOrder::new(&sorted)?;
    let positions = order.positions(polynomial)?;
    let mut translated = embed_terms(polynomial, &positions, limits.max_degree)?;
    for (axis, shift) in [first_axis, 1 - first_axis].into_iter().zip(center) {
        if !shift.is_zero() {
            translated = translate_axis(translated, axis, shift)?;
        }
    }
    let multiplicity = translated
        .keys()
        .map(|powers| powers[0] + powers[1])
        .min()
        .expect("translation preserves nonzero polynomials");
    let charts =
        [first_axis, 1 - first_axis].map(|axis| chart(&translated, &sorted, axis, multiplicity));
    Ok(PlaneBlowup {
        multiplicity,
        charts,
    })
}

fn embed_terms(
    polynomial: &Polynomial,
    positions: &[usize],
    max_degree: usize,
) -> Result<BTreeMap<[u32; 2], BigRational>, CurveError> {
    polynomial
        .terms()
        .map(|(powers, coefficient)| {
            let degree = total_degree(powers)?;
            if degree > max_degree || u32::try_from(degree).is_err() {
                return Err(CurveError::LimitExceeded("blowup polynomial degree"));
            }
            let mut aligned = [0; 2];
            for (&index, &power) in positions.iter().zip(powers) {
                aligned[index] = power;
            }
            Ok((aligned, coefficient.clone()))
        })
        .collect()
}

fn translate_axis(
    terms: BTreeMap<[u32; 2], BigRational>,
    axis: usize,
    shift: &BigRational,
) -> Result<BTreeMap<[u32; 2], BigRational>, CurveError> {
    let mut translated = BTreeMap::<_, BigRational>::new();
    for (mut powers, coefficient) in terms {
        symrs_core::check_cancelled()?;
        let degree = powers[axis];
        *translated.entry(powers).or_default() += &coefficient;
        let mut binomial = BigRational::one();
        for power in (0..degree).rev() {
            symrs_core::check_cancelled()?;
            binomial *= shift;
            binomial *= BigRational::new((power + 1).into(), (degree - power).into());
            powers[axis] = power;
            *translated.entry(powers).or_default() += &coefficient * &binomial;
        }
    }
    translated.retain(|_, coefficient| !coefficient.is_zero());
    Ok(translated)
}

fn chart(
    translated: &BTreeMap<[u32; 2], BigRational>,
    variables: &[Symbol; 2],
    exceptional_axis: usize,
    multiplicity: u32,
) -> BlowupChart {
    let terms = translated
        .iter()
        .map(|(&powers, coefficient)| {
            let mut transform = powers;
            transform[exceptional_axis] = powers[0] + powers[1] - multiplicity;
            (Monomial(Box::new(transform)), coefficient.clone())
        })
        .collect();
    BlowupChart {
        strict_transform: Polynomial {
            variables: variables.to_vec(),
            terms,
        },
        exceptional_axis,
    }
}
