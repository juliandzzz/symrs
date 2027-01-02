//! Clear each row once over Q[x,eps], then translate the short polynomial
//! recurrence instead of convolving a dense, truncated rational matrix jet.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::Zero;
use symrs_algebra::{GaussianRational, Polynomial, RationalFunction};

use super::enclosure::{Ball, Grid};
use super::{DifferentialEquationSystem, FlowError};

#[derive(Clone, Copy)]
pub(super) enum Center<'a> {
    Ordinary(&'a Ball),
    Pole(&'a GaussianRational),
}

pub(super) struct Recurrence {
    rows: Vec<Vec<PolynomialSlice>>,
}

struct PolynomialSlice {
    column: usize,
    derivative: bool,
    epsilon: usize,
    coefficients: Vec<(usize, GaussianRational, Ball)>,
}

#[derive(Clone)]
pub(super) struct Term {
    pub(super) column: usize,
    pub(super) derivative: bool,
    pub(super) epsilon: usize,
    pub(super) lag: usize,
    pub(super) weight: Ball,
}

impl Recurrence {
    pub(super) fn compile(
        system: &DifferentialEquationSystem,
        grid: &Grid,
    ) -> Result<Self, FlowError> {
        let mut rows = Vec::with_capacity(system.dimension());
        let mut entries = system.entries_with_imaginary();
        let parameter = system.parameter();
        let regulator = system.epsilon();
        for row in 0..system.dimension() {
            symrs_core::check_cancelled()?;
            let mut parts = Vec::new();
            for (column, (real, imaginary)) in entries.by_ref().take(system.dimension()).enumerate()
            {
                for (im, part) in [(false, Some(real)), (true, imaginary)] {
                    if let Some(p) = part.filter(|p| !p.is_zero()) {
                        parts.push((column, im, p));
                    }
                }
            }
            // den(D*A_ij) is precisely the factor still missing from the row LCM.
            let mut denominator = RationalFunction::one();
            for &(_, _, entry) in &parts {
                let remaining = denominator.mul(entry)?;
                denominator = denominator.mul(&RationalFunction::from_polynomial(
                    remaining.denominator().clone(),
                ))?;
            }
            let mut slices = Vec::new();
            let mut collect = |poly: &Polynomial, column, derivative: bool, imaginary| {
                let mut by_epsilon = BTreeMap::<usize, Vec<_>>::new();
                let x = poly.variables().iter().position(|v| v == &parameter);
                let eps = poly.variables().iter().position(|v| v == &regulator);
                for (powers, value) in poly.terms() {
                    symrs_core::check_cancelled()?;
                    let degree = x.map_or(0, |i| powers[i] as usize);
                    let epsilon = eps.map_or(0, |i| powers[i] as usize);
                    by_epsilon
                        .entry(epsilon)
                        .or_default()
                        .push((degree, value.clone()));
                }
                for (epsilon, mut coefficients) in by_epsilon {
                    coefficients.sort_unstable_by_key(|(degree, _)| std::cmp::Reverse(*degree));
                    slices.push(PolynomialSlice {
                        column,
                        derivative,
                        epsilon,
                        coefficients: coefficients
                            .into_iter()
                            .map(|(degree, value)| {
                                let rounded = grid.coefficient(&value, imaginary);
                                let exact = if imaginary {
                                    GaussianRational::new(num_rational::BigRational::zero(), value)
                                } else {
                                    GaussianRational::from_rational(value)
                                }
                                .expect("polynomial coefficients are rational");
                                (degree, exact, rounded)
                            })
                            .collect(),
                    });
                }
                Ok::<_, FlowError>(())
            };
            collect(denominator.numerator(), row, true, false)?;
            for (column, im, entry) in parts {
                collect(&denominator.mul(entry)?.to_polynomial()?, column, false, im)?;
            }
            rows.push(slices);
        }
        Ok(Self { rows })
    }

    // Exact R(0) for resolving ambiguous pivots of n - ad(R). The translated
    // frame has already established that every pole is fixed and simple.
    pub(super) fn exact_residue(
        &self,
        grid: &Grid,
        center: &GaussianRational,
    ) -> Result<Vec<GaussianRational>, FlowError> {
        let size = self.rows.len();
        let mut result = vec![GaussianRational::zero(); size * size];
        for (i, slices) in self.rows.iter().enumerate() {
            let mut parts = slices.iter().filter(|s| s.epsilon == 0);
            let denominator = parts.next().expect("row denominator");
            let (d, _) = denominator.shift_exact(grid, center, &Ball::default(), 1)?;
            if !d[0].is_zero() {
                continue;
            }
            for part in parts {
                let (value, _) = part.shift_exact(grid, center, &Ball::default(), 0)?;
                let entry = &mut result[i * size + part.column];
                *entry = entry.clone() + value[0].try_div(&d[1])?;
            }
        }
        Ok(result)
    }

    /// For z=(x-center)/step write D_i(z)Y_i' = sum_j N_ij(z)Y_j,
    /// D_i(0,0)=1. Move all other terms of D_i to the right.
    /// A frame instead uses z Y′: cancel one exact factor z in each singular
    /// row. Ordinary rows in a mixed system retain their usual lag of one.
    pub(super) fn translate(
        &self,
        grid: &Grid,
        center: Center<'_>,
        step: &Ball,
        order: usize,
        powers: usize,
    ) -> Result<Vec<Vec<Term>>, FlowError> {
        let frame = matches!(center, Center::Pole(_));
        let mut found_pole = false;
        let mut rows = Vec::with_capacity(self.rows.len());
        let mut pivots = Vec::with_capacity(self.rows.len());
        for slices in &self.rows {
            let mut cancel = false;
            let mut pivot = None;
            let mut terms = Vec::new();
            for slice in slices {
                let derivative = slice.derivative;
                let check_pole = frame && derivative;
                // Certify a fixed pole even in regulator orders outside the jet.
                let window = if slice.epsilon < powers {
                    order + usize::from(check_pole)
                } else if check_pole && cancel {
                    0
                } else {
                    continue;
                };
                let mut coefficients = match center {
                    Center::Ordinary(at) => slice.translate(grid, at, step, window)?,
                    Center::Pole(at) => slice.shift(grid, at, step, window)?,
                };
                if check_pole {
                    if slice.epsilon == 0 {
                        cancel = coefficients[0].is_zero();
                        found_pole |= cancel;
                    } else if cancel && !coefficients[0].is_zero() {
                        return Err(FlowError::InvalidInput(
                            "Frobenius frame requires a regulator-independent pole".into(),
                        ));
                    }
                }
                if slice.epsilon >= powers {
                    continue;
                }
                let shift = usize::from(cancel && derivative);
                for (degree, coefficient) in coefficients.iter_mut().skip(shift).enumerate() {
                    if derivative && slice.epsilon == 0 && degree == 0 {
                        if cancel && coefficient.is_zero() {
                            return Err(FlowError::InvalidInput(
                                "Frobenius frame requires a simple pole".into(),
                            ));
                        }
                        pivot = Some(std::mem::take(coefficient));
                        continue;
                    }
                    if coefficient.is_zero() {
                        continue;
                    }
                    if derivative {
                        coefficient.negate();
                    } else {
                        *coefficient = grid.product(step, coefficient);
                    }
                    terms.push(Term {
                        column: slice.column,
                        derivative,
                        epsilon: slice.epsilon,
                        lag: degree + usize::from(!derivative && !cancel),
                        weight: std::mem::take(coefficient),
                    });
                }
            }
            rows.push(terms);
            pivots.push(pivot.expect("row denominator has a regulator-independent coefficient"));
        }
        // Reject non-poles before dividing by small but nonzero denominators.
        if frame && !found_pole {
            return Err(FlowError::InvalidInput(
                "Frobenius origin must be an exact pole".into(),
            ));
        }
        for (row, pivot) in rows.iter_mut().zip(pivots) {
            symrs_core::check_cancelled()?;
            for term in row {
                term.weight = grid.normalize(&term.weight, &pivot)?;
            }
        }
        Ok(rows)
    }
}

impl PolynomialSlice {
    // Horner-shift P(c+z) over Q(i), *then* enclose the coefficients of
    // P(c+step*t). In particular the constant term vanishes iff P(c)=0.
    fn shift(
        &self,
        grid: &Grid,
        center: &GaussianRational,
        step: &Ball,
        order: usize,
    ) -> Result<Vec<Ball>, FlowError> {
        if center.is_zero() {
            return self.translate(grid, &Ball::default(), step, order);
        }
        let (shifted, omitted) = self.shift_exact(grid, center, step, order)?;
        let mut factor = grid.identity();
        let mut output = Vec::with_capacity(shifted.len());
        for value in shifted {
            output.push(grid.product(&factor, &grid.gaussian(&value)));
            factor = grid.product(&factor, step);
        }
        if !omitted.is_zero() {
            let mut tail = Ball::default();
            tail.widen(&grid.product_up(&omitted, &factor.norm()));
            output.push(tail);
        }
        Ok(output)
    }

    fn shift_exact(
        &self,
        grid: &Grid,
        center: &GaussianRational,
        step: &Ball,
        order: usize,
    ) -> Result<(Vec<GaussianRational>, BigInt), FlowError> {
        let degree = self.coefficients[0].0;
        let mut terms = self.coefficients.iter().peekable();
        let mut shifted = vec![GaussianRational::zero(); degree.min(order) + 1];
        let size = grid.gaussian(center).norm() + step.norm();
        let mut omitted = BigInt::zero();
        for power in (0..=degree).rev() {
            symrs_core::check_cancelled()?;
            // Bound the discarded quotient after factoring out z^(order+1).
            if degree - power > order {
                omitted = grid.product_up(&omitted, &size) + grid.gaussian(&shifted[order]).norm();
            }
            for i in (1..=order.min(degree - power)).rev() {
                shifted[i] = center.clone() * shifted[i].clone() + shifted[i - 1].clone();
            }
            shifted[0] = center.clone() * shifted[0].clone();
            if let Some((_, value, _)) = terms.next_if(|(d, _, _)| *d == power) {
                shifted[0] = shifted[0].clone() + value.clone();
            }
        }
        Ok((shifted, omitted))
    }

    fn translate(
        &self,
        grid: &Grid,
        center: &Ball,
        step: &Ball,
        order: usize,
    ) -> Result<Vec<Ball>, FlowError> {
        let mut it = self.coefficients.iter().peekable();
        let degree = self.coefficients[0].0;
        let mut values = vec![Ball::default(); degree.min(order) + 1];
        let mut omitted = BigInt::zero();
        let size = center.norm() + step.norm();
        for power in (0..=degree).rev() {
            symrs_core::check_cancelled()?;
            if degree - power > order {
                omitted = grid.product_up(&omitted, &size)
                    + grid.product_up(&values[order].norm(), &step.norm());
            }
            for i in (0..=order.min(degree - power)).rev() {
                let mut value = Ball::default();
                value.add_product(center, &values[i]);
                if i > 0 {
                    value.add_product(step, &values[i - 1]);
                }
                values[i] = grid.finish_product(value);
            }
            if let Some((_, _, coefficient)) = it.next_if(|(p, _, _)| *p == power) {
                values[0].add(coefficient);
            }
        }
        // All powers above the window act only on the tail. One extra pure
        // radius records their total norm without a degree-sized allocation.
        if !omitted.is_zero() {
            let mut tail = Ball::default();
            tail.widen(&omitted);
            values.push(tail);
        }
        Ok(values)
    }
}
