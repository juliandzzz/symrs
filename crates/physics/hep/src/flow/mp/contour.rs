use symrs_algebra::high_precision::{HighPrecisionComplex as Complex, HighPrecisionReal as Real};

use crate::flow::poles::{pole_denominators, roots_of_square_free};
use crate::flow::{DifferentialEquationSystem, FlowError, ThresholdPrescription};

use super::arithmetic::{Arithmetic, divide, max_real, min_real, multiply, norm, scale};

pub(super) struct Contour {
    poles: Vec<Complex>,
    tolerance: Real,
    safety: Real,
    prescription: ThresholdPrescription,
}

impl Contour {
    pub(super) fn new(
        system: &DifferentialEquationSystem,
        arithmetic: Arithmetic,
        safety: f64,
        prescription: ThresholdPrescription,
    ) -> Result<Self, FlowError> {
        let mut contour = Self {
            poles: Vec::new(),
            tolerance: arithmetic.tolerance(8)?,
            safety: Real::from_f64(safety, arithmetic.working())?,
            prescription,
        };
        for polynomial in pole_denominators(system)? {
            let coefficients = (0..=polynomial.degree().expect("nonconstant denominator"))
                .rev()
                .map(|power| {
                    Real::from_rational(&polynomial.coefficient(power), arithmetic.working())
                })
                .collect::<Result<Vec<_>, _>>()?;
            for seed in roots_of_square_free(&polynomial)? {
                let root = polish(arithmetic, &coefficients, arithmetic.binary64(seed)?)?;
                if !contour.at_pole(&root)? {
                    contour.poles.push(root);
                }
            }
        }
        Ok(contour)
    }

    pub(super) fn rounded_poles(&self, arithmetic: Arithmetic) -> Result<Vec<Complex>, FlowError> {
        self.poles
            .iter()
            .map(|pole| arithmetic.output(pole))
            .collect()
    }

    pub(super) fn at_pole(&self, point: &Complex) -> Result<bool, FlowError> {
        for pole in &self.poles {
            if self.same_point(point, pole)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(super) fn limit_step(
        &self,
        from: &Complex,
        to: &Complex,
        omit_start: bool,
    ) -> Result<Complex, FlowError> {
        let Some(radius) = self.nearest_pole(from, omit_start)? else {
            return Ok(to.clone());
        };
        let limit = radius.checked_mul(&self.safety)?;
        let step = to.checked_sub(from)?;
        let distance = norm(&step)?;
        if distance.compare(&limit)?.is_le() {
            return Ok(to.clone());
        }
        let target = from.checked_add(&scale(&step, &limit.checked_div(&distance)?)?)?;
        if target == *from {
            return Err(FlowError::Numerical(
                "multiprecision path step underflow".into(),
            ));
        }
        Ok(target)
    }

    pub(super) fn waypoints(
        &self,
        from: &Complex,
        to: &Complex,
        omit_start: bool,
    ) -> Result<Vec<Complex>, FlowError> {
        let mut waypoints = if self.prescription == ThresholdPrescription::Upper
            && from.imaginary().is_zero()
            && to.imaginary().is_zero()
        {
            self.upper_detours(from.real(), to.real())?
        } else {
            Vec::new()
        };
        waypoints.push(to.clone());
        for (index, (start, end)) in std::iter::once(from)
            .chain(&waypoints)
            .zip(&waypoints)
            .enumerate()
        {
            self.check_segment(start, end, omit_start && index == 0)?;
        }
        Ok(waypoints)
    }

    fn same_point(&self, a: &Complex, b: &Complex) -> Result<bool, FlowError> {
        let magnitude = max_real(Real::one(a.precision()), norm(b)?)?;
        Ok(norm(&a.checked_sub(b)?)?
            .compare(&self.tolerance.checked_mul(&magnitude)?)?
            .is_le())
    }

    fn nearest_pole(&self, point: &Complex, omit_start: bool) -> Result<Option<Real>, FlowError> {
        let mut nearest = None;
        for pole in &self.poles {
            if omit_start && self.same_point(point, pole)? {
                continue;
            }
            let distance = norm(&point.checked_sub(pole)?)?;
            nearest = Some(match nearest {
                Some(current) => min_real(current, distance)?,
                None => distance,
            });
        }
        Ok(nearest)
    }

    fn upper_detours(&self, start: &Real, end: &Real) -> Result<Vec<Complex>, FlowError> {
        let forward = start.compare(end)?.is_lt();
        let (low, high) = if forward { (start, end) } else { (end, start) };
        let mut crossed = Vec::new();
        for pole in &self.poles {
            let real = pole.real();
            if pole.imaginary().is_zero()
                && real.compare(low)?.is_gt()
                && real.compare(high)?.is_lt()
            {
                crossed.push(real);
            }
        }
        crossed.sort_by_cached_key(|real| real.to_rational());
        if !forward {
            crossed.reverse();
        }
        let mut path = Vec::with_capacity(crossed.len() * 3);
        let fraction = Real::from_rational(
            &num_rational::BigRational::new(1.into(), 4.into()),
            start.precision(),
        )?;
        for (index, &pole) in crossed.iter().enumerate() {
            let previous = index.checked_sub(1).map_or(start, |i| crossed[i]);
            let next = crossed.get(index + 1).copied().unwrap_or(end);
            let adjacent = min_real(
                pole.checked_sub(previous)?.abs(),
                pole.checked_sub(next)?.abs(),
            )?;
            let radius = self
                .nearest_pole(&Complex::from_real(pole.clone()), true)?
                .map_or_else(
                    || Ok(adjacent.clone()),
                    |other| min_real(adjacent.clone(), other),
                )?
                .checked_mul(&fraction)?;
            let signed = if forward {
                radius.clone()
            } else {
                radius.negated()
            };
            path.push(Complex::from_real(pole.checked_sub(&signed)?));
            path.push(Complex::new(pole.clone(), radius)?);
            path.push(Complex::from_real(pole.checked_add(&signed)?));
        }
        Ok(path)
    }

    fn check_segment(
        &self,
        start: &Complex,
        end: &Complex,
        omit_start: bool,
    ) -> Result<(), FlowError> {
        if start == end {
            return Ok(());
        }
        let step = end.checked_sub(start)?;
        let one = Real::one(start.precision());
        for pole in &self.poles {
            if omit_start && self.same_point(start, pole)? {
                continue;
            }
            let time = divide(&pole.checked_sub(start)?, &step)?;
            if !time.real().is_negative()
                && time.real().compare(&one)?.is_le()
                && time.imaginary().abs().compare(&self.tolerance)?.is_le()
            {
                return Err(FlowError::Numerical("multiprecision path intersects a pole; choose another path or a threshold prescription".into()));
            }
        }
        Ok(())
    }
}

fn polish(
    arithmetic: Arithmetic,
    coefficients: &[Real],
    mut root: Complex,
) -> Result<Complex, FlowError> {
    let tolerance = arithmetic.working_tolerance(12)?;
    for _ in 0..64 {
        let mut value = Complex::from_real(coefficients[0].clone());
        let mut derivative = Complex::zero(root.precision());
        for coefficient in &coefficients[1..] {
            derivative = multiply(&derivative, &root)?.checked_add(&value)?;
            value =
                multiply(&value, &root)?.checked_add(&Complex::from_real(coefficient.clone()))?;
        }
        if value.is_zero() {
            return Ok(root);
        }
        let correction = divide(&value, &derivative)?;
        root = root.checked_sub(&correction)?;
        let scale = max_real(Real::one(root.precision()), norm(&root)?)?;
        if norm(&correction)?
            .compare(&tolerance.checked_mul(&scale)?)?
            .is_le()
        {
            return Ok(root);
        }
    }
    Err(FlowError::Numerical(
        "multiprecision pole polishing did not converge".into(),
    ))
}
