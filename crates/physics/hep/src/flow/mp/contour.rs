use symrs_algebra::high_precision::{HighPrecisionComplex as Complex, HighPrecisionReal as Real};

use crate::flow::{DifferentialEquationSystem, FlowError, ThresholdPrescription};

use super::arithmetic::{Arithmetic, divide, min_real, norm, scale};

pub(super) struct Contour {
    poles: Vec<Complex>,
    arithmetic: Arithmetic,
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
            arithmetic,
            tolerance: arithmetic.tolerance(8)?,
            safety: Real::from_f64(safety, arithmetic.working())?,
            prescription,
        };
        let work = arithmetic.working();
        for enclosure in system.certified_poles(work)? {
            symrs_core::check_cancelled()?;
            let (re, im) = enclosure.midpoint();
            let pole = Complex::new(
                Real::from_rational(re, work)?,
                Real::from_rational(im, work)?,
            )?;
            if contour.at_pole(&pole)? {
                return Err(FlowError::Numerical(
                    "distinct poles are unresolved at contour precision".into(),
                ));
            }
            contour.poles.push(pole);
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
            symrs_core::check_cancelled()?;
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
            self.upper_detours(from, to.real())?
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
        // A seed comes from the requested grid. The path safety tolerance
        // must not identify different points that are distinct on that grid.
        Ok(self.arithmetic.output(a)? == self.arithmetic.output(b)?)
    }

    fn nearest_pole(&self, point: &Complex, omit_start: bool) -> Result<Option<Real>, FlowError> {
        let mut nearest = None;
        for pole in &self.poles {
            symrs_core::check_cancelled()?;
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

    fn upper_detours(&self, from: &Complex, end: &Real) -> Result<Vec<Complex>, FlowError> {
        let start = from.real();
        let forward = start.compare(end)?.is_lt();
        let (low, high) = if forward { (start, end) } else { (end, start) };
        let mut crossed = Vec::new();
        for pole in &self.poles {
            let real = pole.real();
            if pole.imaginary().is_zero()
                && !self.same_point(from, pole)?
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
            symrs_core::check_cancelled()?;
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
            symrs_core::check_cancelled()?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::One;
    use symrs_algebra::high_precision::BinaryPrecision;
    use symrs_algebra::{RationalFunction, Symbol};

    #[test]
    fn certifies_poles_separated_below_binary64_resolution() -> Result<(), FlowError> {
        for (bits, spacing) in [(160, 60), (256, 60), (160, 156)] {
            let x = Symbol::new("x");
            let gap = BigRational::new(BigInt::one(), BigInt::one() << spacing);
            let a = RationalFunction::variable(x.clone()).sub(&RationalFunction::one())?;
            let b = a.sub(&RationalFunction::from_rational(gap.clone()))?;
            let entry = a.mul(&b)?.reciprocal()?;
            let system =
                DifferentialEquationSystem::from_matrix(x, Symbol::new("eps"), vec![vec![entry]])?;
            let expected = [BigRational::one(), BigRational::one() + gap];
            let arithmetic = Arithmetic::new(BinaryPrecision::new(bits)?)?;
            let boxes = system.certified_poles(arithmetic.working())?;
            assert_eq!(boxes.len(), 2);
            assert!(boxes[0].disjoint(&boxes[1]));
            let contour = Contour::new(&system, arithmetic, 0.5, ThresholdPrescription::Straight)?;
            let poles = contour.rounded_poles(arithmetic)?;
            assert_eq!(poles.len(), 2);
            for (i, value) in expected.iter().enumerate() {
                assert!(boxes[i].is_real() && boxes[i].real().contains(value));
                assert_eq!(&poles[i].real().to_rational(), value);
                assert!(poles[i].imaginary().is_zero());
            }
        }
        Ok(())
    }
}
