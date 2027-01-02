//! Binary64 predictor/corrector. A failed factorization rejects the step;
//! only the interval evaluator can certify an approximate endpoint.

use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_algebra::ball::ComplexBall;
use symrs_algebra::linear::{
    DenseMatrix, MatrixViewMut,
    numeric::{Complex64, Lu, NumericDecompositionError},
};
use symrs_core::Cancelled;

use super::evaluate::{Evaluator, Scalar};

impl Evaluator<Complex64> {
    pub(super) fn propose(
        &self,
        x: &[Complex64],
        start: f64,
        end: f64,
        max_iterations: usize,
    ) -> Result<Option<Vec<Complex64>>, Cancelled> {
        let Some(mut work) = workspace(x.len()) else {
            return Ok(None);
        };
        let Ok(mut tangent) = self.parameter_derivative(&start.into(), x);
        let predictor = self
            .linearize(start, x, &mut work)
            .and_then(|lu| lu.solve_in_place(&mut tangent));
        if attempt(predictor)?.is_none() {
            return Ok(None);
        }
        let mut y: Vec<_> = x
            .iter()
            .zip(tangent)
            .map(|(&z, v)| z - v * (end - start))
            .collect();
        // Control the relative predictor error and reject noncontracting
        // Newton iterates instead of waiting for a roundoff-level fixed point.
        let mut previous = 0.125;
        for _ in 0..max_iterations {
            symrs_core::check_cancelled()?;
            let Ok(mut correction) = self.values(&end.into(), &y);
            let step = self
                .linearize(end, &y, &mut work)
                .and_then(|lu| lu.solve_in_place(&mut correction));
            if attempt(step)?.is_none() {
                return Ok(None);
            }
            let mut norm = 0.0_f64;
            for (z, delta) in y.iter_mut().zip(correction) {
                *z = *z - delta;
                if !z.is_finite() {
                    return Ok(None);
                }
                norm = norm.max(delta.max_component() / (1.0 + z.max_component()));
            }
            // After a quadratic step a correction of sqrt(eps) typically
            // leaves O(eps) error. Only interval inclusion decides success.
            if norm <= f64::EPSILON.sqrt() {
                return Ok(Some(y));
            }
            if norm >= previous {
                return Ok(None);
            }
            previous = norm;
        }
        Ok(None)
    }

    pub(super) fn preconditioner(
        &self,
        t: f64,
        x: &[Complex64],
    ) -> Result<Option<Vec<Vec<BigRational>>>, Cancelled> {
        let n = x.len();
        let Some(mut work) = workspace(n) else {
            return Ok(None);
        };
        let Some(inverse) = attempt(self.linearize(t, x, &mut work).and_then(|lu| lu.inverse()))?
        else {
            return Ok(None);
        };
        let Some(width) = n.checked_mul(2) else {
            return Ok(None);
        };
        let mut real_matrix = vec![vec![BigRational::default(); width]; width];
        for i in 0..n {
            symrs_core::check_cancelled()?;
            for j in 0..n {
                let Some((re, im)) = dyadics(inverse[(i, j)]) else {
                    return Ok(None);
                };
                real_matrix[2 * i + 1][2 * j + 1] = re.clone();
                real_matrix[2 * i][2 * j] = re;
                real_matrix[2 * i][2 * j + 1] = -&im;
                real_matrix[2 * i + 1][2 * j] = im;
            }
        }
        Ok(Some(real_matrix))
    }

    fn linearize<'a>(
        &self,
        t: f64,
        x: &[Complex64],
        work: &'a mut DenseMatrix<Complex64>,
    ) -> Result<Lu<MatrixViewMut<'a, Complex64>>, NumericDecompositionError> {
        let mut view = work.view_mut();
        let Ok(()) =
            self.jacobian_into(&t.into(), x, view.as_mut_slice().chunks_exact_mut(x.len()));
        Lu::factor(view)
    }
}

fn workspace(n: usize) -> Option<DenseMatrix<Complex64>> {
    DenseMatrix::from_fn(n, n, |_, _| Complex64::default()).ok()
}

fn attempt<T>(result: Result<T, NumericDecompositionError>) -> Result<Option<T>, Cancelled> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(NumericDecompositionError::Cancelled(e)) => Err(e),
        Err(_) => Ok(None),
    }
}

pub(super) fn rational(value: &BigRational) -> Option<f64> {
    value.to_f64().filter(|v| v.is_finite())
}
pub(super) fn midpoint(ball: &ComplexBall) -> Option<Complex64> {
    let (r, i) = ball.midpoint();
    Some(Complex64::new(rational(r)?, rational(i)?))
}

pub(super) fn dyadics(value: Complex64) -> Option<(BigRational, BigRational)> {
    let (re, im) = value.parts();
    Some((BigRational::from_float(re)?, BigRational::from_float(im)?))
}

impl Scalar for Complex64 {
    type Error = std::convert::Infallible;
    fn zero_like(&self) -> Self {
        Self::default()
    }
    fn one_like(&self) -> Self {
        1.0.into()
    }
    fn add(&self, rhs: &Self) -> Self {
        *self + *rhs
    }
    fn sub(&self, rhs: &Self) -> Self {
        *self - *rhs
    }
    fn mul(&self, rhs: &Self) -> Self {
        *self * *rhs
    }
    fn scale(&self, factor: u32) -> Self {
        *self * f64::from(factor)
    }
    fn pow(&self, mut power: u32) -> Result<Self, Self::Error> {
        let mut base = *self;
        let mut value = Self::from(1.0);
        while power != 0 {
            if power % 2 == 1 {
                value = value.mul(&base);
            }
            power /= 2;
            if power != 0 {
                base = base.mul(&base);
            }
        }
        Ok(value)
    }
}
