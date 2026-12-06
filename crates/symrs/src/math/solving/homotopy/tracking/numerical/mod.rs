use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_algebra::ball::ComplexBall;

use super::evaluate::{Evaluator, Scalar};

#[derive(Clone, Copy)]
pub(super) struct Approx {
    real: f64,
    imaginary: f64,
}

impl Approx {
    pub(super) const ZERO: Self = Self::real(0.0);
    pub(super) const ONE: Self = Self::real(1.0);

    pub(super) const fn real(real: f64) -> Self {
        Self {
            real,
            imaginary: 0.0,
        }
    }

    pub(super) const fn imaginary(imaginary: f64) -> Self {
        Self {
            real: 0.0,
            imaginary,
        }
    }

    pub(super) fn rational(value: &BigRational) -> Option<Self> {
        let real = value.to_f64()?;
        real.is_finite().then(|| Self::real(real))
    }

    pub(super) fn midpoint(ball: &ComplexBall) -> Option<Self> {
        let (r, i) = ball.midpoint();
        Some(Self {
            real: Self::rational(r)?.real,
            imaginary: Self::rational(i)?.real,
        })
    }

    pub(super) fn dyadics(self) -> Option<(BigRational, BigRational)> {
        Some((
            BigRational::from_float(self.real)?,
            BigRational::from_float(self.imaginary)?,
        ))
    }

    pub(super) fn size(self) -> f64 {
        self.real.abs().max(self.imaginary.abs())
    }

    pub(super) fn scaled(self, factor: f64) -> Self {
        Self {
            real: self.real * factor,
            imaginary: self.imaginary * factor,
        }
    }

    pub(super) fn finite(self) -> bool {
        self.real.is_finite() && self.imaginary.is_finite()
    }

    fn divided(self, rhs: Self) -> Self {
        let scale = rhs.size();
        let (a, b) = (self.real / scale, self.imaginary / scale);
        let (c, d) = (rhs.real / scale, rhs.imaginary / scale);
        let denominator = c.mul_add(c, d * d);
        Self {
            real: a.mul_add(c, b * d) / denominator,
            imaginary: b.mul_add(c, -a * d) / denominator,
        }
    }
}

impl Scalar for Approx {
    fn add(&self, rhs: &Self) -> Self {
        Self {
            real: self.real + rhs.real,
            imaginary: self.imaginary + rhs.imaginary,
        }
    }

    fn sub(&self, rhs: &Self) -> Self {
        Self {
            real: self.real - rhs.real,
            imaginary: self.imaginary - rhs.imaginary,
        }
    }

    fn mul(&self, rhs: &Self) -> Self {
        Self {
            real: self.real.mul_add(rhs.real, -self.imaginary * rhs.imaginary),
            imaginary: self.real.mul_add(rhs.imaginary, self.imaginary * rhs.real),
        }
    }

    fn pow(&self, mut power: u32) -> Self {
        let mut base = *self;
        let mut value = Self::ONE;
        while power != 0 {
            if power % 2 == 1 {
                value = value.mul(&base);
            }
            power /= 2;
            if power != 0 {
                base = base.mul(&base);
            }
        }
        value
    }

    fn scale(&self, factor: u32) -> Self {
        self.scaled(f64::from(factor))
    }
}

impl Evaluator<Approx> {
    pub(super) fn propose(
        &self,
        x: &[Approx],
        start: f64,
        end: f64,
        max_iterations: usize,
    ) -> Option<Vec<Approx>> {
        let t = Approx::real(start);
        let tangent = solve(self.jacobian(&t, x), self.parameter_derivative(&t, x))?;
        let mut y: Vec<_> = x
            .iter()
            .zip(tangent)
            .map(|(z, v)| z.sub(&v.scaled(end - start)))
            .collect();
        let target = Approx::real(end);
        for _ in 0..max_iterations {
            let correction = solve(self.jacobian(&target, &y), self.values(&target, &y))?;
            let mut settled = true;
            for (z, delta) in y.iter_mut().zip(correction) {
                *z = z.sub(&delta);
                settled &= z.finite() && delta.size() <= 16.0 * f64::EPSILON * (1.0 + z.size());
            }
            if settled {
                return Some(y);
            }
        }
        None
    }

    pub(super) fn preconditioner(&self, t: f64, x: &[Approx]) -> Option<Vec<Vec<BigRational>>> {
        let n = x.len();
        let identity = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| if i == j { Approx::ONE } else { Approx::ZERO })
                    .collect()
            })
            .collect();
        let inverse = eliminate(self.jacobian(&Approx::real(t), x), identity)?;
        let mut real_matrix = vec![vec![BigRational::default(); 2 * n]; 2 * n];
        for (i, row) in inverse.into_iter().enumerate() {
            for (j, entry) in row.into_iter().enumerate() {
                let (re, im) = entry.dyadics()?;
                real_matrix[2 * i + 1][2 * j + 1] = re.clone();
                real_matrix[2 * i][2 * j] = re;
                real_matrix[2 * i][2 * j + 1] = -&im;
                real_matrix[2 * i + 1][2 * j] = im;
            }
        }
        Some(real_matrix)
    }
}

fn solve(matrix: Vec<Vec<Approx>>, value: Vec<Approx>) -> Option<Vec<Approx>> {
    let rhs = value.into_iter().map(|z| vec![z]).collect();
    Some(
        eliminate(matrix, rhs)?
            .into_iter()
            .map(|row| row[0])
            .collect(),
    )
}

fn eliminate(mut matrix: Vec<Vec<Approx>>, mut rhs: Vec<Vec<Approx>>) -> Option<Vec<Vec<Approx>>> {
    let n = matrix.len();
    for pivot in 0..n {
        let source = (pivot..n)
            .max_by(|&i, &j| matrix[i][pivot].size().total_cmp(&matrix[j][pivot].size()))?;
        let diagonal = matrix[source][pivot];
        if !diagonal.finite() || diagonal.size() == 0.0 {
            return None;
        }
        matrix.swap(pivot, source);
        rhs.swap(pivot, source);
        matrix[pivot][pivot + 1..]
            .iter_mut()
            .for_each(|entry| *entry = entry.divided(diagonal));
        rhs[pivot]
            .iter_mut()
            .for_each(|entry| *entry = entry.divided(diagonal));
        for i in (0..n).filter(|&i| i != pivot) {
            let factor = matrix[i][pivot];
            for j in pivot + 1..n {
                matrix[i][j] = matrix[i][j].sub(&factor.mul(&matrix[pivot][j]));
            }
            for j in 0..rhs[i].len() {
                rhs[i][j] = rhs[i][j].sub(&factor.mul(&rhs[pivot][j]));
            }
        }
    }
    rhs.iter().flatten().all(|z| z.finite()).then_some(rhs)
}
