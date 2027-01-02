//! Translate L at a Gaussian rational centre, then collect Euler powers.
//! For u_n = h^n [z^(alpha+n)] y (a polynomial in log z), the recurrence is
//! sum_j h^j P_j(n + d/dlog z) u_(n-j) = 0, with monic P_0.

use num_bigint::BigInt;
use num_complex::Complex;
use num_integer::Integer;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};
use symrs_algebra::UniPolynomial;
use symrs_algebra::ball::{ComplexBall, ComplexGrid, ComplexGridBall, Error, Result};
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_algebra::rational::univariate_prs::{IntUniPoly, count_real_roots_in_interval};
use symrs_core::check_cancelled;

use super::{DifferentialOreOperator, Point, SIZE};

pub(super) struct Recurrence {
    pub order: usize,
    pub step: Point,
    pub start: usize,
    pub seeds: usize,
    pub depth: usize,
    polynomials: Vec<Vec<Complex<BigInt>>>,
}

impl Recurrence {
    pub fn new(
        op: &DifferentialOreOperator,
        center: &Point,
        target: &Point,
        alpha: Option<&Q>,
    ) -> Result<Self> {
        let order = order(op)?;
        let terms = translate(op, center, order)?;
        let first = terms
            .iter()
            .position(|row| !row[order].is_zero())
            .ok_or(Error::Domain("missing leading coefficient"))?;
        if alpha.is_none() && first != 0 {
            return Err(Error::Domain("singular initial point"));
        }
        if terms[..first].iter().flatten().any(|c| !c.is_zero()) {
            return Err(Error::Domain("irregular singular point"));
        }
        let mut polys = euler_polynomials(&terms[first..], alpha.unwrap_or(&Q::zero()))?;
        if !polys[0][0].is_zero() {
            return Err(Error::Domain("not an indicial root"));
        }
        let mut step = target - center;
        let start = majorant(&polys, &mut step)?;
        let mut power = Point::one();
        for row in &mut polys {
            for c in row {
                *c *= &power;
            }
            power *= &step;
        }
        let denom = polys
            .iter()
            .flatten()
            .fold(BigInt::one(), |d, c| d.lcm(c.re.denom()).lcm(c.im.denom()));
        let clear = |v: Q| v.numer() * (&denom / v.denom());
        let polynomials: Vec<Vec<_>> = polys
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|v| Complex::new(clear(v.re), clear(v.im)))
                    .collect()
            })
            .collect();
        // No root n >= start is possible by the strict majorant inequality.
        let mut seeds = order;
        if alpha.is_some() {
            seeds = 0;
            for n in 0..start {
                check_cancelled()?;
                seeds += shifted(&polynomials[0], n, order + 1)
                    .iter()
                    .take_while(|v| v.is_zero())
                    .count();
                if seeds == order {
                    break;
                }
            }
        }
        Ok(Self {
            order,
            step,
            start,
            seeds,
            depth: if alpha.is_some() { seeds } else { 1 },
            polynomials,
        })
    }

    pub fn displacement(&self, precision: BinaryPrecision) -> ComplexBall {
        ComplexBall::from_rationals(&self.step.re, &self.step.im, precision)
    }

    pub fn lags(&self) -> usize {
        self.polynomials.len() - 1
    }

    /// Hasse derivatives act by shifting the divided-log coefficients left.
    pub fn at(&self, n: usize, grid: &ComplexGrid) -> (usize, Vec<Vec<ComplexGridBall>>) {
        let mut multiplicity = 0;
        let rows = self
            .polynomials
            .iter()
            .enumerate()
            .map(|(j, p)| {
                let count = if j == 0 && n < self.start {
                    self.order + 1
                } else {
                    self.depth
                };
                let values = shifted(p, n, count);
                let skip = if j == 0 {
                    values.iter().take_while(|v| v.is_zero()).count()
                } else {
                    0
                };
                multiplicity += skip;
                values
                    .into_iter()
                    .skip(skip)
                    .take(self.depth)
                    .map(|v| grid.point(&Q::from_integer(v.re), &Q::from_integer(v.im)))
                    .collect()
            })
            .collect();
        (multiplicity, rows)
    }
}

pub(super) fn order(op: &DifferentialOreOperator) -> Result<usize> {
    let r = super::super::support::order(op).map_err(|error| match error {
        super::super::HolonomicError::Cancelled(e) => Error::Cancelled(e),
        _ => Error::Domain("positive differential order required"),
    })?;
    if r == 0 {
        return Err(Error::Domain("positive differential order required"));
    }
    matrix_size(r, r)?;
    Ok(r)
}

pub(super) fn matrix_size(rows: usize, columns: usize) -> Result<()> {
    let entries = rows.checked_mul(columns).ok_or(SIZE)?;
    super::super::support::check_storage::<ComplexGridBall>(entries).map_err(|_| SIZE)
}

/// The real and imaginary parts must vanish at the *same* real path parameter.
pub(super) fn check_segment(
    op: &DifferentialOreOperator,
    from: &Point,
    to: &Point,
    allow_start: bool,
) -> Result<()> {
    let r = order(op)?;
    let mut leading = Vec::new();
    let mut coefficients = op.terms().filter(|(_, k, _)| *k == r).peekable();
    let valuation = coefficients.peek().ok_or(SIZE)?.0;
    let step = to - from;
    if valuation != 0 {
        if to.is_zero() || (!allow_start && from.is_zero()) {
            return Err(Error::Domain("singular path endpoint"));
        }
        if !step.is_zero() {
            let t = -from / &step;
            if t.im.is_zero() && t.re.is_positive() && t.re < Q::one() {
                return Err(Error::Domain("path crosses a singularity"));
            }
        }
    }
    for (degree, _, c) in coefficients {
        let i = degree - valuation;
        check_cancelled()?;
        let len = i.checked_add(1).ok_or(SIZE)?;
        leading.try_reserve(len - leading.len()).map_err(|_| SIZE)?;
        leading.resize(len, Q::zero());
        leading[i] = c.clone();
    }
    let mut poly = vec![Point::zero(); leading.len()];
    for (i, c) in leading.into_iter().rev().enumerate() {
        check_cancelled()?;
        for j in (1..=i).rev() {
            poly[j] = &poly[j] * from + &poly[j - 1] * &step;
        }
        poly[0] = &poly[0] * from + c;
    }
    if (!allow_start && poly[0].is_zero()) || poly.iter().cloned().sum::<Point>().is_zero() {
        return Err(Error::Domain("singular path endpoint"));
    }
    let re = UniPolynomial::from_coefficients(poly.iter().map(|v| v.re.clone()));
    let im = UniPolynomial::from_coefficients(poly.into_iter().map(|v| v.im));
    let common = IntUniPoly::try_from_uni_polynomial(&re.gcd(&im))?;
    if count_real_roots_in_interval(&common, Some(&Q::zero()), Some(&Q::one()))? != 0 {
        return Err(Error::Domain("path crosses a singularity"));
    }
    Ok(())
}

fn translate(
    op: &DifferentialOreOperator,
    center: &Point,
    order: usize,
) -> Result<Vec<Vec<Point>>> {
    // Cancel common x-content before allocating the Taylor table. Segment
    // validation still tests every original singularity, including x = 0.
    let valuation = op.terms().next().ok_or(SIZE)?.0;
    let size = op.terms().try_fold(0, |size, (i, k, _)| {
        check_cancelled()?;
        let lag = (i - valuation).checked_add(order - k).ok_or(SIZE)?;
        Ok::<_, Error>(size.max(lag.checked_add(1).ok_or(SIZE)?))
    })?;
    let entries = size.checked_mul(order + 1).ok_or(SIZE)?;
    super::super::support::check_storage::<Point>(entries).map_err(|_| SIZE)?;
    let mut rows = vec![vec![Point::zero(); order + 1]; size];
    for (i, k, c) in op.terms() {
        let i = i - valuation;
        let mut value = Point::from(c.clone());
        for j in (0..=i).rev() {
            check_cancelled()?;
            rows[j + order - k][k] += &value;
            if center.is_zero() {
                break;
            }
            value *= center;
            value *= Q::new(j.into(), (i - j + 1).into());
        }
    }
    Ok(rows)
}

fn euler_polynomials(terms: &[Vec<Point>], alpha: &Q) -> Result<Vec<Vec<Point>>> {
    let leader = terms[0].last().ok_or(SIZE)?;
    terms
        .iter()
        .enumerate()
        .map(|(lag, row)| {
            let mut poly = vec![Point::zero(); row.len()];
            let mut falling = vec![Q::one()];
            for (k, c) in row.iter().enumerate() {
                check_cancelled()?;
                if !c.is_zero() {
                    let a = c / leader;
                    for (p, f) in poly.iter_mut().zip(&falling) {
                        *p += &a * f;
                    }
                }
                let shift = alpha - BigInt::from(lag + k);
                falling.push(Q::zero());
                for i in (1..falling.len()).rev() {
                    falling[i] = &falling[i] * &shift + &falling[i - 1];
                }
                falling[0] *= shift;
            }
            Ok(poly)
        })
        .collect()
}

/// Bound P_j(n+δ)/n^r in the log-vector infinity norm, ||δ|| <= 1.
/// Omit the identity from P_0. If sum_j 2^j ||h^j R_j|| < 1 then
/// ||u_n|| <= max_{j>0} 2^-j ||u_(n-j)|| by the Neumann bound.
fn majorant(polys: &[Vec<Point>], step: &mut Point) -> Result<usize> {
    let r = polys[0].len() - 1;
    let mut start = 4 * r;
    let weights = loop {
        check_cancelled()?;
        let n = BigInt::from(start);
        let mut weight = Q::new(BigInt::one(), num_traits::pow(n.clone(), r));
        let mut weights = Vec::with_capacity(r + 1);
        for _ in 0..=r {
            weights.push(weight.clone());
            weight *= &n + 1usize;
        }
        if bound(&polys[0], &weights) - Q::one() < Q::new(1.into(), 2.into()) {
            break weights;
        }
        start = start.checked_mul(2).ok_or(SIZE)?;
    };
    let bounds: Vec<_> = polys.iter().map(|p| bound(p, &weights)).collect();
    loop {
        check_cancelled()?;
        let ratio = (step.re.abs() + step.im.abs()) * BigInt::from(2);
        let value = bounds.iter().rev().fold(Q::zero(), |s, c| s * &ratio + c);
        if value < Q::from_integer(2.into()) {
            return Ok(start);
        }
        *step /= Q::from_integer(2.into());
    }
}

fn bound(poly: &[Point], weights: &[Q]) -> Q {
    poly.iter()
        .zip(weights)
        .map(|(c, w)| (c.re.abs() + c.im.abs()) * w)
        .sum()
}

fn shifted(poly: &[Complex<BigInt>], n: usize, count: usize) -> Vec<Complex<BigInt>> {
    let mut out = vec![Complex::<BigInt>::zero(); count];
    for c in poly.iter().rev() {
        for i in (1..count).rev() {
            out[i].re = &out[i].re * n + &out[i - 1].re;
            out[i].im = &out[i].im * n + &out[i - 1].im;
        }
        out[0].re = &out[0].re * n + &c.re;
        out[0].im = &out[0].im * n + &c.im;
    }
    out
}
