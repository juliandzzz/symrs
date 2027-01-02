//! Balanced products of consecutive term ratios on a guarded integer grid.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::{ComplexBall, Error, GUARD_BITS, Result, min_precision};
use crate::ball::dyadic::Scale;
use crate::ball::{ComplexGridBall, div_ceil};

impl ComplexBall {
    /// Encloses the ordinary generalized hypergeometric function
    /// `pFq(upper; lower; self)` at the least input precision.
    ///
    /// Supports `p ≤ q` everywhere, `p = q + 1` strictly inside the unit disk,
    /// and terminating sums at any argument. There is no analytic continuation.
    ///
    /// # Errors
    /// Rejects lower parameters meeting a nonpositive integer, divergent or
    /// unsupported series, and denominators not separated from zero on the
    /// working grid. Also reports cancellation and unrepresentable lengths.
    pub fn hypergeometric_pfq(&self, upper: &[Self], lower: &[Self]) -> Result<Self> {
        symrs_core::check_cancelled()?;
        let mut p = self.precision();
        let mut real = self.is_real();
        let mut exact = self.is_exact();
        for x in upper.iter().chain(lower) {
            symrs_core::check_cancelled()?;
            p = min_precision(p, x.precision());
            real &= x.is_real();
            exact &= x.is_exact();
        }
        for b in lower {
            symrs_core::check_cancelled()?;
            if b.imaginary().contains_zero()
                && b.real().lower().ceil() <= b.real().upper().min(BigRational::zero())
            {
                return Err(Error::Domain("hypergeometric lower parameter meets a pole"));
            }
        }
        if self.is_zero() {
            return Ok(Self::one(p));
        }
        let degree = upper
            .iter()
            .filter_map(Self::exact_integer)
            .filter(|n| !n.is_positive())
            .map(|n| n.magnitude())
            .min()
            .map(|n| n.to_usize().ok_or(LENGTH))
            .transpose()?;
        if degree.is_none()
            && upper.len() > lower.len()
            && (upper.len() - lower.len() > 1 || self.norm_squared().upper() >= BigRational::one())
        {
            return Err(Error::Domain(
                "outside the hypergeometric convergence region",
            ));
        }

        let mut guard = GUARD_BITS;
        loop {
            let bits = p
                .bits()
                .checked_add(guard)
                .ok_or(Error::Limit("series precision"))?;
            let series = self.hypergeometric_series(Scale::new(bits), upper, lower)?;
            let sum = series.sum(degree, guard)?;
            // Only a singleton can be expected to reach an absolute grid unit
            // after cancellation. A genuine input radius must not force retries.
            let mut tolerance = ComplexGridBall::default();
            tolerance.widen(&(BigInt::one() << guard));
            if !exact || sum.is_narrower_than(&tolerance) {
                let (re, im) = sum.projections(bits, p)?;
                return Ok(if real {
                    Self::from_real(re)
                } else {
                    Self::new(re, im)
                });
            }
            guard = guard
                .checked_mul(2)
                .ok_or(Error::Limit("series guard bits"))?;
        }
    }

    fn hypergeometric_series(&self, grid: Scale, upper: &[Self], lower: &[Self]) -> Result<Series> {
        let factors = |xs: &[Self], bound: fn(&Self) -> BigRational| -> Result<Vec<Factor>> {
            let mut factors = Vec::new();
            factors
                .try_reserve_exact(xs.len())
                .map_err(|_| Error::Limit("series parameters"))?;
            for x in xs {
                symrs_core::check_cancelled()?;
                factors.push(Factor {
                    value: ComplexGridBall::on_grid(&grid, x.real(), x.imaginary()),
                    offset: bound(x),
                });
            }
            Ok(factors)
        };
        // The second bound stays strictly below one even when |z| rounds up to one.
        let modulus = self
            .abs()
            .upper()
            .min((BigRational::one() + self.norm_squared().upper()) / BigInt::from(2));
        Ok(Series {
            z: ComplexGridBall::on_grid(&grid, self.real(), self.imaginary()),
            modulus,
            upper: factors(upper, |x| x.abs().upper())?,
            lower: factors(lower, |x| x.real().lower().min(BigRational::zero()))?,
            grid,
        })
    }
}

const LENGTH: Error = Error::Limit("hypergeometric summation length");

struct Series {
    grid: Scale,
    z: ComplexGridBall,
    modulus: BigRational,
    upper: Vec<Factor>,
    lower: Vec<Factor>,
}

struct Factor {
    value: ComplexGridBall,
    offset: BigRational,
}

// On [l, r), sum = Σ t_k/t_l and product = t_r/t_l, interpreted as
// products of ratios (no division by a term, even if it vanishes).
struct Block {
    sum: ComplexGridBall,
    product: ComplexGridBall,
}

impl Series {
    fn sum(&self, degree: Option<usize>, guard: u32) -> Result<ComplexGridBall> {
        if let Some(n) = degree {
            if n == 0 {
                return Ok(ComplexGridBall::identity(self.grid.bits));
            }
            let mut block = self.ratio_block(0, n)?;
            block.sum.add(&block.product);
            return Ok(block.sum);
        }

        // If no representable index can certify the ratio, fail before
        // attempting to sum a machine-sized prefix.
        if self.ratio_bound(usize::MAX)?.is_none() {
            return Err(LENGTH);
        }
        let mut n = 1;
        let mut block = self.ratio_block(0, n)?;
        let mut stop = None;
        loop {
            if let Some(ratio) = self.ratio_bound(n)? {
                let extra = tail_length(&block.product.norm(), &ratio, guard);
                if let Some(end) = extra.and_then(|m| n.checked_add(m)) {
                    stop = Some(stop.map_or(end, |old: usize| old.min(end)));
                }
            }
            if stop == Some(n) {
                // The omitted tail has Euclidean norm ≤ 1/4 output unit.
                // Doubling covers conversion to the grid's L1 error norm.
                block.sum.widen(&(BigInt::one() << (guard - 1)));
                return Ok(block.sum);
            }
            let next = match stop {
                Some(end) => n.saturating_mul(2).min(end),
                None => n.checked_mul(2).ok_or(LENGTH)?,
            };
            block = self.join_blocks(block, self.ratio_block(n, next)?);
            n = next;
        }
    }

    fn ratio_block(&self, lo: usize, hi: usize) -> Result<Block> {
        if hi - lo == 1 {
            symrs_core::check_cancelled()?;
            let one = ComplexGridBall::identity(self.grid.bits);
            let shift = one.scaled(lo);
            let numerator = self.multiply_factors(&self.upper, &shift, self.z.clone())?;
            let denominator = self.multiply_factors(&self.lower, &shift, one.scaled(hi))?;
            let product = ComplexGridBall::quotient(&numerator, &denominator, self.grid.bits)
                .ok_or(Error::NoCertificate)?;
            return Ok(Block { sum: one, product });
        }
        let mid = lo.midpoint(hi);
        Ok(self.join_blocks(self.ratio_block(lo, mid)?, self.ratio_block(mid, hi)?))
    }

    fn multiply_factors(
        &self,
        factors: &[Factor],
        shift: &ComplexGridBall,
        mut product: ComplexGridBall,
    ) -> Result<ComplexGridBall> {
        for factor in factors {
            symrs_core::check_cancelled()?;
            let mut value = factor.value.clone();
            value.add(shift);
            product = self.product(&product, &value);
        }
        Ok(product)
    }

    fn product(&self, a: &ComplexGridBall, b: &ComplexGridBall) -> ComplexGridBall {
        let mut product = ComplexGridBall::default();
        product.add_product(a, b);
        product.finish(&self.grid)
    }

    fn join_blocks(&self, mut left: Block, right: Block) -> Block {
        left.sum.add(&self.product(&left.product, &right.sum));
        left.product = self.product(&left.product, &right.product);
        left
    }
}

impl Series {
    // For k ≥ n, bound |a+k| by k+|a|, |b+k| below by k+min(Re b,0)
    // and k+1 below by k. Factoring out k leaves k^(p-q-1) times
    // nonincreasing factors, so the bound at n holds on the entire tail.
    fn ratio_bound(&self, n: usize) -> Result<Option<BigRational>> {
        let n = BigRational::from_integer(n.into());
        let mut ratio = self.modulus.clone() / &n;
        for a in &self.upper {
            symrs_core::check_cancelled()?;
            ratio *= &n + &a.offset;
        }
        for b in &self.lower {
            symrs_core::check_cancelled()?;
            let divisor = &n + &b.offset;
            if !divisor.is_positive() {
                return Ok(None);
            }
            ratio /= divisor;
        }
        Ok((ratio < BigRational::one()).then_some(ratio))
    }
}

// |tail_(n+m)| ≤ |t_n| r^m/(1-r); r^m ≤ 2^(-m(1-r)). Keep the
// earliest certified stopping index even if later interval products widen.
fn tail_length(term: &BigInt, ratio: &BigRational, guard: u32) -> Option<usize> {
    let gap = ratio.denom() - ratio.numer();
    let units = div_ceil(&(term * ratio.denom()), &gap);
    let bits = units.bits().saturating_sub(u64::from(guard - 2));
    div_ceil(&(ratio.denom() * bits), &gap).to_usize()
}
