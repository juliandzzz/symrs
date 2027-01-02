//! Pole-free matching of the two minimal MST solutions.
//!
//! Put `t = n + ν`. Multiplying row n by `d(t) = (2t+1)t(t+1)`
//! makes its diagonal B polynomial. Only products of adjacent off-diagonals
//! enter a continuant: `Y(t) = d(t)d(t-1)αₙ₋₁γₙ` is polynomial too.
//! This avoids Laurent division at t = 0, −1 and small pivots at the
//! reflected resonance `n = −2ℓ−1`. The resulting matching equation is real
//! and rational even when `κ = sqrt(1−χ²)` is irrational.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{
    integer_gcd, integer_lcm,
    linear::{CanonicalField, CanonicalRing},
    series::{SeriesError, TruncatedPowerSeries},
};
use symrs_core::check_cancelled;

use super::{Coefficient, KerrMode, ResponseError, q};
use crate::bhpt::spectrum::radial_separation_series;

/// Coefficients of `ν = ℓ + ν₂ ε² + …` through the requested order in `ε = 2Mω`.
/// Selects the negative quadratic shift (MST, gr-qc/9603020, Eq. 5.2).
/// Includes scalar monopoles and dipoles and electromagnetic dipoles.
/// This is formal matching, not a convergence assertion at finite frequency.
///
/// # Errors
/// Requires rational Kerr spin. Propagates cancellation and workspace errors.
pub fn mst_nu_series(mode: &KerrMode, order: usize) -> Result<Vec<BigRational>, ResponseError> {
    check_cancelled()?;
    let chi = mode
        .chi
        .as_rational()
        .ok_or(ResponseError::MstSymbolicSpin)?;
    let mut nu = vec![q(mode.ell)];
    if order == 0 {
        return Ok(nu);
    }
    nu.push(q(0));
    if order == 1 {
        return Ok(nu);
    }
    nu.push(quadratic_shift(mode));
    if order == 2 {
        return Ok(nu);
    }
    let matching = Matching::new(mode, chi, order)?;
    let slope = matching.slope(&nu[2])?;
    let even = chi.is_zero() || mode.m == 0;
    for k in 3..=order {
        check_cancelled()?;
        nu.push(q(0));
        if !even || k.is_multiple_of(2) {
            let residual = matching.continuant(&nu)?;
            nu[k] = -&residual[k + matching.loss()] / &slope;
        }
    }
    Ok(nu)
}

/// Replay the bilateral recurrence determinant on a proposed series without
/// solving for any coefficients. Checks the branch and every required order,
/// including the extra orders lost on clearing the two singular rows.
pub fn verify_mst_nu_series(mode: &KerrMode, nu: &[BigRational]) -> Result<bool, ResponseError> {
    check_cancelled()?;
    let chi = mode
        .chi
        .as_rational()
        .ok_or(ResponseError::MstSymbolicSpin)?;
    for coefficient in nu {
        check_cancelled()?;
        if coefficient.denom().is_zero() {
            return Ok(false);
        }
    }
    if nu.first() != Some(&q(mode.ell)) || nu.get(1).is_some_and(|x| !x.is_zero()) {
        return Ok(false);
    }
    if nu.len() < 3 {
        return Ok(true);
    }
    if nu[2] != quadratic_shift(mode) {
        return Ok(false);
    }
    let matching = Matching::new(mode, chi, nu.len() - 1)?;
    Ok(matching.continuant(nu)?.iter().all(Zero::is_zero))
}

// At ε² the rotation-dependent terms in λ and the two tails cancel.
pub(super) fn quadratic_shift(mode: &KerrMode) -> BigRational {
    let l = i64::from(mode.ell);
    if l == 0 {
        // Both diagonal roots coincide with poles. At δ = ν−ℓ the first
        // regularized equation is δ²[(121/36 − 2) ε⁴ − δ²] = 0.
        return q(-7) / q(6);
    }
    let s2 = q(mode.spin as u32).pow(2);
    let tail = |j| (q(j).pow(2) - &s2).pow(2) / (q(2 * j - 1) * q(2 * j) * q(2 * j + 1));
    (q(-2) - &s2 / (q(l) * q(l + 1)) + tail(l + 1) - tail(l)) / q(2 * l + 1)
}

// Cramer’s rule for the left minimal solution. For t = ν+n, let Dₙ be the
// leading minor ending at row n after clearing by d(t). Then
// aₙ = (Dₙ₋₁/D₋₁) ∏_{k=n}^{−1} (−d(ν+k) αₖ). The factors (2t+1)/(2t+3)
// telescope. Divide only after multiplying, since the separate row ratios
// can have poles even though the normalized weights are regular.
pub(super) fn resonant_weights(
    mode: &KerrMode,
    chi: &BigRational,
    kappa_squared: &BigRational,
) -> Result<Vec<[Coefficient; 3]>, ResponseError> {
    // The reflected root n = −2ℓ−1 first contributes at orders ≥0, ≥1, ≥3
    // for ℓ = 0, 1, 2. Each step farther left costs another power of ε.
    // Its O(ε²) pivot requires ν through ε⁴ for the monopole, ε³ for dipoles.
    let ell = i64::from(mode.ell);
    let first = if ell == 2 { -2 } else { -3 - ell };
    let order = 4 - mode.ell as usize;
    let mut nu = mst_nu_series(mode, order)?;
    let matching = Matching::new(mode, chi, order)?;
    let mut minors = Vec::new();
    let determinant = matching.continuant_through(&nu, ell - 1, |j, minor, powers| {
        if j >= ell + first {
            minors.push((j - ell, unscale(minor.clone(), powers.iter().cloned())));
        }
    })?;
    let len = determinant.len();
    nu.resize(len, q(0));
    let shifted_nu = |n: i64| {
        let mut t = nu.clone();
        t[0] += q(n);
        RationalSeries::new(t)
    };
    let polynomial = |terms: &[BigRational]| {
        let mut values = vec![q(0); len];
        values[..terms.len()].clone_from_slice(terms);
        RationalSeries::new(values)
    };
    let ring = &CanonicalRing;
    let one = polynomial(&[q(1)]);
    let epsilon = polynomial(&[q(0), q(1)]);
    let epsilon2 = epsilon.mul(&epsilon, ring)?;
    let drift = polynomial(&[-q(mode.m) * chi, q(1)]);
    let odd = |n| {
        shifted_nu(n)
            .scale_infallible(&q(2), ring)
            .add_infallible(&one, ring)
    };
    let denominator = RationalSeries::new(determinant).mul(&odd(0), ring)?;
    let loss = denominator.valuation(ring)?;
    let denominator = leading_jet(&denominator, loss)?;
    let mut product = one.clone();
    let mut re = one.clone();
    let mut im = polynomial(&[]);
    let mut weights = Vec::new();
    for (n, minor) in minors.into_iter().rev() {
        let shifted = shifted_nu(n + 1 - i64::from(mode.spin as u32));
        let spin = shifted.mul(&shifted, ring)?.add(&epsilon2, ring)?;
        product = product
            .mul(&epsilon, ring)?
            .mul(&shifted_nu(n), ring)?
            .mul(&spin, ring)?;
        // Each phase is (ε−mχ) − iκ(t+1); retain the basis 1, iκ.
        let next = shifted_nu(n + 1);
        (re, im) = (
            re.mul(&drift, ring)?
                .add(&im.mul(&next, ring)?.scale(kappa_squared, ring)?, ring)?,
            im.mul(&drift, ring)?.sub(&re.mul(&next, ring)?, ring)?,
        );
        let factor = product
            .mul(&odd(n), ring)?
            .mul(&RationalSeries::new(minor), ring)?;
        let component = |phase: &RationalSeries| {
            let numerator = factor.mul(phase, ring)?;
            leading_jet(&numerator, loss)?.div(&denominator, &CanonicalField::new())
        };
        let real = component(&re)?;
        let imaginary = component(&im)?;
        weights.push(std::array::from_fn(|k| Coefficient {
            re: real.coefficients()[k].clone(),
            im_over_kappa: imaginary.coefficients()[k].clone(),
        }));
    }
    weights.reverse();
    Ok(weights)
}

type RationalSeries = TruncatedPowerSeries<BigRational>;

fn leading_jet(
    series: &RationalSeries,
    loss: usize,
) -> Result<RationalSeries, SeriesError<std::convert::Infallible>> {
    let values = series.coefficients();
    if loss + 3 > values.len() || !values[..loss].iter().all(Zero::is_zero) {
        return Err(SeriesError::NonUnit);
    }
    Ok(RationalSeries::new(values[loss..loss + 3].to_vec()))
}

fn unscale(series: Series, powers: impl IntoIterator<Item = BigInt>) -> Vec<BigRational> {
    series
        .into_coefficients()
        .into_iter()
        .zip(powers)
        .map(|(value, scale)| BigRational::new(value, scale))
        .collect()
}

type Series = TruncatedPowerSeries<BigInt>;

struct Matching {
    ell: i64,
    first: i64,
    last: i64,
    s2: BigInt,
    m: i32,
    chi: BigRational,
    b: Vec<BigRational>,
}

impl Matching {
    fn new(mode: &KerrMode, chi: &BigRational, order: usize) -> Result<Self, ResponseError> {
        // Every additional tail excursion costs one Y = O(ε²). Include
        // both resonances if the lower end reaches the first pole. Otherwise
        // the size is independent of ℓ, even at very large multipoles.
        let ell = i64::from(mode.ell);
        let max_degree = order.checked_add(6).ok_or(SeriesError::Overflow)?;
        let radius = i64::try_from(max_degree / 2).map_err(|_| SeriesError::Overflow)?;
        let last = ell.checked_add(radius).ok_or(SeriesError::Overflow)?;
        let first = if ell <= radius {
            -last - 1
        } else {
            ell - radius
        };
        let degree = if first < 0 { max_degree } else { order };
        let len = degree.checked_add(1).ok_or(SeriesError::Overflow)?;
        let s = -(mode.spin as i32);
        let m_chi = q(mode.m) * chi;
        let mut b =
            radial_separation_series(s, mode.ell, mode.m, if chi.is_zero() { 0 } else { degree })?;
        b.try_reserve_exact(len - b.len())
            .map_err(|_| SeriesError::Overflow)?;
        b.resize(len, q(0));
        let mut factor = q(-1);
        let spheroidicity = chi / q(2);
        for value in &mut b {
            check_cancelled()?;
            *value *= &factor;
            factor *= &spheroidicity;
        }
        b[0] -= q(s * (s + 1));
        b[1] -= &m_chi;
        b[2] += q(2);
        Ok(Self {
            ell,
            first,
            last,
            s2: BigInt::from(s * s),
            m: mode.m,
            chi: chi.clone(),
            b,
        })
    }

    // A regular window has one simple root at ε = 0. In the symmetric
    // window row clearing contributes δ², and reflection ν ↔ −ν−1 gives
    // δ²(δ² − ν₂² ε⁴) times a unit. Thus a change at εᵏ first appears
    // at ε^(k+6), with slope 2ν₂³ times the leading constant of the unit.
    fn loss(&self) -> usize {
        if self.first < 0 { 6 } else { 0 }
    }

    fn slope(&self, nu2: &BigRational) -> Result<BigRational, ResponseError> {
        let mut product = BigInt::one();
        for j in self.first..=self.last {
            check_cancelled()?;
            for factor in [2 * j + 1, j, j + 1, j - self.ell, j + self.ell + 1] {
                if factor != 0 {
                    product *= factor;
                }
            }
        }
        Ok(if self.first < 0 {
            q(product) * q(2) * nu2.pow(3)
        } else {
            q(product)
        })
    }

    fn continuant(&self, nu: &[BigRational]) -> Result<Vec<BigRational>, ResponseError> {
        self.continuant_through(nu, self.last, |_, _, _| {})
    }

    fn continuant_through(
        &self,
        nu: &[BigRational],
        last: i64,
        mut visit: impl FnMut(i64, &Series, &[BigInt]),
    ) -> Result<Vec<BigRational>, ResponseError> {
        let len = nu.len() + self.loss();
        let powers = self.frequency_powers(nu)?;
        let rows = ScaledRows::new(self, &powers);
        let mut previous = Series::new(vec![BigInt::zero(); len]);
        let mut current = shifted(&previous, &BigInt::one());
        let mut t = integral_coefficients(nu, &powers);
        t[0] = BigInt::from(self.first);
        let mut t = Series::new(t);
        for j in self.first..=last {
            check_cancelled()?;
            visit(j, &current, &powers);
            let t2 = t.mul(&t, &CanonicalRing)?;
            let diagonal = rows.diagonal(&t, &t2)?;
            let mut next = diagonal.mul(&current, &CanonicalRing)?;
            if j != self.first {
                let link = rows.link(&t2)?;
                next = next.sub(&link.mul(&previous, &CanonicalRing)?, &CanonicalRing)?;
            }
            previous = current;
            current = next;
            t = shifted(&t, &BigInt::one());
        }
        Ok(unscale(current, powers))
    }

    // Substitute ε = D x before entering the O(n³) continuant. Enlarge D
    // only by denominator factors that D^k does not already clear at order k.
    fn frequency_powers(&self, nu: &[BigRational]) -> Result<Vec<BigInt>, ResponseError> {
        let len = nu.len() + self.loss();
        let mut d = self.chi.denom().clone();
        let mut power = BigInt::one();
        for (k, b) in self.b.iter().enumerate().take(len).skip(1) {
            check_cancelled()?;
            power *= &d;
            let denominator = match nu.get(k) {
                Some(v) => integer_lcm(b.denom(), v.denom()),
                None => b.denom().clone(),
            };
            if !(&power % &denominator).is_zero() {
                d *= &denominator / integer_gcd(&denominator, &power);
                power = num_traits::pow(d.clone(), k);
            }
        }
        let mut powers = Vec::with_capacity(len);
        powers.push(BigInt::one());
        for k in 1..len {
            check_cancelled()?;
            powers.push(&powers[k - 1] * &d);
        }
        Ok(powers)
    }
}

// B(t) = (2t+1) [d₀(d₀ + b) + c], d₀ = t(t+1),
// c = ε(ε−mχ)(s²+ε²). The link uses D²(ε−mχ)² and D²κ².
struct ScaledRows {
    s2: BigInt,
    d2: BigInt,
    kappa2: BigInt,
    b: Series,
    c: Series,
    drift2: Series,
}

impl ScaledRows {
    fn new(matching: &Matching, powers: &[BigInt]) -> Self {
        let len = powers.len();
        let d2 = &powers[2];
        let chi = (&powers[1] / matching.chi.denom()) * matching.chi.numer();
        let m_chi = &chi * matching.m;
        let mut c = vec![BigInt::zero(); len];
        c[1] = -&m_chi * &matching.s2;
        c[2] = d2 * &matching.s2;
        if len > 3 {
            c[3] = -&m_chi * d2;
        }
        if len > 4 {
            c[4] = powers[4].clone();
        }
        let mut drift2 = vec![BigInt::zero(); len];
        drift2[0] = &m_chi * &m_chi;
        drift2[1] = -2 * m_chi * d2;
        drift2[2] = d2 * d2;
        Self {
            s2: matching.s2.clone(),
            d2: d2.clone(),
            kappa2: d2 - &chi * &chi,
            b: Series::new(integral_coefficients(&matching.b, powers)),
            c: Series::new(c),
            drift2: Series::new(drift2),
        }
    }

    fn diagonal(&self, t: &Series, t2: &Series) -> Result<Series, ResponseError> {
        let d = t2.add(t, &CanonicalRing)?;
        let core = d
            .add(&self.b, &CanonicalRing)?
            .mul(&d, &CanonicalRing)?
            .add(&self.c, &CanonicalRing)?;
        let prefactor = shifted(&t.scale(&BigInt::from(2), &CanonicalRing)?, &BigInt::one());
        Ok(prefactor.mul(&core, &CanonicalRing)?)
    }

    // Y(t) = ε²(t²−1)[(t²+s²+ε²)²−4s²t²][κ²t²+(ε−mχ)²].
    fn link(&self, t2: &Series) -> Result<Series, ResponseError> {
        let mut shifted_square = shifted(t2, &self.s2).into_coefficients();
        shifted_square[2] += &self.d2;
        let square = Series::new(shifted_square);
        let spin = square
            .mul(&square, &CanonicalRing)?
            .sub(&t2.scale(&(4 * &self.s2), &CanonicalRing)?, &CanonicalRing)?;
        let horizon = t2
            .scale(&self.kappa2, &CanonicalRing)?
            .add(&self.drift2, &CanonicalRing)?;
        let mut link = spin
            .mul(&horizon, &CanonicalRing)?
            .mul(&shifted(t2, &BigInt::from(-1)), &CanonicalRing)?
            .into_coefficients();
        link.rotate_right(2);
        link[..2].fill(BigInt::zero());
        Ok(Series::new(link))
    }
}

fn shifted(series: &Series, delta: &BigInt) -> Series {
    let mut values = series.coefficients().to_vec();
    values[0] += delta;
    Series::new(values)
}

fn integral_coefficients(values: &[BigRational], powers: &[BigInt]) -> Vec<BigInt> {
    let mut scaled = vec![BigInt::zero(); powers.len()];
    for ((dest, value), scale) in scaled.iter_mut().zip(values).zip(powers) {
        *dest = (scale / value.denom()) * value.numer();
    }
    scaled
}
