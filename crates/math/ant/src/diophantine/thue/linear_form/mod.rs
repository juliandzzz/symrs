use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::ball::{ComplexBall, RealBall};

use crate::number_field::NumberFieldElement;
use crate::{AntError, Result};

use super::units::UnitSystem;
use crate::number_field::embeddings::{Embeddings, log_abs};
use crate::number_field::{ReducedLattice, nearest_integer};

pub(super) struct ReductionGeometry {
    root_size: BigInt,
    separation_inverse: BigInt,
    norm: BigInt,
    degree: u32,
}

impl ReductionGeometry {
    pub(super) fn new(roots: &[ComplexBall], norm: &BigInt) -> Result<Self> {
        let mut separation_inverse = BigRational::one();
        for (i, root) in roots.iter().enumerate() {
            symrs_core::check_cancelled()?;
            for other in &roots[..i] {
                let gap = root.sub(other).abs().lower();
                if !gap.is_positive() {
                    return Err(AntError::ResourceLimit("Thue root separation precision"));
                }
                separation_inverse = separation_inverse.max(rational(2) / gap);
            }
        }
        Ok(Self {
            root_size: roots
                .iter()
                .map(|root| root.abs().upper().ceil().to_integer())
                .max()
                .expect("at least three roots")
                .max(BigInt::one()),
            separation_inverse: separation_inverse.ceil().to_integer(),
            norm: norm.clone(),
            degree: roots.len().try_into().expect("bounded field degree"),
        })
    }

    /// If i is closest to X/Y, |X - α_i Y| ≤ this numerator divided by |Y|^(d−1).
    pub(super) fn closest_numerator(&self) -> BigInt {
        &self.norm * self.separation_inverse.pow(self.degree - 1)
    }

    pub(super) fn nonreal_denominator_bound(&self) -> BigInt {
        (&self.norm * self.separation_inverse.pow(self.degree)).nth_root(self.degree)
    }

    pub(super) fn bound(
        &self,
        embeddings: &Embeddings,
        units: &UnitSystem,
        representatives: &[NumberFieldElement],
    ) -> Result<BigInt> {
        let mut max_y = BigInt::zero();
        let roots = embeddings.roots()?;
        let unit_values = units.images(embeddings)?;
        let unit_heights: Vec<_> = unit_values
            .iter()
            .map(|row| logarithmic_height_bound(row) * 2_u32 + 5_u32)
            .collect();
        let factorial_degree: BigInt = (1..=self.degree).map(BigInt::from).product();
        let k = self.closest_numerator() * self.separation_inverse.pow(2) * &self.root_size * 2_u32;
        let context = Bounds {
            degree: self.degree,
            analytic_numerator: k * 2_u32,
            coefficient_slope: units
                .exponent_bound(BigInt::from(self.degree - 1))
                .max(BigInt::one()),
            log_embedding_scale: bit_log_bound(&(&self.root_size * 2_u32 + &self.norm)),
        };
        for representative in representatives {
            let gamma = embeddings.images(representative)?;
            let height = logarithmic_height_bound(&gamma);
            let constant_height =
                2_u32 * (bit_log_bound(&(&self.root_size * 2_u32)) + height) + 5_u32;
            let size = gamma
                .iter()
                .map(log_abs)
                .collect::<Result<Vec<_>>>()?
                .iter()
                .map(|x| x.abs().upper().ceil().to_integer())
                .max()
                .expect("nonempty embeddings");
            let intercept = units.exponent_bound(
                BigInt::from(self.degree - 1) * &context.log_embedding_scale + size,
            );
            for i in 0..roots.len() {
                // If the closest root is nonreal, its conjugate has the same distance.
                if !roots[i].is_real() {
                    max_y = max_y.max(self.nonreal_denominator_bound());
                    continue;
                }
                let (j, l) = other_embeddings(&roots, i);
                let ratio = roots[i].sub(&roots[j]).div(&roots[i].sub(&roots[l]))?;
                let constant = ratio.mul(&gamma[l].div(&gamma[j])?);
                let generators: Vec<_> = unit_values
                    .iter()
                    .map(|row| row[l].div(&row[j]))
                    .collect::<symrs_algebra::ball::Result<_>>()?;
                let form = LinearForm::new(&constant, &generators)?;
                let baker = baker_constant(
                    &factorial_degree,
                    form.baker_terms(),
                    &unit_heights,
                    &constant_height,
                );
                max_y = max_y.max(context.reduce(&form, &baker, &intercept, |exponents| {
                    units.exceptional_denominator(representative, exponents)
                })?);
            }
        }
        Ok(max_y)
    }
}

fn other_embeddings(roots: &[ComplexBall], i: usize) -> (usize, usize) {
    let real: Vec<_> = (0..roots.len())
        .filter(|&j| j != i && roots[j].is_real())
        .collect();
    if real.len() >= 2 {
        (real[0], real[1])
    } else {
        let mut indices = (0..roots.len()).filter(|&j| j != i);
        (
            indices.next().expect("three embeddings"),
            indices.next().expect("three embeddings"),
        )
    }
}

fn logarithmic_height_bound(values: &[ComplexBall]) -> BigInt {
    let largest = values
        .iter()
        .map(|value| value.abs().upper().ceil().to_integer())
        .max()
        .expect("nonempty conjugates");
    bit_log_bound(&largest)
}

fn baker_constant(
    degree: &BigInt,
    terms: u32,
    unit_heights: &[BigInt],
    constant_height: &BigInt,
) -> BigInt {
    // Baker–Wüstholz, as stated in Alvarado et al., arXiv:1903.00977, Theorem 3.4.
    // The ratios live in the splitting field (degree ≤ d!). For each ratio,
    // h′ ≤ h + 5: |ln|z|| ≤ [K:Q] h(z), and the argument divided by
    // [K:Q] is at most π (a nonreal z has degree at least two).
    // The additional logarithm of −1, when needed, has height bound 5.
    let factorial: BigInt = (1..=terms + 1).map(BigInt::from).product();
    let heights: BigInt = unit_heights.iter().product();
    let log_upper = bit_log_bound(&(degree * (2 * terms)));
    BigInt::from(90)
        * factorial
        * BigInt::from(terms).pow(terms + 1)
        * (degree * 32_u32).pow(terms + 2)
        * log_upper
        * heights
        * constant_height
}

struct Bounds {
    degree: u32,
    analytic_numerator: BigInt,
    coefficient_slope: BigInt,
    log_embedding_scale: BigInt,
}

impl Bounds {
    fn reduce(
        &self,
        form: &LinearForm,
        baker: &BigInt,
        intercept: &BigInt,
        exceptional_bound: impl Fn(&[BigInt]) -> Result<BigInt>,
    ) -> Result<BigInt> {
        // B ≤ H log|Y| + J from the inverse logarithm embedding matrix.
        // Siegel’s identity gives 0 < |log z| ≤ A/|Y|^d for |Y|^d ≥ A.
        // Combining Baker–Wüstholz gives B < W(1 + log(W(B+2))) once B > 3.
        // At B=(4W)^2 the increasing ratio B/(1+log(W(B+2))) exceeds W.
        let w = intercept
            + &self.coefficient_slope * (bit_log_bound(&self.analytic_numerator) + baker)
            + (2 * form.baker_terms() + 8);
        let mut bound = (w * 4_u32).pow(2);
        let mut best: Option<BigInt> = None;
        loop {
            symrs_core::check_cancelled()?;
            let Some(ScaleCertificate { scale, exception }) = form.certified_scale(&bound)? else {
                return best.ok_or(AntError::ResourceLimit(
                    "Thue logarithmic lattice reduction",
                ));
            };
            let mut y = (&self.analytic_numerator * scale).nth_root(self.degree);
            if let Some(exponents) = exception {
                y = y.max(exceptional_bound(&exponents)?);
            }
            let next = &self.coefficient_slope * bit_log_bound(&y) + intercept;
            let improved = best.as_ref().is_none_or(|old| &y < old);
            if improved {
                best = Some(y);
            }
            if next >= bound || !improved {
                return Ok(best.expect("a scale was certified"));
            }
            bound = next;
        }
    }
}

struct ScaleCertificate {
    scale: BigInt,
    exception: Option<Vec<BigInt>>,
}

struct LinearForm {
    real: Vec<RealBall>,
    imaginary: Option<Vec<RealBall>>,
}

impl LinearForm {
    fn new(constant: &ComplexBall, units: &[ComplexBall]) -> Result<Self> {
        let ratios = std::iter::once(constant).chain(units);
        let real = ratios.clone().map(log_abs).collect::<Result<_>>()?;
        let imaginary = if ratios.clone().all(ComplexBall::is_real) {
            None
        } else {
            let pi = RealBall::pi(constant.precision())?;
            let mut terms = ratios
                .map(|z| argument(z, &pi))
                .collect::<Result<Vec<_>>>()?;
            terms.push(pi.add(&pi));
            Some(terms)
        };
        Ok(Self { real, imaginary })
    }

    fn baker_terms(&self) -> u32 {
        self.imaginary
            .as_ref()
            .unwrap_or(&self.real)
            .len()
            .try_into()
            .expect("bounded unit rank")
    }

    fn certified_scale(&self, bound: &BigInt) -> Result<Option<ScaleCertificate>> {
        let precision = u64::from(self.real[0].precision().bits());
        let estimate = (bound.bits() + 3) * u64::from(self.baker_terms() - 1);
        let start = if bound.bits() > 32 {
            estimate + 24
        } else {
            estimate.saturating_sub(12)
        };
        let from = start.min(precision.saturating_sub(8)).max(4);
        let small_exception = |certificate: &ScaleCertificate| {
            certificate.exception.as_ref().is_none_or(|exponents| {
                exponents[..self.real.len() - 1]
                    .iter()
                    .all(|b| b.abs() <= BigInt::from(super::units::MAX_EXCEPTIONAL_EXPONENT))
            })
        };
        let imaginary_bound = (bound + 1_u32) * (2 * self.baker_terms() + 2);
        for bits in (from..precision).step_by(4) {
            let scale = BigInt::one() << usize::try_from(bits).expect("bounded precision");
            let real = (&self.real, bound);
            let imaginary = self
                .imaginary
                .as_ref()
                .map(|terms| (terms, &imaginary_bound));
            for (terms, limit) in std::iter::once(real).chain(imaginary) {
                if let Some(certificate) = certify(terms, &scale, limit)?.filter(small_exception) {
                    return Ok(Some(certificate));
                }
            }
        }
        Ok(None)
    }
}

fn argument(value: &ComplexBall, pi: &RealBall) -> Result<RealBall> {
    if value.real().midpoint().is_negative() {
        Ok(value.neg().ln()?.imaginary().add(pi))
    } else {
        Ok(value.ln()?.imaginary().clone())
    }
}

fn certify(terms: &[RealBall], scale: &BigInt, bound: &BigInt) -> Result<Option<ScaleCertificate>> {
    let n = terms.len() - 1;
    let pivot = (0..n)
        .max_by_key(|&j| terms[j + 1].abs().lower())
        .expect("at least one unit");
    let Some(rounded) = terms
        .iter()
        .map(|term| {
            let exact_center = term.midpoint() * scale;
            let integer = nearest_integer(&exact_center);
            ((exact_center - &integer).abs() + term.radius() * scale <= BigRational::one())
                .then_some(integer)
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    if rounded[pivot + 1].is_zero() {
        return Ok(None);
    }
    let basis: Vec<_> = rounded[1..]
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let mut row = vec![BigInt::zero(); n];
            if i != pivot {
                row[i - usize::from(i > pivot)] = BigInt::one();
            }
            row[n - 1] = v.clone();
            row
        })
        .collect();
    let radius = bound.pow(2) * (n - 1) + (bound * n + 2_u32).pow(2);
    let lattice = ReducedLattice::new(basis)?;
    if lattice.nonzero_norm_squared_lower() <= &BigRational::from_integer(&radius * 4_u32) {
        return Ok(None);
    }
    let mut shift = vec![BigInt::zero(); n];
    shift[n - 1] = rounded[0].clone();
    let candidate = lattice.nearest_plane(shift);
    if candidate.iter().map(|x| x * x).sum::<BigInt>() > radius {
        return Ok(Some(ScaleCertificate {
            scale: scale.clone(),
            exception: None,
        }));
    }
    let mut exponents = candidate[..n - 1].to_vec();
    exponents.insert(pivot, BigInt::zero());
    let product: BigInt = exponents
        .iter()
        .zip(&rounded[1..])
        .map(|(x, y)| x * y)
        .sum();
    exponents[pivot] = (&candidate[n - 1] - &rounded[0] - product) / &rounded[pivot + 1];
    Ok(Some(ScaleCertificate {
        scale: scale.clone(),
        exception: Some(exponents),
    }))
}

fn bit_log_bound(n: &BigInt) -> BigInt {
    BigInt::from(n.bits().max(1))
}

fn rational(x: i64) -> BigRational {
    BigRational::from_integer(x.into())
}
