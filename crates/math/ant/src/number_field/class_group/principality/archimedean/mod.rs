//! Certified norm search in an ideal, using a full-rank subgroup of units.

use crate::number_field::embeddings::Embeddings;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::ball::{RealBall, linear};
use symrs_algebra::high_precision::BinaryPrecision;

use crate::number_field::lattice::integer_basis;
use crate::number_field::units::UnitGroupLimits;
use crate::number_field::{
    IntegralIdeal, NumberField, NumberFieldElement, ReducedLattice, nearest_integer,
};
use crate::{AntError, Result};

pub(super) struct Archimedean {
    embeddings: Option<Embeddings>,
    radii: Option<Vec<BigRational>>,
    unit_limits: UnitGroupLimits,
}

impl Archimedean {
    pub(super) fn new(unit_limits: UnitGroupLimits) -> Self {
        Self {
            embeddings: None,
            radii: None,
            unit_limits,
        }
    }

    pub(super) fn generator(
        &mut self,
        ideal: &IntegralIdeal,
        remaining: &mut usize,
    ) -> Result<Option<NumberFieldElement>> {
        if let Some(generator) = short_generator(ideal, ideal.hnf_basis(), remaining)? {
            return Ok(Some(generator));
        }
        let field = ideal.field();
        let embeddings = match &mut self.embeddings {
            Some(places) => places,
            slot @ None => slot.insert(Embeddings::new(field, BinaryPrecision::new(80)?)?),
        };
        if self.radii.is_none() {
            let basis = reduced_basis(ideal, embeddings, None)?;
            if let Some(generator) = short_generator(ideal, &basis, remaining)? {
                return Ok(Some(generator));
            }
            self.radii = Some(unit_radii(field, embeddings, self.unit_limits)?);
        }
        let radii = self.radii.as_deref().expect("computed unit radii");
        let basis = reduced_basis(ideal, embeddings, Some(radii))?;
        let lattice = SearchLattice::new(ideal, embeddings, basis)?;
        let widths = lattice.widths(radii)?;
        search_box(&widths, |coordinates| {
            super::charge(remaining)?;
            lattice.generator(coordinates)
        })
    }
}

fn short_generator(
    ideal: &IntegralIdeal,
    basis: &[Vec<BigInt>],
    remaining: &mut usize,
) -> Result<Option<NumberFieldElement>> {
    let target = BigRational::from_integer(ideal.norm().clone());
    let mut check = |coordinates: &[BigInt]| -> Result<Option<NumberFieldElement>> {
        super::charge(remaining)?;
        let candidate = ideal.field().integral_element(coordinates)?;
        Ok((candidate.norm()?.abs() == target).then_some(candidate))
    };
    for (i, row) in basis.iter().enumerate() {
        if let Some(generator) = check(row)? {
            return Ok(Some(generator));
        }
        for other in &basis[..i] {
            for sign in [1, -1] {
                let combination: Vec<_> =
                    row.iter().zip(other).map(|(a, b)| a + b * sign).collect();
                if let Some(generator) = check(&combination)? {
                    return Ok(Some(generator));
                }
            }
        }
    }
    Ok(None)
}

/// In the weighted log hyperplane, any independent set of rank r₁+r₂−1
/// spans over R. Round the coordinates of log|γ|−log(N)/n in this basis.
/// The resulting associate satisfies |σ(γ)| ≤ N^(1/n) ∏ max(|σu|,1/|σu|)^(1/2).
fn unit_radii(
    field: &NumberField,
    embeddings: &Embeddings,
    limits: UnitGroupLimits,
) -> Result<Vec<BigRational>> {
    let order = field.unit_ideal();
    let basis = reduced_basis(&order, embeddings, None)?;
    let lattice = SearchLattice::new(&order, embeddings, basis)?;
    let mut remaining = limits.max_candidates;
    let rank = crate::number_field::units::unit_rank(field);
    let mut basis = linear::RowBasis::new(rank);
    let mut logs = Vec::with_capacity(rank);
    let mut radius = 1_i64;
    loop {
        let found = search_box(&vec![radius; field.degree()], |coefficients| {
            if radius > 1 && coefficients.iter().all(|c| c.abs() <= radius / 2) {
                return Ok(None);
            }
            remaining = remaining
                .checked_sub(1)
                .ok_or(AntError::ResourceLimit("class group unit candidates"))?;
            let Some(unit) = lattice.generator(coefficients)? else {
                return Ok(None);
            };
            let unit_logs = embeddings.logs(&unit)?;
            if !basis.try_insert(&unit_logs[..rank])? {
                return Ok(None);
            }
            logs.push(unit_logs);
            Ok((logs.len() == rank).then_some(()))
        })?;
        if found.is_some() {
            break;
        }
        radius = radius
            .checked_mul(2)
            .ok_or(AntError::ResourceLimit("class group unit box"))?;
    }
    // Reduce the log lattice before exponentiating: equivalent, highly skew
    // fundamental parallelepipeds can have exponentially different box volumes.
    let identity: Vec<_> = integer_basis(rank, &BigInt::one()).collect();
    let precision = embeddings.precision();
    let exponents: Vec<Vec<_>> = reduce_rows(&logs, &identity, None)?
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|k| RealBall::from_integer(k, precision))
                .collect()
        })
        .collect();
    let mut radii = Vec::with_capacity(field.degree());
    for i in 0..logs[0].len() {
        let column: Vec<_> = logs.iter().map(|unit| unit[i].clone()).collect();
        let bound: BigRational = linear::matvec(&exponents, &column, precision)?
            .iter()
            .map(|log| log.abs().upper())
            .sum();
        let bound = RealBall::from_rational(&(bound / BigInt::from(2)), precision)
            .exp()?
            .upper();
        if i >= field.signature().0 {
            radii.push(bound.clone());
        }
        radii.push(bound);
    }
    Ok(radii)
}

fn reduced_basis(
    ideal: &IntegralIdeal,
    embeddings: &Embeddings,
    radii: Option<&[BigRational]>,
) -> Result<Vec<Vec<BigInt>>> {
    let embedded = ideal
        .hnf_basis()
        .iter()
        .map(|row| {
            let element = ideal.field().integral_element(row)?;
            embeddings.coordinates(&element)
        })
        .collect::<Result<Vec<_>>>()?;
    reduce_rows(&embedded, ideal.hnf_basis(), radii)
}

/// Reduce in coordinates scaled by their allowed radii, carrying the exact
/// lattice rows in extra columns. Rounding affects speed, not the span.
fn reduce_rows(
    embedded: &[Vec<RealBall>],
    basis: &[Vec<BigInt>],
    radii: Option<&[BigRational]>,
) -> Result<Vec<Vec<BigInt>>> {
    let n = embedded[0].len();
    let scale = BigInt::one() << 32_usize;
    let rows = embedded
        .iter()
        .zip(basis)
        .map(|(image, row)| {
            let mut augmented: Vec<_> = image
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let mut scaled = x.midpoint() * &scale;
                    if let Some(bounds) = radii {
                        scaled /= &bounds[i];
                    }
                    nearest_integer(&scaled)
                })
                .collect();
            augmented.extend_from_slice(row);
            augmented
        })
        .collect();
    Ok(ReducedLattice::new(rows)?
        .into_basis()
        .into_iter()
        .map(|mut row| row.split_off(n))
        .collect())
}

struct SearchLattice<'a> {
    ideal: &'a IntegralIdeal,
    basis: Vec<Vec<BigInt>>,
    images: Vec<Vec<RealBall>>,
    columns: Vec<Vec<(BigInt, BigInt)>>,
    scaled_norm: BigInt,
}

impl<'a> SearchLattice<'a> {
    fn new(
        ideal: &'a IntegralIdeal,
        embeddings: &Embeddings,
        basis: Vec<Vec<BigInt>>,
    ) -> Result<Self> {
        let field = ideal.field();
        let n = field.degree();
        let scale = BigInt::one() << 32_usize;
        let images = basis
            .iter()
            .map(|row| embeddings.coordinates(&field.integral_element(row)?))
            .collect::<Result<Vec<_>>>()?;
        // Fixed-point enclosures reject most candidates without field determinants.
        let columns = (0..n)
            .map(|j| {
                images
                    .iter()
                    .map(|row| {
                        let x = &row[j];
                        let center = nearest_integer(&(x.midpoint() * &scale));
                        let error = (x.radius() * &scale).ceil().to_integer() + 1_u32;
                        (center, error)
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            ideal,
            basis,
            images,
            columns,
            scaled_norm: ideal.norm() * scale.pow(n as u32),
        })
    }

    fn generator(&self, coefficients: &[i64]) -> Result<Option<NumberFieldElement>> {
        let field = self.ideal.field();
        let real = field.signature().0;
        let mut lower = BigInt::one();
        let mut upper = BigInt::one();
        let mut bounds = self.columns.iter().map(|column| {
            let mut center = BigInt::zero();
            let mut error = BigInt::zero();
            for ((x, e), &c) in column.iter().zip(coefficients) {
                center += x * c;
                error += e * c.unsigned_abs();
            }
            let magnitude = center.abs();
            ((&magnitude - &error).max(BigInt::zero()), magnitude + error)
        });
        for (lo, hi) in bounds.by_ref().take(real) {
            lower *= lo;
            upper *= hi;
        }
        while let Some((a, b)) = bounds.next() {
            let (c, d) = bounds
                .next()
                .expect("complex embedding has two coordinates");
            lower *= &a * &a + &c * &c;
            upper *= &b * &b + &d * &d;
        }
        if self.scaled_norm < lower || self.scaled_norm > upper {
            return Ok(None);
        }
        let mut coordinates = vec![BigInt::zero(); field.degree()];
        for (row, &c) in self.basis.iter().zip(coefficients) {
            for (dst, x) in coordinates.iter_mut().zip(row) {
                *dst += x * c;
            }
        }
        let element = field.integral_element(&coordinates)?;
        // Membership holds by construction; equal absolute norms prove equality.
        let norm = element.norm()?.abs();
        Ok((norm.is_integer() && norm.numer() == self.ideal.norm()).then_some(element))
    }

    fn widths(&self, radii: &[BigRational]) -> Result<Vec<i64>> {
        let n = self.basis.len();
        let inverse = linear::inverse(&self.images, self.images[0][0].precision())?.ok_or(
            AntError::ResourceLimit("class group embedding inverse precision"),
        )?;
        // xB = σ(γ), hence |x_j| ≤ ∑ᵢ |σᵢ(γ)| · |(B⁻¹)ᵢⱼ|.
        let norm = self.ideal.norm();
        let scale = BigInt::one() << 16_usize;
        let scaled = norm * scale.pow(n as u32);
        let root = BigRational::new((scaled - 1_u32).nth_root(n as u32) + 1_u32, scale);
        (0..n)
            .map(|j| {
                let width: BigRational = inverse
                    .iter()
                    .zip(radii)
                    .map(|(row, radius)| radius * row[j].abs().upper())
                    .sum();
                (width * &root)
                    .to_integer()
                    .to_i64()
                    .ok_or(AntError::ResourceLimit("class group generator box"))
            })
            .collect()
    }
}

/// Visit one of ±x for every nonzero point of the centered integer box.
fn search_box<T>(
    widths: &[i64],
    mut visit: impl FnMut(&[i64]) -> Result<Option<T>>,
) -> Result<Option<T>> {
    fn descend<T>(
        widths: &[i64],
        point: &mut [i64],
        i: usize,
        nonzero: bool,
        visit: &mut impl FnMut(&[i64]) -> Result<Option<T>>,
    ) -> Result<Option<T>> {
        if i == point.len() {
            return if nonzero { visit(point) } else { Ok(None) };
        }
        symrs_core::check_cancelled()?;
        for c in 0..=widths[i] {
            for x in std::iter::once(c).chain((nonzero && c != 0).then_some(-c)) {
                point[i] = x;
                if let Some(value) = descend(widths, point, i + 1, nonzero || c != 0, visit)? {
                    return Ok(Some(value));
                }
            }
        }
        Ok(None)
    }
    descend(widths, &mut vec![0; widths.len()], 0, false, &mut visit)
}
