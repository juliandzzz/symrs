//! Exact recovery of a strictly positive Gram form from a numerical candidate.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{One, Zero};
use symrs::math::solving::real_geometry::{CadLimits, sos::SosCertificate as ExactGram};
use symrs::{Polynomial, Symbol};

use crate::polynomial::{ExpansionError, PolynomialResource, Work};

use super::basis::{Terms, add_powers, terms_in};
use super::{Result, SosCertificate, SosError, new_work, validate_polynomial, validate_variables};

/// Bounds the Gram dimension and the finest dyadic rounding grid.
#[derive(Clone, Copy, Debug)]
pub struct GramRoundingLimits {
    max_dimension: usize,
    max_precision_bits: u32,
}

impl GramRoundingLimits {
    #[must_use]
    pub const fn with_max_dimension(mut self, value: usize) -> Self {
        self.max_dimension = value;
        self
    }

    #[must_use]
    pub const fn with_max_precision_bits(mut self, value: u32) -> Self {
        self.max_precision_bits = value;
        self
    }
}

impl Default for GramRoundingLimits {
    fn default() -> Self {
        Self {
            max_dimension: 32,
            max_precision_bits: 40,
        }
    }
}

/// Round the symmetric part of an approximate Gram matrix, project onto
/// `mᵀ Q m = polynomial` in the Frobenius metric, and certify `Q ≻ 0` exactly.
///
/// The basis consists of distinct monomials in `variables` order. `Ok(None)`
/// means the affine equations were infeasible on this basis or no strictly
/// positive Gram matrix was recovered within the grid limit; it does not
/// rule out a singular or strictly positive Gram certificate.
///
/// # Errors
/// Returns an error for malformed or nonfinite input or exhausted work limits.
pub fn round_gram(
    polynomial: &Polynomial,
    variables: &[Symbol],
    basis: &[Vec<u32>],
    approximate: &[Vec<f64>],
    limits: GramRoundingLimits,
) -> Result<Option<SosCertificate>> {
    let mut work = new_work();
    validate_polynomial(polynomial, &mut work)?;
    validate_variables(variables)?;
    validate_basis(polynomial, variables, basis, approximate, limits)?;
    let n = basis.len();
    work.charge(n.saturating_mul(n))?;
    let dyadic = |i: usize, j: usize| {
        Q::from_float(approximate[i][j]).ok_or(SosError::Input("nonfinite Gram entry"))
    };
    let candidate = upper_triangle(n)
        .map(|(i, j)| Ok((dyadic(i, j)? + dyadic(j, i)?) / Q::from_integer(2.into())))
        .collect::<Result<Vec<_>>>()?;
    let target = terms_in(polynomial, variables);
    let columns = upper_triangle(n).map(|(i, j)| (add_powers(&basis[i], &basis[j]), weight(i, j)));
    let Some(projection) = Projection::new(columns, &target) else {
        return Ok(None);
    };
    let certificate = projection.recover(
        variables,
        basis,
        &candidate,
        limits.max_precision_bits,
        &mut work,
    )?;
    if let Some(certificate) = &certificate {
        let expanded = certificate.expand(&mut work)?;
        assert!(super::same_polynomial(polynomial, &expanded, &mut work)?);
    }
    Ok(certificate)
}

/// In packed order a column comprises the monomial it contributes to and
/// its Frobenius multiplicity (one diagonal / two symmetric entries).
pub(super) struct Projection {
    rows: Vec<ProjectionRow>,
    size: usize,
}

struct ProjectionRow {
    indices: Vec<(usize, u32)>,
    total_weight: Q,
    target: Q,
}

impl Projection {
    pub(super) fn new(
        columns: impl IntoIterator<Item = (Vec<u32>, u32)>,
        target: &Terms,
    ) -> Option<Self> {
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        let mut size = 0;
        for (powers, weight) in columns {
            groups.entry(powers).or_default().push((size, weight));
            size += 1;
        }
        if target
            .iter()
            .any(|(powers, c)| !c.is_zero() && !groups.contains_key(powers))
        {
            return None;
        }
        let rows = groups
            .into_iter()
            .map(|(powers, indices)| ProjectionRow {
                total_weight: Q::from_integer(indices.iter().map(|&(_, w)| w).sum::<u32>().into()),
                target: target.get(&powers).cloned().unwrap_or_default(),
                indices,
            })
            .collect();
        Some(Self { rows, size })
    }

    pub(super) fn recover(
        &self,
        variables: &[Symbol],
        basis: &[Vec<u32>],
        candidate: &[Q],
        max_bits: u32,
        work: &mut Work,
    ) -> Result<Option<SosCertificate>> {
        assert_eq!(candidate.len(), self.size);
        let mut bits = 0u32;
        loop {
            work.charge(self.size)?;
            let mut rounded: Vec<_> = candidate.iter().map(|x| round_dyadic(x, bits)).collect();
            self.project(&mut rounded, work)?;
            if let Some(certificate) = factor(variables, basis, &rounded, work)?
                && certificate.weighted_squares().len() == basis.len()
            {
                return Ok(Some(certificate));
            }
            if bits == max_bits {
                return Ok(None);
            }
            bits = bits.saturating_mul(2).max(1).min(max_bits);
        }
    }

    fn project(&self, entries: &mut [Q], work: &mut Work) -> Result<()> {
        // Groups have disjoint support. In each group minimize Σ wᵢ δᵢ²
        // subject to Σ wᵢ δᵢ = target − Σ wᵢ qᵢ: all δᵢ are equal.
        work.charge(self.size.saturating_mul(2))?;
        for row in &self.rows {
            let mut residual = row.target.clone();
            for &(i, w) in &row.indices {
                residual -= &entries[i] * BigInt::from(w);
                check_bits(&residual)?;
            }
            let correction = residual / &row.total_weight;
            for &(i, _) in &row.indices {
                entries[i] += &correction;
                check_bits(&entries[i])?;
            }
        }
        Ok(())
    }
}

pub(super) fn factor(
    variables: &[Symbol],
    basis: &[Vec<u32>],
    coordinates: &[Q],
    work: &mut Work,
) -> Result<Option<SosCertificate>> {
    let n = basis.len();
    work.charge(n * n)?;
    assert_eq!(coordinates.len(), n * (n + 1) / 2);
    let mut matrix = vec![vec![Q::zero(); n]; n];
    for ((i, j), entry) in upper_triangle(n).zip(coordinates) {
        matrix[i][j] = entry.clone();
        if i != j {
            matrix[j][i] = entry.clone();
        }
    }
    let limits = CadLimits::default().with_max_sylvester_dimension(n);
    let exact = ExactGram::from_gram(variables.to_vec(), basis.to_vec(), matrix, limits)
        .map_err(SosError::Gram)?;
    Ok(exact
        .weighted_squares(limits)
        .map_err(SosError::Gram)?
        .map(|squares| SosCertificate {
            squares,
            basis_size: n,
        }))
}

pub(super) fn upper_triangle(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |i| (i..n).map(move |j| (i, j)))
}

pub(super) fn weight(i: usize, j: usize) -> u32 {
    if i == j { 1 } else { 2 }
}

pub(super) fn check_bits(value: &Q) -> Result<()> {
    if value.numer().bits().max(value.denom().bits()) > 4096 {
        return Err(ExpansionError::Limit(PolynomialResource::CoefficientBits).into());
    }
    Ok(())
}

fn validate_basis(
    polynomial: &Polynomial,
    variables: &[Symbol],
    basis: &[Vec<u32>],
    approximate: &[Vec<f64>],
    limits: GramRoundingLimits,
) -> Result<()> {
    if limits.max_precision_bits > 1074 {
        return Err(SosError::Options("max_precision_bits must be at most 1074"));
    }
    if basis.len() > limits.max_dimension {
        return Err(SosError::Input(
            "Gram basis exceeds the rounding dimension limit",
        ));
    }
    if basis.is_empty()
        || basis.len() != approximate.len()
        || approximate.iter().any(|row| row.len() != basis.len())
        || basis.iter().collect::<BTreeSet<_>>().len() != basis.len()
        || basis.iter().any(|powers| powers.len() != variables.len())
        || polynomial
            .variables()
            .iter()
            .any(|v| !variables.contains(v))
    {
        return Err(SosError::Input(
            "inconsistent Gram basis, matrix, or variables",
        ));
    }
    if basis
        .iter()
        .any(|powers| powers.iter().map(|&p| u64::from(p)).sum::<u64>() > 64)
    {
        return Err(SosError::DegreeLimit);
    }
    Ok(())
}

fn round_dyadic(value: &Q, bits: u32) -> Q {
    let grid = BigInt::one() << bits;
    let rounded = (value * &grid).round().to_integer();
    Q::new(rounded, grid)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::{n, p, pow, v};
    use symrs::Expr;

    #[test]
    fn affine_projection_uses_frobenius_multiplicities() {
        let basis = [vec![0], vec![1], vec![2]];
        let target = Terms::from([(vec![2], Q::one())]);
        let projection = Projection::new(
            upper_triangle(3).map(|(i, j)| (add_powers(&basis[i], &basis[j]), weight(i, j))),
            &target,
        )
        .unwrap();
        let mut entries = vec![Q::zero(); 6];
        entries[2] = Q::new(1.into(), 8.into());
        entries[3] = Q::new(1.into(), 2.into());
        projection.project(&mut entries, &mut new_work()).unwrap();
        assert_eq!(entries[2], Q::new(5.into(), 24.into()));
        assert_eq!(entries[3], Q::new(7.into(), 12.into()));
    }

    #[test]
    fn finer_grid_recovers_strict_ldl_after_coarse_singular_projection() {
        let p = p(Expr::add([n(1), pow(v("x"), 4)]));
        let basis = [vec![0], vec![1], vec![2]];
        let approximate = vec![
            vec![1.0, 0.0, -0.03125],
            vec![0.0, 0.0625, 0.0],
            vec![-0.03125, 0.0, 1.0],
        ];
        let limits = GramRoundingLimits::default();
        assert!(
            round_gram(
                &p,
                p.variables(),
                &basis,
                &approximate,
                limits.with_max_precision_bits(0)
            )
            .unwrap()
            .is_none()
        );
        let certificate = round_gram(&p, p.variables(), &basis, &approximate, limits)
            .unwrap()
            .unwrap();
        assert_eq!(certificate.weighted_squares().len(), 3);
        assert!(certificate.verify(&p).unwrap());
    }

    #[test]
    fn rejects_nonfinite_and_nonrepresentable_candidates() {
        let p = p(Expr::add([pow(v("x"), 2), n(1)]));
        let limits = GramRoundingLimits::default();
        assert!(
            round_gram(
                &p,
                p.variables(),
                &[vec![0], vec![1]],
                &[vec![1.0, f64::NAN], vec![0.0, 1.0]],
                limits
            )
            .is_err()
        );
        assert!(
            round_gram(&p, p.variables(), &[vec![1]], &[vec![1.0]], limits)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn larger_valid_basis_respects_the_configured_dimension() {
        let n = 33;
        let target = p(Expr::add(
            std::iter::once(Expr::integer(1))
                .chain((1..n).map(|i| pow(v("x"), 2 * u32::try_from(i).unwrap()))),
        ));
        let basis: Vec<_> = (0..n).map(|i| vec![u32::try_from(i).unwrap()]).collect();
        let mut matrix = vec![vec![0.0; n]; n];
        for (i, row) in matrix.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        let limits = GramRoundingLimits::default();
        assert!(round_gram(&target, target.variables(), &basis, &matrix, limits).is_err());
        let certificate = round_gram(
            &target,
            target.variables(),
            &basis,
            &matrix,
            limits.with_max_dimension(n),
        )
        .unwrap()
        .expect("strictly positive diagonal Gram");
        assert_eq!(certificate.weighted_squares().len(), n);
        assert!(certificate.verify(&target).unwrap());
    }

    #[test]
    fn exact_factorization_does_not_certify_an_indefinite_projection() {
        let target = p(Expr::add([pow(v("x"), 2), n(-1)]));
        let approximate = vec![vec![0.01, 0.0], vec![0.0, 1.0]];
        let result = round_gram(
            &target,
            target.variables(),
            &[vec![0], vec![1]],
            &approximate,
            GramRoundingLimits::default(),
        )
        .unwrap();
        assert!(result.is_none());
    }
}
