mod hecke;

use std::cell::LazyCell;

use num_traits::Zero;
use symrs_algebra::linear::normal_forms::{
    DenseMatrix, NormalFormLimits, integer_row_hermite_form_with_limits,
};

use super::eta::delta_expansion;
use super::level::FactoredLevel;
use super::q_expansion::eisenstein_expansion;
use super::{EtaQuotient, ModularLimits, QExpansion};
use crate::elliptic::WeierstrassCurve;
use crate::elliptic::l_function::{EllipticLFunctionExt, LFunctionLimits};
use crate::{AntError, Result};

/// The congruence subgroup Γ₀(N), with dimensions for trivial Nebentypus.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Gamma0 {
    level: FactoredLevel,
    index: u64,
    cusps: u64,
    elliptic_2: u64,
    elliptic_3: u64,
    genus: u64,
}

impl Gamma0 {
    /// Factors the level and computes the index, cusp and elliptic point counts, and genus.
    ///
    /// # Errors
    /// Returns an error for level zero, a level over the configured bound, or an index
    /// not representable in u64.
    pub fn new(level: u64, limits: ModularLimits) -> Result<Self> {
        let level = FactoredLevel::new(level, limits)?;
        let prime_powers = level.prime_powers();
        let index = prime_powers
            .iter()
            .fold(u128::from(level.number()), |index, &(p, _)| {
                index / u128::from(p) * (u128::from(p) + 1)
            });
        let index = u64::try_from(index).map_err(|_| AntError::ResourceLimit("Gamma0 index"))?;
        let cusps = prime_powers
            .iter()
            .map(|&(p, power)| {
                if power % 2 == 0 {
                    p.pow(power / 2) + p.pow(power / 2 - 1)
                } else {
                    2 * p.pow(power / 2)
                }
            })
            .product();
        let elliptic_2 = elliptic_count(prime_powers, 2, 4);
        let elliptic_3 = elliptic_count(prime_powers, 3, 3);
        let genus_numerator = 12 + i128::from(index)
            - 6 * i128::from(cusps)
            - 3 * i128::from(elliptic_2)
            - 4 * i128::from(elliptic_3);
        let genus = u64::try_from(genus_numerator / 12).expect("nonnegative genus fits the index");
        Ok(Self {
            level,
            index,
            cusps,
            elliptic_2,
            elliptic_3,
            genus,
        })
    }

    /// Returns the level N.
    #[must_use]
    pub const fn level(&self) -> u64 {
        self.level.number()
    }

    /// Returns the index [SL₂(ℤ):Γ₀(N)].
    #[must_use]
    pub const fn index(&self) -> u64 {
        self.index
    }

    /// Returns the genus of the compact modular curve X₀(N).
    #[must_use]
    pub const fn genus(&self) -> u64 {
        self.genus
    }

    /// Returns the number of cusps of Γ₀(N).
    #[must_use]
    pub const fn cusp_count(&self) -> u64 {
        self.cusps
    }

    /// Computes dim Mₖ(Γ₀(N)). Odd weights give zero and weight zero gives one.
    ///
    /// # Errors
    /// Returns an error for a weight over the limit or a dimension outside usize.
    pub fn modular_dimension(&self, weight: u32, limits: ModularLimits) -> Result<usize> {
        limits.check_weight(weight)?;
        let dimension = match weight {
            0 => 1,
            2 => i128::from(self.genus) + i128::from(self.cusps) - 1,
            k if k % 2 == 1 => 0,
            k => self.cusp_dimension_unbounded(k) + i128::from(self.cusps),
        };
        usize::try_from(dimension).map_err(|_| AntError::ResourceLimit("modular forms dimension"))
    }

    /// Computes dim Sₖ(Γ₀(N)). Odd weights and weight zero give zero.
    ///
    /// # Errors
    /// Returns an error for a weight over the limit or a dimension outside usize.
    pub fn cusp_dimension(&self, weight: u32, limits: ModularLimits) -> Result<usize> {
        limits.check_weight(weight)?;
        usize::try_from(self.cusp_dimension_unbounded(weight))
            .map_err(|_| AntError::ResourceLimit("cusp forms dimension"))
    }

    /// Returns the inclusive Sturm index ⌊k [SL₂(ℤ):Γ₀(N)] / 12⌋.
    ///
    /// # Errors
    /// Returns an error for a weight over the limit or an index outside usize.
    pub fn sturm_bound(&self, weight: u32, limits: ModularLimits) -> Result<usize> {
        limits.check_weight(weight)?;
        self.sturm_index(weight)
    }

    /// Certifies ∏ η(δz)ʳ as a holomorphic form with trivial character.
    /// Each pair gives a distinct positive divisor δ of the level and its exponent r.
    /// Negative exponents are allowed.
    ///
    /// # Errors
    /// Returns an error if the factors are invalid, the weight exceeds the limit,
    /// or the eta congruence, character, or cusp-order criteria fail.
    pub fn eta_quotient(
        &self,
        factors: &[(u64, i32)],
        limits: ModularLimits,
    ) -> Result<EtaQuotient> {
        EtaQuotient::certify(&self.level, factors, limits)
    }

    /// Computes a cusp basis for level one or weight two at levels eleven and seventeen.
    /// Also returns the empty basis for a zero-dimensional cusp space at any level.
    ///
    /// # Errors
    /// Returns an error for other nonzero spaces, for zero or excessive precision,
    /// or if a nonempty basis is requested without coefficients through the Sturm index.
    pub fn cusp_basis(
        &self,
        weight: u32,
        precision: usize,
        limits: ModularLimits,
    ) -> Result<Vec<QExpansion>> {
        limits.check_precision(precision)?;
        let dimension = self.cusp_dimension(weight, limits)?;
        if dimension == 0 {
            return Ok(Vec::new());
        }
        match (self.level(), weight) {
            (1, _) => {
                self.sturm_width(weight, precision)?;
                level_one_basis(weight, precision)
            }
            (11, 2) => {
                let width = self.sturm_width(weight, precision)?;
                let eta = self.eta_quotient(&[(1, 2), (11, 2)], limits)?;
                certify_eta_rank(&[eta], precision, width)
            }
            (17, 2) => {
                self.sturm_width(weight, precision)?;
                Ok(vec![level_seventeen_newform(precision)?])
            }
            _ => Err(AntError::Unsupported(
                "no built-in cusp basis for this weight and level",
            )),
        }
    }

    /// Certifies that the supplied eta quotients are a basis of Sₖ(Γ₀(N)).
    ///
    /// The quotients must already be holomorphic cusp forms at this level and weight.
    /// Exact row rank on their Sturm truncations certifies independence; the dimension
    /// formula certifies spanning. Expansions are returned in input order.
    ///
    /// # Errors
    /// Returns an error for mismatched, dependent, or incorrectly sized candidates,
    /// inadequate precision, or exceeded work limits.
    pub fn certify_eta_cusp_basis(
        &self,
        weight: u32,
        candidates: &[EtaQuotient],
        precision: usize,
        limits: ModularLimits,
    ) -> Result<Vec<QExpansion>> {
        limits.check_precision(precision)?;
        let dimension = self.cusp_dimension(weight, limits)?;
        if candidates.len() != dimension {
            return Err(AntError::InvalidInput(
                "eta candidate count differs from the cusp space dimension",
            ));
        }
        if dimension == 0 {
            return Ok(Vec::new());
        }
        let width = self.sturm_width(weight, precision)?;
        if candidates
            .iter()
            .any(|f| f.level() != self.level() || f.weight() != weight || !f.is_cusp_form())
        {
            return Err(AntError::InvalidInput(
                "eta candidates must be cusp forms at the specified level and weight",
            ));
        }
        certify_eta_rank(candidates, precision, width)
    }

    fn cusp_dimension_unbounded(&self, weight: u32) -> i128 {
        match weight {
            0 => 0,
            2 => i128::from(self.genus),
            k if k % 2 == 1 => 0,
            k => {
                (i128::from(k) - 1) * (i128::from(self.genus) - 1)
                    + i128::from(k / 2 - 1) * i128::from(self.cusps)
                    + i128::from(k / 4) * i128::from(self.elliptic_2)
                    + i128::from(k / 3) * i128::from(self.elliptic_3)
            }
        }
    }

    fn sturm_index(&self, weight: u32) -> Result<usize> {
        usize::try_from(u128::from(weight) * u128::from(self.index) / 12)
            .map_err(|_| AntError::ResourceLimit("Sturm index"))
    }

    fn sturm_width(&self, weight: u32, precision: usize) -> Result<usize> {
        let index = self.sturm_index(weight)?;
        if precision <= index {
            return Err(AntError::InvalidInput(
                "basis precision must exceed the Sturm index",
            ));
        }
        Ok(index + 1)
    }
}

fn elliptic_count(prime_powers: &[(u64, u32)], ramified_prime: u64, modulus: u64) -> u64 {
    prime_powers
        .iter()
        .map(|&(p, e)| match () {
            () if p == ramified_prime => u64::from(e == 1),
            () if p % modulus == 1 => 2,
            () => 0,
        })
        .product()
}

fn level_seventeen_newform(precision: usize) -> Result<QExpansion> {
    // The conductor-17 curve has discriminant −17⁴ and multiplicative reduction
    // at 17. Modularity gives the normalized generator of the one-dimensional space.
    let curve = WeierstrassCurve::from_integers([1, -1, 1, -1, -14])?;
    let limits = LFunctionLimits::default().with_max_terms(precision - 1);
    let coefficients = curve.dirichlet_coefficients(precision - 1, limits)?;
    Ok(QExpansion::from_integer_series(
        std::iter::once(0)
            .chain(coefficients)
            .map(Into::into)
            .collect(),
    ))
}

fn level_one_basis(weight: u32, precision: usize) -> Result<Vec<QExpansion>> {
    let e4 = LazyCell::new(|| eisenstein_expansion(4, precision));
    let e6 = LazyCell::new(|| eisenstein_expansion(6, precision));
    let delta = delta_expansion(precision)?;
    let mut basis = Vec::new();
    // The monomials Δʲ E₄ᵃ E₆ᵇ (b ≤ 1) give distinct leading indices j ≤ Sturm.
    for j in 1..=weight / 12 {
        let residual = weight - 12 * j;
        let b = (residual % 4) / 2;
        let Some(rest) = residual.checked_sub(6 * b) else {
            continue;
        };
        let a = rest / 4;
        let mut form = delta.pow(j)?;
        if a != 0 {
            form = form.try_mul(&e4.as_ref().map_err(Clone::clone)?.pow(a)?)?;
        }
        if b != 0 {
            form = form.try_mul(e6.as_ref().map_err(Clone::clone)?)?;
        }
        basis.push(form);
    }
    Ok(basis)
}

fn certify_eta_rank(
    candidates: &[EtaQuotient],
    precision: usize,
    width: usize,
) -> Result<Vec<QExpansion>> {
    let limits = NormalFormLimits::default();
    limits
        .check_shape(candidates.len(), precision)
        .map_err(|_| AntError::ResourceLimit("Sturm matrix size"))?;
    let expansions: Vec<_> = candidates
        .iter()
        .map(|eta| eta.integer_expansion(precision))
        .collect::<Result<_>>()?;
    let matrix = DenseMatrix::new(
        expansions.len(),
        width,
        expansions
            .iter()
            .flat_map(|row| row[..width].iter().cloned())
            .collect(),
    )
    .expect("Sturm matrix has one row per candidate");
    let (hermite, _) = integer_row_hermite_form_with_limits(&matrix, limits)
        .map_err(|_| AntError::ResourceLimit("Sturm rank calculation"))?;
    if hermite
        .as_slice()
        .chunks_exact(width)
        .any(|row| row.iter().all(Zero::is_zero))
    {
        return Err(AntError::InvalidInput(
            "eta candidates are linearly dependent at the Sturm index",
        ));
    }
    Ok(expansions
        .into_iter()
        .map(QExpansion::from_integer_series)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_rational::BigRational;
    use num_traits::One;

    #[test]
    fn dimensions_include_nonsquarefree_levels_and_small_weights() {
        let limits = ModularLimits::default();
        for (n, index, cusps, genus) in [
            (1, 1, 1, 0),
            (11, 12, 2, 1),
            (25, 30, 6, 0),
            (27, 36, 6, 1),
            (36, 72, 12, 1),
            (49, 56, 8, 1),
        ] {
            let g = Gamma0::new(n, limits).unwrap();
            assert_eq!(
                (g.index(), g.cusp_count(), g.genus()),
                (index, cusps, genus)
            );
            assert_eq!(g.modular_dimension(0, limits), Ok(1));
            assert_eq!(g.modular_dimension(3, limits), Ok(0));
            assert_eq!(g.cusp_dimension(2, limits), Ok(genus as usize));
            assert_eq!(
                g.modular_dimension(2, limits),
                Ok((genus + cusps - 1) as usize)
            );
        }
        let g = Gamma0::new(1, limits).unwrap();
        for k in (0..=48).step_by(2) {
            let basis = g.cusp_basis(k, 8, limits).unwrap();
            assert_eq!(basis.len(), g.cusp_dimension(k, limits).unwrap());
            for (j, form) in basis.iter().enumerate() {
                assert!(form.coefficients()[..=j].iter().all(Zero::is_zero));
                assert_eq!(form.coefficient(j + 1), Some(&BigRational::one()));
            }
        }
    }

    #[test]
    fn level_eleven_basis_and_hecke_at_good_and_bad_primes() {
        let limits = ModularLimits::default();
        let g = Gamma0::new(11, limits).unwrap();
        assert_eq!(g.sturm_bound(2, limits), Ok(2));
        assert!(g.cusp_basis(2, 2, limits).is_err());
        let form = g.cusp_basis(2, 28, limits).unwrap().pop().unwrap();
        for (n, a) in [0, 1, -2, -1, 2, 1, 2, -2].into_iter().enumerate() {
            assert_eq!(
                form.coefficient(n),
                Some(&BigRational::from_integer(a.into()))
            );
        }
        for (p, eigenvalue) in [(2, -2), (11, 1)] {
            let transformed = g.hecke(2, p, &form, limits).unwrap();
            let scaled = form
                .truncate(transformed.precision())
                .unwrap()
                .scale(&BigRational::from_integer(eigenvalue.into()));
            assert_eq!(transformed, scaled);
        }
    }

    #[test]
    fn level_seventeen_basis_has_the_elliptic_newform() {
        let limits = ModularLimits::default();
        let level = Gamma0::new(17, limits).unwrap();
        assert_eq!(level.cusp_dimension(2, limits).unwrap(), 1);
        assert!(level.cusp_basis(2, 3, limits).is_err());
        let basis = level.cusp_basis(2, 12, limits).unwrap();
        let expected = QExpansion::from_integer_series(
            [0, 1, -1, 0, -1, -2, 0, 4, 3, -3, 2, 0]
                .into_iter()
                .map(Into::into)
                .collect(),
        );
        assert_eq!(basis, [expected]);
    }

    #[test]
    fn sturm_rank_rejects_duplicate_candidates_and_certifies_oldforms() {
        let limits = ModularLimits::default();
        let group = Gamma0::new(2, limits).unwrap();
        assert_eq!(group.cusp_dimension(12, limits), Ok(2));
        let f = group.eta_quotient(&[(1, 24)], limits).unwrap();
        let f2 = group.eta_quotient(&[(2, 24)], limits).unwrap();
        assert!(
            group
                .certify_eta_cusp_basis(12, &[f.clone(), f.clone()], 5, limits)
                .is_err()
        );
        let basis = group
            .certify_eta_cusp_basis(12, &[f, f2], 5, limits)
            .unwrap();
        assert_eq!(basis[0].coefficient(1), Some(&BigRational::one()));
        assert_eq!(basis[1].coefficient(2), Some(&BigRational::one()));
    }
}
