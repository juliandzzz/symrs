//! Exact modular symbols for Γ₀(N) with trivial character in even weight.
//!
//! Symbols are represented by `[g, P] = {g(0), g(∞)} ⊗ gP`, with `g` in
//! SL₂(ℤ) and `P` in the symmetric power of degree `weight - 2`. The positive
//! eigenspace of reflection on the cuspidal symbols has the dimension of the
//! holomorphic cusp forms. Matrices act on row coordinates throughout.

mod geometry;
mod hecke;
mod linear;
mod newforms;
mod projective;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::normal_forms::{DenseMatrix, NormalFormLimits};

pub use newforms::NewformComponent;

use super::ModularLimits;
use super::level::FactoredLevel;
use crate::{AntError, Result};
use geometry::{Matrix, R, R2, REFLECTION, S, TRANSLATION};
use linear::{Quotient, Subspace, check_shape, from_rows};
use projective::ProjectiveLine;

/// The eigenspace selected for the reflection `z ↦ −conj(z)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModularSymbolSign {
    /// Do not impose a reflection relation.
    Full,
    /// The positive eigenspace, normalized to the dimension of holomorphic cusp forms.
    Plus,
    /// The negative eigenspace.
    Minus,
}

/// Deterministic work bounds for exact modular symbols and Hecke operators.
#[derive(Clone, Copy, Debug)]
pub struct ModularSymbolLimits {
    max_generators: usize,
    max_weight: u32,
    max_hecke_prime: u64,
    normal_forms: NormalFormLimits,
}

impl Default for ModularSymbolLimits {
    fn default() -> Self {
        Self {
            max_generators: 512,
            max_weight: 24,
            max_hecke_prime: 257,
            normal_forms: NormalFormLimits::default(),
        }
    }
}

impl ModularSymbolLimits {
    /// Caps the number of generators before imposing the Manin relations.
    #[must_use]
    pub const fn with_max_generators(mut self, limit: usize) -> Self {
        self.max_generators = limit;
        self
    }

    /// Caps the even weight, and hence the degree of the coefficient module.
    #[must_use]
    pub const fn with_max_weight(mut self, limit: u32) -> Self {
        self.max_weight = limit;
        self
    }

    /// Caps the prime index before enumerating Heilbronn matrices.
    #[must_use]
    pub const fn with_max_hecke_prime(mut self, limit: u64) -> Self {
        self.max_hecke_prime = limit;
        self
    }

    /// Sets the limits for exact matrix reductions.
    #[must_use]
    pub const fn with_normal_forms(mut self, limits: NormalFormLimits) -> Self {
        self.normal_forms = limits;
        self
    }
}

/// A Manin quotient, with its boundary map and cuspidal subspace.
#[derive(Clone, Debug)]
pub struct ModularSymbols {
    level: FactoredLevel,
    sign: ModularSymbolSign,
    degree: usize,
    limits: ModularSymbolLimits,
    line: ProjectiveLine,
    quotient: Quotient,
    boundary: DenseMatrix<BigRational>,
    cusps: Vec<[u64; 2]>,
    cuspidal: Subspace,
}

impl ModularSymbols {
    /// Constructs the exact rational Manin quotient and takes the kernel of its boundary.
    ///
    /// # Errors
    /// Returns an error for level zero, weights other than even integers ≥ 2,
    /// or a construction exceeding the configured limits.
    pub fn new(
        level: u64,
        weight: u32,
        sign: ModularSymbolSign,
        limits: ModularSymbolLimits,
    ) -> Result<Self> {
        if weight < 2 || !weight.is_multiple_of(2) {
            return Err(AntError::InvalidInput(
                "modular symbols require even weight at least two",
            ));
        }
        if weight > limits.max_weight {
            return Err(AntError::ResourceLimit("modular-symbol weight"));
        }
        let degree = (weight - 2) as usize;
        let max_cosets = limits.max_generators / (degree + 1);
        let max_level = u64::try_from(max_cosets).unwrap_or(u64::MAX);
        let level = FactoredLevel::new(level, ModularLimits::default().with_max_level(max_level))?;
        let line = ProjectiveLine::new(&level, max_cosets)?;
        let generators = line.len() * (degree + 1);
        check_shape(limits.normal_forms, generators.div_ceil(2), generators)?;
        let presentation = Presentation::new(&line, degree);
        let relations = presentation.relations(sign, limits.normal_forms)?;
        let quotient = Quotient::new(relations, limits.normal_forms)?;
        let (boundary, cusp_reps) =
            presentation.boundary(sign, quotient.generators(), limits.normal_forms)?;
        let cusps = cusp_reps
            .into_iter()
            .map(|rep| line.residues(rep))
            .collect();
        let cuspidal = Subspace::kernel(&boundary, limits.normal_forms)?;
        Ok(Self {
            level,
            sign,
            degree,
            limits,
            line,
            quotient,
            boundary,
            cusps,
            cuspidal,
        })
    }

    /// Returns the dimension of the relative modular-symbol quotient.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.boundary.rows()
    }

    /// Gives a projected Manin symbol with bottom row `(c,d)` and polynomial
    /// `X^x_power Y^(weight − 2 − x_power)` in quotient coordinates.
    ///
    /// # Errors
    /// Returns an error for a nonprimitive row modulo the level or an out-of-range exponent.
    pub fn manin_coordinates(&self, c: u64, d: u64, x_power: usize) -> Result<Vec<BigRational>> {
        let coset = self
            .line
            .index([c, d])
            .ok_or(AntError::InvalidInput("nonprimitive Manin row"))?;
        if x_power > self.degree {
            return Err(AntError::InvalidInput(
                "Manin monomial exponent exceeds weight minus two",
            ));
        }
        let mut coefficients = self.zero_chain();
        coefficients[coset * self.width() + x_power] = BigInt::one();
        Ok(self.quotient.reduce(coefficients))
    }

    /// Matrix of the boundary from quotient coordinates to cusp coordinates of the chosen sign.
    #[must_use]
    pub const fn boundary_matrix(&self) -> &DenseMatrix<BigRational> {
        &self.boundary
    }

    /// Labels the columns of the boundary matrix. A bottom row `[c,d]` represents
    /// the cusp `g(∞)` of any SL₂(ℤ) lift `g` of that row modulo the level.
    /// For a reflection sign, only the surviving orbit representatives appear.
    #[must_use]
    pub fn cusp_representatives(&self) -> &[[u64; 2]] {
        &self.cusps
    }

    /// A basis of the cuspidal subspace, one row per vector in quotient coordinates.
    #[must_use]
    pub const fn cuspidal_basis(&self) -> &DenseMatrix<BigRational> {
        self.cuspidal.basis()
    }

    fn map_quotient(
        &self,
        target: &Self,
        mut image: impl FnMut(usize, usize, &mut [BigInt]),
    ) -> DenseMatrix<BigRational> {
        let rows = self.quotient.generators().map(|generator| {
            let mut chain = target.zero_chain();
            image(
                generator / self.width(),
                generator % self.width(),
                &mut chain,
            );
            target.quotient.reduce(chain)
        });
        from_rows(self.dimension(), target.dimension(), rows)
    }

    fn zero_chain(&self) -> Vec<BigInt> {
        vec![BigInt::zero(); self.line.len() * self.width()]
    }

    const fn width(&self) -> usize {
        self.degree + 1
    }
}

struct Presentation {
    degree: usize,
    s: Vec<usize>,
    r: Vec<usize>,
    t: Vec<usize>,
    j: Vec<usize>,
}

impl Presentation {
    fn new(line: &ProjectiveLine, degree: usize) -> Self {
        let action = |entries| {
            let matrix = Matrix::new(entries);
            (0..line.len())
                .map(|i| {
                    line.integral_index(matrix.right_row(line.residues(i)))
                        .expect("unimodular action preserves primitive rows")
                })
                .collect()
        };
        Self {
            degree,
            s: action(S),
            r: action(R),
            t: action(TRANSLATION),
            j: action(REFLECTION),
        }
    }

    fn relations(
        &self,
        sign: ModularSymbolSign,
        limits: NormalFormLimits,
    ) -> Result<DenseMatrix<BigInt>> {
        let width = self.degree + 1;
        let count = self.s.len() * width;
        let s_reps = (0..self.s.len()).filter(|&i| i <= self.s[i]);
        let r_reps = (0..self.r.len()).filter(|&i| i <= self.r[i].min(self.r[self.r[i]]));
        let j_reps =
            (0..self.j.len()).filter(|&i| i <= self.j[i] && sign != ModularSymbolSign::Full);
        let relation_rows =
            s_reps.clone().count() + r_reps.clone().count() + j_reps.clone().count();
        let relation_rows = relation_rows
            .checked_mul(width)
            .ok_or(AntError::ResourceLimit("Manin relations"))?;
        check_shape(limits, relation_rows, count)?;
        check_shape(limits, relation_rows, relation_rows)?;
        let s = Matrix::new(S).adjugate().symmetric_power(self.degree);
        let r = Matrix::new(R).adjugate().symmetric_power(self.degree);
        let r2 = Matrix::new(R2).adjugate().symmetric_power(self.degree);
        let mut relations = Vec::with_capacity(relation_rows);
        for i in s_reps {
            for (monomial, transform) in s.iter().enumerate() {
                let mut row = vec![BigInt::zero(); count];
                row[i * width + monomial] = BigInt::one();
                add_polynomial(&mut row, self.s[i] * width, transform);
                relations.push(row);
            }
        }
        for i in r_reps {
            for (monomial, (first, second)) in r.iter().zip(&r2).enumerate() {
                let mut row = vec![BigInt::zero(); count];
                row[i * width + monomial] = BigInt::one();
                add_polynomial(&mut row, self.r[i] * width, first);
                add_polynomial(&mut row, self.r[self.r[i]] * width, second);
                relations.push(row);
            }
        }
        for i in j_reps {
            for monomial in 0..width {
                let mut row = vec![BigInt::zero(); count];
                row[i * width + monomial] = BigInt::one();
                let same_sign = monomial.is_multiple_of(2) == (sign == ModularSymbolSign::Plus);
                row[self.j[i] * width + monomial] += if same_sign { -1 } else { 1 };
                relations.push(row);
            }
        }
        Ok(from_rows(relation_rows, count, relations))
    }

    fn boundary(
        &self,
        sign: ModularSymbolSign,
        generators: impl ExactSizeIterator<Item = usize>,
        limits: NormalFormLimits,
    ) -> Result<(DenseMatrix<BigRational>, Vec<usize>)> {
        let (cusps, representatives) = self.cusp_coordinates(sign);
        let count = representatives.len();
        let width = self.degree + 1;
        let generators_count = generators.len();
        check_shape(limits, generators_count, count)?;
        let rows = generators.map(|generator| {
            let (coset, monomial) = (generator / width, generator % width);
            let mut row = vec![BigRational::zero(); count];
            // At g∞ (respectively g0), unipotent coinvariants retain only Yʷ (Xʷ).
            if monomial == 0
                && let Some((cusp, scale)) = cusps[coset]
            {
                row[cusp] += BigInt::from(scale);
            }
            if monomial == self.degree
                && let Some((cusp, scale)) = cusps[self.s[coset]]
            {
                row[cusp] -= BigInt::from(scale);
            }
            row
        });
        Ok((from_rows(generators_count, count, rows), representatives))
    }

    fn cusp_coordinates(&self, sign: ModularSymbolSign) -> (Vec<Option<(usize, i8)>>, Vec<usize>) {
        let mut reps = vec![usize::MAX; self.t.len()];
        for start in 0..reps.len() {
            let mut coset = start;
            while reps[coset] == usize::MAX {
                reps[coset] = start;
                coset = self.t[coset];
            }
        }
        let mut signed = vec![None; reps.len()];
        let mut representatives = Vec::new();
        for (start, &rep) in reps.iter().enumerate() {
            if start != rep {
                continue;
            }
            let count = representatives.len();
            if sign == ModularSymbolSign::Full {
                signed[rep] = Some((count, 1));
            } else {
                let reflected = reps[self.j[rep]];
                if reflected < rep || (reflected == rep && sign == ModularSymbolSign::Minus) {
                    continue;
                }
                signed[reflected] = Some((
                    count,
                    if sign == ModularSymbolSign::Plus {
                        1
                    } else {
                        -1
                    },
                ));
                signed[rep] = Some((count, 1));
            }
            representatives.push(rep);
        }
        (
            reps.into_iter().map(|rep| signed[rep]).collect(),
            representatives,
        )
    }
}

fn add_polynomial(chain: &mut [BigInt], offset: usize, polynomial: &[BigInt]) {
    for (coefficient, term) in chain[offset..].iter_mut().zip(polynomial) {
        *coefficient += term;
    }
}

#[cfg(test)]
mod tests;
