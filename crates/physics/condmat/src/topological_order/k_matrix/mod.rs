//! Exact Abelian Chern–Simons lattices and their finite discriminant forms.

pub mod catalog;
mod classification;
mod lattice;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::{exp, ln, pi};
use symrs_core::{ExactConstant, Expr};

use crate::topological_order::error::{Result, TopologicalOrderError, TopologicalOrderLimits};

pub use catalog::{
    double_semion, e8_state, halperin, jain_hierarchy, laughlin, toric_code,
    twisted_zn_gauge_theory, zn_gauge_theory,
};
pub use classification::{AbelianModularData, DiscriminantGroup, LagrangianSubgroup};

/// A nondegenerate symmetric integral K-matrix, with charge and spin data.
#[derive(Clone, Debug)]
pub struct KMatrix {
    entries: Vec<Vec<BigInt>>,
    determinant: BigInt,
    inverse: Vec<Vec<BigRational>>,
    inertia: (usize, usize),
    charge: Option<Vec<BigInt>>,
    spin: Vec<BigInt>,
    dimension_limit: usize,
}

impl KMatrix {
    /// Constructs a K-matrix under the default dimension limit.
    pub fn new(entries: Vec<Vec<BigInt>>) -> Result<Self> {
        Self::with_limits(entries, TopologicalOrderLimits::default())
    }

    /// Constructs a K-matrix from machine-integer entries.
    pub fn from_i64(entries: &[&[i64]]) -> Result<Self> {
        Self::new(
            entries
                .iter()
                .map(|row| row.iter().copied().map(BigInt::from).collect())
                .collect(),
        )
    }

    /// Validates shape, symmetry, nondegeneracy and the dimension limit.
    pub fn with_limits(entries: Vec<Vec<BigInt>>, limits: TopologicalOrderLimits) -> Result<Self> {
        let n = entries.len();
        check_dimension(n, limits.max_k_matrix_dim)?;
        if entries.iter().any(|row| row.len() != n) {
            return Err(invalid_matrix("entries must form a square matrix"));
        }
        if entries.iter().enumerate().any(|(i, row)| {
            row[..i]
                .iter()
                .enumerate()
                .any(|(j, item)| *item != entries[j][i])
        }) {
            return Err(invalid_matrix("entries must form a symmetric matrix"));
        }
        let matrix = lattice::dense(&entries)?;
        let determinant = lattice::determinant(&matrix)?;
        if determinant.is_zero() {
            return Err(invalid_matrix("matrix is singular"));
        }
        let inverse = lattice::dense_rows(&lattice::inverse(&matrix)?);
        let spin = entries
            .iter()
            .enumerate()
            .map(|(i, row)| parity(&row[i]))
            .collect();
        Ok(Self {
            entries,
            determinant,
            inertia: lattice::inertia(&matrix)?,
            inverse,
            charge: None,
            spin,
            dimension_limit: limits.max_k_matrix_dim,
        })
    }

    /// Sets the electric charge vector.
    pub fn with_charge_vector(mut self, charge: Vec<BigInt>) -> Result<Self> {
        check_vector(self.dim(), &charge, "charge vector")?;
        self.charge = Some(charge);
        Ok(self)
    }

    /// Sets the electric charge vector from machine integers.
    pub fn with_charge_vector_i64(self, charge: &[i64]) -> Result<Self> {
        self.with_charge_vector(charge.iter().copied().map(BigInt::from).collect())
    }

    /// Sets the spin vector, which defaults to the diagonal taken modulo two.
    pub fn with_spin_vector(mut self, spin: Vec<BigInt>) -> Result<Self> {
        check_vector(self.dim(), &spin, "spin vector")?;
        self.spin = spin;
        Ok(self)
    }

    /// Number of lattice coordinates.
    pub fn dim(&self) -> usize {
        self.entries.len()
    }

    /// K-matrix entries in row-major order.
    pub fn entries(&self) -> &[Vec<BigInt>] {
        &self.entries
    }

    /// Electric charge vector, if specified.
    pub fn charge_vector(&self) -> Option<&[BigInt]> {
        self.charge.as_deref()
    }

    /// Spin vector in the current basis.
    pub fn spin_vector(&self) -> &[BigInt] {
        &self.spin
    }

    /// Signed determinant of the K-matrix.
    pub fn determinant(&self) -> &BigInt {
        &self.determinant
    }

    /// Ground-state degeneracy on a torus, equal to the discriminant order.
    pub fn ground_state_degeneracy_torus(&self) -> BigInt {
        self.determinant.abs()
    }

    /// Ground-state degeneracy on a closed orientable surface of the given genus.
    pub fn ground_state_degeneracy(&self, genus: u32) -> BigInt {
        self.ground_state_degeneracy_torus().pow(genus)
    }

    /// Whether all local excitations have integral spin, i.e. K has even diagonal.
    pub fn is_bosonic(&self) -> bool {
        self.entries
            .iter()
            .enumerate()
            .all(|(i, row)| !row[i].bit(0))
    }

    /// Whether an odd-spin local fermion occurs in the integral lattice.
    pub fn is_fermionic(&self) -> bool {
        !self.is_bosonic()
    }

    /// Whether the lattice has no nontrivial discriminant cosets.
    pub fn is_unimodular(&self) -> bool {
        self.determinant.magnitude().is_one()
    }

    /// Exact rational inverse of the K-matrix.
    pub fn inverse(&self) -> Vec<Vec<BigRational>> {
        self.inverse.clone()
    }

    /// Numbers of positive and negative directions and their difference.
    pub fn signature(&self) -> (usize, usize, i64) {
        let (positive, negative) = self.inertia;
        (positive, negative, positive as i64 - negative as i64)
    }

    /// Chiral central charge, equal to the signature difference.
    pub fn chiral_central_charge(&self) -> i64 {
        self.signature().2
    }

    /// Hall conductance in units of e²/h, if a charge vector was supplied.
    pub fn hall_conductance(&self) -> Option<BigRational> {
        self.charge.as_ref().map(|t| self.pairing(t, t))
    }

    /// Electric charge of an integral representative, if a charge vector was supplied.
    pub fn anyon_charge(&self, l: &[BigInt]) -> Result<Option<BigRational>> {
        check_vector(self.dim(), l, "anyon vector")?;
        Ok(self.charge.as_ref().map(|t| self.pairing(t, l)))
    }

    /// Returns ½ lᵀK⁻¹l modulo one in [0, 1).
    ///
    /// This descends to discriminant cosets for even K. For odd K, replacing l
    /// by l + Km shifts it by ½ modulo one when mᵀKm is odd.
    pub fn topological_spin(&self, l: &[BigInt]) -> Result<BigRational> {
        self.raw_self_statistics(l).map(|spin| modulo_one(&spin))
    }

    /// Returns the unreduced rational self-statistics ½ lᵀK⁻¹l.
    pub fn raw_self_statistics(&self, l: &[BigInt]) -> Result<BigRational> {
        check_vector(self.dim(), l, "anyon vector")?;
        Ok(self.pairing(l, l) / BigInt::from(2))
    }

    /// Exchange phase of the given representative; see [`Self::topological_spin`].
    pub fn exchange_phase(&self, l: &[BigInt]) -> Result<Expr> {
        Ok(root_of_unity(&self.topological_spin(l)?))
    }

    /// Returns the mutual pairing l₁ᵀK⁻¹l₂ modulo one in [0, 1).
    pub fn mutual_statistics(&self, l1: &[BigInt], l2: &[BigInt]) -> Result<BigRational> {
        check_vector(self.dim(), l1, "first anyon vector")?;
        check_vector(self.dim(), l2, "second anyon vector")?;
        Ok(modulo_one(&self.pairing(l1, l2)))
    }

    /// Mutual braiding phase of two discriminant classes.
    pub fn braiding_phase(&self, l1: &[BigInt], l2: &[BigInt]) -> Result<Expr> {
        Ok(root_of_unity(&self.mutual_statistics(l1, l2)?))
    }

    /// Topological entanglement entropy ½ ln(|det K|).
    pub fn topological_entanglement_entropy(&self) -> Expr {
        let order = self.ground_state_degeneracy_torus();
        let root = order.sqrt();
        if order.is_one() {
            Expr::integer(0)
        } else if &root * &root == order {
            ln(Expr::integer(root))
        } else {
            Expr::rational(1, 2).expect("nonzero constant denominator") * ln(Expr::integer(order))
        }
    }

    /// Block-diagonal direct sum, with charge data only if both factors supply it.
    /// The stricter of the two dimension limits applies to the result.
    pub fn stack(&self, other: &Self) -> Result<Self> {
        let dimension_limit = self.dimension_limit.min(other.dimension_limit);
        let n = self.dim() + other.dim();
        check_dimension(n, dimension_limit)?;
        let entries = lattice::direct_sum(&self.entries, &other.entries);
        let inverse = lattice::direct_sum(&self.inverse, &other.inverse);
        let charge = self
            .charge
            .as_ref()
            .zip(other.charge.as_ref())
            .map(|(a, b)| a.iter().chain(b).cloned().collect());
        let spin = self.spin.iter().chain(&other.spin).cloned().collect();
        Ok(Self {
            entries,
            inverse,
            determinant: &self.determinant * &other.determinant,
            inertia: (
                self.inertia.0 + other.inertia.0,
                self.inertia.1 + other.inertia.1,
            ),
            charge,
            spin,
            dimension_limit,
        })
    }

    /// Applies K ↦ WᵀKW for a unimodular integral W and transforms charge and spin.
    /// The transformed spin vector is reduced componentwise modulo two.
    pub fn apply_gl_z_transform(&self, w: &[Vec<BigInt>]) -> Result<Self> {
        let entries = self.congruent_entries(w)?;
        let limits = TopologicalOrderLimits::default().with_max_k_matrix_dim(self.dimension_limit);
        let mut transformed = Self::with_limits(entries, limits)?;
        transformed.charge = self
            .charge
            .as_ref()
            .map(|t| lattice::transpose_action(w, t));
        transformed.spin = lattice::transpose_action(w, &self.spin)
            .iter()
            .map(parity)
            .collect();
        Ok(transformed)
    }

    /// Checks the supplied unimodular congruence of the two matrices, ignoring decorations.
    pub fn verify_congruence(&self, other: &Self, w: &[Vec<BigInt>]) -> Result<bool> {
        Ok(self.congruent_entries(w)? == other.entries)
    }

    fn congruent_entries(&self, w: &[Vec<BigInt>]) -> Result<Vec<Vec<BigInt>>> {
        if w.len() != self.dim() || w.iter().any(|row| row.len() != self.dim()) {
            return Err(invalid_matrix(
                "basis transform must be square with the K-matrix dimension",
            ));
        }
        if !lattice::determinant(&lattice::dense(w)?)?
            .magnitude()
            .is_one()
        {
            return Err(invalid_matrix("basis transform must be unimodular"));
        }
        lattice::congruence(&self.entries, w)
    }

    fn pairing(&self, l1: &[BigInt], l2: &[BigInt]) -> BigRational {
        self.inverse
            .iter()
            .zip(l1)
            .filter(|(_, x)| !x.is_zero())
            .map(|(row, x)| {
                row.iter()
                    .zip(l2)
                    .filter(|(_, y)| !y.is_zero())
                    .map(|(q, y)| q * y)
                    .sum::<BigRational>()
                    * x
            })
            .sum()
    }
}

fn check_dimension(n: usize, limit: usize) -> Result<()> {
    if n == 0 {
        return Err(invalid_matrix("matrix dimension must be positive"));
    }
    if n > limit {
        return Err(TopologicalOrderError::LimitExceeded {
            resource: "max_k_matrix_dim",
            limit,
        });
    }
    Ok(())
}

fn check_vector(n: usize, vector: &[BigInt], name: &str) -> Result<()> {
    if vector.len() != n {
        return Err(invalid_matrix(format!(
            "{name} has length {}, expected {n}",
            vector.len()
        )));
    }
    Ok(())
}

fn invalid_matrix(detail: impl Into<String>) -> TopologicalOrderError {
    TopologicalOrderError::InvalidKMatrix {
        detail: detail.into(),
    }
}

fn algebra_failure(error: impl std::fmt::Display) -> TopologicalOrderError {
    TopologicalOrderError::AlgebraFailure {
        detail: error.to_string(),
    }
}

fn parity(value: &BigInt) -> BigInt {
    BigInt::from(u8::from(value.bit(0)))
}

fn positive_remainder(value: &BigInt, modulus: &BigInt) -> BigInt {
    let remainder = value % modulus;
    if remainder.is_negative() {
        remainder + modulus
    } else {
        remainder
    }
}

fn modulo_one(value: &BigRational) -> BigRational {
    BigRational::new(
        positive_remainder(value.numer(), value.denom()),
        value.denom().clone(),
    )
}

fn root_of_unity(turns: &BigRational) -> Expr {
    let turns = modulo_one(turns);
    if turns.is_zero() {
        return Expr::integer(1);
    }
    let imaginary = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let two = BigInt::from(2);
    let half_turns = &turns * &two;
    if half_turns.is_one() {
        Expr::integer(-1)
    } else if half_turns.denom() == &two {
        if half_turns.numer().is_one() {
            imaginary
        } else {
            Expr::integer(-1) * imaginary
        }
    } else {
        let angle = if half_turns > BigRational::one() {
            half_turns - two
        } else {
            half_turns
        };
        exp(Expr::from_normalized_rational(angle) * pi() * imaginary)
    }
}

#[cfg(test)]
mod tests;
