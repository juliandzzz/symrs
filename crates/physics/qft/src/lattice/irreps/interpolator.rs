use std::collections::BTreeMap;

use num_bigint::BigInt;
use symrs_core::Expr;

use super::exact::Exact;
use super::geometry::{CubicElement, Quaternion};
use super::{CubicGroup, IrrepError};

/// Maximum dimension accepted by the dense action and projector methods.
pub const MAX_PROJECTOR_DIMENSION: u64 = 64;

/// A local spin/parity seed with independent ordered polar spatial derivatives.
///
/// Represents `Sym^(2J)(C²) ⊗ (C³)^⊗derivatives` before equations of motion,
/// commutators, total-derivative relations, or any field-specific reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatticeInterpolator {
    twice_spin: u32,
    parity: i8,
    derivatives: u32,
    dimension: u64,
}

impl LatticeInterpolator {
    /// Set spin `twice_spin / 2`, intrinsic inversion sign, and number of ordered derivatives.
    pub fn new(twice_spin: u32, parity: i8, derivatives: u32) -> Result<Self, IrrepError> {
        if parity != -1 && parity != 1 {
            return Err(IrrepError::InvalidParity(parity));
        }
        let dimension = 3u64
            .checked_pow(derivatives)
            .and_then(|d| d.checked_mul(u64::from(twice_spin) + 1))
            .ok_or(IrrepError::DimensionOverflow)?;
        Ok(Self {
            twice_spin,
            parity,
            derivatives,
            dimension,
        })
    }

    /// Twice the local seed spin, an integer for both bosons and fermions.
    pub fn twice_spin(&self) -> u32 {
        self.twice_spin
    }

    /// Intrinsic parity of the local seed (not the total parity after derivatives).
    pub fn parity(&self) -> i8 {
        self.parity
    }

    /// Number of ordered polar spatial derivatives.
    pub fn derivatives(&self) -> u32 {
        self.derivatives
    }

    /// `(2J + 1) * 3^derivatives`, before any operator-basis quotient.
    pub fn dimension(&self) -> u64 {
        self.dimension
    }

    /// Nonzero multiplicities of all irreps of the specified cubic group.
    pub fn subduce(&self, group: &CubicGroup) -> Result<BTreeMap<&'static str, u64>, IrrepError> {
        group.validate_spin(self.twice_spin)?;
        Ok(group.decompose(|element| self.character(element)))
    }

    /// Exact action of an element in the spin monomial basis times the lexicographic
    /// `x,y,z` derivative words (derivative index varies fastest; columns are inputs).
    /// At spin J the monomials are `e0^(2J-k) e1^k` for `k = 0, ..., 2J`.
    pub fn action(&self, group: &CubicGroup, element: usize) -> Result<Vec<Vec<Expr>>, IrrepError> {
        Ok(matrix_into_expr(self.exact_action(group, element)?))
    }

    pub(super) fn exact_action(
        &self,
        group: &CubicGroup,
        element: usize,
    ) -> Result<Vec<Vec<Exact>>, IrrepError> {
        group.validate_spin(self.twice_spin)?;
        let element = group.element(element)?;
        let mut matrix = self.allocate_dense()?;
        self.add_action(&mut matrix, element, &Exact::integer(1));
        Ok(matrix)
    }

    /// Exact isotypic projector matrix in the same basis as [`Self::action`].
    /// This does not resolve multiplicity copies or normalize a CG basis.
    pub fn projector(&self, group: &CubicGroup, irrep: &str) -> Result<Vec<Vec<Expr>>, IrrepError> {
        Ok(matrix_into_expr(self.exact_projector(group, irrep)?))
    }

    pub(super) fn exact_projector(
        &self,
        group: &CubicGroup,
        irrep: &str,
    ) -> Result<Vec<Vec<Exact>>, IrrepError> {
        group.validate_spin(self.twice_spin)?;
        let terms = group.projection_terms(irrep)?;
        let mut matrix = self.allocate_dense()?;
        for (element, weight) in terms {
            if !weight.is_zero() {
                self.add_action(&mut matrix, element, &weight);
            }
        }
        Ok(matrix)
    }

    pub(super) fn character(&self, element: CubicElement) -> Exact {
        let r = element.rotation();
        let vector_trace = BigInt::from(r[0][0] + r[1][1] + r[2][2]);
        spin_character(element.q, self.twice_spin).scale(
            BigInt::from(self.inversion_factor(element)) * vector_trace.pow(self.derivatives),
            1,
        )
    }

    fn inversion_factor(&self, element: CubicElement) -> i8 {
        if element.inverted { self.parity } else { 1 }
    }

    fn allocate_dense(&self) -> Result<Vec<Vec<Exact>>, IrrepError> {
        if self.dimension > MAX_PROJECTOR_DIMENSION {
            return Err(IrrepError::DenseDimensionLimit {
                dimension: self.dimension,
            });
        }
        let size = self.dimension as usize;
        Ok(vec![vec![Exact::default(); size]; size])
    }

    fn add_action(&self, matrix: &mut [Vec<Exact>], element: CubicElement, weight: &Exact) {
        let spin_action = spin_columns(element.q, self.twice_spin as usize);
        let derivative_action = derivative_columns(element.rotation(), self.derivatives);
        let size = derivative_action.len();
        let weight = weight.scale(self.inversion_factor(element), 1);
        for (in_spin, column) in spin_action.iter().enumerate() {
            for (out_spin, value) in column
                .iter()
                .enumerate()
                .filter(|(_, value)| !value.is_zero())
            {
                let coefficient = value * &weight;
                for (in_word, &(out_word, sign)) in derivative_action.iter().enumerate() {
                    matrix[out_spin * size + out_word][in_spin * size + in_word] += if sign == 1 {
                        coefficient.clone()
                    } else {
                        coefficient.scale(-1, 1)
                    };
                }
            }
        }
    }
}

fn spin_character(q: Quaternion, twice_spin: u32) -> Exact {
    if let Some(sign) = q.central_sign() {
        return Exact::integer(i64::from(sign.pow(twice_spin)) * (i64::from(twice_spin) + 1));
    }
    // Noncentral eigenvalues are distinct roots of unity of order dividing 24;
    // their geometric-sum character is periodic in 2J with the same period.
    let t = q.twice_scalar();
    let (mut previous, mut current) = (Exact::default(), Exact::integer(1));
    for _ in 0..twice_spin % 24 {
        (previous, current) = (current.clone(), &t * &current - previous);
    }
    current
}

fn spin_columns(q: Quaternion, degree: usize) -> Vec<Vec<Exact>> {
    let [w, x, y, z] = q.coordinates();
    let minus_i = Exact::term(2, -1, 1);
    let ix = &minus_i * &x;
    let iz = &minus_i * &z;
    // Hamilton units are represented by -i times the corresponding Pauli matrices.
    let first = [w.clone() + iz.clone(), y.clone() + ix.clone()];
    let second = [ix - y, w - iz];
    let first_powers = linear_powers(&first, degree);
    let second_powers = linear_powers(&second, degree);
    (0..=degree)
        .map(|k| {
            let mut coefficients = vec![Exact::default(); degree + 1];
            for (i, a) in first_powers[degree - k]
                .iter()
                .enumerate()
                .filter(|(_, a)| !a.is_zero())
            {
                for (j, b) in second_powers[k]
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| !b.is_zero())
                {
                    coefficients[i + j] += a * b;
                }
            }
            coefficients
        })
        .collect()
}

fn linear_powers(linear: &[Exact; 2], degree: usize) -> Vec<Vec<Exact>> {
    let mut powers = vec![vec![Exact::integer(1)]];
    for n in 1..=degree {
        let mut power = vec![Exact::default(); n + 1];
        for (i, a) in powers[n - 1]
            .iter()
            .enumerate()
            .filter(|(_, a)| !a.is_zero())
        {
            power[i] += a * &linear[0];
            power[i + 1] += a * &linear[1];
        }
        powers.push(power);
    }
    powers
}

fn derivative_columns(rotation: [[i8; 3]; 3], derivatives: u32) -> Vec<(usize, i8)> {
    let axes = std::array::from_fn::<_, 3, _>(|axis| {
        rotation
            .iter()
            .enumerate()
            .find_map(|(i, row)| (row[axis] != 0).then_some((i, row[axis])))
            .expect("signed permutation")
    });
    let mut words = vec![(0, 1)];
    for _ in 0..derivatives {
        words = words
            .into_iter()
            .flat_map(|(word, sign)| {
                axes.map(|(axis, component)| (word * 3 + axis, sign * component))
            })
            .collect();
    }
    words
}

fn matrix_into_expr(matrix: Vec<Vec<Exact>>) -> Vec<Vec<Expr>> {
    matrix
        .into_iter()
        .map(|row| row.into_iter().map(Exact::into_expr).collect())
        .collect()
}
