//! Finite-dimensional Gorini–Kossakowski–Sudarshan–Lindblad generators.
//!
//! With ħ = 1, the generator is `-i[H, X] + Σ γ (J X J† - {J† J, X}/2)`.
//! Use unit-rate constructors for preweighted jumps or `with_rates` to apply
//! rates directly. Vectorization is row-major: `(row, column) -> row*d + column`.

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs::{
    Assumptions, RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, SymbolicExprMatrix,
    SymbolicMatrixError,
};
use symrs_algebra::GaussianRational;
use symrs_core::{DomainCondition, Expr};
use thiserror::Error;

mod cartesian;
mod steady;

use cartesian::Cartesian;

const MAX_DIMENSION: usize = 16;

/// An Expr-valued generator with a structurally certified Hermitian Hamiltonian.
#[derive(Clone, Debug)]
pub struct SymbolicLindbladian {
    dimension: usize,
    coefficients: Vec<Vec<Cartesian>>,
    conditions: Vec<DomainCondition>,
    assumptions: Option<Assumptions>,
}

/// A generator over exact complex rationals, with no floating-point tolerance.
#[derive(Clone, Debug)]
pub struct ExactLindbladian {
    dimension: usize,
    coefficients: Vec<Vec<GaussianRational>>,
}

/// Solution status of the trace-one stationary linear system.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExactSteadyState {
    /// The unique stationary matrix, in rows. No separate PSD test is performed.
    Unique(Vec<Vec<GaussianRational>>),
    /// The affine solution space has this many free complex coordinates.
    NonUnique { free_parameters: usize },
    /// The trace-one equations are inconsistent (not expected for a valid GKSL generator).
    Inconsistent,
}

/// Input, certification, or symbolic matrix construction errors.
#[derive(Debug, Error)]
pub enum LindbladError {
    #[error("Hilbert-space dimension {dimension} is outside 1..={MAX_DIMENSION}")]
    Dimension { dimension: usize },
    #[error("Hamiltonian must be a {dimension} by {dimension} matrix")]
    HamiltonianShape { dimension: usize },
    #[error("jump operator {index} must be a {dimension} by {dimension} matrix")]
    JumpShape { index: usize, dimension: usize },
    #[error("jump rate {index} must be a nonnegative real number")]
    InvalidRate { index: usize },
    #[error("input operator must be a {dimension} by {dimension} matrix")]
    InputShape { dimension: usize },
    #[error("Hamiltonian Hermiticity could not be established at ({row}, {column})")]
    UncertifiedHamiltonian { row: usize, column: usize },
    #[error(transparent)]
    SymbolicMatrix(#[from] SymbolicMatrixError),
}

impl SymbolicLindbladian {
    /// Constructs a generator on a Hilbert space of dimension 1 through 16 with unit rates.
    ///
    /// The Hamiltonian must equal its adjoint structurally after Cartesian
    /// decomposition with the supplied assumptions. Unknown expressions may
    /// remain under `Re` or `Im`. All results are conditional on the supplied
    /// assumptions and retain the input matrices’ domain conditions.
    ///
    /// # Errors
    /// Rejects dimensions outside the supported range, incompatible operator
    /// shapes, and Hamiltonians whose Hermiticity is not structurally established.
    pub fn new(
        hamiltonian: &SymbolicExprMatrix,
        jumps: &[SymbolicExprMatrix],
        assumptions: Option<&Assumptions>,
    ) -> Result<Self, LindbladError> {
        let one = Expr::integer(1);
        Self::from_jumps(
            hamiltonian,
            jumps.iter().map(|jump| (&one, jump)),
            assumptions,
        )
    }

    /// Constructs a generator from `(rate, jump)` pairs, scaling each entire
    /// dissipator by its rate without taking a square root.
    ///
    /// As in [`Self::new`], the result is conditional on the supplied assumptions.
    /// Nonrational rates carry a matrix-wide domain condition that the rate is
    /// real and nonnegative. This condition does not certify domain nonemptiness.
    ///
    /// # Errors
    /// In addition to the errors of [`Self::new`], rejects negative rational rates.
    pub fn with_rates(
        hamiltonian: &SymbolicExprMatrix,
        jumps: &[(Expr, SymbolicExprMatrix)],
        assumptions: Option<&Assumptions>,
    ) -> Result<Self, LindbladError> {
        Self::from_jumps(
            hamiltonian,
            jumps.iter().map(|(rate, jump)| (rate, jump)),
            assumptions,
        )
    }

    /// The row-major Liouville representation. The generator is traceless on
    /// every input and commutes with adjoints by the paired gain/loss construction.
    ///
    /// # Errors
    /// Returns an error when the result exceeds the symbolic matrix limits.
    pub fn superoperator(&self) -> Result<SymbolicExprMatrix, LindbladError> {
        let size = self.dimension * self.dimension;
        self.render(size, &self.coefficients, &[])
    }

    /// Computes `dX/dt = L(X)` without requiring X to be a density matrix.
    ///
    /// # Errors
    /// Rejects an incompatible shape or a result exceeding the symbolic matrix limits.
    pub fn apply(
        &self,
        operator: &SymbolicExprMatrix,
    ) -> Result<SymbolicExprMatrix, LindbladError> {
        require_input_shape(
            self.dimension,
            operator.shape() == (self.dimension, self.dimension),
        )?;
        let input = Cartesian::read_matrix(operator, self.assumptions.as_ref());
        let output = apply_coefficients(&self.coefficients, &input);
        self.render(self.dimension, &output, operator.domain_conditions())
    }

    fn from_jumps<'a>(
        hamiltonian: &SymbolicExprMatrix,
        jumps: impl Iterator<Item = (&'a Expr, &'a SymbolicExprMatrix)> + Clone,
        assumptions: Option<&Assumptions>,
    ) -> Result<Self, LindbladError> {
        let dimension = hamiltonian.rows();
        validate_shapes(
            dimension,
            hamiltonian.columns() == dimension,
            jumps
                .clone()
                .map(|(_, jump)| jump.shape() == (dimension, dimension)),
        )?;
        let mut conditions = hamiltonian.domain_conditions().to_vec();
        let hamiltonian = Cartesian::read_matrix(hamiltonian, assumptions);
        certify_hamiltonian(&hamiltonian)?;
        let jumps = jumps
            .enumerate()
            .map(|(index, (rate, jump))| {
                constrain_symbolic_rate(rate, index, &mut conditions)?;
                conditions.extend_from_slice(jump.domain_conditions());
                Ok((rate.clone(), Cartesian::read_matrix(jump, assumptions)))
            })
            .collect::<Result<Vec<_>, LindbladError>>()?;
        conditions.sort_unstable();
        conditions.dedup();
        Ok(Self {
            dimension,
            coefficients: assemble(&hamiltonian, &jumps),
            conditions,
            assumptions: assumptions.cloned(),
        })
    }

    fn render(
        &self,
        size: usize,
        matrix: &[Vec<Cartesian>],
        input_conditions: &[DomainCondition],
    ) -> Result<SymbolicExprMatrix, LindbladError> {
        let guard = Expr::integer(0)
            .with_conditions(self.conditions.iter().chain(input_conditions).cloned());
        let entries = matrix.iter().enumerate().flat_map(|(r, row)| {
            row.iter()
                .enumerate()
                .map(move |(c, value)| (r, c, value.to_expr()))
        });
        Ok(SymbolicExprMatrix::from_triplets(
            size,
            size,
            std::iter::once((0, 0, guard)).chain(entries),
        )?)
    }
}

impl ExactLindbladian {
    /// Constructs an exact generator from row-major operator matrices with unit rates.
    ///
    /// # Errors
    /// Rejects dimensions outside 1 through 16, incompatible operator shapes,
    /// and non-Hermitian Hamiltonians.
    pub fn new(
        hamiltonian: &[Vec<GaussianRational>],
        jumps: &[Vec<Vec<GaussianRational>>],
    ) -> Result<Self, LindbladError> {
        let one = BigRational::one();
        Self::from_jumps(
            hamiltonian,
            jumps.iter().map(|jump| (&one, jump.as_slice())),
        )
    }

    /// Constructs an exact generator from `(rate, jump)` pairs. Each rate
    /// multiplies its entire dissipator as a rational; no square root is needed.
    ///
    /// # Errors
    /// In addition to the errors of [`Self::new`], rejects negative rates and
    /// raw rational rates with zero denominators.
    pub fn with_rates(
        hamiltonian: &[Vec<GaussianRational>],
        jumps: &[(BigRational, Vec<Vec<GaussianRational>>)],
    ) -> Result<Self, LindbladError> {
        Self::from_jumps(
            hamiltonian,
            jumps.iter().map(|(rate, jump)| (rate, jump.as_slice())),
        )
    }

    /// The row-major Liouville representation.
    pub fn superoperator(&self) -> &[Vec<GaussianRational>] {
        &self.coefficients
    }

    /// Computes `dX/dt = L(X)` without requiring X to be a density matrix.
    ///
    /// # Errors
    /// Rejects a matrix not of the same shape as the Hamiltonian.
    pub fn apply(
        &self,
        operator: &[Vec<GaussianRational>],
    ) -> Result<Vec<Vec<GaussianRational>>, LindbladError> {
        require_input_shape(self.dimension, square(operator, self.dimension))?;
        Ok(apply_coefficients(&self.coefficients, operator))
    }

    /// Solves all stationary equations together with `Tr(X) = 1`.
    ///
    /// A nonunique system is reported without choosing an arbitrary free-variable
    /// assignment or a candidate physical state.
    pub fn steady_state(&self) -> ExactSteadyState {
        steady::solve(&self.coefficients, self.dimension)
    }

    fn from_jumps<'a>(
        hamiltonian: &[Vec<GaussianRational>],
        jumps: impl Iterator<Item = (&'a BigRational, &'a [Vec<GaussianRational>])> + Clone,
    ) -> Result<Self, LindbladError> {
        let dimension = hamiltonian.len();
        validate_shapes(
            dimension,
            square(hamiltonian, dimension),
            jumps.clone().map(|(_, jump)| square(jump, dimension)),
        )?;
        certify_hamiltonian(hamiltonian)?;
        let jumps = jumps
            .enumerate()
            .map(|(index, (rate, jump))| {
                let rate = GaussianRational::from_rational(rate.clone())
                    .map_err(|_| LindbladError::InvalidRate { index })?;
                if rate.real_part().is_negative() {
                    return Err(LindbladError::InvalidRate { index });
                }
                Ok((rate, jump))
            })
            .collect::<Result<Vec<_>, LindbladError>>()?;
        Ok(Self {
            dimension,
            coefficients: assemble(hamiltonian, &jumps),
        })
    }
}

fn constrain_symbolic_rate(
    rate: &Expr,
    index: usize,
    conditions: &mut Vec<DomainCondition>,
) -> Result<(), LindbladError> {
    if let Some(value) = rate.as_rational() {
        if value.is_negative() {
            return Err(LindbladError::InvalidRate { index });
        }
    } else {
        conditions.push(DomainCondition::predicate(
            RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
            [rate.clone()],
        ));
    }
    conditions.extend_from_slice(rate.domain_conditions());
    Ok(())
}

fn validate_shapes(
    dimension: usize,
    hamiltonian_square: bool,
    jump_square: impl Iterator<Item = bool>,
) -> Result<(), LindbladError> {
    if !(1..=MAX_DIMENSION).contains(&dimension) {
        return Err(LindbladError::Dimension { dimension });
    }
    if !hamiltonian_square {
        return Err(LindbladError::HamiltonianShape { dimension });
    }
    for (index, square) in jump_square.enumerate() {
        if !square {
            return Err(LindbladError::JumpShape { index, dimension });
        }
    }
    Ok(())
}

fn certify_hamiltonian<T: Scalar>(hamiltonian: &[Vec<T>]) -> Result<(), LindbladError> {
    for (row, entries) in hamiltonian.iter().enumerate() {
        for (column, entry) in entries.iter().enumerate().take(row + 1) {
            if !entry.same_value(&hamiltonian[column][row].conjugate()) {
                return Err(LindbladError::UncertifiedHamiltonian { row, column });
            }
        }
    }
    Ok(())
}

fn assemble<T: Scalar>(
    hamiltonian: &[Vec<T>],
    jumps: &[(T::Rate, impl AsRef<[Vec<T>]>)],
) -> Vec<Vec<T>> {
    let dimension = hamiltonian.len();
    let loss: Vec<Vec<T>> = (0..dimension)
        .map(|r| {
            (0..dimension)
                .map(|c| {
                    T::sum(jumps.iter().flat_map(|(rate, jump)| {
                        jump.as_ref()
                            .iter()
                            .map(move |row| row[c].mul_conj(&row[r]).weight(rate))
                    }))
                    .minus_half()
                })
                .collect()
        })
        .collect();
    let left: Vec<Vec<T>> = hamiltonian
        .iter()
        .zip(&loss)
        .map(|(h, l)| {
            h.iter()
                .zip(l)
                .map(|(h, l)| T::sum([h.minus_i(), l.clone()]))
                .collect()
        })
        .collect();

    // A = -iH - Σ γ J†J/2; the right multiplier in AX + XA† is its adjoint.
    // tr(AX + XA†) cancels tr(Σ γ JXJ†) since A + A† = -Σ γ J†J.
    let size = dimension * dimension;
    (0..size)
        .map(|out| {
            let (r, c) = (out / dimension, out % dimension);
            (0..size)
                .map(|input| {
                    let (a, b) = (input / dimension, input % dimension);
                    T::sum(
                        jumps
                            .iter()
                            .map(|(rate, jump)| {
                                let jump = jump.as_ref();
                                jump[r][a].mul_conj(&jump[c][b]).weight(rate)
                            })
                            .chain((b == c).then(|| left[r][a].clone()))
                            .chain((r == a).then(|| left[c][b].conjugate())),
                    )
                })
                .collect()
        })
        .collect()
}

fn apply_coefficients<T: Scalar>(coefficients: &[Vec<T>], operator: &[Vec<T>]) -> Vec<Vec<T>> {
    let input: Vec<_> = operator.iter().flatten().map(T::conjugate).collect();
    coefficients
        .chunks_exact(operator.len())
        .map(|block| {
            block
                .iter()
                .map(|row| T::sum(row.iter().zip(&input).map(|(a, b)| a.mul_conj(b))))
                .collect()
        })
        .collect()
}

fn require_input_shape(dimension: usize, compatible: bool) -> Result<(), LindbladError> {
    if !compatible {
        return Err(LindbladError::InputShape { dimension });
    }
    Ok(())
}

fn square<T>(matrix: &[Vec<T>], dimension: usize) -> bool {
    matrix.len() == dimension && matrix.iter().all(|row| row.len() == dimension)
}

// These are the only field operations needed to assemble and apply the same
// generator in both representations; elimination only uses Gaussian rationals.
trait Scalar: Clone {
    type Rate;

    fn sum(values: impl IntoIterator<Item = Self>) -> Self;
    fn conjugate(&self) -> Self;
    fn mul_conj(&self, other: &Self) -> Self;
    fn minus_i(&self) -> Self;
    fn minus_half(self) -> Self;
    fn weight(self, rate: &Self::Rate) -> Self;
    fn same_value(&self, other: &Self) -> bool;
}

impl Scalar for GaussianRational {
    type Rate = Self;

    fn sum(values: impl IntoIterator<Item = Self>) -> Self {
        values.into_iter().fold(Self::zero(), |a, b| a + b)
    }

    fn conjugate(&self) -> Self {
        self.conjugate()
    }

    fn mul_conj(&self, other: &Self) -> Self {
        self.clone() * other.conjugate()
    }

    fn minus_i(&self) -> Self {
        self.clone() * -Self::imaginary_unit()
    }

    fn minus_half(self) -> Self {
        -self
            .try_div(&Self::from_integer(2))
            .expect("two is nonzero")
    }

    fn weight(self, rate: &Self::Rate) -> Self {
        self * rate.clone()
    }

    fn same_value(&self, other: &Self) -> bool {
        self == other
    }
}

#[cfg(test)]
mod tests;
