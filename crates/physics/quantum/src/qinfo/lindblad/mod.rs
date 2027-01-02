//! Finite-dimensional Gorini–Kossakowski–Sudarshan–Lindblad generators.
//!
//! With ħ = 1, the generator is `-i[H, X] + Σ γ (J X J† - {J† J, X}/2)`.
//! Use unit-rate constructors for preweighted jumps or `with_rates` to apply
//! rates directly. Vectorization is row-major: `(row, column) -> row*d + column`.

use std::collections::{BTreeMap, TryReserveError};
use std::convert::Infallible;

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs::math::{RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, SymbolicMatrixError};
use symrs::{Assumptions, SymbolicExprMatrix};
use symrs_algebra::GaussianRational;
use symrs_algebra::linear::exact_field::FieldError;
use symrs_core::{Cancelled, DomainCondition, Expr, check_cancelled};
use thiserror::Error;

mod cartesian;
mod steady;

use cartesian::Cartesian;

/// An Expr-valued generator with a structurally certified Hermitian Hamiltonian.
#[derive(Clone, Debug)]
pub struct SymbolicLindbladian {
    dimension: usize,
    coefficients: Entries<Cartesian>,
    conditions: Vec<DomainCondition>,
    assumptions: Option<Assumptions>,
}

/// A generator over exact complex rationals, with no floating-point tolerance.
#[derive(Clone, Debug)]
pub struct ExactLindbladian {
    dimension: usize,
    coefficients: Entries<GaussianRational>,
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
    #[error("Hilbert-space dimension must be positive, got {dimension}")]
    Dimension { dimension: usize },
    #[error("Lindblad workspace size overflows or exceeds 1 GiB")]
    Storage,
    #[error(transparent)]
    Allocation(#[from] TryReserveError),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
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
    #[error(transparent)]
    Elimination(#[from] FieldError<Infallible>),
}

impl SymbolicLindbladian {
    /// Constructs a generator on a nonempty Hilbert space with unit rates.
    ///
    /// The Hamiltonian must equal its adjoint structurally after Cartesian
    /// decomposition with the supplied assumptions. Unknown expressions may
    /// remain under `Re` or `Im`. All results are conditional on the supplied
    /// assumptions and retain the input matrices’ domain conditions.
    ///
    /// # Errors
    /// Rejects empty or unaddressable spaces, incompatible operator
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
        let input = Cartesian::read_matrix(operator, self.assumptions.as_ref())?;
        let output = apply_coefficients(self.dimension, &self.coefficients, &input)?;
        self.render(self.dimension, &output, operator.domain_conditions())
    }

    /// Returns the unique trace-one stationary matrix over the rational-function field.
    /// Pivot conditions are retained; specializations on which they fail are not classified.
    /// This does not perform an independent positive-semidefiniteness test.
    ///
    /// # Errors
    /// Rejects inconsistent or underdetermined systems, unsupported scalar expressions,
    /// and systems exceeding the symbolic matrix work limits.
    pub fn steady_state(&self) -> Result<SymbolicExprMatrix, LindbladError> {
        steady::solve_symbolic(&self.coefficients, self.dimension, &self.conditions)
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
        let mut conditions = Vec::new();
        conditions.try_reserve(hamiltonian.domain_conditions().len())?;
        conditions.extend_from_slice(hamiltonian.domain_conditions());
        let hamiltonian = Cartesian::read_matrix(hamiltonian, assumptions)?;
        let jumps = jumps.enumerate().map(|(index, (rate, jump))| {
            check_cancelled()?;
            constrain_symbolic_rate(rate, index, &mut conditions)?;
            conditions.try_reserve(jump.domain_conditions().len())?;
            conditions.extend_from_slice(jump.domain_conditions());
            Ok((rate.clone(), Cartesian::read_matrix(jump, assumptions)?))
        });
        let coefficients = assemble(dimension, hamiltonian, jumps)?;
        conditions.sort_unstable();
        conditions.dedup();
        Ok(Self {
            dimension,
            coefficients,
            conditions,
            assumptions: assumptions.cloned(),
        })
    }

    fn render(
        &self,
        size: usize,
        matrix: &Entries<Cartesian>,
        input_conditions: &[DomainCondition],
    ) -> Result<SymbolicExprMatrix, LindbladError> {
        let guard = Expr::integer(0)
            .with_conditions(self.conditions.iter().chain(input_conditions).cloned());
        let entries = matrix
            .iter()
            .map(|(&(r, c), value)| (r, c, value.to_expr()));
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
    /// Rejects empty or unaddressable spaces, incompatible operator shapes,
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

    /// Materializes the dense row-major Liouville representation.
    ///
    /// # Errors
    /// Returns an error if the d⁴ cells cannot be allocated safely or work is cancelled.
    pub fn superoperator(&self) -> Result<Vec<Vec<GaussianRational>>, LindbladError> {
        dense(self.dimension * self.dimension, &self.coefficients)
    }

    /// Computes `dX/dt = L(X)` without requiring X to be a density matrix.
    ///
    /// # Errors
    /// Rejects incompatible shapes, unavailable workspace and cancelled computations.
    pub fn apply(
        &self,
        operator: &[Vec<GaussianRational>],
    ) -> Result<Vec<Vec<GaussianRational>>, LindbladError> {
        require_input_shape(self.dimension, square(operator, self.dimension))?;
        let input = exact_entries(operator)?;
        let output = apply_coefficients(self.dimension, &self.coefficients, &input)?;
        dense(self.dimension, &output)
    }

    /// Solves all stationary equations together with `Tr(X) = 1`.
    ///
    /// A nonunique system is reported without choosing an arbitrary free-variable
    /// assignment or a candidate physical state.
    ///
    /// # Errors
    /// Returns an error if the active system cannot be allocated safely or work is cancelled.
    pub fn steady_state(&self) -> Result<ExactSteadyState, LindbladError> {
        steady::solve_exact(&self.coefficients, self.dimension)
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
        let hamiltonian = exact_entries(hamiltonian)?;
        let jumps = jumps.enumerate().map(|(index, (rate, jump))| {
            check_cancelled()?;
            let rate = GaussianRational::from_rational(rate.clone())
                .map_err(|_| LindbladError::InvalidRate { index })?;
            if rate.real_part().is_negative() {
                return Err(LindbladError::InvalidRate { index });
            }
            Ok((rate, exact_entries(jump)?))
        });
        Ok(Self {
            dimension,
            coefficients: assemble(dimension, hamiltonian, jumps)?,
        })
    }
}

fn constrain_symbolic_rate(
    rate: &Expr,
    index: usize,
    conditions: &mut Vec<DomainCondition>,
) -> Result<(), LindbladError> {
    conditions.try_reserve(rate.domain_conditions().len() + 1)?;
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
    check_cancelled()?;
    if dimension == 0 {
        return Err(LindbladError::Dimension { dimension });
    }
    if !hamiltonian_square {
        return Err(LindbladError::HamiltonianShape { dimension });
    }
    dimension
        .checked_mul(dimension)
        .ok_or(LindbladError::Storage)?;
    for (index, square) in jump_square.enumerate() {
        check_cancelled()?;
        if !square {
            return Err(LindbladError::JumpShape { index, dimension });
        }
    }
    Ok(())
}

type Entries<T> = BTreeMap<(usize, usize), T>;

fn assemble<T: Scalar>(
    dimension: usize,
    mut left: Entries<T>,
    jumps: impl Iterator<Item = Result<(T::Rate, Entries<T>), LindbladError>>,
) -> Result<Entries<T>, LindbladError> {
    let zero = T::sum([]);
    for (&(row, column), entry) in &left {
        check_cancelled()?;
        let dual = left.get(&(column, row)).unwrap_or(&zero);
        if !entry.same_value(&dual.conjugate()) {
            return Err(LindbladError::UncertifiedHamiltonian { row, column });
        }
    }
    for value in left.values_mut() {
        check_cancelled()?;
        *value = value.minus_i();
    }

    // J[r,a] conj(J[c,b]) contributes to (J X J†)[r,c] from X[a,b].
    // When r=c that same product contributes to (J† J)[b,a].
    let mut coefficients = Entries::new();
    for jump in jumps {
        let (rate, jump) = jump?;
        for (&(r, a), ja) in &jump {
            for (&(c, b), jb) in &jump {
                check_cancelled()?;
                let gain = ja.mul_conj(jb).weight(&rate);
                if r == c {
                    accumulate(&mut left, (b, a), gain.clone().minus_half())?;
                }
                accumulate(
                    &mut coefficients,
                    (r * dimension + c, a * dimension + b),
                    gain,
                )?;
            }
        }
    }

    // A = -iH - Σ γ J†J/2; add AX + XA† without expanding identity factors.
    for ((i, j), value) in left {
        let dual = value.conjugate();
        for k in 0..dimension {
            check_cancelled()?;
            accumulate(
                &mut coefficients,
                (i * dimension + k, j * dimension + k),
                value.clone(),
            )?;
            accumulate(
                &mut coefficients,
                (k * dimension + i, k * dimension + j),
                dual.clone(),
            )?;
        }
    }
    Ok(coefficients)
}

fn apply_coefficients<T: Scalar>(
    d: usize,
    coefficients: &Entries<T>,
    input: &Entries<T>,
) -> Result<Entries<T>, LindbladError> {
    check_cancelled()?;
    let mut output = Entries::new();
    for (&(out, source), coefficient) in coefficients {
        check_cancelled()?;
        if let Some(value) = input.get(&(source / d, source % d)) {
            accumulate(
                &mut output,
                (out / d, out % d),
                coefficient.mul_conj(&value.conjugate()),
            )?;
        }
    }
    Ok(output)
}

fn accumulate<T: Scalar>(
    entries: &mut Entries<T>,
    index: (usize, usize),
    value: T,
) -> Result<(), LindbladError> {
    if value.is_zero() {
        return Ok(());
    }
    let value = match entries.remove(&index) {
        Some(previous) => T::sum([previous, value]),
        None => value,
    };
    if !value.is_zero() {
        check_storage::<((usize, usize), T)>(entries.len() + 1, 1)?;
        entries.insert(index, value);
    }
    Ok(())
}

// As in SymbolicExprMatrix, guard actual workspace bytes, not Hilbert dimension:
// a successful reservation alone does not protect an overcommitting allocator.
fn check_storage<T>(rows: usize, columns: usize) -> Result<usize, LindbladError> {
    rows.checked_mul(columns)
        .filter(|cells| {
            cells
                .checked_mul(size_of::<T>())
                .is_some_and(|bytes| bytes <= 1 << 30)
        })
        .ok_or(LindbladError::Storage)
}

fn exact_entries(
    matrix: &[Vec<GaussianRational>],
) -> Result<Entries<GaussianRational>, LindbladError> {
    let mut entries = Entries::new();
    for (row, values) in matrix.iter().enumerate() {
        check_cancelled()?;
        for (column, value) in values.iter().enumerate() {
            if !value.is_zero() {
                accumulate(&mut entries, (row, column), value.clone())?;
            }
        }
    }
    Ok(entries)
}

fn dense<T: Scalar>(size: usize, entries: &Entries<T>) -> Result<Vec<Vec<T>>, LindbladError> {
    check_cancelled()?;
    check_storage::<T>(size, size)?;
    let mut rows = Vec::new();
    rows.try_reserve_exact(size)?;
    let zero = T::sum([]);
    for _ in 0..size {
        check_cancelled()?;
        let mut row = Vec::new();
        row.try_reserve_exact(size)?;
        row.resize(size, zero.clone());
        rows.push(row);
    }
    for (&(row, column), value) in entries {
        check_cancelled()?;
        rows[row][column] = value.clone();
    }
    Ok(rows)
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

    fn is_zero(&self) -> bool;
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

    fn is_zero(&self) -> bool {
        self.is_zero()
    }

    fn sum(values: impl IntoIterator<Item = Self>) -> Self {
        values
            .into_iter()
            .reduce(|a, b| a + b)
            .unwrap_or_else(Self::zero)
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
mod tests {
    use symrs::Predicate;
    use symrs::simplification::complex_conjugate;
    use symrs_core::ExactConstant;

    use super::*;

    #[test]
    fn driven_damped_qubit_has_the_exact_optical_bloch_fixed_point() {
        let half = gaussian((1, 2), (0, 1));
        let h = vec![vec![zero(), half.clone()], vec![half, zero()]];
        let jump = vec![vec![zero(), GaussianRational::one()], vec![zero(), zero()]];
        let generator = ExactLindbladian::new(&h, &[jump]).unwrap();
        let coherence = gaussian((0, 1), (1, 3));
        let rho = vec![
            vec![gaussian((2, 3), (0, 1)), coherence.clone()],
            vec![coherence.conjugate(), gaussian((1, 3), (0, 1))],
        ];

        assert_eq!(generator.apply(&rho).unwrap(), vec![vec![zero(); 2]; 2]);
        assert_eq!(
            generator.steady_state().unwrap(),
            ExactSteadyState::Unique(rho)
        );
        assert_trace_and_adjoint_preservation(&generator.superoperator().unwrap(), 2);
    }

    #[test]
    fn weighted_jump_with_rate_three_needs_no_exact_square_root() {
        let half = gaussian((1, 2), (0, 1));
        let h = vec![vec![zero(), half.clone()], vec![half, zero()]];
        let jump = vec![vec![zero(), GaussianRational::one()], vec![zero(), zero()]];
        let symbolic = SymbolicLindbladian::with_rates(
            &to_symbolic(&h),
            &[(Expr::integer(3), to_symbolic(&jump))],
            None,
        )
        .unwrap();
        let generator =
            ExactLindbladian::with_rates(&h, &[(BigRational::from_integer(3.into()), jump)])
                .unwrap();
        let coherence = gaussian((0, 1), (3, 11));
        let rho = vec![
            vec![gaussian((10, 11), (0, 1)), coherence.clone()],
            vec![coherence.conjugate(), gaussian((1, 11), (0, 1))],
        ];

        assert_eq!(generator.apply(&rho).unwrap(), vec![vec![zero(); 2]; 2]);
        assert_eq!(symbolic.steady_state().unwrap(), to_symbolic(&rho));
        assert_eq!(
            generator.steady_state().unwrap(),
            ExactSteadyState::Unique(rho)
        );
        assert_eq!(
            symbolic.superoperator().unwrap(),
            to_symbolic(&generator.superoperator().unwrap())
        );
        assert_trace_and_adjoint_preservation(&generator.superoperator().unwrap(), 2);
    }

    #[test]
    fn symbolic_excitation_and_decay_have_a_unique_guarded_stationary_state() {
        use symrs::RationalFunction;

        let zero = Expr::integer(0);
        let one = Expr::integer(1);
        let up = Expr::symbol("u");
        let down = Expr::symbol("d");
        let h = SymbolicExprMatrix::zeros(2, 2).unwrap();
        let excitation = symbolic([[zero.clone(), zero.clone()], [one.clone(), zero.clone()]]);
        let decay = symbolic([[zero.clone(), one], [zero.clone(), zero]]);
        let mut assumptions = Assumptions::new();
        for rate in [&up, &down] {
            assumptions
                .assume(Predicate::positive(rate.clone()), true)
                .unwrap();
        }
        let generator = SymbolicLindbladian::with_rates(
            &h,
            &[(up.clone(), excitation), (down.clone(), decay)],
            Some(&assumptions),
        )
        .unwrap();
        let state = generator.steady_state().unwrap();
        let total = Expr::add([up.clone(), down.clone()]);
        let reciprocal = Expr::pow(total, -1).unwrap();
        for (i, rate) in [down, up].into_iter().enumerate() {
            let actual = state.entry(i, i).unwrap();
            let expected = Expr::mul([rate.clone(), reciprocal.clone()]);
            assert_eq!(
                RationalFunction::from_expr_algebraic(&actual).unwrap(),
                RationalFunction::from_expr_algebraic(&expected).unwrap(),
            );
            let domain =
                DomainCondition::predicate(RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [rate]);
            assert!(state.domain_conditions().contains(&domain));
        }
        assert!(state.entry(0, 1).unwrap().is_zero());
        assert!(state.entry(1, 0).unwrap().is_zero());
        assert!(
            RationalFunction::from_expr_algebraic(&state.trace().unwrap())
                .unwrap()
                .is_one()
        );
        for (_, _, residual) in generator.apply(&state).unwrap().iter_stored() {
            assert!(
                RationalFunction::from_expr_algebraic(residual)
                    .unwrap()
                    .is_zero()
            );
        }
        let zero_generator = SymbolicLindbladian::new(&h, &[], None).unwrap();
        assert!(matches!(
            zero_generator.steady_state(),
            Err(LindbladError::SymbolicMatrix(
                SymbolicMatrixError::Underdetermined
            )),
        ));
    }

    #[test]
    fn symbolic_rate_is_guarded_and_retained_through_cancellation() {
        let rate = Expr::symbol("gamma");
        let condition =
            DomainCondition::predicate(RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [rate.clone()]);
        let h = SymbolicExprMatrix::zeros(2, 2).unwrap();
        let jump = symbolic([
            [Expr::integer(0), Expr::integer(1)],
            [Expr::integer(0), Expr::integer(0)],
        ]);
        let generator = SymbolicLindbladian::with_rates(&h, &[(rate.clone(), jump)], None).unwrap();
        let excited = symbolic([
            [Expr::integer(0), Expr::integer(0)],
            [Expr::integer(0), Expr::integer(1)],
        ]);
        let derivative = generator.apply(&excited).unwrap();
        assert_eq!(derivative.entry(0, 0).unwrap().without_conditions(), rate);
        assert_eq!(
            derivative.trace().unwrap().without_conditions(),
            Expr::integer(0)
        );
        assert!(derivative.domain_conditions().contains(&condition));
        assert_trace_and_adjoint_preservation(&dense(4, &generator.coefficients).unwrap(), 2);

        let zero_generator =
            SymbolicLindbladian::with_rates(&h, &[(rate, h.clone())], None).unwrap();
        let zero_output = zero_generator.apply(&excited).unwrap();
        assert_eq!(zero_output.stored_entries(), 0);
        assert_eq!(zero_output.domain_conditions(), &[condition]);
    }

    #[test]
    fn unit_and_zero_rates_work_and_invalid_supplied_rates_are_rejected() {
        let h = vec![vec![zero(); 2]; 2];
        let jump = vec![vec![zero(), GaussianRational::one()], vec![zero(), zero()]];
        let implicit = ExactLindbladian::new(&h, std::slice::from_ref(&jump)).unwrap();
        let explicit =
            ExactLindbladian::with_rates(&h, &[(BigRational::one(), jump.clone())]).unwrap();
        let zero_rate = ExactLindbladian::with_rates(
            &h,
            &[(BigRational::from_integer(0.into()), jump.clone())],
        )
        .unwrap();
        assert_eq!(
            implicit.superoperator().unwrap(),
            explicit.superoperator().unwrap()
        );
        assert_eq!(
            zero_rate.steady_state().unwrap(),
            ExactSteadyState::NonUnique { free_parameters: 3 }
        );

        for rate in [
            BigRational::new_raw(1.into(), (-2).into()),
            BigRational::new_raw(1.into(), 0.into()),
        ] {
            let result = ExactLindbladian::with_rates(
                &h,
                &[(BigRational::one(), jump.clone()), (rate, jump.clone())],
            );
            assert!(matches!(
                result,
                Err(LindbladError::InvalidRate { index: 1 })
            ));
        }
        let h = to_symbolic(&h);
        let jump = to_symbolic(&jump);
        let result = SymbolicLindbladian::with_rates(&h, &[(Expr::integer(-1), jump)], None);
        assert!(matches!(
            result,
            Err(LindbladError::InvalidRate { index: 0 })
        ));
    }

    #[test]
    fn degenerate_generators_report_affine_freedom() {
        let h = vec![vec![zero(); 2]; 2];
        let jumps = [vec![
            vec![GaussianRational::one(), zero()],
            vec![zero(), GaussianRational::from_integer(-1)],
        ]];
        let dephasing = ExactLindbladian::new(&h, &jumps).unwrap();
        let zero_generator = ExactLindbladian::new(&h, &[]).unwrap();
        let one_level = ExactLindbladian::new(&[vec![zero()]], &[]).unwrap();

        assert_eq!(
            dephasing.steady_state().unwrap(),
            ExactSteadyState::NonUnique { free_parameters: 1 }
        );
        assert_eq!(
            zero_generator.steady_state().unwrap(),
            ExactSteadyState::NonUnique { free_parameters: 3 }
        );
        assert_eq!(
            one_level.steady_state().unwrap(),
            ExactSteadyState::Unique(vec![vec![GaussianRational::one()]])
        );
    }

    #[test]
    fn imaginary_hamiltonian_obeys_row_major_action_on_an_off_diagonal_unit() {
        let i = GaussianRational::imaginary_unit();
        let h = vec![vec![zero(), -i.clone()], vec![i, zero()]];
        let generator = ExactLindbladian::new(&h, &[]).unwrap();
        let matrix_unit = vec![vec![zero(), GaussianRational::one()], vec![zero(), zero()]];
        let derivative = vec![
            vec![GaussianRational::from_integer(-1), zero()],
            vec![zero(), GaussianRational::one()],
        ];
        assert_eq!(generator.apply(&matrix_unit).unwrap(), derivative);
        for (row, value) in generator
            .superoperator()
            .unwrap()
            .iter()
            .zip(derivative.into_iter().flatten())
        {
            assert_eq!(row[1], value);
        }
    }

    #[test]
    fn real_parameter_assumption_certifies_the_hamiltonian_and_applies_to_inputs() {
        let parameter = Expr::symbol("omega");
        let mut assumptions = Assumptions::new();
        assumptions
            .assume(Predicate::NonNegative(parameter.clone()), true)
            .unwrap();
        let h = symbolic([
            [parameter.clone(), Expr::integer(0)],
            [Expr::integer(0), Expr::integer(0)],
        ]);
        let generator = SymbolicLindbladian::new(&h, &[], Some(&assumptions)).unwrap();
        let x = symbolic([
            [Expr::integer(0), parameter.clone()],
            [Expr::integer(0), Expr::integer(0)],
        ]);
        let derivative = generator.apply(&x).unwrap();
        let expected = Expr::mul([
            Expr::integer(-1),
            Expr::exact_constant(ExactConstant::ImaginaryUnit),
            Expr::pow(parameter, 2).unwrap(),
        ]);
        assert_eq!(derivative.entry(0, 1).unwrap(), expected);
        assert_eq!(derivative.stored_entries(), 1);
    }

    #[test]
    fn symbolic_jump_uses_absolute_square_and_preserves_trace_and_adjoint() {
        let amplitude = Expr::symbol("a");
        let x = Expr::symbol("x");
        let z = Expr::apply("Re", [Expr::symbol("z")]);
        let h = symbolic([
            [z, x.clone()],
            [complex_conjugate(&x, None), Expr::integer(0)],
        ]);
        let jump = symbolic([
            [Expr::integer(0), amplitude.clone()],
            [Expr::integer(0), Expr::integer(0)],
        ]);
        let second_jump = symbolic([
            [x, amplitude.clone()],
            [Expr::integer(1), amplitude.clone()],
        ]);
        let generator = SymbolicLindbladian::new(&h, &[jump.clone(), second_jump], None).unwrap();
        assert_trace_and_adjoint_preservation(&dense(4, &generator.coefficients).unwrap(), 2);

        let h = SymbolicExprMatrix::zeros(2, 2).unwrap();
        let damp = SymbolicLindbladian::new(&h, &[jump], None).unwrap();
        let excited = symbolic([
            [Expr::integer(0), Expr::integer(0)],
            [Expr::integer(0), Expr::integer(1)],
        ]);
        let derivative = damp.apply(&excited).unwrap();
        let re = Expr::apply("Re", [amplitude.clone()]);
        let im = Expr::apply("Im", [amplitude]);
        let rate = Expr::add([Expr::pow(re, 2).unwrap(), Expr::pow(im, 2).unwrap()]);
        assert_eq!(derivative.entry(0, 0).unwrap(), rate);
        assert_eq!(
            Expr::add([
                derivative.entry(0, 0).unwrap(),
                derivative.entry(1, 1).unwrap()
            ]),
            Expr::integer(0)
        );
        assert_eq!(derivative.stored_entries(), 2);
    }

    #[test]
    fn symbolic_and_exact_agree_on_complex_liouville_coefficients() {
        let g = |r: i64, i: i64| gaussian((r, 1), (i, 1));
        let h = vec![vec![g(2, 0), g(1, -3)], vec![g(1, 3), g(-1, 0)]];
        let jump = vec![vec![g(1, -1), g(2, 1)], vec![g(-1, 1), g(1, 1)]];
        let symbolic =
            SymbolicLindbladian::new(&to_symbolic(&h), &[to_symbolic(&jump)], None).unwrap();
        let exact = ExactLindbladian::new(&h, std::slice::from_ref(&jump)).unwrap();
        let exact_superoperator = to_symbolic(&exact.superoperator().unwrap());
        assert_eq!(symbolic.superoperator().unwrap(), exact_superoperator);
        assert_eq!(
            symbolic.apply(&to_symbolic(&jump)).unwrap(),
            to_symbolic(&exact.apply(&jump).unwrap())
        );
    }

    #[test]
    fn source_domains_survive_even_when_the_generator_or_input_vanishes() {
        let h_guard = DomainCondition::NonZero(Expr::symbol("h"));
        let j_guard = DomainCondition::NonZero(Expr::symbol("j"));
        let x_guard = DomainCondition::NonZero(Expr::symbol("x"));
        let h = symbolic([[Expr::integer(0).with_domain_condition(h_guard.clone())]]);
        let jump = symbolic([[Expr::integer(2).with_domain_condition(j_guard.clone())]]);
        let x = symbolic([[Expr::integer(0).with_domain_condition(x_guard.clone())]]);
        let generator = SymbolicLindbladian::new(&h, &[jump], None).unwrap();
        let matrix = generator.superoperator().unwrap();
        let output = generator.apply(&x).unwrap();
        assert_eq!(matrix.stored_entries(), 0);
        assert_eq!(
            matrix.domain_conditions(),
            &[h_guard.clone(), j_guard.clone()]
        );
        assert_eq!(output.stored_entries(), 0);
        assert_eq!(output.domain_conditions(), &[h_guard, j_guard, x_guard]);
    }

    #[test]
    fn large_nonadjacent_complex_jumps_use_row_major_gain_and_loss() {
        for (n, a, b, c, e) in [(17, 0, 16, 5, 2), (23, 18, 3, 21, 12)] {
            let mut h = vec![vec![zero(); n]; n];
            let mut jump = h.clone();
            let mut x = h.clone();
            let mut expected = h.clone();
            h[b][b] = GaussianRational::from_integer(5);
            h[e][e] = GaussianRational::from_integer(2);
            jump[a][b] = GaussianRational::one();
            jump[c][e] = GaussianRational::imaginary_unit();
            x[b][e] = GaussianRational::one();
            expected[a][c] = gaussian((0, 1), (-2, 1));
            expected[b][e] = gaussian((-2, 1), (-3, 1));
            let exact = ExactLindbladian::with_rates(
                &h,
                &[(BigRational::from_integer(2.into()), jump.clone())],
            )
            .unwrap();
            assert_eq!(exact.apply(&x).unwrap(), expected);
            assert_eq!(
                exact.superoperator().unwrap()[a * n + c][b * n + e],
                expected[a][c]
            );
            let symbolic = SymbolicLindbladian::with_rates(
                &to_symbolic(&h),
                &[(Expr::integer(2), to_symbolic(&jump))],
                None,
            )
            .unwrap();
            assert_eq!(
                symbolic.apply(&to_symbolic(&x)).unwrap(),
                to_symbolic(&expected)
            );
        }
    }

    #[test]
    fn large_symbolic_transitions_store_only_the_supported_liouville_modes() {
        for (n, from, to) in [(128, 127, 0), (257, 33, 224)] {
            let h = SymbolicExprMatrix::zeros(n, n).unwrap();
            let jump =
                SymbolicExprMatrix::from_triplets(n, n, [(to, from, Expr::integer(1))]).unwrap();
            let rate = Expr::symbol("gamma");
            let generator =
                SymbolicLindbladian::with_rates(&h, &[(rate.clone(), jump)], None).unwrap();
            let matrix = generator.superoperator().unwrap();
            assert_eq!(matrix.shape(), (n * n, n * n));
            assert_eq!(matrix.stored_entries(), 2 * n);
            let input =
                SymbolicExprMatrix::from_triplets(n, n, [(from, from, Expr::integer(1))]).unwrap();
            let result = generator.apply(&input).unwrap();
            assert_eq!(result.stored_entries(), 2);
            assert_eq!(result.entry(to, to).unwrap().without_conditions(), rate);
            assert!(result.trace().unwrap().is_zero());
            assert!(!result.domain_conditions().is_empty());
        }
    }

    #[test]
    fn spontaneous_decay_to_a_permuted_level_has_a_unique_stationary_projector() {
        let n = 17;
        let target = 11;
        let h = vec![vec![zero(); n]; n];
        let mut ground = h.clone();
        ground[target][target] = GaussianRational::one();
        let jumps: Vec<_> = (0..n)
            .filter(|&j| j != target)
            .map(|j| {
                let mut jump = h.clone();
                jump[target][j] = GaussianRational::one();
                jump
            })
            .collect();
        let symbolic_jumps: Vec<_> = jumps.iter().map(|j| to_symbolic(j)).collect();
        let symbolic = SymbolicLindbladian::new(&to_symbolic(&h), &symbolic_jumps, None).unwrap();
        let exact = ExactLindbladian::new(&h, &jumps).unwrap();
        assert_eq!(symbolic.steady_state().unwrap(), to_symbolic(&ground));
        assert_eq!(
            exact.steady_state().unwrap(),
            ExactSteadyState::Unique(ground)
        );
    }

    #[test]
    fn large_exact_transitions_apply_and_solve_without_a_dense_superoperator() {
        for (n, from, to) in [(64, 15, 33), (128, 127, 0)] {
            let h = vec![vec![zero(); n]; n];
            let mut jump = h.clone();
            jump[to][from] = GaussianRational::imaginary_unit();
            let generator = ExactLindbladian::new(&h, &[jump]).unwrap();
            let mut excited = h.clone();
            excited[from][from] = GaussianRational::one();
            let mut expected = h;
            expected[from][from] = GaussianRational::from_integer(-1);
            expected[to][to] = GaussianRational::one();
            assert_eq!(generator.apply(&excited).unwrap(), expected);
            // Stationary matrices are supported on the complement of the source level.
            assert_eq!(
                generator.steady_state().unwrap(),
                ExactSteadyState::NonUnique {
                    free_parameters: (n - 1) * (n - 1) - 1,
                }
            );
            assert!(matches!(
                generator.superoperator(),
                Err(LindbladError::Storage)
            ));
        }
    }

    #[test]
    fn generator_operations_are_cancellable() {
        let small = vec![vec![zero(); 3]; 3];
        let matrix = to_symbolic(&small);
        let exact = ExactLindbladian::new(&small, &[]).unwrap();
        let symbolic = SymbolicLindbladian::new(&matrix, &[], None).unwrap();
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(
                ExactLindbladian::new(&small, &[]),
                Err(LindbladError::Cancelled(_))
            ));
            assert!(matches!(
                SymbolicLindbladian::new(&matrix, &[], None),
                Err(LindbladError::Cancelled(_))
            ));
            assert!(matches!(
                exact.superoperator(),
                Err(LindbladError::Cancelled(_))
            ));
            assert!(matches!(
                exact.apply(&small),
                Err(LindbladError::Cancelled(_))
            ));
            assert!(matches!(
                symbolic.apply(&matrix),
                Err(LindbladError::Cancelled(_))
            ));
            assert!(matches!(
                symbolic.steady_state(),
                Err(LindbladError::Cancelled(_))
            ));
        });
    }

    #[test]
    fn rejects_nonhermitian_or_undecidable_hamiltonians_and_bad_shapes() {
        let i = GaussianRational::imaginary_unit();
        assert!(matches!(
            ExactLindbladian::new(&[vec![i]], &[]),
            Err(LindbladError::UncertifiedHamiltonian { row: 0, column: 0 })
        ));
        let h = symbolic([[Expr::symbol("unknown")]]);
        assert!(matches!(
            SymbolicLindbladian::new(&h, &[], None),
            Err(LindbladError::UncertifiedHamiltonian { row: 0, column: 0 })
        ));
        assert!(matches!(
            ExactLindbladian::new(&[], &[]),
            Err(LindbladError::Dimension { dimension: 0 })
        ));
        assert!(matches!(
            ExactLindbladian::new(&[vec![]], &[]),
            Err(LindbladError::HamiltonianShape { dimension: 1 })
        ));
        assert!(matches!(
            ExactLindbladian::new(&[vec![zero()]], &[vec![]]),
            Err(LindbladError::JumpShape {
                index: 0,
                dimension: 1
            })
        ));
        let generator = ExactLindbladian::new(&[vec![zero()]], &[]).unwrap();
        assert!(matches!(
            generator.apply(&[]),
            Err(LindbladError::InputShape { dimension: 1 })
        ));
    }

    fn assert_trace_and_adjoint_preservation<T: Scalar + std::fmt::Debug>(
        coefficients: &[Vec<T>],
        dimension: usize,
    ) {
        let zero = T::sum([]);
        let transpose = |index: usize| (index % dimension) * dimension + index / dimension;
        for input in 0..coefficients.len() {
            let trace =
                T::sum((0..dimension).map(|d| coefficients[d * (dimension + 1)][input].clone()));
            assert!(
                trace.same_value(&zero),
                "trace on matrix unit {input}: {trace:?}"
            );
            for (out, row) in coefficients.iter().enumerate() {
                let adjoint = coefficients[transpose(out)][transpose(input)].conjugate();
                assert!(
                    row[input].same_value(&adjoint),
                    "adjoint symmetry at {out},{input}: {:?} vs {adjoint:?}",
                    row[input]
                );
            }
        }
    }

    fn symbolic<const N: usize>(rows: [[Expr; N]; N]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(rows.into_iter().map(Vec::from).collect()).unwrap()
    }

    fn to_symbolic(rows: &[Vec<GaussianRational>]) -> SymbolicExprMatrix {
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        SymbolicExprMatrix::from_rows(
            rows.iter()
                .map(|row| {
                    row.iter()
                        .map(|v| {
                            let re = Expr::from_normalized_rational(v.real_part().clone());
                            let im = Expr::from_normalized_rational(v.imaginary_part().clone());
                            Expr::add([re, Expr::mul([i.clone(), im])])
                        })
                        .collect()
                })
                .collect(),
        )
        .unwrap()
    }

    fn gaussian(real: (i64, i64), imaginary: (i64, i64)) -> GaussianRational {
        GaussianRational::new(
            num_rational::BigRational::new(real.0.into(), real.1.into()),
            num_rational::BigRational::new(imaginary.0.into(), imaginary.1.into()),
        )
        .unwrap()
    }

    fn zero() -> GaussianRational {
        GaussianRational::zero()
    }
}
