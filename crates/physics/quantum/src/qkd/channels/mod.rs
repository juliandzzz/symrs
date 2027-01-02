//! Exact finite-dimensional states and completely positive Kraus maps.
//!
//! Complex values are supplied as real and imaginary `Expr` components. Components
//! may contain real formal symbols, rational arithmetic, positive integer powers,
//! positive half-integer powers, and real sine and cosine. Results are exact on the
//! joint domain of their expression guards. Certification uses canonical
//! arithmetic and trigonometric identities, not a general symbolic decision procedure.

use std::collections::TryReserveError;
use std::sync::Arc;

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs::SymbolicExprMatrix;
use symrs::math::{REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, SymbolicMatrixError};
use symrs_core::{Cancelled, DomainCondition, Expr, ExprError, ExprView, check_cancelled};
use thiserror::Error;

/// Errors in constructing, verifying, or evaluating an exact state or map.
#[derive(Debug, Error)]
pub enum ChannelError {
    #[error("dimension must be positive, got {0}")]
    Dimension(usize),
    #[error("expected shape {expected:?}, got {actual:?}")]
    Shape {
        expected: (usize, usize),
        actual: (usize, usize),
    },
    #[error("expected state dimension {expected}, got {actual}")]
    StateDimension { expected: usize, actual: usize },
    #[error("subsystem dimensions must be positive and multiply to the state dimension")]
    TensorDimensions,
    #[error("invalid or repeated traced subsystem index {0}")]
    TracedSubsystem(usize),
    #[error("probability must be in [0, 1]")]
    ProbabilityOutOfRange,
    #[error("unsupported real scalar expression")]
    UnsupportedScalar,
    #[error("state trace or squared norm is not one")]
    NotNormalized,
    #[error("could not establish that the state trace or squared norm is one")]
    NormalizationUndecidable,
    #[error("at least one Kraus operator is required")]
    EmptyKrausMap,
    #[error("Kraus map is not trace preserving")]
    NotTracePreserving,
    #[error("trace preservation is undecidable by exact canonical arithmetic")]
    TracePreservationUndecidable,
    #[error("channel workspace dimensions overflow addressable storage")]
    SizeOverflow,
    #[error(transparent)]
    Allocation(#[from] TryReserveError),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

/// Result of comparing `Σ K† K` with the input-space identity on the map domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TracePreservation {
    /// All residual components reduce to rational zero.
    Preserving,
    /// At least one residual component reduces to a nonzero rational.
    NotPreserving,
    /// No concrete mismatch was found, but a residual did not reduce to a rational.
    Undecidable,
}

/// An exact probability. Nonrational probabilities carry a real closed-unit-interval guard.
#[derive(Clone, Debug)]
pub struct Probability(Expr);

/// A normalized complex ket in computational basis order.
#[derive(Clone, Debug)]
pub struct PureState(Arc<ComplexMatrix>);

/// A positive semidefinite, unit-trace complex matrix.
#[derive(Clone, Debug)]
pub struct DensityMatrix {
    data: Arc<ComplexMatrix>,
    form: Form,
}

#[derive(Clone, Copy, Debug)]
enum Form {
    Factor,
    Explicit,
}

/// A completely positive map represented by equal-shaped Kraus operators.
#[derive(Clone, Debug)]
pub struct KrausMap {
    operators: Box<[ComplexMatrix]>,
    preservation: TracePreservation,
    conditions: Box<[DomainCondition]>,
}

impl Probability {
    /// Validates a rational probability or constrains a supported real expression to `[0, 1]`.
    /// A guard is a domain restriction, not a proof of the range or of domain nonemptiness.
    pub fn new(value: Expr) -> Result<Self, ChannelError> {
        check_scalar(&value)?;
        let value = match recollect_product(&value) {
            Some(normalized) => checked(normalized)?,
            None => value,
        };
        if let Some(rational) = value.as_rational() {
            if rational.is_negative() || rational > &BigRational::one() {
                return Err(ChannelError::ProbabilityOutOfRange);
            }
            return Ok(Self(value));
        }
        let condition =
            DomainCondition::predicate(REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE, [value.clone()]);
        Ok(Self(checked(value.with_domain_condition(condition))?))
    }
}

impl PureState {
    /// Constructs a ket from `(real, imaginary)` amplitudes whose squared norm is exactly one.
    pub fn new(amplitudes: &[(Expr, Expr)]) -> Result<Self, ChannelError> {
        let rows = amplitudes.len();
        let real = amplitudes
            .iter()
            .enumerate()
            .map(|(r, (x, _))| (r, 0, x.clone()));
        let imag = amplitudes
            .iter()
            .enumerate()
            .map(|(r, (_, y))| (r, 0, y.clone()));
        let factor = ComplexMatrix::from_input(
            SymbolicExprMatrix::from_triplets(rows, 1, real)?,
            SymbolicExprMatrix::from_triplets(rows, 1, imag)?,
        )?;
        factor.check_normalized()?;
        Ok(Self(Arc::new(factor)))
    }

    /// Returns the dimension of the state space.
    pub fn dimension(&self) -> usize {
        self.0.real.rows()
    }
}

impl DensityMatrix {
    /// Forms the projector `|ψ⟩⟨ψ|` of a normalized ket.
    pub fn from_pure(ket: &PureState) -> Result<Self, ChannelError> {
        check_cancelled()?;
        Ok(Self {
            data: Arc::clone(&ket.0),
            form: Form::Factor,
        })
    }

    /// Forms `F F†` from real and imaginary parts of a rectangular factor `F`.
    /// The sum of squared magnitudes of its entries must be exactly one.
    pub fn from_factor(
        real: SymbolicExprMatrix,
        imag: SymbolicExprMatrix,
    ) -> Result<Self, ChannelError> {
        let factor = ComplexMatrix::from_input(real, imag)?;
        factor.check_normalized()?;
        Self::gram(factor)
    }

    /// Returns the two-qubit Werner state `p |ψ⁻⟩⟨ψ⁻| + (1−p) I₄/4`.
    /// Here `|ψ⁻⟩ = (|01⟩ − |10⟩)/√2`, and `p ∈ [0, 1]` is the singlet weight.
    pub fn werner(p: &Probability) -> Result<Self, ChannelError> {
        let base = scale(&p.complement()?, 1, 4)?;
        let singlet = scale(&p.0, 1, 2)?;
        let middle = checked(Expr::add([base.clone(), singlet.clone()]))?;
        let off_diagonal = scale(&singlet, -1, 1)?;
        Ok(Self::explicit(ComplexMatrix::fixed::<4>(|r, c| {
            Ok(Complex::real(match (r, c) {
                (0, 0) | (3, 3) => base.clone(),
                (1, 1) | (2, 2) => middle.clone(),
                (1, 2) | (2, 1) => off_diagonal.clone(),
                _ => Expr::integer(0),
            }))
        })?))
    }

    /// Returns the dimension of the state space.
    pub fn dimension(&self) -> usize {
        self.data.real.rows()
    }

    /// Returns a computational-basis entry as `(real, imaginary)`, with the state domain attached.
    pub fn entry(&self, row: usize, column: usize) -> Result<(Expr, Expr), ChannelError> {
        check_cancelled()?;
        let dimension = self.dimension();
        if row >= dimension || column >= dimension {
            return Err(SymbolicMatrixError::EntryOutOfBounds {
                row,
                column,
                rows: dimension,
                columns: dimension,
            }
            .into());
        }
        let value = match self.form {
            Form::Explicit => self.data.entry(row, column),
            Form::Factor => Complex::sum((0..self.data.real.columns()).map(|j| {
                self.data
                    .entry(row, j)
                    .mul_conj(&self.data.entry(column, j))
            }))?,
        };
        Ok((
            self.data.on_domain(value.real)?,
            self.data.on_domain(value.imag)?,
        ))
    }

    /// Traces out the selected subsystems. The leftmost subsystem is most significant;
    /// untraced subsystems retain their order. Tracing all subsystems produces a `1×1` state.
    pub fn partial_trace(
        &self,
        dimensions: &[usize],
        traced: &[usize],
    ) -> Result<Self, ChannelError> {
        let cut = TensorCut::new(self.dimension(), dimensions, traced)?;
        if cut.traced == 1 {
            return Ok(self.clone());
        }
        let data = ComplexMatrix::new(
            cut.reduce(&self.data.real, self.form)?,
            cut.reduce(&self.data.imag, self.form)?,
            &self.data.conditions,
        )?;
        match self.form {
            Form::Factor => Self::gram(data),
            Form::Explicit => Ok(Self::explicit(data)),
        }
    }

    /// Computes `Tr(ρ²)` exactly.
    pub fn purity(&self) -> Result<Expr, ChannelError> {
        check_cancelled()?;
        match self.form {
            Form::Explicit => self.data.norm_squared(),
            Form::Factor if self.data.real.columns() == 1 => self.data.on_domain(Expr::integer(1)),
            // Tr((FF†)²) = ‖F†F‖²_F, with the smaller Gram matrix.
            Form::Factor => self.data.adjoint()?.mul(&self.data)?.norm_squared(),
        }
    }

    /// Applies a certified trace-preserving channel to this state.
    pub fn apply_channel(&self, channel: &KrausMap) -> Result<Self, ChannelError> {
        channel.apply(self)
    }

    /// Computes squared fidelity against a pure state: `⟨ψ|ρ|ψ⟩`.
    pub fn fidelity_pure(&self, ket: &PureState) -> Result<Expr, ChannelError> {
        require_state_dimension(self.dimension(), ket.dimension())?;
        match self.form {
            Form::Factor => self.data.adjoint()?.mul(&ket.0)?.norm_squared(),
            Form::Explicit => {
                let value = ket.0.adjoint()?.mul(&self.data.mul(&ket.0)?)?;
                value.on_domain(value.real.entry(0, 0)?)
            }
        }
    }

    // Keep thin factors; materialize FF† when that reduces the contraction width.
    fn gram(factor: ComplexMatrix) -> Result<Self, ChannelError> {
        let (rows, cols) = factor.shape();
        if cols < rows {
            return Ok(Self {
                data: Arc::new(factor),
                form: Form::Factor,
            });
        }
        Ok(Self::explicit(factor.mul(&factor.adjoint()?)?))
    }

    fn explicit(matrix: ComplexMatrix) -> Self {
        Self {
            data: Arc::new(matrix),
            form: Form::Explicit,
        }
    }
}

impl KrausMap {
    /// Constructs a map from `(real, imaginary)` operator pairs, then checks trace preservation.
    /// Rectangular operators may change the state dimension. A non-preserving or undecidable
    /// map can be inspected but cannot be applied through the normalized density-state API.
    pub fn new(
        operators: Vec<(SymbolicExprMatrix, SymbolicExprMatrix)>,
    ) -> Result<Self, ChannelError> {
        if operators.is_empty() {
            return Err(ChannelError::EmptyKrausMap);
        }
        let shape = operators[0].0.shape();
        let mut matrices = Vec::new();
        matrices.try_reserve_exact(operators.len())?;
        for (real, imag) in operators {
            check_cancelled()?;
            require_shape(shape, real.shape())?;
            matrices.push(ComplexMatrix::from_input(real, imag)?);
        }
        let operators = matrices.into_boxed_slice();
        Self::certify(operators)
    }

    /// Returns the qubit depolarizing map `(1−p) ρ + p I₂/2` on normalized states.
    pub fn depolarizing(p: &Probability) -> Result<Self, ChannelError> {
        let pauli_weight = scale(&p.0, 1, 4)?;
        let identity_weight = one_minus(&scale(&p.0, 3, 4)?)?;
        let pauli = sqrt(pauli_weight)?;
        Self::certify(Box::new([
            weighted_qubit(sqrt(identity_weight)?, QUBIT_IDENTITY)?,
            weighted_qubit(pauli.clone(), QUBIT_X)?,
            weighted_qubit(pauli.clone(), QUBIT_Y)?,
            weighted_qubit(pauli, QUBIT_Z)?,
        ]))
    }

    /// Returns the qubit dephasing map `(1−p) ρ + p diag(ρ)` in the computational basis.
    pub fn dephasing(p: &Probability) -> Result<Self, ChannelError> {
        let dephase = sqrt(p.0.clone())?;
        Self::certify(Box::new([
            weighted_qubit(sqrt(p.complement()?)?, QUBIT_IDENTITY)?,
            weighted_qubit(dephase.clone(), [(1, 0), (0, 0), (0, 0), (0, 0)])?,
            weighted_qubit(dephase, [(0, 0), (0, 0), (0, 0), (1, 0)])?,
        ]))
    }

    /// Returns qubit amplitude damping with probability `p` of decay from `|1⟩` to `|0⟩`.
    pub fn amplitude_damping(p: &Probability) -> Result<Self, ChannelError> {
        let survive = sqrt(p.complement()?)?;
        let attenuation = ComplexMatrix::fixed::<2>(|r, c| {
            Ok(Complex::real(match (r, c) {
                (0, 0) => Expr::integer(1),
                (1, 1) => survive.clone(),
                _ => Expr::integer(0),
            }))
        })?;
        Self::certify(Box::new([
            attenuation,
            weighted_qubit(sqrt(p.0.clone())?, [(0, 0), (1, 0), (0, 0), (0, 0)])?,
        ]))
    }

    /// Returns the qubit bit-flip map `(1−p)ρ + p XρX`.
    pub fn bit_flip(p: &Probability) -> Result<Self, ChannelError> {
        Self::pauli_flip(p, QUBIT_X)
    }

    /// Returns the qubit phase-flip map `(1−p)ρ + p ZρZ`.
    pub fn phase_flip(p: &Probability) -> Result<Self, ChannelError> {
        Self::pauli_flip(p, QUBIT_Z)
    }

    /// Gives the exact certification result from comparing all entries of `Σ K† K` to `I`.
    pub fn trace_preservation(&self) -> TracePreservation {
        self.preservation
    }

    /// Returns the joint domain restrictions of all Kraus operators.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.conditions
    }

    /// Applies a certified trace-preserving map: `ρ ↦ Σ K ρ K†`.
    pub fn apply(&self, state: &DensityMatrix) -> Result<DensityMatrix, ChannelError> {
        match self.preservation {
            TracePreservation::Preserving => {}
            TracePreservation::NotPreserving => return Err(ChannelError::NotTracePreserving),
            TracePreservation::Undecidable => {
                return Err(ChannelError::TracePreservationUndecidable);
            }
        }
        let (_, input) = self.operators[0].shape();
        require_state_dimension(input, state.dimension())?;
        match state.form {
            Form::Factor => {
                // The horizontal concatenation [K₁F, K₂F, …] factors Σ KρK†.
                let mut blocks = Vec::new();
                blocks.try_reserve_exact(self.operators.len())?;
                for operator in &self.operators {
                    blocks.push(operator.mul(&state.data)?);
                }
                DensityMatrix::gram(ComplexMatrix::concatenate(&blocks)?)
            }
            Form::Explicit => {
                let matrix = ComplexMatrix::sum(
                    self.operators
                        .iter()
                        .map(|operator| operator.mul(&state.data)?.mul(&operator.adjoint()?)),
                )?;
                Ok(DensityMatrix::explicit(matrix))
            }
        }
    }

    fn certify(operators: Box<[ComplexMatrix]>) -> Result<Self, ChannelError> {
        let gram = ComplexMatrix::sum(
            operators
                .iter()
                .map(|operator| operator.adjoint()?.mul(operator)),
        )?;
        let preservation = gram.compare_identity()?;
        Ok(Self {
            operators,
            preservation,
            conditions: gram.conditions,
        })
    }

    fn pauli_flip(p: &Probability, pauli: [(i64, i64); 4]) -> Result<Self, ChannelError> {
        Self::certify(Box::new([
            weighted_qubit(sqrt(p.complement()?)?, QUBIT_IDENTITY)?,
            weighted_qubit(sqrt(p.0.clone())?, pauli)?,
        ]))
    }
}

const QUBIT_IDENTITY: [(i64, i64); 4] = [(1, 0), (0, 0), (0, 0), (1, 0)];
const QUBIT_X: [(i64, i64); 4] = [(0, 0), (1, 0), (1, 0), (0, 0)];
const QUBIT_Y: [(i64, i64); 4] = [(0, 0), (0, -1), (0, 1), (0, 0)];
const QUBIT_Z: [(i64, i64); 4] = [(1, 0), (0, 0), (0, 0), (-1, 0)];

fn weighted_qubit(weight: Expr, entries: [(i64, i64); 4]) -> Result<ComplexMatrix, ChannelError> {
    ComplexMatrix::fixed::<2>(|r, c| {
        let (real, imag) = entries[2 * r + c];
        Ok(Complex {
            real: scale(&weight, real, 1)?,
            imag: scale(&weight, imag, 1)?,
        })
    })
}

impl Probability {
    fn complement(&self) -> Result<Expr, ChannelError> {
        one_minus(&self.0)
    }
}

struct TensorCut {
    axes: Vec<(usize, bool)>,
    retained: usize,
    traced: usize,
}

impl TensorCut {
    fn new(dim: usize, dimensions: &[usize], traced: &[usize]) -> Result<Self, ChannelError> {
        check_cancelled()?;
        let mut selected = Vec::new();
        selected.try_reserve_exact(dimensions.len())?;
        selected.resize(dimensions.len(), false);
        for &axis in traced {
            check_cancelled()?;
            let flag = selected
                .get_mut(axis)
                .ok_or(ChannelError::TracedSubsystem(axis))?;
            if std::mem::replace(flag, true) {
                return Err(ChannelError::TracedSubsystem(axis));
            }
        }
        let mut cut = Self {
            axes: Vec::new(),
            retained: 1,
            traced: 1,
        };
        for (&size, trace) in dimensions.iter().zip(selected) {
            check_cancelled()?;
            if size == 1 {
                continue;
            }
            let product = if trace {
                &mut cut.traced
            } else {
                &mut cut.retained
            };
            *product = product
                .checked_mul(size)
                .ok_or(ChannelError::TensorDimensions)?;
            cut.axes.try_reserve(1)?;
            cut.axes.push((size, trace));
        }
        if cut.retained.checked_mul(cut.traced) != Some(dim) {
            return Err(ChannelError::TensorDimensions);
        }
        Ok(cut)
    }

    // Both mixed-radix indices are bounded by the validated products above.
    fn split(&self, mut index: usize) -> (usize, usize) {
        let (mut kept, mut lost) = (0, 0);
        let (mut stride_k, mut stride_t) = (1, 1);
        for &(size, trace) in self.axes.iter().rev() {
            if trace {
                lost += (index % size) * stride_t;
                stride_t *= size;
            } else {
                kept += (index % size) * stride_k;
                stride_k *= size;
            }
            index /= size;
        }
        (kept, lost)
    }

    fn reduce(
        &self,
        matrix: &SymbolicExprMatrix,
        form: Form,
    ) -> Result<SymbolicExprMatrix, ChannelError> {
        let width = matrix.columns();
        let columns = match form {
            Form::Factor => self
                .traced
                .checked_mul(width)
                .ok_or(ChannelError::SizeOverflow)?,
            Form::Explicit => self.retained,
        };
        let mut entries = Vec::new();
        for (r, c, value) in matrix.iter_stored() {
            check_cancelled()?;
            let (row, t) = self.split(r);
            // For a factor, tracing moves the discarded digits into its column index.
            // For an explicit density, only equal discarded digits contribute.
            let column = match form {
                Form::Factor => t * width + c,
                Form::Explicit => {
                    let (column, u) = self.split(c);
                    if t != u {
                        continue;
                    }
                    column
                }
            };
            entries.try_reserve(1)?;
            entries.push((row, column, value.clone()));
        }
        Ok(SymbolicExprMatrix::from_triplets(
            self.retained,
            columns,
            entries,
        )?)
    }
}

#[derive(Clone, Debug)]
struct ComplexMatrix {
    real: SymbolicExprMatrix,
    imag: SymbolicExprMatrix,
    conditions: Box<[DomainCondition]>,
}

impl ComplexMatrix {
    fn from_input(
        real: SymbolicExprMatrix,
        imag: SymbolicExprMatrix,
    ) -> Result<Self, ChannelError> {
        let (rows, cols) = real.shape();
        check_dimension(rows)?;
        check_dimension(cols)?;
        require_shape((rows, cols), imag.shape())?;
        for matrix in [&real, &imag] {
            for condition in matrix.domain_conditions() {
                for value in condition_arguments(condition) {
                    check_scalar(value)?;
                }
            }
            for (_, _, value) in matrix.iter_stored() {
                check_scalar(value)?;
            }
        }
        Self::new(real, imag, &[])
    }

    fn fixed<const N: usize>(
        mut value: impl FnMut(usize, usize) -> Result<Complex, ChannelError>,
    ) -> Result<Self, ChannelError> {
        let mut real = vec![Vec::new(); N];
        let mut imag = vec![Vec::new(); N];
        for (r, c) in coordinates(N, N) {
            let term = value(r, c)?;
            real[r].push(term.real);
            imag[r].push(term.imag);
        }
        Self::new(
            SymbolicExprMatrix::from_rows(real)?,
            SymbolicExprMatrix::from_rows(imag)?,
            &[],
        )
    }

    fn new(
        real: SymbolicExprMatrix,
        imag: SymbolicExprMatrix,
        inherited: &[DomainCondition],
    ) -> Result<Self, ChannelError> {
        let conditions = merge_conditions([
            real.domain_conditions(),
            imag.domain_conditions(),
            inherited,
        ])?;
        Ok(Self {
            real,
            imag,
            conditions,
        })
    }

    fn adjoint(&self) -> Result<Self, ChannelError> {
        Self::new(
            self.real.transpose()?,
            negate(&self.imag.transpose()?)?,
            &self.conditions,
        )
    }

    fn mul(&self, rhs: &Self) -> Result<Self, ChannelError> {
        let real = self
            .real
            .mul(&rhs.real)?
            .add(&negate(&self.imag.mul(&rhs.imag)?)?)?;
        let imag = self.imag.mul(&rhs.real)?.add(&self.real.mul(&rhs.imag)?)?;
        let conditions = merge_conditions([self.conditions.as_ref(), rhs.conditions.as_ref()])?;
        Self::new(real, imag, &conditions)
    }

    fn sum(
        mut matrices: impl Iterator<Item = Result<Self, ChannelError>>,
    ) -> Result<Self, ChannelError> {
        let mut sum = matrices.next().ok_or(ChannelError::EmptyKrausMap)??;
        for matrix in matrices {
            let next = matrix?;
            let conditions = merge_conditions([sum.conditions.as_ref(), next.conditions.as_ref()])?;
            sum = Self::new(
                sum.real.add(&next.real)?,
                sum.imag.add(&next.imag)?,
                &conditions,
            )?;
        }
        Ok(sum)
    }

    fn concatenate(blocks: &[Self]) -> Result<Self, ChannelError> {
        let (rows, width) = blocks[0].shape();
        let columns = blocks
            .len()
            .checked_mul(width)
            .ok_or(ChannelError::SizeOverflow)?;
        let join = |part: fn(&Self) -> &SymbolicExprMatrix| {
            let entries = blocks.iter().enumerate().flat_map(|(i, block)| {
                part(block)
                    .iter_stored()
                    .map(move |(r, c, x)| (r, i * width + c, x.clone()))
            });
            SymbolicExprMatrix::from_triplets(rows, columns, entries)
        };
        let conditions = merge_conditions(blocks.iter().map(|block| block.conditions.as_ref()))?;
        Self::new(
            join(|block| &block.real)?,
            join(|block| &block.imag)?,
            &conditions,
        )
    }

    fn compare_identity(&self) -> Result<TracePreservation, ChannelError> {
        let mut diagonal = 0;
        let mut status = TracePreservation::Preserving;
        for (r, c, value) in self.real.iter_stored() {
            check_cancelled()?;
            diagonal += usize::from(r == c);
            match value.as_rational() {
                Some(x) if r != c || !x.is_one() => return Ok(TracePreservation::NotPreserving),
                None => status = TracePreservation::Undecidable,
                _ => {}
            }
        }
        if diagonal != self.real.rows() {
            return Ok(TracePreservation::NotPreserving);
        }
        for (_, _, value) in self.imag.iter_stored() {
            check_cancelled()?;
            if value.as_rational().is_some() {
                return Ok(TracePreservation::NotPreserving);
            }
            status = TracePreservation::Undecidable;
        }
        Ok(status)
    }

    fn norm_squared(&self) -> Result<Expr, ChannelError> {
        check_cancelled()?;
        let norm = self
            .real
            .iter_stored()
            .chain(self.imag.iter_stored())
            .map(|(_, _, x)| product(x, x))
            .sum::<Result<Expr, _>>()?;
        self.on_domain(norm)
    }

    fn check_normalized(&self) -> Result<(), ChannelError> {
        match symrs::simplification::trigsimp(&self.norm_squared()?).as_rational() {
            Some(value) if value.is_one() => Ok(()),
            Some(_) => Err(ChannelError::NotNormalized),
            None => Err(ChannelError::NormalizationUndecidable),
        }
    }

    fn shape(&self) -> (usize, usize) {
        self.real.shape()
    }

    fn entry(&self, row: usize, column: usize) -> Complex {
        Complex {
            real: self
                .real
                .entry(row, column)
                .expect("matrix index comes from its validated shape"),
            imag: self
                .imag
                .entry(row, column)
                .expect("component matrices have equal shape"),
        }
    }

    fn on_domain(&self, value: Expr) -> Result<Expr, ChannelError> {
        checked(value.with_conditions(self.conditions.iter().cloned()))
    }
}

#[derive(Clone, Debug)]
struct Complex {
    real: Expr,
    imag: Expr,
}

impl Complex {
    fn real(real: Expr) -> Self {
        Self {
            real,
            imag: Expr::integer(0),
        }
    }

    fn mul_conj(&self, rhs: &Self) -> Result<Self, ChannelError> {
        let ri = product(&self.real, &rhs.imag)?;
        Ok(Self {
            real: checked(Expr::add([
                product(&self.real, &rhs.real)?,
                product(&self.imag, &rhs.imag)?,
            ]))?,
            imag: checked(Expr::add([
                product(&self.imag, &rhs.real)?,
                scale(&ri, -1, 1)?,
            ]))?,
        })
    }

    fn sum(
        values: impl IntoIterator<Item = Result<Self, ChannelError>>,
    ) -> Result<Self, ChannelError> {
        let mut real = Vec::new();
        let mut imag = Vec::new();
        for value in values {
            check_cancelled()?;
            let value = value?;
            real.try_reserve(1)?;
            imag.try_reserve(1)?;
            real.push(value.real);
            imag.push(value.imag);
        }
        Ok(Self {
            real: checked(Expr::add(real))?,
            imag: checked(Expr::add(imag))?,
        })
    }
}

fn coordinates(rows: usize, cols: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..rows).flat_map(move |r| (0..cols).map(move |c| (r, c)))
}

fn require_state_dimension(expected: usize, actual: usize) -> Result<(), ChannelError> {
    if expected != actual {
        return Err(ChannelError::StateDimension { expected, actual });
    }
    Ok(())
}

fn require_shape(expected: (usize, usize), actual: (usize, usize)) -> Result<(), ChannelError> {
    if expected != actual {
        return Err(ChannelError::Shape { expected, actual });
    }
    Ok(())
}

fn check_dimension(dimension: usize) -> Result<(), ChannelError> {
    if dimension == 0 {
        return Err(ChannelError::Dimension(dimension));
    }
    Ok(())
}

fn negate(matrix: &SymbolicExprMatrix) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
    matrix.try_map_entries(|value| Ok(scaled(value, Expr::integer(-1))))
}

fn product(left: &Expr, right: &Expr) -> Result<Expr, ChannelError> {
    let product = Expr::mul([left.clone(), right.clone()]);
    checked(recollect_product(&product).unwrap_or(product))
}

fn recollect_product(product: &Expr) -> Option<Expr> {
    // A reduced power may expose factors after the core has collected the product.
    if let ExprView::Mul(factors) = product.view()
        && (factors
            .iter()
            .any(|factor| matches!(factor.view(), ExprView::Mul(_)))
            || factors
                .iter()
                .filter(|factor| factor.as_rational().is_some())
                .take(2)
                .count()
                == 2)
    {
        return Some(
            Expr::mul(factors.iter().cloned())
                .with_conditions(product.domain_conditions().iter().cloned()),
        );
    }
    None
}

fn sqrt(value: Expr) -> Result<Expr, ChannelError> {
    match Expr::pow_rational(value, BigRational::new(1.into(), 2.into())) {
        Ok(root) => checked(root),
        Err(ExprError::NegativeBaseEvenDenominator) => Err(ChannelError::ProbabilityOutOfRange),
        Err(error) => unreachable!("positive exponent 1/2 is defined at zero: {error}"),
    }
}

fn one_minus(value: &Expr) -> Result<Expr, ChannelError> {
    checked(Expr::add([Expr::integer(1), scale(value, -1, 1)?]))
}

fn scale(value: &Expr, numerator: i64, denominator: i64) -> Result<Expr, ChannelError> {
    let factor =
        Expr::rational(numerator, denominator).expect("built-in scales have nonzero denominators");
    checked(scaled(value, factor))
}

fn scaled(value: &Expr, factor: Expr) -> Expr {
    let scaled = match value.view() {
        ExprView::Add(terms) => Expr::add(
            terms
                .iter()
                .map(|term| Expr::mul([factor.clone(), term.clone()])),
        ),
        _ => Expr::mul([factor, value.clone()]),
    };
    scaled.with_conditions(value.domain_conditions().iter().cloned())
}

fn merge_conditions<'a>(
    sources: impl IntoIterator<Item = &'a [DomainCondition]>,
) -> Result<Box<[DomainCondition]>, ChannelError> {
    let mut conditions = Vec::new();
    for source in sources {
        check_cancelled()?;
        conditions.try_reserve(source.len())?;
        conditions.extend_from_slice(source);
    }
    conditions.sort_unstable();
    conditions.dedup();
    Ok(conditions.into_boxed_slice())
}

fn checked(value: Expr) -> Result<Expr, ChannelError> {
    check_scalar(&value)?;
    Ok(value)
}

fn check_scalar(value: &Expr) -> Result<(), ChannelError> {
    for expr in value.subexprs() {
        check_cancelled()?;
        match expr.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) | ExprView::Add(_) | ExprView::Mul(_) => {}
            ExprView::Pow { exponent, .. } if exponent.is_positive() => {}
            ExprView::RationalPow { exponent, .. }
                if exponent.is_positive() && *exponent.denom() == 2.into() => {}
            ExprView::Function {
                function,
                args: [_],
            } if matches!(function.name(), "sin" | "Sin" | "cos" | "Cos") => {}
            _ => return Err(ChannelError::UnsupportedScalar),
        }
    }
    Ok(())
}

fn condition_arguments(condition: &DomainCondition) -> &[Expr] {
    match condition {
        DomainCondition::NonZero(expr) => std::slice::from_ref(expr),
        DomainCondition::Predicate { args, .. } => args,
    }
}

#[cfg(test)]
mod tests;
