//! Exact finite-dimensional states and completely positive Kraus maps.
//!
//! Complex values are supplied as real and imaginary `Expr` components. Components
//! may contain real formal symbols, rational arithmetic, positive integer powers,
//! positive half-integer powers, and real sine and cosine. Results are exact on the
//! joint domain of their expression guards. Certification uses bounded canonical
//! arithmetic and trigonometric identities, not a general symbolic decision procedure.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::REAL_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE;
use symrs::{SymbolicExprMatrix, SymbolicMatrixError};
use symrs_core::{DomainCondition, Expr, ExprError, ExprView};
use thiserror::Error;

const MAX_DIMENSION: usize = 16;
const MAX_KRAUS_OPERATORS: usize = 16;
const MAX_SUBSYSTEMS: usize = 16;
const MAX_CONDITIONS: usize = 32;
const MAX_SCALAR_NODES: usize = 2048;
const MAX_SCALAR_DEPTH: usize = 32;
const MAX_SCALAR_BITS: u64 = 4096;
const MAX_EXPONENT_NUMERATOR: i64 = 64;
const MAX_NAME_BYTES: usize = 128;

/// Errors in constructing, verifying, or evaluating an exact state or map.
#[derive(Debug, Error)]
pub enum ChannelError {
    #[error("dimension must be in 1..={MAX_DIMENSION}, got {0}")]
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
    #[error("{resource} exceeds the limit of {limit}")]
    Limit {
        resource: &'static str,
        limit: usize,
    },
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
pub struct PureState(Box<[Complex]>);

/// A positive semidefinite, unit-trace complex matrix.
#[derive(Clone, Debug)]
pub struct DensityMatrix(ComplexMatrix);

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
        check_dimension(amplitudes.len())?;
        let amplitudes = amplitudes
            .iter()
            .map(|(real, imag)| {
                check_scalar(real)?;
                check_scalar(imag)?;
                Ok(Complex {
                    real: real.clone(),
                    imag: imag.clone(),
                })
            })
            .collect::<Result<Box<[_]>, ChannelError>>()?;
        check_normalized(amplitudes.iter().map(Complex::norm_squared))?;
        Ok(Self(amplitudes))
    }

    /// Returns the dimension of the state space.
    pub fn dimension(&self) -> usize {
        self.0.len()
    }
}

impl DensityMatrix {
    /// Forms the projector `|ψ⟩⟨ψ|` of a normalized ket.
    pub fn from_pure(ket: &PureState) -> Result<Self, ChannelError> {
        let dim = ket.dimension();
        Ok(Self(ComplexMatrix::from_fn(dim, dim, &[], |r, c| {
            ket.0[r].mul_conj(&ket.0[c])
        })?))
    }

    /// Forms `F F†` from real and imaginary parts of a rectangular factor `F`.
    /// The sum of squared magnitudes of its entries must be exactly one.
    pub fn from_factor(
        real: SymbolicExprMatrix,
        imag: SymbolicExprMatrix,
    ) -> Result<Self, ChannelError> {
        let factor = ComplexMatrix::from_input(real, imag)?;
        let (rows, cols) = factor.shape();
        check_normalized(coordinates(rows, cols).map(|(r, c)| factor.entry(r, c).norm_squared()))?;
        Ok(Self(ComplexMatrix::from_fn(
            rows,
            rows,
            &factor.conditions,
            |r, c| {
                Complex::sum((0..cols).map(|j| factor.entry(r, j).mul_conj(&factor.entry(c, j))))
            },
        )?))
    }

    /// Returns the two-qubit Werner state `p |ψ⁻⟩⟨ψ⁻| + (1−p) I₄/4`.
    /// Here `|ψ⁻⟩ = (|01⟩ − |10⟩)/√2`, and `p ∈ [0, 1]` is the singlet weight.
    pub fn werner(p: &Probability) -> Result<Self, ChannelError> {
        let base = scale(&p.complement()?, 1, 4)?;
        let singlet = scale(&p.0, 1, 2)?;
        let middle = checked(Expr::add([base.clone(), singlet.clone()]))?;
        let off_diagonal = scale(&singlet, -1, 1)?;
        Ok(Self(ComplexMatrix::from_fn(4, 4, &[], |r, c| {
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
        self.0.shape().0
    }

    /// Returns a computational-basis entry as `(real, imaginary)`, with the state domain attached.
    pub fn entry(&self, row: usize, column: usize) -> Result<(Expr, Expr), ChannelError> {
        let [real, imag] = [&self.0.real, &self.0.imag].map(|matrix| matrix.entry(row, column));
        Ok((self.0.on_domain(real?)?, self.0.on_domain(imag?)?))
    }

    /// Traces out the selected subsystems. The leftmost subsystem is most significant;
    /// untraced subsystems retain their order. Tracing all subsystems produces a `1×1` state.
    pub fn partial_trace(
        &self,
        dimensions: &[usize],
        traced: &[usize],
    ) -> Result<Self, ChannelError> {
        let groups = trace_groups(self.dimension(), dimensions, traced)?;
        let retained = groups[0].len();
        Ok(Self(ComplexMatrix::from_fn(
            retained,
            retained,
            &self.0.conditions,
            |r, c| {
                Complex::sum(
                    groups
                        .iter()
                        .map(|indices| Ok(self.0.entry(indices[r], indices[c]))),
                )
            },
        )?))
    }

    /// Computes `Tr(ρ²)` exactly.
    pub fn purity(&self) -> Result<Expr, ChannelError> {
        let dim = self.dimension();
        let purity =
            expr_sum(coordinates(dim, dim).map(|(r, c)| self.0.entry(r, c).norm_squared()))?;
        self.0.on_domain(purity)
    }

    /// Applies a certified trace-preserving channel to this state.
    pub fn apply_channel(&self, channel: &KrausMap) -> Result<Self, ChannelError> {
        channel.apply(self)
    }

    /// Computes squared fidelity against a pure state: `⟨ψ|ρ|ψ⟩`.
    pub fn fidelity_pure(&self, ket: &PureState) -> Result<Expr, ChannelError> {
        let dim = self.dimension();
        require_state_dimension(dim, ket.dimension())?;
        let fidelity = expr_sum((0..dim).map(|r| {
            let row = Complex::sum((0..dim).map(|c| self.0.entry(r, c).mul(&ket.0[c])))?;
            Ok(row.mul_conj(&ket.0[r])?.real)
        }))?;
        self.0.on_domain(fidelity)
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
        check_limit("Kraus operator count", operators.len(), MAX_KRAUS_OPERATORS)?;
        let shape = operators[0].0.shape();
        let operators = operators
            .into_iter()
            .map(|(real, imag)| {
                require_shape(shape, real.shape())?;
                ComplexMatrix::from_input(real, imag)
            })
            .collect::<Result<Box<[_]>, ChannelError>>()?;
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
        let attenuation = ComplexMatrix::from_fn(2, 2, &[], |r, c| {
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
        let (output, input) = self.operators[0].shape();
        require_state_dimension(input, state.dimension())?;
        let left_products = self
            .operators
            .iter()
            .map(|operator| {
                ComplexMatrix::from_fn(output, input, &[], |r, c| {
                    Complex::sum((0..input).map(|j| operator.entry(r, j).mul(&state.0.entry(j, c))))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let conditions = merge_conditions(
            [self.conditions.as_ref(), state.0.conditions.as_ref()]
                .into_iter()
                .chain(
                    left_products
                        .iter()
                        .map(|matrix| matrix.conditions.as_ref()),
                ),
        )?;
        Ok(DensityMatrix(ComplexMatrix::from_fn(
            output,
            output,
            &conditions,
            |r, c| {
                Complex::sum(self.operators.iter().zip(&left_products).flat_map(
                    |(operator, left)| {
                        (0..input).map(move |j| left.entry(r, j).mul_conj(&operator.entry(c, j)))
                    },
                ))
            },
        )?))
    }

    fn certify(operators: Box<[ComplexMatrix]>) -> Result<Self, ChannelError> {
        let conditions =
            merge_conditions(operators.iter().map(|matrix| matrix.conditions.as_ref()))?;
        let (rows, cols) = operators[0].shape();
        let mut preservation = TracePreservation::Preserving;
        for r in 0..cols {
            for c in r..cols {
                let gram = Complex::sum(operators.iter().flat_map(|operator| {
                    (0..rows).map(move |j| operator.entry(j, c).mul_conj(&operator.entry(j, r)))
                }))?;
                let target = if r == c {
                    BigRational::one()
                } else {
                    BigRational::zero()
                };
                match (gram.real.as_rational(), gram.imag.as_rational()) {
                    (Some(real), _) if real != &target => {
                        preservation = TracePreservation::NotPreserving;
                        break;
                    }
                    (_, Some(imag)) if !imag.is_zero() => {
                        preservation = TracePreservation::NotPreserving;
                        break;
                    }
                    (None, _) | (_, None) => preservation = TracePreservation::Undecidable,
                    _ => {}
                }
            }
            if preservation == TracePreservation::NotPreserving {
                break;
            }
        }
        Ok(Self {
            operators,
            preservation,
            conditions,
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
    ComplexMatrix::from_fn(2, 2, &[], |r, c| {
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

fn trace_groups(
    dim: usize,
    dimensions: &[usize],
    traced: &[usize],
) -> Result<Vec<Vec<usize>>, ChannelError> {
    check_limit("subsystem count", dimensions.len(), MAX_SUBSYSTEMS)?;
    if dimensions.contains(&0)
        || dimensions
            .iter()
            .try_fold(1usize, |prod, &size| prod.checked_mul(size))
            != Some(dim)
    {
        return Err(ChannelError::TensorDimensions);
    }
    let mut trace_axis = vec![false; dimensions.len()];
    for &axis in traced {
        let selected = trace_axis
            .get_mut(axis)
            .ok_or(ChannelError::TracedSubsystem(axis))?;
        if std::mem::replace(selected, true) {
            return Err(ChannelError::TracedSubsystem(axis));
        }
    }
    let traced_dimension: usize = dimensions
        .iter()
        .zip(&trace_axis)
        .filter_map(|(&d, &trace)| trace.then_some(d))
        .product();
    let mut groups = vec![Vec::with_capacity(dim / traced_dimension); traced_dimension];
    for index in 0..dim {
        let mut stride = dim;
        let mut group = 0;
        for (&size, &trace) in dimensions.iter().zip(&trace_axis) {
            stride /= size;
            if trace {
                group = group * size + (index / stride) % size;
            }
        }
        groups[group].push(index);
    }
    Ok(groups)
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
            let conditions = matrix.domain_conditions();
            check_limit("domain condition count", conditions.len(), MAX_CONDITIONS)?;
            for condition in conditions {
                for value in condition_arguments(condition)? {
                    check_scalar(value)?;
                }
            }
            for (_, _, value) in matrix.iter_stored() {
                check_scalar(value)?;
            }
        }
        Self::new(real, imag, &[])
    }

    fn from_fn(
        rows: usize,
        cols: usize,
        inherited: &[DomainCondition],
        mut value: impl FnMut(usize, usize) -> Result<Complex, ChannelError>,
    ) -> Result<Self, ChannelError> {
        let mut real = vec![Vec::with_capacity(cols); rows];
        let mut imag = vec![Vec::with_capacity(cols); rows];
        for (r, c) in coordinates(rows, cols) {
            let term = value(r, c)?;
            real[r].push(term.real);
            imag[r].push(term.imag);
        }
        Self::new(
            SymbolicExprMatrix::from_rows(real)?,
            SymbolicExprMatrix::from_rows(imag)?,
            inherited,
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

    fn mul(&self, rhs: &Self) -> Result<Self, ChannelError> {
        let ii = product(&self.imag, &rhs.imag)?;
        Ok(Self {
            real: checked(Expr::add([
                product(&self.real, &rhs.real)?,
                scale(&ii, -1, 1)?,
            ]))?,
            imag: checked(Expr::add([
                product(&self.imag, &rhs.real)?,
                product(&self.real, &rhs.imag)?,
            ]))?,
        })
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

    fn norm_squared(&self) -> Result<Expr, ChannelError> {
        checked(Expr::add([
            product(&self.real, &self.real)?,
            product(&self.imag, &self.imag)?,
        ]))
    }

    fn sum(
        values: impl IntoIterator<Item = Result<Self, ChannelError>>,
    ) -> Result<Self, ChannelError> {
        let mut real = Vec::new();
        let mut imag = Vec::new();
        for value in values {
            let value = value?;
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
    if !(1..=MAX_DIMENSION).contains(&dimension) {
        return Err(ChannelError::Dimension(dimension));
    }
    Ok(())
}

fn check_normalized(
    values: impl IntoIterator<Item = Result<Expr, ChannelError>>,
) -> Result<(), ChannelError> {
    match symrs::trigsimp(&expr_sum(values)?).as_rational() {
        Some(value) if value.is_one() => Ok(()),
        Some(_) => Err(ChannelError::NotNormalized),
        None => Err(ChannelError::NormalizationUndecidable),
    }
}

fn expr_sum(
    values: impl IntoIterator<Item = Result<Expr, ChannelError>>,
) -> Result<Expr, ChannelError> {
    checked(values.into_iter().sum::<Result<Expr, _>>()?)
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
    let scaled = match value.view() {
        ExprView::Add(terms) => Expr::add(
            terms
                .iter()
                .map(|term| Expr::mul([factor.clone(), term.clone()])),
        ),
        _ => Expr::mul([factor, value.clone()]),
    };
    checked(scaled.with_conditions(value.domain_conditions().iter().cloned()))
}

fn merge_conditions<'a>(
    sources: impl IntoIterator<Item = &'a [DomainCondition]>,
) -> Result<Box<[DomainCondition]>, ChannelError> {
    let mut conditions = Vec::new();
    for source in sources {
        check_limit("domain condition count", source.len(), MAX_CONDITIONS)?;
        for condition in source {
            if let Err(index) = conditions.binary_search(condition) {
                check_limit(
                    "domain condition count",
                    conditions.len() + 1,
                    MAX_CONDITIONS,
                )?;
                conditions.insert(index, condition.clone());
            }
        }
    }
    Ok(conditions.into_boxed_slice())
}

fn checked(value: Expr) -> Result<Expr, ChannelError> {
    check_scalar(&value)?;
    Ok(value)
}

fn check_scalar<'a>(value: &'a Expr) -> Result<(), ChannelError> {
    let mut pending = vec![(value, 1)];
    let mut visited = 0;
    let max_exponent = MAX_EXPONENT_NUMERATOR.into();
    while let Some((expr, depth)) = pending.pop() {
        visited += 1;
        check_limit("scalar depth", depth, MAX_SCALAR_DEPTH)?;
        match expr.view() {
            ExprView::Rational(r) => {
                if r.numer().bits().max(r.denom().bits()) > MAX_SCALAR_BITS {
                    return Err(ChannelError::Limit {
                        resource: "rational component bits",
                        limit: MAX_SCALAR_BITS as usize,
                    });
                }
            }
            ExprView::Symbol(symbol) => {
                check_limit("symbol name bytes", symbol.name().len(), MAX_NAME_BYTES)?
            }
            ExprView::Add(_) | ExprView::Mul(_) => {}
            ExprView::Pow { exponent, .. }
                if exponent.is_positive() && exponent <= &max_exponent => {}
            ExprView::RationalPow { exponent, .. }
                if exponent.is_positive()
                    && exponent.numer() <= &max_exponent
                    && *exponent.denom() == 2.into() => {}
            ExprView::Function {
                function,
                args: [_],
            } if matches!(function.name(), "sin" | "Sin" | "cos" | "Cos") => {}
            _ => return Err(ChannelError::UnsupportedScalar),
        }
        let mut queue = |children: &'a [Expr]| -> Result<(), ChannelError> {
            check_limit(
                "scalar nodes",
                visited + pending.len() + children.len(),
                MAX_SCALAR_NODES,
            )?;
            pending.extend(children.iter().map(|expr| (expr, depth + 1)));
            Ok(())
        };
        queue(expr.children())?;
        check_limit(
            "domain condition count",
            expr.domain_conditions().len(),
            MAX_CONDITIONS,
        )?;
        for condition in expr.domain_conditions() {
            queue(condition_arguments(condition)?)?;
        }
    }
    Ok(())
}

fn condition_arguments(condition: &DomainCondition) -> Result<&[Expr], ChannelError> {
    match condition {
        DomainCondition::NonZero(expr) => Ok(std::slice::from_ref(expr)),
        DomainCondition::Predicate { name, args } => {
            check_limit("domain predicate name bytes", name.len(), MAX_NAME_BYTES)?;
            Ok(args)
        }
    }
}

fn check_limit(resource: &'static str, actual: usize, limit: usize) -> Result<(), ChannelError> {
    if actual > limit {
        return Err(ChannelError::Limit { resource, limit });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
