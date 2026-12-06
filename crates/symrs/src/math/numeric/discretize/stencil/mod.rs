//! Exact finite differences on rational nodes and uniform Cartesian grids.

use super::super::codegen::{CodegenError, emit_optimized_c, emit_optimized_rust};
use super::super::eval_optimize::{OptimizationError, optimize_for_evaluation_with_variables};
use crate::{Expr, Symbol};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use thiserror::Error;

/// Maximum number of nodes accepted by the exact Fornberg recurrence.
pub const MAX_STENCIL_NODES: usize = 32;
/// Maximum bit length of each input rational numerator and denominator.
pub const MAX_STENCIL_INPUT_BITS: u64 = 256;
/// Maximum total degree accepted by the Taylor coefficient queries.
pub const MAX_STENCIL_TAYLOR_DEGREE: usize = 2 * MAX_STENCIL_NODES;
const MAX_DIMENSION: usize = 3;

/// Invalid stencil data or a failure to lower exact coefficients to binary64.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum StencilError {
    #[error("expected 1 to {MAX_STENCIL_NODES} stencil nodes, got {count}")]
    NodeCount { count: usize },
    #[error("derivative order {order} requires more than {count} stencil nodes")]
    DerivativeOrder { order: usize, count: usize },
    #[error("duplicate stencil nodes at indices {first} and {second}")]
    DuplicateNodes { first: usize, second: usize },
    #[error("stencil rational has a zero denominator")]
    ZeroDenominator,
    #[error("stencil rational exceeds the {MAX_STENCIL_INPUT_BITS}-bit input limit")]
    RationalLimit,
    #[error("expected 1 to {MAX_DIMENSION} grid dimensions, got {dimension}")]
    GridDimension { dimension: usize },
    #[error("expected {dimension} axis values, got {count}")]
    AxisCount { dimension: usize, count: usize },
    #[error("spacing on axis {axis} must be positive")]
    NonPositiveSpacing { axis: usize },
    #[error("tensor derivative order on axis {axis} must be at most 2, got {order}")]
    AxisDerivative { axis: usize, order: usize },
    #[error("Taylor degree exceeds the {MAX_STENCIL_TAYLOR_DEGREE} limit")]
    TaylorDegreeLimit,
    #[error("stencil weight {weight} is outside the nonzero finite binary64 range")]
    UnrepresentableWeight { weight: String },
    #[error(transparent)]
    Optimization(#[from] OptimizationError),
    #[error(transparent)]
    Codegen(#[from] CodegenError),
}

/// A leading Taylor error term: `coefficient * h^order * ∂^powers f`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TaylorTerm {
    powers: Vec<usize>,
    coefficient: BigRational,
}

impl TaylorTerm {
    /// Derivative order along each axis.
    pub fn powers(&self) -> &[usize] {
        &self.powers
    }

    /// Signed coefficient in the approximation minus the target derivative.
    pub fn coefficient(&self) -> &BigRational {
        &self.coefficient
    }
}

/// Exact first nonzero homogeneous truncation error (or exact reproduction).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TaylorCertificate {
    derivative: usize,
    leading_terms: Vec<TaylorTerm>,
}

impl TaylorCertificate {
    /// The order in a common step multiplier `h`, or `None` for an exact operator.
    pub fn order(&self) -> Option<usize> {
        self.leading_terms
            .first()
            .map(|term| term.powers.iter().sum::<usize>() - self.derivative)
    }

    /// All nonzero terms of the first erroneous Taylor degree; empty if exact.
    pub fn leading_terms(&self) -> &[TaylorTerm] {
        &self.leading_terms
    }
}

/// Exact weights for an order-`d` derivative at `at`, on distinct rational nodes.
///
/// Weights are in input order. For offsets `r_i = nodes[i] - at`, the formula at
/// `at` is `sum_i w_i f(at + h*r_i) / h^d`; use `h = 1` for the supplied nodes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FiniteDifferenceWeights {
    offsets: Vec<BigRational>,
    weights: Vec<BigRational>,
    derivative: usize,
}

impl FiniteDifferenceWeights {
    /// Constructs weights using Fornberg’s incremental polynomial recursion.
    ///
    /// # Errors
    /// Rejects empty/oversized node sets, insufficient or duplicate nodes, and
    /// rationals outside the documented input bounds.
    pub fn new(
        nodes: &[BigRational],
        at: &BigRational,
        derivative: usize,
    ) -> Result<Self, StencilError> {
        if !(1..=MAX_STENCIL_NODES).contains(&nodes.len()) {
            return Err(StencilError::NodeCount { count: nodes.len() });
        }
        if derivative >= nodes.len() {
            return Err(StencilError::DerivativeOrder {
                order: derivative,
                count: nodes.len(),
            });
        }
        let at = normalize_rational(at)?;
        let mut offsets = Vec::with_capacity(nodes.len());
        let mut seen = BTreeMap::new();
        for (second, node) in nodes.iter().enumerate() {
            let offset = normalize_rational(node)? - &at;
            if let Some(first) = seen.insert(offset.clone(), second) {
                return Err(StencilError::DuplicateNodes { first, second });
            }
            offsets.push(offset);
        }
        let weights = fornberg(&offsets, derivative);
        Ok(Self {
            offsets,
            weights,
            derivative,
        })
    }

    /// Offsets and corresponding exact weights, in the supplied node order.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&BigRational, &BigRational)> {
        self.offsets.iter().zip(&self.weights)
    }

    /// The coefficient of `f^(degree) * h^(degree - d)` in the approximation.
    ///
    /// # Errors
    /// Rejects a degree above [`MAX_STENCIL_TAYLOR_DEGREE`].
    pub fn taylor_coefficient(&self, degree: usize) -> Result<BigRational, StencilError> {
        check_taylor_degree(&[degree])?;
        Ok(self.coefficient(degree))
    }

    /// Finds the first nonzero error coefficient using exact Taylor moments.
    pub fn certify(&self) -> TaylorCertificate {
        let mut leading_terms = Vec::new();
        if !(self.derivative == 0 && self.offsets.iter().any(Zero::is_zero)) {
            let (degree, coefficient) = (self.derivative + 1..=self.offsets.len() + self.derivative)
                .map(|degree| (degree, self.coefficient(degree)))
                .find(|(_, coefficient)| !coefficient.is_zero())
                .expect("a nontrivial interpolation formula cannot be exact on the nodal polynomial times a monomial");
            leading_terms.push(TaylorTerm {
                powers: vec![degree],
                coefficient,
            });
        }
        TaylorCertificate {
            derivative: self.derivative,
            leading_terms,
        }
    }

    fn coefficient(&self, degree: usize) -> BigRational {
        self.terms()
            .map(|(offset, weight)| weight * offset.pow(taylor_exponent(degree)))
            .sum::<BigRational>()
            / factorial(degree)
    }
}

/// Accuracy of the centered first and second axial differences.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CenteredAccuracy {
    Second,
    Fourth,
    Sixth,
}

impl CenteredAccuracy {
    fn order(self) -> usize {
        match self {
            Self::Second => 2,
            Self::Fourth => 4,
            Self::Sixth => 6,
        }
    }
}

/// A constant-coefficient finite difference operator on a Cartesian grid.
///
/// Axes are ordered x, y, z. Grid taps are integer offsets and their exact
/// weights already include the supplied spacings. In convergence analysis,
/// multiply every spacing by `h` and divide the weighted sum by `h^d` for
/// differential order `d`. The Fourier symbol and generated loops use `h = 1`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GridStencil {
    spacing: Vec<BigRational>,
    weights: GridWeights,
    derivative: usize,
    accuracy: CenteredAccuracy,
}

impl GridStencil {
    /// Constructs the tensor product of centered axial differences.
    ///
    /// # Errors
    /// Requires 1–3 positive rational spacings and one derivative order
    /// in `0..=2` per axis. The usual rational input bounds apply.
    pub fn partial_derivative(
        spacing: &[BigRational],
        orders: &[usize],
        accuracy: CenteredAccuracy,
    ) -> Result<Self, StencilError> {
        let mut stencil = Self::empty(spacing, 0, accuracy)?;
        stencil.check_axis_count(orders.len())?;
        let mut weights = BTreeMap::from([([0; MAX_DIMENSION], BigRational::one())]);
        for (axis, &order) in orders.iter().enumerate() {
            if order > 2 {
                return Err(StencilError::AxisDerivative { axis, order });
            }
            if order != 0 {
                weights = convolve(&weights, &stencil.axis_weights(axis, order));
                stencil.derivative += order;
            }
        }
        stencil.weights = weights;
        Ok(stencil)
    }

    /// Constructs the components of `∇` in axis order.
    ///
    /// # Errors
    /// Requires 1–3 positive rational spacings within the input bounds.
    pub fn gradient(
        spacing: &[BigRational],
        accuracy: CenteredAccuracy,
    ) -> Result<Vec<Self>, StencilError> {
        let stencil = Self::empty(spacing, 1, accuracy)?;
        Ok((0..stencil.dimension())
            .map(|axis| Self {
                weights: stencil.axis_weights(axis, 1),
                ..stencil.clone()
            })
            .collect())
    }

    /// Constructs the sum of the centered second differences.
    ///
    /// # Errors
    /// Requires 1–3 positive rational spacings within the input bounds.
    pub fn laplacian(
        spacing: &[BigRational],
        accuracy: CenteredAccuracy,
    ) -> Result<Self, StencilError> {
        let mut stencil = Self::empty(spacing, 2, accuracy)?;
        for axis in 0..stencil.dimension() {
            for (offset, weight) in stencil.axis_weights(axis, 2) {
                *stencil.weights.entry(offset).or_default() += weight;
            }
        }
        Ok(stencil)
    }

    /// Constructs `v·∇` for a constant velocity vector.
    ///
    /// Use the negated velocity for a generator of `u_t + v·∇u = 0`.
    ///
    /// # Errors
    /// Requires 1–3 positive spacings, one velocity component per axis, and
    /// rationals within the input bounds.
    pub fn advection(
        spacing: &[BigRational],
        velocity: &[BigRational],
        accuracy: CenteredAccuracy,
    ) -> Result<Self, StencilError> {
        let mut stencil = Self::empty(spacing, 1, accuracy)?;
        stencil.check_axis_count(velocity.len())?;
        for (axis, speed) in velocity.iter().enumerate() {
            let speed = normalize_rational(speed)?;
            if !speed.is_zero() {
                stencil.weights.extend(
                    stencil
                        .axis_weights(axis, 1)
                        .into_iter()
                        .map(|(offset, weight)| (offset, &speed * weight)),
                );
            }
        }
        Ok(stencil)
    }

    /// Constructs the discrete square of the Laplacian, including mixed terms.
    ///
    /// # Errors
    /// Requires 1–3 positive rational spacings within the input bounds.
    pub fn biharmonic(
        spacing: &[BigRational],
        accuracy: CenteredAccuracy,
    ) -> Result<Self, StencilError> {
        let mut stencil = Self::laplacian(spacing, accuracy)?;
        stencil.weights = convolve(&stencil.weights, &stencil.weights);
        stencil.derivative = 4;
        Ok(stencil)
    }

    /// Number of grid axes (1, 2, or 3).
    pub fn dimension(&self) -> usize {
        self.spacing.len()
    }

    /// Nonzero taps in lexicographic offset order, with physical weights.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&[i32], &BigRational)> {
        let dimension = self.dimension();
        self.weights
            .iter()
            .map(move |(offset, weight)| (&offset[..dimension], weight))
    }

    /// The coefficient of `∂^powers f * h^(sum(powers) - d)` in the approximation.
    ///
    /// # Errors
    /// Requires one power per axis and total degree at most [`MAX_STENCIL_TAYLOR_DEGREE`].
    pub fn taylor_coefficient(&self, powers: &[usize]) -> Result<BigRational, StencilError> {
        self.check_axis_count(powers.len())?;
        check_taylor_degree(powers)?;
        Ok(self.coefficient(powers))
    }

    /// Finds the first nonzero homogeneous error, including mixed derivatives.
    pub fn certify(&self) -> TaylorCertificate {
        let derivative = self.derivative;
        let mut leading_terms = Vec::new();
        if derivative != 0 && !self.weights.is_empty() {
            for degree in derivative + 1..=derivative + self.accuracy.order() {
                leading_terms = homogeneous_powers(self.dimension(), degree)
                    .filter_map(|powers| {
                        let powers = &powers[..self.dimension()];
                        let coefficient = self.coefficient(powers);
                        (!coefficient.is_zero()).then(|| TaylorTerm {
                            powers: powers.to_vec(),
                            coefficient,
                        })
                    })
                    .collect();
                if !leading_terms.is_empty() {
                    break;
                }
            }
            assert!(
                !leading_terms.is_empty(),
                "the pure axial leading error cannot cancel"
            );
        }
        TaylorCertificate {
            derivative,
            leading_terms,
        }
    }

    /// Constructs the exact Fourier multiplier for a mode `exp(i * j·angles)`.
    ///
    /// `angles` are real phase advances in radians per grid cell, not physical
    /// wavenumbers. Multiply wavenumber by grid spacing to obtain phase advance.
    ///
    /// # Errors
    /// Requires one angle expression per grid axis.
    pub fn fourier_symbol(&self, angles: &[Expr]) -> Result<FourierSymbol, StencilError> {
        self.check_axis_count(angles.len())?;
        Ok(fourier_symbol(&self.weights, angles))
    }

    fn empty(
        spacing: &[BigRational],
        derivative: usize,
        accuracy: CenteredAccuracy,
    ) -> Result<Self, StencilError> {
        if !(1..=MAX_DIMENSION).contains(&spacing.len()) {
            return Err(StencilError::GridDimension {
                dimension: spacing.len(),
            });
        }
        let spacing = spacing
            .iter()
            .enumerate()
            .map(|(axis, h)| {
                let h = normalize_rational(h)?;
                if !h.is_positive() {
                    return Err(StencilError::NonPositiveSpacing { axis });
                }
                Ok(h)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            spacing,
            weights: BTreeMap::new(),
            derivative,
            accuracy,
        })
    }

    fn check_axis_count(&self, count: usize) -> Result<(), StencilError> {
        let dimension = self.dimension();
        if count == dimension {
            Ok(())
        } else {
            Err(StencilError::AxisCount { dimension, count })
        }
    }

    fn axis_weights(&self, axis: usize, order: usize) -> GridWeights {
        let radius = taylor_exponent(self.accuracy.order() / 2);
        let points = (-radius..=radius)
            .map(|offset| &self.spacing[axis] * integer_rational(offset))
            .collect::<Vec<_>>();
        (-radius..=radius)
            .zip(fornberg(&points, order))
            .filter(|(_, weight)| !weight.is_zero())
            .map(|(step, weight)| {
                let mut offset = [0; MAX_DIMENSION];
                offset[axis] = step;
                (offset, weight)
            })
            .collect()
    }

    fn coefficient(&self, powers: &[usize]) -> BigRational {
        let moment = self
            .terms()
            .map(|(offset, weight)| {
                let monomial = offset
                    .iter()
                    .zip(powers)
                    .map(|(&step, &power)| {
                        BigInt::from(step).pow(taylor_exponent(power).unsigned_abs())
                    })
                    .product::<BigInt>();
                weight * monomial
            })
            .sum::<BigRational>();
        let mut result = moment;
        for (spacing, &power) in self.spacing.iter().zip(powers) {
            result = result * spacing.pow(taylor_exponent(power)) / factorial(power);
        }
        result
    }

    /// Emits a binary64 loop over the grid interior. See [`LoopTarget`] for the ABI.
    ///
    /// # Errors
    /// Returns an error if rounding a nonzero coefficient to binary64 overflows
    /// or produces zero, or if numeric code generation fails.
    pub fn emit_loop(&self, target: LoopTarget) -> Result<String, StencilError> {
        let mut source = String::new();
        let taps = self.terms().collect::<Vec<_>>();
        let mut calls = Vec::new();
        for (index, chunk) in taps.chunks(TAPS_PER_KERNEL).enumerate() {
            let name = format!("symrs_stencil_kernel_{index}");
            source.push_str(&emit_arithmetic(chunk, &name, target)?);
            let args = chunk
                .iter()
                .map(|(offset, _)| format!("input[{}]", grid_index(offset)))
                .collect::<Vec<_>>()
                .join(", ");
            calls.push(format!("{name}({args})"));
        }
        emit_loop_header(&mut source, self.dimension(), target);
        emit_interior(&mut source, &taps, self.dimension(), target, &calls);
        Ok(source)
    }
}

/// Symbol of a scalar, translation-invariant discrete operator or time step.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FourierSymbol {
    real: Expr,
    imaginary: Expr,
}

impl FourierSymbol {
    /// Exact real component.
    pub fn real(&self) -> &Expr {
        &self.real
    }

    /// Exact imaginary component.
    pub fn imaginary(&self) -> &Expr {
        &self.imaginary
    }

    /// Von Neumann amplification for `u_t = L u` with real step `dt`.
    pub fn amplification(&self, method: TimeScheme, dt: &Expr) -> Self {
        let z = Self {
            real: Expr::mul([dt.clone(), self.real.clone()]),
            imaginary: Expr::mul([dt.clone(), self.imaginary.clone()]),
        };
        let degree = match method {
            TimeScheme::ForwardEuler => 1,
            TimeScheme::ClassicalRungeKutta4 => 4,
        };
        let coefficient =
            |k| Expr::from_normalized_rational(BigRational::new(BigInt::one(), factorial(k)));
        let mut result = Self {
            real: coefficient(degree),
            imaginary: Expr::integer(0),
        };
        for k in (0..degree).rev() {
            let real = Expr::add([
                coefficient(k),
                Expr::mul([z.real.clone(), result.real.clone()]),
                Expr::mul([
                    Expr::integer(-1),
                    z.imaginary.clone(),
                    result.imaginary.clone(),
                ]),
            ]);
            let imaginary = Expr::add([
                Expr::mul([z.real.clone(), result.imaginary]),
                Expr::mul([z.imaginary.clone(), result.real]),
            ]);
            result = Self { real, imaginary };
        }
        result
    }

    /// `Re² + Im²`, allowing a caller to test `|G|² ≤ 1` at any mode.
    pub fn magnitude_squared(&self) -> Expr {
        Expr::add([
            Expr::mul([self.real.clone(), self.real.clone()]),
            Expr::mul([self.imaginary.clone(), self.imaginary.clone()]),
        ])
    }
}

/// Supported explicit time-stepping methods for the von Neumann factor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimeScheme {
    ForwardEuler,
    ClassicalRungeKutta4,
}

// Fornberg (1988), Generation of Finite Difference Formulas on Arbitrarily
// Spaced Grids. Each row tracks the derivatives of a cardinal basis polynomial
// at zero; the old rows are updated only after the new row has used the last one.
fn fornberg(offsets: &[BigRational], derivative: usize) -> Vec<BigRational> {
    let mut table = vec![vec![BigRational::zero(); derivative + 1]; offsets.len()];
    table[0][0] = BigRational::one();
    let mut previous_product = BigRational::one();
    for i in 1..offsets.len() {
        let mut product = BigRational::one();
        let degree = i.min(derivative);
        for j in 0..i {
            let difference = &offsets[i] - &offsets[j];
            product *= &difference;
            if j == i - 1 {
                for k in (1..=degree).rev() {
                    table[i][k] = &previous_product
                        * (&table[i - 1][k - 1] * BigInt::from(k)
                            - &offsets[i - 1] * &table[i - 1][k])
                        / &product;
                }
                table[i][0] = -&previous_product * &offsets[i - 1] * &table[i - 1][0] / &product;
            }
            for k in (1..=degree).rev() {
                table[j][k] =
                    (&offsets[i] * &table[j][k] - &table[j][k - 1] * BigInt::from(k)) / &difference;
            }
            table[j][0] = &offsets[i] * &table[j][0] / difference;
        }
        previous_product = product;
    }
    table
        .into_iter()
        .map(|mut row| row.swap_remove(derivative))
        .collect()
}

fn normalize_rational(value: &BigRational) -> Result<BigRational, StencilError> {
    if value.denom().is_zero() {
        return Err(StencilError::ZeroDenominator);
    }
    if value.numer().bits().max(value.denom().bits()) > MAX_STENCIL_INPUT_BITS {
        return Err(StencilError::RationalLimit);
    }
    Ok(BigRational::new(
        value.numer().clone(),
        value.denom().clone(),
    ))
}

fn check_taylor_degree(powers: &[usize]) -> Result<(), StencilError> {
    powers
        .iter()
        .try_fold(0usize, |total, &power| total.checked_add(power))
        .filter(|&degree| degree <= MAX_STENCIL_TAYLOR_DEGREE)
        .map(|_| ())
        .ok_or(StencilError::TaylorDegreeLimit)
}

fn taylor_exponent(degree: usize) -> i32 {
    i32::try_from(degree).expect("stencil Taylor degrees are bounded")
}

fn factorial(degree: usize) -> BigInt {
    (1..=degree).map(BigInt::from).product()
}

fn integer_rational(integer: i32) -> BigRational {
    BigRational::from_integer(BigInt::from(integer))
}

fn homogeneous_powers(
    dimension: usize,
    total: usize,
) -> impl Iterator<Item = [usize; MAX_DIMENSION]> {
    let max_tail = if dimension == 1 { 0 } else { total };
    (0..=max_tail).flat_map(move |tail| {
        let max_last = if dimension == 3 { tail } else { 0 };
        (0..=max_last).map(move |last| [total - tail, tail - last, last])
    })
}

// Axial differences use radius <= 3; at most two nonzero steps per axis are
// ever added, so offsets of this representation remain in -6..=6.
type GridWeights = BTreeMap<[i32; MAX_DIMENSION], BigRational>;

fn convolve(left: &GridWeights, right: &GridWeights) -> GridWeights {
    let mut product = GridWeights::new();
    for (a, wa) in left {
        for (b, wb) in right {
            let offset = std::array::from_fn(|axis| a[axis] + b[axis]);
            *product.entry(offset).or_default() += wa * wb;
        }
    }
    product.retain(|_, weight| !weight.is_zero());
    product
}

fn fourier_symbol(weights: &GridWeights, angles: &[Expr]) -> FourierSymbol {
    let paired = weights
        .keys()
        .map(|&offset| offset.max(offset.map(|step| -step)))
        .collect::<BTreeSet<_>>();
    let mut real = Vec::new();
    let mut imaginary = Vec::new();
    for offset in paired {
        let forward = weights.get(&offset).cloned().unwrap_or_default();
        if offset == [0; MAX_DIMENSION] {
            real.push(Expr::from_normalized_rational(forward));
            continue;
        }
        let backward = weights
            .get(&offset.map(|step| -step))
            .cloned()
            .unwrap_or_default();
        let phase = Expr::add(
            offset
                .iter()
                .zip(angles)
                .filter(|(step, _)| **step != 0)
                .map(|(&step, angle)| Expr::mul([Expr::integer(step), angle.clone()])),
        );
        let even = &forward + &backward;
        let odd = forward - backward;
        if phase.domain_conditions().is_empty() && phase.as_rational().is_some_and(Zero::is_zero) {
            real.push(Expr::from_normalized_rational(even));
        } else {
            if !even.is_zero() {
                real.push(Expr::mul([
                    Expr::from_normalized_rational(even),
                    Expr::apply("cos", [phase.clone()]),
                ]));
            }
            if !odd.is_zero() {
                imaginary.push(Expr::mul([
                    Expr::from_normalized_rational(odd),
                    Expr::apply("sin", [phase]),
                ]));
            }
        }
    }
    FourierSymbol {
        real: Expr::add(real),
        imaginary: Expr::add(imaginary),
    }
}

// Keep comfortably below C99’s 127-parameter translation limit.
const TAPS_PER_KERNEL: usize = 32;

/// Source target for a standalone `symrs_apply_stencil` function.
///
/// Both interfaces use flat arrays with x varying fastest and take grid extents
/// in axis order. The buffers must contain exactly the full grid volume. Only
/// sites with all stencil taps inside the grid are written. No boundary
/// condition is applied; an empty interior is a successful no-op.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoopTarget {
    /// `int symrs_apply_stencil(const double *input, double *output, const size_t shape[static D], size_t len)`
    /// with disjoint `len`-element buffers and a `D`-element shape array.
    /// Returns 1 on success and 0 for an invalid shape/length.
    C99,
    /// `pub fn symrs_apply_stencil(input: &[f64], output: &mut [f64], shape: [usize; D]) -> bool`.
    /// Returns false for an invalid shape or slice length.
    Rust,
}

fn emit_arithmetic(
    taps: &[(&[i32], &BigRational)],
    name: &str,
    target: LoopTarget,
) -> Result<String, StencilError> {
    let variables = (0..taps.len())
        .map(|i| Symbol::new(format!("sample_{i}")))
        .collect::<Vec<_>>();
    let terms = taps
        .iter()
        .zip(&variables)
        .map(|(&(_, weight), symbol)| {
            if !weight
                .to_f64()
                .is_some_and(|number| number.is_finite() && number != 0.0)
            {
                return Err(StencilError::UnrepresentableWeight {
                    weight: weight.to_string(),
                });
            }
            Ok(Expr::mul([
                Expr::from_normalized_rational(weight.clone()),
                Expr::symbol(symbol.name()),
            ]))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let program = optimize_for_evaluation_with_variables(&Expr::add(terms), &variables)?;
    let source = match target {
        LoopTarget::C99 => emit_optimized_c(&program, name)?,
        LoopTarget::Rust => emit_optimized_rust(&program, name)?,
    };
    Ok(source)
}

fn emit_loop_header(source: &mut String, dimension: usize, target: LoopTarget) {
    match target {
        LoopTarget::C99 => {
            writeln!(source, "
#include <stddef.h>
#include <stdint.h>

int symrs_apply_stencil(const double *restrict input, double *restrict output, const size_t shape[static {dimension}], size_t len) {{").expect("writing to String cannot fail");
            writeln!(
                source,
                "    for (size_t axis = 0; axis < {dimension}; ++axis) {{
        if (shape[axis] == 0) return len == 0;
    }}
    size_t volume = 1;
    for (size_t axis = 0; axis < {dimension}; ++axis) {{
        if (volume > SIZE_MAX / shape[axis]) return 0;
        volume *= shape[axis];
    }}
    if (volume != len) return 0;"
            )
            .expect("writing to String cannot fail");
            // The input buffer is unused for the exactly zero operator.
            source.push_str(
                "    (void)input;
",
            );
        }
        LoopTarget::Rust => {
            writeln!(source, "
pub fn symrs_apply_stencil(input: &[f64], output: &mut [f64], shape: [usize; {dimension}]) -> bool {{").expect("writing to String cannot fail");
            source.push_str("    if shape.contains(&0) { return input.is_empty() && output.is_empty(); }
    let Some(volume) = shape.iter().copied().try_fold(1usize, usize::checked_mul) else { return false; };
    if input.len() != volume || output.len() != volume { return false; }
");
        }
    }
}

fn emit_interior(
    source: &mut String,
    taps: &[(&[i32], &BigRational)],
    dimension: usize,
    target: LoopTarget,
    calls: &[String],
) {
    let (lower, upper) = halo(taps);
    for axis in 0..dimension {
        let margin = lower[axis] + upper[axis];
        match target {
            LoopTarget::C99 => writeln!(
                source,
                "    const size_t n{axis} = shape[{axis}];
    if (n{axis} <= {margin}) return 1;"
            ),
            LoopTarget::Rust => writeln!(
                source,
                "    let n{axis} = shape[{axis}];
    if n{axis} <= {margin} {{ return true; }}"
            ),
        }
        .expect("writing to String cannot fail");
    }
    for (depth, axis) in (0..dimension).rev().enumerate() {
        let indent = "    ".repeat(depth + 1);
        let lo = lower[axis];
        let end = if upper[axis] == 0 {
            format!("n{axis}")
        } else {
            format!("n{axis} - {}", upper[axis])
        };
        match target {
            LoopTarget::C99 => writeln!(
                source,
                "{indent}for (size_t i{axis} = {lo}; i{axis} < {end}; ++i{axis}) {{"
            ),
            LoopTarget::Rust => writeln!(source, "{indent}for i{axis} in {lo}..{end} {{"),
        }
        .expect("writing to String cannot fail");
    }
    let index = grid_index(&[0; MAX_DIMENSION][..dimension]);
    let indent = "    ".repeat(dimension + 1);
    if calls.is_empty() {
        writeln!(source, "{indent}output[{index}] = 0.0;").expect("writing to String cannot fail");
    } else {
        let continuation = format!("{indent}    ");
        let value = calls.join(&format!(
            "
{continuation}+ "
        ));
        writeln!(
            source,
            "{indent}output[{index}] =
{continuation}{value};"
        )
        .expect("writing to String cannot fail");
    }
    for depth in (1..=dimension).rev() {
        writeln!(source, "{}}}", "    ".repeat(depth)).expect("writing to String cannot fail");
    }
    source.push_str(match target {
        LoopTarget::C99 => {
            "    return 1;
}
"
        }
        LoopTarget::Rust => {
            "    true
}
"
        }
    });
}

fn halo(taps: &[(&[i32], &BigRational)]) -> ([u32; MAX_DIMENSION], [u32; MAX_DIMENSION]) {
    let mut lower = [0; MAX_DIMENSION];
    let mut upper = [0; MAX_DIMENSION];
    for (offset, _) in taps {
        for (axis, &step) in offset.iter().enumerate() {
            if step < 0 {
                lower[axis] = lower[axis].max(step.unsigned_abs());
            } else {
                upper[axis] = upper[axis].max(step.unsigned_abs());
            }
        }
    }
    (lower, upper)
}

fn grid_index(offset: &[i32]) -> String {
    let mut coordinates = offset.iter().enumerate().rev().map(|(axis, &step)| {
        let coordinate = match step.cmp(&0) {
            std::cmp::Ordering::Less => format!("i{axis} - {}", step.unsigned_abs()),
            std::cmp::Ordering::Equal => format!("i{axis}"),
            std::cmp::Ordering::Greater => format!("i{axis} + {step}"),
        };
        (axis, coordinate)
    });
    let (_, mut index) = coordinates.next().expect("grids have at least one axis");
    for (axis, coordinate) in coordinates {
        index = format!("{coordinate} + n{axis} * ({index})");
    }
    index
}

#[cfg(test)]
mod tests;
