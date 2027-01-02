//! Equivariant fixed-point sum and connected prepotential for pure SU(N).

use std::convert::Infallible;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use rayon::prelude::*;
use symrs_algebra::DomainCondition;
use symrs_algebra::rational::rational_function::{RationalFunction, RationalFunctionError};
use symrs_algebra::rational::univariate::UniPolynomial;
use thiserror::Error;

/// Highest instanton order supported at exact numeric parameters.
pub const MAX_NUMERIC_INSTANTON_ORDER: usize = 10;

/// Maximum number of fixed points per charge at exact numeric parameters.
pub const MAX_NUMERIC_FIXED_POINTS: usize = 1_024;

/// Highest instanton order supported by the symbolic fixed-point sum.
pub const MAX_SYMBOLIC_INSTANTON_ORDER: usize = 3;

/// Highest number of fixed points summed per instanton order by the symbolic
/// partition function. The symbolic path keeps a separate budget because each
/// term is an exact multivariate rational function.
pub const MAX_SYMBOLIC_FIXED_POINTS: usize = 64;

/// Failure to define or specialize the pure SU(N) fixed-point sum.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NekrasovError {
    #[error("SU(N) requires at least two Coulomb eigenvalues")]
    Rank,
    #[error("SU(N) Coulomb eigenvalues must sum to zero")]
    NotTraceless,
    #[error("Coulomb eigenvalues at indices {first} and {second} coincide")]
    CoincidentCoulomb { first: usize, second: usize },
    #[error("a tangent Euler weight vanishes at instanton order {instanton}")]
    SingularWeight { instanton: usize },
    #[error(
        "unsupported instanton order {order}: the connected Seiberg–Witten limit is implemented through order 3 and the numeric partition function through order {MAX_NUMERIC_INSTANTON_ORDER}"
    )]
    LimitOrder { order: usize },
    #[error(
        "Laurent coefficient t^{power} did not cancel to the required form at instanton order {instanton}"
    )]
    Cancellation { instanton: usize, power: i32 },
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error(
        "symbolic Nekrasov partition function supports instanton order at most {MAX_SYMBOLIC_INSTANTON_ORDER}, not {order}"
    )]
    SymbolicOrder { order: usize },
    #[error(
        "Nekrasov fixed-point budget exceeded at instanton order {instanton} (numeric: {MAX_NUMERIC_FIXED_POINTS}, symbolic: {MAX_SYMBOLIC_FIXED_POINTS})"
    )]
    SymbolicFixedPointBudget { instanton: usize },
}

/// An affine tangent weight `a_i − a_j + b₁ ε₁ + b₂ ε₂`.
/// When `i = j`, the Coulomb-difference term is identically zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NekrasovWeight {
    colors: (usize, usize),
    first: BigInt,
    second: BigInt,
}

impl NekrasovWeight {
    /// The positive and negative indices `(i, j)` of the Coulomb variables.
    #[must_use]
    pub fn coulomb_indices(&self) -> (usize, usize) {
        self.colors
    }

    /// The integer coefficients `(b₁, b₂)` of the two Omega parameters.
    #[must_use]
    pub fn omega_coefficients(&self) -> (&BigInt, &BigInt) {
        (&self.first, &self.second)
    }

    fn coulomb_difference(&self, coulomb: &[BigRational]) -> BigRational {
        let (positive, negative) = self.colors;
        &coulomb[positive] - &coulomb[negative]
    }

    fn on_ray(self) -> UniPolynomial {
        UniPolynomial::from_coefficients([
            BigRational::from_integer(self.first),
            BigRational::from_integer(self.second),
        ])
    }

    fn rational_value(
        &self,
        coulomb: &[RationalFunction],
        epsilon1: &RationalFunction,
        epsilon2: &RationalFunction,
    ) -> Result<RationalFunction, RationalFunctionError> {
        let (positive, negative) = self.colors;
        let delta = coulomb[positive].sub(&coulomb[negative])?;
        let first = RationalFunction::from_rational(BigRational::from_integer(self.first.clone()));
        let second =
            RationalFunction::from_rational(BigRational::from_integer(self.second.clone()));
        delta
            .add(&epsilon1.mul(&first)?)?
            .add(&epsilon2.mul(&second)?)
    }
}

/// Stream the exact factored rational terms in `[q^instanton] Z` for SU(N).
/// Each callback receives the denominator factors of a single term; the
/// numerator is 1. Factors reference formal symbols `a_0, …, a_(N−1)` with
/// the caller-imposed SU(N) trace constraint `∑ a_i = 0`, and `ε₁, ε₂`.
/// At charge zero the callback receives one empty denominator product.
///
/// # Errors
/// Returns [`NekrasovError::Rank`] if `colors < 2`, or an error above
/// [`MAX_NUMERIC_INSTANTON_ORDER`] or [`MAX_NUMERIC_FIXED_POINTS`] per charge.
pub fn nekrasov_fixed_points(
    colors: usize,
    instanton: usize,
    mut visit_term: impl FnMut(&[NekrasovWeight]),
) -> Result<(), NekrasovError> {
    if colors < 2 {
        return Err(NekrasovError::Rank);
    }
    if instanton == 0 {
        visit_term(&[]);
        return Ok(());
    }
    check_fixed_point_budget(colors, instanton, MAX_NUMERIC_FIXED_POINTS)?;
    let diagrams = diagrams_by_size(instanton);
    let mut factors = Vec::new();
    for_each_fixed_point(&diagrams, colors, instanton, |point| {
        factors.clear();
        factors.extend(tangent_weights(point));
        visit_term(&factors);
    });
    Ok(())
}

/// Coefficients `[1, Z₁, …, Z_order]` of the pure SU(N) instanton partition
/// function at exact trace-zero Coulomb eigenvalues and Omega parameters.
/// Each fixed point contributes the inverse product of the tangent weights
/// `E_ij(s) = a_i − a_j − ε₁ L_j(s) + ε₂(A_i(s)+1)` and `ε₁+ε₂−E_ij(s)`
/// over all `s ∈ Y_i` and all `j`. No additional sign is included in `q`.
/// For symbolic Coulomb eigenvalues use [`nekrasov_partition_function_rational`].
///
/// # Errors
/// Returns an error above [`MAX_NUMERIC_INSTANTON_ORDER`] or [`MAX_NUMERIC_FIXED_POINTS`]
/// per charge, for an invalid Coulomb tuple, or if an individual
/// localization term has a zero Euler weight. This does not evaluate
/// analytic continuations at resonant Omega parameters.
pub fn nekrasov_partition_function(
    coulomb: &[BigRational],
    epsilon1: &BigRational,
    epsilon2: &BigRational,
    order: usize,
) -> Result<Vec<BigRational>, NekrasovError> {
    check_fixed_point_budget(coulomb.len(), order, MAX_NUMERIC_FIXED_POINTS)?;
    validate_coulomb(coulomb)?;
    let diagrams = diagrams_by_size(order);
    let coefficient = |k| partition_coefficient(coulomb, epsilon1, epsilon2, &diagrams, k);
    let mut coefficients = vec![BigRational::one()];
    if order >= 5 || (order >= 3 && coulomb.len() >= 8) {
        // Collect by order so the first reported resonance is deterministic.
        for result in (1..=order)
            .into_par_iter()
            .map(coefficient)
            .collect::<Vec<_>>()
        {
            coefficients.push(result?);
        }
    } else {
        for k in 1..=order {
            coefficients.push(coefficient(k)?);
        }
    }
    Ok(coefficients)
}

/// A symbolic Nekrasov coefficient together with the non-vanishing conditions
/// of every Euler weight in its fixed-point sum.
#[derive(Clone, Debug)]
pub struct NekrasovCoefficient {
    value: RationalFunction,
    conditions: Vec<DomainCondition>,
}

impl NekrasovCoefficient {
    /// The exact rational-function coefficient.
    #[must_use]
    pub fn value(&self) -> &RationalFunction {
        &self.value
    }

    /// Each Euler weight used by the fixed-point sum, required to be nonzero.
    #[must_use]
    pub fn conditions(&self) -> &[DomainCondition] {
        &self.conditions
    }
}

/// Coefficients `[1, Z₁, …, Z_order]` over exact rational functions of the
/// Coulomb eigenvalues and Omega parameters.
///
/// This is the symbolic companion of [`nekrasov_partition_function`]. Every
/// tangent weight is affine in the Coulomb and Omega variables, and the
/// fixed-point sum is carried out in the field
/// `Q(a₀, …, a_(N−1), ε₁, ε₂)`. The trace constraint and the
/// coincident-eigenvalue check are decided exactly in that field. Each output
/// coefficient carries the nonzero conditions of its individual Euler weights,
/// so specializing at a coincident-eigenvalue point stays excluded even when
/// the summed rational coefficient has a removable pole there.
///
/// The symbolic enumeration has an independent budget:
/// [`MAX_SYMBOLIC_INSTANTON_ORDER`] and at most [`MAX_SYMBOLIC_FIXED_POINTS`]
/// fixed points per charge.
///
/// # Errors
/// Returns an error for an invalid Coulomb tuple, a zero Euler weight, an order
/// above [`MAX_SYMBOLIC_INSTANTON_ORDER`], a fixed-point budget overflow, or
/// when exact rational-function arithmetic fails.
pub fn nekrasov_partition_function_rational(
    coulomb: &[RationalFunction],
    epsilon1: &RationalFunction,
    epsilon2: &RationalFunction,
    order: usize,
) -> Result<Vec<NekrasovCoefficient>, NekrasovError> {
    validate_coulomb_rational(coulomb)?;
    if order > MAX_SYMBOLIC_INSTANTON_ORDER {
        return Err(NekrasovError::SymbolicOrder { order });
    }
    check_fixed_point_budget(coulomb.len(), order, MAX_SYMBOLIC_FIXED_POINTS)?;
    let diagrams = diagrams_by_size(order);
    let mut coefficients = vec![NekrasovCoefficient {
        value: RationalFunction::one(),
        conditions: Vec::new(),
    }];
    for instanton in 1..=order {
        coefficients.push(partition_coefficient_rational(
            coulomb, epsilon1, epsilon2, &diagrams, instanton,
        )?);
    }
    Ok(coefficients)
}

/// Coefficients `[0, F₁, …, F_order]` of `−lim ε₁ε₂ log Z` through order 3.
/// The limit uses exact Laurent algebra over a symbolic generic slope
/// `ε₁ = t, ε₂ = r t`; it checks all negative powers cancel and the
/// constant coefficient is independent of `r` by polynomial division.
/// This is the two-parameter value by the coefficientwise regularity
/// theorem of Nakajima–Yoshioka ([arXiv:math/0306198](https://arxiv.org/abs/math/0306198), Proposition 7.3).
/// At charge `k`, a fixed point has `2Nk` homogeneous degree-one weights.
/// Each connected product has total charge `k`, so multiplying by
/// `ε₁ε₂` makes the limit homogeneous of degree `2 − 2Nk` in the
/// Coulomb eigenvalues. In particular for SU(2), `F_k(a,−a)` is
/// `F_k(1,−1) / a^(4k−2)` for every `a ≠ 0`.
/// With the stated sign of `q`, the one-instanton term is
/// `F₁ = (−1)^N ∑ᵢ ∏ⱼ≠ᵢ (a_i − a_j)^(−2)`.
///
///
/// # Errors
/// Returns an error for an invalid Coulomb tuple, an order above 3, or if
/// the exact Laurent cancellation identities fail.
pub fn nekrasov_sw_limit(
    coulomb: &[BigRational],
    order: usize,
) -> Result<Vec<BigRational>, NekrasovError> {
    validate_coulomb(coulomb)?;
    if order > 3 {
        return Err(NekrasovError::LimitOrder { order });
    }
    let mut result = vec![BigRational::zero()];
    if order == 0 {
        return Ok(result);
    }

    let diagrams = diagrams_by_size(order);
    let denominator = common_diagonal_denominator(&diagrams);
    // t^(2k) Z_k = N_k(t,r)/D(r). To read −r t² log Z at charge k,
    // only degrees through t^(2k−2) can contribute, including in products.
    let depth = 2 * (order - 1);
    let moments: Vec<_> = (1..=order)
        .map(|k| normalized_moment(coulomb, &diagrams, k, depth, &denominator))
        .collect();
    for (index, connected) in connected_numerators(&moments, &denominator)
        .into_iter()
        .enumerate()
    {
        let k = index + 1;
        result.push(extract_limit(&connected, &denominator, k)?);
    }
    Ok(result)
}

fn validate_coulomb(coulomb: &[BigRational]) -> Result<(), NekrasovError> {
    if coulomb.len() < 2 {
        return Err(NekrasovError::Rank);
    }
    if !coulomb.iter().sum::<BigRational>().is_zero() {
        return Err(NekrasovError::NotTraceless);
    }
    for (second, value) in coulomb.iter().enumerate() {
        if let Some(first) = coulomb[..second]
            .iter()
            .position(|earlier| earlier == value)
        {
            return Err(NekrasovError::CoincidentCoulomb { first, second });
        }
    }
    Ok(())
}

fn validate_coulomb_rational(coulomb: &[RationalFunction]) -> Result<(), NekrasovError> {
    if coulomb.len() < 2 {
        return Err(NekrasovError::Rank);
    }
    let mut trace = RationalFunction::zero();
    for value in coulomb {
        trace = trace.add(value)?;
    }
    if !trace.is_zero() {
        return Err(NekrasovError::NotTraceless);
    }
    for (second, value) in coulomb.iter().enumerate() {
        if let Some(first) = coulomb[..second]
            .iter()
            .position(|earlier| earlier == value)
        {
            return Err(NekrasovError::CoincidentCoulomb { first, second });
        }
    }
    Ok(())
}

fn partition_coefficient(
    coulomb: &[BigRational],
    epsilon1: &BigRational,
    epsilon2: &BigRational,
    diagrams: &[Vec<Diagram>],
    instanton: usize,
) -> Result<BigRational, NekrasovError> {
    let mut sum = BigRational::zero();
    visit_fixed_points(diagrams, coulomb.len(), instanton, |point| {
        let mut euler = BigRational::one();
        for weight in tangent_weights(point) {
            let delta = weight.coulomb_difference(coulomb);
            let value = delta + epsilon1 * weight.first + epsilon2 * weight.second;
            if value.is_zero() {
                return Err(NekrasovError::SingularWeight { instanton });
            }
            euler *= value;
        }
        sum += euler.recip();
        Ok(())
    })?;
    Ok(sum)
}

fn partition_coefficient_rational(
    coulomb: &[RationalFunction],
    epsilon1: &RationalFunction,
    epsilon2: &RationalFunction,
    diagrams: &[Vec<Diagram>],
    instanton: usize,
) -> Result<NekrasovCoefficient, NekrasovError> {
    let mut sum = RationalFunction::zero();
    let mut conditions = Vec::new();
    visit_fixed_points(diagrams, coulomb.len(), instanton, |point| {
        let mut euler = RationalFunction::one();
        for weight in tangent_weights(point) {
            let value = weight.rational_value(coulomb, epsilon1, epsilon2)?;
            if value.is_zero() {
                return Err(NekrasovError::SingularWeight { instanton });
            }
            let condition = DomainCondition::NonZero(value.to_expr()?);
            if !conditions.contains(&condition) {
                conditions.push(condition);
            }
            euler = euler.mul(&value)?;
        }
        sum = sum.add(&euler.reciprocal()?)?;
        Ok(())
    })?;
    Ok(NekrasovCoefficient {
        value: sum,
        conditions,
    })
}

fn common_diagonal_denominator(diagrams: &[Vec<Diagram>]) -> UniPolynomial {
    let mut denominator = UniPolynomial::one();
    let order = diagrams.len() - 1;
    // At charge ≤ order, there are at most `order` nonempty colors.
    for k in 1..=order {
        for_each_fixed_point(diagrams, order, k, |point| {
            let euler = diagonal_euler(point);
            let leading = euler
                .leading_coefficient()
                .expect("diagonal hook weights are nonzero polynomials");
            let euler = euler.scale(&leading.recip());
            let gcd = denominator.gcd(&euler);
            denominator = denominator.mul(&exact_quotient(&euler, &gcd));
        });
    }
    denominator
}

fn normalized_moment(
    coulomb: &[BigRational],
    diagrams: &[Vec<Diagram>],
    instanton: usize,
    depth: usize,
    denominator: &UniPolynomial,
) -> Jet {
    let mut sum = Jet::zero(depth);
    for_each_fixed_point(diagrams, coulomb.len(), instanton, |point| {
        let mut term = Jet::one(depth);
        let mut diagonal = UniPolynomial::one();
        for weight in tangent_weights(point) {
            let delta = weight.coulomb_difference(coulomb);
            let linear = weight.on_ray();
            if delta.is_zero() {
                diagonal = diagonal.mul(&linear);
            } else {
                term.divide_linear(&delta, &linear);
            }
        }
        let complement = exact_quotient(denominator, &diagonal);
        sum = sum.sub(&term.scale(&complement.neg()));
    });
    sum
}

fn connected_numerators(moments: &[Jet], denominator: &UniPolynomial) -> Vec<Jet> {
    let first = &moments[0];
    let mut connected = vec![first.clone()];
    if let Some(second) = moments.get(1) {
        let square = first.mul(first);
        let half = UniPolynomial::constant(BigRational::new(1.into(), 2.into()));
        connected.push(second.scale(denominator).sub(&square.scale(&half)));
        if let Some(third) = moments.get(2) {
            let minus_third = UniPolynomial::constant(BigRational::new((-1).into(), 3.into()));
            connected.push(
                third
                    .scale(&denominator.mul(denominator))
                    .sub(&first.mul(second).scale(denominator))
                    .sub(&square.mul(first).scale(&minus_third)),
            );
        }
    }
    connected
}

fn extract_limit(
    connected: &Jet,
    denominator: &UniPolynomial,
    instanton: usize,
) -> Result<BigRational, NekrasovError> {
    let constant_degree = 2 * (instanton - 1);
    let error = |degree: usize| NekrasovError::Cancellation {
        instanton,
        power: i32::try_from(degree).expect("bounded jet degree")
            - i32::try_from(constant_degree).expect("bounded instanton order"),
    };
    for (degree, coefficient) in connected.0[..constant_degree].iter().enumerate() {
        if !coefficient.is_zero() {
            return Err(error(degree));
        }
    }
    let full_denominator = (0..instanton).fold(UniPolynomial::one(), |acc, _| acc.mul(denominator));
    let minus_r = UniPolynomial::monomial(1, -BigRational::one());
    let quotient = connected.0[constant_degree]
        .mul(&minus_r)
        .exact_quotient(&full_denominator)
        .ok_or_else(|| error(constant_degree))?;
    if quotient.degree().is_some_and(|degree| degree != 0) {
        return Err(error(constant_degree));
    }
    Ok(quotient.coefficient(0))
}

fn exact_quotient(numerator: &UniPolynomial, denominator: &UniPolynomial) -> UniPolynomial {
    numerator
        .exact_quotient(denominator)
        .expect("divisor is a factor by construction")
}

#[derive(Clone)]
struct Jet(Vec<UniPolynomial>);

impl Jet {
    fn zero(depth: usize) -> Self {
        Self(vec![UniPolynomial::zero(); depth + 1])
    }

    fn one(depth: usize) -> Self {
        let mut jet = Self::zero(depth);
        jet.0[0] = UniPolynomial::one();
        jet
    }

    fn divide_linear(&mut self, constant: &BigRational, linear: &UniPolynomial) {
        // Solve (constant + t·linear)·quotient = input, coefficient by coefficient.
        let reciprocal = constant.recip();
        self.0[0] = self.0[0].scale(&reciprocal);
        for n in 1..self.0.len() {
            self.0[n] = self.0[n]
                .sub(&linear.mul(&self.0[n - 1]))
                .scale(&reciprocal);
        }
    }

    fn scale(&self, polynomial: &UniPolynomial) -> Self {
        Self(self.0.iter().map(|value| value.mul(polynomial)).collect())
    }

    fn sub(&self, other: &Self) -> Self {
        Self(
            self.0
                .iter()
                .zip(&other.0)
                .map(|(left, right)| left.sub(right))
                .collect(),
        )
    }

    fn mul(&self, other: &Self) -> Self {
        Self(
            (0..self.0.len())
                .map(|n| {
                    (0..=n).fold(UniPolynomial::zero(), |sum, j| {
                        sum.sub(&self.0[j].mul(&other.0[n - j]).neg())
                    })
                })
                .collect(),
        )
    }
}

fn diagonal_euler(point: &[&Diagram]) -> UniPolynomial {
    tangent_weights(point)
        .filter(|weight| weight.colors.0 == weight.colors.1)
        .fold(UniPolynomial::one(), |product, weight| {
            product.mul(&weight.on_ray())
        })
}

fn tangent_weights<'a>(point: &'a [&'a Diagram]) -> impl Iterator<Item = NekrasovWeight> + 'a {
    point.iter().enumerate().flat_map(move |(i, own)| {
        own.boxes().flat_map(move |(row, column)| {
            point
                .iter()
                .enumerate()
                .flat_map(move |(j, other)| own.weights(row, column, other, (i, j)))
        })
    })
}

fn check_fixed_point_budget(
    colors: usize,
    order: usize,
    limit: usize,
) -> Result<(), NekrasovError> {
    if order > MAX_NUMERIC_INSTANTON_ORDER {
        return Err(NekrasovError::LimitOrder { order });
    }
    if order == 0 {
        return Ok(());
    }
    if colors > limit {
        return Err(NekrasovError::SymbolicFixedPointBudget { instanton: 1 });
    }
    // Coefficients of ∏_{d=1}^order (1 - q^d)^(-colors), without constructing diagrams.
    let mut counts = vec![0_usize; order + 1];
    counts[0] = 1;
    for _ in 0..colors {
        for size in 1..=order {
            for charge in size..=order {
                counts[charge] = counts[charge].saturating_add(counts[charge - size]);
            }
        }
    }
    if let Some(instanton) = counts.iter().position(|&n| n > limit) {
        return Err(NekrasovError::SymbolicFixedPointBudget { instanton });
    }
    Ok(())
}

fn for_each_fixed_point(
    diagrams: &[Vec<Diagram>],
    colors: usize,
    charge: usize,
    mut visit: impl FnMut(&[&Diagram]),
) {
    let result = visit_fixed_points(diagrams, colors, charge, |point| {
        visit(point);
        Ok::<(), Infallible>(())
    });
    match result {
        Ok(()) => {}
        Err(never) => match never {},
    }
}

fn visit_fixed_points<E>(
    diagrams: &[Vec<Diagram>],
    colors: usize,
    charge: usize,
    mut visit: impl FnMut(&[&Diagram]) -> Result<(), E>,
) -> Result<(), E> {
    let mut active = vec![&diagrams[0][0]; colors];
    assign_colors(diagrams, &mut active, 0, charge, &mut visit)
}

fn assign_colors<'a, E>(
    diagrams: &'a [Vec<Diagram>],
    active: &mut [&'a Diagram],
    first: usize,
    charge: usize,
    visit: &mut impl FnMut(&[&Diagram]) -> Result<(), E>,
) -> Result<(), E> {
    if charge == 0 {
        return visit(active);
    }
    for color in first..active.len() {
        for (size, choices) in diagrams.iter().enumerate().take(charge + 1).skip(1) {
            for diagram in choices {
                active[color] = diagram;
                assign_colors(diagrams, active, color + 1, charge - size, visit)?;
            }
        }
        active[color] = &diagrams[0][0];
    }
    Ok(())
}

fn diagrams_by_size(order: usize) -> Vec<Vec<Diagram>> {
    (0..=order)
        .map(|size| {
            let mut choices = Vec::new();
            enumerate_partitions(size, size, &mut Vec::new(), &mut choices);
            choices
        })
        .collect()
}

fn enumerate_partitions(
    charge: usize,
    max_row: usize,
    rows: &mut Vec<usize>,
    output: &mut Vec<Diagram>,
) {
    if charge == 0 {
        output.push(Diagram::new(rows));
        return;
    }
    for row in (1..=max_row.min(charge)).rev() {
        rows.push(row);
        enumerate_partitions(charge - row, row, rows, output);
        rows.pop();
    }
}

struct Diagram {
    rows: Box<[usize]>,
    columns: Box<[usize]>,
}

impl Diagram {
    fn new(rows: &[usize]) -> Self {
        let width = rows.first().copied().unwrap_or_default();
        let mut height = rows.len();
        let columns = (1..=width)
            .map(|column| {
                while height != 0 && rows[height - 1] < column {
                    height -= 1;
                }
                height
            })
            .collect();
        Self {
            rows: rows.into(),
            columns,
        }
    }

    fn boxes(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.rows
            .iter()
            .enumerate()
            .flat_map(|(row, &width)| (0..width).map(move |column| (row, column)))
    }

    fn weights(
        &self,
        row: usize,
        column: usize,
        other: &Self,
        colors: (usize, usize),
    ) -> [NekrasovWeight; 2] {
        let height = other.columns.get(column).copied().unwrap_or_default();
        let first = BigInt::from(row + 1) - BigInt::from(height);
        let second = BigInt::from(self.rows[row] - column);
        let complement = NekrasovWeight {
            colors: (colors.1, colors.0),
            first: BigInt::one() - &first,
            second: BigInt::one() - &second,
        };
        [
            NekrasovWeight {
                colors,
                first,
                second,
            },
            complement,
        ]
    }
}
