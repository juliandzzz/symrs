//! Exact harmonic analysis and query measures on the Boolean cube.
//!
//! Cube points and subsets are indexed by bit masks, with coordinate zero in
//! the least significant bit. Boolean Fourier analysis uses the sign encoding
//! `false → +1`, `true → -1`; approximate degree uses the `0/1` encoding.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use rayon::prelude::*;
use symrs_core::{Expr, Symbol};

use crate::{TcsError, TcsLimits};

mod minimax;
mod polynomial;
mod query;
mod symmetric;

pub use minimax::{WalshApproximation, minimax_walsh_approximation};
pub use polynomial::symmetrize_polynomial;
pub use query::{Certificate, Sensitivity};
pub use symmetric::{SymmetricApproximation, SymmetricFunction, WeightPolynomial, symmetrize};

/// An exact cube table indexed by point mask, with positive power-of-two length.
///
/// The default value type is `bool`; use [`RationalCubeFunction`] (or
/// [`BooleanFunction::from_rational_values`]) for arbitrary exact rational values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BooleanFunction<Value = bool> {
    values: Vec<Value>,
}

/// A rational-valued function on the cube, including non-Boolean values.
pub type RationalCubeFunction = BooleanFunction<BigRational>;

/// Normalized coefficients `f̂(S) = E_x[f(x)(-1)^(popcount(S & x))]`, in mask order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalshSpectrum {
    coefficients: Vec<BigRational>,
}

impl<Value> BooleanFunction<Value> {
    /// The number of input coordinates.
    pub fn variables(&self) -> usize {
        cube_dimension(self.values.len())
    }

    /// Values in numeric mask order.
    pub fn values(&self) -> &[Value] {
        &self.values
    }
}

impl BooleanFunction<BigRational> {
    /// Constructs a rational-valued cube table, including a one-entry constant.
    ///
    /// # Errors
    ///
    /// Rejects an invalid shape, a raw fraction with zero denominator, or exhausted limits.
    pub fn from_rational_values(
        values: Vec<BigRational>,
        limits: &TcsLimits,
    ) -> Result<Self, TcsError> {
        validate_cube_length(values.len(), limits)?;
        limits.require_work(values.len())?;
        let values = values
            .into_iter()
            .map(normalize_rational)
            .collect::<Result<_, _>>()?;
        Ok(Self { values })
    }

    /// Uniform mean of `f(x)^2`, evaluated directly in the point domain.
    pub fn mean_square(&self) -> BigRational {
        self.values
            .iter()
            .map(|value| value * value)
            .sum::<BigRational>()
            / BigInt::from(self.values.len())
    }

    /// Variance under the uniform cube distribution, evaluated in the point domain.
    pub fn variance(&self) -> BigRational {
        let mean =
            self.values.iter().cloned().sum::<BigRational>() / BigInt::from(self.values.len());
        self.mean_square() - &mean * &mean
    }

    /// Exact normalized fast Walsh transform.
    ///
    /// # Errors
    ///
    /// Rejects a transform exceeding the supplied state or work limits.
    pub fn fourier(&self, limits: &TcsLimits) -> Result<WalshSpectrum, TcsError> {
        require_transform(limits, self.values.len(), 2)?;
        Ok(WalshSpectrum::transform(self.values.clone()))
    }

    /// Checks a full-cube dual polynomial certifying that uniform approximation by
    /// degree at most `degree` incurs error strictly larger than `epsilon`.
    /// The witness is a signed mass on cube points, with sum of absolute masses one,
    /// zero correlation with all characters of degree at most `degree`, and
    /// signed correlation `Σ_x witness[x] f(x) > epsilon`.
    ///
    /// # Errors
    ///
    /// Rejects invalid rational data, negative error tolerance, or exhausted limits.
    pub fn verify_dual_polynomial(
        &self,
        degree: usize,
        epsilon: &BigRational,
        witness: &[BigRational],
        limits: &TcsLimits,
    ) -> Result<bool, TcsError> {
        verify_dual_witness(
            self.values.len(),
            degree,
            epsilon,
            witness,
            limits,
            |x, mass| mass * &self.values[x],
        )
    }
}

impl BooleanFunction {
    /// Constructs a truth table. A single value represents a zero-variable function.
    ///
    /// # Errors
    ///
    /// Rejects a non-power-of-two length or a table exceeding the state limit.
    pub fn from_values(values: Vec<bool>, limits: &TcsLimits) -> Result<Self, TcsError> {
        validate_cube_length(values.len(), limits)?;
        Ok(Self { values })
    }

    /// Conjunction, including the empty (true) conjunction.
    ///
    /// # Errors
    ///
    /// Rejects cube dimensions exceeding representability or the given limits.
    pub fn and(variables: usize, limits: &TcsLimits) -> Result<Self, TcsError> {
        Self::threshold(variables, variables, limits)
    }

    /// Disjunction, including the empty (false) disjunction.
    ///
    /// # Errors
    ///
    /// Rejects cube dimensions exceeding representability or the given limits.
    pub fn or(variables: usize, limits: &TcsLimits) -> Result<Self, TcsError> {
        Self::threshold(variables, 1, limits)
    }

    /// Odd parity, including false parity of zero variables.
    ///
    /// # Errors
    ///
    /// Rejects cube dimensions exceeding representability or the given limits.
    pub fn parity(variables: usize, limits: &TcsLimits) -> Result<Self, TcsError> {
        Self::tabulate(variables, 1, limits, |x| x.count_ones() % 2 == 1)
    }

    /// Strict majority: ties are false.
    ///
    /// # Errors
    ///
    /// Rejects cube dimensions exceeding representability or the given limits.
    pub fn majority(variables: usize, limits: &TcsLimits) -> Result<Self, TcsError> {
        Self::threshold(variables, variables / 2 + 1, limits)
    }

    /// True exactly when the number of set bits is at least `minimum_ones`.
    ///
    /// # Errors
    ///
    /// Rejects cube dimensions exceeding representability or the given limits.
    pub fn threshold(
        variables: usize,
        minimum_ones: usize,
        limits: &TcsLimits,
    ) -> Result<Self, TcsError> {
        Self::tabulate(variables, 1, limits, |x| {
            x.count_ones() as usize >= minimum_ones
        })
    }

    /// OR of `tribes` conjunctions on consecutive disjoint blocks of `width` bits.
    ///
    /// # Errors
    ///
    /// Rejects arithmetic overflow or cube dimensions exceeding the given limits.
    pub fn tribes(tribes: usize, width: usize, limits: &TcsLimits) -> Result<Self, TcsError> {
        if tribes == 0 || width == 0 {
            return Self::tabulate(0, 1, limits, |_| tribes != 0);
        }
        let variables = tribes
            .checked_mul(width)
            .ok_or(TcsError::LimitExceeded("tribes arity"))?;
        Self::tabulate(variables, tribes, limits, |x| {
            let mask = (1 << width) - 1;
            (0..tribes).any(|tribe| (x >> (tribe * width)) & mask == mask)
        })
    }

    /// Selects one of `2^address_bits` data bits using the low `address_bits` bits.
    /// Data bits follow the address bits in increasing address order.
    ///
    /// # Errors
    ///
    /// Rejects arithmetic overflow or cube dimensions exceeding the given limits.
    pub fn address(address_bits: usize, limits: &TcsLimits) -> Result<Self, TcsError> {
        let data_bits = mask_cube_size(address_bits)?;
        let variables = address_bits
            .checked_add(data_bits)
            .ok_or(TcsError::LimitExceeded("address arity"))?;
        Self::tabulate(variables, 1, limits, |x| {
            let address = x & (data_bits - 1);
            x & (1 << (address_bits + address)) != 0
        })
    }

    /// Converts the truth table to `(-1)^f`, the input convention for Boolean Fourier analysis.
    ///
    /// # Errors
    ///
    /// Rejects a conversion exceeding the supplied state or work limits.
    pub fn sign_values(&self, limits: &TcsLimits) -> Result<RationalCubeFunction, TcsError> {
        limits.require_states(self.values.len())?;
        limits.require_work(self.values.len())?;
        Ok(RationalCubeFunction {
            values: self.signed_table(),
        })
    }

    /// Exact normalized Walsh transform of `(-1)^f`.
    ///
    /// # Errors
    ///
    /// Rejects a transform exceeding the supplied state or work limits.
    pub fn fourier(&self, limits: &TcsLimits) -> Result<WalshSpectrum, TcsError> {
        require_transform(limits, self.values.len(), 2)?;
        Ok(WalshSpectrum::transform(self.signed_table()))
    }

    /// Checks a full-cube dual degree witness against `(-1)^f`.
    /// See [`RationalCubeFunction::verify_dual_polynomial`] for the normalization.
    ///
    /// # Errors
    ///
    /// Rejects invalid rational data, negative error tolerance, or exhausted limits.
    pub fn verify_dual_polynomial(
        &self,
        degree: usize,
        epsilon: &BigRational,
        witness: &[BigRational],
        limits: &TcsLimits,
    ) -> Result<bool, TcsError> {
        verify_dual_witness(
            self.values.len(),
            degree,
            epsilon,
            witness,
            limits,
            |x, mass| {
                if self.values[x] { -mass } else { mass.clone() }
            },
        )
    }

    fn signed_table(&self) -> Vec<BigRational> {
        let one = BigRational::one();
        let minus_one = -&one;
        self.values
            .iter()
            .map(|&bit| if bit { minus_one.clone() } else { one.clone() })
            .collect()
    }

    fn tabulate(
        variables: usize,
        cost_per_point: usize,
        limits: &TcsLimits,
        predicate: impl Fn(usize) -> bool + Send + Sync,
    ) -> Result<Self, TcsError> {
        let count = mask_cube_size(variables)?;
        limits.require_states(count)?;
        require_work_product(limits, &[count, cost_per_point])?;
        let values = if count >= PARALLEL_CUBE_MIN {
            (0..count).into_par_iter().map(predicate).collect()
        } else {
            (0..count).map(predicate).collect()
        };
        Ok(Self { values })
    }
}

impl WalshSpectrum {
    /// Coefficients in numeric subset order, including zeros.
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Exact inversion of the normalized Walsh transform.
    ///
    /// # Errors
    ///
    /// Rejects a transform exceeding the supplied state or work limits.
    pub fn inverse(&self, limits: &TcsLimits) -> Result<RationalCubeFunction, TcsError> {
        require_transform(limits, self.coefficients.len(), 1)?;
        let mut values = self.coefficients.clone();
        hadamard(&mut values);
        Ok(RationalCubeFunction { values })
    }

    /// Sum of squared coefficients; by Parseval it equals the point-domain mean square.
    pub fn parseval_sum(&self) -> BigRational {
        self.coefficients.iter().map(|value| value * value).sum()
    }

    /// Compares the exact spectral squared mass with the point-domain mean square.
    /// This checks the Parseval identity, not agreement of individual coefficients.
    pub fn verify_parseval(&self, function: &RationalCubeFunction) -> bool {
        self.coefficients.len() == function.values().len()
            && self.parseval_sum() == function.mean_square()
    }

    /// Variance under the uniform cube distribution (squared mass off the constant mode).
    pub fn variance(&self) -> BigRational {
        self.coefficients[1..]
            .iter()
            .map(|value| value * value)
            .sum()
    }

    /// Largest cardinality of a nonzero coefficient subset (zero for the zero function).
    pub fn degree(&self) -> usize {
        self.coefficients
            .iter()
            .enumerate()
            .filter(|(_, value)| !value.is_zero())
            .map(|(mask, _)| mask.count_ones() as usize)
            .max()
            .unwrap_or(0)
    }

    /// Number of nonzero coefficients.
    pub fn sparsity(&self) -> usize {
        self.coefficients
            .iter()
            .filter(|value| !value.is_zero())
            .count()
    }

    /// Spectral norm `Σ_S |f̂(S)|`.
    pub fn l1_norm(&self) -> BigRational {
        self.coefficients.iter().map(Signed::abs).sum()
    }

    /// Influence `E_x[(f(x)-f(x⊕e_i))²]/4`, equal to flip probability for sign-valued `f`.
    ///
    /// # Errors
    ///
    /// Rejects a coordinate outside the cube.
    pub fn influence(&self, variable: usize) -> Result<BigRational, TcsError> {
        if variable >= cube_dimension(self.coefficients.len()) {
            return Err(TcsError::InvalidInput(
                "influence coordinate is outside the cube",
            ));
        }
        let bit = 1 << variable;
        Ok(self
            .coefficients
            .iter()
            .enumerate()
            .filter(|(mask, _)| mask & bit != 0)
            .map(|(_, value)| value * value)
            .sum())
    }

    /// Sum of influences over every coordinate, `Σ_S |S| f̂(S)²`.
    pub fn total_influence(&self) -> BigRational {
        self.coefficients
            .iter()
            .enumerate()
            .skip(1)
            .map(|(mask, value)| value * value * BigInt::from(mask.count_ones()))
            .sum()
    }

    /// `T_ρ f` in the point domain: coordinate flips are independent, with probability `(1-ρ)/2`.
    ///
    /// # Errors
    ///
    /// Rejects malformed or out-of-range correlations and exhausted state or work limits.
    pub fn noise_operator(
        &self,
        correlation: &BigRational,
        limits: &TcsLimits,
    ) -> Result<RationalCubeFunction, TcsError> {
        require_transform(limits, self.coefficients.len(), 2)?;
        let rho = checked_correlation(correlation)?;
        let mut powers = Vec::with_capacity(cube_dimension(self.coefficients.len()) + 1);
        let mut power = BigRational::one();
        for _ in 0..cube_dimension(self.coefficients.len()) {
            powers.push(power.clone());
            power *= &rho;
        }
        powers.push(power);
        let mut values = self
            .coefficients
            .iter()
            .enumerate()
            .map(|(mask, value)| value * &powers[mask.count_ones() as usize])
            .collect::<Vec<_>>();
        hadamard(&mut values);
        Ok(RationalCubeFunction { values })
    }

    /// `Stab_ρ(f) = E[f(x) T_ρf(x)]` at an exact rational correlation.
    ///
    /// # Errors
    ///
    /// Rejects malformed correlations and correlations outside `[-1, 1]`.
    pub fn noise_stability(&self, correlation: &BigRational) -> Result<BigRational, TcsError> {
        let rho = checked_correlation(correlation)?;
        Ok(self
            .stability_coefficients()
            .into_iter()
            .rev()
            .fold(BigRational::zero(), |sum, mass| sum * &rho + mass))
    }

    /// `Stab_ρ(f)` as an exact polynomial expression in the supplied symbol.
    pub fn noise_stability_expr(&self, correlation: &Symbol) -> Expr {
        let rho = Expr::from(correlation.clone());
        self.stability_coefficients()
            .into_iter()
            .rev()
            .fold(Expr::from(0), |sum, mass| {
                Expr::add([Expr::from(mass), Expr::mul([rho.clone(), sum])])
            })
    }

    /// Level masses in increasing degree order, i.e. the coefficients of `Stab_ρ(f)`.
    pub fn stability_coefficients(&self) -> Vec<BigRational> {
        let mut masses = vec![BigRational::zero(); cube_dimension(self.coefficients.len()) + 1];
        for (mask, value) in self.coefficients.iter().enumerate() {
            masses[mask.count_ones() as usize] += value * value;
        }
        masses
    }

    fn transform(mut coefficients: Vec<BigRational>) -> Self {
        hadamard(&mut coefficients);
        let divisor = BigInt::from(coefficients.len());
        for value in &mut coefficients {
            *value /= &divisor;
        }
        Self { coefficients }
    }
}

fn require_transform(
    limits: &TcsLimits,
    count: usize,
    table_passes: usize,
) -> Result<(), TcsError> {
    limits.require_states(count)?;
    require_work_product(limits, &[count, cube_dimension(count) + table_passes])
}

fn hadamard(values: &mut [BigRational]) {
    let parallel = values.len() >= PARALLEL_CUBE_MIN;
    for stage in 0..cube_dimension(values.len()) {
        let width = 2 << stage;
        if parallel {
            values.par_chunks_exact_mut(width).for_each(butterfly);
        } else {
            values.chunks_exact_mut(width).for_each(butterfly);
        }
    }
}

fn butterfly(row: &mut [BigRational]) {
    let (left, right) = row.split_at_mut(row.len() / 2);
    let combine = |(a, b): (&mut BigRational, &mut BigRational)| {
        let difference = &*a - &*b;
        *a += &*b;
        *b = difference;
    };
    if left.len() >= PARALLEL_CUBE_MIN / 4 {
        left.par_iter_mut()
            .zip(right.par_iter_mut())
            .for_each(combine);
    } else {
        left.iter_mut().zip(right.iter_mut()).for_each(combine);
    }
}

fn checked_correlation(value: &BigRational) -> Result<BigRational, TcsError> {
    let value = normalize_rational(value.clone())?;
    if value.abs() > BigRational::one() {
        return Err(TcsError::InvalidInput(
            "noise correlation must lie in [-1, 1]",
        ));
    }
    Ok(value)
}

fn verify_dual_witness(
    count: usize,
    degree: usize,
    epsilon: &BigRational,
    witness: &[BigRational],
    limits: &TcsLimits,
    weighted_value: impl Fn(usize, &BigRational) -> BigRational,
) -> Result<bool, TcsError> {
    let epsilon = nonnegative_tolerance(epsilon)?;
    if witness.len() != count || degree >= cube_dimension(count) {
        return Ok(false);
    }
    require_transform(limits, count, 3)?;
    let mut norm = BigRational::zero();
    let mut correlation = BigRational::zero();
    let mut transformed = Vec::with_capacity(count);
    for (x, mass) in witness.iter().enumerate() {
        let mass = normalize_rational(mass.clone())?;
        norm += mass.abs();
        correlation += weighted_value(x, &mass);
        transformed.push(mass);
    }
    if !norm.is_one() || correlation <= epsilon {
        return Ok(false);
    }
    hadamard(&mut transformed);
    Ok(transformed
        .iter()
        .enumerate()
        .all(|(mask, value)| mask.count_ones() as usize > degree || value.is_zero()))
}

const PARALLEL_CUBE_MIN: usize = 1 << 14;

fn validate_cube_length(count: usize, limits: &TcsLimits) -> Result<(), TcsError> {
    if !count.is_power_of_two() {
        return Err(TcsError::InvalidInput(
            "cube table length must be a positive power of two",
        ));
    }
    limits.require_states(count)
}

fn cube_dimension(count: usize) -> usize {
    count.trailing_zeros() as usize
}

fn mask_cube_size(variables: usize) -> Result<usize, TcsError> {
    u32::try_from(variables)
        .ok()
        .and_then(|n| 1_usize.checked_shl(n))
        .filter(|&count| isize::try_from(count).is_ok())
        .ok_or(TcsError::LimitExceeded("cube arity"))
}

fn require_work_product(limits: &TcsLimits, factors: &[usize]) -> Result<(), TcsError> {
    let operations = factors
        .iter()
        .copied()
        .try_fold(1_usize, usize::checked_mul)
        .ok_or(TcsError::LimitExceeded("Boolean work count"))?;
    limits.require_work(operations)
}

fn normalize_rational(value: BigRational) -> Result<BigRational, TcsError> {
    let (numerator, denominator) = value.into_raw();
    if denominator.is_zero() {
        return Err(TcsError::InvalidInput(
            "rational denominator must be nonzero",
        ));
    }
    Ok(BigRational::new(numerator, denominator))
}

fn nonnegative_tolerance(error: &BigRational) -> Result<BigRational, TcsError> {
    let error = normalize_rational(error.clone())?;
    if error.is_negative() {
        return Err(TcsError::InvalidInput(
            "approximation error must be nonnegative",
        ));
    }
    Ok(error)
}

#[cfg(test)]
mod tests;
