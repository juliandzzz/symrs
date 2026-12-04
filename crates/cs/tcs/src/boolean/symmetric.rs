//! Hamming-weight interpolation and exact approximate degree for symmetric Boolean functions.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::{
    LinearProgramError, LinearProgramLimits, LinearProgramOutcome, OptimalityCertificate,
    StandardFormLinearProgram,
};

use super::{
    BooleanFunction, RationalCubeFunction, nonnegative_tolerance, normalize_rational,
    require_work_product,
};
use crate::{TcsError, TcsLimits};

/// A polynomial `Σ_k c_k binom(w, k)` in the Hamming weight `w`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightPolynomial {
    coefficients: Vec<BigRational>,
}

/// A Boolean function represented by one value at each weight `0..=n`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymmetricFunction {
    by_weight: Vec<bool>,
}

/// Feasible approximation and, at positive degree, a lower-degree dual witness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymmetricApproximation {
    polynomial: WeightPolynomial,
    lower_degree_witness: Option<Vec<BigRational>>,
}

impl WeightPolynomial {
    /// Constructs a polynomial in the binomial basis, from lowest degree up.
    ///
    /// # Errors
    ///
    /// Rejects a malformed coefficient or exhausted state or work limits.
    pub fn from_binomial_coefficients(
        coefficients: Vec<BigRational>,
        limits: &TcsLimits,
    ) -> Result<Self, TcsError> {
        limits.require_states(coefficients.len())?;
        limits.require_work(coefficients.len())?;
        let coefficients = coefficients
            .into_iter()
            .map(normalize_rational)
            .collect::<Result<_, _>>()?;
        Ok(Self::canonical(coefficients))
    }

    /// Binomial-basis coefficients with no trailing zero (empty for the zero polynomial).
    pub fn binomial_coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Exact degree, with the convention that the zero polynomial has degree zero.
    pub fn degree(&self) -> usize {
        self.coefficients.len().saturating_sub(1)
    }

    /// Exact value at the given nonnegative integer weight.
    pub fn evaluate(&self, weight: usize) -> BigRational {
        self.coefficients
            .iter()
            .zip(binomial_basis(weight))
            .map(|(coefficient, choose)| coefficient * choose)
            .sum()
    }

    fn interpolate(mut values: Vec<BigRational>) -> Self {
        let mut coefficients = Vec::with_capacity(values.len());
        while let Some(first) = values.first() {
            coefficients.push(first.clone());
            for j in 1..values.len() {
                values[j - 1] = &values[j] - &values[j - 1];
            }
            values.pop();
        }
        Self::canonical(coefficients)
    }

    fn canonical(mut coefficients: Vec<BigRational>) -> Self {
        while coefficients.last().is_some_and(Zero::is_zero) {
            coefficients.pop();
        }
        Self { coefficients }
    }
}

impl SymmetricFunction {
    /// Constructs a symmetric Boolean function from values in increasing weight order.
    ///
    /// # Errors
    ///
    /// Rejects a missing weight-zero value or a table exceeding the state limit.
    pub fn from_weight_values(by_weight: Vec<bool>, limits: &TcsLimits) -> Result<Self, TcsError> {
        if by_weight.is_empty() {
            return Err(TcsError::InvalidInput(
                "a symmetric table must include weight zero",
            ));
        }
        limits.require_states(by_weight.len())?;
        Ok(Self { by_weight })
    }

    /// Converts an explicitly symmetric full truth table.
    ///
    /// # Errors
    ///
    /// Rejects a nonsymmetric truth table or exhausted state or work limits.
    pub fn from_truth_table(table: &BooleanFunction, limits: &TcsLimits) -> Result<Self, TcsError> {
        limits.require_states(table.variables() + 1)?;
        require_work_product(limits, &[table.values().len(), 2])?;
        let by_weight = (0..=table.variables())
            .map(|w| table.values()[(1 << w) - 1])
            .collect::<Vec<_>>();
        if table
            .values()
            .iter()
            .enumerate()
            .any(|(x, &value)| by_weight[x.count_ones() as usize] != value)
        {
            return Err(TcsError::InvalidInput(
                "truth table is not invariant by Hamming weight",
            ));
        }
        Ok(Self { by_weight })
    }

    /// Values of the symmetric function in increasing Hamming-weight order.
    pub fn weight_values(&self) -> &[bool] {
        &self.by_weight
    }

    /// Number of cube coordinates, independent of full truth-table representability.
    pub fn variables(&self) -> usize {
        self.by_weight.len() - 1
    }

    /// Exact `ε`-approximate degree of the `0/1` encoding, with both certificates.
    ///
    /// The error is a uniform (closed) bound on every cube point; averaging over
    /// coordinate permutations reduces the problem to univariate approximation
    /// on the integer weights `0..=n`. No error bound is claimed between weights.
    ///
    /// # Errors
    ///
    /// Rejects malformed or negative tolerances, solver failures, and exhausted budgets.
    pub fn approximate_degree(
        &self,
        epsilon: &BigRational,
        limits: &TcsLimits,
    ) -> Result<SymmetricApproximation, TcsError> {
        let epsilon = nonnegative_tolerance(epsilon)?;
        let points = self.by_weight.len();
        limits.require_states(points)?;
        limits.require_work(points)?;
        let half = BigRational::new(1.into(), 2.into());
        let differing = self
            .by_weight
            .iter()
            .position(|&value| value != self.by_weight[0]);
        let (Some(differing), true) = (differing, epsilon < half) else {
            let constant = if differing.is_some() {
                half
            } else {
                indicator(self.by_weight[0])
            };
            return Ok(SymmetricApproximation {
                polynomial: WeightPolynomial::canonical(vec![constant]),
                lower_degree_witness: None,
            });
        };

        let n = self.variables();
        let verification_work = points
            .checked_mul(points)
            .and_then(|size| size.checked_mul(4))
            .ok_or(TcsError::LimitExceeded(
                "symmetric degree verification work",
            ))?;
        limits.require_work(verification_work)?;
        let trials = usize::BITS - (n - 1).leading_zeros();
        let trial_budget = (limits.max_work - verification_work)
            .checked_div(trials as usize)
            .unwrap_or(0);
        let (mut lower, mut upper) = (0, n);
        let mut witness = vec![BigRational::zero(); points];
        witness[0] = if self.by_weight[0] {
            half.clone()
        } else {
            -&half
        };
        witness[differing] = -&witness[0];
        let mut approximant = None;
        while upper - lower > 1 {
            let midpoint = lower + (upper - lower) / 2;
            let optimum = self.minimax(midpoint, trial_budget, limits)?;
            if optimum.objective_value <= epsilon {
                upper = midpoint;
                approximant = Some(WeightPolynomial::canonical(
                    optimum.boundedness.dual_multipliers[..=midpoint].to_vec(),
                ));
            } else {
                lower = midpoint;
                witness = optimum
                    .primal
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|[plus, minus]| plus - minus)
                    .collect();
            }
        }
        let polynomial = approximant.unwrap_or_else(|| {
            WeightPolynomial::interpolate(self.by_weight.iter().copied().map(indicator).collect())
        });
        if !self.verify_approximant(&polynomial, &epsilon, limits)?
            || !self.verify_dual_polynomial(lower, &epsilon, &witness, limits)?
        {
            return Err(LinearProgramError::InvariantViolation(
                "symmetric degree certificates failed exact verification",
            )
            .into());
        }
        Ok(SymmetricApproximation {
            polynomial,
            lower_degree_witness: Some(witness),
        })
    }

    /// Independently checks the uniform error of an upper-bound certificate.
    ///
    /// # Errors
    ///
    /// Rejects a malformed or negative tolerance, or exhausted state or work limits.
    pub fn verify_approximant(
        &self,
        polynomial: &WeightPolynomial,
        epsilon: &BigRational,
        limits: &TcsLimits,
    ) -> Result<bool, TcsError> {
        let epsilon = nonnegative_tolerance(epsilon)?;
        limits.require_states(self.by_weight.len())?;
        let terms = polynomial
            .binomial_coefficients()
            .len()
            .min(self.by_weight.len());
        require_work_product(limits, &[self.by_weight.len(), terms + 1])?;
        Ok(self
            .by_weight
            .iter()
            .enumerate()
            .all(|(w, &value)| (polynomial.evaluate(w) - indicator(value)).abs() <= epsilon))
    }

    /// Checks a lower-bound witness as signed mass on each weight layer, with L1
    /// norm one, zero binomial moments through `degree`, and correlation `> epsilon`.
    /// Each mass can be distributed uniformly over its layer to lift this to a cube witness.
    ///
    /// # Errors
    ///
    /// Rejects malformed rational data, negative tolerance, or exhausted limits.
    pub fn verify_dual_polynomial(
        &self,
        degree: usize,
        epsilon: &BigRational,
        witness: &[BigRational],
        limits: &TcsLimits,
    ) -> Result<bool, TcsError> {
        let epsilon = nonnegative_tolerance(epsilon)?;
        if witness.len() != self.by_weight.len() || degree >= self.variables() {
            return Ok(false);
        }
        limits.require_states(witness.len())?;
        require_work_product(limits, &[witness.len(), degree + 3])?;
        let mut norm = BigRational::zero();
        let mut correlation = BigRational::zero();
        let mut moments = vec![BigRational::zero(); degree + 1];
        for (weight, (mass, &value)) in witness.iter().zip(&self.by_weight).enumerate() {
            let mass = normalize_rational(mass.clone())?;
            norm += mass.abs();
            if value {
                correlation += &mass;
            }
            for (moment, choose) in moments.iter_mut().zip(binomial_basis(weight)) {
                *moment += &mass * choose;
            }
        }
        Ok(norm.is_one() && correlation > epsilon && moments.iter().all(Zero::is_zero))
    }

    fn minimax(
        &self,
        degree: usize,
        budget: usize,
        limits: &TcsLimits,
    ) -> Result<OptimalityCertificate, TcsError> {
        let points = self.by_weight.len();
        let rows = degree + 2;
        let variables = points
            .checked_mul(2)
            .ok_or(TcsError::LimitExceeded("symmetric LP columns"))?;
        let columns = variables
            .checked_add(rows)
            .and_then(|count| count.checked_add(1))
            .ok_or(TcsError::LimitExceeded("symmetric LP tableau width"))?;
        limits.require_matrix(rows, columns)?;
        let cells = rows * columns;
        let setup = cells
            .checked_mul(rows + 16)
            .ok_or(TcsError::LimitExceeded("symmetric LP setup work"))?;
        let pivot_work = cells
            .checked_mul(4)
            .ok_or(TcsError::LimitExceeded("symmetric LP pivot work"))?;
        let pivot_budget = budget
            .checked_sub(setup)
            .ok_or(TcsError::LimitExceeded("symmetric LP work"))?
            / pivot_work;

        // Maximize f·(u-v) with moments zero and mass(u+v)=1. The equality
        // multipliers for moments are primal polynomial coefficients, and the
        // last multiplier bounds the error on both sides at every weight.
        let mut matrix = (0..=degree)
            .map(|moment| moment_row(variables, moment))
            .collect::<Vec<_>>();
        matrix.push(vec![BigRational::one(); variables]);
        let mut rhs = vec![BigRational::zero(); degree + 1];
        rhs.push(BigRational::one());
        let objective = self
            .by_weight
            .iter()
            .flat_map(|&value| {
                let value = indicator(value);
                [value.clone(), -value]
            })
            .collect();
        let lp = StandardFormLinearProgram::new(matrix, rhs, objective)?;
        let solver_limits = LinearProgramLimits {
            max_variables: variables,
            max_constraints: rows,
            max_pivots: pivot_budget,
            max_tableau_cells: limits.max_matrix_entries,
            ..LinearProgramLimits::default()
        };
        match lp.solve_with_limits(solver_limits) {
            Ok(LinearProgramOutcome::Optimal(certificate)) => Ok(certificate),
            Ok(_) => Err(LinearProgramError::InvariantViolation(
                "symmetric dual LP is feasible and bounded",
            )
            .into()),
            Err(LinearProgramError::ResourceLimit { .. }) => {
                Err(TcsError::LimitExceeded("symmetric LP solver resources"))
            }
            Err(error) => Err(error.into()),
        }
    }
}

impl SymmetricApproximation {
    /// Minimum degree meeting the requested uniform error bound.
    pub fn degree(&self) -> usize {
        self.polynomial.degree()
    }

    /// Polynomial meeting the requested bound, of minimum degree.
    pub fn polynomial(&self) -> &WeightPolynomial {
        &self.polynomial
    }

    /// Witness ruling out degree `self.degree() - 1`, or absent at degree zero.
    pub fn lower_degree_witness(&self) -> Option<&[BigRational]> {
        self.lower_degree_witness.as_deref()
    }
}

/// Minsky–Papert symmetrization: interpolate the exact average on each weight
/// layer. The resulting univariate degree is at most the multilinear degree on the cube.
///
/// # Errors
///
/// Rejects a layer scan or exact interpolation exceeding the supplied limits.
pub fn symmetrize(
    table: &RationalCubeFunction,
    limits: &TcsLimits,
) -> Result<WeightPolynomial, TcsError> {
    let points = table.variables() + 1;
    limits.require_states(points)?;
    let work = points
        .checked_mul(points)
        .and_then(|cost| cost.checked_add(table.values().len()))
        .ok_or(TcsError::LimitExceeded("symmetrization work"))?;
    limits.require_work(work)?;
    let mut masses = vec![BigRational::zero(); points];
    let mut counts = vec![0_usize; points];
    for (x, value) in table.values().iter().enumerate() {
        let weight = x.count_ones() as usize;
        masses[weight] += value;
        counts[weight] += 1;
    }
    for (mass, count) in masses.iter_mut().zip(counts) {
        *mass /= BigInt::from(count);
    }
    Ok(WeightPolynomial::interpolate(masses))
}

fn indicator(value: bool) -> BigRational {
    if value {
        BigRational::one()
    } else {
        BigRational::zero()
    }
}

fn binomial_basis(weight: usize) -> impl Iterator<Item = BigInt> {
    let mut choose = BigInt::one();
    (0..=weight).map(move |k| {
        let coefficient = choose.clone();
        if k < weight {
            choose *= weight - k;
            choose /= k + 1;
        }
        coefficient
    })
}

fn moment_row(variables: usize, moment: usize) -> Vec<BigRational> {
    let mut row = vec![BigRational::zero(); variables];
    let mut choose = BigInt::one();
    for (w, pair) in row
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .enumerate()
        .skip(moment)
    {
        pair[0] = BigRational::from_integer(choose.clone());
        pair[1] = BigRational::from_integer(-&choose);
        choose *= w + 1;
        choose /= w + 1 - moment;
    }
    row
}
