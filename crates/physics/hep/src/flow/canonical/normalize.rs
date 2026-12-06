//! Lee's normalization of Fuchsian residues over Q(ε).

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationOutcome, factor_multivariate_polynomial,
};
use symrs_algebra::{
    ParametricPolynomial, Polynomial, RationalFunction, RationalFunctionError,
    RationalFunctionMatrixError,
};
use symrs_core::Symbol;

use super::{CanonicalError, Matrix, Pole, Reduction, internal_symbol, map_matrix, regular_point};

#[derive(Default)]
struct Directions {
    negative: Vec<(RationalFunction, Matrix)>,
    positive: Vec<Matrix>,
    negative_blocks: Vec<Matrix>,
    positive_blocks: Vec<Matrix>,
    uniform: Option<Sign>,
}

#[derive(Clone, Copy, PartialEq)]
enum Sign {
    Negative,
    Positive,
}

pub(super) fn normalize(stage: &mut Reduction) -> Result<(), CanonicalError> {
    let eigenvalue = internal_symbol(0, &[stage.epsilon()]);
    let (mut directions, mut norm) = spectrum(stage, &eigenvalue)?;
    while !norm.is_zero() {
        let trial = if let Some(trial) = whole_residue_balance(stage, &directions)? {
            Some(trial)
        } else if let Some(trial) = mutual_balance(stage, &directions)? {
            Some(trial)
        } else if let Some(trial) = block_balance(stage, &directions)? {
            Some(trial)
        } else {
            temporary_balance(stage, &directions)?
        };
        let trial = trial.ok_or_else(|| {
            CanonicalError::Normalization(format!(
                "no full-space, invariant-block, rank-one mutual, or temporary balance for remaining offset norm {norm}"
            ))
        })?;
        let (next_directions, next_norm) = spectrum(&trial, &eigenvalue)?;
        if next_norm >= norm {
            return Err(CanonicalError::Normalization(format!(
                "balance did not decrease offset norm ({norm} to {next_norm})"
            )));
        }
        *stage = trial;
        directions = next_directions;
        norm = next_norm;
    }
    Ok(())
}

fn spectrum(
    stage: &Reduction,
    eigenvalue: &Symbol,
) -> Result<(BTreeMap<Pole, Directions>, BigInt), CanonicalError> {
    let mut norm = BigInt::zero();
    let mut directions = BTreeMap::new();
    for (pole, residue) in stage.residues()? {
        let (local_directions, local_norm) =
            residue_spectrum(&pole, &residue, stage.epsilon(), eigenvalue)?;
        if !local_norm.is_zero() {
            norm += local_norm;
            directions.insert(pole, local_directions);
        }
    }
    Ok((directions, norm))
}

fn residue_spectrum(
    pole: &Pole,
    residue: &Matrix,
    epsilon: &Symbol,
    eigenvalue: &Symbol,
) -> Result<(Directions, BigInt), CanonicalError> {
    let characteristic =
        shifted(residue, &RationalFunction::variable(eigenvalue.clone()))?.determinant()?;
    let polynomial = characteristic.numerator();
    let mut directions = Directions::default();
    let mut norm = BigInt::zero();
    if roots_of_order_epsilon(polynomial, epsilon, eigenvalue) {
        return Ok((directions, norm));
    }

    let outcome = factor_multivariate_polynomial(polynomial).map_err(|error| {
        CanonicalError::Algebra(format!("characteristic polynomial at {pole:?}: {error}"))
    })?;
    let factors = match outcome {
        MultivariateFactorizationOutcome::Complete(factors) => factors,
        MultivariateFactorizationOutcome::Zero => unreachable!("nonzero characteristic polynomial"),
        MultivariateFactorizationOutcome::ResourceExhausted(limit) => {
            return Err(CanonicalError::Normalization(format!(
                "characteristic factorization at {pole:?} reached {limit:?}"
            )));
        }
    };
    let mut negative_count = 0;
    let mut positive_count = 0;
    for factor in factors.factors() {
        let polynomial = factor.polynomial();
        if roots_of_order_epsilon(polynomial, epsilon, eigenvalue) {
            continue;
        }
        let in_eigenvalue = ParametricPolynomial::from_expr(&polynomial.to_expr(), eigenvalue)
            .map_err(|error| CanonicalError::Algebra(error.to_string()))?;
        let degree = in_eigenvalue.degree().expect("nonzero irreducible factor");
        let root_sum = in_eigenvalue
            .coefficient(degree - 1)
            .neg()
            .div(in_eigenvalue.leading_coefficient().expect("nonzero factor"))?;
        let center = if degree == 1 {
            root_sum
        } else {
            root_sum.div(&RationalFunction::from_rational(BigRational::from_integer(
                degree.into(),
            )))?
        };
        let offset = integer_offset(&center, pole, epsilon)?;
        if degree > 1 {
            certify_shared_offset(polynomial, pole, epsilon, eigenvalue, &offset)?;
        }
        let count = degree * factor.multiplicity() as usize;
        norm += offset.abs() * count;
        let negative = offset.is_negative();
        if negative {
            negative_count += count;
        } else {
            positive_count += count;
        }

        let basis: fn(&Matrix) -> Result<Matrix, CanonicalError> = if negative {
            right_nullspace
        } else {
            left_nullspace
        };
        let operator = if degree == 1 {
            let operator = shifted(residue, &center)?;
            let eigenspace = basis(&operator)?;
            if negative {
                directions.negative.push((center, eigenspace));
            } else {
                directions.positive.push(eigenspace);
            }
            operator
        } else {
            polynomial_at_matrix(&in_eigenvalue, residue, degree)?
        };
        if count > 1 {
            let primary = basis(&matrix_power(operator, factor.multiplicity())?)?;
            if negative {
                directions.negative_blocks.push(primary);
            } else {
                directions.positive_blocks.push(primary);
            }
        }
    }
    directions.uniform = if negative_count == residue.rows() {
        Some(Sign::Negative)
    } else if positive_count == residue.rows() {
        Some(Sign::Positive)
    } else {
        None
    };
    Ok((directions, norm))
}

fn polynomial_at_matrix(
    polynomial: &ParametricPolynomial,
    matrix: &Matrix,
    degree: usize,
) -> Result<Matrix, CanonicalError> {
    let identity = Matrix::identity(matrix.rows())?;
    let scalar_matrix = |i| {
        let coefficient = polynomial.coefficient(i);
        map_matrix(&identity, |entry| Ok(entry.mul(&coefficient)?))
    };
    let mut value = scalar_matrix(degree)?;
    for i in (0..degree).rev() {
        value = value.mul(matrix)?.add(&scalar_matrix(i)?)?;
    }
    Ok(value)
}

fn matrix_power(mut base: Matrix, mut exponent: u32) -> Result<Matrix, CanonicalError> {
    let mut result = Matrix::identity(base.rows())?;
    while exponent != 0 {
        if exponent & 1 == 1 {
            result = result.mul(&base)?;
        }
        exponent >>= 1;
        if exponent != 0 {
            base = base.mul(&base)?;
        }
    }
    Ok(result)
}

fn roots_of_order_epsilon(polynomial: &Polynomial, epsilon: &Symbol, eigenvalue: &Symbol) -> bool {
    // If f has degree d in λ, all its roots are O(ε) exactly when the monic
    // polynomial proportional to f(ελ) has ε-regular coefficients.
    let index = |symbol| polynomial.variables().iter().position(|v| v == symbol);
    let Some(lambda) = index(eigenvalue) else {
        return true;
    };
    let eps = index(epsilon);
    let order = |powers: &[u32]| eps.map_or(0, |i| powers[i]);
    let (degree, Reverse(leading_order)) = polynomial
        .terms()
        .map(|(powers, _)| (powers[lambda], Reverse(order(powers))))
        .max()
        .expect("characteristic polynomial and irreducible factors are nonzero");
    let leading_order = u64::from(leading_order);
    polynomial.terms().all(|(powers, _)| {
        u64::from(order(powers)) >= leading_order + u64::from(degree - powers[lambda])
    })
}

fn certify_shared_offset(
    polynomial: &Polynomial,
    pole: &Pole,
    epsilon: &Symbol,
    eigenvalue: &Symbol,
    offset: &BigInt,
) -> Result<(), CanonicalError> {
    // The mean of the roots is only a candidate. Translate the entire factor
    // to certify that every root has this same offset with O(ε) deviation.
    let shift = RationalFunction::from_rational(BigRational::from_integer(offset.clone()));
    let shifted_variable = RationalFunction::variable(eigenvalue.clone()).add(&shift)?;
    let translated = RationalFunction::from_polynomial(polynomial.clone())
        .substitute(&HashMap::from([(eigenvalue.clone(), shifted_variable)]))?;
    if !roots_of_order_epsilon(translated.numerator(), epsilon, eigenvalue) {
        return Err(CanonicalError::Normalization(format!(
            "roots of a nonsplit factor at {pole:?} do not share one integer offset with O(ε) deviation"
        )));
    }
    Ok(())
}

fn integer_offset(
    root: &RationalFunction,
    pole: &Pole,
    epsilon: &Symbol,
) -> Result<BigInt, CanonicalError> {
    match root.evaluate(&HashMap::from([(epsilon.clone(), BigRational::zero())])) {
        Ok(offset) if offset.is_integer() => Ok(offset.to_integer()),
        Ok(offset) => Err(CanonicalError::Normalization(format!(
            "spectrum at {pole:?} has noninteger offset candidate {offset}"
        ))),
        Err(RationalFunctionError::UndefinedAtPoint) => Err(CanonicalError::Normalization(
            format!("eigenvalue or root mean at {pole:?} has a pole at ε=0"),
        )),
        Err(error) => Err(error.into()),
    }
}

fn whole_residue_balance(
    stage: &Reduction,
    directions: &BTreeMap<Pole, Directions>,
) -> Result<Option<Reduction>, CanonicalError> {
    let find = |sign| {
        directions
            .iter()
            .find(|(_, space)| space.uniform == Some(sign))
    };
    let (Some((denominator, _)), Some((numerator, _))) =
        (find(Sign::Negative), find(Sign::Positive))
    else {
        return Ok(None);
    };
    // A scalar balance shifts the entire spectrum without requiring split factors.
    let mut trial = stage.clone();
    trial.balance(
        denominator,
        numerator,
        &Matrix::identity(stage.matrix.rows())?,
    )?;
    Ok(Some(trial))
}

fn mutual_balance(
    stage: &Reduction,
    directions: &BTreeMap<Pole, Directions>,
) -> Result<Option<Reduction>, CanonicalError> {
    let negative = directions
        .iter()
        .flat_map(|(pole, space)| space.negative.iter().map(move |(_, basis)| (pole, basis)));
    let positive = directions
        .iter()
        .flat_map(|(pole, space)| space.positive.iter().map(move |basis| (pole, basis)))
        .collect::<Vec<_>>();
    for (denominator, right) in negative {
        for &(numerator, left) in &positive {
            if denominator != numerator
                && let Some(projector) = rank_one_projector(right, left)?
            {
                let mut trial = stage.clone();
                trial.balance(denominator, numerator, &projector)?;
                return Ok(Some(trial));
            }
        }
    }
    Ok(None)
}

fn block_balance(
    stage: &Reduction,
    directions: &BTreeMap<Pole, Directions>,
) -> Result<Option<Reduction>, CanonicalError> {
    let negative = directions
        .iter()
        .flat_map(|(pole, space)| space.negative_blocks.iter().map(move |basis| (pole, basis)));
    let positive = directions
        .iter()
        .flat_map(|(pole, space)| space.positive_blocks.iter().map(move |basis| (pole, basis)))
        .collect::<Vec<_>>();
    for (denominator, right) in negative {
        for &(numerator, left) in &positive {
            if denominator == numerator || right.columns() != left.rows() {
                continue;
            }
            // A nonsingular pairing VU gives the projector onto U along ker V.
            let dual = match left.mul(right)?.solve(left) {
                Ok(dual) => dual,
                Err(RationalFunctionMatrixError::Singular) => continue,
                Err(error) => return Err(error.into()),
            };
            let mut trial = stage.clone();
            trial.balance(denominator, numerator, &right.mul(&dual)?)?;
            return Ok(Some(trial));
        }
    }
    Ok(None)
}

fn temporary_balance(
    stage: &Reduction,
    directions: &BTreeMap<Pole, Directions>,
) -> Result<Option<Reduction>, CanonicalError> {
    // Lee §6: move one positive unit to a fresh regular point, then cancel it
    // against a negative offset at the original pole before accepting either step.
    // shortcut: balancing through an existing residue requires an additional eigenspace search.
    let auxiliary = regular_point(&stage.poles);
    for (pole, spaces) in directions {
        if spaces.negative.is_empty() {
            continue;
        }
        for left in &spaces.positive {
            let size = left.columns();
            let identity = Matrix::identity(size)?;
            for entries in left.iter_rows() {
                let left = Matrix::new(1, size, entries.to_vec())?;
                // The second pairing depends on the local regular term between the
                // two eigendirections, not on the choice of dual vector for this row.
                let projector = rank_one_projector(&identity, &left)?
                    .expect("a nonzero row pairs with the basis of the regular residue");
                let mut trial = stage.clone();
                trial.balance(&auxiliary, pole, &projector)?;
                let residues = trial.residues()?;
                let aux_left = left_nullspace(&residues[&auxiliary].sub(&identity)?)?;
                for (root, _) in &spaces.negative {
                    let right = shifted(&residues[pole], root)?.nullspace_basis()?;
                    if let Some(projector) = rank_one_projector(&right, &aux_left)? {
                        trial.balance(pole, &auxiliary, &projector)?;
                        return Ok(Some(trial));
                    }
                }
            }
        }
    }
    Ok(None)
}

fn rank_one_projector(right: &Matrix, left: &Matrix) -> Result<Option<Matrix>, CanonicalError> {
    let pairings = left.mul(right)?;
    let Some((index, pairing)) = pairings
        .entries()
        .iter()
        .enumerate()
        .find(|(_, v)| !v.is_zero())
    else {
        return Ok(None);
    };
    let size = right.rows();
    let row = index / pairings.columns();
    let column = index % pairings.columns();
    let dual = &left.entries()[row * size..(row + 1) * size];
    let scaled_dual = dual
        .iter()
        .map(|value| value.div(pairing))
        .collect::<Result<Vec<_>, _>>()?;
    let mut entries = Vec::new();
    for row in right.iter_rows() {
        let u = &row[column];
        for v in &scaled_dual {
            entries.push(u.mul(v)?);
        }
    }
    Ok(Some(Matrix::new(size, size, entries)?))
}

fn shifted(matrix: &Matrix, scalar: &RationalFunction) -> Result<Matrix, CanonicalError> {
    let identity = Matrix::identity(matrix.rows())?;
    Ok(matrix.sub(&map_matrix(&identity, |entry| Ok(entry.mul(scalar)?))?)?)
}

fn right_nullspace(operator: &Matrix) -> Result<Matrix, CanonicalError> {
    Ok(operator.nullspace_basis()?)
}

fn left_nullspace(operator: &Matrix) -> Result<Matrix, CanonicalError> {
    Ok(operator.transpose()?.nullspace_basis()?.transpose()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_mutual_balances_normalize_a_finite_pole_and_infinity() {
        let x = Symbol::new("x");
        let epsilon = Symbol::new("eps");
        let t = RationalFunction::variable(x.clone());
        let eps = RationalFunction::variable(epsilon.clone());
        let offset = RationalFunction::from_rational(BigRational::from_integer(2.into()));
        let zero = RationalFunction::zero();
        let first = eps.add(&offset).unwrap().div(&t).unwrap();
        let second = eps.div(&t).unwrap();
        let matrix = Matrix::new(2, 2, vec![first, zero.clone(), zero.clone(), second]).unwrap();
        let mut stage = Reduction::new(matrix, x, epsilon).unwrap();

        normalize(&mut stage).unwrap();

        let residues = stage.residues().unwrap();
        assert_eq!(
            residues[&Pole::Finite(BigRational::zero())].entries(),
            &[eps.clone(), zero.clone(), zero.clone(), eps.clone()]
        );
        assert_eq!(
            residues[&Pole::Infinity].entries(),
            &[eps.neg(), zero.clone(), zero, eps.neg()]
        );
    }

    #[test]
    fn whole_residue_balances_shift_nonsplit_integer_offsets() {
        let x = Symbol::new("x");
        let epsilon = Symbol::new("eps");
        let t = RationalFunction::variable(x.clone());
        let eps = RationalFunction::variable(epsilon.clone());
        let offset = RationalFunction::from_rational(BigRational::from_integer(2.into()));
        let twice_eps = eps.mul(&offset).unwrap();
        let residue = Matrix::from_rows(vec![
            vec![offset.clone(), twice_eps.clone()],
            vec![eps.clone(), offset],
        ])
        .unwrap();
        let matrix = map_matrix(&residue, |entry| Ok(entry.div(&t)?)).unwrap();
        let mut stage = Reduction::new(matrix, x, epsilon).unwrap();

        normalize(&mut stage).unwrap();

        let residues = stage.residues().unwrap();
        assert_eq!(
            residues[&Pole::Finite(BigRational::zero())].entries(),
            &[
                RationalFunction::zero(),
                twice_eps,
                eps,
                RationalFunction::zero()
            ],
        );
    }

    #[test]
    fn block_balance_selects_a_nonsplit_shifted_primary_space() {
        let x = Symbol::new("x");
        let epsilon = Symbol::new("eps");
        let t = RationalFunction::variable(x.clone());
        let eps = RationalFunction::variable(epsilon.clone());
        let zero = RationalFunction::zero();
        let one = RationalFunction::one();
        let two = one.add(&one).unwrap();
        let twice_eps = eps.mul(&two).unwrap();
        let residue = Matrix::from_rows(vec![
            vec![one.clone(), twice_eps.clone(), zero.clone()],
            vec![eps.clone(), one, zero.clone()],
            vec![zero.clone(), zero.clone(), zero.clone()],
        ])
        .unwrap();
        let matrix = map_matrix(&residue, |entry| Ok(entry.div(&t)?)).unwrap();
        let mut stage = Reduction::new(matrix, x, epsilon).unwrap();

        normalize(&mut stage).unwrap();

        let residues = stage.residues().unwrap();
        let residue = &residues[&Pole::Finite(BigRational::zero())];
        assert_eq!(residue[(0, 0)], zero);
        assert_eq!(residue[(1, 1)], zero);
        assert_eq!(residue[(0, 1)], twice_eps);
        assert_eq!(residue[(1, 0)], eps);
    }

    #[test]
    fn mixed_offsets_can_cancel_through_a_regular_point() {
        let x = Symbol::new("x");
        let epsilon = Symbol::new("eps");
        let t = RationalFunction::variable(x.clone());
        let eps = RationalFunction::variable(epsilon.clone());
        let one = RationalFunction::one();
        let t_minus_one = t.sub(&one).unwrap();
        let a = t.mul(&t_minus_one).unwrap().reciprocal().unwrap();
        let matrix = Matrix::from_rows(vec![
            vec![a.clone(), a.neg().div(&eps).unwrap()],
            vec![eps.div(&t_minus_one).unwrap(), a.neg()],
        ])
        .unwrap();
        let mut stage = Reduction::new(matrix, x, epsilon).unwrap();
        let auxiliary = regular_point(&stage.poles);

        normalize(&mut stage).unwrap();

        let residues = stage.residues().unwrap();
        assert!(
            residues[&auxiliary]
                .entries()
                .iter()
                .all(RationalFunction::is_zero)
        );
    }

    #[test]
    fn detects_unsplit_slopes_and_rejects_fractional_valuation() {
        let epsilon = Symbol::new("eps");
        let eigenvalue = Symbol::new("lambda");
        let eps = RationalFunction::variable(epsilon.clone());
        let zero = RationalFunction::zero();
        // Eigenvalues ±√2 ε, even though the residue is singular at ε=0.
        let nonsplit = Matrix::from_rows(vec![
            vec![zero.clone(), eps.reciprocal().unwrap()],
            vec![
                eps.pow(3).unwrap().add(&eps.pow(3).unwrap()).unwrap(),
                zero.clone(),
            ],
        ])
        .unwrap();
        let (_, norm) =
            residue_spectrum(&Pole::Infinity, &nonsplit, &epsilon, &eigenvalue).unwrap();
        assert!(norm.is_zero());

        let fractional = Matrix::from_rows(vec![
            vec![zero.clone(), RationalFunction::one()],
            vec![eps, zero],
        ])
        .unwrap();
        assert!(matches!(
            residue_spectrum(&Pole::Infinity, &fractional, &epsilon, &eigenvalue),
            Err(CanonicalError::Normalization(_))
        ));
    }
}
