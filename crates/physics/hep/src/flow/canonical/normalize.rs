//! Lee normalization of Fuchsian residues over the spectator and regulator field.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::linear::{CanonicalRing, DenseMatrix, charpoly::characteristic_polynomial_with};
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
    ramified: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Sign {
    Negative,
    Positive,
}

// A Fuchsian residue retains its fractional exponents under every rational
// gauge. Two such branch points already force the cover, even if other poles
// still need Moser reduction. Avoid an apparent point with nonsplit preimages.
pub(super) fn check_forced_cover(stage: &Reduction) -> Result<(), CanonicalError> {
    let eigenvalue = internal_symbol(0, &stage.reserved);
    let mut finite = Vec::new();
    let mut infinity = false;
    for pole in &stage.poles {
        let local = super::poles::leading(&stage.matrix, &stage.parameter, pole)?;
        if local.order() != 1 {
            continue;
        }
        let (directions, _) =
            residue_spectrum(pole, &local.residue()?, stage.epsilon(), &eigenvalue)?;
        if directions.ramified {
            match pole {
                Pole::Finite(point) => finite.push(point.clone()),
                Pole::Infinity => infinity = true,
            }
        }
    }
    if finite.len() + usize::from(infinity) >= 2 {
        return Err(CanonicalError::HalfIntegerOffsets { finite, infinity });
    }
    Ok(())
}

#[derive(Default)]
struct Spectrum {
    directions: BTreeMap<Pole, Directions>,
    norm: BigInt,
    ramified_finite: Vec<RationalFunction>,
    ramified_infinity: bool,
}

pub(super) fn normalize(stage: &mut Reduction) -> Result<(), CanonicalError> {
    let eigenvalue = internal_symbol(0, &stage.reserved);
    let mut current = spectrum(stage, &eigenvalue)?;
    // A removable pole can acquire nonsplit preimages on the flow cover.
    // Cancel integral offsets on the base wherever the pairings permit it.
    while !current.norm.is_zero() {
        symrs_core::check_cancelled()?;
        let directions = &current.directions;
        let trial = if let Some(trial) = whole_residue_balance(stage, directions)? {
            trial
        } else if let Some(trial) = mutual_balance(stage, directions)? {
            trial
        } else if let Some(trial) = block_balance(stage, directions)? {
            trial
        } else if let Some(trial) = temporary_balance(stage, directions)? {
            trial
        } else {
            break;
        };
        let next = spectrum(&trial, &eigenvalue)?;
        if next.norm >= current.norm {
            return Err(CanonicalError::Normalization(format!(
                "balance did not decrease offset norm ({} to {})",
                current.norm, next.norm
            )));
        }
        *stage = trial;
        current = next;
    }
    if !current.ramified_finite.is_empty() || current.ramified_infinity {
        return Err(CanonicalError::HalfIntegerOffsets {
            finite: current.ramified_finite,
            infinity: current.ramified_infinity,
        });
    }
    if !current.norm.is_zero() {
        return Err(CanonicalError::Normalization(format!(
            "no full-space, invariant-block, rank-one mutual, or temporary balance for remaining offset norm {}",
            current.norm
        )));
    }
    Ok(())
}

fn spectrum(stage: &Reduction, eigenvalue: &Symbol) -> Result<Spectrum, CanonicalError> {
    let mut spectrum = Spectrum::default();
    for (pole, residue) in stage.residues()? {
        symrs_core::check_cancelled()?;
        let (local_directions, local_norm) =
            residue_spectrum(&pole, &residue, stage.epsilon(), eigenvalue)?;
        if local_directions.ramified {
            match &pole {
                Pole::Finite(point) => spectrum.ramified_finite.push(point.clone()),
                Pole::Infinity => spectrum.ramified_infinity = true,
            }
        }
        if !local_norm.is_zero() {
            spectrum.norm += local_norm;
            spectrum.directions.insert(pole, local_directions);
        }
    }
    Ok(spectrum)
}

fn residue_spectrum(
    pole: &Pole,
    residue: &Matrix,
    epsilon: &Symbol,
    eigenvalue: &Symbol,
) -> Result<(Directions, BigInt), CanonicalError> {
    // Keep λ out of intermediate pivots and rational-function cancellations.
    let dense = DenseMatrix::new(
        residue.rows(),
        residue.columns(),
        residue.entries().to_vec(),
    )
    .expect("residue matrix has a valid shape");
    let coefficients = characteristic_polynomial_with(&CanonicalRing, &dense)
        .map_err(RationalFunctionMatrixError::from)?
        .expect("a residue is square");
    let lambda = RationalFunction::variable(eigenvalue.clone());
    let mut characteristic = RationalFunction::zero();
    for coefficient in coefficients {
        characteristic = characteristic.mul(&lambda)?.add(&coefficient)?;
    }
    let polynomial = characteristic.numerator();
    let mut directions = Directions::default();
    let mut norm = BigInt::zero();
    if roots_of_order_epsilon(polynomial, epsilon, eigenvalue) {
        return Ok((directions, norm));
    }

    let factors = super::poles::factor_polynomial(polynomial)?;
    let mut negative_count = 0;
    let mut positive_count = 0;
    for factor in factors.factors() {
        symrs_core::check_cancelled()?;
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
        let offset = residue_offset(&center, pole, epsilon)?;
        if degree > 1 {
            certify_shared_offset(polynomial, pole, epsilon, eigenvalue, &offset)?;
        }
        if !offset.is_integer() {
            directions.ramified = true;
            continue;
        }
        let offset = offset.to_integer();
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
        symrs_core::check_cancelled()?;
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
    offset: &BigRational,
) -> Result<(), CanonicalError> {
    // The mean of the roots is only a candidate. Translate the entire factor
    // to certify that every root has this same offset with O(ε) deviation.
    let shift = RationalFunction::from_rational(offset.clone());
    let shifted_variable = RationalFunction::variable(eigenvalue.clone()).add(&shift)?;
    let translated = RationalFunction::from_polynomial(polynomial.clone())
        .substitute(&HashMap::from([(eigenvalue.clone(), shifted_variable)]))?;
    if !roots_of_order_epsilon(translated.numerator(), epsilon, eigenvalue) {
        return Err(CanonicalError::Normalization(format!(
            "roots of a nonsplit factor at {pole} do not share one offset with O(ε) deviation"
        )));
    }
    Ok(())
}

fn residue_offset(
    root: &RationalFunction,
    pole: &Pole,
    epsilon: &Symbol,
) -> Result<BigRational, CanonicalError> {
    let offset = root
        .substitute(&HashMap::from([(
            epsilon.clone(),
            RationalFunction::zero(),
        )]))
        .map_err(|error| match error {
            RationalFunctionError::ZeroDenominator => CanonicalError::Normalization(format!(
                "eigenvalue or root mean at {pole} has a pole at ε=0"
            )),
            other => other.into(),
        })?;
    offset
        .as_rational()
        .filter(|q| q.is_integer() || q.denom() == &BigInt::from(2))
        .ok_or_else(|| {
            CanonicalError::Normalization(format!(
                "spectrum at {pole} has offset {offset}, neither integer nor half-integer"
            ))
        })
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
    // With spectators the wrong endpoint can spread regulator-dependent
    // rational functions to the full matrix when two chart signs exchange poles.
    let minimize_fill = stage.has_spectators()?;
    let mut best = None;
    let mut cost = (true, usize::MAX);
    'pairs: for (denominator, right) in negative {
        for &(numerator, left) in &positive {
            symrs_core::check_cancelled()?;
            if denominator == numerator {
                continue;
            }
            let Some(projector) = rank_one_projector(right, left)? else {
                continue;
            };
            if !minimize_fill {
                best = Some((denominator, numerator, projector));
                break 'pairs;
            }
            let mut terms = 0;
            let mut regulated = false;
            for entry in projector.entries().iter().filter(|v| !v.is_zero()) {
                regulated |= super::contains_symbol(entry, stage.epsilon());
                terms += entry.numerator().terms.len() + entry.denominator().terms.len();
            }
            if (regulated, terms) < cost {
                cost = (regulated, terms);
                best = Some((denominator, numerator, projector));
            }
        }
    }
    let Some((denominator, numerator, projector)) = best else {
        return Ok(None);
    };
    let mut trial = stage.clone();
    trial.balance(denominator, numerator, &projector)?;
    Ok(Some(trial))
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
            symrs_core::check_cancelled()?;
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
                symrs_core::check_cancelled()?;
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
                    symrs_core::check_cancelled()?;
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
            residues[&Pole::Finite(RationalFunction::zero())].entries(),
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
            residues[&Pole::Finite(RationalFunction::zero())].entries(),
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
        let residue = &residues[&Pole::Finite(RationalFunction::zero())];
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
