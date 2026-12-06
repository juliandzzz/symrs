//! Lee factorization by exact simultaneous intertwining over Q(ε, μ).

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{RationalFunction, RationalFunctionError};
use symrs_core::Symbol;

use super::{
    CanonicalError, ConstantResidues, Matrix, Pole, Reduction, evaluate, internal_symbol,
    map_matrix,
};

pub(super) fn factorize(stage: &Reduction) -> Result<(Matrix, ConstantResidues), CanonicalError> {
    let epsilon = stage.epsilon();
    let regulator = RationalFunction::variable(epsilon.clone());
    let mut divided = BTreeMap::new();
    for (pole, residue) in stage.residues()? {
        if let Pole::Finite(point) = pole
            && residue.entries().iter().any(|entry| !entry.is_zero())
        {
            divided.insert(
                point,
                map_matrix(&residue, |entry| Ok(entry.div(&regulator)?))?,
            );
        }
    }
    let n = stage.matrix.rows();
    if let Some(residues) = constants(&divided) {
        return Ok((Matrix::identity(n)?, residues));
    }
    let reserved = [&stage.parameter, epsilon];
    let mu = internal_symbol(0, &reserved);
    let rename = HashMap::from([(epsilon.clone(), RationalFunction::variable(mu.clone()))]);
    let targets = divided
        .values()
        .map(|matrix| map_matrix(matrix, |entry| Ok(entry.substitute(&rename)?)))
        .collect::<Result<Vec<_>, _>>()?;
    let system = intertwining_equations(n, divided.values().zip(&targets))?;
    let solutions = system.nullspace_basis()?;
    let gauge = invertible_solution(n, &solutions, &reserved)?;
    specialize(n, &gauge, &mu, divided.keys().zip(&targets))
}

fn constants(divided: &BTreeMap<BigRational, Matrix>) -> Option<ConstantResidues> {
    divided
        .iter()
        .map(|(point, matrix)| {
            let rows = matrix
                .iter_rows()
                .map(|row| {
                    row.iter()
                        .map(RationalFunction::as_rational)
                        .collect::<Option<Vec<_>>>()
                })
                .collect::<Option<Vec<_>>>()?;
            Some((point.clone(), rows))
        })
        .collect()
}

fn intertwining_equations<'a>(
    n: usize,
    matrices: impl Iterator<Item = (&'a Matrix, &'a Matrix)>,
) -> Result<Matrix, CanonicalError> {
    let width = n * n;
    let mut equations = Vec::new();
    for (left, right) in matrices {
        for i in 0..n {
            for j in 0..n {
                let mut row = vec![RationalFunction::zero(); width];
                for k in 0..n {
                    row[k * n + j] = left[(i, k)].clone();
                }
                for k in 0..n {
                    row[i * n + k] = row[i * n + k].sub(&right[(k, j)])?;
                }
                equations.extend(row);
            }
        }
    }
    Ok(Matrix::new(equations.len() / width, width, equations)?)
}

fn invertible_solution(
    n: usize,
    basis: &Matrix,
    reserved: &[&Symbol],
) -> Result<Matrix, CanonicalError> {
    let dimension = basis.columns();
    let columns = (0..dimension)
        .map(|k| {
            let entries = basis.iter_rows().map(|row| row[k].clone()).collect();
            Matrix::new(n, n, entries)
        })
        .collect::<Result<Vec<_>, _>>()?;
    for candidate in &columns {
        if !candidate.determinant()?.is_zero() {
            return Ok(candidate.clone());
        }
    }
    // A solution space may contain invertible matrices even if all basis
    // matrices are singular. Test the generic linear combination exactly.
    let mut generic = Matrix::zeros(n, n)?;
    let mut variables = Vec::with_capacity(dimension);
    for (i, column) in columns.iter().enumerate() {
        let variable = internal_symbol(i + 1, reserved);
        let weight = RationalFunction::variable(variable.clone());
        generic = generic.add(&map_matrix(column, |entry| Ok(entry.mul(&weight)?))?)?;
        variables.push(variable);
    }
    let mut determinant = generic.determinant()?;
    if determinant.is_zero() {
        return Err(CanonicalError::Factorization(
            "the generic intertwiner is singular".into(),
        ));
    }
    for variable in &variables {
        // The determinant is a polynomial of degree at most n in each weight.
        for integer in 0..=n {
            let point = BigRational::from_integer(integer.into());
            let trial = evaluate(&determinant, variable, &point)?;
            if !trial.is_zero() {
                determinant = trial;
                generic = map_matrix(&generic, |entry| evaluate(entry, variable, &point))?;
                break;
            }
            assert_ne!(integer, n, "nonzero determinant polynomial over Q(ε, μ)");
        }
    }
    Ok(generic)
}

fn specialize<'a>(
    n: usize,
    gauge: &Matrix,
    mu: &Symbol,
    targets: impl Iterator<Item = (&'a BigRational, &'a Matrix)> + Clone,
) -> Result<(Matrix, ConstantResidues), CanonicalError> {
    let determinant = gauge.determinant()?;
    // Only finitely many μ make a denominator identically zero or make det(T) zero.
    let mut point = BigRational::one();
    loop {
        if regular(evaluate(&determinant, mu, &point))?.is_some_and(|value| !value.is_zero())
            && let Some(specialized) =
                regular(map_matrix(gauge, |entry| evaluate(entry, mu, &point)))?
            && let Some(residues) = specialize_targets(n, targets.clone(), mu, &point)?
        {
            return Ok((specialized, residues));
        }
        point += BigInt::one();
    }
}

fn specialize_targets<'a>(
    n: usize,
    targets: impl Iterator<Item = (&'a BigRational, &'a Matrix)>,
    mu: &Symbol,
    point: &BigRational,
) -> Result<Option<ConstantResidues>, CanonicalError> {
    let mut result = BTreeMap::new();
    for (pole, matrix) in targets {
        let Some(matrix) = regular(map_matrix(matrix, |entry| evaluate(entry, mu, point)))? else {
            return Ok(None);
        };
        let rows = matrix
            .entries()
            .chunks_exact(n)
            .map(|row| {
                row.iter()
                    .map(|entry| entry.as_rational().ok_or(CanonicalError::Certification))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        if rows.iter().flatten().any(|entry| !entry.is_zero()) {
            result.insert(pole.clone(), rows);
        }
    }
    Ok(Some(result))
}

fn regular<T>(result: Result<T, CanonicalError>) -> Result<Option<T>, CanonicalError> {
    match result {
        Err(CanonicalError::Rational(RationalFunctionError::ZeroDenominator)) => Ok(None),
        other => other.map(Some),
    }
}
