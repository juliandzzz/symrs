//! Lee factorization by cyclic residue orbits or exact simultaneous intertwining.

use std::collections::{BTreeSet, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::linear::{
    CanonicalField,
    online_basis::{OnlineBasis, PivotDirection},
};
use symrs_algebra::{RationalFunction, RationalFunctionError, RationalFunctionMatrixError};
use symrs_core::Symbol;

use super::{
    CanonicalError, ConstantResidues, Matrix, Pole, Reduction, evaluate, internal_symbol,
    map_matrix,
};

pub(super) fn factorize(stage: &Reduction) -> Result<(Matrix, ConstantResidues), CanonicalError> {
    let epsilon = stage.epsilon();
    let regulator = RationalFunction::variable(epsilon.clone());
    let mut divided = Vec::new();
    for (pole, residue) in stage.residues()? {
        symrs_core::check_cancelled()?;
        if let Pole::Finite(point) = pole
            && residue.entries().iter().any(|entry| !entry.is_zero())
        {
            divided.push((
                point,
                map_matrix(&residue, |entry| Ok(entry.div(&regulator)?))?,
            ));
        }
    }
    solve_blocks(stage, stage.matrix.rows(), divided)
}

fn solve_blocks(
    stage: &Reduction,
    n: usize,
    divided: Vec<(RationalFunction, Matrix)>,
) -> Result<(Matrix, ConstantResidues), CanonicalError> {
    let epsilon = stage.epsilon();
    if divided.iter().all(|(_, matrix)| {
        matrix
            .entries()
            .iter()
            .all(|e| !super::contains_symbol(e, epsilon))
    }) {
        let residues = divided
            .into_iter()
            .map(|(point, matrix)| (point, super::rows(&matrix)))
            .collect();
        return Ok((Matrix::identity(n)?, residues));
    }
    let blocks = support_blocks(n, &divided)?;
    if blocks.len() > 1 {
        return direct_sum(stage, n, &divided, blocks);
    }
    if let Some((gauge, span)) = cyclic_frame(&divided)? {
        let inverse = gauge.inverse()?;
        let mut transformed = Vec::with_capacity(divided.len());
        for (point, matrix) in divided {
            let constant = inverse.mul(&matrix.mul(&gauge)?)?;
            if constant
                .iter_rows()
                .take(span)
                .any(|row| row.iter().any(|x| super::contains_symbol(x, epsilon)))
            {
                return Err(CanonicalError::Factorization(
                    "cyclic residue representation depends on the regulator".into(),
                ));
            }
            transformed.push((point, constant));
        }
        if span < n {
            // The orbit and the annihilator of its dual are both invariant.
            // Only the latter can still depend on epsilon.
            let (inner, residues) = direct_sum(
                stage,
                n,
                &transformed,
                vec![(0..span).collect(), (span..n).collect()],
            )?;
            return Ok((gauge.mul(&inner)?, residues));
        }
        let residues = transformed
            .into_iter()
            .map(|(point, matrix)| (point, super::rows(&matrix)))
            .collect();
        return Ok((gauge, residues));
    }
    let mu = internal_symbol(0, &stage.reserved);
    let rename = HashMap::from([(epsilon.clone(), RationalFunction::variable(mu.clone()))]);
    let matrices = divided.iter().map(|(_, matrix)| matrix);
    let targets = matrices
        .clone()
        .map(|matrix| map_matrix(matrix, |entry| Ok(entry.substitute(&rename)?)))
        .collect::<Result<Vec<_>, _>>()?;
    let system = intertwining_equations(n, matrices.zip(&targets))?;
    let solutions = system.nullspace_basis()?;
    let gauge = invertible_solution(n, &solutions, &stage.reserved)?;
    specialize(
        &gauge,
        &mu,
        divided.iter().map(|(point, _)| point).zip(&targets),
    )
}

// Weak components, not strongly connected ones: even a one-way coupling
// invalidates a coordinate complement. Scan the dense support once.
fn support_blocks(
    n: usize,
    divided: &[(RationalFunction, Matrix)],
) -> Result<Vec<Vec<usize>>, CanonicalError> {
    let mut seen = vec![false; n];
    let mut blocks = Vec::new();
    for start in 0..n {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut block = vec![start];
        let mut cursor = 0;
        while cursor < block.len() {
            symrs_core::check_cancelled()?;
            let i = block[cursor];
            for (j, visited) in seen.iter_mut().enumerate() {
                if !*visited
                    && divided
                        .iter()
                        .any(|(_, m)| !m[(i, j)].is_zero() || !m[(j, i)].is_zero())
                {
                    *visited = true;
                    block.push(j);
                }
            }
            cursor += 1;
        }
        blocks.push(block);
    }
    Ok(blocks)
}

fn direct_sum(
    stage: &Reduction,
    n: usize,
    divided: &[(RationalFunction, Matrix)],
    blocks: Vec<Vec<usize>>,
) -> Result<(Matrix, ConstantResidues), CanonicalError> {
    let zeros = vec![vec![RationalFunction::zero(); n]; n];
    let mut gauge = zeros.clone();
    let mut residues: ConstantResidues = divided
        .iter()
        .map(|(point, _)| (point.clone(), zeros.clone()))
        .collect();
    for indices in blocks {
        symrs_core::check_cancelled()?;
        let mut restricted = Vec::new();
        for (point, matrix) in divided {
            let rows = indices
                .iter()
                .map(|&i| indices.iter().map(|&j| matrix[(i, j)].clone()).collect())
                .collect();
            restricted.push((point.clone(), Matrix::from_rows(rows)?));
        }
        let (frame, constants) = solve_blocks(stage, indices.len(), restricted)?;
        for (i, &row) in indices.iter().enumerate() {
            for (j, &col) in indices.iter().enumerate() {
                gauge[row][col] = frame[(i, j)].clone();
                for ((_, full), (_, block)) in residues.iter_mut().zip(&constants) {
                    full[row][col] = block[i][j].clone();
                }
            }
        }
    }
    Ok((Matrix::from_rows(gauge)?, residues))
}

// For A_i = S B_i S⁻¹ with ε-independent B_i, a nonzero column of a rank-one
// A_i is S times a fixed vector up to scale. Applying any residue word keeps
// this same scale. Thus a spanning orbit is itself a factorizing gauge.
fn cyclic_frame(
    divided: &[(RationalFunction, Matrix)],
) -> Result<Option<(Matrix, usize)>, CanonicalError> {
    for (_, seed) in divided {
        symrs_core::check_cancelled()?;
        if seed.rank()? != 1 {
            continue;
        }
        let n = seed.rows();
        let pivot = seed
            .entries()
            .iter()
            .position(|v| !v.is_zero())
            .expect("rank-one residue");
        let column = (0..n).map(|i| seed[(i, pivot % n)].clone()).collect();
        let mut columns = orbit(divided, Matrix::new(n, 1, column)?)?;
        if columns.len() == n {
            return Ok(Some((Matrix::from_rows(columns)?.transpose()?, n)));
        }
        let span = columns.len();
        let row = (0..n).map(|j| seed[(pivot / n, j)].clone()).collect();
        let dual = orbit(divided, Matrix::new(1, n, row)?)?;
        if dual.len() != span {
            continue;
        }
        let complement = Matrix::from_rows(dual)?.nullspace_basis()?;
        columns.extend(super::rows(&complement.transpose()?));
        let frame = Matrix::from_rows(columns)?.transpose()?;
        if frame.rank()? == n {
            return Ok(Some((frame, span)));
        }
    }
    Ok(None)
}

fn orbit(
    divided: &[(RationalFunction, Matrix)],
    start: Matrix,
) -> Result<Vec<Vec<RationalFunction>>, CanonicalError> {
    let (rows, cols) = start.shape();
    let mut span = OnlineBasis::rank_only(
        CanonicalField::<RationalFunction>::new(),
        PivotDirection::Ascending,
    );
    let mut insert = |vector: &Matrix| {
        span.insert(vector.entries().iter().cloned().enumerate().collect())
            .map_err(RationalFunctionMatrixError::from)
    };
    insert(&start)?;
    let mut basis = vec![start.entries().to_vec()];
    let mut index = 0;
    while index < basis.len() {
        let vector = Matrix::new(rows, cols, basis[index].clone())?;
        for (_, matrix) in divided {
            symrs_core::check_cancelled()?;
            if basis.len() == matrix.rows() {
                return Ok(basis);
            }
            let image = if cols == 1 {
                matrix.mul(&vector)?
            } else {
                vector.mul(matrix)?
            };
            if insert(&image)?.is_some() {
                basis.push(image.entries().to_vec());
            }
        }
        index += 1;
    }
    Ok(basis)
}

fn intertwining_equations<'a>(
    n: usize,
    matrices: impl Iterator<Item = (&'a Matrix, &'a Matrix)>,
) -> Result<Matrix, CanonicalError> {
    let width = n * n;
    let mut equations = Vec::new();
    for (left, right) in matrices {
        for i in 0..n {
            symrs_core::check_cancelled()?;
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
    reserved: &BTreeSet<Symbol>,
) -> Result<Matrix, CanonicalError> {
    let dimension = basis.columns();
    let columns = (0..dimension)
        .map(|k| {
            let entries = basis.iter_rows().map(|row| row[k].clone()).collect();
            Matrix::new(n, n, entries)
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Distinct invariant blocks often have singular intertwiners individually.
    // A full-rank image certifies their direct sum without expanding det(T) over
    // the field containing both regulators and one weight per basis element.
    if dimension > 1 {
        let mut combined = columns[0].clone();
        for column in &columns[1..] {
            symrs_core::check_cancelled()?;
            combined = combined.add(column)?;
        }
        if combined.rank()? == n {
            return Ok(combined);
        }
    }
    for candidate in &columns {
        symrs_core::check_cancelled()?;
        if candidate.rank()? == n {
            return Ok(candidate.clone());
        }
    }
    // A solution space may contain invertible matrices even if all basis
    // matrices are singular. Test the generic linear combination exactly.
    let mut generic = Matrix::zeros(n, n)?;
    let mut variables = Vec::with_capacity(dimension);
    for (i, column) in columns.iter().enumerate() {
        symrs_core::check_cancelled()?;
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
            symrs_core::check_cancelled()?;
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
    gauge: &Matrix,
    mu: &Symbol,
    targets: impl Iterator<Item = (&'a RationalFunction, &'a Matrix)> + Clone,
) -> Result<(Matrix, ConstantResidues), CanonicalError> {
    // Only finitely many μ make a denominator identically zero or make det(T) zero.
    let mut point = BigRational::one();
    loop {
        symrs_core::check_cancelled()?;
        if let Some(specialized) = regular(map_matrix(gauge, |entry| evaluate(entry, mu, &point)))?
            && specialized.rank()? == gauge.rows()
            && let Some(residues) = specialize_targets(targets.clone(), mu, &point)?
        {
            return Ok((specialized, residues));
        }
        point += BigInt::one();
    }
}

fn specialize_targets<'a>(
    targets: impl Iterator<Item = (&'a RationalFunction, &'a Matrix)>,
    mu: &Symbol,
    point: &BigRational,
) -> Result<Option<ConstantResidues>, CanonicalError> {
    let mut result = Vec::new();
    for (pole, matrix) in targets {
        symrs_core::check_cancelled()?;
        let Some(matrix) = regular(map_matrix(matrix, |entry| evaluate(entry, mu, point)))? else {
            return Ok(None);
        };
        // Keep a slot for every pole, even when its restriction vanishes.
        result.push((pole.clone(), super::rows(&matrix)));
    }
    Ok(Some(result))
}

fn regular<T>(result: Result<T, CanonicalError>) -> Result<Option<T>, CanonicalError> {
    match result {
        Err(CanonicalError::Rational(RationalFunctionError::ZeroDenominator)) => Ok(None),
        other => other.map(Some),
    }
}
