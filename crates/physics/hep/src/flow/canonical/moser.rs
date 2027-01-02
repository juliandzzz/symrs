//! Moser rank reduction via a singular pencil on ker(A₀) → coker(A₀).

use symrs_algebra::RationalFunction;
use symrs_algebra::parametric::sparse::split_variable;
use symrs_core::Symbol;

use super::{
    CanonicalError, Matrix, Pole, Reduction, internal_symbol, map_matrix, poles, regular_point,
};

pub(super) fn fuchsianize(stage: &mut Reduction) -> Result<(), CanonicalError> {
    let lambda = internal_symbol(0, &stage.reserved);
    loop {
        let mut irregular = None;
        for pole in &stage.poles {
            symrs_core::check_cancelled()?;
            let local = poles::leading(&stage.matrix, &stage.parameter, pole)?;
            if local.order() > 1 {
                irregular = Some((pole.clone(), local));
                break;
            }
        }
        let Some((pole, local)) = irregular else {
            return Ok(());
        };
        let (a0, a1) = local.matrices();
        let Some(projector) = moser_projector(a0, a1, &lambda)? else {
            return Err(CanonicalError::Fuchsianization(format!(
                "Moser-irreducible pole at {pole} of Poincaré rank {}",
                local.order() - 1
            )));
        };
        let before = (local.order(), a0.rank()?);
        *stage = reduce_at(stage, &pole, &projector)?;
        let after = measure(stage, &pole)?;
        if after >= before {
            return Err(CanonicalError::Fuchsianization(format!(
                "projector did not decrease the Moser rank at {pole}"
            )));
        }
    }
}

fn reduce_at(
    stage: &Reduction,
    pole: &Pole,
    projector: &Matrix,
) -> Result<Reduction, CanonicalError> {
    // A projector acting on a dense partner can couple every residue after
    // the next balance. Prefer the least populated existing leading matrix.
    let mut partners = Vec::new();
    for partner in stage.poles.iter().filter(|partner| *partner != pole) {
        let local = poles::leading(&stage.matrix, &stage.parameter, partner)?;
        let first = local.matrices().0;
        let support = first.entries().iter().filter(|v| !v.is_zero()).count();
        let before = if local.order() <= 1 {
            (1, 0)
        } else {
            (local.order(), first.rank()?)
        };
        partners.push((support, partner, before));
    }
    if stage.has_spectators()? {
        partners.sort_by_key(|(support, _, _)| *support);
    }
    for (_, partner, before) in partners {
        symrs_core::check_cancelled()?;
        let mut candidate = stage.clone();
        candidate.balance(pole, partner, projector)?;
        if measure(&candidate, partner)? <= before {
            return Ok(candidate);
        }
    }
    if stage.variable_map.is_none() {
        super::normalize::check_forced_cover(stage)?;
    }
    let mut candidate = stage.clone();
    candidate.balance(pole, &regular_point(&stage.poles), projector)?;
    Ok(candidate)
}

fn measure(stage: &Reduction, pole: &Pole) -> Result<(i64, usize), CanonicalError> {
    let local = poles::leading(&stage.matrix, &stage.parameter, pole)?;
    if local.order() <= 1 {
        return Ok((1, 0));
    }
    Ok((local.order(), local.matrices().0.rank()?))
}

fn moser_projector(
    a0: &Matrix,
    a1: &Matrix,
    lambda: &Symbol,
) -> Result<Option<Matrix>, CanonicalError> {
    let kernel = a0.nullspace_basis()?;
    let cokernel = a0.transpose()?.nullspace_basis()?.transpose()?;
    // The highest pole in det(λI + A₀/z + A₁) has coefficient proportional
    // to det(L(A₁ + λI)K), with K spanning ker A₀ and L annihilating im A₀.
    let linear = RationalFunction::variable(lambda.clone());
    let pencil = cokernel
        .mul(a1)?
        .mul(&kernel)?
        .add(&map_matrix(&cokernel.mul(&kernel)?, |entry| {
            Ok(entry.mul(&linear)?)
        })?)?;
    let null = pencil.nullspace_basis()?;
    if null.columns() == 0 {
        return Ok(None);
    }
    let vector = kernel.mul(&Matrix::new(null.rows(), 1, column(&null, 0))?)?;
    let coefficients = polynomial_vector(&vector, lambda)?;
    Ok(Some(project_onto_span(&coefficients)?))
}

fn polynomial_vector(vector: &Matrix, variable: &Symbol) -> Result<Matrix, CanonicalError> {
    let mut denominator = RationalFunction::one();
    for entry in vector.entries() {
        symrs_core::check_cancelled()?;
        denominator = denominator.mul(&RationalFunction::from_polynomial(
            entry.denominator().clone(),
        ))?;
    }
    let coefficients = vector
        .entries()
        .iter()
        .map(|entry| {
            Ok(split_variable::<u32>(
                &entry.mul(&denominator)?.to_polynomial()?,
                variable,
            )?)
        })
        .collect::<Result<Vec<_>, CanonicalError>>()?;
    let powers = coefficients
        .iter()
        .flat_map(|row| row.keys().copied())
        .collect::<std::collections::BTreeSet<_>>();
    let mut entries = Vec::new();
    for row in &coefficients {
        entries.extend(powers.iter().map(|power| {
            row.get(power)
                .cloned()
                .map_or_else(RationalFunction::zero, RationalFunction::from_polynomial)
        }));
    }
    Ok(Matrix::new(vector.rows(), powers.len(), entries)?)
}

fn project_onto_span(generator: &Matrix) -> Result<Matrix, CanonicalError> {
    // If v(λ)=Σ vᵢ λⁱ is a polynomial pencil kernel vector, U=span(vᵢ)
    // satisfies A₀U=0, A₁U ⊆ im A₀+U, and v_top ∈ U ∩ im A₀ is nonzero.
    // The transformed leading image is then contained in (I−P) im A₀.
    let n = generator.rows();
    let mut basis = Vec::new();
    for i in 0..generator.columns() {
        extend_basis(&mut basis, column(generator, i))?;
    }
    let span_dimension = basis.len();
    let identity = Matrix::identity(n)?;
    for i in 0..n {
        if basis.len() == n {
            break;
        }
        extend_basis(&mut basis, column(&identity, i))?;
    }
    let basis = from_columns(&basis, n)?;
    let inverse = basis.inverse()?;
    let mut diagonal = vec![RationalFunction::zero(); n * n];
    for i in 0..span_dimension {
        diagonal[i * n + i] = RationalFunction::one();
    }
    Ok(basis.mul(&Matrix::new(n, n, diagonal)?)?.mul(&inverse)?)
}

fn extend_basis(
    basis: &mut Vec<Vec<RationalFunction>>,
    column: Vec<RationalFunction>,
) -> Result<(), CanonicalError> {
    symrs_core::check_cancelled()?;
    let n = column.len();
    basis.push(column);
    if from_columns(basis, n)?.rank()? != basis.len() {
        basis.pop();
    }
    Ok(())
}

fn from_columns(columns: &[Vec<RationalFunction>], n: usize) -> Result<Matrix, CanonicalError> {
    let entries = (0..n)
        .flat_map(|i| columns.iter().map(move |col| col[i].clone()))
        .collect();
    Ok(Matrix::new(n, columns.len(), entries)?)
}

fn column(matrix: &Matrix, index: usize) -> Vec<RationalFunction> {
    matrix.iter_rows().map(|row| row[index].clone()).collect()
}
