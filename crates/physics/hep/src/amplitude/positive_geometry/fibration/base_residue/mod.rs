mod local;
mod recurrence;

use symrs_core::Symbol;

use super::{GeometryResult, Matrix, Poly, RF, differentiate_matrix};
use local::{LocalPoint, factors};
use recurrence::{integer_resonances, minimum_order, primitive};

pub(super) fn pair(
    base: &Symbol,
    connection: &Matrix,
    left: &Matrix,
    weighted_right: &Matrix,
) -> GeometryResult<RF> {
    if left.entries().iter().all(RF::is_zero) || weighted_right.entries().iter().all(RF::is_zero) {
        return Ok(RF::zero());
    }
    let finite = pole_polynomial(
        base,
        connection
            .entries()
            .iter()
            .chain(left.entries())
            .chain(weighted_right.entries()),
    )?;
    let mut result = local_pair(
        base,
        &LocalPoint::infinity(base),
        connection,
        left,
        weighted_right,
    )?;
    for factor in factors(&finite)? {
        result = result.add(&local_pair(
            base,
            &LocalPoint::finite(base, factor),
            connection,
            left,
            weighted_right,
        )?)?;
    }
    Ok(result)
}

fn pole_polynomial<'a>(
    base: &Symbol,
    mut values: impl Iterator<Item = &'a RF>,
) -> GeometryResult<Poly> {
    values.try_fold(Poly::one(base.clone()), |divisor, value| {
        let den = Poly::from_polynomial(value.denominator(), base)?;
        if den.degree() <= Some(0) {
            return Ok(divisor);
        }
        let square_free = den.exact_quotient(&den.gcd(&den.derivative()?)?)?.monic()?;
        let extra = square_free.exact_quotient(&divisor.gcd(&square_free)?)?;
        Ok(divisor.mul(&extra)?)
    })
}

fn local_pair(
    base: &Symbol,
    local: &LocalPoint<'_>,
    connection: &Matrix,
    left: &Matrix,
    right: &Matrix,
) -> GeometryResult<RF> {
    let (connection, left, right) =
        logarithmic_frame(base, local, connection.clone(), left.clone(), right.clone())?;
    let jacobian = local.jacobian()?;
    let connection = scale(&connection, &jacobian)?;
    let left = scale(&left, &jacobian)?.transpose()?;
    let right = scale(&right, &jacobian)?;
    let omega = connection.transpose()?;
    let resonances = integer_resonances(local, &omega)?;
    let target = minimum_order(local, &right)?.map(|order| -1 - order);
    let psi = primitive(local, &omega, &left, &resonances, target)?;
    if !resonances.is_empty() {
        // After multiplying the opposite coefficients by C, the dual system
        // is d - Ω in column convention. Local exactness makes the residue
        // independent of the choices made in the singular Laurent solve.
        let dual = scale(&connection, &RF::one().neg())?;
        let dual_resonances = resonances.iter().map(|n| -*n).collect::<Vec<_>>();
        primitive(local, &dual, &right, &dual_resonances, None)?;
    }
    local.trace(&psi.residue_pair(local, &right)?)
}

fn logarithmic_frame(
    base: &Symbol,
    local: &LocalPoint<'_>,
    mut connection: Matrix,
    mut left: Matrix,
    mut right: Matrix,
) -> GeometryResult<(Matrix, Matrix, Matrix)> {
    let uniformizer = local.logarithmic_multiplier()?;
    loop {
        let scaled = scale(&connection, &uniformizer)?;
        let rank = scaled.rows();
        let mut pivot = None;
        for (index, value) in scaled.entries().iter().enumerate() {
            if let Some(order) = local.order(value)?.filter(|n| *n < 0)
                && pivot.is_none_or(|(best, _)| order < best)
            {
                pivot = Some((order, index));
            }
        }
        let Some((_, pivot)) = pivot else {
            return Ok((connection, left, right));
        };
        let (source, replace) = (pivot / rank, pivot % rank);
        // Adjoin a logarithmic derivative to the local lattice. The pivot of
        // minimum valuation ensures it contains the previous lattice. Since
        // Gauss–Manin is regular singular, a stable lattice bounds this chain.
        let mut entries = Matrix::identity(rank)?.entries().to_vec();
        entries[replace * rank..(replace + 1) * rank]
            .clone_from_slice(&scaled.entries()[source * rank..(source + 1) * rank]);
        let gauge = Matrix::new(rank, rank, entries)?;
        let inverse = gauge.inverse()?;
        connection = differentiate_matrix(&gauge, base)?
            .add(&gauge.mul(&connection)?)?
            .mul(&inverse)?;
        left = left.mul(&inverse)?;
        right = gauge.mul(&right)?;
    }
}

fn scale(matrix: &Matrix, factor: &RF) -> GeometryResult<Matrix> {
    let entries = matrix
        .entries()
        .iter()
        .map(|value| value.mul(factor))
        .collect::<Result<_, _>>()?;
    Ok(Matrix::new(matrix.rows(), matrix.columns(), entries)?)
}
