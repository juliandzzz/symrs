//! Compile an AIR trace into its constraints divided by exact vanishing polynomials.

use symrs_algebra::modular::finite_field::{FiniteFieldPolynomial, PrimeField};

use crate::zk::table::{AirCircuit, TableColumn, TablePolynomial};

use super::{CommitmentError, FriDomain, interpolate, vanishing};

/// Interpolates column-major trace data on the trace coset, substitutes each
/// AIR constraint including its rotations, and returns `Σ alpha^i C_i(X)/Z_i(X)`.
/// A nonzero remainder rejects an unsatisfied trace, including when alpha is zero.
pub fn air_composition_quotient(
    circuit: &AirCircuit,
    public: &[u64],
    trace: &[u64],
    domain: FriDomain,
    alpha: u64,
) -> Result<FiniteFieldPolynomial, CommitmentError> {
    let (field, rows) = circuit.composition_layout(public, trace)?;
    let generator = domain
        .generator_on(field, rows)
        .ok_or(CommitmentError::Parameters)?;
    if alpha >= field.characteristic() {
        return Err(CommitmentError::Parameters);
    }
    let points: Vec<_> = domain.points().collect();
    let columns = trace
        .chunks_exact(rows)
        .map(|values| {
            let values = values
                .iter()
                .map(|&x| field.normalize(x))
                .collect::<Vec<_>>();
            let unrotated = interpolate(field, &points, &values)?;
            let rotated = FiniteFieldPolynomial::from_coefficients(
                field,
                &unrotated
                    .coefficients()
                    .iter()
                    .enumerate()
                    .map(|(e, &c)| field.multiply(c, field.pow(generator, e as u64)))
                    .collect::<Vec<_>>(),
            )?;
            Ok([unrotated, rotated])
        })
        .collect::<Result<Vec<_>, CommitmentError>>()?;
    let public = public
        .iter()
        .map(|&c| FiniteFieldPolynomial::from_coefficients(field, &[c]))
        .collect::<Result<Vec<_>, _>>()?;
    let mut composition = FiniteFieldPolynomial::zero(field);
    for (i, (active, gate)) in circuit.composition_constraints().enumerate() {
        if active.is_empty() {
            continue;
        }
        let numerator = substitute(field, gate, &columns, &public)?;
        let active: Vec<_> = active.iter().map(|&i| points[i]).collect();
        let (quotient, remainder) = numerator.div_rem(&vanishing(field, &active)?)?;
        if !remainder.is_zero() {
            return Err(CommitmentError::UnsatisfiedAir);
        }
        let weight =
            FiniteFieldPolynomial::from_coefficients(field, &[field.pow(alpha, i as u64)])?;
        composition = composition.add(&quotient.multiply(&weight)?)?;
    }
    Ok(composition)
}

fn substitute(
    field: PrimeField,
    gate: &TablePolynomial,
    trace: &[[FiniteFieldPolynomial; 2]],
    public: &[FiniteFieldPolynomial],
) -> Result<FiniteFieldPolynomial, CommitmentError> {
    let mut sum = FiniteFieldPolynomial::zero(field);
    for (coefficient, powers) in gate.terms() {
        let mut monomial = FiniteFieldPolynomial::from_coefficients(field, &[coefficient])?;
        if monomial.is_zero() {
            continue;
        }
        for &(query, exponent) in powers {
            let poly = match query.location() {
                (TableColumn::Advice(index), rotation) => &trace[index][rotation as usize],
                (TableColumn::Instance(index), _) => &public[index],
                (TableColumn::Fixed(_), _) => unreachable!("AIR has no fixed columns"),
            };
            monomial = multiply_power(monomial, poly.clone(), exponent)?;
        }
        sum = sum.add(&monomial)?;
    }
    Ok(sum)
}

fn multiply_power(
    mut result: FiniteFieldPolynomial,
    mut base: FiniteFieldPolynomial,
    mut exponent: u64,
) -> Result<FiniteFieldPolynomial, CommitmentError> {
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = result.multiply(&base)?;
        }
        exponent >>= 1;
        if exponent != 0 {
            base = base.multiply(&base)?;
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zk::commitments::evaluate;
    use crate::zk::table::TableQuery;

    #[test]
    fn air_quotient_enforces_boundary_and_rotated_trace_constraints() {
        let field = PrimeField::new(17).unwrap();
        let domain = FriDomain::new(field, 4, 1, 4).unwrap();
        let mut air = AirCircuit::new(field, 4, 1, 1).unwrap();
        let x = TableQuery::new(TableColumn::Advice(0), 0);
        let next = TableQuery::new(TableColumn::Advice(0), 1);
        let initial = TableQuery::new(TableColumn::Instance(0), 0);
        air.add_transition(TablePolynomial::new(vec![
            (1, vec![(next, 1)]),
            (16, vec![(x, 1)]),
            (16, vec![]),
        ]))
        .unwrap();
        air.add_boundary(
            0,
            TablePolynomial::new(vec![(1, vec![(x, 1)]), (16, vec![(initial, 1)])]),
        )
        .unwrap();
        let trace = [1, 2, 3, 4];
        let q = air_composition_quotient(&air, &[1], &trace, domain, 6).unwrap();
        assert_eq!(q.degree(), Some(2));
        let xs: Vec<_> = domain.points().collect();
        let p = interpolate(field, &xs, &trace).unwrap();
        let z = vanishing(field, &xs[..3]).unwrap();
        let y = 2;
        let transition = field
            .divide(
                field.subtract(field.subtract(evaluate(&p, 8), evaluate(&p, y)), 1),
                evaluate(&z, y),
            )
            .unwrap();
        let boundary = field.subtract(evaluate(&p, y), 1);
        assert_eq!(
            evaluate(&q, y),
            field.add(transition, field.multiply(6, boundary))
        );
        assert_eq!(
            air_composition_quotient(&air, &[0], &trace, domain, 0),
            Err(CommitmentError::UnsatisfiedAir)
        );
    }
}
