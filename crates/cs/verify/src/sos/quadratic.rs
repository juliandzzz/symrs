//! Homogeneous matrix multipliers on a common generator face.

use num_rational::BigRational;
use num_traits::One;
use symrs::{Polynomial, Symbol};

use crate::polynomial::{Work, constant_sign};

use super::basis::{Terms, add_powers, degree, newton, rational, terms_in};
use super::completion::{Completion, exact_quotient};
use super::gram::Problem;
use super::sparsity::Multiplier;
use super::{Result, SosCertificate, SosOptions, rounding};

/// In a certificate `g_I yᵀQ(x)y`, divide out the known generators *before*
/// solving for Q. This is only an inner relaxation: failure to divide, or to
/// find a Gram on this face, says nothing about sums over different generators.
pub(super) fn factor(
    polynomial: &Polynomial,
    inequalities: &[Polynomial],
    variables: &[Symbol],
    axes: &[bool],
    options: SosOptions,
    work: &mut Work,
) -> Result<Option<(Vec<usize>, SosCertificate)>> {
    let mut quotient = terms_in(polynomial, variables);
    let mut indices = Vec::new();
    for (i, g) in inequalities.iter().enumerate() {
        let factor = terms_in(g, variables);
        if degree(&factor) == 0 {
            continue;
        }
        if let Some(q) = exact_quotient(&quotient, &factor, work)? {
            indices.push(i);
            quotient = q;
            if !options.preordering {
                break;
            }
        }
    }
    if indices.is_empty() || !degree(&quotient).is_multiple_of(2) {
        return Ok(None);
    }

    let completion = Completion::new(variables, &[], options.max_columns);
    if let Some((grams, residual)) = completion.fixed_rows(quotient.clone(), axes, work)?
        && residual.is_empty()
    {
        let [sigma] = super::exact_array(grams);
        return Ok(Some((indices, sigma)));
    }

    // Every summand is linear in y. Its coefficient of y_i is supported
    // inside half the Newton polytope of Q_ii, regardless of the other rows.
    let mut basis = Vec::new();
    for (i, &axis) in axes.iter().enumerate() {
        if axis {
            work.charge(quotient.len())?;
            let diagonal = quotient
                .iter()
                .filter(|(p, _)| p[i] == 2)
                .map(|(p, c)| (p.clone(), c.clone()))
                .collect();
            basis.extend(newton(&diagonal, options.max_columns - basis.len(), work)?);
        }
    }
    let factor = Terms::from([(vec![0; variables.len()], BigRational::one())]);
    Problem::new(variables, quotient, options).solve_weighted(
        vec![Multiplier { basis, factor }],
        work,
        |solution, _| {
            let [sigma] = super::exact_array(solution.into_parts().0);
            Ok((indices.clone(), sigma))
        },
    )
}

/// A non-PSD specialization rules out *every* certificate only if the point
/// satisfies the original constraints. Passing these tests proves nothing.
pub(super) fn refuted(
    polynomial: &Polynomial,
    inequalities: &[Polynomial],
    equalities: &[Polynomial],
    variables: &[Symbol],
    axes: &[bool],
    work: &mut Work,
) -> Result<bool> {
    let size = axes.iter().filter(|&&axis| axis).count();
    super::check_workspace::<BigRational>(size, size)?;
    let basis = super::basis::homogeneous(axes, 1, size, work)?;
    'probe: for value in [0, 1, -1] {
        let parameter = work.constant(BigRational::from_integer(value.into()))?;
        let point = variables
            .iter()
            .zip(axes)
            .filter(|(_, axis)| !**axis)
            .map(|(v, _)| (v.clone(), parameter.clone()))
            .collect();
        for g in inequalities {
            if !constant_sign(&work.compose(g, &point)?).is_some_and(|s| s.is_ge()) {
                continue 'probe;
            }
        }
        for h in equalities {
            if !work.compose(h, &point)?.is_zero() {
                continue 'probe;
            }
        }
        work.charge(super::gram_columns(size)?.saturating_mul(variables.len()))?;
        let terms = terms_in(&work.compose(polynomial, &point)?, variables);
        let coordinates = rounding::upper_triangle(basis.len())
            .map(|(i, j)| {
                let powers = add_powers(&basis[i], &basis[j]);
                terms.get(&powers).cloned().unwrap_or_default() / rational(rounding::weight(i, j))
            })
            .collect::<Vec<_>>();
        if rounding::factor(variables, &basis, &coordinates, work)?.is_none() {
            return Ok(true);
        }
    }
    Ok(false)
}
