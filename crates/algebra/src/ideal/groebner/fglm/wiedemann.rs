//! Shape-position FGLM from a rectangular block Wiedemann sequence.
//! Only moments, not the D successive quotient vectors, survive a step.

use super::{
    GroebnerBasisError, GroebnerLimits, GroebnerResource, GroebnerStats, LexImage,
    MultiplicationTable, PackedMonomial, PolynomialError, Zp64, add_product, check_term_count,
    record_basis_growth, record_step, residue, resource_error,
};
use crate::modular::ff_kernel::{self, KernelError};

pub(super) fn shape(
    table: &MultiplicationTable<'_>,
    directions: &[PackedMonomial],
    limits: &GroebnerLimits,
    mut storage: usize,
    stats: &mut GroebnerStats,
) -> Result<Option<LexImage>, GroebnerBasisError> {
    let d = table.dimension();
    let field = table.field();
    let last = directions.len() - 1;
    let capacity_error =
        || resource_error(GroebnerResource::BasisTerms, limits.max_total_basis_terms);
    let width = d.checked_mul(directions.len()).ok_or_else(capacity_error)?;
    record_basis_growth(&mut storage, width, limits, stats)?;
    record_basis_growth(&mut storage, d, limits, stats)?;
    let (scalar, coordinates) = moments(table, last, limits, stats)?;
    let Some(generator) = berlekamp_massey(field, &scalar, limits, stats)? else {
        return Ok(None);
    };

    // F is monic of degree D, so the powers of the last variable really
    // are a basis. Do not square-free F: the quotient can have nilpotents.
    let mut standard = Vec::with_capacity(d);
    let mut power = PackedMonomial::zero(directions.len());
    for _ in 0..d {
        standard.push(power.clone());
        power = power
            .mul(&directions[last])
            .ok_or(PolynomialError::ExponentOverflow)?;
    }
    let mut heads = vec![power];
    heads.extend(directions[..last].iter().rev().cloned());
    let mut coefficients = Vec::new();
    coefficients
        .try_reserve_exact(width)
        .map_err(|_| capacity_error())?;
    coefficients.extend_from_slice(&generator.eliminant[..d]);
    check_term_count(
        generator.eliminant.iter().filter(|&&c| c != 0).count(),
        limits,
        stats,
    )?;
    for sequence in coordinates {
        record_step(stats, limits, false)?;
        let coordinate = generator
            .coordinate(field, sequence)
            .map_err(|e| kernel_error(e, limits))?;
        check_term_count(
            1 + coordinate.iter().filter(|&&c| c != 0).count(),
            limits,
            stats,
        )?;
        let end = coefficients.len() + d;
        coefficients.extend(coordinate.into_iter().map(|c| field.neg(c)));
        coefficients.resize(end, 0);
    }
    Ok(Some(LexImage {
        standard,
        heads,
        coefficients,
    }))
}

// Advance one left Krylov vector for the entire right block [1, x_{n-1}, …, x₁].
// Only the scalar column needs 2D moments; D suffice for all coordinates.
fn moments(
    table: &MultiplicationTable<'_>,
    last: usize,
    limits: &GroebnerLimits,
    stats: &mut GroebnerStats,
) -> Result<(Vec<u64>, Vec<Vec<u64>>), GroebnerBasisError> {
    let d = table.dimension();
    let field = table.field();
    let mut seed = field.characteristic();
    let mut row: Vec<_> = (0..d)
        .map(|_| field.normalize(ff_kernel::splitmix64(&mut seed)))
        .collect();
    let mut next = vec![0; d];
    let mut scalar = Vec::with_capacity(2 * d);
    let mut coordinates: Vec<_> = (0..last).map(|_| Vec::with_capacity(d)).collect();
    for k in 0..2 * d {
        record_step(stats, limits, false)?;
        scalar.push(row[0]);
        if k < d {
            for (sequence, axis) in coordinates.iter_mut().zip((0..last).rev()) {
                sequence.push(table.project_variable(&row, axis));
            }
        }
        table.transpose_multiply(last, &row, &mut next);
        std::mem::swap(&mut row, &mut next);
    }
    Ok((scalar, coordinates))
}

struct Generator {
    eliminant: Vec<u64>,
    inverse: Vec<u64>,
}

impl Generator {
    // P_v = polynomial part of F(z) sum_k (uᵀT^k v) z^(-k-1).
    // For v = g(T)1, P_v = g P_1 mod F. The last BM pivot gives
    // P_1^-1 even when F has repeated factors.
    fn coordinate(&self, field: Zp64, mut sequence: Vec<u64>) -> ff_kernel::KernelResult<Vec<u64>> {
        sequence.reverse();
        let product = ff_kernel::multiply(field, &self.eliminant[1..], &sequence)?;
        let numerator = product.get(sequence.len() - 1..).unwrap_or_default();
        ff_kernel::multiply_mod(field, numerator, &self.inverse, &self.eliminant)
    }
}

// Keep the full linear complexity, including trailing zeros of the delay
// polynomial: after reversal those encode the multiplicity of the zero root.
fn berlekamp_massey(
    field: Zp64,
    sequence: &[u64],
    limits: &GroebnerLimits,
    stats: &mut GroebnerStats,
) -> Result<Option<Generator>, GroebnerBasisError> {
    let p = field.characteristic();
    let mut recurrence = vec![1];
    let mut previous = vec![1];
    let mut shift = 1;
    let mut inverse = 1;
    for (n, &moment) in sequence.iter().enumerate() {
        symrs_core::check_cancelled()?;
        let degree = recurrence.len() - 1;
        let mut delta = u128::from(moment);
        for (&c, &s) in recurrence[1..].iter().zip(sequence[..n].iter().rev()) {
            add_product(&mut delta, c, s, p);
        }
        let delta = residue(delta, p);
        if delta == 0 {
            shift += 1;
            continue;
        }
        record_step(stats, limits, true)?;
        let factor = field.mul(delta, inverse);
        let grows = 2 * degree <= n;
        let backup = grows.then(|| recurrence.clone());
        if grows {
            recurrence.resize(n + 2 - degree, 0);
        }
        for (c, &b) in recurrence[shift..].iter_mut().zip(&previous) {
            *c = field.sub(*c, field.mul(factor, b));
        }
        if let Some(backup) = backup {
            previous = backup;
            inverse = field.inv(delta).expect("nonzero discrepancy");
            shift = 1;
        } else {
            shift += 1;
        }
    }
    if recurrence.len() - 1 != sequence.len() / 2 {
        return Ok(None);
    }
    // At the last degree jump B = previous annihilated the first D-1
    // moments, then had discrepancy δ. Hence B P_1 ≡ δ (mod F).
    recurrence.reverse();
    previous.reverse();
    for c in &mut previous {
        *c = field.mul(*c, inverse);
    }
    Ok(Some(Generator {
        eliminant: recurrence,
        inverse: previous,
    }))
}

fn kernel_error(error: KernelError, limits: &GroebnerLimits) -> GroebnerBasisError {
    match error {
        KernelError::Cancelled(e) => e.into(),
        KernelError::Allocation => {
            resource_error(GroebnerResource::BasisTerms, limits.max_total_basis_terms)
        }
        KernelError::Invariant(reason) => GroebnerBasisError::InvariantViolation(reason),
        KernelError::SplitLimit { .. } => unreachable!("polynomial products do not split factors"),
    }
}
