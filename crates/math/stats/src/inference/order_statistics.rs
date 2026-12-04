//! Distribution of a one-based order statistic in an iid sample.

use symrs::Piecewise;
use symrs_core::Expr;

use super::InferenceError;
use crate::expressions::{
    add, binomial, bounded_count, complement, int, is_one, is_zero, mul, pow,
};
use crate::{Distribution, piecewise};

/// CDF of the `rank`-th smallest of `sample_size` iid draws. Works for
/// continuous and discrete laws; ties count toward the event `X ≤ x`.
pub fn order_statistic_cdf(
    law: &Distribution,
    sample_size: u64,
    rank: u64,
    x: &Expr,
) -> Result<Piecewise, InferenceError> {
    require_order(sample_size, rank)?;
    let cdf = law.cdf(x)?;
    let tail = |value: &Expr| tail_probability(sample_size, rank, value);
    let branches = cdf
        .branches()
        .iter()
        .map(|branch| (tail(&branch.value), branch.condition.clone()));
    Ok(piecewise(branches, tail(default_value(&cdf))))
}

/// PDF of the `rank`-th smallest iid draw from a continuous law. It uses
/// the same endpoint convention and support branches as the base PDF.
pub fn order_statistic_pdf(
    law: &Distribution,
    sample_size: u64,
    rank: u64,
    x: &Expr,
) -> Result<Piecewise, InferenceError> {
    require_order(sample_size, rank)?;
    let pdf = law.pdf(x)?;
    let density = default_value(&pdf);
    if is_zero(density) || sample_size == 1 {
        return Ok(pdf);
    }
    // On the PDF support, the CDF default gives the interior expression,
    // with its continuous extension at included endpoints.
    let cdf = law.cdf(x)?;
    let cdf = default_value(&cdf);
    let default = mul([
        int(binomial(sample_size, rank) * rank),
        pow(cdf.clone(), rank - 1),
        pow(complement(cdf.clone()), sample_size - rank),
        density.clone(),
    ]);
    let branches = pdf
        .branches()
        .iter()
        .map(|branch| (branch.value.clone(), branch.condition.clone()));
    Ok(piecewise(branches, default))
}

fn tail_probability(n: u64, k: u64, cdf: &Expr) -> Expr {
    if n == 1 || is_zero(cdf) || is_one(cdf) {
        return cdf.clone();
    }
    let mut coefficient = binomial(n, k);
    let survival = complement(cdf.clone());
    add((k..=n).map(|j| {
        let term = mul([
            int(coefficient.clone()),
            pow(cdf.clone(), j),
            pow(survival.clone(), n - j),
        ]);
        coefficient = (&coefficient * (n - j)) / (j + 1);
        term
    }))
}

fn require_order(sample_size: u64, rank: u64) -> Result<(), InferenceError> {
    if rank == 0 || rank > sample_size {
        return Err(InferenceError::InvalidOrder { rank, sample_size });
    }
    Ok(bounded_count(sample_size)?)
}

fn default_value(piecewise: &Piecewise) -> &Expr {
    piecewise
        .default()
        .expect("distribution PDFs and CDFs always have a default branch")
}
