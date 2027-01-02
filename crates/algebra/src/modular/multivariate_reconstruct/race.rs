//! Newton and Ben-Or–Tiwari share the geometric probes of one Zippel row.

use super::Zp64;
use crate::modular::{
    half_gcd,
    reconstruction::{evaluate, interpolation_polynomials},
};

/// Samples are f(base^i), i = 1, …, m. A missing result requests another
/// block of probes, never more than the homogeneous degree bound plus one.
pub(super) fn interpolate(
    field: Zp64,
    base: u64,
    degree: usize,
    values: &[u64],
) -> Option<Vec<(u32, u64)>> {
    let mut node = 1;
    let points: Vec<_> = values
        .iter()
        .map(|&value| {
            node = field.mul(node, base);
            (node, value)
        })
        .collect();
    let (_, dense) = interpolation_polynomials(field, &points)?;
    // A zero last Newton difference is a consistency check. Reaching the
    // degree bound instead determines the answer without another probe.
    if dense.len() < points.len() || points.len() > degree {
        if dense.len().saturating_sub(1) > degree {
            return None;
        }
        return dense
            .into_iter()
            .enumerate()
            .filter(|&(_, c)| c != 0)
            .map(|(i, value)| Some((u32::try_from(i).ok()?, value)))
            .collect();
    }
    sparse(field, base, degree, values)
}

/// The generating series of the probes is Σ c_j r_j/(1-r_j X),
/// r_j = base^j. Padé on the first 2T moments gives the same annihilator
/// as the Hankel recurrence, without another Berlekamp–Massey kernel.
fn sparse(field: Zp64, base: u64, degree: usize, values: &[u64]) -> Option<Vec<(u32, u64)>> {
    let (check, moments) = values.split_last()?;
    let order = moments.len() / 2;
    let mut modulus = vec![0; values.len()];
    modulus[moments.len()] = 1;
    let (n, mut d) =
        half_gcd::rational_reconstruction(field, &modulus, moments, order, order).ok()??;
    let terms = d.len() - 1;
    if terms == 0 || n.len() > terms {
        return None;
    }
    let discrepancy = d[1..]
        .iter()
        .zip(moments.iter().rev())
        .fold(field.mul(*check, d[0]), |sum, (&a, &b)| {
            field.add(sum, field.mul(a, b))
        });
    if discrepancy != 0 {
        return None;
    }
    d.reverse();
    // Only the powers allowed by this slice can be roots (FireFly §2.1).
    let mut node = 1;
    let mut roots = Vec::with_capacity(terms);
    for exponent in 0..=degree {
        symrs_core::check_cancelled().ok()?;
        if evaluate(field, &d, node) == 0 {
            roots.push((u32::try_from(exponent).ok()?, node));
            if roots.len() == terms {
                break;
            }
        }
        node = field.mul(node, base);
    }
    if roots.len() != terms {
        return None;
    }
    let system = Vandermonde::new(field, roots.iter().map(|&(_, x)| x))?;
    let coefficients = system.solve(moments[..terms].iter().copied())?;
    Some(
        roots
            .into_iter()
            .map(|(e, _)| e)
            .zip(coefficients)
            .collect(),
    )
}

/// Transposed Vandermonde at powers 1..=t. Synthetic division by X−rᵢ
/// gives a functional annihilating the other nodes, with diagonal rᵢ Q′(rᵢ).
/// Reuse Q and batch-inverted diagonals; storage is linear in support.
pub(super) struct Vandermonde {
    field: Zp64,
    nodes: Vec<u64>,
    polynomial: Vec<u64>,
    inverse: Vec<u64>,
}

impl Vandermonde {
    pub(super) fn new(field: Zp64, nodes: impl Iterator<Item = u64>) -> Option<Self> {
        let nodes: Vec<_> = nodes.collect();
        let mut polynomial = vec![1];
        let mut inverse = nodes.clone();
        for (i, &node) in nodes.iter().enumerate() {
            symrs_core::check_cancelled().ok()?;
            polynomial.push(0);
            for j in (1..polynomial.len()).rev() {
                polynomial[j] = field.sub(polynomial[j - 1], field.mul(node, polynomial[j]));
            }
            polynomial[0] = field.neg(field.mul(node, polynomial[0]));
            for (j, &other) in nodes[..i].iter().enumerate() {
                inverse[i] = field.mul(inverse[i], field.sub(node, other));
                inverse[j] = field.mul(inverse[j], field.sub(other, node));
            }
        }
        field.batch_inv(&mut inverse)?;
        Some(Self {
            field,
            nodes,
            polynomial,
            inverse,
        })
    }

    pub(super) fn solve(&self, samples: impl Iterator<Item = u64>) -> Option<Vec<u64>> {
        let field = self.field;
        let values: Vec<_> = samples.collect();
        self.nodes
            .iter()
            .zip(&self.inverse)
            .map(|(&node, &inverse)| {
                symrs_core::check_cancelled().ok()?;
                let mut weight = 0;
                let mut value = 0;
                for (&q, &sample) in self.polynomial[1..].iter().zip(&values).rev() {
                    weight = field.add(q, field.mul(node, weight));
                    value = field.add(value, field.mul(weight, sample));
                }
                Some(field.mul(value, inverse))
            })
            .collect()
    }
}
