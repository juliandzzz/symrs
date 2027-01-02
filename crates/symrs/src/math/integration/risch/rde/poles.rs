//! Normal-pole bounds for D(y) + f y = g in a regular tower.

use super::super::hermite::polynomial_derivative;
use super::super::polynomial::{
    as_function, base_pair, inverse_mod, power, rational_factors, residue_polynomial, split,
};
use super::super::tower::valuation_at_zero;
use super::super::{DifferentialTower, ExtensionKind, Result, RischUnsupported};
use crate::{RationalFunction as Function, Symbol};
use num_traits::{Signed, ToPrimitive};
use symrs_algebra::{ParametricPolynomial as Poly, UniPolynomial};

pub(super) fn denominator(
    tower: &DifferentialTower,
    level: usize,
    f: &Function,
    g: &Function,
) -> Result<Poly> {
    let extension = &tower.extensions()[level - 1];
    let variable = extension.generator();
    let (a, b) = split(f, variable)?;
    let (_, d) = split(g, variable)?;
    let normal = |p: &Poly| -> Result<Poly> {
        if extension.kind() == ExtensionKind::Logarithm {
            return Ok(p.clone());
        }
        let special = power(
            &Poly::indeterminate(variable.clone()),
            valuation_at_zero(p) as u32,
        )?;
        Ok(p.exact_quotient(&special)?)
    };
    // A pole of order m in y produces a pole of order >= m+1 in g,
    // except at a simple pole of f with differential residue exactly m.
    let mut bound = normal(&d.gcd(&d.derivative()?)?)?;
    for group in normal(&b)?.square_free_factorization()?.factors {
        if group.multiplicity != 1 {
            continue;
        }
        let q = group.factor;
        let complement = b.exact_quotient(&q)?;
        let n = a.mul(&inverse_mod(&complement, &q)?)?.div_rem(&q)?.1;
        let dq = polynomial_derivative(tower, &q)?;
        let z = tower.fresh_symbol("pole");
        let residues = residue_polynomial(&q, &n, &dq, &z)?;
        for (root, _) in rational_factors(&constant_slice(&residues, &z)?, &z)? {
            symrs_core::check_cancelled()?;
            if root.degree() != Some(1) {
                continue;
            }
            let r = -root.coefficient(0);
            if !r.is_integer() || !r.is_positive() {
                continue;
            }
            let at_root = n.sub(&dq.scale_by(&Function::from_rational(r.clone()))?)?;
            let support = q.gcd(&at_root)?;
            if support.degree() == Some(0) {
                continue;
            }
            let order = r
                .to_u32()
                .ok_or(RischUnsupported::Limit("RDE pole order"))?;
            if (order as usize).saturating_mul(support.degree().unwrap_or(0))
                > tower.limits().max_rde_degree
            {
                return Err(RischUnsupported::Limit("RDE pole denominator").into());
            }
            let resonance = power(&support, order)?;
            bound = bound.mul(&resonance.exact_quotient(&bound.gcd(&resonance)?)?)?;
        }
    }
    Ok(bound)
}

// A constant root must annul every coefficient in the lower variables.
// One nonzero slice suffices for candidates; the gcd above tests each root.
fn constant_slice(residues: &Poly, z: &Symbol) -> Result<UniPolynomial> {
    let value = as_function(residues)?;
    let mut part = value.numerator().clone();
    for variable in value.numerator().variables().iter().filter(|v| *v != z) {
        part = symrs_algebra::parametric::sparse::split_variable::<u32>(&part, variable)?
            .pop_last()
            .expect("nonzero polynomial")
            .1;
    }
    Ok(base_pair(&Function::from_polynomial(part), z)?.0)
}
