//! Lexicographic elimination of the inverse of the branch guard product.

use super::polynomial::{compact, monomial};
use super::{DifferentialRing, Result, Work};
use crate::Symbol;
use std::collections::{BTreeMap, BTreeSet};
use symrs_algebra::{GroebnerBasis, Monomial, Polynomial};

// Rosenfeld's lemma reduces consistency to the finite algebraic problem once
// the chain is coherent and the inequations are reduced. Eliminate the inverse
// and all jets before the axes to test properness after extending Q[x] to Q(x).
pub(super) fn saturate(
    ring: &DifferentialRing,
    system: &[Polynomial],
    inequations: &[Polynomial],
    work: &mut Work,
) -> Result<Option<Vec<Polynomial>>> {
    if system.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let symbols: BTreeSet<_> = system
        .iter()
        .chain(inequations)
        .flat_map(Polynomial::variables)
        .cloned()
        .collect();
    let mut ranked_symbols = symbols
        .into_iter()
        .map(|symbol| Ok((ring.jet(&symbol)?, symbol)))
        .collect::<Result<Vec<_>>>()?;
    ranked_symbols.sort_by(|(a, _), (b, _)| match (a, b) {
        (Some(a), Some(b)) => ring.compare(b, a),
        _ => a.is_none().cmp(&b.is_none()),
    });
    let name = |index| Symbol::new(format!("__diff_algebra_lex_{index:016x}"));
    let last_jet = ranked_symbols
        .iter()
        .take_while(|(independent, _)| independent.is_some())
        .count();
    let names: BTreeMap<_, _> = ranked_symbols
        .into_iter()
        .map(|(_, symbol)| symbol)
        .zip((1..).map(name))
        .collect();
    let mut equations: Vec<_> = system.iter().map(|p| rename(p, &names)).collect();
    if !inequations.is_empty() {
        let mut guard = monomial(&name(0), 1);
        for neq in inequations {
            let pairs = guard
                .term_count()
                .checked_mul(neq.term_count())
                .ok_or(super::DiffAlgebraError::StepLimit(work.limits.max_steps))?;
            work.charge(pairs)?;
            guard = guard.mul(&rename(neq, &names))?;
        }
        equations.push(guard - Polynomial::one());
    }
    let basis = GroebnerBasis::compute_with_limits(equations, work.limits.groebner)?;
    let cutoff = name(last_jet);
    if basis
        .find_map_polynomial(|p| {
            let in_base = p
                .variables()
                .iter()
                .enumerate()
                .all(|(i, v)| v > &cutoff || super::polynomial::degree(p, i) == 0);
            in_base.then_some(())
        })
        .is_some()
    {
        return Ok(None);
    }
    let inverse = name(0);
    let originals = names.into_iter().map(|(x, y)| (y, x)).collect();
    let eliminated = basis.cloned_polynomials_where(|p| !p.variables().contains(&inverse));
    Ok(Some(
        eliminated.iter().map(|p| rename(p, &originals)).collect(),
    ))
}

fn rename(polynomial: &Polynomial, names: &BTreeMap<Symbol, Symbol>) -> Polynomial {
    let mut variables: Vec<_> = polynomial
        .variables()
        .iter()
        .map(|s| names[s].clone())
        .enumerate()
        .collect();
    variables.sort_by(|(_, a), (_, b)| a.cmp(b));
    let terms = polynomial
        .terms()
        .map(|(powers, coefficient)| {
            (
                Monomial(variables.iter().map(|(index, _)| powers[*index]).collect()),
                coefficient.clone(),
            )
        })
        .collect();
    compact(Polynomial {
        variables: variables.into_iter().map(|(_, s)| s).collect(),
        terms,
    })
}
