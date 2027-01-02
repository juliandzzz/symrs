use std::collections::{BTreeMap, HashSet};

use num_rational::BigRational;
use num_traits::One;
use rayon::prelude::*;
use symrs_algebra::elimination::{EliminationError, EliminationLimits};
use symrs_algebra::polynomial::canonical_support;
use symrs_algebra::{discriminant_with_limits, resultant_with_limits};

use crate::{Polynomial, Symbol};

use super::limits::{GeometryError, Work};
use super::polynomials::{coefficients, constant_value, degree, from_terms, reduced_ratio, scale};

#[derive(Debug)]
pub(super) struct ProjectionLevel {
    basis: Vec<Polynomial>,
    signature: Vec<Polynomial>,
}

impl ProjectionLevel {
    pub(super) fn basis(&self) -> &[Polynomial] {
        &self.basis
    }

    pub(super) fn signature(&self) -> &[Polynomial] {
        &self.signature
    }
}

/// McCallum–Parusiński–Păunescu (2019), Theorem 5.1: the product of a
/// square-free coprime basis excluding the coordinate factor has nonzero
/// leading coefficient, constant coefficient and discriminant. The pairwise
/// resultants and individual discriminants control the product discriminant.
pub(super) fn project(
    input: &[Polynomial],
    variables: &[Symbol],
    describing_depth: usize,
    work: &mut Work,
) -> Result<Vec<ProjectionLevel>, GeometryError> {
    let mut carry = ProjectionSet::default();
    for polynomial in input {
        carry.insert(polynomial.clone(), work)?;
    }
    let mut levels = Vec::with_capacity(variables.len());
    let mut pending = carry.ordered;
    for index in (0..variables.len()).rev() {
        let (level, base) = project_level(
            pending,
            &variables[..=index],
            index < describing_depth,
            work,
        )?;
        levels.push(level);
        pending = base;
    }
    levels.reverse();
    Ok(levels)
}

/// One projection for a witness or the union of a minimal cover’s reasons.
/// Refining their *joint* basis preserves coincidences and overlaps even when
/// the local supports share factors or a polynomial nullifies on the base.
pub(super) fn project_level(
    input: Vec<Polynomial>,
    variables: &[Symbol],
    describing: bool,
    work: &mut Work,
) -> Result<(ProjectionLevel, Vec<Polynomial>), GeometryError> {
    let variable = variables.last().expect("projection has a main variable");
    crate::check_cancelled()?;
    let mut active = Vec::new();
    let mut base = ProjectionSet::default();
    for polynomial in input {
        if degree(&polynomial, variable) == 0 {
            base.insert(polynomial, work)?;
        } else {
            active.push(polynomial);
        }
    }
    let mut basis = primitive_basis(active, variable, &mut base, work)?;
    let signature = if describing {
        // Differentiate the basis, not the multiplicities of projection eliminants.
        let jets = description_jets(basis, variables, work)?;
        basis = primitive_basis(jets.clone(), variable, &mut base, work)?;
        jets
    } else {
        Vec::new()
    };
    if variables.len() > 1 {
        project_basis(&basis, variable, &mut base, work)?;
    }
    Ok((ProjectionLevel { basis, signature }, base.ordered))
}

// A Lazard section on a nullified fiber may be invisible to ordinary signs.
// The mixed jets include its first nonzero specialization and the univariate
// derivative chain, so Thom sign conditions separate all cells of the stack.
fn description_jets(
    polynomials: Vec<Polynomial>,
    variables: &[Symbol],
    work: &mut Work,
) -> Result<Vec<Polynomial>, GeometryError> {
    let mut jets = ProjectionSet::default();
    let main = variables
        .last()
        .expect("a signature has a lifting variable");
    for polynomial in polynomials {
        jets.insert(polynomial, work)?;
    }
    for variable in variables {
        for index in 0..jets.ordered.len() {
            crate::check_cancelled()?;
            let mut jet = jets.ordered[index].partial_derivative(variable);
            while degree(&jet, main) > 0 {
                let next = jet.partial_derivative(variable);
                jets.insert(jet, work)?;
                jet = next;
            }
        }
    }
    Ok(jets.ordered)
}

fn primitive_basis(
    active: Vec<Polynomial>,
    variable: &Symbol,
    base: &mut ProjectionSet,
    work: &mut Work,
) -> Result<Vec<Polynomial>, GeometryError> {
    let mut primitive = ProjectionSet::default();
    for polynomial in active {
        let coeffs = coefficients(&polynomial, variable);
        let content = content(&coeffs, work)?;
        let body = if constant_value(&content).is_some() {
            polynomial
        } else {
            let quotient = exact_quotient(&polynomial, &content, work)?;
            base.insert(content, work)?;
            quotient
        };
        let radical = if degree(&body, variable) == 1 {
            body
        } else {
            reduced_ratio(&body, &body.partial_derivative(variable), work)?
                .numerator()
                .clone()
        };
        if !coeffs.contains_key(&0) {
            let coordinate = from_terms([variable.clone()], [([1], BigRational::one())]);
            let quotient = exact_quotient(&radical, &coordinate, work)?;
            primitive.insert(coordinate, work)?;
            primitive.insert(quotient, work)?;
        } else {
            primitive.insert(radical, work)?;
        }
    }
    coprime_basis(primitive.ordered, work)
}

fn content(
    coeffs: &BTreeMap<u32, Polynomial>,
    work: &mut Work,
) -> Result<Polynomial, GeometryError> {
    if coeffs.values().any(|c| constant_value(c).is_some()) {
        return Ok(Polynomial::one());
    }
    let mut coefficients = coeffs.values();
    let mut common = coefficients
        .next()
        .expect("positive-degree polynomial")
        .clone();
    for coefficient in coefficients {
        let reduced = reduced_ratio(&common, coefficient, work)?;
        common = exact_quotient(&common, reduced.numerator(), work)?;
        if constant_value(&common).is_some() {
            return Ok(Polynomial::one());
        }
    }
    Ok(common)
}

// GCD refinement suffices; irreducible factorization is not needed for the
// nonzero product discriminant, nor for multiplicativity of Lazard evaluation.
fn coprime_basis(
    polynomials: Vec<Polynomial>,
    work: &mut Work,
) -> Result<Vec<Polynomial>, GeometryError> {
    let mut basis = Vec::new();
    for mut pending in polynomials {
        for index in 0..basis.len() {
            if constant_value(&pending).is_some() {
                break;
            }
            let reduced = reduced_ratio(&pending, &basis[index], work)?;
            let remainder = monic(reduced.numerator());
            if remainder == pending {
                continue;
            }
            if constant_value(reduced.denominator()).is_none() {
                basis[index] = monic(&exact_quotient(&pending, &remainder, work)?);
                basis.push(reduced.denominator().clone());
            }
            pending = remainder;
        }
        if constant_value(&pending).is_none() {
            basis.push(pending);
        }
    }
    Ok(basis)
}

fn project_basis(
    basis: &[Polynomial],
    variable: &Symbol,
    base: &mut ProjectionSet,
    work: &mut Work,
) -> Result<(), GeometryError> {
    // Bound the live pairs and their eliminants, not the size of the projection.
    const BATCH_SIZE: usize = 256;
    let mut tasks = Vec::new();
    for (index, polynomial) in basis.iter().enumerate() {
        let coeffs = coefficients(polynomial, variable);
        let (&d, leading) = coeffs.last_key_value().expect("nonzero basis element");
        base.insert(leading.clone(), work)?;
        if let Some(trailing) = coeffs.get(&0) {
            base.insert(trailing.clone(), work)?;
        }
        if d > 1 {
            work.step(
                (d as usize)
                    .saturating_mul(2)
                    .saturating_sub(1)
                    .saturating_pow(3),
            )?;
            tasks.push(Eliminant::Discriminant(polynomial));
        }
        for other in &basis[..index] {
            let size = (d as usize).saturating_add(degree(other, variable) as usize);
            work.step(size.saturating_pow(3))?;
            tasks.push(Eliminant::Resultant(other, polynomial));
            if tasks.len() >= BATCH_SIZE {
                compute_batch(&mut tasks, variable, base, work)?;
            }
        }
    }
    compute_batch(&mut tasks, variable, base, work)
}

fn compute_batch(
    tasks: &mut Vec<Eliminant<'_>>,
    variable: &Symbol,
    base: &mut ProjectionSet,
    work: &mut Work,
) -> Result<(), GeometryError> {
    let compute = |task: Eliminant<'_>| -> Result<_, GeometryError> {
        crate::check_cancelled()?;
        Ok(task.compute(variable, work.elimination())?)
    };
    const PARALLEL_TASKS: usize = 8;
    let results: Vec<_> = if tasks.len() >= PARALLEL_TASKS {
        let active = crate::ActiveCancellation::snapshot();
        tasks
            .par_drain(..)
            .map(|task| active.enter(|| compute(task)))
            .collect()
    } else {
        tasks.drain(..).map(compute).collect()
    };
    for result in results {
        let polynomial = result?;
        if polynomial.is_zero() {
            return Err(GeometryError::Invariant("zero eliminant of a Lazard basis"));
        }
        base.insert(polynomial, work)?;
    }
    Ok(())
}

enum Eliminant<'a> {
    Discriminant(&'a Polynomial),
    Resultant(&'a Polynomial, &'a Polynomial),
}

impl Eliminant<'_> {
    fn compute(
        self,
        variable: &Symbol,
        limits: &EliminationLimits,
    ) -> Result<Polynomial, EliminationError> {
        match self {
            Self::Discriminant(p) => discriminant_with_limits(p, variable, limits),
            Self::Resultant(p, q) => resultant_with_limits(p, q, variable, limits),
        }
    }
}

fn exact_quotient(
    numerator: &Polynomial,
    denominator: &Polynomial,
    work: &mut Work,
) -> Result<Polynomial, GeometryError> {
    if let Some(unit) = constant_value(denominator) {
        return Ok(scale(numerator, &unit.recip()));
    }
    Ok(reduced_ratio(numerator, denominator, work)?.to_polynomial()?)
}

#[derive(Default)]
struct ProjectionSet {
    seen: HashSet<Polynomial>,
    ordered: Vec<Polynomial>,
}

impl ProjectionSet {
    fn insert(&mut self, polynomial: Polynomial, work: &mut Work) -> Result<(), GeometryError> {
        work.step(polynomial.term_count().max(1))?;
        work.validate_polynomial(&polynomial)?;
        if constant_value(&polynomial).is_none() {
            let normalized = monic(&polynomial);
            work.validate_polynomial(&normalized)?;
            if self.seen.insert(normalized.clone()) {
                self.ordered.push(normalized);
            }
        }
        Ok(())
    }
}

pub(super) fn monic(polynomial: &Polynomial) -> Polynomial {
    let (_, leading) = polynomial.terms().next_back().expect("nonzero polynomial");
    let mut normalized = canonical_support(polynomial.clone());
    if !leading.is_one() {
        for coefficient in normalized.terms.values_mut() {
            *coefficient /= leading;
        }
    }
    normalized
}

#[cfg(test)]
mod tests {
    use super::super::limits::CadLimits;
    use super::*;
    #[test]
    fn parallel_eliminants_inherit_the_calling_threads_timeout() {
        let x = Symbol::new("x");
        let p =
            Polynomial::from_expr(&crate::Expr::pow(crate::Expr::symbol("x"), 2).unwrap()).unwrap();
        let mut tasks = (0..8).map(|_| Eliminant::Discriminant(&p)).collect();
        let mut base = ProjectionSet::default();
        let mut work = Work::new(CadLimits::unbounded().with_max_sylvester_dimension(0));
        let token = crate::CancellationToken::new();
        token.cancel_with(crate::CancelReason::Timeout);
        let result = crate::with_cancellation(&token, || {
            compute_batch(&mut tasks, &x, &mut base, &mut work)
        });
        assert_eq!(
            result,
            Err(GeometryError::Cancelled(crate::Cancelled::timeout()))
        );
    }
}
