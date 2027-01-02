//! Exact arithmetic decisions for conjunctions of signed atoms.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::RealAlgebraic;
use symrs::math::real_geometry::affine::is_affine;
use symrs::math::real_geometry::formula::{PolyConstraint, RealFormula, RelationOp};
use symrs::math::real_geometry::sos::{SosDecomposition, decompose_sos};
use symrs::math::real_geometry::{GeometryError, calc};
use symrs::{Polynomial, Symbol};
use symrs_algebra::ideal::ideals::PolynomialIdeal;

use crate::nlsat::{self, NlsatConflict, TheoryResult};
use crate::polynomial::{PolynomialLimits, Work, constant_sign};
use crate::virtual_sub::{VsLimits, find_univariate_witness};

use super::projection::Projection;
use super::{SmtBackend, SmtLimits, SmtUnknown};

#[derive(Clone, Copy)]
pub(super) struct Constraint<'a> {
    index: usize,
    polynomial: &'a Polynomial,
    relation: RelationOp,
}

impl<'a> Constraint<'a> {
    pub(super) fn new(index: usize, polynomial: &'a Polynomial, relation: RelationOp) -> Self {
        Self {
            index,
            polynomial,
            relation,
        }
    }
}

pub(super) enum TheoryDecision {
    Sat(Vec<(Symbol, RealAlgebraic)>),
    Conflict(Vec<usize>, Option<NlsatConflict>),
}

enum CadOutcome<'a> {
    Sat(Vec<(Symbol, RealAlgebraic)>),
    Conflict(Vec<Constraint<'a>>),
}

pub(super) struct Theory {
    nlsat: nlsat::Solver,
    limits: SmtLimits,
}

impl Theory {
    pub(super) fn new(limits: SmtLimits) -> Self {
        Self {
            nlsat: nlsat::Solver::new(limits.nlsat),
            limits,
        }
    }

    pub(super) fn check(
        &mut self,
        literals: Vec<Constraint<'_>>,
        backend: SmtBackend,
        single_cube: bool,
    ) -> Result<TheoryDecision, SmtUnknown> {
        symrs_core::check_cancelled()?;
        if literals.is_empty() {
            return Ok(TheoryDecision::Sat(Vec::new()));
        }
        match backend {
            SmtBackend::Cad => match self.cad_check(&literals)? {
                CadOutcome::Sat(reals) => Ok(TheoryDecision::Sat(reals)),
                // All atom polarities are forced: no other trail can use a smaller core.
                CadOutcome::Conflict(_) if single_cube => {
                    Ok(TheoryDecision::Conflict(Vec::new(), None))
                }
                CadOutcome::Conflict(core) => {
                    Ok(TheoryDecision::Conflict(self.minimize(core)?, None))
                }
            },
            SmtBackend::Calc => {
                self.limits.charge_theory_check()?;
                match calc::solve(&cube(&literals), self.limits.calc_limits())? {
                    Some(reals) => Ok(TheoryDecision::Sat(reals)),
                    None => {
                        let core = literals.into_iter().map(|literal| literal.index).collect();
                        Ok(TheoryDecision::Conflict(core, None))
                    }
                }
            }
            SmtBackend::Nlsat => {
                self.limits.charge_theory_check()?;
                let constraints = literals
                    .iter()
                    .map(|l| PolyConstraint::new(l.polynomial.clone(), l.relation))
                    .collect();
                match self.nlsat.solve(constraints)? {
                    TheoryResult::Sat(reals) => Ok(TheoryDecision::Sat(reals)),
                    TheoryResult::Unsat(indices, explanation) => {
                        let core = indices.into_iter().map(|i| literals[i].index).collect();
                        Ok(TheoryDecision::Conflict(core, Some(explanation)))
                    }
                }
            }
        }
    }

    fn cad_check<'a>(&mut self, literals: &[Constraint<'a>]) -> Result<CadOutcome<'a>, SmtUnknown> {
        if literals.is_empty() {
            return Ok(CadOutcome::Sat(Vec::new()));
        }
        self.limits.charge_theory_check()?;
        let mut sample = Vec::new();
        let mut pending = Vec::new();
        // Each component is independent. Check every affine relaxation first:
        // an LP conflict is valid even without the other atoms on this trail.
        for group in components(literals)? {
            symrs_core::check_cancelled()?;
            let (linear, nonlinear): (Vec<_>, Vec<_>) = group
                .into_iter()
                .map(|i| literals[i])
                .partition(|l| is_affine(l.polynomial));
            if !linear.is_empty() {
                let atoms = linear.iter().map(|l| (l.polynomial, l.relation));
                let Some(point) = super::affine::model(atoms)? else {
                    return Ok(CadOutcome::Conflict(linear));
                };
                let accepted = if nonlinear.is_empty() {
                    true
                } else {
                    match cube(&nonlinear).evaluate(&point, self.limits.cad) {
                        Ok(valid) => valid,
                        Err(GeometryError::MissingVariable(_)) => false,
                        Err(error) => return Err(error.into()),
                    }
                };
                if accepted {
                    sample.extend(point);
                    continue;
                }
            }
            pending.push((linear, nonlinear));
        }
        for (mut linear, nonlinear) in pending {
            symrs_core::check_cancelled()?;
            let Some(point) = self.component_model(&linear, &nonlinear)? else {
                linear.extend(nonlinear);
                return Ok(CadOutcome::Conflict(linear));
            };
            sample.extend(point);
        }
        Ok(CadOutcome::Sat(sample))
    }

    fn component_model(
        &self,
        linear: &[Constraint<'_>],
        nonlinear: &[Constraint<'_>],
    ) -> Result<Option<Vec<(Symbol, RealAlgebraic)>>, SmtUnknown> {
        if linear.is_empty() {
            return self.nonlinear_model(nonlinear);
        }
        let retained = nonlinear
            .iter()
            .flat_map(|l| l.polynomial.variables().iter().cloned())
            .collect();
        let projection =
            Projection::new(linear.iter().map(|l| (l.polynomial, l.relation)), &retained)?;
        // Projected rows have no single originating SAT literal. Their indices
        // are local: any conflict is reported on the original component.
        let core: Vec<_> = nonlinear
            .iter()
            .map(|l| (l.polynomial, l.relation))
            .chain(projection.constraints())
            .enumerate()
            .map(|(i, (p, op))| Constraint::new(i, p, op))
            .collect();
        let Some(point) = self.nonlinear_model(&core)? else {
            return Ok(None);
        };
        let sample = projection.lift(point, self.limits.model_limits())?;
        if !cube(linear).evaluate(&sample, self.limits.cad)? {
            return Err(SmtUnknown::InvalidWitness);
        }
        Ok(Some(sample))
    }

    fn nonlinear_model(
        &self,
        literals: &[Constraint<'_>],
    ) -> Result<Option<Vec<(Symbol, RealAlgebraic)>>, SmtUnknown> {
        let variables: BTreeSet<_> = literals
            .iter()
            .flat_map(|l| l.polynomial.variables().iter().cloned())
            .collect();
        let cad = self.limits.cad;
        if let Some(limits) = self.limits.virtual_substitution
            && variables.len() == 1
            && variables.len() <= cad.max_variables()
        {
            let variable = variables.first().expect("one theory variable");
            let constraints: Vec<_> = literals
                .iter()
                .map(|l| PolyConstraint::new(l.polynomial.clone(), l.relation))
                .collect();
            // An unsupported fragment or exhausted precheck leaves CAD in charge.
            if let Ok(witness) = find_univariate_witness(&constraints, variable, limits) {
                return Ok(witness.map(|value| vec![(variable.clone(), value)]));
            }
        }
        symrs_core::check_cancelled()?;
        let ideal = self.equality_ideal(literals, &variables);
        symrs_core::check_cancelled()?;
        if let Some(basis) = &ideal
            && ideal_conflict(basis, literals)?
        {
            return Ok(None);
        }
        let matrix = cube(literals);
        if (2..=cad.max_variables()).contains(&variables.len()) {
            if let Some(limits) = self.limits.virtual_substitution
                && let Some(sample) = axis_sample(literals, &variables, ideal.as_ref(), limits)?
                && matches!(matrix.evaluate(&sample, cad), Ok(true))
            {
                return Ok(Some(sample));
            }
            if let Some(sum) = separating_quadratic(literals)
                && matrix.prenex_normal_form(cad).is_ok()
                && matches!(decompose_sos(&sum, cad), Ok(SosDecomposition::Certified(_)))
            {
                return Ok(None);
            }
        }
        symrs_core::check_cancelled()?;
        let existential = variables
            .into_iter()
            .rev()
            .fold(matrix.clone(), |body, var| RealFormula::exists(var, body));
        let decision = existential.decide_with_limits(cad)?;
        if decision.is_false() {
            return Ok(None);
        }
        let sample = decision.evidence().ok_or(SmtUnknown::InvalidWitness)?;
        if !matrix.evaluate(sample, cad)? {
            return Err(SmtUnknown::InvalidWitness);
        }
        Ok(Some(sample.to_vec()))
    }

    fn equality_ideal(
        &self,
        literals: &[Constraint<'_>],
        variables: &BTreeSet<Symbol>,
    ) -> Option<PolynomialIdeal> {
        let equations: Vec<_> = literals
            .iter()
            .filter(|l| l.relation == RelationOp::Eq)
            .map(|l| l.polynomial.clone())
            .collect();
        if equations.is_empty() {
            return None;
        }
        // Failure of the optional algebraic precheck is not a logical result.
        PolynomialIdeal::new_with_limits(equations, variables.iter().cloned(), self.limits.ideal)
            .ok()
    }

    fn minimize(&mut self, mut core: Vec<Constraint<'_>>) -> Result<Vec<usize>, SmtUnknown> {
        let mut index = 0;
        while index < core.len() && self.limits.max_theory_checks > 0 {
            symrs_core::check_cancelled()?;
            let mut subset = core.clone();
            subset.remove(index);
            match self.cad_check(&subset) {
                Ok(CadOutcome::Conflict(_)) => core = subset,
                Err(error @ SmtUnknown::Theory(GeometryError::Cancelled(_))) => return Err(error),
                _ => index += 1,
            }
        }
        symrs_core::check_cancelled()?;
        Ok(core.into_iter().map(|l| l.index).collect())
    }
}

// Link occurrences to one representative per coordinate, not a quadratic clique.
fn components(literals: &[Constraint<'_>]) -> Result<Vec<Vec<usize>>, SmtUnknown> {
    let mut edges = vec![Vec::new(); literals.len()];
    let mut first = BTreeMap::new();
    for (i, literal) in literals.iter().enumerate() {
        symrs_core::check_cancelled()?;
        for variable in literal.polynomial.variables() {
            let &mut j = first.entry(variable).or_insert(i);
            if i != j {
                edges[i].push(j);
                edges[j].push(i);
            }
        }
    }
    Ok(symrs_core::graph::connected_components(
        literals.len(),
        |i| edges[i].iter().copied(),
    ))
}

fn cube(literals: &[Constraint<'_>]) -> RealFormula {
    RealFormula::and_all(
        literals
            .iter()
            .map(|l| RealFormula::atom(l.polynomial.clone(), l.relation)),
    )
}

fn ideal_conflict(
    ideal: &PolynomialIdeal,
    literals: &[Constraint<'_>],
) -> Result<bool, SmtUnknown> {
    if ideal.is_unit_ideal() {
        return Ok(true);
    }
    for literal in literals {
        symrs_core::check_cancelled()?;
        if literal.relation != RelationOp::Eq
            && let Ok(remainder) = ideal.normal_form(literal.polynomial)
            && constant_sign(&remainder).is_some_and(|sign| !literal.relation.holds(sign))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Choose independent coordinates from the already computed basis and local guards.
/// Coupled equations may reject this product; only replay on the original matrix certifies it.
fn axis_sample(
    literals: &[Constraint<'_>],
    variables: &BTreeSet<Symbol>,
    ideal: Option<&PolynomialIdeal>,
    limits: VsLimits,
) -> Result<Option<Vec<(Symbol, RealAlgebraic)>>, SmtUnknown> {
    let mut axes = BTreeMap::new();
    for variable in variables {
        symrs_core::check_cancelled()?;
        if let Some(equation) = ideal.and_then(|i| i.basis().univariate_eliminant(variable)) {
            axes.insert(
                variable,
                vec![PolyConstraint::new(equation.clone(), RelationOp::Eq)],
            );
        }
    }
    for literal in literals {
        symrs_core::check_cancelled()?;
        if let [variable] = literal.polynomial.variables() {
            let axis = axes.entry(variable).or_default();
            let atom = PolyConstraint::new(literal.polynomial.clone(), literal.relation);
            if axis.first() != Some(&atom) {
                axis.push(atom);
            }
        }
    }
    if axes.is_empty() {
        return Ok(None);
    }
    let mut sample = Vec::new();
    for variable in variables {
        symrs_core::check_cancelled()?;
        let axis = axes.get(variable).map_or(&[][..], Vec::as_slice);
        let Ok(Some(value)) = find_univariate_witness(axis, variable, limits) else {
            symrs_core::check_cancelled()?;
            return Ok(None);
        };
        sample.push((variable.clone(), value));
    }
    Ok(Some(sample))
}

/// For q = Q - c <= 0 and l = d - L < 0, d Q - 2c L + cd is the
/// supporting quadratic for a centered ellipsoid. For general inputs only an
/// exact SOS certificate for a strictly negative combination proves a conflict.
fn separating_quadratic(literals: &[Constraint<'_>]) -> Option<Polynomial> {
    let [a, b] = literals else { return None };
    let strict = |r| matches!(r, RelationOp::Lt | RelationOp::Gt);
    if !strict(a.relation) && !strict(b.relation) {
        return None;
    }
    let mut work = Work::new(PolynomialLimits::default());
    let mut normalize = |atom: &Constraint<'_>| {
        let p = atom.polynomial;
        work.validate(p).ok()?;
        let degree = p
            .terms()
            .map(|(powers, _)| powers.iter().map(|&d| u64::from(d)).sum::<u64>())
            .max()?;
        if !matches!(degree, 1 | 2) {
            return None;
        }
        let (_, c) = p
            .terms()
            .find(|(powers, _)| powers.iter().all(|&d| d == 0))?;
        if c.is_zero() || c.denom().is_zero() {
            return None;
        }
        let magnitude = BigRational::new(c.denom().abs(), c.numer().abs());
        let weight = match atom.relation {
            RelationOp::Le | RelationOp::Lt | RelationOp::Eq => magnitude,
            RelationOp::Ge | RelationOp::Gt => -magnitude,
            RelationOp::Ne => return None,
        };
        let factor = if degree == 1 {
            &weight + &weight
        } else {
            weight
        };
        Some((degree, work.scale(p, factor).ok()?))
    };
    let (a_degree, a) = normalize(a)?;
    let (b_degree, b) = normalize(b)?;
    if a_degree == b_degree {
        return None;
    }
    work.add(&a, &b).ok()
}
