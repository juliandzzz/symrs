//! Exact Cooper quantifier elimination for first-order linear integer arithmetic.

mod matrix;
mod syntax;

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, Zero};
use symrs_algebra::ntheory::crt;
use symrs_core::Symbol;

use crate::{Budget, LogicError, LogicLimits};

use matrix::{Junction, Literal, Matrix, Predicate};
use syntax::words;
pub use syntax::{LinearTerm, PresburgerAtom, PresburgerFormula};

/// Returns a quantifier-free formula equivalent on every integer assignment.
///
/// # Errors
/// Returns an error if the operation exceeds the resource limits.
pub fn eliminate_quantifiers(
    formula: &PresburgerFormula,
    limits: &LogicLimits,
) -> Result<PresburgerFormula, LogicError> {
    let mut budget = Budget::new(limits);
    validate(formula, false, &mut budget)?;
    lower(formula, false, &mut BTreeMap::new(), &mut budget).map(Matrix::into_formula)
}

/// Decides the truth of a closed first-order integer sentence exactly.
///
/// # Errors
/// Returns an error for an open formula or exhausted resources.
pub fn decide(formula: &PresburgerFormula, limits: &LogicLimits) -> Result<bool, LogicError> {
    let mut budget = Budget::new(limits);
    validate(formula, true, &mut budget)?;
    Ok(lower(formula, false, &mut BTreeMap::new(), &mut budget)?.closed_truth())
}

/// Returns an actual value satisfying the outermost existential of a closed sentence.
/// Inner quantifiers are interpreted exactly, including quantifier alternations.
/// `None` proves that no such value exists.
///
/// # Errors
/// Returns an error for an open sentence, a nonexistential root, or exhausted resources.
pub fn existential_witness(
    formula: &PresburgerFormula,
    limits: &LogicLimits,
) -> Result<Option<BigInt>, LogicError> {
    let (variable, body) = leading_existential(formula)?;
    let mut budget = Budget::new(limits);
    validate(formula, true, &mut budget)?;
    witness_for(variable, body, &mut BTreeMap::new(), &mut budget)
}

/// Returns simultaneously satisfying values for the leading existential block.
/// The pairs follow binder order, including repeated names. Later binders with
/// the same name shadow earlier ones. `None` proves the sentence false.
///
/// # Errors
/// Returns an error for an open sentence, a nonexistential root, or exhausted resources.
pub fn existential_witnesses(
    formula: &PresburgerFormula,
    limits: &LogicLimits,
) -> Result<Option<Vec<(Symbol, BigInt)>>, LogicError> {
    let mut binder = leading_existential(formula)?;
    let mut budget = Budget::new(limits);
    validate(formula, true, &mut budget)?;
    let mut fixed = BTreeMap::new();
    let mut chosen = Vec::new();
    loop {
        let (variable, body) = binder;
        fixed.remove(variable);
        let Some(value) = witness_for(variable, body, &mut fixed, &mut budget)? else {
            assert!(
                chosen.is_empty(),
                "the previous witness preserves the existential suffix"
            );
            return Ok(None);
        };
        if let PresburgerFormula::Exists(next_variable, next_body) = body {
            budget.charge(words(&value))?;
            fixed.insert(variable, value.clone());
            chosen.push((variable.clone(), value));
            binder = (next_variable, next_body);
        } else {
            chosen.push((variable.clone(), value));
            return Ok(Some(chosen));
        }
    }
}

fn leading_existential(
    formula: &PresburgerFormula,
) -> Result<(&Symbol, &PresburgerFormula), LogicError> {
    match formula {
        PresburgerFormula::Exists(variable, body) => Ok((variable, body)),
        _ => Err(LogicError::InvalidInput(
            "expected an outer existential quantifier".into(),
        )),
    }
}

fn witness_for<'a>(
    variable: &Symbol,
    body: &'a PresburgerFormula,
    fixed: &mut BTreeMap<&'a Symbol, BigInt>,
    budget: &mut Budget,
) -> Result<Option<BigInt>, LogicError> {
    let matrix = lower(body, false, fixed, budget)?;
    if let Some(scale) = matrix.scale_for(variable, budget)? {
        let cooper = Cooper::new(&matrix, variable, scale, budget)?;
        let mut witness = None;
        cooper.candidates(budget, |branch, sample, budget| {
            if branch.closed_truth() {
                witness = Some(cooper.witness(sample, budget)?);
                return Ok(true);
            }
            Ok(false)
        })?;
        Ok(witness)
    } else {
        Ok(matrix.closed_truth().then(BigInt::zero))
    }
}

fn validate(
    formula: &PresburgerFormula,
    require_closed: bool,
    budget: &mut Budget,
) -> Result<(), LogicError> {
    fn visit<'a>(
        formula: &'a PresburgerFormula,
        bound: &mut Vec<&'a Symbol>,
        depth: usize,
        require_closed: bool,
        size: &mut usize,
        budget: &mut Budget,
    ) -> Result<(), LogicError> {
        use PresburgerFormula::*;
        budget.depth(depth)?;
        budget.tick()?;
        *size = size.saturating_add(1);
        budget.nodes(*size)?;
        match formula {
            True | False => {}
            Atom(atom) => {
                let term = match atom {
                    PresburgerAtom::Le(term)
                    | PresburgerAtom::Eq(term)
                    | PresburgerAtom::Lt(term) => term,
                    PresburgerAtom::Divides(divisor, term) => {
                        budget.charge(words(divisor))?;
                        term
                    }
                };
                *size = size.saturating_add(term.coefficients.len());
                budget.nodes(*size)?;
                term.charge(budget)?;
                if require_closed {
                    for variable in term.coefficients.keys() {
                        if !bound.contains(&variable) {
                            return Err(LogicError::InvalidInput(format!(
                                "free integer variable {}",
                                variable.name()
                            )));
                        }
                    }
                }
            }
            Not(child) => visit(child, bound, depth + 1, require_closed, size, budget)?,
            And(children) | Or(children) => {
                for child in children {
                    visit(child, bound, depth + 1, require_closed, size, budget)?;
                }
            }
            Implies(left, right) => {
                visit(left, bound, depth + 1, require_closed, size, budget)?;
                visit(right, bound, depth + 1, require_closed, size, budget)?;
            }
            Exists(variable, child) | ForAll(variable, child) => {
                bound.push(variable);
                visit(child, bound, depth + 1, require_closed, size, budget)?;
                bound.pop();
            }
        }
        Ok(())
    }
    visit(formula, &mut Vec::new(), 1, require_closed, &mut 0, budget)
}

fn lower<'a>(
    formula: &'a PresburgerFormula,
    negated: bool,
    fixed: &mut BTreeMap<&'a Symbol, BigInt>,
    budget: &mut Budget,
) -> Result<Matrix, LogicError> {
    use PresburgerFormula::*;
    budget.tick()?;
    match formula {
        True | False => Ok(Matrix::Truth(matches!(formula, True) ^ negated)),
        Atom(atom) => {
            let mut literal = Literal::from_atom(atom, negated);
            for (&variable, value) in fixed.iter() {
                if let Some(coefficient) = literal.term.coefficients.remove(variable) {
                    budget.charge(words(value).saturating_add(words(&coefficient)))?;
                    literal.term.constant += value * coefficient;
                }
            }
            literal.simplified(budget)
        }
        Not(child) => lower(child, !negated, fixed, budget),
        And(children) | Or(children) => {
            let mut junction = Junction::new(matches!(formula, Or(_)) ^ negated);
            for child in children {
                let member = lower(child, negated, fixed, budget)?;
                if junction.push(member, budget)? {
                    break;
                }
            }
            Ok(junction.finish())
        }
        Implies(premise, conclusion) => {
            let mut junction = Junction::new(!negated);
            let premise = lower(premise, !negated, fixed, budget)?;
            if !junction.push(premise, budget)? {
                let conclusion = lower(conclusion, negated, fixed, budget)?;
                junction.push(conclusion, budget)?;
            }
            Ok(junction.finish())
        }
        Exists(variable, child) | ForAll(variable, child) => {
            let universal = matches!(formula, ForAll(..)) ^ negated;
            let shadowed = fixed.remove(variable);
            let result = lower(child, negated ^ universal, fixed, budget);
            if let Some(value) = shadowed {
                fixed.insert(variable, value);
            }
            let mut result = result?;
            if let Some(scale) = result.scale_for(variable, budget)? {
                let cooper = Cooper::new(&result, variable, scale, budget)?;
                let mut disjunction = Junction::new(true);
                cooper.candidates(budget, |branch, _, budget| disjunction.push(branch, budget))?;
                result = disjunction.finish();
            }
            if universal {
                result.map_literals(true, budget, &mut |literal, budget| {
                    literal.clone().complemented().simplified(budget)
                })
            } else {
                Ok(result)
            }
        }
    }
}

/// One projection uses `y = scale * x`. Every literal containing `y` has unit
/// coefficient; the implicit congruence `scale | y` excludes spurious integers.
struct Cooper<'a> {
    variable: &'a Symbol,
    scale: BigInt,
    matrix: Matrix,
}

enum Sample<'a> {
    At(&'a LinearTerm),
    Tail {
        residue: &'a BigInt,
        period: &'a BigInt,
    },
}

struct ResidueClass {
    residue: BigInt,
    modulus: BigInt,
}

impl<'a> Cooper<'a> {
    fn new(
        matrix: &Matrix,
        variable: &'a Symbol,
        scale: BigInt,
        budget: &mut Budget,
    ) -> Result<Self, LogicError> {
        let matrix = matrix.map_literals(false, budget, &mut |literal, budget| {
            let mut literal = literal.clone();
            if let Some(coefficient) = literal.term.coefficients.remove(variable) {
                budget.charge(words(&scale).saturating_mul(1 + literal.term.coefficients.len()))?;
                let multiplier = &scale / coefficient.abs();
                literal.term.constant *= &multiplier;
                for value in literal.term.coefficients.values_mut() {
                    *value *= &multiplier;
                }
                literal
                    .term
                    .coefficients
                    .insert(variable.clone(), coefficient.signum());
                if let Predicate::Divides { modulus, .. } = &mut literal.predicate {
                    *modulus *= multiplier;
                }
            }
            literal.simplified(budget)
        })?;
        Ok(Self {
            variable,
            scale,
            matrix,
        })
    }

    fn candidates(
        &self,
        budget: &mut Budget,
        mut yield_branch: impl FnMut(Matrix, Sample<'_>, &mut Budget) -> Result<bool, LogicError>,
    ) -> Result<(), LogicError> {
        if let Some(root) = self.required_root(budget)? {
            let branch = self.finite_branch(&root, budget)?;
            yield_branch(branch, Sample::At(&root), budget)?;
            return Ok(());
        }

        let Some(required) = self.required_residue(budget)? else {
            return Ok(());
        };
        let (period, boundaries) = self.period_and_boundaries(budget)?;
        let tail = self.minus_infinity(budget)?;
        if !matches!(tail, Matrix::Truth(false)) {
            let mut residue = required.residue.clone();
            while residue < period {
                budget.tick()?;
                let branch = self.at(&tail, &LinearTerm::constant(residue.clone()), budget)?;
                if yield_branch(
                    branch,
                    Sample::Tail {
                        residue: &residue,
                        period: &period,
                    },
                    budget,
                )? {
                    return Ok(());
                }
                residue += &required.modulus;
            }
        }

        // Along each residue class, a first true point lies less than one
        // period above some literal's false-to-true boundary.
        for mut boundary in boundaries {
            budget
                .charge(words(&required.modulus).saturating_mul(1 + boundary.coefficients.len()))?;
            let stride = boundary
                .coefficients
                .values()
                .fold(required.modulus.clone(), |gcd, value| gcd.gcd(value));
            let mut offset = (&required.residue - &boundary.constant).mod_floor(&stride);
            boundary.constant += &offset;
            while offset < period {
                budget.tick()?;
                let branch = self.finite_branch(&boundary, budget)?;
                if yield_branch(branch, Sample::At(&boundary), budget)? {
                    return Ok(());
                }
                boundary.constant += &stride;
                offset += &stride;
            }
        }
        Ok(())
    }

    fn required_root(&self, budget: &mut Budget) -> Result<Option<LinearTerm>, LogicError> {
        for literal in self.matrix.conjunctive_literals() {
            budget.tick()?;
            if matches!(literal.predicate, Predicate::Eq)
                && literal.term.coefficients.contains_key(self.variable)
            {
                literal.charge(budget)?;
                return Ok(self.root_of(literal));
            }
        }
        Ok(None)
    }

    fn required_residue(&self, budget: &mut Budget) -> Result<Option<ResidueClass>, LogicError> {
        let mut class = (BigInt::zero(), self.scale.clone());
        for literal in self.matrix.conjunctive_literals() {
            budget.tick()?;
            if let Predicate::Divides {
                modulus,
                positive: true,
            } = &literal.predicate
                && literal.term.coefficients.len() == 1
                && let Some(coefficient) = literal.term.coefficients.get(self.variable)
            {
                literal.charge(budget)?;
                budget.charge(words(&class.0).saturating_add(words(&class.1)))?;
                let residue = if coefficient.is_positive() {
                    -&literal.term.constant
                } else {
                    literal.term.constant.clone()
                };
                let Some(combined) = crt(&[class, (residue, modulus.clone())]) else {
                    return Ok(None);
                };
                class = combined;
            }
        }
        Ok(Some(ResidueClass {
            residue: class.0,
            modulus: class.1,
        }))
    }

    fn period_and_boundaries(
        &self,
        budget: &mut Budget,
    ) -> Result<(BigInt, BTreeSet<LinearTerm>), LogicError> {
        let mut period = self.scale.clone();
        let mut boundaries = BTreeSet::new();
        self.matrix.visit_literals(budget, &mut |literal, budget| {
            let Some(coefficient) = literal.term.coefficients.get(self.variable) else {
                return Ok(());
            };
            match &literal.predicate {
                Predicate::Divides { modulus, .. } => {
                    budget.charge(words(&period).saturating_add(words(modulus)))?;
                    period = period.lcm(modulus);
                }
                Predicate::Le if coefficient.is_positive() => {}
                _ => {
                    literal.charge(budget)?;
                    if let Some(mut boundary) = self.root_of(literal) {
                        if matches!(literal.predicate, Predicate::Ne) {
                            boundary.constant += 1;
                        }
                        boundaries.insert(boundary);
                    }
                }
            }
            Ok(())
        })?;
        Ok((period, boundaries))
    }

    fn root_of(&self, literal: &Literal) -> Option<LinearTerm> {
        let coefficient = literal.term.coefficients.get(self.variable)?;
        let mut root = literal.term.clone();
        root.coefficients.remove(self.variable);
        Some(if coefficient.is_positive() {
            root.negated()
        } else {
            root
        })
    }

    fn minus_infinity(&self, budget: &mut Budget) -> Result<Matrix, LogicError> {
        self.matrix
            .map_literals(false, budget, &mut |literal, budget| {
                if let Some(coefficient) = literal.term.coefficients.get(self.variable) {
                    match literal.predicate {
                        Predicate::Le => return Ok(Matrix::Truth(coefficient.is_positive())),
                        Predicate::Eq => return Ok(Matrix::Truth(false)),
                        Predicate::Ne => return Ok(Matrix::Truth(true)),
                        Predicate::Divides { .. } => {}
                    }
                }
                literal.clone().simplified(budget)
            })
    }

    fn finite_branch(&self, value: &LinearTerm, budget: &mut Budget) -> Result<Matrix, LogicError> {
        let mut conjunction = Junction::new(false);
        if !self.scale.is_one() {
            value.charge(budget)?;
            let integral =
                Literal::divides(self.scale.clone(), value.clone()).simplified(budget)?;
            if conjunction.push(integral, budget)? {
                return Ok(conjunction.finish());
            }
        }
        let branch = self.at(&self.matrix, value, budget)?;
        conjunction.push(branch, budget)?;
        Ok(conjunction.finish())
    }

    fn at(
        &self,
        matrix: &Matrix,
        value: &LinearTerm,
        budget: &mut Budget,
    ) -> Result<Matrix, LogicError> {
        matrix.map_literals(false, budget, &mut |literal, budget| {
            let mut literal = literal.clone();
            if let Some(coefficient) = literal.term.coefficients.remove(self.variable) {
                value.charge(budget)?;
                literal.term.add_signed(value, coefficient.sign());
            }
            literal.simplified(budget)
        })
    }

    fn witness(&self, sample: Sample<'_>, budget: &mut Budget) -> Result<BigInt, LogicError> {
        let normalized = match sample {
            Sample::At(term) => term.constant.clone(),
            Sample::Tail { residue, period } => {
                let mut cutoff: Option<BigInt> = None;
                self.matrix.visit_literals(budget, &mut |literal, budget| {
                    if !matches!(literal.predicate, Predicate::Divides { .. })
                        && let Some(coefficient) = literal.term.coefficients.get(self.variable)
                    {
                        literal.charge(budget)?;
                        let root = if coefficient.is_positive() {
                            -&literal.term.constant
                        } else {
                            literal.term.constant.clone()
                        };
                        if cutoff.as_ref().is_none_or(|current| &root < current) {
                            cutoff = Some(root);
                        }
                    }
                    Ok(())
                })?;
                // Realize the successful residue strictly below all ordered
                // roots, with one exact floor division rather than a search.
                if let Some(cutoff) = cutoff {
                    let upper = cutoff - residue - BigInt::one();
                    residue + period * upper.div_floor(period)
                } else {
                    residue.clone()
                }
            }
        };
        Ok(normalized / &self.scale)
    }
}

#[cfg(test)]
mod tests;
