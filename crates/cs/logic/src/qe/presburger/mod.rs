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
        let mut bounds = BTreeSet::new();
        for literal in self.matrix.conjunctive_literals() {
            budget.tick()?;
            if !literal.term.coefficients.contains_key(self.variable) {
                continue;
            }
            match literal.predicate {
                Predicate::Eq => {
                    literal.charge(budget)?;
                    return Ok(self.root_of(literal));
                }
                Predicate::Le => {
                    literal.charge(budget)?;
                    // Opposite bounds on the same form require that form to be zero.
                    if bounds.contains(&literal.term.clone().negated()) {
                        return Ok(self.root_of(literal));
                    }
                    bounds.insert(&literal.term);
                }
                _ => {}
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
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use PresburgerFormula as F;

    #[test]
    fn opposite_strict_bounds_project_without_enumerating_the_modulus() {
        let x = LinearTerm::variable("x");
        let y = LinearTerm::variable("y");
        let modulus = 100_000;
        let body = F::And(vec![
            F::divides(modulus, x.clone()),
            F::lt(&y, &x),
            F::lt(&x, &LinearTerm::new(2, [("y", 1)])),
        ]);
        let result = eliminate_quantifiers(&F::exists("x", body), &LogicLimits::default());
        assert_eq!(
            result.unwrap(),
            F::divides(modulus, LinearTerm::new(1, [("y", 1)]))
        );
    }

    #[test]
    fn symbolic_equality_projects_to_divisibility_even_with_huge_coefficients() {
        let scale = (BigInt::one() << 190usize) + BigInt::from(19);
        let body = F::eq(
            &LinearTerm::new(0, [("x", -&scale), ("y", BigInt::one())]),
            &LinearTerm::constant(0),
        );
        let quantified = F::exists("x", body);
        let projected = eliminate_quantifiers(&quantified, &LogicLimits::default()).unwrap();
        for y in [BigInt::zero(), -&scale, &scale * 2, &scale + 1, -&scale + 1] {
            assert_eq!(
                quantifier_free(&projected, &[("y", y.clone())]),
                (&y % &scale).is_zero()
            );
        }
    }

    #[test]
    fn lcm_combines_opposite_coefficients_and_non_coprime_divisibilities() {
        let matrix = F::And(vec![
            F::le(
                &LinearTerm::new(-29, [("x", 6), ("y", 1)]),
                &LinearTerm::constant(0),
            ),
            F::le(
                &LinearTerm::new(24, [("x", -8), ("y", 1)]),
                &LinearTerm::constant(0),
            ),
            F::divides(4, LinearTerm::new(0, [("x", 3), ("y", 1)])),
            F::divides(-6, LinearTerm::new(0, [("x", -5), ("y", 1)])),
        ]);
        let projected =
            eliminate_quantifiers(&F::exists("x", matrix), &LogicLimits::default()).unwrap();
        // For these y the two inequalities imply -5 <= x <= 8.
        for y in -20..=20 {
            let expected = (-5..=8).any(|x| {
                6 * x + y <= 29
                    && -8 * x + y <= -24
                    && (3 * x + y) % 4 == 0
                    && (-5 * x + y) % 6 == 0
            });
            assert_eq!(
                quantifier_free(&projected, &[("y", y.into())]),
                expected,
                "y = {y}"
            );
        }
    }

    #[test]
    fn lower_witness_search_uses_offsets_and_disequality_boundaries() {
        let x = LinearTerm::variable("x");
        let four = LinearTerm::constant(4);
        let eight = LinearTerm::constant(8);
        let body = F::And(vec![
            F::le(&four, &x),
            F::lt(&x, &eight),
            F::Not(Box::new(F::eq(&four, &x))),
            F::divides(4, LinearTerm::new(-3, [("x", 1)])),
        ]);
        let sentence = F::exists("x", body);
        assert_eq!(
            existential_witness(&sentence, &LogicLimits::default()).unwrap(),
            Some(7.into())
        );

        let sentence = F::exists(
            "x",
            F::And(vec![
                F::le(&four, &x),
                F::le(&x, &LinearTerm::constant(5)),
                F::Not(Box::new(F::eq(&x, &four))),
            ]),
        );
        assert_eq!(
            existential_witness(&sentence, &LogicLimits::default()).unwrap(),
            Some(5.into())
        );
    }

    #[test]
    fn minus_infinity_witness_is_a_concrete_large_negative_integer() {
        let ceiling = -(BigInt::one() << 256usize);
        let body = F::And(vec![
            F::lt(
                &LinearTerm::variable("x"),
                &LinearTerm::constant(ceiling.clone()),
            ),
            F::divides(7, LinearTerm::new(1, [("x", 3)])),
            F::Not(Box::new(F::divides(5, LinearTerm::new(2, [("x", -2)])))),
        ]);
        let sentence = F::exists("x", body.clone());
        let witness = existential_witness(&sentence, &LogicLimits::default())
            .unwrap()
            .unwrap();
        assert!(witness < ceiling);
        assert!(quantifier_free(&body, &[("x", witness)]));
        assert!(decide(&sentence, &LogicLimits::default()).unwrap());
    }

    #[test]
    fn huge_mandatory_congruences_use_a_crt_stride_in_both_cooper_branches() {
        let modulus = BigInt::one() << 190usize;
        let large: BigInt = &modulus * 3;
        let target: BigInt = BigInt::one() << 350usize;
        let x = LinearTerm::variable("x");
        let x_plus_one = LinearTerm::new(1, [("x", 1)]);
        let congruences = F::And(vec![
            F::divides(modulus, x_plus_one.clone()),
            F::divides(large.clone(), x_plus_one),
        ]);
        let limits = LogicLimits {
            max_steps: 1_000,
            ..LogicLimits::default()
        };
        let lower = F::And(vec![
            congruences.clone(),
            F::le(&LinearTerm::constant(target.clone()), &x),
        ]);
        let witness = existential_witness(&F::exists("x", lower.clone()), &limits)
            .unwrap()
            .unwrap();
        assert_eq!(
            witness,
            (&target + BigInt::one()).div_ceil(&large) * &large - BigInt::one()
        );
        assert!(quantifier_free(&lower, &[("x", witness)]));
        let upper = F::And(vec![
            congruences.clone(),
            F::lt(&x, &LinearTerm::constant(-&target)),
        ]);
        let witness = existential_witness(&F::exists("x", upper.clone()), &limits)
            .unwrap()
            .unwrap();
        assert!(quantifier_free(&upper, &[("x", witness)]));
        let incompatible = F::exists("x", F::And(vec![congruences, F::divides(2, x)]));
        assert_eq!(existential_witness(&incompatible, &limits).unwrap(), None);
    }

    #[test]
    fn witness_recovers_original_variable_after_coefficient_scaling() {
        let target: BigInt = BigInt::one() << 200usize;
        let body = F::And(vec![
            F::le(
                &LinearTerm::constant(target.clone()),
                &LinearTerm::variable("x"),
            ),
            F::divides(5, LinearTerm::new(-3 * &target - 3, [("x", 3)])),
        ]);
        let sentence = F::exists("x", body.clone());
        let witness = existential_witness(&sentence, &LogicLimits::default())
            .unwrap()
            .unwrap();
        assert_eq!(witness, &target + 1);
        assert!(quantifier_free(&body, &[("x", witness)]));
    }

    #[test]
    fn quantifier_alternation_and_shadowing_do_not_capture_sibling_variables() {
        let x = LinearTerm::variable("x");
        let y = LinearTerm::variable("y");
        let inner = F::exists("x", F::eq(&x, &y));
        let parity = F::exists(
            "y",
            F::And(vec![inner, F::eq(&LinearTerm::new(0, [("y", 2)]), &x)]),
        );
        let odd = F::Not(Box::new(F::divides(2, x.clone())));
        let equivalent_to_even = F::forall(
            "x",
            F::And(vec![
                F::Implies(
                    Box::new(parity.clone()),
                    Box::new(F::Not(Box::new(odd.clone()))),
                ),
                F::Implies(Box::new(odd), Box::new(F::Not(Box::new(parity.clone())))),
            ]),
        );
        assert!(decide(&equivalent_to_even, &LogicLimits::default()).unwrap());
        assert!(!decide(&F::forall("x", parity.clone()), &LogicLimits::default()).unwrap());
        let inhabited = F::exists(
            "x",
            F::forall("y", F::Implies(Box::new(F::eq(&x, &y)), Box::new(parity))),
        );
        let witness = existential_witness(&inhabited, &LogicLimits::default())
            .unwrap()
            .unwrap();
        assert!((witness % BigInt::from(2)).is_zero());
    }

    #[test]
    fn leading_existential_block_witnesses_jointly_satisfy_the_original_atoms() {
        let cutoff = -(BigInt::one() << 180usize);
        let body = F::And(vec![
            F::lt(&LinearTerm::variable("x"), &LinearTerm::constant(cutoff)),
            F::eq(
                &LinearTerm::new(0, [("x", 3), ("y", 1)]),
                &LinearTerm::constant(2),
            ),
            F::divides(5, LinearTerm::new(1, [("y", 2), ("z", 1)])),
            F::le(&LinearTerm::constant(0), &LinearTerm::variable("z")),
        ]);
        let sentence = F::exists("x", F::exists("y", F::exists("z", body.clone())));
        let limits = LogicLimits::default();
        let values = existential_witnesses(&sentence, &limits).unwrap().unwrap();
        let assignment: Vec<_> = values
            .iter()
            .map(|(variable, value)| (variable.name(), value.clone()))
            .collect();
        assert_eq!(
            assignment.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
            ["x", "y", "z"]
        );
        assert!(quantifier_free(&body, &assignment));
        assert_eq!(
            existential_witness(&sentence, &limits).unwrap(),
            Some(assignment[0].1.clone())
        );
    }

    #[test]
    fn block_witness_preserves_shadowed_binders_and_restricts_substitution_to_free_variables() {
        let x = LinearTerm::variable("x");
        let y = LinearTerm::variable("y");
        let three = LinearTerm::constant(3);
        let body = F::And(vec![
            F::eq(&x, &three),
            F::eq(&y, &x),
            F::forall(
                "x",
                F::Implies(
                    Box::new(F::eq(&x, &LinearTerm::constant(4))),
                    Box::new(F::lt(&y, &x)),
                ),
            ),
        ]);
        let sentence = F::exists("x", F::exists("x", F::exists("y", body)));
        let limits = LogicLimits::default();
        assert_eq!(
            existential_witnesses(&sentence, &limits).unwrap(),
            Some(vec![
                ("x".into(), 0.into()),
                ("x".into(), 3.into()),
                ("y".into(), 3.into())
            ])
        );
        assert_eq!(
            existential_witnesses(&F::exists("x", F::exists("y", F::False)), &limits).unwrap(),
            None
        );
    }

    #[test]
    fn constant_atoms_vacuous_variables_and_integer_rounding_simplify() {
        let impossible = F::exists(
            "x",
            F::eq(&LinearTerm::new(1, [("x", 2)]), &LinearTerm::constant(0)),
        );
        assert_eq!(
            existential_witness(&impossible, &LogicLimits::default()).unwrap(),
            None
        );
        let zero_divisor = F::exists("x", F::divides(0, LinearTerm::new(1, [("x", -1)])));
        assert_eq!(
            existential_witness(&zero_divisor, &LogicLimits::default()).unwrap(),
            Some(1.into())
        );
        let vacuous = F::exists(
            "x",
            F::divides(-2, LinearTerm::new(2, [("x", 33), ("x", -33)])),
        );
        assert_eq!(
            existential_witness(&vacuous, &LogicLimits::default()).unwrap(),
            Some(0.into())
        );
        let strict = F::exists(
            "x",
            F::And(vec![
                F::lt(&LinearTerm::new(1, [("x", 2)]), &LinearTerm::constant(0)),
                F::le(&LinearTerm::constant(0), &LinearTerm::variable("x")),
            ]),
        );
        assert!(!decide(&strict, &LogicLimits::default()).unwrap());
        assert!(decide(&F::forall("x", F::And(vec![])), &LogicLimits::default()).unwrap());
        assert!(!decide(&F::exists("x", F::Or(vec![])), &LogicLimits::default()).unwrap());
    }

    #[test]
    fn bounded_generated_matrices_match_exhaustive_integer_semantics() {
        let x = LinearTerm::variable("x");
        for n in 0..36 {
            let a = n % 6 - 3;
            let b = n / 6 - 2;
            let p = LinearTerm::new(a + b, [("x", a), ("y", -b)]);
            let q = LinearTerm::new(b - a, [("x", b), ("y", a)]);
            let r = LinearTerm::new(n % 5 - 2, [("x", 2 - a), ("y", b - 2)]);
            let cmp = F::lt(&p, &q);
            let eq = F::eq(&q, &r);
            let div = F::divides(2 + n % 3, r);
            let logical = match n % 4 {
                0 => F::Implies(Box::new(cmp), Box::new(F::Or(vec![eq, div]))),
                1 => F::Not(Box::new(F::Or(vec![cmp, eq, div]))),
                2 => F::Or(vec![eq, F::And(vec![cmp, div])]),
                _ => F::And(vec![cmp, F::Not(Box::new(F::And(vec![eq, div])))]),
            };
            let body = F::And(vec![
                F::le(&LinearTerm::constant(-5), &x),
                F::le(&x, &LinearTerm::constant(5)),
                logical,
            ]);
            let sentence = F::exists("x", body.clone());
            let projected = eliminate_quantifiers(&sentence, &LogicLimits::default()).unwrap();
            for y in -6..=6 {
                let expected =
                    (-5..=5).any(|x| quantifier_free(&body, &[("x", x.into()), ("y", y.into())]));
                assert_eq!(
                    quantifier_free(&projected, &[("y", y.into())]),
                    expected,
                    "case {n}, y = {y}"
                );
            }
        }
    }

    #[test]
    fn refuses_open_decision_and_distinguishes_limits_from_unsatisfiability() {
        let x = LinearTerm::variable("x");
        let p = F::le(&x, &LinearTerm::variable("y"));
        let open = F::exists("x", p);
        assert!(matches!(
            decide(&open, &LogicLimits::default()),
            Err(LogicError::InvalidInput(_))
        ));
        assert!(matches!(
            existential_witness(&open, &LogicLimits::default()),
            Err(LogicError::InvalidInput(_))
        ));
        assert!(matches!(
            existential_witness(&F::True, &LogicLimits::default()),
            Err(LogicError::InvalidInput(_))
        ));

        let huge = BigInt::one() << 200usize;
        let periodic = F::exists(
            "x",
            F::And(vec![
                F::le(&LinearTerm::constant(0), &x),
                F::divides(huge, LinearTerm::new(0, [("x", 1), ("y", -1)])),
            ]),
        );
        let limited = LogicLimits {
            max_steps: 300,
            ..LogicLimits::default()
        };
        assert!(matches!(
            eliminate_quantifiers(&periodic, &limited),
            Err(LogicError::LimitExceeded("work steps"))
        ));
        let limited = LogicLimits {
            max_nodes: 1,
            ..LogicLimits::default()
        };
        assert!(matches!(
            eliminate_quantifiers(&open, &limited),
            Err(LogicError::LimitExceeded("structure size"))
        ));
        let limited = LogicLimits {
            max_depth: 1,
            ..LogicLimits::default()
        };
        assert!(matches!(
            eliminate_quantifiers(&open, &limited),
            Err(LogicError::LimitExceeded("depth"))
        ));
    }

    fn quantifier_free(formula: &F, assignment: &[(&str, BigInt)]) -> bool {
        let assignment: BTreeMap<_, _> = assignment.iter().map(|(name, n)| (*name, n)).collect();
        fn eval(formula: &F, assignment: &BTreeMap<&str, &BigInt>) -> bool {
            let value = |term: &LinearTerm| {
                term.coefficients()
                    .fold(term.constant_part().clone(), |v, (var, a)| {
                        v + a * assignment[var.name()]
                    })
            };
            match formula {
                F::True => true,
                F::False => false,
                F::Atom(PresburgerAtom::Le(term)) => value(term) <= BigInt::zero(),
                F::Atom(PresburgerAtom::Eq(term)) => value(term).is_zero(),
                F::Atom(PresburgerAtom::Lt(term)) => value(term) < BigInt::zero(),
                F::Atom(PresburgerAtom::Divides(d, term)) => {
                    if d.is_zero() {
                        value(term).is_zero()
                    } else {
                        (value(term) % d).is_zero()
                    }
                }
                F::Not(child) => !eval(child, assignment),
                F::And(children) => children.iter().all(|c| eval(c, assignment)),
                F::Or(children) => children.iter().any(|c| eval(c, assignment)),
                F::Implies(p, q) => !eval(p, assignment) || eval(q, assignment),
                F::Exists(..) | F::ForAll(..) => panic!("expected a quantifier-free formula"),
            }
        }
        eval(formula, &assignment)
    }
}
