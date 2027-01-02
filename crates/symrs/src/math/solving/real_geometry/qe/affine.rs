//! Exact feasibility of affine real-geometry formulas and conjunctions via margin LP.
//!
//! Turns strict affine inequalities into a single scaled unit-margin linear program
//! and tests affine disequalities (`!= 0`) independently via convexity instead of
//! splitting into `2^k` sign chambers.

use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::math::solving::linear_program::{
    LinearProgramError, LinearProgramLimits, LinearProgramOutcome, LinearProgramResource,
    StandardFormLinearProgram,
};
use crate::{Polynomial, check_cancelled};

use super::super::formula::{RealFormula, RelationOp};
use super::super::polynomials::constant_value;
use super::super::projection::monic;

/// Returns `true` when every term of `polynomial` has total degree at most `1`.
#[must_use]
pub fn is_affine(polynomial: &Polynomial) -> bool {
    polynomial.terms().all(|(powers, _)| {
        let mut support = powers.iter().copied().filter(|&p| p != 0);
        matches!(support.next(), None | Some(1)) && support.next().is_none()
    })
}

/// Decides feasibility of a quantifier-free NNF `RealFormula` when every atom is affine.
/// Returns `Ok(None)` if any reached atom is nonlinear (caller should fall back to CAD).
pub fn affine_formula_feasible(
    matrix: &RealFormula,
    limits: LinearProgramLimits,
) -> Result<Option<bool>, LinearProgramError> {
    let mut formula = AffineFormula::default();
    let root = formula.reduce(matrix)?;
    let mut branches = vec![(std::slice::from_ref(&root), BTreeMap::new(), Vec::new())];
    'next: while let Some((alternatives, mut signs, mut choices)) = branches.pop() {
        check_cancelled()?;
        let (first, rest) = alternatives.split_first().expect("nonempty disjunction");
        if !rest.is_empty() {
            branches.push((rest, signs.clone(), choices.clone()));
        }
        let mut pending = vec![*first];
        while let Some(term) = pending.pop() {
            check_cancelled()?;
            match term {
                Term::Constant(true) => (),
                Term::Constant(false) => continue 'next,
                Term::Unsupported => return Ok(None),
                Term::And(id) => pending.extend_from_slice(&formula.groups[id]),
                Term::Or(id) => choices.push(id),
                Term::Sign(plane, mask) => {
                    let allowed = signs.entry(plane).or_insert(0b111);
                    *allowed &= mask;
                    if *allowed == 0 {
                        continue 'next;
                    }
                }
            }
        }

        // All conjuncts outside the remaining choices hold on every descendant.
        let constraints = signs.iter().map(|(&plane, &mask)| {
            let op = RelationOp::from_sign_mask(mask).expect("nontrivial affine sign test");
            (&formula.planes[plane], op)
        });
        if !feasible_off_planes(constraints, limits)? {
            continue;
        }
        let Some(id) = choices.pop() else {
            return Ok(Some(true));
        };
        branches.push((formula.groups[id].as_slice(), signs, choices));
    }
    Ok(Some(false))
}

/// Decides feasibility of a conjunction of signed polynomial constraints when all are affine.
/// Returns `Ok(None)` if any polynomial has degree greater than `1`.
pub fn affine_conjunction_feasible(
    constraints: &[(Polynomial, RelationOp)],
    limits: LinearProgramLimits,
) -> Result<Option<bool>, LinearProgramError> {
    for (polynomial, _) in constraints {
        check_cancelled()?;
        if !is_affine(polynomial) {
            return Ok(None);
        }
    }
    let atoms = constraints.iter().map(|(p, op)| (p, *op));
    Ok(Some(feasible_off_planes(atoms, limits)?))
}

// Intern monic polynomials once. Branches copy only plane indices and sign masks,
// not exact rational coefficients or nested subformulas.
#[derive(Default)]
struct AffineFormula {
    planes: Vec<Polynomial>,
    groups: Vec<Vec<Term>>,
}

#[derive(Clone, Copy)]
enum Term {
    Constant(bool),
    Sign(usize, u8),
    And(usize),
    Or(usize),
    Unsupported,
}

impl AffineFormula {
    fn reduce(&mut self, root: &RealFormula) -> Result<Term, LinearProgramError> {
        enum Step<'a> {
            Visit(&'a RealFormula, Option<bool>),
            Junction(usize, bool),
        }
        let mut indices = HashMap::new();
        let mut pending = vec![Step::Visit(root, None)];
        let mut terms = Vec::new();
        while let Some(step) = pending.pop() {
            check_cancelled()?;
            let term = match step {
                Step::Visit(RealFormula::True, _) => Term::Constant(true),
                Step::Visit(RealFormula::False, _) => Term::Constant(false),
                Step::Visit(RealFormula::Atom(atom), _) => {
                    let polynomial = atom.polynomial();
                    if !is_affine(polynomial) {
                        Term::Unsupported
                    } else if let Some(value) = constant_value(polynomial) {
                        Term::Constant(atom.holds(value.cmp(&BigRational::zero())))
                    } else {
                        let (_, leading) = polynomial
                            .terms()
                            .next_back()
                            .expect("nonconstant polynomial");
                        let mask = atom.relation().sign_mask(leading.is_negative());
                        let next = indices.len();
                        let plane = indices.entry(monic(polynomial)).or_insert(next);
                        Term::Sign(*plane, mask)
                    }
                }
                Step::Visit(
                    formula @ (RealFormula::And(children) | RealFormula::Or(children)),
                    parent,
                ) => {
                    let disjunction = matches!(formula, RealFormula::Or(_));
                    if parent != Some(disjunction) {
                        pending.push(Step::Junction(terms.len(), disjunction));
                    }
                    pending.extend(
                        children
                            .iter()
                            .rev()
                            .map(|child| Step::Visit(child, Some(disjunction))),
                    );
                    continue;
                }
                Step::Visit(
                    RealFormula::Exists(..)
                    | RealFormula::ForAll(..)
                    | RealFormula::Not(_)
                    | RealFormula::Implies(..),
                    _,
                ) => Term::Unsupported,
                Step::Junction(start, disjunction) => {
                    self.junction(terms.split_off(start), disjunction)?
                }
            };
            terms.push(term);
        }
        self.planes.resize_with(indices.len(), Polynomial::zero);
        for (plane, index) in indices {
            check_cancelled()?;
            self.planes[index] = plane;
        }
        Ok(terms.pop().expect("root has a reduced formula"))
    }

    fn junction(
        &mut self,
        mut children: Vec<Term>,
        disjunction: bool,
    ) -> Result<Term, LinearProgramError> {
        let mut terms = Vec::new();
        let mut positions = HashMap::new();
        children.reverse();
        while let Some(child) = children.pop() {
            check_cancelled()?;
            match (disjunction, child) {
                (_, Term::Constant(value)) if value == disjunction => return Ok(child),
                (_, Term::Constant(_)) => (),
                (true, Term::Or(id)) | (false, Term::And(id)) => {
                    children.extend(std::mem::take(&mut self.groups[id]).into_iter().rev());
                }
                (_, Term::Sign(plane, mask)) => {
                    let position = *positions.entry(plane).or_insert_with(|| {
                        terms.push(child);
                        terms.len() - 1
                    });
                    let Term::Sign(_, allowed) = &mut terms[position] else {
                        unreachable!()
                    };
                    if disjunction {
                        *allowed |= mask;
                    } else {
                        *allowed &= mask;
                    }
                    if *allowed == 0 || *allowed == 0b111 {
                        return Ok(Term::Constant(disjunction));
                    }
                }
                _ => terms.push(child),
            }
        }
        Ok(match terms.as_slice() {
            [] => Term::Constant(!disjunction),
            [term] => *term,
            _ => {
                let id = self.groups.len();
                self.groups.push(terms);
                if disjunction {
                    Term::Or(id)
                } else {
                    Term::And(id)
                }
            }
        })
    }
}

// A convex set lies in a finite union of hyperplanes only if one plane
// contains it. Test each exclusion independently instead of 2^n sign chambers.
fn feasible_off_planes<'a>(
    atoms: impl IntoIterator<Item = (&'a Polynomial, RelationOp)>,
    limits: LinearProgramLimits,
) -> Result<bool, LinearProgramError> {
    let mut constraints = Vec::new();
    let mut excluded = Vec::new();
    for (polynomial, relation) in atoms {
        check_cancelled()?;
        if relation == RelationOp::Ne {
            excluded.push(polynomial);
        } else {
            constraints.push((polynomial, relation));
        }
    }
    if constraints.is_empty() && excluded.is_empty() {
        return Ok(true);
    }
    if excluded.is_empty() {
        return feasible_conjunction(&constraints, limits);
    }
    for polynomial in excluded {
        constraints.push((polynomial, RelationOp::Gt));
        if !feasible_conjunction(&constraints, limits)? {
            constraints.last_mut().unwrap().1 = RelationOp::Lt;
            if !feasible_conjunction(&constraints, limits)? {
                return Ok(false);
            }
        }
        constraints.pop();
    }
    Ok(true)
}

fn feasible_conjunction(
    constraints: &[(&Polynomial, RelationOp)],
    limits: LinearProgramLimits,
) -> Result<bool, LinearProgramError> {
    let mut columns = BTreeMap::new();
    for (polynomial, _) in constraints {
        for symbol in polynomial.variables() {
            let next = columns.len();
            columns.entry(symbol).or_insert(next);
        }
    }
    // Set x_j = (u_j - s)/(1+t) with all LP variables nonnegative. One
    // shared shift s suffices for arbitrary real coordinates; scaling by 1+t
    // simultaneously turns all strict inequalities into unit margins.
    let slacks = constraints
        .iter()
        .filter(|(_, op)| *op != RelationOp::Eq)
        .count();
    let width = columns
        .len()
        .checked_add(2)
        .and_then(|n| n.checked_add(slacks))
        .ok_or(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::Variables,
            limit: u64::MAX,
        })?;
    limits.check_dimensions(width, constraints.len())?;
    let shift = columns.len();
    let scale = shift + 1;
    let mut slack = scale + 1;
    let mut matrix = Vec::with_capacity(constraints.len());
    let mut rhs = Vec::with_capacity(constraints.len());
    for (polynomial, relation) in constraints {
        check_cancelled()?;
        let mut row = vec![BigRational::zero(); width];
        for (powers, coefficient) in *polynomial {
            if let Some(position) = powers.iter().position(|&power| power == 1) {
                let column = columns[&polynomial.variables()[position]];
                row[column] = coefficient.clone();
                row[shift] -= coefficient;
            } else {
                row[scale] = coefficient.clone();
            }
        }
        let mut bound = -&row[scale];
        if *relation != RelationOp::Eq {
            row[slack] = if matches!(relation, RelationOp::Lt | RelationOp::Le) {
                BigRational::one()
            } else {
                -BigRational::one()
            };
            if matches!(relation, RelationOp::Lt | RelationOp::Gt) {
                bound -= &row[slack];
            }
            slack += 1;
        }
        matrix.push(row);
        rhs.push(bound);
    }
    let program = StandardFormLinearProgram::new(matrix, rhs, vec![BigRational::zero(); width])?;
    match program.solve_with_limits(limits)? {
        LinearProgramOutcome::Optimal(_) => Ok(true),
        LinearProgramOutcome::Infeasible(_) => Ok(false),
        LinearProgramOutcome::Unbounded(_) => Err(LinearProgramError::InvariantViolation(
            "zero-objective feasibility program reported an unbounded optimum",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use RelationOp::{Eq, Ge, Gt, Le, Lt, Ne};
    use std::cmp::Ordering::{Equal, Greater, Less};

    fn atom(source: &str, op: RelationOp) -> RealFormula {
        let polynomial = Polynomial::from_expr(&crate::parse_expr(source).unwrap()).unwrap();
        RealFormula::atom(polynomial, op)
    }

    #[test]
    fn proportional_sign_choices_need_at_most_one_lp_row() {
        let limits = LinearProgramLimits::unbounded();
        for n in [8, 16, 30] {
            for scaled in [false, true] {
                let choices = RealFormula::and_all((1..=n).map(|i| {
                    if scaled {
                        atom(&format!("2*x{i}"), Lt) | atom(&format!("-5*x{i}"), Lt)
                    } else {
                        atom(&format!("x{i}"), Lt) | atom(&format!("x{i}"), Gt)
                    }
                }));
                // Independent exclusions are checked one at a time, never as a sign chamber.
                assert_eq!(
                    affine_formula_feasible(&choices, limits.with_max_constraints(1)).unwrap(),
                    Some(true)
                );
                let zero = atom("x1", Eq);
                for pinned in [zero.clone() & choices.clone(), choices & zero] {
                    assert_eq!(
                        affine_formula_feasible(&pinned, limits.with_max_constraints(0)).unwrap(),
                        Some(false)
                    );
                }
            }
        }
    }

    #[test]
    fn opposite_scalings_match_all_relations_on_each_sign() {
        let limits = LinearProgramLimits::unbounded().with_max_constraints(1);
        let relations = [Lt, Eq, Gt, Le, Ne, Ge];
        for left in relations {
            for right in relations {
                let p = atom("2*x-4*y+6", left);
                let q = atom("-5*x+10*y-15", right);
                for (sign, op) in [(Less, Lt), (Equal, Eq), (Greater, Gt)] {
                    let chamber = atom("x-2*y+3", op);
                    let a = left.holds(sign);
                    let b = right.holds(sign.reverse());
                    for (formula, expected) in [
                        (p.clone() | q.clone(), a || b),
                        (q.clone() & p.clone(), a && b),
                    ] {
                        let pinned = RealFormula::And(vec![formula, chamber.clone()]);
                        assert_eq!(
                            affine_formula_feasible(&pinned, limits).unwrap(),
                            Some(expected),
                            "{pinned}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_disjunctions_collapse_before_branching() {
        let limits = LinearProgramLimits::unbounded().with_max_constraints(0);
        let pinned = atom("x-1", Ge) & atom("2-2*x", Ge);
        let impossible = atom("y", Lt) & atom("-3*y", Le);
        let mixed = RealFormula::Or(vec![
            atom("x-1", Lt),
            impossible,
            RealFormula::Or(vec![atom("1-x", Lt), atom("2*x-2", Gt)]),
        ]);
        assert_eq!(
            affine_formula_feasible(&(mixed.clone() & pinned.clone()), limits).unwrap(),
            Some(false)
        );
        assert_eq!(
            affine_formula_feasible(&(mixed | pinned), limits).unwrap(),
            Some(true)
        );
        let tautology = atom("y", Gt) | atom("x-1", Ge) | atom("2-2*x", Gt);
        assert_eq!(
            affine_formula_feasible(&tautology, limits).unwrap(),
            Some(true)
        );
    }

    #[test]
    fn infeasible_prefix_prunes_nonproportional_disjunctions() {
        let limits = LinearProgramLimits::unbounded().with_max_constraints(3);
        let quadrant = atom("x", Ge) & atom("y", Ge);
        let choices = RealFormula::and_all(
            (1..=30).map(|i| atom(&format!("{i}*x+y+1"), Le) | atom(&format!("x+{i}*y+2"), Le)),
        );
        // Whichever disjunction is selected, either alternative contradicts the quadrant.
        let empty = quadrant.clone() & choices;
        assert_eq!(
            affine_formula_feasible(&empty, limits).unwrap(),
            Some(false)
        );
        let feasible = quadrant & (atom("x+y+1", Le) | atom("x+y-1", Le));
        assert_eq!(
            affine_formula_feasible(&feasible, limits).unwrap(),
            Some(true)
        );
    }

    #[test]
    fn nonlinear_fallback_is_only_needed_for_reached_terms() {
        let limits = LinearProgramLimits::unbounded();
        let nonlinear = atom("x^2-1", Eq);
        assert_eq!(affine_formula_feasible(&nonlinear, limits).unwrap(), None);
        let witness = atom("x-2", Gt) | nonlinear;
        assert_eq!(
            affine_formula_feasible(&witness, limits).unwrap(),
            Some(true)
        );
    }
}
