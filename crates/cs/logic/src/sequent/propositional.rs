//! Cut-free classical G3c and intuitionistic G4ip proof rules and search.

use super::{InferenceRule, ModalFormula, ProofTree, Sequent, SequentLogic};
use crate::{Budget, LogicError};

/// An indexed propositional inference. Indexes are zero-based in the conclusion.
/// A principal formula is replaced in place; formulas moved to the opposite
/// context are appended. Two-premise rules list premises in rule order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PropositionalRule {
    Identity { antecedent: usize, succedent: usize },
    BottomLeft(usize),
    TopRight(usize),
    TopLeft(usize),
    BottomRight(usize),
    NotLeft(usize),
    NotRight(usize),
    IffLeft(usize),
    IffRight(usize),
    AndLeft(usize),
    AndRight(usize),
    OrLeft(usize),
    OrRight(usize),
    OrRightFirst(usize),
    OrRightSecond(usize),
    ImpLeft(usize),
    ImpRight(usize),
    ImpLeftAtom { principal: usize, atom: usize },
    ImpLeftBottom(usize),
    ImpLeftTop(usize),
    ImpLeftAnd(usize),
    ImpLeftOr(usize),
    ImpLeftImp(usize),
    ImpLeftNot(usize),
    ImpLeftIff(usize),
}

pub(super) fn prove(
    sequent: &Sequent,
    logic: SequentLogic,
    budget: &mut Budget,
    depth: usize,
) -> Result<Option<ProofTree>, LogicError> {
    budget.depth(depth)?;
    let sequent = materialize(sequent, Edit::Keep, Edit::Keep, budget)?;
    search(sequent, logic, budget, depth, &mut 0)
}

pub(super) fn verify_step(
    proof: &ProofTree,
    logic: SequentLogic,
    budget: &mut Budget,
) -> Result<bool, LogicError> {
    let InferenceRule::Propositional(rule) = &proof.rule else {
        return Ok(false);
    };
    let mut supplied = proof.premises.iter();
    let valid = apply_rule(
        &proof.conclusion,
        logic,
        *rule,
        budget,
        |left, right, budget| {
            let Some(premise) = supplied.next() else {
                return Ok(false);
            };
            let source = &proof.conclusion;
            let target = &premise.conclusion;
            Ok(
                left.matches(&source.antecedent, &target.antecedent, budget)?
                    && right.matches(&source.succedent, &target.succedent, budget)?,
            )
        },
    )?;
    Ok(valid && supplied.next().is_none())
}

fn search(
    sequent: Sequent,
    logic: SequentLogic,
    budget: &mut Budget,
    depth: usize,
    nodes: &mut usize,
) -> Result<Option<ProofTree>, LogicError> {
    budget.depth(depth)?;
    budget.tick()?;
    let before = *nodes;
    *nodes += 1;
    budget.nodes(*nodes)?;
    let Some(step) = search_step(&sequent, logic, budget, depth, nodes)? else {
        *nodes = before;
        return Ok(None);
    };
    Ok(Some(ProofTree {
        conclusion: sequent,
        rule: InferenceRule::Propositional(step.rule),
        premises: step.premises,
    }))
}

struct Step {
    rule: PropositionalRule,
    premises: Vec<ProofTree>,
}

fn search_step(
    sequent: &Sequent,
    logic: SequentLogic,
    budget: &mut Budget,
    depth: usize,
    nodes: &mut usize,
) -> Result<Option<Step>, LogicError> {
    use ModalFormula as F;
    use PropositionalRule as R;

    if let Some(rule) = axiom(sequent, budget)? {
        return Ok(Some(Step {
            rule,
            premises: Vec::new(),
        }));
    }

    let classical = logic == SequentLogic::Classical;
    let mut attempt = |rule, budget: &mut Budget| {
        let before = *nodes;
        let mut premises = Vec::new();
        let valid = apply_rule(sequent, logic, rule, budget, |left, right, budget| {
            budget.depth(depth + 1)?;
            let premise = materialize(sequent, left, right, budget)?;
            let Some(proof) = search(premise, logic, budget, depth + 1, nodes)? else {
                return Ok(false);
            };
            premises.push(proof);
            Ok(true)
        })?;
        if valid {
            Ok(Some(Step { rule, premises }))
        } else {
            *nodes = before;
            Ok(None)
        }
    };

    // All G3c rules are invertible. G4ip can commit to the rules below;
    // right disjunction and implication-headed →L still require backtracking.
    for (i, formula) in sequent.antecedent.iter().enumerate() {
        budget.tick()?;
        let rule = match formula {
            F::Top => R::TopLeft(i),
            F::Not(_) => R::NotLeft(i),
            F::Iff(..) => R::IffLeft(i),
            F::And(..) => R::AndLeft(i),
            F::Or(..) => R::OrLeft(i),
            F::Imp(..) if classical => R::ImpLeft(i),
            F::Imp(a, _) => match a.as_ref() {
                F::Atom(name) => {
                    let Some(atom) = find_atom(&sequent.antecedent, name, budget)? else {
                        continue;
                    };
                    R::ImpLeftAtom { principal: i, atom }
                }
                F::Bot => R::ImpLeftBottom(i),
                F::Top => R::ImpLeftTop(i),
                F::And(..) => R::ImpLeftAnd(i),
                F::Or(..) => R::ImpLeftOr(i),
                F::Not(_) => R::ImpLeftNot(i),
                F::Iff(..) => R::ImpLeftIff(i),
                F::Imp(..) | F::Box(_) | F::Diamond(_) => continue,
            },
            F::Atom(_) | F::Bot | F::Box(_) | F::Diamond(_) => continue,
        };
        return attempt(rule, budget);
    }
    for (i, formula) in sequent.succedent.iter().enumerate() {
        budget.tick()?;
        let rule = match formula {
            F::Bot if classical => R::BottomRight(i),
            F::Not(_) => R::NotRight(i),
            F::Iff(..) => R::IffRight(i),
            F::And(..) => R::AndRight(i),
            F::Or(..) if classical => R::OrRight(i),
            F::Imp(..) => R::ImpRight(i),
            _ => continue,
        };
        return attempt(rule, budget);
    }

    if !classical {
        if matches!(sequent.succedent.first(), Some(F::Or(..))) {
            for rule in [R::OrRightFirst(0), R::OrRightSecond(0)] {
                if let Some(step) = attempt(rule, budget)? {
                    return Ok(Some(step));
                }
            }
        }
        for (i, formula) in sequent.antecedent.iter().enumerate() {
            budget.tick()?;
            if let F::Imp(a, _) = formula
                && matches!(a.as_ref(), F::Imp(..))
                && let Some(step) = attempt(R::ImpLeftImp(i), budget)?
            {
                return Ok(Some(step));
            }
        }
    }
    Ok(None)
}

fn axiom(sequent: &Sequent, budget: &mut Budget) -> Result<Option<PropositionalRule>, LogicError> {
    for (i, formula) in sequent.antecedent.iter().enumerate() {
        budget.tick()?;
        if matches!(formula, ModalFormula::Bot) {
            return Ok(Some(PropositionalRule::BottomLeft(i)));
        }
    }
    for (i, formula) in sequent.succedent.iter().enumerate() {
        budget.tick()?;
        match formula {
            ModalFormula::Top => return Ok(Some(PropositionalRule::TopRight(i))),
            ModalFormula::Atom(name) => {
                if let Some(antecedent) = find_atom(&sequent.antecedent, name, budget)? {
                    return Ok(Some(PropositionalRule::Identity {
                        antecedent,
                        succedent: i,
                    }));
                }
            }
            _ => {}
        }
    }
    Ok(None)
}

fn find_atom(
    formulas: &[ModalFormula],
    name: &str,
    budget: &mut Budget,
) -> Result<Option<usize>, LogicError> {
    for (i, candidate) in formulas.iter().enumerate() {
        if same_atom(Some(candidate), name, budget)? {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

fn same_atom(
    formula: Option<&ModalFormula>,
    name: &str,
    budget: &mut Budget,
) -> Result<bool, LogicError> {
    budget.tick()?;
    if let Some(ModalFormula::Atom(other)) = formula
        && other.len() == name.len()
    {
        budget.charge(name.len())?;
        return Ok(other == name);
    }
    Ok(false)
}

fn apply_rule(
    sequent: &Sequent,
    logic: SequentLogic,
    rule: PropositionalRule,
    budget: &mut Budget,
    mut premise: impl FnMut(Edit<'_>, Edit<'_>, &mut Budget) -> Result<bool, LogicError>,
) -> Result<bool, LogicError> {
    use Edit::{Append, Keep, Replace, Set};
    use ModalFormula as F;
    use PropositionalRule as R;
    use Term::{And, Imp};

    budget.tick()?;
    let classical = logic == SequentLogic::Classical;
    let (left, right) = (&sequent.antecedent, &sequent.succedent);
    let b = Term::Borrowed;
    match rule {
        R::Identity {
            antecedent,
            succedent,
        } => {
            let Some(F::Atom(name)) = right.get(succedent) else {
                return Ok(false);
            };
            same_atom(left.get(antecedent), name, budget)
        }
        R::BottomLeft(i) => Ok(matches!(left.get(i), Some(F::Bot))),
        R::TopRight(i) => Ok(matches!(right.get(i), Some(F::Top))),
        R::TopLeft(i) if matches!(left.get(i), Some(F::Top)) => {
            premise(Replace(i, &[]), Keep, budget)
        }
        R::BottomRight(i) if classical && matches!(right.get(i), Some(F::Bot)) => {
            premise(Keep, Replace(i, &[]), budget)
        }
        R::NotLeft(i) => match left.get(i) {
            Some(F::Not(a)) => premise(Replace(i, &[Imp(&b(a), &b(&F::Bot))]), Keep, budget),
            _ => Ok(false),
        },
        R::NotRight(i) => match right.get(i) {
            Some(F::Not(a)) => premise(Keep, Replace(i, &[Imp(&b(a), &b(&F::Bot))]), budget),
            _ => Ok(false),
        },
        R::IffLeft(i) => match left.get(i) {
            Some(F::Iff(a, c)) => premise(
                Replace(i, &[And(&Imp(&b(a), &b(c)), &Imp(&b(c), &b(a)))]),
                Keep,
                budget,
            ),
            _ => Ok(false),
        },
        R::IffRight(i) => match right.get(i) {
            Some(F::Iff(a, c)) => premise(
                Keep,
                Replace(i, &[And(&Imp(&b(a), &b(c)), &Imp(&b(c), &b(a)))]),
                budget,
            ),
            _ => Ok(false),
        },
        R::AndLeft(i) => match left.get(i) {
            Some(F::And(a, c)) => premise(Replace(i, &[b(a), b(c)]), Keep, budget),
            _ => Ok(false),
        },
        R::AndRight(i) => match right.get(i) {
            Some(F::And(a, c)) => Ok(premise(Keep, Replace(i, &[b(a)]), budget)?
                && premise(Keep, Replace(i, &[b(c)]), budget)?),
            _ => Ok(false),
        },
        R::OrLeft(i) => match left.get(i) {
            Some(F::Or(a, c)) => Ok(premise(Replace(i, &[b(a)]), Keep, budget)?
                && premise(Replace(i, &[b(c)]), Keep, budget)?),
            _ => Ok(false),
        },
        R::OrRight(i) if classical => match right.get(i) {
            Some(F::Or(a, c)) => premise(Keep, Replace(i, &[b(a), b(c)]), budget),
            _ => Ok(false),
        },
        R::OrRightFirst(i) | R::OrRightSecond(i) if !classical => match right.get(i) {
            Some(F::Or(a, c)) => {
                let chosen = if matches!(rule, R::OrRightFirst(_)) {
                    a
                } else {
                    c
                };
                premise(Keep, Replace(i, &[b(chosen)]), budget)
            }
            _ => Ok(false),
        },
        R::ImpLeft(i) if classical => match left.get(i) {
            Some(F::Imp(a, c)) => Ok(premise(Replace(i, &[]), Append(&[b(a)]), budget)?
                && premise(Replace(i, &[b(c)]), Keep, budget)?),
            _ => Ok(false),
        },
        R::ImpRight(i) => match right.get(i) {
            Some(F::Imp(a, c)) => premise(Append(&[b(a)]), Replace(i, &[b(c)]), budget),
            _ => Ok(false),
        },
        R::ImpLeftAtom { principal, atom } if !classical => match left.get(principal) {
            Some(F::Imp(a, c)) => match a.as_ref() {
                F::Atom(name) if same_atom(left.get(atom), name, budget)? => {
                    premise(Replace(principal, &[b(c)]), Keep, budget)
                }
                _ => Ok(false),
            },
            _ => Ok(false),
        },
        // The compound →L cases replace the principal with formulas smaller
        // in Dyckhoff’s multiset ordering, assigning each defined connective
        // one more than the weight of its expansion.
        R::ImpLeftBottom(i)
        | R::ImpLeftTop(i)
        | R::ImpLeftAnd(i)
        | R::ImpLeftOr(i)
        | R::ImpLeftImp(i)
        | R::ImpLeftNot(i)
        | R::ImpLeftIff(i)
            if !classical =>
        {
            let Some(F::Imp(hypothesis, c)) = left.get(i) else {
                return Ok(false);
            };
            match (rule, hypothesis.as_ref()) {
                (R::ImpLeftBottom(_), F::Bot) => premise(Replace(i, &[]), Keep, budget),
                (R::ImpLeftTop(_), F::Top) => premise(Replace(i, &[b(c)]), Keep, budget),
                (R::ImpLeftAnd(_), F::And(a, d)) => {
                    premise(Replace(i, &[Imp(&b(a), &Imp(&b(d), &b(c)))]), Keep, budget)
                }
                (R::ImpLeftOr(_), F::Or(a, d)) => premise(
                    Replace(i, &[Imp(&b(a), &b(c)), Imp(&b(d), &b(c))]),
                    Keep,
                    budget,
                ),
                (R::ImpLeftImp(_), F::Imp(_, d)) => {
                    Ok(premise(
                        Replace(i, &[Imp(&b(d), &b(c))]),
                        Set(&[b(hypothesis)]),
                        budget,
                    )? && premise(Replace(i, &[b(c)]), Keep, budget)?)
                }
                (R::ImpLeftNot(_), F::Not(a)) => premise(
                    Replace(i, &[Imp(&Imp(&b(a), &b(&F::Bot)), &b(c))]),
                    Keep,
                    budget,
                ),
                (R::ImpLeftIff(_), F::Iff(a, d)) => {
                    let iff = And(&Imp(&b(a), &b(d)), &Imp(&b(d), &b(a)));
                    premise(Replace(i, &[Imp(&iff, &b(c))]), Keep, budget)
                }
                _ => Ok(false),
            }
        }
        _ => Ok(false),
    }
}

enum Edit<'a> {
    Keep,
    Replace(usize, &'a [Term<'a>]),
    Append(&'a [Term<'a>]),
    Set(&'a [Term<'a>]),
}

#[derive(Clone, Copy)]
enum Term<'a> {
    Borrowed(&'a ModalFormula),
    And(&'a Self, &'a Self),
    Imp(&'a Self, &'a Self),
}

fn materialize(
    sequent: &Sequent,
    left: Edit<'_>,
    right: Edit<'_>,
    budget: &mut Budget,
) -> Result<Sequent, LogicError> {
    let mut nodes = 0;
    let mut build = |source, edit: Edit<'_>| {
        let (len, terms) = edit.terms(source);
        budget.nodes(nodes + len)?;
        budget.charge(len)?;
        let mut result = Vec::with_capacity(len);
        for term in terms {
            term.measure(budget, &mut nodes, 1)?;
            result.push(term.to_formula());
        }
        Ok::<_, LogicError>(result)
    };
    Ok(Sequent {
        antecedent: build(&sequent.antecedent[..], left)?,
        succedent: build(&sequent.succedent[..], right)?,
    })
}

impl<'a> Edit<'a> {
    fn terms(self, source: &'a [ModalFormula]) -> (usize, impl Iterator<Item = Term<'a>>) {
        let (prefix, insert, suffix): (&[ModalFormula], &[Term<'_>], &[ModalFormula]) = match self {
            Self::Keep => (source, &[], &[]),
            Self::Replace(i, terms) => (&source[..i], terms, &source[i + 1..]),
            Self::Append(terms) => (source, terms, &[]),
            Self::Set(terms) => (&[], terms, &[]),
        };
        (
            prefix.len() + insert.len() + suffix.len(),
            prefix
                .iter()
                .map(Term::Borrowed)
                .chain(insert.iter().copied())
                .chain(suffix.iter().map(Term::Borrowed)),
        )
    }

    fn matches(
        self,
        source: &'a [ModalFormula],
        target: &[ModalFormula],
        budget: &mut Budget,
    ) -> Result<bool, LogicError> {
        let (len, terms) = self.terms(source);
        if len != target.len() {
            return Ok(false);
        }
        // Proof traversal has already charged for and bounded the depth and
        // size of the child. These comparisons are linear in that child.
        for (term, actual) in terms.zip(target) {
            budget.tick()?;
            if !term.matches(actual) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

impl Term<'_> {
    fn matches(self, actual: &ModalFormula) -> bool {
        match (self, actual) {
            (Self::Borrowed(expected), actual) => expected == actual,
            (Self::And(a, b), ModalFormula::And(c, d))
            | (Self::Imp(a, b), ModalFormula::Imp(c, d)) => a.matches(c) && b.matches(d),
            _ => false,
        }
    }

    fn measure(
        self,
        budget: &mut Budget,
        nodes: &mut usize,
        depth: usize,
    ) -> Result<(), LogicError> {
        use ModalFormula as F;

        budget.depth(depth)?;
        budget.tick()?;
        *nodes += 1;
        budget.nodes(*nodes)?;
        match self {
            Self::Borrowed(F::Atom(name)) => budget.charge(name.len()),
            Self::Borrowed(F::Top | F::Bot) => Ok(()),
            Self::Borrowed(F::Not(a) | F::Box(a) | F::Diamond(a)) => {
                Self::Borrowed(a).measure(budget, nodes, depth + 1)
            }
            Self::Borrowed(F::And(a, b) | F::Or(a, b) | F::Imp(a, b) | F::Iff(a, b)) => {
                Self::Borrowed(a).measure(budget, nodes, depth + 1)?;
                Self::Borrowed(b).measure(budget, nodes, depth + 1)
            }
            Self::And(a, b) | Self::Imp(a, b) => {
                a.measure(budget, nodes, depth + 1)?;
                b.measure(budget, nodes, depth + 1)
            }
        }
    }

    fn to_formula(self) -> ModalFormula {
        match self {
            Self::Borrowed(f) => f.clone(),
            Self::And(a, b) => {
                ModalFormula::And(Box::new(a.to_formula()), Box::new(b.to_formula()))
            }
            Self::Imp(a, b) => {
                ModalFormula::Imp(Box::new(a.to_formula()), Box::new(b.to_formula()))
            }
        }
    }
}
