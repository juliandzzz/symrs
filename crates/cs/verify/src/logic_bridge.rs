//! Exact integer verification and propositional interpolation of SMT formulas.

use std::collections::HashMap;

use num_bigint::BigInt;
use symrs::{Polynomial, Symbol};
use symrs_logic::{LogicError, LogicLimits, qe};
use thiserror::Error;

use crate::polynomial::Work;
use crate::smt::{RelationOp, SmtFormula};
use crate::transition::{ExpansionError, PolynomialLimits, Transition, TransitionError};

use qe::{BoolExpr, LinearTerm, PresburgerAtom, PresburgerFormula};

/// An integer quantifier in an outermost-first prenex prefix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuantifierKind {
    Exists,
    ForAll,
}

#[derive(Debug, Error)]
pub enum LogicBridgeError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("nonlinear polynomial in an integer comparison or transition update")]
    NonlinearPolynomial,
    #[error("noninteger coefficient in an integer comparison or transition update")]
    NonintegerCoefficient,
    #[error("proposition {0:?} is not an integer comparison")]
    PropositionInIntegerFormula(String),
    #[error(transparent)]
    Transition(#[from] TransitionError),
    #[error(transparent)]
    Expansion(#[from] ExpansionError),
    #[error(transparent)]
    Logic(#[from] LogicError),
}

/// Exact truth values of the initiation and consecution obligations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PresburgerInductiveReport {
    pub initiation: bool,
    pub consecution: bool,
}

impl PresburgerInductiveReport {
    /// Whether both obligations hold over the integers.
    pub fn is_inductive(&self) -> bool {
        self.initiation && self.consecution
    }
}

/// Decide a closed integer sentence. The first prefix entry is the outermost binder.
///
/// # Errors
/// Rejects free variables, non-affine or nonintegral comparisons, independent
/// Boolean propositions, and exhausted resource limits.
pub fn decide_presburger_formula(
    formula: &SmtFormula,
    quantified: &[(QuantifierKind, Symbol)],
    limits: &LogicLimits,
) -> Result<bool, LogicBridgeError> {
    Ok(qe::decide_presburger(
        &translate_sentence(formula, quantified, limits)?,
        limits,
    )?)
}

/// Eliminate an outermost-first prefix, preserving truth for every assignment
/// of the remaining integer variables. The result can contain divisibility atoms.
///
/// # Errors
/// Rejects comparisons outside integer-affine arithmetic, Boolean propositions,
/// and exhausted resource limits.
pub fn eliminate_presburger_quantifiers(
    formula: &SmtFormula,
    quantified: &[(QuantifierKind, Symbol)],
    limits: &LogicLimits,
) -> Result<PresburgerFormula, LogicBridgeError> {
    Ok(qe::eliminate_presburger(
        &translate_sentence(formula, quantified, limits)?,
        limits,
    )?)
}

/// Check `init(x) => invariant(x)` and `invariant(x) => invariant(T(x))`
/// universally over integer states. Updates are simultaneous; omitted
/// coordinates are unchanged.
///
/// # Errors
/// Rejects undeclared coordinates, independent Boolean propositions, non-affine
/// or nonintegral comparisons or updates, and exhausted resource limits.
pub fn check_integer_transition_inductive(
    transition: &Transition,
    init: &SmtFormula,
    invariant: &SmtFormula,
    limits: &LogicLimits,
) -> Result<PresburgerInductiveReport, LogicBridgeError> {
    symrs_core::check_cancelled()?;
    let mut work = Work::new(PolynomialLimits::new(
        limits.max_nodes,
        limits.max_steps,
        u64::MAX,
        (limits.max_steps as u64).saturating_mul(64),
    ));
    if !transition.is_affine(&mut work)? {
        return Err(LogicBridgeError::NonlinearPolynomial);
    }
    if !transition.has_integral_updates() {
        return Err(LogicBridgeError::NonintegerCoefficient);
    }
    let mut lower = |polynomial: &Polynomial| {
        transition.validate_ring(polynomial.variables())?;
        integer_term(polynomial)
    };
    let init = lower_lia(init, &mut SyntaxBudget::new(limits), 1, &mut lower)?;
    let invariant_before = lower_lia(invariant, &mut SyntaxBudget::new(limits), 1, &mut lower)?;
    let invariant_after = lower_lia(
        invariant,
        &mut SyntaxBudget::new(limits),
        1,
        &mut |polynomial| integer_term(&transition.compose(polynomial, &mut work)?),
    )?;
    SyntaxBudget::new(limits).enter(transition.dimension().saturating_add(1))?;
    let obligation = |a, b| {
        let implication = PresburgerFormula::Implies(Box::new(a), Box::new(b));
        let sentence = transition
            .coordinates()
            .fold(implication, |body, variable| {
                PresburgerFormula::forall(variable.clone(), body)
            });
        qe::decide_presburger(&sentence, limits).map_err(LogicBridgeError::from)
    };
    Ok(PresburgerInductiveReport {
        initiation: obligation(init, invariant_before.clone())?,
        consecution: obligation(invariant_before, invariant_after)?,
    })
}

/// Find `I` with `premise => I` and `I => conclusion`, using only shared atoms.
///
/// Comparisons are opaque propositional atoms, identified by structural
/// polynomial/relation equality. No arithmetic entailment is used.
///
/// # Errors
/// Returns an error if the implication does not hold propositionally or the
/// operation exceeds the resource limits.
pub fn craig_interpolant_formula(
    premise: &SmtFormula,
    conclusion: &SmtFormula,
    limits: &LogicLimits,
) -> Result<SmtFormula, LogicBridgeError> {
    interpolate(premise, conclusion, false, limits)
}

/// Find `I` with `left => I` and `I ∧ right` propositionally unsatisfiable,
/// the interpolation convention for a partitioned BMC refutation.
///
/// # Errors
/// Returns an error if `left ∧ right` is propositionally satisfiable or the
/// operation exceeds the resource limits.
pub fn craig_interpolant_unsat_conjunction(
    left: &SmtFormula,
    right: &SmtFormula,
    limits: &LogicLimits,
) -> Result<SmtFormula, LogicBridgeError> {
    interpolate(left, right, true, limits)
}

/// Check that the supplied interpolant uses only shared atoms and proves both
/// implications. For an unsatisfiable partition, pass the negated right conjunct
/// as `conclusion`.
///
/// # Errors
/// Returns an error if the operation exceeds the resource limits.
pub fn verify_interpolant_formula(
    premise: &SmtFormula,
    conclusion: &SmtFormula,
    interpolant: &SmtFormula,
    limits: &LogicLimits,
) -> Result<bool, LogicBridgeError> {
    let mut atoms = AtomTable::default();
    let premise = atoms.encode(premise, &mut SyntaxBudget::new(limits), 1)?;
    let conclusion = atoms.encode(conclusion, &mut SyntaxBudget::new(limits), 1)?;
    let interpolant = atoms.encode(interpolant, &mut SyntaxBudget::new(limits), 1)?;
    Ok(qe::verify_interpolant(
        &premise,
        &conclusion,
        &interpolant,
        limits,
    )?)
}

fn translate_sentence(
    formula: &SmtFormula,
    quantified: &[(QuantifierKind, Symbol)],
    limits: &LogicLimits,
) -> Result<PresburgerFormula, LogicBridgeError> {
    let depth = quantified.len().saturating_add(1);
    let mut budget = SyntaxBudget::new(limits);
    budget.charge(quantified.len())?;
    let body = lower_lia(formula, &mut budget, depth, &mut integer_term)?;
    Ok(quantified
        .iter()
        .rev()
        .fold(body, |body, (kind, variable)| match kind {
            QuantifierKind::Exists => PresburgerFormula::exists(variable.clone(), body),
            QuantifierKind::ForAll => PresburgerFormula::forall(variable.clone(), body),
        }))
}

fn lower_lia(
    formula: &SmtFormula,
    budget: &mut SyntaxBudget,
    depth: usize,
    lower: &mut impl FnMut(&Polynomial) -> Result<LinearTerm, LogicBridgeError>,
) -> Result<PresburgerFormula, LogicBridgeError> {
    use PresburgerFormula as Lia;
    use SmtFormula as Smt;
    budget.enter(depth)?;
    let body = match formula {
        Smt::True => Lia::True,
        Smt::False => Lia::False,
        Smt::Prop(name) => return Err(LogicBridgeError::PropositionInIntegerFormula(name.clone())),
        Smt::Atom(polynomial, relation) => {
            budget.charge(polynomial.term_count())?;
            integer_comparison(lower(polynomial)?, *relation)
        }
        Smt::Not(value) => Lia::Not(Box::new(lower_lia(value, budget, depth + 1, lower)?)),
        Smt::And(children) | Smt::Or(children) => {
            let converted = children
                .iter()
                .map(|child| lower_lia(child, budget, depth + 1, lower))
                .collect::<Result<_, _>>()?;
            if matches!(formula, Smt::And(_)) {
                Lia::And(converted)
            } else {
                Lia::Or(converted)
            }
        }
        Smt::Implies(a, b) => Lia::Implies(
            Box::new(lower_lia(a, budget, depth + 1, lower)?),
            Box::new(lower_lia(b, budget, depth + 1, lower)?),
        ),
        Smt::Iff(a, b) => {
            budget.charge(2)?;
            let mut implication = |a, b| {
                Ok::<_, LogicBridgeError>(Lia::Implies(
                    Box::new(lower_lia(a, budget, depth + 2, lower)?),
                    Box::new(lower_lia(b, budget, depth + 2, lower)?),
                ))
            };
            Lia::And(vec![
                implication(a.as_ref(), b.as_ref())?,
                implication(b.as_ref(), a.as_ref())?,
            ])
        }
    };
    Ok(body)
}

fn integer_comparison(term: LinearTerm, relation: RelationOp) -> PresburgerFormula {
    use PresburgerFormula as Lia;
    match relation {
        RelationOp::Eq => Lia::Atom(PresburgerAtom::Eq(term)),
        RelationOp::Ne => Lia::Not(Box::new(Lia::Atom(PresburgerAtom::Eq(term)))),
        RelationOp::Lt => Lia::Atom(PresburgerAtom::Lt(term)),
        RelationOp::Le => Lia::Atom(PresburgerAtom::Le(term)),
        RelationOp::Gt => Lia::lt(&LinearTerm::constant(0), &term),
        RelationOp::Ge => Lia::le(&LinearTerm::constant(0), &term),
    }
}

fn integer_term(polynomial: &Polynomial) -> Result<LinearTerm, LogicBridgeError> {
    let mut constant = BigInt::from(0);
    let mut linear = Vec::new();
    for (powers, value) in polynomial.terms() {
        symrs_core::check_cancelled()?;
        if !value.is_integer() {
            return Err(LogicBridgeError::NonintegerCoefficient);
        }
        let mut support = powers.iter().enumerate().filter(|&(_, &power)| power != 0);
        match support.next() {
            None => constant = value.to_integer(),
            Some((index, &1)) if support.next().is_none() => {
                linear.push((polynomial.variables()[index].clone(), value.to_integer()));
            }
            _ => return Err(LogicBridgeError::NonlinearPolynomial),
        }
    }
    Ok(LinearTerm::new(constant, linear))
}

fn interpolate(
    premise: &SmtFormula,
    conclusion: &SmtFormula,
    negate_conclusion: bool,
    limits: &LogicLimits,
) -> Result<SmtFormula, LogicBridgeError> {
    let mut atoms = AtomTable::default();
    let premise = atoms.encode(premise, &mut SyntaxBudget::new(limits), 1)?;
    let mut conclusion = atoms.encode(conclusion, &mut SyntaxBudget::new(limits), 1)?;
    if negate_conclusion {
        conclusion = !conclusion;
    }
    let result = qe::craig_interpolant(&premise, &conclusion, limits)?;
    symrs_core::check_cancelled()?;
    if !qe::verify_interpolant(&premise, &conclusion, &result, limits)? {
        return Err(LogicError::CertificateFailure("Craig interpolant").into());
    }
    Ok(atoms.restore_projection(result))
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum Atom<'a> {
    Proposition(&'a str),
    Comparison(&'a Polynomial, RelationOp),
}

#[derive(Default)]
struct AtomTable<'a> {
    ids: HashMap<Atom<'a>, usize>,
    atoms: Vec<Atom<'a>>,
}

impl<'a> AtomTable<'a> {
    fn encode(
        &mut self,
        formula: &'a SmtFormula,
        budget: &mut SyntaxBudget,
        depth: usize,
    ) -> Result<BoolExpr, LogicBridgeError> {
        use SmtFormula as Smt;
        budget.enter(depth)?;
        Ok(match formula {
            Smt::True => BoolExpr::True,
            Smt::False => BoolExpr::False,
            Smt::Prop(name) => self.literal(Atom::Proposition(name)),
            Smt::Atom(polynomial, relation) => {
                budget.charge(polynomial.term_count())?;
                self.literal(Atom::Comparison(polynomial, *relation))
            }
            Smt::Not(child) => !self.encode(child, budget, depth + 1)?,
            Smt::And(children) | Smt::Or(children) => {
                let encoded = children
                    .iter()
                    .map(|child| self.encode(child, budget, depth + 1))
                    .collect::<Result<_, _>>()?;
                if matches!(formula, Smt::And(_)) {
                    BoolExpr::And(encoded)
                } else {
                    BoolExpr::Or(encoded)
                }
            }
            Smt::Implies(a, b) => {
                self.encode(a, budget, depth + 1)?
                    .implies(self.encode(b, budget, depth + 1)?)
            }
            Smt::Iff(a, b) => {
                self.encode(a, budget, depth + 1)?
                    .equivalent(self.encode(b, budget, depth + 1)?)
            }
        })
    }

    fn literal(&mut self, atom: Atom<'a>) -> BoolExpr {
        let id = self.ids.entry(atom).or_insert_with(|| {
            self.atoms.push(atom);
            self.atoms.len() - 1
        });
        BoolExpr::var(id.to_string())
    }

    fn restore_projection(&self, formula: BoolExpr) -> SmtFormula {
        match formula {
            BoolExpr::True => SmtFormula::True,
            BoolExpr::False => SmtFormula::False,
            BoolExpr::Var(id) => match self.atoms[id.parse::<usize>().expect("verified atom ID")] {
                Atom::Proposition(name) => SmtFormula::Prop(name.to_owned()),
                Atom::Comparison(polynomial, relation) => {
                    SmtFormula::Atom(polynomial.clone(), relation)
                }
            },
            BoolExpr::Not(child) => !self.restore_projection(*child),
            BoolExpr::And(children) => SmtFormula::And(
                children
                    .into_iter()
                    .map(|c| self.restore_projection(c))
                    .collect(),
            ),
            BoolExpr::Or(children) => SmtFormula::Or(
                children
                    .into_iter()
                    .map(|c| self.restore_projection(c))
                    .collect(),
            ),
            _ => {
                unreachable!("Shannon projection uses only variables, constants, not, and, and or")
            }
        }
    }
}

struct SyntaxBudget {
    nodes_left: usize,
    steps_left: usize,
    max_depth: usize,
}

impl SyntaxBudget {
    fn new(limits: &LogicLimits) -> Self {
        Self {
            nodes_left: limits.max_nodes,
            steps_left: limits.max_steps,
            max_depth: limits.max_depth,
        }
    }

    fn enter(&mut self, depth: usize) -> Result<(), LogicBridgeError> {
        if depth > self.max_depth {
            return Err(LogicError::LimitExceeded("bridge formula depth").into());
        }
        self.charge(1)
    }

    fn charge(&mut self, amount: usize) -> Result<(), LogicBridgeError> {
        symrs_core::check_cancelled()?;
        self.nodes_left = self
            .nodes_left
            .checked_sub(amount)
            .ok_or(LogicError::LimitExceeded("bridge formula size"))?;
        self.steps_left = self
            .steps_left
            .checked_sub(amount)
            .ok_or(LogicError::LimitExceeded("bridge work steps"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{n, p, pow, v};
    use symrs::Expr;

    #[test]
    fn integer_comparisons_and_connectives_keep_strictness_and_sign() {
        let x = p(v("x"));
        let bound = p(n(-1));
        let comparisons = [
            (SmtFormula::lt(&x, &bound), false),
            (SmtFormula::le(&x, &bound), true),
            (SmtFormula::gt(&x, &bound), false),
            (SmtFormula::ge(&x, &bound), true),
            (SmtFormula::eq(&x, &bound), true),
            (SmtFormula::ne(&x, &bound), false),
        ];
        let all = comparisons.map(|(comparison, expected)| {
            SmtFormula::Iff(
                Box::new(comparison),
                Box::new(if expected {
                    SmtFormula::True
                } else {
                    SmtFormula::False
                }),
            )
        });
        let sentence = SmtFormula::eq(&x, &bound).implies(SmtFormula::and_all(all));
        assert!(
            decide_presburger_formula(
                &sentence,
                &[(QuantifierKind::ForAll, Symbol::new("x"))],
                &LogicLimits::default(),
            )
            .unwrap()
        );
    }

    #[test]
    fn lia_rejects_non_affine_nonintegral_and_free_inputs() {
        let x = Symbol::new("x");
        let prefix = [(QuantifierKind::Exists, x)];
        let limits = LogicLimits::default();
        let zero = p(n(0));
        let nonlinear = SmtFormula::gt(&p(pow(v("x"), 2)), &zero);
        let rational = SmtFormula::gt(
            &p(Expr::mul([Expr::rational(1, 2).unwrap(), v("x")])),
            &zero,
        );
        let open = SmtFormula::gt(&p(v("y")), &zero);
        assert!(matches!(
            decide_presburger_formula(&nonlinear, &prefix, &limits),
            Err(LogicBridgeError::NonlinearPolynomial)
        ));
        assert!(matches!(
            decide_presburger_formula(&rational, &prefix, &limits),
            Err(LogicBridgeError::NonintegerCoefficient)
        ));
        assert!(matches!(
            decide_presburger_formula(&open, &prefix, &limits),
            Err(LogicBridgeError::Logic(LogicError::InvalidInput(_)))
        ));
        assert!(matches!(
            eliminate_presburger_quantifiers(&SmtFormula::Prop("flag".into()), &[], &limits),
            Err(LogicBridgeError::PropositionInIntegerFormula(_))
        ));
    }

    #[test]
    fn iff_lowering_respects_limits_before_expansion() {
        let formula = (0..20).fold(SmtFormula::False, |formula, _| {
            SmtFormula::Iff(Box::new(formula), Box::new(SmtFormula::False))
        });
        let limits = LogicLimits {
            max_nodes: 256,
            ..LogicLimits::default()
        };
        assert!(matches!(
            decide_presburger_formula(&formula, &[], &limits),
            Err(LogicBridgeError::Logic(LogicError::LimitExceeded(_)))
        ));
    }

    #[test]
    fn interpolation_keeps_opaque_atoms_distinct_from_proposition_names() {
        let limits = LogicLimits::default();
        let prop = SmtFormula::Prop("0".into());
        let comparison = SmtFormula::eq(&p(v("x")), &p(n(0)));
        let premise = prop.clone() & comparison.clone();
        let result = craig_interpolant_formula(&premise, &comparison, &limits).unwrap();
        assert_eq!(result, comparison);
        assert!(verify_interpolant_formula(&premise, &comparison, &result, &limits).unwrap());
        assert!(!verify_interpolant_formula(&premise, &comparison, &prop, &limits).unwrap());
        let arithmetic_only = SmtFormula::ge(&p(v("x")), &p(n(0)));
        assert!(matches!(
            craig_interpolant_formula(&comparison, &arithmetic_only, &limits),
            Err(LogicBridgeError::Logic(LogicError::InvalidInput(_)))
        ));
    }
}
