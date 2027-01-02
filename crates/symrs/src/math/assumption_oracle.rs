//! Optional real-algebraic decisions above both the reasoning and solver layers.

use std::cmp::Ordering;

use symrs_core::check_cancelled;

use super::real_geometry::{
    calc::{self, CalcLimits},
    formula::{RealFormula, RelationOp},
};
use super::{AssumptionOracle, Assumptions, LocalFacts, Predicate};
use crate::math::PredicateDecision;
use crate::{Expr, Polynomial};

/// Exact semialgebraic fallback. Integer facts are relaxed to reals: only an
/// impossible polarity is a proof; a real witness never proves integrality.
#[derive(Clone, Copy, Debug, Default)]
pub struct RealGeometryOracle;

/// A three-tier scope for decisions, branch refinement and Piecewise evaluation.
#[must_use]
pub fn assumptions_with_real_geometry() -> Assumptions {
    Assumptions::new().with_oracle(RealGeometryOracle)
}

impl AssumptionOracle for RealGeometryOracle {
    fn decide(&self, facts: &LocalFacts, query: &Predicate) -> PredicateDecision {
        solve(facts, query).unwrap_or(PredicateDecision::Unknown)
    }
}

fn solve(ctx: &LocalFacts, query: &Predicate) -> Option<PredicateDecision> {
    check_cancelled().ok()?;
    let goal = Atom::from_predicate(query, true)?;
    if !goal.is_over_reals(ctx) {
        return None;
    }
    let facts = goal.real_premises(ctx)?;
    let premise = RealFormula::and_all(facts.into_iter().map(Atom::formula));
    let target = goal.formula();
    let yes = has_real_point(premise.clone() & target.clone())?;
    let no = has_real_point(premise & !target)?;
    Some(classify(yes, no))
}

fn classify(yes: bool, no: bool) -> PredicateDecision {
    match (yes, no) {
        (true, false) => PredicateDecision::True,
        (false, true) => PredicateDecision::False,
        _ => PredicateDecision::Unknown,
    }
}

fn has_real_point(formula: RealFormula) -> Option<bool> {
    check_cancelled().ok()?;
    let model = calc::solve(&formula, CalcLimits::unbounded()).ok()?;
    Some(model.is_some())
}

struct Atom {
    poly: Polynomial,
    op: RelationOp,
}

impl Atom {
    fn from_predicate(predicate: &Predicate, truth: bool) -> Option<Self> {
        use Ordering::{Equal, Greater, Less};
        use RelationOp::{Eq, Ge, Gt, Le, Lt, Ne};

        let (difference, op) = if let Predicate::PositiveInteger(x) = predicate {
            (x.clone(), truth.then_some(Gt)?)
        } else {
            let (difference, accepted) = predicate.comparison()?;
            let op = match (accepted, truth) {
                ([Equal], true) | ([Less, Greater], false) => Eq,
                ([Equal], false) | ([Less, Greater], true) => Ne,
                ([Less], true) | ([Greater, Equal], false) => Lt,
                ([Greater], true) | ([Less, Equal], false) => Gt,
                ([Less, Equal], true) | ([Greater], false) => Le,
                ([Greater, Equal], true) | ([Less], false) => Ge,
                _ => return None,
            };
            (difference, op)
        };
        Some(Self {
            poly: Polynomial::from_expr(&difference).ok()?,
            op,
        })
    }

    fn real_premises(&self, ctx: &LocalFacts) -> Option<Vec<Self>> {
        let mut facts = Vec::new();
        for (predicate, truth) in ctx.connected(self.poly.variables())? {
            check_cancelled().ok()?;
            if let Some(atom) = Self::from_predicate(predicate, truth)
                && atom.is_over_reals(ctx)
            {
                facts.push(atom);
            }
        }
        if self.is_affine() && facts.iter().all(Self::is_affine) {
            return None;
        }
        Some(facts)
    }

    fn is_affine(&self) -> bool {
        self.poly.terms().all(|(powers, _)| {
            let mut active = powers.iter().copied().filter(|&degree| degree != 0);
            matches!(active.next(), None | Some(1)) && active.next().is_none()
        })
    }

    fn is_over_reals(&self, ctx: &LocalFacts) -> bool {
        self.poly.variables().iter().all(|symbol| {
            ctx.decide_local(&Predicate::Real(Expr::symbol(symbol.name())))
                == PredicateDecision::True
        })
    }

    fn formula(self) -> RealFormula {
        RealFormula::atom(self.poly, self.op)
    }
}

#[cfg(test)]
mod reasoning_tests {
    use super::*;
    use Predicate::{Greater, LessOrEqual, Real};
    use PredicateDecision::{False, True, Unknown};
    use std::time::Duration;
    fn given(facts: impl IntoIterator<Item = Predicate>) -> Assumptions {
        let mut ctx = assumptions_with_real_geometry();
        for fact in facts {
            ctx.assume(fact, true).unwrap();
        }
        ctx
    }
    #[test]
    fn polynomial_consequences_need_a_proof_for_every_real_assignment() {
        let x = Expr::symbol("x");
        let square = &x * &x;
        let query = Greater(square.clone(), x.clone());
        let mut ctx = given([Greater(x.clone(), Expr::integer(0))]);
        assert_eq!(ctx.decide(&query), Unknown);
        ctx.assume(Greater(x.clone(), Expr::integer(1)), true)
            .unwrap();
        assert_eq!(ctx.decide(&query), True);
        assert_eq!(ctx.decide(&LessOrEqual(square, x)), False);
    }

    #[test]
    fn a_disk_bound_requires_real_coordinates_and_sufficient_separation() {
        let [a, b] = ["a", "b"].map(Expr::symbol);
        let outside = Greater(&a * &a + &b * &b, Expr::integer(1));
        let mut ctx = given([
            Greater(a.clone(), Expr::integer(0)),
            Predicate::Finite(b.clone()),
        ]);
        assert_eq!(ctx.decide(&outside), Unknown);
        ctx.assume(Real(b), true).unwrap();
        assert_eq!(ctx.decide(&outside), Unknown);
        ctx.assume(Greater(a, Expr::integer(1)), true).unwrap();
        assert_eq!(ctx.decide(&outside), True);
    }

    #[test]
    fn a_nonlinear_premise_can_exclude_an_affine_root() {
        let [a, b] = ["a", "b"].map(Expr::symbol);
        let ctx = given([
            Real(a.clone()),
            Real(b.clone()),
            Greater(&a * &a + &b * &b, Expr::integer(1)),
            LessOrEqual(&a * &a, Expr::integer(1)),
        ]);
        assert_eq!(
            ctx.decide(&Predicate::equal(b.clone(), Expr::integer(0))),
            False
        );
        assert_eq!(ctx.decide(&Predicate::positive(b)), Unknown);
    }

    #[test]
    fn cancelled_arithmetic_abstains_instead_of_claiming_a_proof() {
        let x = Expr::symbol("x");
        let ctx = given([Greater(x.clone(), Expr::integer(1))]);
        let query = Greater(&x * &x, x);
        let answer = symrs_core::with_timeout(Duration::ZERO, || ctx.decide(&query));
        assert_eq!(answer, Unknown);
        assert_eq!(ctx.decide(&query), True);
    }

    #[test]
    fn geometry_remains_available_inside_refined_piecewise_scopes() {
        let x = Expr::symbol("x");
        let gap = &x * &x - &x;
        let scope = given([Greater(x.clone(), Expr::integer(1))]);
        let pw = crate::Piecewise::new(
            [(Expr::integer(0), Predicate::NonPositive(gap.clone()))],
            Some(crate::abs(&gap)),
        )
        .unwrap();
        let refined = pw.refine(&scope);
        assert!(refined.branches().is_empty());
        assert_eq!(refined.default(), Some(&gap));
    }

    #[test]
    fn a_three_variable_ball_stays_inside_its_doubled_radius() {
        let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
        let radius = &x * &x + &y * &y + &z * &z;
        let ctx = given([
            Real(x),
            Real(y),
            Real(z),
            Predicate::Less(radius.clone(), Expr::integer(1)),
        ]);
        assert_eq!(ctx.decide(&Predicate::Less(radius, Expr::integer(2))), True);
    }
}
