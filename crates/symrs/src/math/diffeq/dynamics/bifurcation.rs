//! Exact scalar branching jets and the quadratic Bogdanov–Takens normal form.

use std::collections::HashMap;

use thiserror::Error;

use crate::math::{
    Assumptions, PredicateDecision, SymbolicExprMatrix, SymbolicMatrixError, simplify_full,
};
use crate::{Expr, ExprError, Symbol};

use super::equilibrium::{EquilibriumError, JetPoint, evaluated, nonzero};

/// The requested scalar normal form, expressed in offsets `X`, `M` from the base point.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarBifurcation {
    /// `X′ = c M + a X²`.
    SaddleNode,
    /// `X′ = c M X + a X²`, with the equilibrium branch `X = 0`.
    Transcritical,
    /// `X′ = c M X + a X³`, with the equilibrium branch `X = 0`.
    Pitchfork,
}

/// The leading coefficients before rescaling time, state or unfolding parameter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScalarNormalForm {
    pub kind: ScalarBifurcation,
    /// The unfolding coefficient `c`.
    pub parameter_coefficient: Expr,
    /// The leading state coefficient `a`, including its Taylor factorial.
    pub state_coefficient: Expr,
    /// Whether both coefficients are nonzero under the supplied assumptions.
    pub nondegenerate: PredicateDecision,
}

/// Quadratic coefficients for `X′ = Y`, `Y′ = a X² + b X Y + O(3)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BogdanovTakens {
    pub a: Expr,
    pub b: Expr,
    /// Columns `q₀, q₁` satisfy `A q₀ = 0`, `A q₁ = q₀`; coefficients use this basis.
    pub jordan_basis: SymbolicExprMatrix,
    /// Whether `a b ≠ 0`; this does not certify transversality of a parameter unfolding.
    pub nondegenerate: PredicateDecision,
}

/// The supplied jet does not establish a premise of the requested normal form.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum BifurcationError {
    #[error("normal form requires {condition} to vanish, got {value}")]
    UnverifiedVanishing {
        condition: &'static str,
        value: Expr,
    },
    #[error("could not establish a nontrivial double-zero Jordan block")]
    UnverifiedJordanBlock,
    #[error(transparent)]
    Equilibrium(#[from] EquilibriumError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

/// Computes the leading real scalar branching coefficients from exact partial derivatives.
///
/// The real vector field is assumed sufficiently smooth near the proposed point. For a
/// transcritical or pitchfork form, supply coordinates in which the persistent equilibrium
/// branch is constant: the solver verifies `f(x₀, μ) = 0` symbolically. A pitchfork additionally
/// requires the pure state quadratic derivative to vanish at the base point.
pub fn scalar_normal_form(
    field: &Expr,
    state: (&Symbol, &Expr),
    parameter: (&Symbol, &Expr),
    kind: ScalarBifurcation,
    assumptions: Option<&Assumptions>,
) -> Result<ScalarNormalForm, BifurcationError> {
    let default = Assumptions::new();
    let facts = assumptions.unwrap_or(&default);
    let (x, x0) = state;
    let (mu, mu0) = parameter;
    let jet = JetPoint::new(&[x.clone(), mu.clone()], &[x0.clone(), mu0.clone()], facts)?;
    require_zero(jet.eval(field, &[])?, "f(x₀, μ₀)", facts)?;
    require_zero(jet.eval(field, &[x])?, "fₓ(x₀, μ₀)", facts)?;
    if kind != ScalarBifurcation::SaddleNode {
        let branch = evaluated(field, &HashMap::from([(x.clone(), x0.clone())]), facts)?;
        require_zero(branch, "f(x₀, μ) on the persistent branch", facts)?;
    }
    let second = jet.eval(field, &[x, x])?;
    let (parameter_coefficient, state_coefficient) = match kind {
        ScalarBifurcation::SaddleNode => (jet.eval(field, &[mu])?, scale(second, 2)?),
        ScalarBifurcation::Transcritical => (jet.eval(field, &[mu, x])?, scale(second, 2)?),
        ScalarBifurcation::Pitchfork => {
            require_zero(second, "fₓₓ(x₀, μ₀)", facts)?;
            (
                jet.eval(field, &[mu, x])?,
                scale(jet.eval(field, &[x, x, x])?, 6)?,
            )
        }
    };
    let nondegenerate = both_nonzero(&parameter_coefficient, &state_coefficient, facts);
    Ok(ScalarNormalForm {
        kind,
        parameter_coefficient,
        state_coefficient,
        nondegenerate,
    })
}

/// Computes the planar Bogdanov–Takens coefficients at a double-zero equilibrium.
///
/// For `A = Df`, the generalized vector `q₁` is the second coordinate vector if
/// `det[A q₁, q₁]` is certified nonzero, otherwise the first. In the Jordan coordinates
/// write the quadratic parts as `F₂`, `G₂`; then `a = [X²]G₂` and
/// `b = [XY]G₂ + 2[X²]F₂`. The change of velocity to the first component of the
/// vector field followed by a quadratic position change removes the `Y²` term.
pub fn bogdanov_takens(
    field: &[Expr; 2],
    state: &[Symbol; 2],
    point: &[Expr; 2],
    assumptions: Option<&Assumptions>,
) -> Result<BogdanovTakens, BifurcationError> {
    let default = Assumptions::new();
    let facts = assumptions.unwrap_or(&default);
    let jet = JetPoint::new(state, point, facts)?;
    let matrix = jet.jacobian(field, state)?;
    let [[a, b], [c, d]] = [
        [matrix.entry(0, 0)?, matrix.entry(0, 1)?],
        [matrix.entry(1, 0)?, matrix.entry(1, 1)?],
    ];
    let trace = simplify_full(&Expr::add([a.clone(), d.clone()]), Some(facts));
    let determinant = simplify_full(
        &Expr::add([
            Expr::mul([a.clone(), d.clone()]),
            Expr::mul([Expr::integer(-1), b.clone(), c.clone()]),
        ]),
        Some(facts),
    );
    require_zero(trace, "Jacobian trace", facts)?;
    require_zero(determinant, "Jacobian determinant", facts)?;
    let (q0, q1, volume) = if nonzero(&b, facts) == PredicateDecision::True {
        ([b.clone(), d], [Expr::integer(0), Expr::integer(1)], b)
    } else if nonzero(&c, facts) == PredicateDecision::True {
        (
            [a, c.clone()],
            [Expr::integer(1), Expr::integer(0)],
            negate(c),
        )
    } else {
        return Err(BifurcationError::UnverifiedJordanBlock);
    };
    let reciprocal = Expr::pow(volume, -1)?;
    let p0 = [
        Expr::mul([reciprocal.clone(), q1[1].clone()]),
        Expr::mul([reciprocal.clone(), negate(q1[0].clone())]),
    ];
    let p1 = [
        Expr::mul([reciprocal.clone(), negate(q0[1].clone())]),
        Expr::mul([reciprocal, q0[0].clone()]),
    ];
    let d00 = [
        hessian_form(&jet, &field[0], state, &q0, &q0)?,
        hessian_form(&jet, &field[1], state, &q0, &q0)?,
    ];
    let d01 = [
        hessian_form(&jet, &field[0], state, &q0, &q1)?,
        hessian_form(&jet, &field[1], state, &q0, &q1)?,
    ];
    let a = simplify_full(&scale(dot(&p1, &d00), 2)?, Some(facts));
    let b = simplify_full(&Expr::add([dot(&p1, &d01), dot(&p0, &d00)]), Some(facts));
    let [u, v] = q0;
    let [w, z] = q1;
    Ok(BogdanovTakens {
        nondegenerate: both_nonzero(&a, &b, facts),
        a,
        b,
        jordan_basis: SymbolicExprMatrix::from_rows(vec![vec![u, w], vec![v, z]])?,
    })
}

fn hessian_form(
    jet: &JetPoint<'_>,
    component: &Expr,
    [x, y]: &[Symbol; 2],
    [u, v]: &[Expr; 2],
    [w, z]: &[Expr; 2],
) -> Result<Expr, EquilibriumError> {
    let xx = jet.eval(component, &[x, x])?;
    let xy = jet.eval(component, &[x, y])?;
    let yy = jet.eval(component, &[y, y])?;
    Ok(Expr::add([
        Expr::mul([xx, u.clone(), w.clone()]),
        Expr::mul([
            xy,
            Expr::add([
                Expr::mul([u.clone(), z.clone()]),
                Expr::mul([v.clone(), w.clone()]),
            ]),
        ]),
        Expr::mul([yy, v.clone(), z.clone()]),
    ]))
}

fn require_zero(
    value: Expr,
    condition: &'static str,
    facts: &Assumptions,
) -> Result<(), BifurcationError> {
    if nonzero(&value, facts) == PredicateDecision::False {
        Ok(())
    } else {
        Err(BifurcationError::UnverifiedVanishing { condition, value })
    }
}

fn both_nonzero(a: &Expr, b: &Expr, facts: &Assumptions) -> PredicateDecision {
    match (nonzero(a, facts), nonzero(b, facts)) {
        (PredicateDecision::False, _) | (_, PredicateDecision::False) => PredicateDecision::False,
        (PredicateDecision::True, PredicateDecision::True) => PredicateDecision::True,
        _ => PredicateDecision::Unknown,
    }
}

fn dot([v0, v1]: &[Expr; 2], [w0, w1]: &[Expr; 2]) -> Expr {
    Expr::add([
        Expr::mul([v0.clone(), w0.clone()]),
        Expr::mul([v1.clone(), w1.clone()]),
    ])
}

fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

fn scale(value: Expr, denominator: i64) -> Result<Expr, ExprError> {
    Ok(Expr::mul([Expr::rational(1, denominator)?, value]))
}

#[cfg(test)]
mod tests {
    use crate::math::Predicate;

    use super::*;

    #[test]
    fn scalar_normal_forms_have_exact_taylor_coefficients() {
        let x = Symbol::new("x");
        let parameter = Symbol::new("mu");
        let xx = Expr::from(x.clone());
        let mu = Expr::from(parameter.clone());
        let zero = Expr::integer(0);
        let mx = Expr::mul([mu.clone(), xx.clone()]);
        let x2 = Expr::pow(xx.clone(), 2).unwrap();
        let x3 = Expr::pow(xx, 3).unwrap();
        let examples = [
            (
                ScalarBifurcation::SaddleNode,
                Expr::add([mu, Expr::mul([Expr::integer(3), x2.clone()])]),
                3,
            ),
            (
                ScalarBifurcation::Transcritical,
                Expr::add([mx.clone(), Expr::mul([Expr::integer(-2), x2])]),
                -2,
            ),
            (
                ScalarBifurcation::Pitchfork,
                Expr::add([mx, Expr::mul([Expr::integer(-4), x3])]),
                -4,
            ),
        ];
        for (kind, rhs, coefficient) in examples {
            let form =
                scalar_normal_form(&rhs, (&x, &zero), (&parameter, &zero), kind, None).unwrap();
            assert_eq!(form.parameter_coefficient, Expr::integer(1));
            assert_eq!(form.state_coefficient, Expr::integer(coefficient));
            assert_eq!(form.nondegenerate, PredicateDecision::True);
        }
    }

    #[test]
    fn does_not_guess_a_symbolic_nondegeneracy_or_a_persistent_branch() {
        let x = Symbol::new("x");
        let mu = Symbol::new("mu");
        let a = Expr::symbol("a");
        let zero = Expr::integer(0);
        let rhs = Expr::add([
            Expr::from(mu.clone()),
            Expr::mul([a.clone(), Expr::pow(Expr::from(x.clone()), 2).unwrap()]),
        ]);
        let normal_form = |kind, assumptions| {
            scalar_normal_form(&rhs, (&x, &zero), (&mu, &zero), kind, assumptions)
        };
        assert!(matches!(
            normal_form(ScalarBifurcation::Pitchfork, None),
            Err(BifurcationError::UnverifiedVanishing { .. })
        ));
        assert_eq!(
            normal_form(ScalarBifurcation::SaddleNode, None)
                .unwrap()
                .nondegenerate,
            PredicateDecision::Unknown
        );
        let mut facts = Assumptions::new();
        facts.assume(Predicate::positive(a), true).unwrap();
        assert_eq!(
            normal_form(ScalarBifurcation::SaddleNode, Some(&facts))
                .unwrap()
                .nondegenerate,
            PredicateDecision::True
        );
    }

    #[test]
    fn an_unfolding_parameter_cannot_be_frozen_to_certify_a_branch() {
        let x = Symbol::new("x");
        let mu = Symbol::new("mu");
        let zero = Expr::integer(0);
        let rhs = Expr::from(mu.clone());
        let mut facts = Assumptions::new();
        facts
            .assume(Predicate::equal(rhs.clone(), zero.clone()), true)
            .unwrap();
        let outcome = scalar_normal_form(
            &rhs,
            (&x, &zero),
            (&mu, &zero),
            ScalarBifurcation::Pitchfork,
            Some(&facts),
        );
        assert!(
            matches!(outcome, Err(BifurcationError::Equilibrium(EquilibriumError::ActiveCoordinateAssumption(name))) if name == mu)
        );
    }

    #[test]
    fn bogdanov_takens_coefficients_include_the_first_component_curvature() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let (u, v) = (Expr::from(y.clone()), Expr::from(x.clone()));
        let uu = Expr::pow(u.clone(), 2).unwrap();
        let vv = Expr::pow(v.clone(), 2).unwrap();
        let original = [
            Expr::add([
                Expr::mul([Expr::integer(2), uu.clone()]),
                Expr::mul([Expr::integer(-5), u, v.clone()]),
                Expr::mul([Expr::integer(7), vv]),
            ]),
            Expr::add([v, Expr::mul([Expr::integer(3), uu])]),
        ];
        let point = [Expr::integer(0), Expr::integer(0)];
        let result = bogdanov_takens(&original, &[x.clone(), y.clone()], &point, None).unwrap();
        assert_eq!(result.a, Expr::integer(2));
        assert_eq!(result.b, Expr::integer(1));
        assert_eq!(result.nondegenerate, PredicateDecision::True);
        assert_eq!(result.jordan_basis[(1, 0)], Expr::integer(1));
        assert!(matches!(
            bogdanov_takens(&point, &[x, y], &point, None),
            Err(BifurcationError::UnverifiedJordanBlock)
        ));
    }
}
