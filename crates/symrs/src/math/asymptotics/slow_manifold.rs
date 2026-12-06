//! Formal invariant graphs for autonomous fast–slow systems.

use std::{
    collections::{BTreeSet, HashMap},
    ops::RangeInclusive,
};

use symrs_core::{DomainCondition, Expr, Symbol, substitute};

use crate::math::{
    Assumptions, EquivalenceOutcome, PredicateDecision, SymbolicExprMatrix, SymbolicMatrixError,
    decide_equivalence,
};

use super::{AsymptoticsError, Result, at, check_order, derivative, jet, normalize};

/// Maximum order of the symbolic slow-manifold expansion.
pub const MAX_SLOW_MANIFOLD_ORDER: usize = 8;

/// A system in slow time: `dx/dt = f(x,y,ε)`, `ε dy/dt = g(x,y,ε)`.
#[derive(Clone, Copy, Debug)]
pub struct FastSlowSystem<'a> {
    /// Ordered coordinates of `x`.
    pub slow_variables: &'a [Symbol],
    /// Ordered coordinates of `y`.
    pub fast_variables: &'a [Symbol],
    /// Components of `f`, in slow-coordinate order.
    pub slow_field: &'a [Expr],
    /// Components of `g`, in fast-coordinate order.
    pub fast_field: &'a [Expr],
    /// Expansion parameter, distinct from all state coordinates.
    pub epsilon: &'a Symbol,
}

/// A verified formal truncation of the invariant graph `y = h(x,ε)`.
#[derive(Clone, Debug)]
pub struct SlowManifoldExpansion {
    coefficients: Vec<Vec<Expr>>,
    domain_conditions: Vec<DomainCondition>,
}

impl SlowManifoldExpansion {
    /// Returns `[h₀, h₁, …, hₙ]`, each in fast-coordinate order.
    #[must_use]
    pub fn coefficients(&self) -> &[Vec<Expr>] {
        &self.coefficients
    }

    /// Restrictions on the slow coordinates and any symbolic parameters.
    /// These include nonsingularity of the fast Jacobian for positive orders.
    #[must_use]
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.domain_conditions
    }
}

/// Expands a supplied critical graph `h₀(x)` by matching the coefficients of
/// `g(x,h,ε) - ε Dₓh f(x,h,ε)` through `order`.
///
/// The fast Jacobian `Dᵧg(x,h₀,0)` must be invertible in the rational-function
/// field for positive orders. The result is valid only on its returned domain.
/// In particular, invertibility does not establish normal hyperbolicity: the
/// fast Jacobian may have nonzero purely imaginary eigenvalues. The formal
/// result does not certify local smoothness, a spectral gap, or existence of a
/// nearby invariant manifold.
///
/// # Errors
/// Returns an error for an invalid system or critical graph, a singular or
/// unsupported Jacobian, undefined or unsupported Taylor operations, excessive
/// order, or an identity that cannot be verified symbolically.
pub fn slow_manifold_expansion(
    system: &FastSlowSystem<'_>,
    h0: &[Expr],
    order: usize,
) -> Result<SlowManifoldExpansion> {
    check_order(order, MAX_SLOW_MANIFOLD_ORDER)?;
    system.validate(h0)?;

    let zero = Expr::integer(0);
    let base_graph = system.graph_substitutions(h0);
    let base_value = |field: &Expr| at(&substitute(field, &base_graph)?, system.epsilon, &zero);
    let mut domain_conditions = BTreeSet::new();
    for field in system.fast_field {
        let critical = base_value(field)?;
        match decide_equivalence(&critical, &zero) {
            EquivalenceOutcome::Equivalent => {}
            EquivalenceOutcome::NotEquivalent => {
                return Err(AsymptoticsError::InvalidInput(
                    "h0 does not solve g(x,h0,0) = 0",
                ));
            }
            EquivalenceOutcome::Unknown => {
                return Err(AsymptoticsError::Unverified("g(x,h0,0) = 0"));
            }
        }
        domain_conditions.extend(critical.domain_conditions().iter().cloned());
    }

    let mut coefficients = vec![h0.to_vec()];
    if order == 0 {
        for field in system.slow_field {
            domain_conditions.extend(base_value(field)?.domain_conditions().iter().cloned());
        }
    } else {
        let inverse = system.inverse_fast_jacobian(&base_graph, &zero)?;
        for n in 1..=order {
            // The order-n residual with h_n set to zero is missing only J h_n.
            let residual = system.invariance_residuals(&coefficients, n..=n)?;
            let rhs = SymbolicExprMatrix::from_rows(
                residual.into_iter().map(|value| vec![-value]).collect(),
            )?;
            let solution = inverse.mul(&rhs)?;
            domain_conditions.extend(solution.domain_conditions().iter().cloned());
            coefficients.push(
                (0..h0.len())
                    .map(|i| normalize(&solution[(i, 0)]))
                    .collect(),
            );
        }
        for residual in system.invariance_residuals(&coefficients, 1..=order)? {
            let residual = normalize(&residual);
            if decide_equivalence(&residual, &zero) != EquivalenceOutcome::Equivalent {
                return Err(AsymptoticsError::Unverified(
                    "slow-manifold invariance residual",
                ));
            }
            domain_conditions.extend(residual.domain_conditions().iter().cloned());
        }
    }
    domain_conditions.extend(
        coefficients
            .iter()
            .flatten()
            .flat_map(|coefficient| coefficient.domain_conditions().iter().cloned()),
    );
    let assumptions = Assumptions::new();
    if domain_conditions
        .iter()
        .any(|condition| assumptions.decide_domain_condition(condition) == PredicateDecision::False)
    {
        return Err(AsymptoticsError::InvalidInput(
            "slow-manifold domain condition is false",
        ));
    }
    Ok(SlowManifoldExpansion {
        coefficients,
        domain_conditions: domain_conditions.into_iter().collect(),
    })
}

impl FastSlowSystem<'_> {
    fn validate(&self, h0: &[Expr]) -> Result<()> {
        if self.slow_variables.is_empty()
            || self.fast_variables.is_empty()
            || self.slow_variables.len() != self.slow_field.len()
            || self.fast_variables.len() != self.fast_field.len()
            || self.fast_variables.len() != h0.len()
        {
            return Err(AsymptoticsError::InvalidInput(
                "incompatible fast–slow dimensions",
            ));
        }
        let mut variables = BTreeSet::from([self.epsilon]);
        if !self
            .slow_variables
            .iter()
            .chain(self.fast_variables)
            .all(|var| variables.insert(var))
        {
            return Err(AsymptoticsError::InvalidInput(
                "state coordinates and epsilon must be distinct",
            ));
        }
        if h0.iter().any(|entry| {
            entry.contains_symbol(self.epsilon)
                || self
                    .fast_variables
                    .iter()
                    .any(|var| entry.contains_symbol(var))
        }) {
            return Err(AsymptoticsError::InvalidInput(
                "h0 must be independent of fast coordinates and epsilon",
            ));
        }
        Ok(())
    }

    fn graph_substitutions(&self, graph: &[Expr]) -> HashMap<Expr, Expr> {
        self.fast_variables
            .iter()
            .map(Expr::from)
            .zip(graph.iter().cloned())
            .collect()
    }

    fn inverse_fast_jacobian(
        &self,
        base_graph: &HashMap<Expr, Expr>,
        zero: &Expr,
    ) -> Result<SymbolicExprMatrix> {
        let rows = self
            .fast_field
            .iter()
            .map(|field| {
                self.fast_variables
                    .iter()
                    .map(|variable| {
                        let partial = derivative(field, variable)?;
                        at(&substitute(&partial, base_graph)?, self.epsilon, zero)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let jacobian = SymbolicExprMatrix::from_rows(rows)?;
        match jacobian.inverse() {
            Err(SymbolicMatrixError::Singular) => {
                Err(AsymptoticsError::Degenerate("singular fast Jacobian"))
            }
            result => Ok(result?),
        }
    }

    fn invariance_residuals(
        &self,
        coefficients: &[Vec<Expr>],
        orders: RangeInclusive<usize>,
    ) -> Result<Vec<Expr>> {
        let last = *orders.end();
        let epsilon = Expr::from(self.epsilon);
        let zero = Expr::integer(0);
        let graph: Vec<_> = (0..self.fast_variables.len())
            .map(|row| {
                coefficients
                    .iter()
                    .rev()
                    .fold(zero.clone(), |higher, h| &h[row] + &epsilon * higher)
            })
            .collect();
        let replacements = self.graph_substitutions(&graph);
        let field_jet =
            |field: &Expr, n| jet(&substitute(field, &replacements)?, self.epsilon, &zero, n);
        let slow_jet = self
            .slow_field
            .iter()
            .map(|field| field_jet(field, last - 1))
            .collect::<Result<Vec<_>>>()?;
        let mut residuals = Vec::new();
        for (row, field) in self.fast_field.iter().enumerate() {
            let fast_jet = field_jet(field, last)?;
            let gradients = coefficients[..last]
                .iter()
                .map(|h| {
                    self.slow_variables
                        .iter()
                        .map(|var| derivative(&h[row], var))
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?;
            // The leading ε shifts the drift convolution by one order.
            for n in orders.clone() {
                let drift =
                    Expr::add(gradients[..n].iter().enumerate().flat_map(|(j, gradient)| {
                        gradient
                            .iter()
                            .zip(&slow_jet)
                            .map(move |(partial, f)| partial * &f[n - 1 - j])
                    }));
                residuals.push(&fast_jet[n] - drift);
            }
        }
        Ok(residuals)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonlinear_scalar_graph_matches_through_cubic_order() {
        let (x, y, epsilon) = (Symbol::new("x"), Symbol::new("y"), Symbol::new("eps"));
        let (xv, yv, e) = (Expr::from(&x), Expr::from(&y), Expr::from(&epsilon));
        let x2 = xv.pow_i64(2).unwrap();
        let delta = yv - &x2;
        let system = FastSlowSystem {
            slow_variables: &[x],
            fast_variables: &[y],
            slow_field: &[1 + &e],
            fast_field: &[delta.pow_i64(2).unwrap() - &delta + &e * &xv],
            epsilon: &epsilon,
        };
        let expansion = slow_manifold_expansion(&system, std::slice::from_ref(&x2), 3).unwrap();
        let expected = [
            x2.clone(),
            -&xv,
            &x2 - 2 * &xv + 1,
            -2 * xv.pow_i64(3).unwrap() + 4 * x2 - 4 * xv + 3,
        ];
        assert_eq!(expansion.coefficients().len(), expected.len());
        for (coefficient, expected) in expansion.coefficients().iter().zip(expected) {
            assert_eq!(
                decide_equivalence(&coefficient[0], &expected),
                EquivalenceOutcome::Equivalent,
                "{coefficient:?}"
            );
        }
        assert!(expansion.domain_conditions().is_empty());
    }

    #[test]
    fn coupled_vector_graph_needs_invertibility_not_hyperbolicity() {
        let (x, u, y, z, epsilon) = (
            Symbol::new("x"),
            Symbol::new("u"),
            Symbol::new("y"),
            Symbol::new("z"),
            Symbol::new("eps"),
        );
        let (xv, uv, yv, zv) = (
            Expr::from(&x),
            Expr::from(&u),
            Expr::from(&y),
            Expr::from(&z),
        );
        let system = FastSlowSystem {
            slow_variables: &[x, u],
            fast_variables: &[y, z],
            slow_field: &[yv.clone(), zv.clone()],
            fast_field: &[&xv - zv, yv - &uv],
            epsilon: &epsilon,
        };
        let h0 = vec![uv.clone(), xv.clone()];
        let expansion = slow_manifold_expansion(&system, &h0, 2).unwrap();
        assert_eq!(
            expansion.coefficients(),
            &[h0, vec![uv, -xv], vec![0.into(), 0.into()]]
        );
        assert!(expansion.domain_conditions().is_empty());
    }

    #[test]
    fn keeps_nonsingularity_guard_even_for_zero_correction() {
        let (x, y, epsilon) = (Symbol::new("x"), Symbol::new("y"), Symbol::new("eps"));
        let (xv, yv) = (Expr::from(&x), Expr::from(&y));
        let system = FastSlowSystem {
            slow_variables: &[x],
            fast_variables: &[y],
            slow_field: &[0.into()],
            fast_field: &[&xv * (yv - &xv)],
            epsilon: &epsilon,
        };
        let expansion = slow_manifold_expansion(&system, std::slice::from_ref(&xv), 1).unwrap();
        assert!(expansion.coefficients()[1][0].is_zero());
        assert!(
            expansion
                .domain_conditions()
                .contains(&DomainCondition::NonZero(xv.clone()))
        );

        let moving = FastSlowSystem {
            slow_field: &[1.into()],
            ..system
        };
        let expansion = slow_manifold_expansion(&moving, std::slice::from_ref(&xv), 2).unwrap();
        for (n, expected) in [(1, xv.pow_i64(-1).unwrap()), (2, -xv.pow_i64(-3).unwrap())] {
            assert_eq!(
                decide_equivalence(&expansion.coefficients()[n][0], &expected),
                EquivalenceOutcome::Equivalent
            );
        }
    }

    #[test]
    fn rejects_wrong_graph_and_needs_nonsingularity_only_at_positive_orders() {
        let (x, y, epsilon) = (Symbol::new("x"), Symbol::new("y"), Symbol::new("eps"));
        let yv = Expr::from(&y);
        let system = FastSlowSystem {
            slow_variables: &[x],
            fast_variables: &[y],
            slow_field: &[1.into()],
            fast_field: &[yv.pow_i64(2).unwrap()],
            epsilon: &epsilon,
        };
        assert!(matches!(
            slow_manifold_expansion(&system, &[1.into()], 0),
            Err(AsymptoticsError::InvalidInput(_))
        ));
        assert!(slow_manifold_expansion(&system, &[0.into()], 0).is_ok());
        assert!(matches!(
            slow_manifold_expansion(&system, &[0.into()], 1),
            Err(AsymptoticsError::Degenerate(_))
        ));
    }

    #[test]
    fn rejects_undefined_critical_graph_even_if_unused_by_the_field() {
        let (x, y, epsilon) = (Symbol::new("x"), Symbol::new("y"), Symbol::new("eps"));
        let zero = Expr::integer(0);
        let system = FastSlowSystem {
            slow_variables: &[x],
            fast_variables: &[y],
            slow_field: std::slice::from_ref(&zero),
            fast_field: std::slice::from_ref(&zero),
            epsilon: &epsilon,
        };
        let h0 = zero.with_domain_condition(DomainCondition::NonZero(zero.clone()));
        assert!(matches!(
            slow_manifold_expansion(&system, &[h0], 0),
            Err(AsymptoticsError::InvalidInput(_))
        ));
    }

    #[test]
    fn rejects_a_slow_field_pole_even_when_the_graph_is_constant() {
        let (x, y, epsilon) = (Symbol::new("x"), Symbol::new("y"), Symbol::new("eps"));
        let system = FastSlowSystem {
            slow_variables: &[x],
            fast_variables: std::slice::from_ref(&y),
            slow_field: &[Expr::from(&epsilon).pow_i64(-1).unwrap()],
            fast_field: &[-Expr::from(&y)],
            epsilon: &epsilon,
        };
        assert!(matches!(
            slow_manifold_expansion(&system, &[0.into()], 1),
            Err(AsymptoticsError::Expression(_))
        ));
    }
}
