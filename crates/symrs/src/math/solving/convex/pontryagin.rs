//! Symbolic necessary conditions for normal optimal control under the minimum convention.

use std::{
    cmp::Ordering,
    collections::{HashMap, HashSet},
};

use symrs_core::WorkGuard;
use thiserror::Error;

use crate::math::{
    calculus::{DifferentiationError, differentiate},
    simplify_full,
    symbolic_expr_matrix::{SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits},
};
use crate::{Expr, ExprError, Symbol, traversal::substitute_symbols};

/// A normal Bolza problem with no state path constraints and fixed initial state.
#[derive(Clone, Copy, Debug)]
pub struct PontryaginProblem<'a> {
    /// Independent state coordinates.
    pub state: &'a [Symbol],
    /// Independent control coordinates.
    pub control: &'a [Symbol],
    /// One independent costate coordinate per state coordinate.
    pub costate: &'a [Symbol],
    /// Independent time coordinate. Other symbols are constant parameters.
    pub time: &'a Symbol,
    /// The right-hand side of x′ = f(x, u, t), in state order.
    pub dynamics: &'a [Expr],
    /// The running cost L(x, u, t).
    pub running_cost: &'a Expr,
    /// The terminal cost Φ(x, t), zero if absent.
    pub terminal_cost: Option<&'a Expr>,
    /// Which terminal state coordinates are free independently of terminal time.
    pub free_terminal_state: &'a [bool],
    /// Whether terminal time is free.
    pub free_terminal_time: bool,
}

/// Bounded work for symbolic differentiation and exact control elimination.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PontryaginLimits {
    /// Maximum total charges, one per coordinate and per node in each checked expression.
    pub max_symbolic_work: usize,
    /// Maximum DAG nodes in inputs and expressions passed between symbolic operations.
    pub max_expression_nodes: usize,
    /// Maximum derivatives per switching function beyond order zero.
    pub max_singular_derivatives: usize,
    /// Limits for exact elimination over the rational-function field.
    pub matrix: SymbolicMatrixLimits,
}

impl Default for PontryaginLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl PontryaginLimits {
    /// Removes work limits; representation and allocation checks still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_symbolic_work: usize::MAX,
            max_expression_nodes: usize::MAX,
            max_singular_derivatives: usize::MAX,
            matrix: super::UNBOUNDED_MATRIX,
        }
    }

    /// Sets the symbolic work budget.
    #[must_use]
    pub const fn with_max_symbolic_work(mut self, work: usize) -> Self {
        self.max_symbolic_work = work;
        self
    }

    /// Sets the maximum expression size.
    #[must_use]
    pub const fn with_max_expression_nodes(mut self, nodes: usize) -> Self {
        self.max_expression_nodes = nodes;
        self
    }

    /// Sets the depth of the singular conditions to derive.
    #[must_use]
    pub const fn with_max_singular_derivatives(mut self, order: usize) -> Self {
        self.max_singular_derivatives = order;
        self
    }

    /// Sets the matrix limits.
    #[must_use]
    pub const fn with_matrix(mut self, limits: SymbolicMatrixLimits) -> Self {
        self.matrix = limits;
        self
    }
}

/// Symbolic PMP conditions, not an optimality certificate or a trajectory solution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PontryaginConditions {
    /// H = L + pᵀf.
    pub hamiltonian: Expr,
    /// The costate ODE p′ = −∂H/∂x, in state order.
    pub costate_rhs: Vec<Expr>,
    /// pᵢ(t_f) = ∂Φ/∂xᵢ evaluated at the endpoint, or None for a fixed coordinate.
    pub terminal_costate: Vec<Option<Expr>>,
    /// H + ∂Φ/∂t evaluated at the endpoint must vanish if terminal time is free.
    pub terminal_time_residual: Option<Expr>,
    /// ∂H/∂u, which must vanish at an interior minimizing control.
    pub stationarity: Vec<Expr>,
    /// Structure and exact solutions recognized in the stationarity conditions.
    pub control: ControlCondition,
}

/// Recognized control conditions, in control-coordinate order.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ControlCondition {
    /// Stationarity is not recognized as affine on a control-independent domain.
    General,
    /// H is control-affine; the stationarity vector contains its switching functions.
    Switching {
        /// Successive total derivatives (orders 1 and higher) of each switching function.
        /// Together with the function itself, these must vanish on a singular arc.
        /// Differentiation stops at a rational constant, at the first control-dependent derivative,
        /// or at the requested order. The equations do not certify an arc exists.
        singular_derivatives: Vec<Vec<Expr>>,
    },
    /// Unique stationary control, represented by a column and its domain restrictions.
    /// It minimizes H for unconstrained controls if H is convex in the controls.
    Stationary(SymbolicExprMatrix),
    /// Affine stationarity is consistent but generically rank deficient.
    Underdetermined,
    /// Affine stationarity is generically inconsistent.
    Inconsistent,
}

/// Minimizing endpoint of one independent box-constrained control coordinate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ControlEndpoint {
    /// Lower bound.
    Lower,
    /// Upper bound.
    Upper,
}

impl ControlEndpoint {
    /// Uses the exact ordering of the switching function relative to zero.
    /// At zero every value in the coordinate interval minimizes H pointwise.
    #[must_use]
    pub const fn minimizing_for(switching_sign: Ordering) -> Option<Self> {
        match switching_sign {
            Ordering::Greater => Some(Self::Lower),
            Ordering::Less => Some(Self::Upper),
            Ordering::Equal => None,
        }
    }
}

/// Failure to derive conditions in the supported symbolic grammar and work limits.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum PontryaginError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// States and controls must be nonempty; all state-indexed dimensions must agree.
    #[error("expected nonempty state and control vectors and matching state-indexed dimensions")]
    Dimensions,
    /// A coordinate was assigned multiple roles or used where it is not allowed.
    #[error("coordinate {0} is repeated or appears in an invalid expression")]
    InvalidSymbol(Symbol),
    /// The cumulative symbolic work bound was exhausted.
    #[error("Pontryagin symbolic work exceeded the limit ({0})")]
    WorkLimit(usize),
    /// An input or intermediate expression exceeded its node bound.
    #[error("Pontryagin expression size exceeded the node limit ({0})")]
    ExpressionLimit(usize),
    /// Formal differentiation failed.
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    /// Substitution in affine stationarity failed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Exact affine stationarity elimination failed.
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

impl PontryaginProblem<'_> {
    /// Derives the necessary conditions with the normal cost multiplier fixed to one.
    ///
    /// # Errors
    /// Returns an error for invalid dimensions or coordinate roles, unsupported
    /// differentiation or rational-function elimination, or exhausted work limits.
    pub fn derive(self, limits: PontryaginLimits) -> Result<PontryaginConditions, PontryaginError> {
        symrs_core::check_cancelled()?;
        let mut work = Work {
            limits,
            symbolic: WorkGuard::with_limit(Some(limits.max_symbolic_work)),
        };
        self.validate(&mut work)?;
        let terms = self
            .costate
            .iter()
            .zip(self.dynamics)
            .map(|(p, f)| Expr::mul([p.into(), f.clone()]));
        let hamiltonian = work.simplify(Expr::add(
            std::iter::once(self.running_cost.clone()).chain(terms),
        ))?;
        let costate_rhs = self
            .state
            .iter()
            .map(|x| {
                let rhs = neg(work.partial(&hamiltonian, x)?);
                work.check(&rhs)?;
                Ok(rhs)
            })
            .collect::<Result<Vec<_>, PontryaginError>>()?;
        let stationarity = self
            .control
            .iter()
            .map(|u| work.partial(&hamiltonian, u))
            .collect::<Result<Vec<_>, _>>()?;
        let zero = Expr::integer(0);
        let phi = self.terminal_cost.unwrap_or(&zero);
        let terminal_costate = self
            .state
            .iter()
            .zip(self.free_terminal_state)
            .map(|(x, free)| free.then(|| work.partial(phi, x)).transpose())
            .collect::<Result<Vec<_>, _>>()?;
        let terminal_time_residual = self
            .free_terminal_time
            .then(|| {
                let phi_t = work.partial(phi, self.time)?;
                work.simplify(Expr::add([hamiltonian.clone(), phi_t]))
            })
            .transpose()?;
        let control = self.analyze_control(&stationarity, &costate_rhs, &mut work)?;
        Ok(PontryaginConditions {
            hamiltonian,
            costate_rhs,
            terminal_costate,
            terminal_time_residual,
            stationarity,
            control,
        })
    }

    fn validate(self, work: &mut Work) -> Result<(), PontryaginError> {
        let n = self.state.len();
        if n == 0
            || self.control.is_empty()
            || n != self.costate.len()
            || n != self.dynamics.len()
            || n != self.free_terminal_state.len()
        {
            return Err(PontryaginError::Dimensions);
        }
        let mut symbols = HashSet::new();
        for symbol in self
            .state
            .iter()
            .chain(self.control)
            .chain(self.costate)
            .chain([self.time])
        {
            work.charge(1)?;
            if !symbols.insert(symbol) {
                return Err(PontryaginError::InvalidSymbol(symbol.clone()));
            }
        }
        let costates = self.costate.iter().collect::<HashSet<_>>();
        let controls = self.control.iter().collect::<HashSet<_>>();
        for (expr, terminal) in self
            .dynamics
            .iter()
            .chain([self.running_cost])
            .map(|e| (e, false))
            .chain(self.terminal_cost.map(|e| (e, true)))
        {
            work.check(expr)?;
            if let Some(symbol) = expr
                .free_symbols_iter()
                .find(|s| costates.contains(s) || terminal && controls.contains(s))
            {
                return Err(PontryaginError::InvalidSymbol(symbol.clone()));
            }
        }
        Ok(())
    }

    fn analyze_control(
        self,
        gradient: &[Expr],
        costate_rhs: &[Expr],
        work: &mut Work,
    ) -> Result<ControlCondition, PontryaginError> {
        let controls = self.control.iter().collect::<HashSet<_>>();
        if gradient.iter().all(|expr| !depends_on(expr, &controls)) {
            let singular_derivatives = gradient
                .iter()
                .map(|expr| self.singular_derivatives(expr, costate_rhs, &controls, work))
                .collect::<Result<Vec<_>, _>>()?;
            return Ok(ControlCondition::Switching {
                singular_derivatives,
            });
        }
        let mut hessian = Vec::new();
        for component in gradient {
            let mut row = Vec::new();
            for control in self.control {
                let coefficient = work.partial(component, control)?;
                if depends_on(&coefficient, &controls) {
                    return Ok(ControlCondition::General);
                }
                row.push(coefficient);
            }
            hessian.push(row);
        }
        let zeros = controls
            .into_iter()
            .map(|u| (u.clone(), Expr::integer(0)))
            .collect::<HashMap<_, _>>();
        let rhs = gradient
            .iter()
            .map(|expr| {
                let offset =
                    substitute_symbols(expr, &zeros, |name, args| Ok(Expr::apply(name, args)))?;
                let value = neg(offset);
                work.check(&value)?;
                Ok(vec![value])
            })
            .collect::<Result<Vec<_>, PontryaginError>>()?;
        let limits = work.limits.matrix;
        let coefficients = SymbolicExprMatrix::from_rows_with_limits(hessian, limits)?;
        let rhs = SymbolicExprMatrix::from_rows_with_limits(rhs, limits)?;
        match coefficients.solve_with_limits(&rhs, limits) {
            Ok(solution) => Ok(ControlCondition::Stationary(solution)),
            Err(SymbolicMatrixError::Underdetermined) => Ok(ControlCondition::Underdetermined),
            Err(SymbolicMatrixError::Inconsistent) => Ok(ControlCondition::Inconsistent),
            Err(error) => Err(error.into()),
        }
    }

    fn singular_derivatives(
        self,
        switching: &Expr,
        costate_rhs: &[Expr],
        controls: &HashSet<&Symbol>,
        work: &mut Work,
    ) -> Result<Vec<Expr>, PontryaginError> {
        let mut derivatives = Vec::new();
        for _ in 0..work.limits.max_singular_derivatives {
            symrs_core::check_cancelled()?;
            let current = derivatives.last().unwrap_or(switching);
            if current.as_rational().is_some() {
                break;
            }
            let mut terms = vec![work.partial(current, self.time)?];
            for (coordinate, velocity) in self
                .state
                .iter()
                .zip(self.dynamics)
                .chain(self.costate.iter().zip(costate_rhs))
            {
                terms.push(Expr::mul([
                    work.partial(current, coordinate)?,
                    velocity.clone(),
                ]));
            }
            let next = work.simplify(Expr::add(terms))?;
            let uses_control = depends_on(&next, controls);
            derivatives.push(next);
            if uses_control {
                break;
            }
        }
        Ok(derivatives)
    }
}

fn depends_on(expr: &Expr, symbols: &HashSet<&Symbol>) -> bool {
    expr.free_symbols_iter()
        .any(|symbol| symbols.contains(symbol))
}

fn neg(expr: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expr])
}

struct Work {
    limits: PontryaginLimits,
    symbolic: WorkGuard,
}

impl Work {
    fn partial(&mut self, expr: &Expr, variable: &Symbol) -> Result<Expr, PontryaginError> {
        self.check(expr)?;
        self.simplify(differentiate(expr, variable)?)
    }

    fn simplify(&mut self, expr: Expr) -> Result<Expr, PontryaginError> {
        self.check(&expr)?;
        let simplified = simplify_full(&expr, None);
        self.check(&simplified)?;
        Ok(simplified)
    }

    fn check(&mut self, expr: &Expr) -> Result<(), PontryaginError> {
        let limit = self.limits.max_expression_nodes;
        for (index, _) in expr.subexprs().enumerate() {
            if index == limit {
                return Err(PontryaginError::ExpressionLimit(limit));
            }
            self.charge(1)?;
        }
        Ok(())
    }

    fn charge(&mut self, amount: usize) -> Result<(), PontryaginError> {
        self.symbolic
            .charge(amount)
            .map_err(|error| error.into_error(PontryaginError::WorkLimit))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DomainCondition, Polynomial};

    #[test]
    fn lqr_solves_coupled_controls_and_free_endpoint() {
        let [x, u, w, p, time] = ["x", "u", "w", "p", "t"].map(Symbol::new);
        let [x_expr, u_expr, w_expr, p_expr, t_expr] = [&x, &u, &w, &p, &time].map(Expr::from);
        let square = |e| Expr::pow(e, 2).unwrap();
        let dynamics = [Expr::add([
            x_expr.clone(),
            u_expr.clone(),
            Expr::mul([2.into(), w_expr.clone()]),
        ])];
        let running_cost = Expr::add([
            square(x_expr.clone()),
            square(u_expr.clone()),
            Expr::mul([u_expr.clone(), w_expr.clone()]),
            square(w_expr.clone()),
        ]);
        let terminal_cost = Expr::add([square(x_expr.clone()), t_expr]);
        let conditions = PontryaginProblem {
            state: &[x],
            control: &[u, w],
            costate: &[p],
            time: &time,
            dynamics: &dynamics,
            running_cost: &running_cost,
            terminal_cost: Some(&terminal_cost),
            free_terminal_state: &[true],
            free_terminal_time: true,
        }
        .derive(PontryaginLimits::default())
        .unwrap();
        assert_eq!(
            conditions.costate_rhs,
            [neg(Expr::add([
                Expr::mul([2.into(), x_expr.clone()]),
                p_expr.clone()
            ]))]
        );
        assert_eq!(
            conditions.terminal_costate,
            [Some(Expr::mul([2.into(), x_expr]))]
        );
        assert_eq!(
            conditions.terminal_time_residual,
            Some(Expr::add([conditions.hamiltonian.clone(), 1.into()]))
        );
        assert_eq!(
            conditions.stationarity,
            [
                Expr::add([
                    Expr::mul([2.into(), u_expr.clone()]),
                    w_expr.clone(),
                    p_expr.clone()
                ]),
                Expr::add([
                    u_expr,
                    Expr::mul([2.into(), w_expr]),
                    Expr::mul([2.into(), p_expr.clone()])
                ]),
            ]
        );
        let ControlCondition::Stationary(solution) = conditions.control else {
            panic!("expected a unique interior control");
        };
        assert_eq!(
            [&solution[(0, 0)], &solution[(1, 0)]],
            [&Expr::integer(0), &neg(p_expr)]
        );
        assert!(solution.domain_conditions().is_empty());
    }

    #[test]
    fn double_integrator_minimum_energy_and_minimum_time() {
        let state = ["position", "velocity"].map(Symbol::new);
        let control = [Symbol::new("u")];
        let costate = ["p_position", "p_velocity"].map(Symbol::new);
        let time = Symbol::new("t");
        let [v, u, px, pv, t] =
            [&state[1], &control[0], &costate[0], &costate[1], &time].map(Expr::from);
        let dynamics = [v.clone(), u.clone()];
        let energy = Expr::mul([
            Expr::rational(1, 2).unwrap(),
            Expr::pow(u.clone(), 2).unwrap(),
        ]);
        let problem = PontryaginProblem {
            state: &state,
            control: &control,
            costate: &costate,
            time: &time,
            dynamics: &dynamics,
            running_cost: &energy,
            terminal_cost: None,
            free_terminal_state: &[false, false],
            free_terminal_time: false,
        };
        let conditions = problem.derive(PontryaginLimits::default()).unwrap();
        assert_eq!(
            conditions.hamiltonian,
            Expr::add([
                energy.clone(),
                Expr::mul([px.clone(), v.clone()]),
                Expr::mul([pv.clone(), u.clone()])
            ])
        );
        assert_eq!(conditions.costate_rhs, [0.into(), neg(px.clone())]);
        assert_eq!(conditions.terminal_costate, [None, None]);
        let ControlCondition::Stationary(solution) = conditions.control else {
            panic!("expected the minimum-energy interior law u = -p_velocity");
        };
        assert_eq!(solution[(0, 0)], neg(pv.clone()));
        let position = Expr::add([
            Expr::mul([3.into(), Expr::pow(t.clone(), 2).unwrap()]),
            Expr::mul([(-2).into(), Expr::pow(t.clone(), 3).unwrap()]),
        ]);
        let velocity = differentiate(&position, &time).unwrap();
        for (state_component, target) in [(&position, 1), (&velocity, 0)] {
            assert_eq!(specialize(state_component, [(&time, 0.into())]), 0.into());
            assert_eq!(
                specialize(state_component, [(&time, 1.into())]),
                target.into()
            );
        }
        let pv_along_arc = Expr::add([Expr::mul([12.into(), t.clone()]), (-6).into()]);
        let u_along_arc = specialize(&solution[(0, 0)], [(&costate[1], pv_along_arc)]);
        let acceleration = differentiate(&velocity, &time).unwrap();
        assert!(
            Polynomial::from_expr(&Expr::add([acceleration, neg(u_along_arc)]))
                .unwrap()
                .is_zero()
        );

        let duration = Expr::integer(1);
        let conditions = PontryaginProblem {
            running_cost: &duration,
            free_terminal_time: true,
            ..problem
        }
        .derive(PontryaginLimits::default())
        .unwrap();
        assert_eq!(
            conditions.stationarity.as_slice(),
            std::slice::from_ref(&pv)
        );
        let ControlCondition::Switching {
            singular_derivatives,
        } = conditions.control
        else {
            panic!("expected the minimum-time switching function p_velocity");
        };
        assert_eq!(singular_derivatives, [vec![neg(px.clone()), 0.into()]]);
        let switching = Expr::add([t.clone(), (-1).into()]);
        let residual = conditions.terminal_time_residual.unwrap();
        for (velocity, input, sample, endpoint) in [
            (
                t.clone(),
                1,
                Expr::rational(1, 2).unwrap(),
                ControlEndpoint::Upper,
            ),
            (
                Expr::add([2.into(), neg(t)]),
                -1,
                Expr::rational(3, 2).unwrap(),
                ControlEndpoint::Lower,
            ),
        ] {
            let signed_value = specialize(&switching, [(&time, sample)]);
            let sign = signed_value.as_rational().unwrap().cmp(&Default::default());
            assert_eq!(ControlEndpoint::minimizing_for(sign), Some(endpoint));
            let value = specialize(
                &residual,
                [
                    (&state[1], velocity),
                    (&control[0], input.into()),
                    (&costate[0], (-1).into()),
                    (&costate[1], switching.clone()),
                ],
            );
            assert!(
                Polynomial::from_expr(&value).unwrap().is_zero(),
                "minimum-time rest-to-rest arc must have H = 0: {value}"
            );
        }
        assert_eq!(ControlEndpoint::minimizing_for(Ordering::Equal), None);
    }

    #[test]
    fn singular_derivatives_stop_when_control_appears_and_budget_is_enforced() {
        let state = [Symbol::new("x")];
        let control = [Symbol::new("u")];
        let costate = [Symbol::new("p")];
        let time = Symbol::new("t");
        let [x, u, p] = [&state[0], &control[0], &costate[0]].map(Expr::from);
        let dynamics = [u.clone()];
        let running_cost = Expr::pow(x.clone(), 2).unwrap();
        let problem = PontryaginProblem {
            state: &state,
            control: &control,
            costate: &costate,
            time: &time,
            dynamics: &dynamics,
            running_cost: &running_cost,
            terminal_cost: None,
            free_terminal_state: &[true],
            free_terminal_time: false,
        };
        let limits = PontryaginLimits::default();
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(
                problem.derive(PontryaginLimits::unbounded()),
                Err(PontryaginError::Cancelled(_))
            ));
        });
        assert_eq!(
            problem.derive(PontryaginLimits::unbounded()),
            problem.derive(limits)
        );
        for (limits, expected) in [
            (
                limits,
                vec![x.clone(), u]
                    .into_iter()
                    .map(|e| Expr::mul([(-2).into(), e]))
                    .collect(),
            ),
            (
                limits.with_max_singular_derivatives(1),
                vec![Expr::mul([(-2).into(), x])],
            ),
        ] {
            let conditions = problem.derive(limits).unwrap();
            assert_eq!(conditions.terminal_costate, [Some(0.into())]);
            assert_eq!(conditions.stationarity.as_slice(), std::slice::from_ref(&p));
            assert_eq!(
                conditions.control,
                ControlCondition::Switching {
                    singular_derivatives: vec![expected]
                }
            );
        }
        assert_eq!(
            problem.derive(limits.with_max_symbolic_work(0)),
            Err(PontryaginError::WorkLimit(0))
        );
        assert_eq!(
            problem.derive(limits.with_max_expression_nodes(1)),
            Err(PontryaginError::ExpressionLimit(1))
        );
        assert_eq!(
            PontryaginProblem {
                free_terminal_state: &[],
                ..problem
            }
            .derive(limits),
            Err(PontryaginError::Dimensions)
        );
        assert_eq!(
            PontryaginProblem {
                costate: &control,
                ..problem
            }
            .derive(limits),
            Err(PontryaginError::InvalidSymbol(control[0].clone()))
        );
        assert_eq!(
            PontryaginProblem {
                terminal_cost: Some(&dynamics[0]),
                ..problem
            }
            .derive(limits),
            Err(PontryaginError::InvalidSymbol(control[0].clone()))
        );
    }

    #[test]
    fn affine_stationary_control_retains_a_symbolic_pivot_condition() {
        let [x, u, p, gain, time] = ["x", "u", "p", "r", "t"].map(Symbol::new);
        let [u_expr, r_expr] = [&u, &gain].map(Expr::from);
        let running_cost = Expr::mul([
            Expr::rational(1, 2).unwrap(),
            r_expr.clone(),
            Expr::pow(u_expr.clone(), 2).unwrap(),
        ]);
        let result = PontryaginProblem {
            state: &[x],
            control: &[u],
            costate: std::slice::from_ref(&p),
            time: &time,
            dynamics: &[u_expr],
            running_cost: &running_cost,
            terminal_cost: None,
            free_terminal_state: &[false],
            free_terminal_time: false,
        }
        .derive(PontryaginLimits::default())
        .unwrap();
        let ControlCondition::Stationary(solution) = result.control else {
            panic!("expected a unique stationary control when r ≠ 0");
        };
        assert_eq!(
            solution[(0, 0)].without_conditions(),
            Expr::mul([
                (-1).into(),
                p.into(),
                Expr::pow(r_expr.clone(), -1).unwrap()
            ])
            .without_conditions()
        );
        assert_eq!(
            solution.domain_conditions(),
            [DomainCondition::NonZero(r_expr)]
        );
    }

    #[test]
    fn stationarity_distinguishes_rank_deficiency_and_control_domains() {
        let [x, u, w, p, time] = ["x", "u", "w", "p", "t"].map(Symbol::new);
        let square = Expr::pow(Expr::from(&u), 2).unwrap();
        let linear = Expr::add([square.clone(), Expr::from(&w)]);
        let restricted = square.with_domain_condition(DomainCondition::NonZero(Expr::from(&u)));
        let quartic = Expr::pow(Expr::from(&u), 4).unwrap();
        let state = [x];
        let control = [u, w];
        let costate = [p];
        for (running_cost, expected) in [
            (&square, ControlCondition::Underdetermined),
            (&linear, ControlCondition::Inconsistent),
            (&quartic, ControlCondition::General),
            (&restricted, ControlCondition::General),
        ] {
            let result = PontryaginProblem {
                state: &state,
                control: &control,
                costate: &costate,
                time: &time,
                dynamics: &[0.into()],
                running_cost,
                terminal_cost: None,
                free_terminal_state: &[false],
                free_terminal_time: false,
            }
            .derive(PontryaginLimits::default())
            .unwrap();
            assert_eq!(result.control, expected);
        }
    }

    fn specialize<const N: usize>(expr: &Expr, values: [(&Symbol, Expr); N]) -> Expr {
        let values = values
            .into_iter()
            .map(|(symbol, value)| (symbol.clone(), value))
            .collect();
        substitute_symbols(expr, &values, |name, args| Ok(Expr::apply(name, args))).unwrap()
    }
}
