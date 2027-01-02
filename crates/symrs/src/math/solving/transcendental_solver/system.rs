//! Triangular systems as guarded tuples of finite and integer-indexed solutions.

use std::collections::{BTreeSet, HashMap, HashSet};

use symrs_core::{DomainCondition, Expr, ExprError, Symbol, check_cancelled, substitute};

use super::{
    SetDomain, SolveResult, SymbolicSet, TranscendentalSolveError, condition_operands, solveset,
};

/// Solves a square triangular system over a common scalar domain.
///
/// Each equation has the same interpretation as in [`solveset`]. The elements
/// of the returned set are `Tuple` applications in the caller’s variable order.
/// An integer index is shared by every coordinate derived from the same root;
/// independent choices bind distinct indices. Conditions restrict whole tuples.
///
/// # Errors
/// Rejects non-triangular inputs and propagates scalar solver errors. If any
/// surviving fiber cannot be enumerated as points or integer images, returns
/// [`TranscendentalSolveError::UndeterminedDomain`] rather than a partial set.
pub fn solve_triangular_system(
    equations: &[Expr],
    variables: &[Symbol],
    domain: SetDomain,
) -> SolveResult {
    let order = triangular_order(equations, variables)?;
    let guards = schedule_guards(equations, variables, &order)?;
    let reserved = equations
        .iter()
        .flat_map(Expr::free_symbols_iter)
        .cloned()
        .collect();
    let mut branches = vec![Branch::default()];
    for ((row, column), conditions) in order.into_iter().zip(guards) {
        check_cancelled()?;
        let pivot = equations[row]
            .without_conditions()
            .with_conditions(conditions);
        let variable = &variables[column];
        let mut next = Vec::new();
        for branch in branches {
            check_cancelled()?;
            let Some(equation) = specialize(&pivot, &branch.values)? else {
                continue;
            };
            let mut roots = solveset(&equation, variable, domain)?.into_families()?;
            let Some(last) = roots.pop() else { continue };
            // Move the existing assignment down a single-root chain without copying its prefix.
            for root in roots {
                check_cancelled()?;
                next.push(branch.clone().bind(variable, root, &reserved)?);
            }
            next.push(branch.bind(variable, last, &reserved)?);
        }
        if next.is_empty() {
            return Ok(SymbolicSet::Empty);
        }
        branches = next;
    }
    let mut solutions = Vec::with_capacity(branches.len());
    for branch in branches {
        check_cancelled()?;
        let tuple = Expr::apply(
            "Tuple",
            variables
                .iter()
                .map(|v| branch.values[&Expr::from(v)].clone()),
        );
        solutions.push(SymbolicSet::integer_image(branch.params, tuple));
    }
    // Normalize the union once, not every growing prefix of a finite product.
    Ok(SymbolicSet::Union(solutions).union(SymbolicSet::Empty))
}

/// Returns `(equation index, variable index)` pivots in forward substitution order.
/// Only occurrences in equation values induce dependencies. Other symbols are
/// parameters, and a guard may constrain a variable solved by a later pivot.
///
/// # Errors
/// Returns [`TranscendentalSolveError::UnsupportedEquation`] for empty or
/// nonsquare systems, duplicate variables, or dependencies that cannot be
/// removed by successively choosing an equation with one unknown.
pub fn triangular_order(
    equations: &[Expr],
    variables: &[Symbol],
) -> Result<Vec<(usize, usize)>, TranscendentalSolveError> {
    check_cancelled()?;
    let invalid = TranscendentalSolveError::UnsupportedEquation;
    if equations.is_empty() || equations.len() != variables.len() {
        return Err(invalid);
    }
    let columns: HashMap<_, _> = variables.iter().zip(0_usize..).collect();
    if columns.len() != variables.len() {
        return Err(invalid);
    }
    let mut unknowns = Vec::with_capacity(equations.len());
    for equation in equations {
        check_cancelled()?;
        let mut pending = BTreeSet::new();
        for symbol in equation.without_conditions().free_symbols_iter() {
            check_cancelled()?;
            if let Some(&column) = columns.get(symbol) {
                pending.insert(column);
            }
        }
        unknowns.push(pending);
    }
    super::super::pivot_order(unknowns)?.ok_or(invalid)
}

// Move each source restriction to the first step where all its unknowns are bound.
// This also prunes excluded roots before they can make a later pivot degenerate.
fn schedule_guards(
    equations: &[Expr],
    variables: &[Symbol],
    order: &[(usize, usize)],
) -> Result<Vec<Vec<DomainCondition>>, TranscendentalSolveError> {
    let steps: HashMap<_, _> = order
        .iter()
        .map(|&(_, col)| &variables[col])
        .zip(0_usize..)
        .collect();
    let mut guards = vec![Vec::new(); equations.len()];
    // Structural imports can store a restriction on a child without lifting it to the root.
    let mut seen = HashSet::new();
    for condition in equations
        .iter()
        .flat_map(Expr::subexprs)
        .flat_map(Expr::domain_conditions)
    {
        check_cancelled()?;
        if !seen.insert(condition) {
            continue;
        }
        let step = condition_operands(condition)
            .iter()
            .flat_map(Expr::free_symbols_iter)
            .filter_map(|s| steps.get(s).copied())
            .max()
            .unwrap_or(0);
        guards[step].push(condition.clone());
    }
    Ok(guards)
}

fn specialize(
    equation: &Expr,
    values: &HashMap<Expr, Expr>,
) -> Result<Option<Expr>, TranscendentalSolveError> {
    match substitute(equation, values) {
        Ok(value) => Ok(Some(value)),
        Err(ExprError::Cancelled(error)) => Err(error.into()),
        Err(
            ExprError::ZeroDenominator
            | ExprError::UndefinedZeroPower
            | ExprError::NegativeBaseEvenDenominator,
        ) => Ok(None),
    }
}

#[derive(Clone, Default)]
struct Branch {
    values: HashMap<Expr, Expr>,
    params: Vec<Symbol>,
    next_index: usize,
}

impl Branch {
    fn bind(
        mut self,
        variable: &Symbol,
        (params, value): (Vec<Symbol>, Expr),
        reserved: &HashSet<Symbol>,
    ) -> Result<Self, TranscendentalSolveError> {
        // Scalar parameters are local binders. Rename them simultaneously,
        // including occurrences inside guards, before exposing the new value.
        let mut renaming = HashMap::new();
        for param in params {
            let fresh = loop {
                check_cancelled()?;
                let candidate = Symbol::new(format!("_n{}", self.next_index));
                self.next_index = self
                    .next_index
                    .checked_add(1)
                    .ok_or(TranscendentalSolveError::ResourceLimit)?;
                if !reserved.contains(&candidate) {
                    break candidate;
                }
            };
            if fresh != param {
                renaming.insert(Expr::from(param), Expr::from(&fresh));
            }
            self.params.push(fresh);
        }
        let value =
            specialize(&value, &renaming)?.ok_or(TranscendentalSolveError::UndeterminedDomain)?;
        self.values.insert(Expr::from(variable), value);
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::numeric::eval::evaluate_real_binary64;
    use symrs_core::{
        CancellationToken, ExactConstant, ExprView, int, rat, sym, with_cancellation,
    };

    fn xy() -> [Symbol; 2] {
        ["x", "y"].map(Symbol::new)
    }

    fn coordinates(tuple: &Expr) -> &[Expr] {
        let ExprView::Function { function, args } = tuple.view() else {
            panic!("expected a tuple: {tuple}")
        };
        assert_eq!(function.name(), "Tuple");
        args
    }

    #[test]
    fn exponential_fibers_follow_the_polynomial_roots_in_each_domain() {
        let y = sym("y");
        let equations = [Expr::apply("exp", [sym("x")]) - &y, &y * &y - 3 * &y + 2];
        assert_eq!(
            triangular_order(&equations, &xy()).unwrap(),
            [(1, 1), (0, 0)]
        );
        let log_two = Expr::apply("log", [int(2)]);
        let real = solve_triangular_system(&equations, &xy(), SetDomain::Reals).unwrap();
        assert_eq!(
            real,
            SymbolicSet::finite([
                Expr::apply("Tuple", [int(0), int(1)]),
                Expr::apply("Tuple", [log_two, int(2)]),
            ])
        );

        let complex = solve_triangular_system(&equations, &xy(), SetDomain::Complex).unwrap();
        let families = complex.into_families().unwrap();
        assert_eq!(families.len(), 2);
        let mut offsets = Vec::new();
        for (params, tuple) in families {
            assert_eq!(params.len(), 1);
            let values = coordinates(&tuple);
            let winding = Expr::mul([
                int(2),
                Expr::exact_constant(ExactConstant::Pi),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
                Expr::from(&params[0]),
            ]);
            offsets.push(Expr::apply(
                "Tuple",
                [&values[0] - winding, values[1].clone()],
            ));
        }
        assert_eq!(SymbolicSet::finite(offsets), real);
    }

    #[test]
    fn only_the_positive_half_has_real_sine_preimages() {
        let y = sym("y");
        let equations = [
            Expr::apply("Eq", [Expr::apply("sin", [sym("x")]) + &y, int(1)]),
            Expr::apply("Equal", [&y * &y, rat(1, 4).unwrap()]),
        ];
        let result = solve_triangular_system(&equations, &xy(), SetDomain::Reals).unwrap();
        let families = result.into_families().unwrap();
        assert_eq!(families.len(), 2);
        let mut phases = Vec::new();
        for (params, tuple) in families {
            assert_eq!(params.len(), 1);
            let values = coordinates(&tuple);
            assert_eq!(values[1], rat(1, 2).unwrap());
            for n in [-2, 0, 3] {
                let point = substitute(
                    &values[0],
                    &HashMap::from([(Expr::from(&params[0]), int(n))]),
                )
                .unwrap();
                let angle = evaluate_real_binary64(&point, &Default::default()).unwrap();
                assert!((angle.sin() - 0.5).abs() < 1e-12);
                if n == 0 {
                    phases.push(angle.cos().is_sign_positive());
                }
            }
        }
        assert_ne!(phases[0], phases[1]);
    }

    #[test]
    fn lambert_sheets_are_bound_in_the_joint_image() {
        let x = sym("x");
        let equations = [
            &x * Expr::apply("exp", [x.clone()]) - sym("y"),
            sym("y") - 1,
        ];
        let real = solve_triangular_system(&equations, &xy(), SetDomain::Reals).unwrap();
        assert_eq!(
            real,
            SymbolicSet::finite([Expr::apply(
                "Tuple",
                [Expr::apply("ProductLog", [int(1)]), int(1)]
            )])
        );
        let complex = solve_triangular_system(&equations, &xy(), SetDomain::Complex).unwrap();
        let SymbolicSet::ImageSet {
            param,
            expr,
            domain: SetDomain::Integers,
        } = complex
        else {
            panic!("expected all Lambert sheets")
        };
        let values = coordinates(&expr);
        assert_eq!(
            values[0].without_conditions(),
            Expr::apply("ProductLog", [Expr::from(&param), int(1)])
        );
        assert_eq!(values[1], int(1));
    }

    #[test]
    fn independent_periods_do_not_capture_guard_parameters_or_each_other() {
        let external = sym("_n0");
        let y = sym("y");
        let guard = DomainCondition::predicate("test.allowed", [y.clone(), external.clone()]);
        let equations = [
            Expr::apply("sin", [sym("x")]),
            Expr::apply("sin", [y]).with_domain_condition(guard),
        ];
        let result = solve_triangular_system(&equations, &xy(), SetDomain::Reals).unwrap();
        let SymbolicSet::MultiImageSet { params, expr } = result else {
            panic!("expected two independent periods")
        };
        assert_eq!(params.len(), 2);
        let values = coordinates(&expr);
        let pi = Expr::exact_constant(ExactConstant::Pi);
        for (i, p) in params.iter().enumerate() {
            assert_ne!(p.name(), "_n0");
            assert_eq!(values[i].without_conditions(), &pi * Expr::from(p));
            assert!(!values[i].contains_symbol(&params[1 - i]));
        }
        assert!(
            expr.domain_conditions()
                .contains(&DomainCondition::predicate(
                    "test.allowed",
                    [values[1].without_conditions(), external],
                ))
        );
    }

    #[test]
    fn nested_and_independent_complex_indices_are_renamed_simultaneously() {
        let equations = [
            Expr::apply("exp", [sym("x")]) - 1,
            Expr::apply("exp", [Expr::apply("exp", [sym("y")])]) - 2,
        ];
        let result = solve_triangular_system(&equations, &xy(), SetDomain::Complex).unwrap();
        let SymbolicSet::MultiImageSet { params, expr } = result else {
            panic!("expected a three-dimensional image")
        };
        assert_eq!(params.len(), 3);
        let values = coordinates(&expr);
        assert_eq!(
            symrs_core::free_symbols(&values[0]),
            BTreeSet::from([params[0].clone()])
        );
        assert_eq!(
            symrs_core::free_symbols(&values[1]),
            BTreeSet::from([params[1].clone(), params[2].clone()])
        );
    }

    #[test]
    fn a_nonlinear_dependent_coordinate_shares_its_source_index() {
        let y = sym("y");
        let equations = [sym("x") - &y * &y, Expr::apply("sin", [y])];
        let result = solve_triangular_system(&equations, &xy(), SetDomain::Reals).unwrap();
        let SymbolicSet::ImageSet {
            param,
            expr,
            domain: SetDomain::Integers,
        } = result
        else {
            panic!("expected a single shared period")
        };
        let values = coordinates(&expr);
        assert!(
            values
                .iter()
                .all(|coordinate| coordinate.contains_symbol(&param))
        );
        for n in [-3, 0, 2] {
            let point = substitute(&expr, &HashMap::from([(Expr::from(&param), int(n))])).unwrap();
            let coordinates = coordinates(&point);
            let x = evaluate_real_binary64(&coordinates[0], &Default::default()).unwrap();
            let y = evaluate_real_binary64(&coordinates[1], &Default::default()).unwrap();
            assert!((y - n as f64 * std::f64::consts::PI).abs() < 1e-12);
            assert!((x - y * y).abs() < 1e-12, "n={n}: x={x}, y={y}");
        }
    }

    #[test]
    fn nonlinear_fibers_branch_and_preserve_requested_coordinate_order() {
        let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
        let equations = [z - &x * &x - &y, &y * &y - 1, &x * &x - 2 * &y - 2];
        let variables = ["z", "y", "x"].map(Symbol::new);
        let expected = SymbolicSet::finite(
            [[-1, -1, 0], [5, 1, -2], [5, 1, 2]].map(|row| Expr::apply("Tuple", row.map(int))),
        );
        for domain in [SetDomain::Reals, SetDomain::Complex] {
            assert_eq!(
                solve_triangular_system(&equations, &variables, domain).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn guards_referencing_later_variables_are_not_pivot_dependencies() {
        let x = sym("x");
        let y = sym("y");
        let restriction = DomainCondition::NonZero(&x - &y);
        let equations = [(&y - 1).with_domain_condition(restriction), &x * &x - &y];
        for domain in [SetDomain::Reals, SetDomain::Complex] {
            let result = solve_triangular_system(&equations, &xy(), domain).unwrap();
            assert_eq!(
                result,
                SymbolicSet::finite([Expr::apply("Tuple", [int(-1), int(1)])])
            );
        }
    }

    #[test]
    fn nested_guards_on_imported_subexpressions_still_restrict_the_tuple() {
        use symrs_core::{ExprStructure, FunctionSymbol};

        let guarded = sym("y").with_domain_condition(DomainCondition::NonZero(sym("x")));
        let imported = Expr::from_structure(
            ExprStructure::Function {
                function: FunctionSymbol::new("Eq"),
                args: vec![guarded, int(1)],
            },
            Vec::new(),
        )
        .unwrap();
        assert!(imported.domain_conditions().is_empty());
        let equations = [imported, sym("x") + sym("y") - 1];
        assert_eq!(
            solve_triangular_system(&equations, &xy(), SetDomain::Reals).unwrap(),
            SymbolicSet::Empty
        );
    }

    #[test]
    fn a_pole_discards_only_its_own_fiber() {
        let y = sym("y");
        let residual = sym("x") - Expr::pow(y.clone(), -1).unwrap();
        for first in [residual.clone(), residual.without_conditions()] {
            let equations = [first, &y * &y - &y];
            let result = solve_triangular_system(&equations, &xy(), SetDomain::Reals).unwrap();
            assert_eq!(
                result,
                SymbolicSet::finite([Expr::apply("Tuple", [int(1), int(1)])])
            );
        }
    }

    #[test]
    fn unresolved_continuous_fibers_are_not_silently_discarded() {
        let y = sym("y");
        let mut equations = [sym("x") * &y, &y * &y - &y];
        assert_eq!(
            solve_triangular_system(&equations, &xy(), SetDomain::Reals),
            Err(TranscendentalSolveError::UndeterminedDomain)
        );
        equations[0] = equations[0].with_domain_condition(DomainCondition::NonZero(y));
        let result = solve_triangular_system(&equations, &xy(), SetDomain::Reals).unwrap();
        assert_eq!(
            result,
            SymbolicSet::finite([Expr::apply("Tuple", [int(0), int(1)])])
        );
    }

    #[test]
    fn integer_domain_is_enforced_at_each_step() {
        let y = sym("y");
        let equations = [sym("x") - &y, 2 * &y * &y - 3 * &y + 1];
        let result = solve_triangular_system(&equations, &xy(), SetDomain::Integers).unwrap();
        assert_eq!(
            result,
            SymbolicSet::finite([Expr::apply("Tuple", [int(1), int(1)])])
        );
        let impossible = [2 * sym("x") - &y, y - 1];
        assert_eq!(
            solve_triangular_system(&impossible, &xy(), SetDomain::Integers).unwrap(),
            SymbolicSet::Empty
        );
    }

    #[test]
    fn cycles_duplicate_pivots_and_missing_unknowns_are_not_empty_sets() {
        let [x, y] = xy().map(Expr::from);
        let cycle = [&x + &y, &x - &y];
        let duplicate = [x.clone(), &x - 2];
        let guard_only = [
            x.clone(),
            int(1).with_domain_condition(DomainCondition::NonZero(y)),
        ];
        for equations in [&cycle[..], &duplicate, &guard_only, &[x]] {
            assert_eq!(
                solve_triangular_system(equations, &xy(), SetDomain::Reals),
                Err(TranscendentalSolveError::UnsupportedEquation)
            );
        }
        assert!(triangular_order(&cycle, &[Symbol::new("x"), Symbol::new("x")]).is_err());
        assert!(triangular_order(&[], &[]).is_err());
    }

    #[test]
    fn a_long_reverse_chain_is_iterative_and_cancellable() {
        let variables = (0..512)
            .map(|i| Symbol::new(format!("v{i}")))
            .collect::<Vec<_>>();
        let mut equations = variables
            .windows(2)
            .map(|pair| Expr::from(&pair[0]) - Expr::from(&pair[1]) - 1)
            .collect::<Vec<_>>();
        equations.push(Expr::from(variables.last().unwrap()) - 1);
        let result = solve_triangular_system(&equations, &variables, SetDomain::Reals).unwrap();
        assert_eq!(
            result,
            SymbolicSet::finite([Expr::apply("Tuple", (1..=512).rev().map(int))])
        );
        let token = CancellationToken::new();
        token.cancel();
        with_cancellation(&token, || {
            assert!(matches!(
                solve_triangular_system(&equations, &variables, SetDomain::Reals),
                Err(TranscendentalSolveError::Cancelled(_))
            ));
        });
    }
}
