//! Exact elimination of the scalar hexagon equations in a fixed associator gauge.

use num_rational::BigRational;
use std::collections::{BTreeMap, HashMap};
use symrs_algebra::{
    GroebnerBasis, GroebnerBasisError, GroebnerLimits, Polynomial, PolynomialError,
    PolynomialUtilityOutcome, coefficient_in_variable, polynomial_in_variable,
};
use symrs_core::{Expr, Symbol, traversal::substitute_symbols};

use super::{BraidedCategory, RSymbolKey, RSymbols, hexagon::hexagon_equations, inverse, phase};
use crate::topological_order::error::{Result, TopologicalOrderError, TopologicalOrderLimits};
use crate::topological_order::fusion::{
    FusionCategory, expr_conj, expr_simplify, expr_zero_status, phase_argument,
};

const MAX_BRANCHES: usize = 4096;

/// Enumerates all invertible braidings for the supplied fixed associator.
///
/// Uses lexicographic Gröbner elimination over rational coefficients and direct triangular
/// elimination over supported exact algebraic coefficients. Every branch is either excluded by
/// an exact contradiction or enumerated by a fully solved univariate equation. If no such
/// eliminant is available, this returns an error rather than a partial solution list.
pub fn solve_hexagon(
    category: &FusionCategory,
    limits: TopologicalOrderLimits,
) -> Result<Vec<BraidedCategory>> {
    let ring = category.ring();
    enforce_bound("rank", ring.rank(), limits.max_rank)?;
    if !ring.is_commutative() {
        return Ok(Vec::new());
    }
    let variables: BTreeMap<_, _> = ring
        .admissible_triples()
        .into_iter()
        .filter(|&(a, b, _)| a != 0 && b != 0)
        .map(|(a, b, c)| {
            (
                RSymbolKey { a, b, c },
                Symbol::new(format!("hexagon_R_{a}_{b}_{c}")),
            )
        })
        .collect();
    let backend_limits = GroebnerLimits::default();
    enforce_bound(
        "hexagon_variables",
        variables.len(),
        backend_limits.max_variables,
    )?;
    validate_associator(category)?;
    let equations = collect_equations(category, &variables, limits, backend_limits)?;
    let equations = elimination_equations(equations, limits, backend_limits)?;
    let mut search = Search {
        category,
        variables: &variables,
        limits,
        branches: 0,
        solutions: Vec::new(),
    };
    search.visit(&equations, &mut HashMap::new())?;
    Ok(search.solutions)
}

fn validate_associator(category: &FusionCategory) -> Result<()> {
    let rank = category.ring().rank();
    let mut checked = Vec::new();
    for a in 0..rank {
        for b in 0..rank {
            for c in 0..rank {
                for d in 0..rank {
                    for f in category.f_matrix(a, b, c, d)?.entries().iter().flatten() {
                        if !checked.contains(f) {
                            if f.free_symbols_iter().next().is_some()
                                || expr_zero_status(f).is_none()
                            {
                                return Err(unsolvable(
                                    "hexagon associator coefficients are not supported exact scalars",
                                ));
                            }
                            checked.push(f.clone());
                        }
                    }
                }
            }
        }
    }
    if let Some(failure) = category.verify_pentagon()?.residuals().first() {
        return Err(TopologicalOrderError::InvalidFSymbol {
            detail: format!(
                "pentagon fails at {:?}: {}",
                failure.indices(),
                failure.residual()
            ),
        });
    }
    Ok(())
}

fn collect_equations(
    category: &FusionCategory,
    variables: &BTreeMap<RSymbolKey, Symbol>,
    limits: TopologicalOrderLimits,
    backend_limits: GroebnerLimits,
) -> Result<Vec<Expr>> {
    let mut equations = Vec::new();
    hexagon_equations(
        category,
        |key| {
            if key.a == 0 || key.b == 0 {
                Expr::integer(1)
            } else {
                Expr::from(&variables[&key])
            }
        },
        |_, _, residual| {
            let conditions =
                Expr::integer(0).with_conditions(residual.domain_conditions().iter().cloned());
            if !zero(&conditions)? {
                return Err(unsolvable(
                    "hexagon coefficient domain could not be certified",
                ));
            }
            let residual = residual.without_conditions();
            if !residual.is_zero() && !equations.contains(&residual) {
                enforce_bound(
                    "hexagon_equations",
                    equations.len() + 1,
                    backend_limits.max_generators,
                )?;
                equations.push(residual);
            }
            Ok(())
        },
    )?;
    if limits.max_groebner_degree < 2 && !variables.is_empty() {
        enforce_bound("groebner_degree", 2, limits.max_groebner_degree)?;
    }
    Ok(equations)
}

fn elimination_equations(
    equations: Vec<Expr>,
    limits: TopologicalOrderLimits,
    backend_limits: GroebnerLimits,
) -> Result<Vec<Expr>> {
    let rational = equations
        .iter()
        .map(Polynomial::from_expr)
        .collect::<std::result::Result<Vec<_>, _>>();
    let generators = match rational {
        Ok(generators) => generators,
        Err(PolynomialError::UnsupportedExpression(_)) => {
            enforce_bound("groebner_basis", equations.len(), limits.max_groebner_basis)?;
            return Ok(equations);
        }
        Err(error) => return Err(algebra_failure(error)),
    };
    let basis =
        GroebnerBasis::compute_with_limits(generators, backend_limits).map_err(groebner_failure)?;
    enforce_bound("groebner_basis", basis.len(), limits.max_groebner_basis)?;
    basis.map_polynomials(|poly| {
        let degree = poly
            .terms()
            .map(|(powers, _)| powers.iter().map(|&p| p as usize).sum())
            .max()
            .unwrap_or(0);
        enforce_bound("groebner_degree", degree, limits.max_groebner_degree)?;
        Ok(poly.to_expr())
    })
}

struct Search<'a> {
    category: &'a FusionCategory,
    variables: &'a BTreeMap<RSymbolKey, Symbol>,
    limits: TopologicalOrderLimits,
    branches: usize,
    solutions: Vec<BraidedCategory>,
}

impl Search<'_> {
    fn visit(&mut self, equations: &[Expr], assigned: &mut HashMap<Symbol, Expr>) -> Result<()> {
        self.branches += 1;
        enforce_bound("hexagon_branches", self.branches, MAX_BRANCHES)?;
        let mut next = None;
        let mut residuals = Vec::new();
        for equation in equations {
            let mut symbols = equation.free_symbols_iter();
            let Some(variable) = symbols.next() else {
                if !zero(equation)? {
                    return Ok(());
                }
                continue;
            };
            if symbols.all(|other| other == variable) {
                let coefficients = coefficients(equation, variable, self.limits)?;
                match coefficients.as_slice() {
                    [] => continue,
                    [_] => return Ok(()),
                    _ if next
                        .as_ref()
                        .is_none_or(|(_, roots): &(&Symbol, Vec<Expr>)| roots.len() > 1) =>
                    {
                        if let Some(roots) =
                            univariate_roots(&coefficients, self.limits.max_groebner_degree)?
                            && next.as_ref().is_none_or(|(_, old)| roots.len() < old.len())
                        {
                            next = Some((variable, roots));
                        }
                    }
                    _ => {}
                }
            }
            residuals.push(equation);
        }
        if assigned.len() == self.variables.len() {
            let symbols: RSymbols = self
                .variables
                .iter()
                .map(|(&key, var)| (key, assigned[var].clone()))
                .collect();
            let braided = BraidedCategory::new(self.category.clone(), symbols)?;
            if !braided.verify_hexagon()?.is_valid() {
                return Err(unsolvable(
                    "a lifted branch could not be certified against the original hexagons",
                ));
            }
            self.solutions.push(braided);
            return Ok(());
        }
        let (variable, roots) = next.ok_or_else(|| {
            unsolvable("hexagons have no supported univariate eliminant on a remaining branch")
        })?;
        for root in roots {
            if zero(&root)? {
                continue;
            }
            let substitution = HashMap::from([(variable.clone(), root.clone())]);
            let specialized = residuals
                .iter()
                .map(|equation| {
                    substitute_symbols(equation, &substitution, |name, args| {
                        Ok(Expr::apply(name, args))
                    })
                    .map_err(algebra_failure)
                })
                .collect::<Result<Vec<_>>>()?;
            assigned.insert(variable.clone(), root);
            self.visit(&specialized, assigned)?;
            assigned.remove(variable);
        }
        Ok(())
    }
}

fn coefficients(
    equation: &Expr,
    variable: &Symbol,
    limits: TopologicalOrderLimits,
) -> Result<Vec<Expr>> {
    let PolynomialUtilityOutcome::Value(degree) = polynomial_in_variable(equation, variable) else {
        return Err(unsolvable(
            "hexagon residual is not polynomial in its braiding coefficient",
        ));
    };
    let Some(degree) = degree else {
        return Ok(Vec::new());
    };
    enforce_bound(
        "groebner_degree",
        degree as usize,
        limits.max_groebner_degree,
    )?;
    let mut values = (0..=degree)
        .map(|d| {
            let PolynomialUtilityOutcome::Value(coefficient) =
                coefficient_in_variable(equation, variable, d)
            else {
                return Err(unsolvable(
                    "could not extract a hexagon polynomial coefficient",
                ));
            };
            if zero(&coefficient)? {
                Ok(Expr::integer(0))
            } else {
                Ok(expr_simplify(&coefficient))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    values.truncate(
        values
            .iter()
            .rposition(|value| !value.is_zero())
            .map_or(0, |i| i + 1),
    );
    Ok(values)
}

fn univariate_roots(coefficients: &[Expr], max_degree: usize) -> Result<Option<Vec<Expr>>> {
    let (leading, lower) = coefficients.split_last().expect("nonconstant eliminant");
    let inverse_leading = inverse(leading)?;
    let constant = canonical_scalar(-&lower[0] * &inverse_leading);
    if lower[1..].iter().all(Expr::is_zero)
        && let Some(angle) = phase_argument(&constant)
    {
        // `phase_argument` is measured in π, whereas `phase` is measured in full turns.
        let turn_denominator = angle.denom() * 2u8;
        return Ok(Some(
            (0..lower.len())
                .map(|k| {
                    phase(
                        angle.numer() + &turn_denominator * k,
                        &turn_denominator * lower.len(),
                    )
                })
                .collect(),
        ));
    }
    match lower {
        [_] => Ok(Some(vec![constant])),
        [_, linear] => {
            let half = Expr::from(BigRational::new(1.into(), 2.into()));
            let linear = expr_simplify(&(-linear * inverse_leading));
            if let Some(roots) = cyclotomic_quadratic(&constant, &linear, max_degree) {
                return Ok(Some(roots));
            }
            let center = expr_simplify(&(linear * &half));
            let radicand = expr_simplify(&(&center * &center + constant));
            if zero(&radicand)? {
                return Ok(Some(vec![center]));
            }
            let offset = complex_sqrt(&radicand)?;
            Ok(Some(vec![
                expr_simplify(&(&center + &offset)),
                expr_simplify(&(center - offset)),
            ]))
        }
        _ => Ok(None),
    }
}

fn canonical_scalar(value: Expr) -> Expr {
    if let Some(angle) = phase_argument(&value) {
        phase(angle.numer().clone(), angle.denom() * 2u8)
    } else {
        expr_simplify(&value)
    }
}

fn cyclotomic_quadratic(constant: &Expr, linear: &Expr, max_order: usize) -> Option<Vec<Expr>> {
    if constant.is_zero() {
        return None;
    }
    // Reduce x^n modulo x² − linear·x − constant in the basis (1, x).
    // If the remainder is one, the quadratic divides x^n − 1 and has two distinct phase roots.
    let one = Expr::integer(1);
    let (mut scalar, mut coefficient) = (one.clone(), Expr::integer(0));
    for order in 1..=max_order.min(16) {
        (scalar, coefficient) = (
            expr_simplify(&(&coefficient * constant)),
            expr_simplify(&(scalar + &coefficient * linear)),
        );
        if expr_zero_status(&coefficient) == Some(true)
            && expr_zero_status(&(&scalar - &one)) == Some(true)
        {
            let roots: Vec<_> = (0..order)
                .map(|k| phase(k, order))
                .filter(|candidate| {
                    expr_zero_status(&(candidate * candidate - linear * candidate - constant))
                        == Some(true)
                })
                .collect();
            return (roots.len() == 2).then_some(roots);
        }
    }
    None
}

fn complex_sqrt(value: &Expr) -> Result<Expr> {
    let half = Expr::from(BigRational::new(1.into(), 2.into()));
    let sqrt = |arg| {
        Expr::pow_rational(arg, BigRational::new(1.into(), 2.into())).map_err(algebra_failure)
    };
    let conjugate = expr_conj(value);
    let real = expr_simplify(&((value + &conjugate) * &half));
    let imag = expr_simplify(&((value - &conjugate) * &half * phase(-1, 4)));
    let norm = sqrt(expr_simplify(&(&real * &real + &imag * &imag)))?;
    let real_square = expr_simplify(&((&norm + &real) * &half));
    if zero(&real_square)? {
        Ok(phase(1, 4) * sqrt((norm - real) * half)?)
    } else {
        let u = sqrt(real_square)?;
        let v = imag * half * inverse(&u)?;
        Ok(expr_simplify(&(u + phase(1, 4) * v)))
    }
}

fn zero(value: &Expr) -> Result<bool> {
    expr_zero_status(value).ok_or_else(|| TopologicalOrderError::SolverUnsolvable {
        detail: format!("could not certify whether the hexagon coefficient {value} vanishes"),
    })
}

fn enforce_bound(resource: &'static str, used: usize, limit: usize) -> Result<()> {
    if used > limit {
        Err(TopologicalOrderError::LimitExceeded { resource, limit })
    } else {
        Ok(())
    }
}

fn groebner_failure(error: GroebnerBasisError) -> TopologicalOrderError {
    match error {
        GroebnerBasisError::ResourceLimit { limit, .. } => TopologicalOrderError::LimitExceeded {
            resource: "groebner_work",
            limit: usize::try_from(limit).unwrap_or(usize::MAX),
        },
        other => algebra_failure(other),
    }
}

fn algebra_failure(error: impl std::fmt::Display) -> TopologicalOrderError {
    TopologicalOrderError::AlgebraFailure {
        detail: error.to_string(),
    }
}

fn unsolvable(detail: &str) -> TopologicalOrderError {
    TopologicalOrderError::SolverUnsolvable {
        detail: detail.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topological_order::fusion::{FSymbolKey, zn_category, zn_fusion_ring};

    #[test]
    fn refuses_unsupported_associator_coefficients() {
        let category = FusionCategory::new(
            zn_fusion_ring(2).unwrap(),
            BTreeMap::from([(
                FSymbolKey {
                    a: 1,
                    b: 1,
                    c: 1,
                    d: 1,
                    e: 0,
                    f: 0,
                },
                Expr::symbol("hexagon_R_1_1_0"),
            )]),
        )
        .unwrap();
        assert!(matches!(
            solve_hexagon(&category, TopologicalOrderLimits::default()),
            Err(TopologicalOrderError::SolverUnsolvable { .. }),
        ));
    }

    #[test]
    fn eliminates_hexagons_over_the_galois_fibonacci_associator() {
        use crate::topological_order::fusion::{fibonacci_ring, solve_pentagon};

        let limits = TopologicalOrderLimits::default();
        let category = solve_pentagon(&fibonacci_ring().unwrap(), limits)
            .unwrap()
            .into_iter()
            .find(|f| !f.verify_unitarity().unwrap().is_valid())
            .unwrap();
        let solutions = solve_hexagon(&category, limits).unwrap();
        assert_eq!(solutions.len(), 2);
        for turn in [-1, 1] {
            let expected = phase(turn, 10);
            assert!(
                solutions.iter().any(|b| {
                    expr_zero_status(&(b.r_symbol(1, 1, 1) - &expected)) == Some(true)
                })
            );
        }
    }

    #[test]
    fn enforces_rank_and_elimination_limits() {
        let category = zn_category(3).unwrap();
        let defaults = TopologicalOrderLimits::default();
        for (limits, resource, limit) in [
            (defaults.with_max_rank(2), "rank", 2),
            (defaults.with_max_groebner_degree(2), "groebner_degree", 2),
            (defaults.with_max_groebner_basis(0), "groebner_basis", 0),
        ] {
            assert_eq!(
                solve_hexagon(&category, limits),
                Err(TopologicalOrderError::LimitExceeded { resource, limit }),
            );
        }
    }
}
