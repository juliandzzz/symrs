//! Prime-field elimination. Split only on actual roots in F_p, never its algebraic closure.

use std::{collections::BTreeMap, num::NonZeroU32};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::{
    CompactPoly, GroebnerBasis, GroebnerLimits, ModuleIdealLimits, Monomial, MonomialOrder,
    PackedMonomial, Polynomial, PolynomialIdeal, PrimePool, SmallInt, Zp64,
    commutative::HilbertLimits, finite_field::prime_field_roots,
};
use symrs_core::{DomainCondition, Expr, Symbol, check_cancelled};

use super::{SolutionBranch, SolutionValue, SolveError, SolveResult, failure};

pub(super) fn solve(
    system: &[Polynomial],
    inequations: &[Polynomial],
    variables: &[Symbol],
    field: Zp64,
) -> SolveResult<Vec<SolutionBranch>> {
    check_cancelled()?;
    let pool = PrimePool::new(&[field.characteristic()]).expect("Zp64 has prime characteristic");
    let mut pending = vec![Fiber {
        equations: basis(system.iter().cloned(), &pool)?,
        guards: inequations
            .iter()
            .map(|p| function_image(p, field))
            .collect::<SolveResult<_>>()?,
        values: BTreeMap::new(),
    }];
    let mut branches = Vec::new();
    while let Some(mut fiber) = pending.pop() {
        check_cancelled()?;
        if fiber.guards.iter().any(Polynomial::is_zero) {
            continue;
        }
        fiber.guards.retain(|p| !p.variables().is_empty());
        fiber.equations.retain(|p| !p.is_zero());
        if !fiber.equations.is_empty() && fiber.eliminant().is_none() {
            // A specialization preserves generators, not necessarily their leading ideal.
            if !fiber.guards.is_empty() {
                fiber.equations = saturated_basis(fiber.equations, &fiber.guards, &pool)?;
            } else if !fiber.values.is_empty() {
                fiber.equations = basis(fiber.equations, &pool)?;
            }
        }
        if fiber.equations.iter().any(|p| p.variables().is_empty()) {
            continue;
        }
        let Some(index) = fiber.eliminant() else {
            branches.push(fiber.into_branch(variables)?);
            continue;
        };
        let equation = fiber.equations.swap_remove(index);
        let variable = &equation.variables()[0];
        for root in roots(&equation, field)?.into_iter().rev() {
            check_cancelled()?;
            pending.push(fiber.at(variable, root, field)?);
        }
    }
    Ok(branches)
}

struct Fiber {
    equations: Vec<Polynomial>,
    guards: Vec<Polynomial>,
    values: BTreeMap<Symbol, u64>,
}

impl Fiber {
    fn eliminant(&self) -> Option<usize> {
        self.equations
            .iter()
            .enumerate()
            .filter(|(_, p)| p.variables().len() == 1)
            .min_by_key(|(_, p)| degree(p))
            .map(|(index, _)| index)
    }

    fn at(&self, variable: &Symbol, root: u64, field: Zp64) -> SolveResult<Self> {
        let specialize = |p: &Polynomial| {
            let Ok(axis) = p.variables().binary_search(variable) else {
                return Ok(p.clone());
            };
            project(p, field, |powers| {
                field.pow(root, u64::from(std::mem::take(&mut powers[axis])))
            })
        };
        let mut values = self.values.clone();
        values.insert(variable.clone(), root);
        Ok(Self {
            equations: self
                .equations
                .iter()
                .map(specialize)
                .collect::<SolveResult<_>>()?,
            guards: self
                .guards
                .iter()
                .map(specialize)
                .collect::<SolveResult<_>>()?,
            values,
        })
    }

    fn into_branch(self, variables: &[Symbol]) -> SolveResult<SolutionBranch> {
        let mut assignments = Vec::new();
        let mut remaining = Vec::new();
        for variable in variables {
            match self.values.get(variable) {
                Some(&value) => assignments.push((
                    variable.clone(),
                    SolutionValue::Expression(Expr::integer(value)),
                )),
                None => remaining.push(variable.clone()),
            }
        }
        let mut branch = SolutionBranch::point(assignments);
        branch.free_parameters = independent_parameters(remaining, &self.equations)?;
        branch.dimension = branch.free_parameters.len();
        branch.equations = self.equations;
        branch.conditions = self
            .guards
            .iter()
            .map(|g| DomainCondition::NonZero(g.to_expr()))
            .collect();
        Ok(branch)
    }
}

fn basis(
    generators: impl IntoIterator<Item = Polynomial>,
    pool: &PrimePool,
) -> SolveResult<Vec<Polynomial>> {
    let mut images = GroebnerBasis::modular_images(
        generators,
        MonomialOrder::Lex,
        GroebnerLimits::unbounded(),
        pool,
        0,
        NonZeroU32::MIN,
    )
    .map_err(failure)?;
    images
        .pop()
        .map(|(_, rows)| rows)
        .ok_or_else(undefined_coefficient)
}

fn undefined_coefficient() -> SolveError {
    SolveError::invalid("coefficient denominator vanishes in the requested prime field")
}

fn degree(univariate: &Polynomial) -> u32 {
    univariate.terms().next_back().expect("nonzero eliminant").0[0]
}

fn roots(univariate: &Polynomial, field: Zp64) -> SolveResult<Vec<u64>> {
    // Strip x^order and solve the deflated polynomial in x^stride before
    // allocating dense storage: a sparse power can span the full u32 range.
    let reduced;
    let polynomial = if u64::from(degree(univariate)) >= field.characteristic() {
        reduced = function_image(univariate, field)?;
        if reduced.is_zero() {
            // An identity on the entire field. These are outputs, not trial evaluations.
            return (0..field.characteristic())
                .map(|r| {
                    check_cancelled()?;
                    Ok(r)
                })
                .collect();
        }
        if reduced.variables().is_empty() {
            return Ok(Vec::new());
        }
        &reduced
    } else {
        univariate
    };
    let order = polynomial.terms().next().expect("nonzero polynomial").0[0];
    let stride = polynomial.terms().fold(0, |step, (powers, _)| {
        num_integer::gcd(step, powers[0] - order)
    });
    if stride == 0 {
        return Ok(vec![0]);
    }
    let length = usize::try_from(u64::from((degree(polynomial) - order) / stride) + 1)
        .map_err(SolveError::limit)?;
    let mut coefficients = Vec::new();
    coefficients
        .try_reserve_exact(length)
        .map_err(SolveError::limit)?;
    coefficients.resize(length, 0);
    for (powers, c) in polynomial.terms() {
        check_cancelled()?;
        coefficients[((powers[0] - order) / stride) as usize] =
            field.reduce_rational(c).ok_or_else(undefined_coefficient)?;
    }
    let mut roots = prime_field_roots(field, &coefficients).map_err(failure)?;
    if stride > 1 {
        roots = lift_powers(roots, u64::from(stride), field)?;
    }
    if order != 0 {
        roots.insert(0, 0);
    }
    Ok(roots)
}

// On the nonzero residues, x^s = a is soluble iff a^m = 1 for
// d = gcd(s, p-1), m = (p-1)/d. Then x^d = a^((s/d)^(-1) mod m).
fn lift_powers(values: Vec<u64>, stride: u64, field: Zp64) -> SolveResult<Vec<u64>> {
    let count = num_integer::gcd(stride, field.characteristic() - 1);
    let order = (field.characteristic() - 1) / count;
    let inverse =
        symrs_algebra::modular_inverse(&(stride / count).into(), &order.into()).map_err(failure)?;
    let exponent = u64::try_from(inverse).map_err(failure)?;
    let mut roots = Vec::new();
    for value in values {
        check_cancelled()?;
        if field.pow(value, order) != 1 {
            continue;
        }
        let target = field.pow(value, exponent);
        if count == 1 {
            roots.push(target);
            continue;
        }
        // The dense binomial now has exactly as many roots as its degree.
        let length = usize::try_from(count + 1).map_err(SolveError::limit)?;
        let mut binomial = Vec::new();
        binomial
            .try_reserve_exact(length)
            .map_err(SolveError::limit)?;
        binomial.resize(length, 0);
        binomial[0] = field.neg(target);
        binomial[length - 1] = 1;
        roots.extend(prime_field_roots(field, &binomial).map_err(failure)?);
    }
    roots.sort_unstable();
    Ok(roots)
}

fn function_image(polynomial: &Polynomial, field: Zp64) -> SolveResult<Polynomial> {
    // Reduce as functions, including at zero: x^p - x must never pass a guard.
    project(polynomial, field, |powers| {
        for e in powers.iter_mut().filter(|e| **e != 0) {
            *e = (1 + u64::from(*e - 1) % (field.characteristic() - 1)) as u32;
        }
        1
    })
}

fn project(
    p: &Polynomial,
    field: Zp64,
    map: impl Fn(&mut [u32]) -> u64,
) -> SolveResult<Polynomial> {
    let mut terms = BTreeMap::new();
    for (powers, c) in p.terms() {
        check_cancelled()?;
        let mut powers = powers.to_vec();
        let value = field.reduce_rational(c).ok_or_else(undefined_coefficient)?;
        let coefficient = field.mul(value, map(&mut powers));
        let slot = terms.entry(PackedMonomial::new(&powers)).or_default();
        *slot = field.add(*slot, coefficient);
    }
    let terms = terms
        .into_iter()
        .rev()
        .filter(|(_, c)| *c != 0)
        .map(|(m, c)| (m, SmallInt::from(BigInt::from(c))))
        .collect();
    Ok(
        CompactPoly::from_sorted_terms(p.variables().to_vec(), terms)
            .expect("ordered projection of a polynomial ring")
            .trim_unused_variables()
            .to_polynomial(),
    )
}

// Contract <I, t_i g_i - 1> in an auxiliary lex block. Separate inverses avoid
// expanding the product of the guards. Prefix the user names to preserve all
// symbol orders, including empty and NUL-prefixed names.
fn saturated_basis(
    equations: Vec<Polynomial>,
    guards: &[Polynomial],
    pool: &PrimePool,
) -> SolveResult<Vec<Polynomial>> {
    let rename = |mut p: Polynomial| {
        for v in &mut p.variables {
            *v = Symbol::new(format!("x{v}"));
        }
        p
    };
    let mut generators = equations.into_iter().map(rename).collect::<Vec<_>>();
    for (i, guard) in guards.iter().enumerate() {
        check_cancelled()?;
        let inverse = Symbol::new(format!("t{i}"));
        let mut equation = rename(guard.clone());
        equation.variables.insert(0, inverse);
        equation.terms = equation
            .terms
            .into_iter()
            .map(|(m, c)| (Monomial(std::iter::once(1).chain(m.0).collect()), c))
            .collect();
        equation.terms.insert(
            Monomial(vec![0; equation.variables.len()].into()),
            -BigRational::one(),
        );
        generators.push(equation);
    }
    let mut result = basis(generators, pool)?;
    result.retain(|p| {
        p.variables()
            .first()
            .is_none_or(|v| v.name().starts_with('x'))
    });
    for p in &mut result {
        for v in &mut p.variables {
            *v = Symbol::new(&v.name()[1..]);
        }
    }
    Ok(result)
}

// The radical of the monomial initial ideal is characteristic-independent.
// Dropping an axis is safe exactly when the projected supports retain the
// maximum independent-set size, including for non-equidimensional ideals.
fn independent_parameters(
    mut variables: Vec<Symbol>,
    equations: &[Polynomial],
) -> SolveResult<Vec<Symbol>> {
    if equations.is_empty() {
        return Ok(variables);
    }
    let mut initial = Vec::new();
    for row in equations {
        check_cancelled()?;
        let (head, _) = row.terms().next_back().expect("nonzero basis row");
        let support = row
            .variables()
            .iter()
            .zip(head)
            .filter(|(_, e)| **e != 0)
            .map(|(variable, _)| variable.clone())
            .collect::<Vec<_>>();
        let monomial = Monomial(vec![1; support.len()].into());
        initial.push(Polynomial {
            variables: support,
            terms: BTreeMap::from([(monomial, BigRational::one())]),
        });
    }
    let dimension = monomial_dimension(&initial, &variables)?;
    for candidate in variables.clone() {
        if variables.len() == dimension {
            break;
        }
        let projected = initial
            .iter()
            .filter(|p| !p.variables().contains(&candidate))
            .cloned()
            .collect::<Vec<_>>();
        if projected.len() == initial.len() {
            continue;
        }
        let others = variables
            .iter()
            .filter(|v| **v != candidate)
            .cloned()
            .collect::<Vec<_>>();
        if monomial_dimension(&projected, &others)? == dimension {
            variables = others;
            initial = projected;
        }
    }
    Ok(variables)
}

fn monomial_dimension(initial: &[Polynomial], ring: &[Symbol]) -> SolveResult<usize> {
    let ideal = PolynomialIdeal::new_with_limits(
        initial.iter().cloned(),
        ring.iter().cloned(),
        ModuleIdealLimits::unbounded(),
    )
    .map_err(failure)?;
    ideal
        .krull_dimension_with_limits(HilbertLimits::unbounded())
        .map_err(failure)?
        .ok_or_else(|| SolveError::invalid("unit ideal in a nonempty finite-field family"))
}

#[cfg(test)]
mod tests {
    use super::super::{Completeness, SolveDomain, solve_in_domain};
    use super::*;
    use crate::parse_expr;

    fn polynomial(text: &str) -> Polynomial {
        Polynomial::from_expr(&parse_expr(text).unwrap()).unwrap()
    }

    fn points(branches: &[SolutionBranch], variables: &[Symbol]) -> Vec<Vec<u64>> {
        let mut rows = Vec::new();
        for branch in branches {
            assert_eq!(branch.dimension, 0);
            assert_eq!(branch.completeness, Completeness::Complete);
            assert!(branch.conditions.is_empty() && branch.equations.is_empty());
            assert!(branch.free_parameters.is_empty());
            assert_eq!(branch.assignments.len(), variables.len());
            let mut row = Vec::new();
            for ((symbol, value), expected) in branch.assignments.iter().zip(variables) {
                assert_eq!(symbol, expected);
                let SolutionValue::Expression(expr) = value else {
                    panic!("expected a residue")
                };
                let residue = expr.as_rational().unwrap();
                assert!(residue.is_integer());
                row.push(u64::try_from(residue.to_integer()).unwrap());
            }
            rows.push(row);
        }
        rows.sort_unstable();
        rows
    }

    #[test]
    fn coupled_fibers_filter_guards_over_a_full_width_prime() {
        let p = 18_446_744_073_709_551_557;
        let field = Zp64::new(p).unwrap();
        let variables = ["z", "y", "x"].map(Symbol::new);
        let system = ["x+y-7", "x*y-12", "z+x*y"].map(polynomial);
        let result = solve(&system, &[], &variables, field).unwrap();
        assert_eq!(
            points(&result, &variables),
            [vec![p - 12, 3, 4], vec![p - 12, 4, 3]]
        );
        let guard = polynomial(&format!("x+{}", p - 3));
        let guarded = solve(&system, &[guard], &variables, field).unwrap();
        assert_eq!(points(&guarded, &variables), [vec![p - 12, 3, 4]]);
    }

    #[test]
    fn vanished_heads_inseparable_fibers_and_extension_only_roots() {
        let variables = ["x", "y"].map(Symbol::new);
        for (prime, equations, expected) in [
            (5, ["5*x+y-2", "x*y-3"], vec![vec![4, 2]]),
            (2, ["x^2+y^2", "x*y+1"], vec![vec![1, 1]]),
            (3, ["x^2+1", "y-x"], vec![]),
            (5, ["5*x+1", "y-x"], vec![]),
        ] {
            let result = solve(
                &equations.map(polynomial),
                &[],
                &variables,
                Zp64::new(prime).unwrap(),
            )
            .unwrap();
            assert_eq!(points(&result, &variables), expected);
        }
    }

    #[test]
    fn finite_field_guards_survive_expression_lowering() {
        let variables = [Symbol::new("x")];
        let field = Zp64::new(5).unwrap();
        let expr = parse_expr("(x-1)*(x+2)")
            .unwrap()
            .div(&parse_expr("x+4").unwrap())
            .unwrap();
        let result = solve_in_domain(&[expr], &variables, SolveDomain::FiniteField(field)).unwrap();
        assert_eq!(points(&result.branches, &variables), [vec![3]]);
        for guard in ["x^5-x", "5*x+10"] {
            assert!(
                solve(&[], &[polynomial(guard)], &variables, field)
                    .unwrap()
                    .is_empty()
            );
        }
    }

    #[test]
    fn field_identity_and_sparse_deflation_retain_zero_exactly_once() {
        let variables = [Symbol::new("x")];
        let field = Zp64::new(5).unwrap();
        for (equation, expected) in [
            ("x^5-x", vec![0, 1, 2, 3, 4]),
            ("x^6-x^2+1", vec![]),
            ("x^15-x^9", vec![0, 1, 4]),
            ("x^4-1", vec![1, 2, 3, 4]),
        ] {
            let result = solve(&[polynomial(equation)], &[], &variables, field).unwrap();
            let expected = expected.into_iter().map(|x| vec![x]).collect::<Vec<_>>();
            assert_eq!(points(&result, &variables), expected);
        }
    }

    #[test]
    fn rational_coefficients_require_invertible_denominators_even_in_guards() {
        let variables = [Symbol::new("x")];
        let field = Zp64::new(5).unwrap();
        let result = solve(&[polynomial("x-1/3")], &[], &variables, field).unwrap();
        assert_eq!(points(&result, &variables), [vec![2]]);
        for (equations, guards) in [
            (vec![polynomial("x-1/5")], vec![]),
            (vec![], vec![polynomial("x-1/5")]),
        ] {
            assert!(matches!(
                solve(&equations, &guards, &variables, field),
                Err(SolveError::Invalid(_))
            ));
        }
    }

    #[test]
    fn specializations_keep_both_free_and_constrained_fibers() {
        let field = Zp64::new(7).unwrap();
        let variables = ["x", "y"].map(Symbol::new);
        let system = ["x*y", "y^2-y"].map(polynomial);
        let result = solve(&system, &[], &variables, field).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].free_parameters, [variables[0].clone()]);
        assert_eq!(result[0].dimension, 1);
        assert_eq!(result[0].assignments.len(), 1);
        assert_eq!(result[0].assignments[0].0, variables[1]);
        assert!(
            matches!(&result[0].assignments[0].1, SolutionValue::Expression(x) if x == &Expr::integer(0))
        );
        assert_eq!(points(&result[1..], &variables), [vec![0, 1]]);
    }

    #[test]
    fn saturation_removes_forbidden_components_before_counting_dimension() {
        let field = Zp64::new(101).unwrap();
        let variables = ["x", "y", "z"].map(Symbol::new);
        let system = ["x*y", "y*z"].map(polynomial);
        let result = solve(&system, &[], &variables, field).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].dimension, 2);
        assert_eq!(
            result[0].free_parameters,
            [variables[0].clone(), variables[2].clone()]
        );
        assert_eq!(result[0].equations.len(), 2);
        let guarded = solve(&system, &[polynomial("y")], &variables, field).unwrap();
        assert_eq!(guarded.len(), 1);
        assert_eq!(guarded[0].dimension, 1);
        assert_eq!(guarded[0].free_parameters, [variables[1].clone()]);
        assert_eq!(
            guarded[0].conditions,
            [DomainCondition::NonZero(Expr::symbol("y"))]
        );
        assert!(guarded[0].equations.is_empty());
        assert_eq!(guarded[0].assignments.len(), 2);
        for (_, value) in &guarded[0].assignments {
            assert!(matches!(value, SolutionValue::Expression(x) if x == &Expr::integer(0)));
        }
        assert!(
            solve(&system, &[polynomial("x*y")], &variables, field)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn deflates_word_sized_monomials_and_binomials_before_dense_conversion() {
        let field = Zp64::new(18_446_744_073_709_551_557).unwrap();
        let variables = [Symbol::new("x")];
        let power = Polynomial {
            variables: variables.to_vec(),
            terms: BTreeMap::from([(Monomial(Box::new([u32::MAX])), BigRational::one())]),
        };
        let zero = solve(std::slice::from_ref(&power), &[], &variables, field).unwrap();
        assert_eq!(points(&zero, &variables), [vec![0]]);
        let unit = solve(&[power - Polynomial::one()], &[], &variables, field).unwrap();
        assert_eq!(points(&unit, &variables), [vec![1]]);
    }

    #[test]
    fn solves_a_sixteen_coordinate_chain_with_sixty_four_fibers() {
        let p = 998_244_353;
        let field = Zp64::new(p).unwrap();
        let variables = (0..16)
            .map(|i| Symbol::new(format!("x{i:02}")))
            .collect::<Vec<_>>();
        let mut equations = variables
            .windows(2)
            .map(|v| polynomial(&format!("{}-3*{}-1", v[0], v[1])))
            .collect::<Vec<_>>();
        equations.push(polynomial("x15^64-1"));
        let result = solve(&equations, &[polynomial("x15-1")], &variables, field).unwrap();
        let root = field.pow(3, (p - 1) / 64);
        assert_eq!(field.pow(root, 32), p - 1);
        let mut expected = Vec::new();
        for i in 1..64 {
            let mut row = vec![field.pow(root, i)];
            for j in 0..15 {
                row.push((3 * row[j] + 1) % p);
            }
            row.reverse();
            expected.push(row);
        }
        expected.sort_unstable();
        assert_eq!(points(&result, &variables), expected);
    }

    #[test]
    fn cancellation_is_not_an_empty_solution() {
        let field = Zp64::new(7).unwrap();
        let equations = [polynomial("x^3-1")];
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            solve(&equations, &[], &[Symbol::new("x")], field)
        });
        assert!(matches!(result, Err(SolveError::Cancelled(_))));
    }
}
