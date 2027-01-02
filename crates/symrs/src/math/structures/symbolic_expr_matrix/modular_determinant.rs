//! Certified determinants of matrices over a rational function field.

use std::collections::{HashMap, HashSet};

use num_rational::BigRational;
use symrs_algebra::linear::{dense_modular, normal_forms::DenseMatrix};
use symrs_algebra::modular::{
    Zp64,
    multivariate_reconstruct::{BlackBoxReconstructLimits, reconstruct_rational_black_box},
};
use symrs_algebra::{SparseMatrixLimits, SparseRationalFunctionMatrix};

use super::field::{FieldRow, FieldWork, is_constant};
use super::{SymbolicMatrixError, SymbolicMatrixLimits, storage_cells};
use crate::{Polynomial, RationalFunction, Symbol};

// Unlike a rank witness, a polynomial identity in a free generator remains
// valid after reduction modulo its minimal polynomial.
pub(super) fn determinant(
    rows: &[FieldRow],
    work: &mut FieldWork,
    limits: SymbolicMatrixLimits,
) -> Result<Option<RationalFunction>, SymbolicMatrixError> {
    let n = rows.len();
    if n < 4
        || n > work.remaining()
        || rows.iter().map(FieldRow::len).sum::<usize>() < n.saturating_mul(2)
        || storage_cells::<BigRational>(n, n).is_none_or(|cells| cells > limits.max_nonzero_entries)
    {
        return Ok(None);
    }
    let mut entries = rows.iter().flat_map(FieldRow::values);
    if entries.clone().any(|v| !is_constant(v.denominator())) {
        let (cleared, scale) = clear_denominators(rows, work)?;
        return polynomial_determinant(&cleared, work)?
            .map(|value| work.quotient(value.to_polynomial()?, scale))
            .transpose();
    }
    if entries.all(|v| is_constant(v.numerator())) {
        return Ok(None);
    }
    polynomial_determinant(rows, work)
}

fn polynomial_determinant(
    rows: &[FieldRow],
    work: &mut FieldWork,
) -> Result<Option<RationalFunction>, SymbolicMatrixError> {
    let n = rows.len();
    let value = match plan(rows)? {
        Plan::Berkowitz => return super::berkowitz::polynomial_determinant(rows, work).map(Some),
        Plan::Univariate(variable, bound) => univariate(rows, variable, bound),
        Plan::Multivariate => {
            let entries = rows
                .iter()
                .enumerate()
                .flat_map(|(i, row)| row.iter().map(move |(&j, v)| (i, j, v.clone())));
            SparseRationalFunctionMatrix::from_triplets_with_limits(
                n,
                n,
                entries,
                SparseMatrixLimits::unbounded(),
            )
            .ok()
            .and_then(|matrix| matrix.try_modular_determinant())
        }
    };
    crate::check_cancelled()?;
    value
        .map(|value| {
            work.charge(n)?;
            work.finish(value)
        })
        .transpose()
}

// Estimate the scale in each direction without expanding either product.
// Distinct factors contribute once per line, not once per nonzero.
fn scale_cost(rows: &[FieldRow], columns: bool) -> Result<(usize, usize), SymbolicMatrixError> {
    let mut seen = HashSet::new();
    let mut support = 0usize;
    let mut degree = 0usize;
    for (i, row) in rows.iter().enumerate() {
        crate::check_cancelled()?;
        for (&j, value) in row {
            let d = value.denominator();
            if !is_constant(d) && seen.insert((if columns { j } else { i }, d)) {
                support = support.saturating_add(d.term_count());
                degree = degree.saturating_add(total_degree(d));
            }
        }
    }
    Ok((support, degree))
}

fn clear_denominators(
    rows: &[FieldRow],
    work: &mut FieldWork,
) -> Result<(Vec<FieldRow>, Polynomial), SymbolicMatrixError> {
    let columns = scale_cost(rows, true)? < scale_cost(rows, false)?;
    let mut cleared = rows.to_vec();
    let mut scale = Polynomial::one();
    // Strip common factors along the other axis first: a product of row
    // and column scalings should not become n copies of either factor.
    for (by_column, common) in [(!columns, true), (columns, false)] {
        let line = |i, j| if by_column { j } else { i };
        let mut factors = vec![None; rows.len()];
        for (i, row) in cleared.iter().enumerate() {
            crate::check_cancelled()?;
            for (&j, value) in row {
                let factor = &mut factors[line(i, j)];
                let d = value.denominator();
                *factor = Some(match factor.take() {
                    None => d.clone(),
                    Some(p) if p == *d => p,
                    Some(p) if common => {
                        work.charge(1)?;
                        symrs_algebra::rational_function::polynomial_gcd(&p, d)?
                    }
                    Some(p) => work.polynomial_lcm(p, d)?,
                });
            }
        }
        let mut scales = Vec::with_capacity(factors.len());
        for factor in factors {
            let factor = factor.filter(|p| !is_constant(p));
            if let Some(p) = &factor {
                scale = work.polynomial_mul(&scale, p)?;
            }
            scales.push(factor.map(RationalFunction::from_polynomial));
        }
        for (i, row) in cleared.iter_mut().enumerate() {
            for (&j, value) in row {
                if let Some(factor) = &scales[line(i, j)] {
                    *value = work.mul(value, factor)?;
                }
            }
        }
    }
    Ok((cleared, scale))
}

fn total_degree(p: &Polynomial) -> usize {
    p.terms()
        .map(|(powers, _)| {
            powers
                .iter()
                .fold(0usize, |d, &e| d.saturating_add(e as usize))
        })
        .max()
        .unwrap_or(0)
}

enum Plan<'a> {
    Berkowitz,
    Univariate(&'a Symbol, u32),
    Multivariate,
}

fn plan(rows: &[FieldRow]) -> Result<Plan<'_>, SymbolicMatrixError> {
    let n = rows.len();
    let mut variables = HashSet::new();
    let mut degree = 0usize;
    let mut support = 0usize;
    let mut entries = 0usize;
    let mut expansion = 1usize;
    for row in rows {
        crate::check_cancelled()?;
        let mut row_degree = 0;
        let mut width = 0usize;
        for v in row.values() {
            let p = v.numerator();
            variables.extend(p.variables());
            width = width.saturating_add(p.term_count());
            row_degree = row_degree.max(total_degree(p));
        }
        expansion = expansion.saturating_mul(width);
        support = support.saturating_add(width);
        entries += row.len();
        degree = degree.saturating_add(row_degree);
    }
    if variables.is_empty() || support > n.saturating_pow(4) {
        return Ok(Plan::Berkowitz);
    }
    if variables.len() == 1 {
        // Interpolation across a power gap can cost more than even the
        // expanded Leibniz sum. The reconstruction API takes a u32 degree.
        if degree <= expansion
            && let Ok(bound) = u32::try_from(degree)
        {
            return Ok(Plan::Univariate(
                variables.into_iter().next().unwrap(),
                bound,
            ));
        }
        return Ok(Plan::Berkowitz);
    }
    // Each prime needs C(degree + arity, arity) dense O(n³) determinants.
    // Price O(n⁴) ring operations at the mean entry width, and stop counting
    // once the simplex alone exceeds that estimate.
    let probes = n.saturating_mul(support.div_ceil(entries)) as u128;
    let mut volume = 1u128;
    for i in 1..=variables.len() {
        volume = volume * (degree.saturating_add(i) as u128) / i as u128;
        if volume > probes {
            return Ok(Plan::Berkowitz);
        }
    }
    Ok(Plan::Multivariate)
}

fn univariate(rows: &[FieldRow], variable: &Symbol, bound: u32) -> Option<RationalFunction> {
    // Cleared polynomials have no finite poles. A failed coefficient
    // reduction invalidates the entire prime, independently of the point.
    let limits = BlackBoxReconstructLimits::unbounded()
        .with_max_total_degree(bound)
        .with_max_singular_samples_per_prime(0);
    let mut result = reconstruct_rational_black_box(
        std::slice::from_ref(variable),
        1,
        limits,
        |field, point| Ok::<_, ()>(probe(rows, field, point[0]).map(|value| vec![value])),
    )
    .ok()??;
    let value = result.pop()?;
    // The true determinant is polynomial. Check the reconstructed candidate
    // at enough distinct rational points to prove the identity.
    if !is_constant(value.denominator()) || total_degree(value.numerator()) > bound as usize {
        return None;
    }
    let order = rows.len();
    for x in 0..=bound {
        crate::check_cancelled().ok()?;
        let point = HashMap::from([(variable.clone(), BigRational::from_integer(x.into()))]);
        let mut entries = vec![BigRational::default(); order * order];
        for (i, row) in rows.iter().enumerate() {
            for (&j, v) in row {
                entries[i * order + j] = v.evaluate(&point).ok()?;
            }
        }
        let matrix = DenseMatrix::new(order, order, entries).ok()?;
        if dense_modular::determinant_rational(&matrix).ok()?? != value.evaluate(&point).ok()? {
            return None;
        }
    }
    Some(value)
}

fn probe(rows: &[FieldRow], field: Zp64, x: u64) -> Option<u64> {
    let eval = |p: &Polynomial| {
        p.terms().try_fold(0, |sum, (powers, c)| {
            let power = powers.first().copied().unwrap_or(0);
            Some(field.add(
                sum,
                field.mul(field.reduce_rational(c)?, field.pow(x, power.into())),
            ))
        })
    };
    let order = rows.len();
    let mut entries = vec![0; order * order];
    for (i, row) in rows.iter().enumerate() {
        for (&j, v) in row {
            entries[i * order + j] = eval(v.numerator())?;
        }
    }
    let matrix = DenseMatrix::new(order, order, entries).ok()?;
    dense_modular::determinant_mod_p_residues(&matrix, field).ok()?
}

#[cfg(test)]
mod tests {
    use super::super::SymbolicExprMatrix;
    use super::*;
    use crate::{DomainCondition, Expr};
    use std::time::Duration;

    #[test]
    fn wide_algebraic_rank_updates_preserve_the_determinant_and_pivot_domain() {
        let sqrt = Expr::apply("sqrt", [Expr::integer(3)]);
        let cubic =
            Expr::pow_rational(Expr::integer(5), BigRational::new(1.into(), 3.into())).unwrap();
        let imaginary = Expr::apply("I", []);
        let z = Symbol::new("z");
        for (width, root, position, diagonal, weights, transpose) in [
            (32, sqrt.clone(), 0, [1; 4], [1, 2, 3, 4], false),
            (48, sqrt.clone(), 0, [1; 4], [1, 2, 3, 4], false),
            (64, sqrt, 0, [1; 4], [1, 2, 3, 4], false),
            (77, cubic, 2, [2, -2, 3, 7], [-2, 5, -3, 1], false),
            (53, imaginary, 3, [-3, 1, 2, 4], [4, -3, 2, -1], true),
        ] {
            let mut u: Vec<_> = (0..4)
                .map(|i| Expr::add((i..width).step_by(4).map(|j| Expr::symbol(format!("w{j}")))))
                .collect();
            u[position] = u[position].clone() + root.clone();
            let rows = u
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    weights
                        .iter()
                        .enumerate()
                        .map(|(j, &weight)| {
                            let d = if i == j { diagonal[i] } else { 0 };
                            x.clone() * Expr::integer(weight) + Expr::integer(d)
                        })
                        .collect()
                })
                .collect();
            let mut a = SymbolicExprMatrix::from_rows(rows).unwrap();
            if transpose {
                a = a.transpose().unwrap();
            }
            // A diagonal matrix plus u vᵀ has a characteristic polynomial
            // linear in u, including at the diagonal eigenvalues.
            let characteristic = |t: Expr| {
                let factors = diagonal.map(|d| t.clone() - Expr::integer(d));
                let product = |omit: Option<usize>| {
                    Expr::mul(
                        factors
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| Some(*i) != omit)
                            .map(|(_, x)| x.clone()),
                    )
                };
                product(None)
                    - Expr::add(
                        u.iter()
                            .enumerate()
                            .map(|(i, x)| x.clone() * Expr::integer(weights[i]) * product(Some(i))),
                    )
            };
            let start = std::time::Instant::now();
            let (det, polynomial, rank, reduced) =
                crate::with_timeout(Duration::from_secs(5), || {
                    Ok::<_, SymbolicMatrixError>((
                        a.determinant()?,
                        a.characteristic_polynomial(&z)?,
                        a.rank()?,
                        a.rref()?,
                    ))
                })
                .unwrap();
            eprintln!("{width} parameters, {root}: {:?}", start.elapsed());
            let lift = symrs_algebra::AlgebraicLift::from_exprs_default([&root])
                .unwrap()
                .unwrap();
            let check = |actual: Expr, expected: Expr| {
                assert!(actual.domain_conditions().is_empty());
                let residual = lift.lift_expr(&(actual - expected)).unwrap();
                assert!(
                    RationalFunction::from_expr_algebraic(&residual)
                        .unwrap()
                        .is_zero()
                );
            };
            let expected = characteristic(Expr::integer(0));
            check(det, expected.clone());
            check(polynomial, characteristic(Expr::from(&z)));
            assert_eq!(rank, 4);
            assert_eq!(reduced.pivot_columns(), &[0, 1, 2, 3]);
            assert_eq!(reduced.matrix().shape(), a.shape());
            for i in 0..4 {
                for j in 0..4 {
                    assert_eq!(reduced.matrix()[(i, j)], Expr::integer(i32::from(i == j)));
                }
            }
            let [DomainCondition::NonZero(pivot)] = reduced.domain_conditions() else {
                panic!("expected one nonsingularity guard")
            };
            let ratio = lift
                .lift_expr(&(pivot.clone() * Expr::pow(expected, -1).unwrap()))
                .unwrap();
            let ratio = RationalFunction::from_expr_algebraic(&ratio).unwrap();
            assert!(
                !ratio.is_zero()
                    && is_constant(ratio.numerator())
                    && is_constant(ratio.denominator())
            );
        }
    }

    #[test]
    fn wide_dependent_columns_restore_the_original_pivots_and_free_coordinates() {
        let i = Expr::apply("I", []);
        let sum = |name| Expr::add((0..32).map(|k| Expr::symbol(format!("{name}{k}"))));
        let guard = DomainCondition::NonZero(Expr::symbol("t"));
        let x = (sum("x") + i.clone()).with_conditions([guard.clone()]);
        let y = sum("y") - i.clone();
        let zero = Expr::integer(0);
        let rows = [
            (x.clone(), zero.clone()),
            (x * i.clone(), zero.clone()),
            (zero.clone(), y.clone()),
            (zero, y * i),
        ]
        .into_iter()
        .map(|(a, b)| {
            vec![
                a.clone(),
                Expr::integer(2) * a.clone(),
                b.clone(),
                Expr::integer(3) * a.clone() + b.clone(),
                a + Expr::integer(2) * b,
            ]
        })
        .collect();
        let a = SymbolicExprMatrix::from_rows(rows).unwrap();
        let (rank, reduced) = crate::with_timeout(Duration::from_secs(5), || {
            Ok::<_, SymbolicMatrixError>((a.rank()?, a.rref()?))
        })
        .unwrap();
        assert_eq!(rank, 2);
        assert_eq!(reduced.matrix().shape(), (4, 5));
        assert!(reduced.domain_conditions().contains(&guard));
        assert_eq!(reduced.pivot_columns(), &[0, 2]);
        let expected = [[1, 2, 0, 3, 1], [0, 0, 1, 1, 2], [0; 5], [0; 5]];
        for (i, row) in expected.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                assert_eq!(reduced.matrix()[(i, j)], Expr::integer(value));
            }
        }
    }

    #[test]
    fn wide_rational_rank_one_updates_clear_both_axes_before_certification() {
        let pole = |name| {
            Expr::pow(
                Expr::integer(1) + Expr::pow(Expr::symbol(name), 2).unwrap(),
                -1,
            )
            .unwrap()
        };
        let t = pole("t");
        let s = pole("s");
        // The quadratic sibling fits below the wide-support crossover but
        // its degree simplex is already more expensive than Berkowitz.
        for (arity, power, wide_row) in [(32, 2, 3), (64, 1, 0), (96, 1, 2)] {
            let sum = Expr::add(
                (1..=arity).map(|k| Expr::pow(Expr::symbol(format!("x{k}")), power).unwrap()),
            );
            for (row, column) in [(true, false), (false, true), (true, true)] {
                let r = if row { t.clone() } else { Expr::integer(1) };
                let c = if column { s.clone() } else { Expr::integer(1) };
                let mut entries = vec![vec![Expr::integer(1); 4]; 4];
                for (i, line) in entries.iter_mut().enumerate() {
                    let u = if i == wide_row {
                        sum.clone()
                    } else {
                        Expr::integer(1)
                    };
                    for (j, value) in line.iter_mut().enumerate() {
                        *value = u.clone() + Expr::integer(i32::from(i == j));
                        if i == 1 {
                            *value = value.clone() * r.clone();
                        }
                        if j == 2 {
                            *value = value.clone() * c.clone();
                        }
                    }
                }
                let a = SymbolicExprMatrix::from_rows(entries).unwrap();
                let mut work = FieldWork::new(SymbolicMatrixLimits::unbounded());
                let rows: Vec<_> = a
                    .entries
                    .iter()
                    .map(|line| work.read_row(line, 0).unwrap())
                    .collect();
                let (cleared, scale) = clear_denominators(&rows, &mut work).unwrap();
                assert!(
                    cleared
                        .iter()
                        .flat_map(FieldRow::values)
                        .all(|v| is_constant(v.denominator()))
                );
                assert!(matches!(plan(&cleared).unwrap(), Plan::Berkowitz));
                let expected = (Expr::integer(4) + sum.clone()) * r * c;
                let expected = RationalFunction::from_expr_algebraic(&expected).unwrap();
                assert_eq!(&scale, expected.denominator());
                let result =
                    crate::with_timeout(Duration::from_secs(5), || a.determinant()).unwrap();
                assert_eq!(
                    RationalFunction::from_expr_algebraic(&result).unwrap(),
                    expected
                );
                assert!(
                    a.domain_conditions()
                        .iter()
                        .all(|guard| result.domain_conditions().contains(guard))
                );
                assert!(matches!(
                    crate::with_timeout(Duration::ZERO, || a.determinant()),
                    Err(SymbolicMatrixError::Cancelled(_))
                ));
            }
        }
    }

    #[test]
    fn low_volume_cleared_matrix_keeps_the_modular_proof() {
        let sum = Expr::symbol("x") + Expr::symbol("y");
        let pole = Expr::pow(Expr::symbol("t"), -1).unwrap();
        let mut entries = vec![vec![Expr::integer(1); 6]; 6];
        entries[0].fill(sum.clone());
        for (i, row) in entries.iter_mut().enumerate() {
            row[i] = row[i].clone() + Expr::integer(1);
            row[2] = row[2].clone() * pole.clone();
        }
        let matrix = SymbolicExprMatrix::from_rows(entries).unwrap();
        let mut work = FieldWork::new(SymbolicMatrixLimits::unbounded());
        let rows: Vec<_> = matrix
            .entries
            .iter()
            .map(|line| work.read_row(line, 0).unwrap())
            .collect();
        let (cleared, _) = clear_denominators(&rows, &mut work).unwrap();
        assert!(matches!(plan(&cleared).unwrap(), Plan::Multivariate));
        let expected = (Expr::integer(6) + sum) * pole;
        assert_eq!(matrix.determinant().unwrap(), expected);
    }

    #[test]
    fn overlapping_denominators_use_lcm_and_keep_removable_poles() {
        let [a, b, c] = ["a", "b", "c"].map(|s| Expr::symbol(s) + Expr::integer(1));
        let mut entries = vec![vec![Expr::integer(1); 4]; 4];
        for (j, d) in [&a * &b, &a * &c, &b * &c].into_iter().enumerate() {
            entries[0][j] = Expr::pow(d, -1).unwrap();
        }
        let matrix = SymbolicExprMatrix::from_rows(entries).unwrap();
        let mut work = FieldWork::new(SymbolicMatrixLimits::unbounded());
        let rows: Vec<_> = matrix
            .entries
            .iter()
            .map(|line| work.read_row(line, 0).unwrap())
            .collect();
        let (_, scale) = clear_denominators(&rows, &mut work).unwrap();
        assert_eq!(scale, Polynomial::from_expr(&(a * b * c)).unwrap());
        let result = matrix.determinant().unwrap();
        assert!(result.without_conditions().is_zero());
        assert_eq!(result.domain_conditions(), matrix.domain_conditions());
    }
}
