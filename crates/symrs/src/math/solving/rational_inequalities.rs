//! Exact finite conjunctions of univariate rational polynomial constraints.

use crate::math::{RealAlgebraic, RealAlgebraicError, RealAlgebraicLimits, real_roots_with_limits};
use crate::{Polynomial, Symbol};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

/// A comparison applied to a rational polynomial.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PolynomialRelation {
    Greater,
    GreaterOrEqual,
    Less,
    LessOrEqual,
    Equal,
    NotEqual,
}
/// One rational polynomial relation in a univariate constraint system.
#[derive(Clone, Debug)]
pub struct PolynomialConstraint {
    pub polynomial: Polynomial,
    pub relation: PolynomialRelation,
}
/// Finite limits for exact univariate inequality solving.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RationalInequalityLimits {
    pub algebraic: RealAlgebraicLimits,
    pub max_constraints: usize,
    pub max_degree: usize,
    pub max_roots: usize,
}
impl Default for RationalInequalityLimits {
    fn default() -> Self {
        Self {
            algebraic: RealAlgebraicLimits::default(),
            max_constraints: 256,
            max_degree: 128,
            max_roots: 10_000,
        }
    }
}
/// An open interval between consecutive real roots.
///
/// Roots satisfying the constraints are reported separately in
/// RationalInequalitySolution::points, so a closed endpoint is represented
/// by an open interval plus its endpoint point.
#[derive(Clone, Debug)]
pub struct RationalSolutionInterval {
    pub lower: Option<RealAlgebraic>,
    pub upper: Option<RealAlgebraic>,
}
/// The solution set as open root-free cells and accepted boundary points.
#[derive(Clone, Debug, Default)]
pub struct RationalInequalitySolution {
    pub intervals: Vec<RationalSolutionInterval>,
    pub points: Vec<RealAlgebraic>,
}
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum RationalInequalityError {
    #[error("constraints use multiple variables")]
    MixedVariables,
    #[error("inequality resource limit: {0}")]
    ResourceLimit(&'static str),
    #[error(transparent)]
    Algebraic(#[from] RealAlgebraicError),
}

pub fn solve_rational_inequalities(
    cs: &[PolynomialConstraint],
) -> Result<RationalInequalitySolution, RationalInequalityError> {
    solve_rational_inequalities_with_limits(cs, RationalInequalityLimits::default())
}
pub fn solve_rational_inequalities_with_limits(
    cs: &[PolynomialConstraint],
    lim: RationalInequalityLimits,
) -> Result<RationalInequalitySolution, RationalInequalityError> {
    if cs.len() > lim.max_constraints {
        return Err(RationalInequalityError::ResourceLimit("constraints"));
    }
    let mut var: Option<&Symbol> = None;
    let mut roots = Vec::new();
    let mut roots_by_constraint = Vec::with_capacity(cs.len());
    for c in cs {
        if c.polynomial.variables().len() > 1 {
            return Err(RationalInequalityError::MixedVariables);
        }
        if let Some(v) = c.polynomial.variables().first() {
            if var.is_some_and(|x| x != v) {
                return Err(RationalInequalityError::MixedVariables);
            }
            var = Some(v)
        }
        let d = c
            .polynomial
            .terms()
            .map(|(e, _)| e.first().copied().unwrap_or(0) as usize)
            .max()
            .unwrap_or(0);
        if d > lim.max_degree {
            return Err(RationalInequalityError::ResourceLimit("degree"));
        }
        let constraint_roots = if c.polynomial.is_zero() {
            Vec::new()
        } else {
            real_roots_with_limits(&c.polynomial, lim.algebraic)?
        };
        roots.extend(constraint_roots.iter().cloned());
        if roots.len() > lim.max_roots {
            return Err(RationalInequalityError::ResourceLimit("roots"));
        }
        roots_by_constraint.push(constraint_roots);
    }
    // Fallible insertion ordering avoids hiding resource failures in `sort_by`.
    let mut ordered = Vec::with_capacity(roots.len());
    for root in roots {
        let mut at = ordered.len();
        for (i, existing) in ordered.iter().enumerate() {
            if root.compare_with_limits(existing, lim.algebraic)? == std::cmp::Ordering::Less {
                at = i;
                break;
            }
        }
        ordered.insert(at, root);
    }
    let mut rs: Vec<RealAlgebraic> = Vec::new();
    for r in ordered {
        let distinct = match rs.last() {
            Some(x) => !x.equals_with_limits(&r, lim.algebraic)?,
            None => true,
        };
        if distinct {
            rs.push(r)
        }
    }
    for i in 1..rs.len() {
        while rs[i - 1].isolating_interval().upper() >= rs[i].isolating_interval().lower() {
            rs[i - 1].refine_with_limits(lim.algebraic)?;
            rs[i].refine_with_limits(lim.algebraic)?;
        }
    }
    let mut gaps = Vec::new();
    for i in 0..=rs.len() {
        let x = if rs.is_empty() {
            BigRational::zero()
        } else if i == 0 {
            rs[0].isolating_interval().lower() - BigRational::one()
        } else if i == rs.len() {
            rs[i - 1].isolating_interval().upper() + BigRational::one()
        } else {
            (rs[i - 1].isolating_interval().upper() + rs[i].isolating_interval().lower())
                / BigRational::from_integer(2.into())
        };
        let mut accepted = true;
        for c in cs {
            if !holds(
                sign(&c.polynomial, &x, lim.algebraic.max_coefficient_bits)?,
                c.relation,
            ) {
                accepted = false;
                break;
            }
        }
        gaps.push(accepted);
    }
    let mut points = Vec::new();
    for (i, r) in rs.iter().enumerate() {
        let mut ok = true;
        for (c, constraint_roots) in cs.iter().zip(&roots_by_constraint) {
            let vanishes = if c.polynomial.is_zero() {
                true
            } else {
                constraint_roots.iter().try_fold(false, |found, x| {
                    Ok::<_, RationalInequalityError>(
                        found || x.equals_with_limits(r, lim.algebraic)?,
                    )
                })?
            };
            let s = if vanishes {
                0
            } else {
                // The union-root isolators are disjoint. The adjacent gap sample is
                // therefore in the same root-free component for every constraint.
                sign(
                    &c.polynomial,
                    &if i == 0 {
                        rs[i].isolating_interval().lower() - BigRational::one()
                    } else {
                        (rs[i - 1].isolating_interval().upper()
                            + rs[i].isolating_interval().lower())
                            / BigRational::from_integer(2.into())
                    },
                    lim.algebraic.max_coefficient_bits,
                )?
            };
            if !holds(s, c.relation) {
                ok = false;
                break;
            }
        }
        if ok {
            points.push(r.clone())
        }
    }
    let mut intervals = Vec::new();
    for (i, accepted) in gaps.iter().copied().enumerate() {
        if accepted {
            intervals.push(RationalSolutionInterval {
                lower: i.checked_sub(1).map(|j| rs[j].clone()),
                upper: rs.get(i).cloned(),
            });
        }
    }
    Ok(RationalInequalitySolution { intervals, points })
}
fn sign(
    p: &Polynomial,
    x: &BigRational,
    max_coefficient_bits: u64,
) -> Result<i8, RationalInequalityError> {
    let mut v = BigRational::zero();
    for (e, c) in p.terms() {
        let mut t = c.clone();
        check_rational_bits(&t, max_coefficient_bits)?;
        if let Some(n) = e.first() {
            t *= rational_power(x, *n, max_coefficient_bits)?;
            check_rational_bits(&t, max_coefficient_bits)?;
        }
        v += t;
        check_rational_bits(&v, max_coefficient_bits)?;
    }
    Ok(if v.is_zero() {
        0
    } else if v.is_positive() {
        1
    } else {
        -1
    })
}

fn rational_power(
    base: &BigRational,
    mut exponent: u32,
    max_coefficient_bits: u64,
) -> Result<BigRational, RationalInequalityError> {
    check_rational_bits(base, max_coefficient_bits)?;
    let mut result = BigRational::one();
    let mut factor = base.clone();
    while exponent > 0 {
        if exponent & 1 == 1 {
            result *= &factor;
            check_rational_bits(&result, max_coefficient_bits)?;
        }
        exponent >>= 1;
        if exponent > 0 {
            factor = &factor * &factor;
            check_rational_bits(&factor, max_coefficient_bits)?;
        }
    }
    Ok(result)
}

fn check_rational_bits(
    value: &BigRational,
    max_coefficient_bits: u64,
) -> Result<(), RationalInequalityError> {
    if value.numer().bits() > max_coefficient_bits || value.denom().bits() > max_coefficient_bits {
        Err(RationalInequalityError::ResourceLimit(
            "evaluation coefficient bits",
        ))
    } else {
        Ok(())
    }
}
fn holds(s: i8, r: PolynomialRelation) -> bool {
    match r {
        PolynomialRelation::Greater => s > 0,
        PolynomialRelation::GreaterOrEqual => s >= 0,
        PolynomialRelation::Less => s < 0,
        PolynomialRelation::LessOrEqual => s <= 0,
        PolynomialRelation::Equal => s == 0,
        PolynomialRelation::NotEqual => s != 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;
    use num_bigint::BigInt;

    fn q(value: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(value))
    }

    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).expect("test expression is a rational polynomial")
    }

    fn constraint(expression: Expr, relation: PolynomialRelation) -> PolynomialConstraint {
        PolynomialConstraint {
            polynomial: polynomial(expression),
            relation,
        }
    }

    fn x() -> Expr {
        Expr::symbol("x")
    }

    fn x_minus_one() -> Expr {
        Expr::add([x(), Expr::integer(-1)])
    }

    fn x_squared_minus_one() -> Expr {
        Expr::add([Expr::pow(x(), 2).expect("square"), Expr::integer(-1)])
    }

    fn assert_root_is(root: &RealAlgebraic, expected: i64) {
        let rational = RealAlgebraic::from_rational(q(expected)).expect("rational root");
        assert_eq!(
            root.compare(&rational).expect("exact root comparison"),
            std::cmp::Ordering::Equal
        );
    }

    #[test]
    fn half_line_and_closed_boundary_are_separate_exact_components() {
        let solution =
            solve_rational_inequalities(&[constraint(x(), PolynomialRelation::GreaterOrEqual)])
                .expect("linear inequality");

        assert_eq!(solution.intervals.len(), 1);
        assert!(solution.intervals[0].lower.is_some());
        assert!(solution.intervals[0].upper.is_none());
        assert_root_is(solution.intervals[0].lower.as_ref().expect("lower root"), 0);
        assert_eq!(solution.points.len(), 1);
        assert_root_is(&solution.points[0], 0);
    }

    #[test]
    fn disconnected_closed_solution_has_two_open_cells_and_boundary_points() {
        let solution = solve_rational_inequalities(&[constraint(
            x_squared_minus_one(),
            PolynomialRelation::GreaterOrEqual,
        )])
        .expect("quadratic inequality");

        assert_eq!(solution.intervals.len(), 2);
        assert!(solution.intervals[0].lower.is_none());
        assert_root_is(
            solution.intervals[0].upper.as_ref().expect("upper root"),
            -1,
        );
        assert_root_is(solution.intervals[1].lower.as_ref().expect("lower root"), 1);
        assert!(solution.intervals[1].upper.is_none());
        assert_eq!(solution.points.len(), 2);
        assert_root_is(&solution.points[0], -1);
        assert_root_is(&solution.points[1], 1);
    }

    #[test]
    fn conjunction_and_strict_relation_exclude_root_points() {
        let bounded = solve_rational_inequalities(&[
            constraint(x(), PolynomialRelation::GreaterOrEqual),
            constraint(x_minus_one(), PolynomialRelation::LessOrEqual),
        ])
        .expect("bounded interval");
        assert_eq!(bounded.intervals.len(), 1);
        assert_root_is(bounded.intervals[0].lower.as_ref().expect("lower root"), 0);
        assert_root_is(bounded.intervals[0].upper.as_ref().expect("upper root"), 1);
        assert_eq!(bounded.points.len(), 2);
        assert_root_is(&bounded.points[0], 0);
        assert_root_is(&bounded.points[1], 1);

        let strict = solve_rational_inequalities(&[constraint(
            x_squared_minus_one(),
            PolynomialRelation::Less,
        )])
        .expect("strict quadratic inequality");
        assert_eq!(strict.intervals.len(), 1);
        assert_root_is(strict.intervals[0].lower.as_ref().expect("lower root"), -1);
        assert_root_is(strict.intervals[0].upper.as_ref().expect("upper root"), 1);
        assert!(strict.points.is_empty());
    }

    #[test]
    fn not_equal_keeps_each_open_root_free_cell_separate() {
        let solution = solve_rational_inequalities(&[constraint(
            x_squared_minus_one(),
            PolynomialRelation::NotEqual,
        )])
        .expect("disequality");

        assert_eq!(solution.intervals.len(), 3);
        assert!(solution.intervals[0].lower.is_none());
        assert_root_is(
            solution.intervals[0].upper.as_ref().expect("first root"),
            -1,
        );
        assert_root_is(
            solution.intervals[1].lower.as_ref().expect("second root"),
            -1,
        );
        assert_root_is(solution.intervals[1].upper.as_ref().expect("third root"), 1);
        assert_root_is(
            solution.intervals[2].lower.as_ref().expect("fourth root"),
            1,
        );
        assert!(solution.intervals[2].upper.is_none());
        assert!(solution.points.is_empty());
    }

    #[test]
    fn irrational_boundary_points_remain_certified_algebraic_roots() {
        let polynomial = Expr::add([Expr::pow(x(), 2).expect("square"), Expr::integer(-2)]);
        let solution = solve_rational_inequalities(&[constraint(
            polynomial,
            PolynomialRelation::GreaterOrEqual,
        )])
        .expect("irrational roots");

        assert_eq!(solution.intervals.len(), 2);
        assert_eq!(solution.points.len(), 2);
        let minus_one = RealAlgebraic::from_rational(q(-1)).expect("rational comparison point");
        let plus_one = RealAlgebraic::from_rational(q(1)).expect("rational comparison point");
        assert_eq!(
            solution.points[0]
                .compare(&minus_one)
                .expect("exact algebraic comparison"),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            solution.points[1]
                .compare(&plus_one)
                .expect("exact algebraic comparison"),
            std::cmp::Ordering::Greater
        );
        for point in &solution.points {
            point.verify_certificate().expect("root certificate");
        }
    }

    #[test]
    fn equalities_repeated_roots_and_zero_or_constant_constraints_are_exact() {
        let repeated = Expr::pow(x_minus_one(), 2).expect("repeated root");
        let repeated_solution = solve_rational_inequalities(&[
            constraint(repeated.clone(), PolynomialRelation::GreaterOrEqual),
            constraint(x_minus_one(), PolynomialRelation::LessOrEqual),
        ])
        .expect("repeated shared root");
        assert_eq!(repeated_solution.intervals.len(), 1);
        assert!(repeated_solution.intervals[0].lower.is_none());
        assert_root_is(
            repeated_solution.intervals[0]
                .upper
                .as_ref()
                .expect("upper root"),
            1,
        );
        assert_eq!(repeated_solution.points.len(), 1);
        assert_root_is(&repeated_solution.points[0], 1);

        let equality =
            solve_rational_inequalities(&[constraint(repeated, PolynomialRelation::Equal)])
                .expect("polynomial equality");
        assert!(equality.intervals.is_empty());
        assert_eq!(equality.points.len(), 1);
        assert_root_is(&equality.points[0], 1);

        let all_reals =
            solve_rational_inequalities(&[constraint(Expr::integer(0), PolynomialRelation::Equal)])
                .expect("zero polynomial equality");
        assert_eq!(all_reals.intervals.len(), 1);
        assert!(all_reals.intervals[0].lower.is_none());
        assert!(all_reals.intervals[0].upper.is_none());
        assert!(all_reals.points.is_empty());

        let empty =
            solve_rational_inequalities(&[constraint(Expr::integer(1), PolynomialRelation::Equal)])
                .expect("false constant equality");
        assert!(empty.intervals.is_empty());
        assert!(empty.points.is_empty());
    }

    #[test]
    fn distinct_variables_and_limits_are_reported_without_panics() {
        let mixed = solve_rational_inequalities(&[
            constraint(x(), PolynomialRelation::Greater),
            constraint(Expr::symbol("y"), PolynomialRelation::Greater),
        ]);
        assert!(matches!(
            mixed,
            Err(RationalInequalityError::MixedVariables)
        ));

        let limit_error = solve_rational_inequalities_with_limits(
            &[constraint(x(), PolynomialRelation::Greater)],
            RationalInequalityLimits {
                max_roots: 0,
                ..RationalInequalityLimits::default()
            },
        );
        assert!(matches!(
            limit_error,
            Err(RationalInequalityError::ResourceLimit("roots"))
        ));
    }
}
