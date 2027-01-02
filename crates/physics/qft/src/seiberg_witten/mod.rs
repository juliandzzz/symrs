//! Exact weak-coupling data for pure four-dimensional N=2 gauge theory.
//!
//! The SU(2) curve is `y² = (x − u)(x² − Λ⁴)`, with electric eigenvalues
//! `(a, −a)` and `a ~ √u`. Its instanton parameter is `q = Λ⁴/4`. The
//! geometric dual period is oriented so that `da_D/da ~ (i/π) log(8u/Λ²)`;
//! the Nekrasov-normalized instanton prepotential is `4πi` times the
//! instanton part of the geometric primitive `∫ a_D da`.

mod curve;
mod nekrasov;

pub use curve::{Su2Curve, Su2Periods, su2_mirror_map, su2_periods, su2_prepotential};
pub use nekrasov::{
    MAX_NUMERIC_FIXED_POINTS, MAX_NUMERIC_INSTANTON_ORDER, MAX_SYMBOLIC_FIXED_POINTS,
    MAX_SYMBOLIC_INSTANTON_ORDER, NekrasovError, NekrasovWeight, nekrasov_fixed_points,
    nekrasov_partition_function, nekrasov_partition_function_rational, nekrasov_sw_limit,
};

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use num_traits::Zero;
    use rayon::ThreadPoolBuilder;

    use super::*;

    #[test]
    fn curve_cubic_and_singular_fibers_are_exact() {
        let curve = Su2Curve::new(q(3, 1), q(2, 1));
        assert_eq!(curve.branch_points(), [q(3, 1), q(2, 1), q(-2, 1)]);
        assert_eq!(
            curve.rhs_coefficients(),
            [q(12, 1), q(-4, 1), q(-3, 1), q(1, 1)]
        );
        assert_eq!(curve.discriminant(), q(400, 1));
        for u in [-2, 2] {
            assert!(Su2Curve::new(q(u, 1), q(2, 1)).discriminant().is_zero());
        }
        assert!(Su2Curve::new(q(3, 1), q(0, 1)).discriminant().is_zero());
    }

    #[test]
    fn frobenius_solutions_have_unit_reduced_wronskian() {
        let periods = su2_periods(8);
        let a = periods.electric();
        let b = periods.dual_regular();
        assert_eq!(a[..3], [q(1, 1), q(-1, 16), q(-15, 1024)]);
        assert_eq!(b[..3], [q(0, 1), q(-1, 16), q(-13, 2048)]);
        for n in 0..a.len() {
            // W = A² − 2z(AB′ − A′B), with primes in z, not u.
            let wronskian: BigRational = (0..=n)
                .map(|j| {
                    let k = n - j;
                    &a[j] * &a[k] - (integer(k) - integer(j)) * &a[j] * &b[k] * q(2, 1)
                })
                .sum();
            assert_eq!(wronskian, integer(usize::from(n == 0)), "degree {n}");
        }
    }

    #[test]
    fn mirror_map_recomposes_the_electric_period_to_requested_order() {
        let order = 6;
        let u = su2_mirror_map(order).unwrap();
        assert_eq!(u[..4], [q(1, 1), q(1, 2), q(5, 32), q(9, 64)]);
        let periods = su2_periods(order);
        let squared = mul_truncated(periods.electric(), periods.electric());
        let mut powers = vec![
            vec![q(1, 1)]
                .into_iter()
                .chain(vec![q(0, 1); order])
                .collect::<Vec<_>>(),
        ];
        for _ in 1..=2 * order + 1 {
            powers.push(mul_truncated(powers.last().expect("initial power"), &u));
        }
        // U A(4 x/U²)² = 1, multiplied by U^(2·order) to avoid divisions.
        for (n, expected) in powers[2 * order].iter().enumerate() {
            let lhs: BigRational = (0..=n)
                .map(|j| {
                    q(4, 1).pow(i32::try_from(j).expect("small test order"))
                        * &squared[j]
                        * &powers[2 * (order - j) + 1][n - j]
                })
                .sum();
            assert_eq!(lhs, *expected, "degree {n}");
        }
        assert_eq!(su2_mirror_map(0).unwrap(), [q(1, 1)]);
        assert_eq!(su2_prepotential(0).unwrap(), [q(0, 1)]);
    }

    #[test]
    fn finite_su2_partitions_match_one_box_and_transposition_symmetry() {
        let a = q(7, 1);
        let coulomb = [a.clone(), -&a];
        let e1 = q(2, 1);
        let e2 = q(3, 1);
        let partition = nekrasov_partition_function(&coulomb, &e1, &e2, 3).unwrap();
        let one_box = q(2, 1) / (&e1 * &e2 * ((&e1 + &e2).pow(2) - (&a + &a).pow(2)));
        assert_eq!(partition[..2], [q(1, 1), one_box]);
        assert_eq!(
            partition,
            nekrasov_partition_function(&coulomb, &e2, &e1, 3).unwrap()
        );
    }

    #[test]
    fn factored_coefficients_retain_euler_weights_and_color_multiplicities() {
        let a = [q(-3, 1), q(1, 1), q(2, 1)];
        let e1 = q(1, 11);
        let e2 = q(-1, 13);
        let exact = nekrasov_partition_function(&a, &e1, &e2, 3).unwrap();
        for (k, expected_count) in [1, 3, 9, 22].into_iter().enumerate() {
            let mut count = 0;
            let mut sum = BigRational::zero();
            nekrasov_fixed_points(a.len(), k, |weights| {
                assert_eq!(weights.len(), 2 * a.len() * k);
                count += 1;
                let euler: BigRational = weights
                    .iter()
                    .map(|weight| {
                        let (i, j) = weight.coulomb_indices();
                        let (b1, b2) = weight.omega_coefficients();
                        &a[i] - &a[j] + &e1 * b1 + &e2 * b2
                    })
                    .product();
                sum += euler.recip();
            })
            .unwrap();
            assert_eq!(count, expected_count);
            assert_eq!(sum, exact[k]);
        }
        assert_eq!(
            nekrasov_fixed_points(1, 0, |_| unreachable!()),
            Err(NekrasovError::Rank)
        );
    }

    #[test]
    fn streamed_fixed_points_bound_work_before_allocating_diagrams_or_colors() {
        let mut terms = 0;
        nekrasov_fixed_points(usize::MAX, 0, |weights| {
            assert!(weights.is_empty());
            terms += 1;
        })
        .unwrap();
        assert_eq!(terms, 1);
        assert_eq!(
            nekrasov_fixed_points(usize::MAX, 1, |_| unreachable!()),
            Err(NekrasovError::SymbolicFixedPointBudget { instanton: 1 })
        );
        for order in [MAX_NUMERIC_INSTANTON_ORDER + 1, usize::MAX] {
            assert_eq!(
                nekrasov_fixed_points(2, order, |_| unreachable!()),
                Err(NekrasovError::LimitOrder { order })
            );
        }
    }

    #[test]
    fn connected_su2_limit_matches_curve_in_a_common_convention() {
        let curve = su2_prepotential(3).unwrap();
        assert_eq!(curve, [q(0, 1), q(1, 2), q(5, 64), q(3, 64)]);
        for a in [q(1, 1), q(7, 3), q(-2, 5)] {
            let coulomb = [a.clone(), -&a];
            let exact = nekrasov_sw_limit(&coulomb, 3).unwrap();
            for (k, (limit, normalized_curve)) in exact.iter().zip(&curve).enumerate().skip(1) {
                assert_eq!(
                    limit * a.pow(4 * i32::try_from(k).unwrap() - 2),
                    *normalized_curve
                );
            }
        }
    }

    #[test]
    fn rank_three_limit_is_weyl_invariant_and_has_correct_degree_and_sign() {
        let coulomb = [q(-3, 1), q(1, 1), q(2, 1)];
        let base = nekrasov_sw_limit(&coulomb, 3).unwrap();
        assert_eq!(base[1], q(-21, 200));
        assert_eq!(
            base,
            nekrasov_sw_limit(&[q(2, 1), q(-3, 1), q(1, 1)], 3).unwrap()
        );
        let scale = q(3, 2);
        let scaled = coulomb.map(|c| c * &scale);
        let scaled = nekrasov_sw_limit(&scaled, 3).unwrap();
        for (k, (original, rescaled)) in base.iter().zip(scaled).enumerate().skip(1) {
            assert_eq!(
                *original,
                rescaled * scale.pow(6 * i32::try_from(k).unwrap() - 2)
            );
        }
    }

    #[test]
    fn zero_order_and_invalid_inputs_have_defined_outcomes() {
        let good = [q(1, 1), q(-1, 1)];
        assert_eq!(
            nekrasov_partition_function(&good, &q(0, 1), &q(0, 1), 0).unwrap(),
            [q(1, 1)]
        );
        assert_eq!(nekrasov_sw_limit(&good, 0).unwrap(), [q(0, 1)]);
        assert_eq!(nekrasov_sw_limit(&[], 3), Err(NekrasovError::Rank));
        assert_eq!(
            nekrasov_sw_limit(&[q(1, 1), q(2, 1)], 3),
            Err(NekrasovError::NotTraceless)
        );
        assert_eq!(
            nekrasov_sw_limit(&[q(1, 1), q(-2, 1), q(1, 1)], 3),
            Err(NekrasovError::CoincidentCoulomb {
                first: 0,
                second: 2
            })
        );
        assert_eq!(
            nekrasov_sw_limit(&good, 4),
            Err(NekrasovError::LimitOrder { order: 4 })
        );
        assert_eq!(
            nekrasov_partition_function(&good, &q(1, 1), &q(1, 1), 2),
            Err(NekrasovError::SingularWeight { instanton: 1 })
        );
        assert_eq!(
            nekrasov_partition_function(&[q(7, 1), q(-7, 1)], &q(1, 1), &q(1, 1), 2),
            Err(NekrasovError::SingularWeight { instanton: 2 })
        );
    }

    #[test]
    fn numeric_nekrasov_budget_precedes_diagrams_and_weight_evaluation() {
        let good = [q(1, 1), q(-1, 1)];
        let zero = q(0, 1);
        for order in [MAX_NUMERIC_INSTANTON_ORDER + 1, usize::MAX] {
            assert_eq!(
                nekrasov_partition_function(&good, &zero, &zero, order),
                Err(NekrasovError::LimitOrder { order })
            );
        }
        // At charge two there are 2N + C(N,2) points: 989 for N=43, 1080 for N=45.
        // A resonant parameter distinguishes accepted work from preflight rejection.
        let evaluate = |radius: i64| {
            let colors = (-radius..=radius).map(|i| q(i, 1)).collect::<Vec<_>>();
            nekrasov_partition_function(&colors, &zero, &zero, 2)
        };
        assert_eq!(
            evaluate(21),
            Err(NekrasovError::SingularWeight { instanton: 1 })
        );
        assert_eq!(
            evaluate(22),
            Err(NekrasovError::SymbolicFixedPointBudget { instanton: 2 })
        );
    }

    #[test]
    fn large_finite_partition_is_reproducible_across_rayon_pool_sizes() {
        let compute =
            || nekrasov_partition_function(&[q(2, 1), q(-2, 1)], &q(1, 10), &q(-1, 13), 5).unwrap();
        let single = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let multiple = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        assert_eq!(single.install(compute), multiple.install(compute));
    }

    #[test]
    fn rational_nekrasov_coefficients_reproduce_the_numeric_partition_function() {
        use std::collections::HashMap;

        use symrs_algebra::Symbol;
        use symrs_algebra::rational::rational_function::RationalFunction;

        let a = RationalFunction::variable(Symbol::new("a"));
        let coulomb = [a.clone(), a.neg()];
        let one = RationalFunction::from_rational(q(1, 1));
        let minus_one = RationalFunction::from_rational(q(-1, 1));
        let symbolic = nekrasov_partition_function_rational(&coulomb, &one, &minus_one, 1).unwrap();
        let point = HashMap::from([(Symbol::new("a"), q(3, 1))]);
        assert_eq!(symbolic[1].value().evaluate(&point).unwrap(), q(1, 18));
        assert!(!symbolic[1].conditions().is_empty());

        let e1 = RationalFunction::from_rational(q(2, 1));
        let e2 = RationalFunction::from_rational(q(3, 1));
        let symbolic = nekrasov_partition_function_rational(&coulomb, &e1, &e2, 2).unwrap();
        let numeric =
            nekrasov_partition_function(&[q(7, 1), q(-7, 1)], &q(2, 1), &q(3, 1), 2).unwrap();
        let point = HashMap::from([(Symbol::new("a"), q(7, 1))]);
        assert_eq!(symbolic.len(), numeric.len());
        for (coefficient, expected) in symbolic.iter().zip(&numeric) {
            assert_eq!(&coefficient.value().evaluate(&point).unwrap(), expected);
        }
    }

    #[test]
    fn symbolic_nekrasov_budget_is_independent_of_the_numeric_path() {
        use symrs_algebra::rational::rational_function::RationalFunction;

        let mut values = (0..15).map(|i| q(1000 * i, 1)).collect::<Vec<_>>();
        values.push(q(-105_000, 1));
        let coulomb = values
            .into_iter()
            .map(RationalFunction::from_rational)
            .collect::<Vec<_>>();
        let one = RationalFunction::from_rational(q(1, 1));
        let two = RationalFunction::from_rational(q(2, 1));
        assert!(matches!(
            nekrasov_partition_function_rational(
                &coulomb,
                &one,
                &two,
                MAX_SYMBOLIC_INSTANTON_ORDER + 1,
            ),
            Err(NekrasovError::SymbolicOrder { .. })
        ));
        assert!(matches!(
            nekrasov_partition_function_rational(&coulomb, &one, &two, 2),
            Err(NekrasovError::SymbolicFixedPointBudget { instanton: 2 })
        ));
    }

    fn mul_truncated(a: &[BigRational], b: &[BigRational]) -> Vec<BigRational> {
        (0..a.len())
            .map(|n| (0..=n).map(|j| &a[j] * &b[n - j]).sum())
            .collect()
    }

    fn integer(value: usize) -> BigRational {
        BigRational::from_integer(value.into())
    }

    fn q(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }
}
