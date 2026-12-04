use super::*;
use symrs_core::ExprView;

#[test]
fn high_temperature_coefficients_match_free_boundary_spin_sums() {
    const ORDER: usize = 12;
    let mut expected = finite_lattice_log(ORDER, ORDER / 2 + 2, free_boundary_partition);
    // Restore the infinite lattice's factor cosh(K)^2 per site.
    for n in 1..=ORDER / 2 {
        expected[2 * n] += BigRational::new(1.into(), n.into());
    }
    assert_eq!(high_temperature_series(ORDER).unwrap(), expected);
}

#[test]
fn low_temperature_coefficients_match_fixed_boundary_spin_sums() {
    const ORDER: usize = 12;
    let expected = finite_lattice_log(ORDER, ORDER / 2, fixed_boundary_partition);
    assert_eq!(low_temperature_series(ORDER).unwrap(), expected);
}

#[test]
fn arbitrary_truncation_checks_a_coefficient_far_beyond_the_spin_sum() {
    let through_80 = low_temperature_series(80).unwrap();
    let through_81 = low_temperature_series(81).unwrap();
    assert_eq!(through_80, through_81[..81]);
    assert!(through_81[81].is_zero());
    assert_eq!(through_80[80], direct_integral_coefficient(40));
    assert_eq!(low_temperature_series(0).unwrap(), [BigRational::zero()]);
    assert_eq!(
        high_temperature_series(1).unwrap(),
        [ratio(0, 1), ratio(0, 1)]
    );
    assert!(matches!(
        low_temperature_series(usize::MAX),
        Err(IsingError::SeriesOrderTooLarge { order: usize::MAX })
    ));
    assert!(matches!(
        low_temperature_series(usize::MAX - 1),
        Err(IsingError::SeriesOrderTooLarge { .. })
    ));
}

#[test]
fn dual_weight_is_an_exact_involution_with_reciprocal_sinh() {
    for weight in [ratio(1, 8), ratio(1, 3), ratio(7, 8)] {
        let dual = kramers_wannier_dual_weight(&weight).unwrap();
        assert_eq!(kramers_wannier_dual_weight(&dual).unwrap(), weight);
        let sinh = |t: &BigRational| (t + t) / (BigRational::one() - t.pow(2));
        assert_eq!(sinh(&weight) * sinh(&dual), BigRational::one());
    }
    assert_eq!(
        kramers_wannier_dual_weight(&ratio(0, 1)).unwrap(),
        ratio(1, 1)
    );
    assert_eq!(
        kramers_wannier_dual_weight(&ratio(1, 1)).unwrap(),
        ratio(0, 1)
    );
    for invalid in [
        ratio(-1, 2),
        ratio(3, 2),
        BigRational::new_raw(1.into(), 0.into()),
    ] {
        assert!(matches!(
            kramers_wannier_dual_weight(&invalid),
            Err(IsingError::InvalidDualWeight)
        ));
    }
}

#[test]
fn magnetization_vanishes_up_to_the_critical_point_and_is_an_exact_root_below() {
    for s in [ratio(0, 1), ratio(9, 10), ratio(1, 1)] {
        assert_eq!(spontaneous_magnetization(&s).unwrap(), Expr::integer(0));
    }
    let magnetization = spontaneous_magnetization(&ratio(2, 1)).unwrap();
    let ExprView::RationalPow { base, exponent } = magnetization.view() else {
        panic!("expected the positive eighth root, got {magnetization}");
    };
    assert_eq!(base.as_rational(), Some(&ratio(15, 16)));
    assert_eq!(exponent, &ratio(1, 8));
    for invalid in [ratio(-1, 1), BigRational::new_raw(1.into(), 0.into())] {
        assert!(matches!(
            spontaneous_magnetization(&invalid),
            Err(IsingError::InvalidMagnetizationParameter)
        ));
    }
}

#[test]
fn critical_coupling_solves_the_self_dual_condition() {
    use symrs::math::numeric::optimize_for_evaluation;

    let critical = critical_coupling();
    assert!(critical.domain_conditions().is_empty());
    let numerical = optimize_for_evaluation(&critical)
        .unwrap()
        .eval_point_f64(&[])
        .unwrap();
    assert!(((2.0 * numerical).sinh() - 1.0).abs() < 1e-14);
}

// The rectangular second difference of log Z in both dimensions selects
// linked clusters with that exact bounding box, once per site. Summing the
// second differences over w+h <= bound telescopes to the four diagonals
// with weights [1, -3, 3, -1]. A linked cluster's union is connected.
// Free-boundary even graphs must cross each internal cut at least twice,
// so their lowest order is 2(w+h-2). Fixed-boundary spin droplets require
// two walls in each occupied row and column, hence order at least 2(w+h).
fn finite_lattice_log(
    order: usize,
    max_dimension_sum: usize,
    partition: fn(usize, usize, usize) -> Vec<i64>,
) -> Vec<BigRational> {
    let mut per_site = vec![BigRational::zero(); order + 1];
    for (offset, weight) in [1, -3, 3, -1].into_iter().enumerate() {
        let dimension_sum = max_dimension_sum - offset;
        for width in 1..dimension_sum {
            let height = dimension_sum - width;
            let logarithm = log_partition(&partition(width, height, order));
            for (coefficient, contribution) in per_site.iter_mut().zip(logarithm) {
                *coefficient += contribution * BigInt::from(weight);
            }
        }
    }
    per_site
}

fn free_boundary_partition(width: usize, height: usize, order: usize) -> Vec<i64> {
    let bonds = height * (width - 1) + width * (height - 1);
    let mut histogram = vec![0_i64; bonds + 1];
    for spins in 0..(1 << (width * height)) {
        histogram[broken_bonds(spins, width, height, false)] += 1;
    }
    // Divide Z by 2^(sites) cosh(K)^(bonds). Each aligned bond contributes
    // 1+t and each broken bond contributes 1-t instead of a Boltzmann factor.
    let mut weights = vec![0; order + 1];
    for (broken, count) in histogram.into_iter().enumerate() {
        if count == 0 {
            continue;
        }
        let mut polynomial = vec![0; order + 1];
        polynomial[0] = count;
        for bond in 0..bonds {
            let sign = if bond < broken { -1 } else { 1 };
            for n in (1..=order).rev() {
                polynomial[n] += sign * polynomial[n - 1];
            }
        }
        for (sum, coefficient) in weights.iter_mut().zip(polynomial) {
            *sum += coefficient;
        }
    }
    let spin_count = 1 << (width * height);
    for coefficient in &mut weights {
        assert_eq!(*coefficient % spin_count, 0);
        *coefficient /= spin_count;
    }
    weights
}

fn fixed_boundary_partition(width: usize, height: usize, order: usize) -> Vec<i64> {
    let mut weights = vec![0; order + 1];
    for spins in 0..(1 << (width * height)) {
        let broken = broken_bonds(spins, width, height, true);
        if broken <= order {
            weights[broken] += 1;
        }
    }
    weights
}

fn broken_bonds(spins: u64, width: usize, height: usize, fixed_plus: bool) -> usize {
    let down = |row, col| usize::from((spins >> (row * width + col)) & 1_u64 != 0);
    let mut broken = 0;
    for row in 0..height {
        for col in 0..width {
            let spin = down(row, col);
            if col + 1 < width {
                broken += spin ^ down(row, col + 1);
            } else if fixed_plus {
                broken += spin;
            }
            if row + 1 < height {
                broken += spin ^ down(row + 1, col);
            } else if fixed_plus {
                broken += spin;
            }
            if fixed_plus {
                broken += spin * (usize::from(row == 0) + usize::from(col == 0));
            }
        }
    }
    broken
}

fn log_partition(z: &[i64]) -> Vec<BigRational> {
    assert_eq!(z[0], 1);
    let mut logarithm = vec![BigRational::zero(); z.len()];
    // Solve Z' = Z (log Z)' coefficient-by-coefficient.
    for n in 1..z.len() {
        let mut derivative = BigRational::from_integer(BigInt::from(n) * z[n]);
        for j in 1..n {
            derivative -= &logarithm[j] * (BigInt::from(j) * z[n - j]);
        }
        logarithm[n] = derivative / BigInt::from(n);
    }
    logarithm
}

fn direct_integral_coefficient(n: usize) -> BigRational {
    let mut coefficient =
        BigRational::new((if n.is_multiple_of(2) { -1 } else { 1 }).into(), n.into());
    for m in 1..=n {
        // Expand (1-x)^(2m)/(1+x)^(4m) using two binomial series instead of Horner/derivatives.
        let mut q_power = (0..=(n - m).min(2 * m))
            .map(|j| choose(2 * m, j) * choose(4 * m + n - m - j - 1, n - m - j))
            .sum::<BigInt>();
        if !(n - m).is_multiple_of(2) {
            q_power = -q_power;
        }
        coefficient -= BigRational::new(choose(2 * m, m).pow(2) * q_power, (4 * m).into());
    }
    coefficient
}

fn choose(n: usize, k: usize) -> BigInt {
    (1..=k).fold(BigInt::one(), |acc, j| acc * (n + 1 - j) / j)
}

fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
