use num_integer::Integer;

use super::*;

#[test]
fn genus_one_through_three_match_prime_field_and_quadratic_enumeration() {
    let p = 5;
    let quadratic = [2, 0, 1];
    let field = FiniteFieldExtension::new(p, &quadratic).unwrap();
    for g in 1..=3 {
        let mut equation = vec![vec![0]; 2 * g + 2];
        equation[1] = vec![p - 1];
        equation[2 * g + 1] = vec![1];
        let base =
            HyperellipticCurve::over_prime(p, &equation.iter().map(|a| a[0]).collect::<Vec<_>>())
                .unwrap();
        let zeta = base.zeta(KedlayaLimits::default()).unwrap();
        assert_eq!(base.genus(), g);
        assert_eq!(
            zeta.point_count(),
            &BigInt::from(enumerate(p, &[0, 1], &equation))
        );
        let coeffs = zeta.numerator();
        let trace_squared = &coeffs[1] * &coeffs[1] - 2 * &coeffs[2];
        assert_eq!(
            BigInt::from(p * p + 1) - trace_squared,
            BigInt::from(enumerate(p, &quadratic, &equation))
        );

        // Nonsquare leading coefficient in F_25: ζ²=3 and Norm(ζ)=2.
        // This twist needs the actual semilinear action, not M².
        equation[1] = vec![0, p - 1];
        equation[2 * g + 1] = vec![0, 1];
        let curve = HyperellipticCurve::new(field.clone(), &equation).unwrap();
        let zeta = curve.zeta(KedlayaLimits::default()).unwrap();
        assert_eq!(
            zeta.point_count(),
            &BigInt::from(enumerate(p, &quadratic, &equation))
        );
        assert_eq!(
            zeta.numerator().last(),
            Some(&BigInt::from(p * p).pow(g as u32))
        );
        assert_eq!(zeta.frobenius().scaled_residues().rows(), 2 * g);
    }
}

#[test]
fn genus_three_in_characteristic_three_certifies_full_numerator_and_scaled_matrix() {
    let p = 3;
    let coeffs = [1, 1, 0, 0, 0, 0, 0, 2];
    let equation: Vec<_> = coeffs.iter().map(|&a| vec![a]).collect();
    let curve = HyperellipticCurve::over_prime(p, &coeffs).unwrap();
    let zeta = curve.zeta(KedlayaLimits::default()).unwrap();
    let moduli: &[&[u64]] = &[&[0, 1], &[1, 0, 1], &[2, 2, 0, 1]];
    let power_sums: Vec<_> = moduli
        .iter()
        .enumerate()
        .map(|(i, f)| {
            BigInt::from(p.pow(i as u32 + 1) + 1) - BigInt::from(enumerate(p, f, &equation))
        })
        .collect();
    let mut oracle = vec![BigInt::from(1)];
    for k in 1..=3 {
        let coefficient: BigInt = oracle
            .iter()
            .zip(power_sums[..k].iter().rev())
            .map(|(c, s)| c * s)
            .sum();
        oracle.push(-coefficient / k);
    }
    for k in (0..3).rev() {
        oracle.push(BigInt::from(p).pow((3 - k) as u32) * &oracle[k]);
    }
    assert_eq!(zeta.numerator(), oracle);
    assert_eq!(zeta.frobenius().scale(), 1);
    let scaled = zeta.frobenius().scaled_residues();
    let trace: BigInt = (0..scaled.rows())
        .filter_map(|i| scaled[(i, i)].first())
        .sum();
    assert!(
        (trace - p * &power_sums[0])
            .is_multiple_of(&BigInt::from(p).pow(zeta.frobenius().precision()),)
    );
}

#[test]
fn characteristic_three_quadratic_extension_preserves_nonintegral_basis_scaling() {
    let p = 3;
    let modulus = [1, 0, 1];
    let field = FiniteFieldExtension::new(p, &modulus).unwrap();
    // Multiply the squarefree polynomial 2x^7+x+1 by the nonsquare 1+ζ.
    let equation = vec![
        vec![1, 1],
        vec![1, 1],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![2, 2],
    ];
    let curve = HyperellipticCurve::new(field, &equation).unwrap();
    let zeta = curve.zeta(KedlayaLimits::default()).unwrap();
    assert_eq!(
        zeta.point_count(),
        &BigInt::from(enumerate(p, &modulus, &equation))
    );
    assert_eq!(zeta.frobenius().scale(), 2);
}

#[test]
fn mixed_coefficients_use_lifted_frobenius_in_quadratic_and_cubic_fields() {
    for (p, polynomial, equation) in [
        (
            5,
            vec![2, 0, 1],
            vec![vec![1, 1], vec![1], vec![], vec![], vec![], vec![0, 1]],
        ),
        (
            3,
            vec![2, 2, 0, 1],
            vec![vec![1], vec![0, 1, 1], vec![], vec![1]],
        ),
    ] {
        let field = FiniteFieldExtension::new(p, &polynomial).unwrap();
        let curve = HyperellipticCurve::new(field, &equation).unwrap();
        let result = curve.zeta(KedlayaLimits::default()).unwrap();
        assert_eq!(
            result.point_count(),
            &BigInt::from(enumerate(p, &polynomial, &equation))
        );
    }
}

#[test]
fn sextic_zeta_removes_the_signed_infinity_eigenvalue() {
    let p = 11u64;
    // The first and last sextics have roots 5 and 0, respectively.
    // The other two have no rational branch point.
    for (constant, leading, sign) in [(1, 1, 1), (2, 1, 1), (1, 2, -1), (0, 2, -1)] {
        let coefficients = [constant, 1, 0, 0, 0, 0, leading];
        let curve = HyperellipticCurve::over_prime(p, &coefficients).unwrap();
        let zeta = curve.zeta(KedlayaLimits::default()).unwrap();
        assert_eq!(curve.genus(), 2);
        let equation: Vec<_> = coefficients.iter().map(|&a| vec![a]).collect();
        let points = BigInt::from(enumerate(p, &[0, 1], &equation));
        let quadratic_points = BigInt::from(enumerate(p, &[1, 0, 1], &equation));
        assert_eq!(zeta.point_count(), &points);
        let c1: BigInt = points - p - 1;
        let c2 = (quadratic_points - p * p - 1 + &c1 * &c1) / 2;
        assert_eq!(
            zeta.numerator(),
            [
                BigInt::from(1),
                c1.clone(),
                c2,
                p * &c1,
                BigInt::from(p * p)
            ]
        );
        let matrix = zeta.frobenius().scaled_residues();
        assert_eq!(matrix.rows(), 5);
        let trace: BigInt = (0..matrix.rows())
            .filter_map(|i| matrix[(i, i)].first())
            .sum();
        let expected =
            BigInt::from(p).pow(zeta.frobenius().scale()) * (BigInt::from(sign) * p - c1);
        assert!(
            (trace - expected).is_multiple_of(&BigInt::from(p).pow(zeta.frobenius().precision()))
        );
    }
}

#[test]
fn even_degree_uses_the_extension_character_with_scaled_frobenius() {
    let p = 3;
    let modulus = [1, 0, 1];
    let field = FiniteFieldExtension::new(p, &modulus).unwrap();
    // In F_9, 2 is square but 1 + ζ has nonsquare norm 2.
    for leading in [vec![2], vec![1, 1]] {
        let equation = vec![vec![1], vec![1], vec![], vec![], vec![], vec![], leading];
        let curve = HyperellipticCurve::new(field.clone(), &equation).unwrap();
        let zeta = curve.zeta(KedlayaLimits::default()).unwrap();
        assert_eq!(
            zeta.point_count(),
            &BigInt::from(enumerate(p, &modulus, &equation))
        );
        assert_eq!(zeta.numerator().len(), 5);
        assert_eq!(zeta.frobenius().scale(), 2);
    }
}

#[test]
fn quartic_and_octic_counts_match_prime_and_quadratic_enumeration() {
    let p = 5;
    for degree in [4, 8] {
        let mut coefficients = vec![0; degree + 1];
        coefficients[1] = 1;
        coefficients[degree] = 2;
        let curve = HyperellipticCurve::over_prime(p, &coefficients).unwrap();
        let zeta = curve.zeta(KedlayaLimits::default()).unwrap();
        assert_eq!(curve.genus(), degree / 2 - 1);
        let equation: Vec<_> = coefficients.iter().map(|&a| vec![a]).collect();
        assert_eq!(
            zeta.point_count(),
            &BigInt::from(enumerate(p, &[0, 1], &equation))
        );
        let c = zeta.numerator();
        assert_eq!(c.len(), degree - 1);
        assert_eq!(
            BigInt::from(p * p + 1) - &c[1] * &c[1] + 2 * &c[2],
            BigInt::from(enumerate(p, &[2, 0, 1], &equation))
        );
    }
}

#[test]
fn high_degree_curve_accepts_explicit_work_limits_and_cancellation() {
    let mut coefficients = vec![0; 259];
    coefficients[258] = 1;
    coefficients[1] = 1;
    let curve = HyperellipticCurve::over_prime(3, &coefficients).unwrap();
    assert_eq!(curve.genus(), 128);
    let limit = KedlayaLimits::default().with_max_genus(127);
    assert!(matches!(curve.zeta(limit), Err(AntError::ResourceLimit(_))));
    let cancelled = symrs_core::with_timeout(std::time::Duration::ZERO, || {
        curve.zeta(KedlayaLimits::default())
    });
    assert!(matches!(cancelled, Err(AntError::Cancelled(_))));
}

#[test]
fn rejects_non_curves_and_exhausted_precision_or_work_limits() {
    assert!(matches!(
        HyperellipticCurve::over_prime(15, &[1, 0, 0, 1]),
        Err(AntError::NotPrime(15))
    ));
    assert!(matches!(
        HyperellipticCurve::over_prime(2, &[1, 0, 0, 1]),
        Err(AntError::Unsupported(_))
    ));
    for coefficients in [&[1, 0, 1][..], &[0, 0, 0, 1], &[1, 0, 2, 0, 1]] {
        assert!(matches!(
            HyperellipticCurve::over_prime(5, coefficients),
            Err(AntError::InvalidInput(_))
        ));
    }
    let field = FiniteFieldExtension::new(5, &[2, 0, 1]).unwrap();
    let curve = HyperellipticCurve::new(field, &[vec![1], vec![1], vec![], vec![1]]).unwrap();
    let limits = KedlayaLimits::default();
    for bound in [
        limits.with_max_genus(0),
        limits.with_max_extension_degree(1),
        limits.with_max_polynomial_degree(5),
        limits.with_max_work_digits(0),
    ] {
        assert!(matches!(curve.zeta(bound), Err(AntError::ResourceLimit(_))));
    }
}

fn enumerate(p: u64, modulus: &[u64], equation: &[Vec<u64>]) -> u64 {
    let n = modulus.len() - 1;
    let q = p.pow(n as u32);
    let elements: Vec<Vec<u64>> = (0..q)
        .map(|a| (0..n).map(|k| a / p.pow(k as u32) % p).collect())
        .collect();
    let encode =
        |coords: &[u64]| -> usize { coords.iter().rev().fold(0, |sum, c| sum * p + c) as usize };
    let mut squares = vec![0; q as usize];
    for y in &elements {
        squares[encode(&product(y, y, p, modulus))] += 1;
    }
    let infinity = if equation.len().is_multiple_of(2) {
        1
    } else {
        squares[encode(equation.last().unwrap())]
    };
    infinity
        + elements
            .iter()
            .map(|x| {
                let value = equation.iter().rev().fold(vec![0; n], |acc, c| {
                    let mut next = product(&acc, x, p, modulus);
                    for (dest, a) in next.iter_mut().zip(c) {
                        *dest = (*dest + a) % p;
                    }
                    next
                });
                squares[encode(&value)]
            })
            .sum::<u64>()
}

fn product(a: &[u64], b: &[u64], p: u64, modulus: &[u64]) -> Vec<u64> {
    let n = modulus.len() - 1;
    let mut product = vec![0; 2 * n - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            product[i + j] = (product[i + j] + x * y) % p;
        }
    }
    for k in (n..product.len()).rev() {
        for j in 0..n {
            let correction = product[k] * modulus[j] % p;
            product[k - n + j] = (product[k - n + j] + p - correction) % p;
        }
    }
    product.truncate(n);
    product
}
