use super::*;

#[test]
fn exhaustive_small_prime_group_law_and_scalar_multiplication() {
    let curve = prime_curve(5, 4, 0);
    let points = rational_points(&curve);
    let identity = curve.identity();
    assert_eq!(points.len(), 8);
    for p in &points {
        assert_eq!(curve.add(p, &identity).unwrap(), *p);
        assert!(
            curve
                .add(p, &curve.negate(p).unwrap())
                .unwrap()
                .is_identity()
        );
        assert_eq!(curve.double(p).unwrap(), curve.add(p, p).unwrap());
        let mut multiple = identity;
        for n in 0u64..=16 {
            assert_eq!(curve.scalar_mul(p, &n.into()).unwrap(), multiple);
            multiple = curve.add(&multiple, p).unwrap();
        }
        for q in &points {
            let sum = curve.add(p, q).unwrap();
            assert_eq!(curve.add(q, p).unwrap(), sum);
            for r in &points {
                assert_eq!(
                    curve.add(&sum, r).unwrap(),
                    curve.add(p, &curve.add(q, r).unwrap()).unwrap()
                );
            }
        }
    }
    let q = curve.point(2, 1).unwrap();
    assert_eq!(curve.point_order(&q, bound(4)), Ok(4));
    assert_eq!(
        curve.point_order(&q, bound(3)),
        Err(EccError::PointOrderLimit { bound: bound(3) })
    );
    assert_eq!(curve.point_order(&identity, bound(1)), Ok(1));
    let huge = (BigUint::from(1u8) << 80usize) + 1u8;
    assert_eq!(curve.scalar_mul(&q, &huge), Ok(q));
}

#[test]
fn curve_inputs_validate_fields_equations_and_bit_limits() {
    assert!(matches!(
        PrimeCurve::new(PrimeField::new(3).unwrap(), 1, 1),
        Err(EccError::UnsupportedCharacteristic { characteristic: 3 })
    ));
    let curve = prime_curve(5, 4, 0);
    assert_eq!(
        PrimeCurve::new(curve.field(), 0, 0),
        Err(EccError::SingularCurve)
    );
    assert_eq!(curve.point(0, 1), Err(EccError::PointNotOnCurve));
    assert_eq!(curve.point(7, 6), curve.point(2, 1));
    assert_eq!(
        curve.add(&curve.identity(), &prime_curve(5, 0, 1).identity()),
        Err(EccError::DifferentCurves)
    );
    let scalar = BigUint::from(1u8) << MAX_SCALAR_BITS;
    let error = EccError::ScalarBitLimit {
        bits: MAX_SCALAR_BITS + 1,
        max: MAX_SCALAR_BITS,
    };
    assert_eq!(
        curve.scalar_mul(&curve.identity(), &scalar),
        Err(error.clone())
    );
    let field = FiniteExtField::new(5, &[3, 0, 1]).unwrap();
    let extension = curve.extend(field.clone()).unwrap();
    let foreign = FiniteExtField::new(5, &[2, 0, 1]).unwrap();
    assert_eq!(
        extension.point(foreign.zero(), field.zero()),
        Err(EccError::DifferentFields)
    );
    assert_eq!(
        extension.scalar_mul(&extension.identity(), &scalar),
        Err(error)
    );
    assert_eq!(
        extension.embed_prime(&prime_curve(5, 0, 1).identity()),
        Err(EccError::DifferentCurves)
    );
    assert_eq!(
        extension.embed_prime(&prime_curve(7, 0, 1).identity()),
        Err(EccError::DifferentFields)
    );
    assert_eq!(
        ExtensionCurve::new(field.clone(), field.zero(), field.zero()),
        Err(EccError::SingularCurve)
    );
    let nonconstant_b = field.element(&[0, 1]).unwrap();
    let native = ExtensionCurve::new(field.clone(), field.zero(), nonconstant_b.clone()).unwrap();
    assert_eq!(native.coefficients(), (&field.zero(), &nonconstant_b));
}

#[test]
fn division_polynomials_vanish_exactly_at_finite_torsion() {
    for curve in [
        prime_curve(5, 0, 1),
        prime_curve(5, 4, 0),
        prime_curve(13, 2, 2),
    ] {
        let points = rational_points(&curve);
        for n in 0..=MAX_DIVISION_POLYNOMIAL_INDEX {
            let psi = curve.division_polynomial(n).unwrap();
            assert_eq!(psi.has_two_y_factor(), n != 0 && n.is_multiple_of(2));
            for p in &points[1..] {
                let (x, y) = p.coordinates().unwrap();
                let field = curve.field();
                let value = psi
                    .x_polynomial()
                    .coefficients()
                    .iter()
                    .rev()
                    .fold(0, |v, &c| field.add(field.multiply(v, x), c));
                let vanishes = value == 0 || (psi.has_two_y_factor() && y == 0);
                let multiple = curve.scalar_mul(p, &n.into()).unwrap();
                assert_eq!(vanishes, multiple.is_identity(), "{curve:?} {n} {p:?}");
            }
        }
    }
    let curve = prime_curve(29, 2, 3);
    assert_eq!(
        curve
            .division_polynomial(21)
            .unwrap()
            .x_polynomial()
            .degree(),
        Some(220)
    );
    assert_eq!(
        curve
            .division_polynomial(22)
            .unwrap()
            .x_polynomial()
            .degree(),
        Some(240)
    );
    let index = MAX_DIVISION_POLYNOMIAL_INDEX + 1;
    assert_eq!(
        curve.division_polynomial(index),
        Err(EccError::DivisionIndexLimit {
            index,
            max: MAX_DIVISION_POLYNOMIAL_INDEX
        })
    );
}

#[test]
fn weil_pairing_is_nondegenerate_and_bilinear_on_full_prime_torsion() {
    let three = prime_curve(7, 0, 2);
    let p3 = three.point(0, 3).unwrap();
    let q3 = three.point(3, 1).unwrap();
    // Both are flexes: f_P(Q) = 2 and f_Q(P) = 3 in F_7.
    assert_eq!(three.weil_pairing(&p3, &q3, 3), Ok(4));
    check_prime_weil_bilinearity(&three, &p3, &q3, 3);
    let two = prime_curve(5, 4, 0);
    assert_eq!(
        two.weil_pairing(&two.point(0, 0).unwrap(), &two.point(1, 0).unwrap(), 2),
        Ok(4)
    );
    let four = prime_curve(17, 1, 0);
    let p4 = four.point(1, 6).unwrap();
    let q4 = four.point(3, 8).unwrap();
    check_prime_weil_bilinearity(&four, &p4, &q4, 4);
}

#[test]
fn reduced_tate_pairing_is_bilinear_and_handles_divisor_intersections() {
    let curve = prime_curve(7, 0, 2);
    let p = curve.point(0, 3).unwrap();
    let q = curve.point(3, 1).unwrap();
    assert_eq!(curve.tate_pairing(&p, &q, 3), Ok(4));
    assert_eq!(curve.tate_pairing(&p, &p, 3), Ok(1));
    let points = rational_points(&curve);
    for x in &points {
        for y in &points {
            let sum = curve.add(x, y).unwrap();
            let f = curve.field();
            assert_eq!(
                curve.tate_pairing(&p, &sum, 3).unwrap(),
                f.multiply(
                    curve.tate_pairing(&p, x, 3).unwrap(),
                    curve.tate_pairing(&p, y, 3).unwrap()
                )
            );
            assert_eq!(
                curve.tate_pairing(&sum, &q, 3).unwrap(),
                f.multiply(
                    curve.tate_pairing(x, &q, 3).unwrap(),
                    curve.tate_pairing(y, &q, 3).unwrap()
                )
            );
        }
    }
    let two = prime_curve(5, 4, 0);
    let t = two.point(1, 0).unwrap();
    // x − 1 has leading coefficient (3·1² − 1)^−1 in the local parameter y.
    assert_eq!(two.tate_pairing(&t, &t, 2), Ok(4));
    assert_eq!(two.tate_pairing(&t, &two.point(2, 1).unwrap(), 2), Ok(1));
}

#[test]
fn extension_miller_pairings_match_an_exact_quadratic_fixture() {
    let prime = prime_curve(5, 0, 1);
    let base_point = prime.point(0, 1).unwrap();
    assert_eq!(
        prime.tate_pairing(&base_point, &base_point, 3),
        Err(EccError::MissingRootsOfUnity { order: 3 })
    );
    let field = FiniteExtField::new(5, &[3, 0, 1]).unwrap();
    let curve = prime.extend(field.clone()).unwrap();
    let p = curve.embed_prime(&base_point).unwrap();
    let q = curve
        .point(field.one(), field.element(&[0, 1]).unwrap())
        .unwrap();
    // For t² = 2, f_P(Q) = 1 − t and f_Q(P) = −1 − t.
    let zeta = field.element(&[2, 2]).unwrap();
    assert_eq!(zeta.pow(&3u64.into()).unwrap(), field.one());
    assert_eq!(curve.weil_pairing(&p, &q, 3).unwrap(), zeta);
    assert_eq!(curve.tate_pairing(&p, &q, 3).unwrap(), zeta);
    assert_eq!(
        curve.weil_pairing(&q, &p, 3).unwrap(),
        zeta.inverse().unwrap()
    );
    assert_eq!(curve.weil_pairing(&p, &p, 3).unwrap(), field.one());
    let sum = curve.add(&p, &q).unwrap();
    let double = curve.double(&q).unwrap();
    assert_eq!(curve.point_order(&sum, bound(3)), Ok(3));
    assert_eq!(curve.negate(&q).unwrap(), double);
    assert_eq!(
        curve
            .embed_prime(&prime.double(&base_point).unwrap())
            .unwrap(),
        curve.double(&p).unwrap()
    );
    assert_eq!(
        curve.weil_pairing(&sum, &double, 3).unwrap(),
        zeta.mul(&zeta).unwrap()
    );
    assert_eq!(
        curve.tate_pairing(&p, &double, 3).unwrap(),
        zeta.mul(&zeta).unwrap()
    );
}

#[test]
fn pairing_orders_and_torsion_are_validated_even_for_identity_arguments() {
    let curve = prime_curve(5, 4, 0);
    let p = curve.point(2, 1).unwrap();
    let zero = curve.identity();
    assert_eq!(
        curve.weil_pairing(&zero, &p, 2),
        Err(EccError::PointNotInTorsion { order: 2 })
    );
    assert_eq!(
        curve.weil_pairing(&p, &p, 2),
        Err(EccError::PointNotInTorsion { order: 2 })
    );
    assert_eq!(
        curve.tate_pairing(&p, &zero, 2),
        Err(EccError::PointNotInTorsion { order: 2 })
    );
    for order in [0, 1, 5, 10] {
        let err = EccError::InvalidPairingOrder {
            order,
            characteristic: 5,
        };
        assert_eq!(curve.weil_pairing(&zero, &zero, order), Err(err.clone()));
        assert_eq!(curve.tate_pairing(&zero, &zero, order), Err(err));
    }
}

#[test]
fn velu_degree_three_and_five_match_known_quotients_and_preserve_addition() {
    let facts = [
        (prime_curve(13, 2, 2), 3, (12, 5), (4, 9), (2, 1), (2, 5)),
        (prime_curve(19, 1, 14), 5, (11, 8), (12, 7), (1, 4), (8, 11)),
    ];
    for (source, order, (gx, gy), target, (px, py), image) in facts {
        let generator = source.point(gx, gy).unwrap();
        let isogeny = VeluIsogeny::from_generator(&generator, order).unwrap();
        assert_eq!(isogeny.degree(), order);
        assert_eq!(isogeny.source(), source);
        assert_eq!(isogeny.target().coefficients(), target);
        assert_eq!(
            isogeny
                .evaluate(&source.point(px, py).unwrap())
                .unwrap()
                .coordinates(),
            Some(image)
        );
        let mut kernel = isogeny.kernel().to_vec();
        kernel.reverse();
        let explicit = velu_isogeny(&source, &kernel).unwrap();
        assert_eq!(explicit.target(), isogeny.target());
        assert_eq!(explicit.kernel(), isogeny.kernel());
        check_isogeny(&isogeny);
    }
}

#[test]
fn velu_certifies_explicit_noncyclic_kernels_and_rejects_non_subgroups() {
    let curve = prime_curve(5, 4, 0);
    let zero = curve.identity();
    let p = curve.point(0, 0).unwrap();
    let q = curve.point(1, 0).unwrap();
    let r = curve.point(4, 0).unwrap();
    let isogeny = curve.velu_isogeny(&[p, zero, q, r]).unwrap();
    assert_eq!(isogeny.degree(), 4);
    check_isogeny(&isogeny);
    assert_eq!(
        curve.velu_isogeny(&[p]).unwrap_err(),
        EccError::KernelNotSubgroup
    );
    assert_eq!(
        velu_isogeny(&curve, &[zero, p, q]).unwrap_err(),
        EccError::KernelNotSubgroup
    );
    assert_eq!(
        velu_isogeny(&curve, &[zero, p, p]).unwrap_err(),
        EccError::DuplicateKernelPoint
    );
    assert_eq!(
        VeluIsogeny::from_generator(&p, 4).unwrap_err(),
        EccError::WrongKernelGeneratorOrder { order: 4 }
    );
    assert_eq!(
        VeluIsogeny::from_generator(&p, 1).unwrap_err(),
        EccError::WrongKernelGeneratorOrder { order: 1 }
    );
    assert_eq!(
        velu_isogeny(&curve, &[]).unwrap_err(),
        EccError::InvalidKernelOrder {
            order: 0,
            max: MAX_VELU_KERNEL_ORDER
        }
    );
    assert_eq!(
        isogeny.evaluate(&prime_curve(5, 0, 1).identity()),
        Err(EccError::DifferentCurves)
    );
    assert_eq!(
        velu_isogeny(&curve, &[zero, prime_curve(5, 0, 1).identity()]).unwrap_err(),
        EccError::DifferentCurves,
    );
    let identity_map = velu_isogeny(&curve, &[zero]).unwrap();
    assert_eq!(identity_map.target(), curve);
    assert_eq!(identity_map.evaluate(&p), Ok(p));
}

fn prime_curve(p: u64, a: u64, b: u64) -> PrimeCurve {
    PrimeCurve::new(PrimeField::new(p).unwrap(), a, b).unwrap()
}

fn bound(n: u64) -> NonZeroU64 {
    NonZeroU64::new(n).unwrap()
}

fn rational_points(curve: &PrimeCurve) -> Vec<PrimePoint> {
    let p = curve.field().characteristic();
    let mut points = vec![curve.identity()];
    for x in 0..p {
        for y in 0..p {
            if let Ok(point) = curve.point(x, y) {
                points.push(point);
            }
        }
    }
    points
}

fn check_prime_weil_bilinearity(curve: &PrimeCurve, p: &PrimePoint, q: &PrimePoint, order: u64) {
    let f = curve.field();
    let w = curve.weil_pairing(p, q, order).unwrap();
    assert_eq!(f.pow(w, order), 1);
    for i in 1..order {
        assert_ne!(f.pow(w, i), 1);
    }
    let mut combos = Vec::new();
    for a in 0..order {
        for b in 0..order {
            let ap = curve.scalar_mul(p, &a.into()).unwrap();
            let bq = curve.scalar_mul(q, &b.into()).unwrap();
            combos.push((a, b, curve.add(&ap, &bq).unwrap()));
        }
    }
    for (a, b, x) in &combos {
        for (c, d, y) in &combos {
            let determinant = (a * d + order * order - b * c) % order;
            assert_eq!(
                curve.weil_pairing(x, y, order).unwrap(),
                f.pow(w, determinant),
                "{x:?}, {y:?}"
            );
        }
    }
}

fn check_isogeny(isogeny: &VeluIsogeny) {
    let source = isogeny.source();
    let target = isogeny.target();
    let points = rational_points(&source);
    let images: Vec<_> = points
        .iter()
        .map(|p| isogeny.evaluate(p).unwrap())
        .collect();
    for (p, image_p) in points.iter().zip(&images) {
        assert_eq!(image_p.is_identity(), isogeny.kernel().contains(p));
        for (q, image_q) in points.iter().zip(&images) {
            let sum = source.add(p, q).unwrap();
            assert_eq!(
                isogeny.evaluate(&sum).unwrap(),
                target.add(image_p, image_q).unwrap()
            );
        }
    }
}
