use super::*;

fn q(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

fn polynomial(values: &[i64]) -> UniPolynomial {
    UniPolynomial::from_coefficients(values.iter().copied().map(q))
}

#[test]
fn euler_series_detects_stokes_pole_and_distinguishes_laterals() {
    let t = Symbol::new("t");
    let series = [1, 1, 2, 6, 24].map(q);
    let borel = borel_transform(&series).unwrap();
    assert_eq!(borel, vec![q(1); series.len()]);
    let transform = pade(&borel, &t, 2, 2).unwrap();
    assert_eq!(
        transform,
        polynomial(&[1])
            .to_rational_function(&polynomial(&[1, -1]), &t)
            .unwrap()
    );
    let d = GaussianRational::one();
    let pole = poles_on_ray(&transform, &t, &d).unwrap().pop().unwrap();
    assert!(pole.parameter.isolating_interval().contains(&q(1)));
    assert_eq!(
        pole.parameter.polynomial(),
        &polynomial(&[-1, 1]).to_polynomial(&t)
    );
    assert_eq!(pole.multiplicity, 1);
    assert!(matches!(
        borel_laplace(&transform, &t, d.clone(), LaplaceSide::Direct),
        Err(AsymptoticsError::Degenerate(_))
    ));
    let upper = borel_laplace(&transform, &t, d.clone(), LaplaceSide::Counterclockwise).unwrap();
    let lower = borel_laplace(&transform, &t, d, LaplaceSide::Clockwise).unwrap();
    assert_eq!(upper.poles(), &[pole]);
    assert_ne!(upper.contour(), lower.contour());
    let opposite = GaussianRational::from_integer(-1);
    let direct = borel_laplace(&transform, &t, opposite, LaplaceSide::Direct).unwrap();
    assert!(direct.poles().is_empty());
}

#[test]
fn pade_rejects_a_system_without_a_regular_denominator() {
    assert!(matches!(
        pade(&[q(0), q(1)], &Symbol::new("t"), 0, 1),
        Err(AsymptoticsError::Degenerate(_))
    ));
}

#[test]
fn ray_isolation_cancels_holes_and_keeps_algebraic_pole_order() {
    let t = Symbol::new("t");
    let removable = polynomial(&[-1, 1]);
    let base = polynomial(&[2, 0, 1]);
    let transform = removable
        .to_rational_function(&removable.mul(&base).mul(&base), &t)
        .unwrap();
    assert!(
        poles_on_ray(&transform, &t, &GaussianRational::one())
            .unwrap()
            .is_empty()
    );
    let poles = poles_on_ray(&transform, &t, &GaussianRational::imaginary_unit()).unwrap();
    assert_eq!(poles.len(), 1);
    assert_eq!(poles[0].multiplicity, 2);
    let root = &poles[0].parameter;
    assert_eq!(
        root.polynomial(),
        &polynomial(&[-2, 0, 1]).to_polynomial(&t)
    );
}

#[test]
fn transseries_arithmetic_intersects_precisions_and_cancels_sectors() {
    let a = GevreyTransseries::new(
        2,
        q(3),
        [
            (q(0), polynomial(&[1, 2, 3])),
            (q(1), polynomial(&[2])),
            (q(3), polynomial(&[9])),
        ],
    )
    .unwrap();
    let b = GevreyTransseries::new(
        1,
        q(1),
        [(q(0), polynomial(&[3, 4])), (q(1), polynomial(&[-2]))],
    )
    .unwrap();
    let sum = a.add(&b).unwrap();
    assert_eq!(sum.truncation(), (1, &q(1)));
    assert_eq!(
        sum.sectors(),
        &BTreeMap::from([(q(0), polynomial(&[4, 6]))])
    );
    let product = a.mul(&b).unwrap();
    assert_eq!(product.truncation(), (1, &q(1)));
    assert_eq!(
        product.sectors(),
        &BTreeMap::from([(q(0), polynomial(&[3, 10])), (q(1), polynomial(&[4, 4]))])
    );
}
