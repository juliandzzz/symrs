use super::*;
use character::{su2_character, su2_singlet, su3_character, su3_singlet};
use plethysm::ibp_euler_coefficient;

#[test]
fn weyl_constant_terms_normalize_haar() {
    let doublet = su2_character(1);
    assert_eq!(su2_singlet(&doublet), BigInt::ZERO);
    assert_eq!(su2_singlet(&doublet.multiply(&doublet)), 1.into());
    assert_eq!(su2_singlet(&doublet.scaled_weights(2)), (-1).into());

    let triplet = su3_character(Su3Rep::new(1, 0));
    let antitriplet = su3_character(Su3Rep::new(0, 1));
    let adjoint = su3_character(Su3Rep::new(1, 1));
    assert_eq!(su3_singlet(&triplet), BigInt::ZERO);
    assert_eq!(su3_singlet(&triplet.multiply(&antitriplet)), 1.into());
    assert_eq!(
        su3_singlet(&triplet.multiply(&triplet).multiply(&triplet)),
        1.into()
    );
    assert_eq!(
        su3_singlet(&adjoint.multiply(&adjoint).multiply(&adjoint)),
        2.into()
    );
    assert_eq!(su3_singlet(&triplet.scaled_weights(3)), 1.into());
    let sextet = su3_character(Su3Rep::new(2, 0));
    let antisextet = su3_character(Su3Rep::new(0, 2));
    assert_eq!(su3_singlet(&sextet.multiply(&antisextet)), 1.into());
    assert_eq!(su3_singlet(&sextet.multiply(&antitriplet)), BigInt::ZERO);
}

#[test]
fn singleton_jet_weights_are_eom_shortened() {
    use Chirality::{Left, Right};
    assert_eq!(FieldKind::Scalar.lorentz_highest_weights(2), [2, 2]);
    assert_eq!(FieldKind::Weyl(Left).lorentz_highest_weights(2), [3, 2]);
    assert_eq!(FieldKind::Weyl(Right).lorentz_highest_weights(2), [2, 3]);
    assert_eq!(
        FieldKind::FieldStrength(Left).lorentz_highest_weights(2),
        [4, 2]
    );
    assert_eq!(
        FieldKind::FieldStrength(Right).lorentz_highest_weights(2),
        [2, 4]
    );
}

#[test]
fn real_scalar_hilbert_series_through_dimension_eight() {
    let scalar = field(FieldKind::Scalar, GaugeRep::default(), 1);
    assert_eq!(count(&[scalar], &[4], 0), 1.into());
    assert_eq!(count(&[scalar], &[6], 0), 1.into());
    assert_eq!(count(&[scalar], &[4], 2), BigInt::ZERO);
    let series = hilbert_series(&[scalar], 16);
    assert_eq!(series.max_dimension_twice(), 16);
    for dimension in 0..8 {
        assert_eq!(
            series.total_at_dimension_twice(2 * dimension),
            Some(1.into())
        );
        assert_eq!(
            series.total_at_dimension_twice(2 * dimension + 1),
            Some(BigInt::ZERO)
        );
    }
    assert_eq!(series.total_at_dimension_twice(16), Some(2.into()));
    assert_eq!(series.total_at_dimension_twice(17), None);
    // The second dimension-eight operator is the four-point contact term
    // proportional to the unique symmetric quadratic in s,t,u with s+t+u=0.
    assert!(series.terms().any(|(d, class, count)| d == 16
        && class.field_powers() == [4]
        && class.derivatives() == 4
        && *count == 1.into()));
    for (dimension, class, count) in series.terms() {
        assert_eq!(
            dimension,
            2 * (class.field_powers()[0] + class.derivatives())
        );
        assert_eq!(
            Ok(count.clone()),
            hilbert_coefficient(&[scalar], class.field_powers(), class.derivatives())
        );
    }
    assert_eq!(
        hilbert_coefficient(&[scalar], &[], 0),
        Err(HilbertError::FieldPowerCount {
            expected: 1,
            actual: 0
        })
    );
}

#[test]
fn delta_h_removes_spurious_vacuum_and_singleton_terms() {
    let scalar = field(FieldKind::Scalar, GaugeRep::default(), 1);
    let photon = field(
        FieldKind::FieldStrength(Chirality::Left),
        GaugeRep::default(),
        1,
    );
    assert_eq!(ibp_euler_coefficient(&[], 4), 1.into());
    assert_eq!(ibp_euler_coefficient(&[(scalar, 1)], 2), (-1).into());
    assert_eq!(ibp_euler_coefficient(&[(photon, 1)], 2), 1.into());
    assert_eq!(count(&[], &[], 4), BigInt::ZERO);
    assert_eq!(count(&[scalar], &[1], 2), BigInt::ZERO);
    assert_eq!(count(&[photon], &[1], 2), BigInt::ZERO);
}

#[test]
fn delta_h_restores_conserved_bilinear_currents() {
    let real_pair = field(FieldKind::Scalar, GaugeRep::default(), 2);
    let pseudoreal = field(FieldKind::Scalar, GaugeRep::new(Su3Rep::default(), 1, 0), 1);
    for scalar in [real_pair, pseudoreal] {
        assert_eq!(ibp_euler_coefficient(&[(scalar, 2)], 2), (-1).into());
        assert_eq!(count(&[scalar], &[2], 2), BigInt::ZERO);
    }

    let charge = |q| GaugeRep::new(Su3Rep::default(), 0, q);
    let fields = [
        field(FieldKind::Scalar, charge(1), 2),
        field(FieldKind::Scalar, charge(-1), 3),
    ];
    assert_eq!(
        ibp_euler_coefficient(&[(fields[0], 1), (fields[1], 1)], 2),
        (-6).into()
    );
    assert_eq!(count(&fields, &[1, 1], 0), 6.into());
    assert_eq!(count(&fields, &[1, 1], 2), BigInt::ZERO);
    assert_eq!(count(&fields, &[3, 1], 0), BigInt::ZERO);

    let left = field(FieldKind::Weyl(Chirality::Left), charge(1), 1);
    let right = field(FieldKind::Weyl(Chirality::Right), charge(-1), 1);
    assert_eq!(
        ibp_euler_coefficient(&[(left, 1), (right, 1)], 1),
        (-1).into()
    );
    assert_eq!(count(&[left, right], &[1, 1], 1), BigInt::ZERO);
}

#[test]
fn symmetric_and_exterior_plethysms_respect_statistics() {
    let weak_doublet = GaugeRep::new(Su3Rep::default(), 1, 0);
    assert_eq!(
        count(&[field(FieldKind::Scalar, weak_doublet, 1)], &[2], 0),
        BigInt::ZERO
    );
    assert_eq!(
        count(&[field(FieldKind::Scalar, weak_doublet, 2)], &[2], 0),
        1.into()
    );
    let triplet = field(FieldKind::Scalar, GaugeRep::new(Su3Rep::new(1, 0), 0, 0), 1);
    assert_eq!(count(&[triplet], &[3], 0), BigInt::ZERO);
    assert_eq!(count(&[triplet; 3], &[1, 1, 1], 0), 1.into());

    let kind = FieldKind::Weyl(Chirality::Left);
    let fermion = field(kind, GaugeRep::default(), 1);
    assert_eq!(count(&[fermion], &[2], 0), 1.into());
    assert_eq!(count(&[fermion], &[4], 0), BigInt::ZERO);
    assert_eq!(
        count(&[field(kind, GaugeRep::default(), 2)], &[4], 0),
        1.into()
    );
}

#[test]
fn photon_quartic_connected_lorentz_includes_one_cp_odd_invariant() {
    let photon = [Chirality::Left, Chirality::Right]
        .map(|chirality| field(FieldKind::FieldStrength(chirality), GaugeRep::default(), 1));
    assert_eq!(count(&photon, &[2, 0], 0), 1.into());
    assert_eq!(count(&photon, &[0, 2], 0), 1.into());
    assert_eq!(count(&photon, &[1, 1], 0), BigInt::ZERO);
    for left in 0..=3 {
        assert_eq!(count(&photon, &[left, 3 - left], 0), BigInt::ZERO);
    }
    let sectors: Vec<_> = (0..=4)
        .map(|left| count(&photon, &[left, 4 - left], 0))
        .collect();
    assert_eq!(sectors, [1, 0, 1, 0, 1].map(BigInt::from));
    // Charge conjugation contributes (-1)^4. Parity swaps the two pure
    // helicity squares and fixes the product of the quadratic invariants.
    let total: BigInt = sectors.iter().sum();
    let cp_trace = &sectors[2];
    assert_eq!((&total + cp_trace) / 2, 2.into());
    assert_eq!((&total - cp_trace) / 2, 1.into());
}

#[test]
fn parallel_series_keeps_exact_order_and_coefficients() {
    let scalar = field(FieldKind::Scalar, GaugeRep::default(), 1);
    let fields = [scalar, scalar];
    let series = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("test thread pool")
            .install(|| hilbert_series(&fields, 16))
    };
    assert_eq!(series(1), series(3));
}

#[test]
fn rational_laurent_arithmetic_has_unbounded_signed_exponents() {
    use num_rational::BigRational;
    use torus::LaurentPolynomial;

    let huge = BigInt::from(1) << 96usize;
    let half = BigRational::new(1.into(), 2.into());
    let third = BigRational::new(1.into(), 3.into());
    let p: LaurentPolynomial<1> = [([huge.clone()], half.clone()), ([0.into()], third.clone())]
        .into_iter()
        .collect();
    let q = LaurentPolynomial::monomial([-&huge], third.clone());
    let product = p.multiply(&q);
    assert_eq!(product.coefficient(&[0.into()]), Some(&(&half * &third)));
    assert_eq!(product.coefficient(&[-&huge]), Some(&(&third * &third)));
    let mut cancelled = product.clone();
    cancelled.add_scaled(&product, &BigRational::from_integer((-1).into()));
    assert_eq!(cancelled, LaurentPolynomial::default());

    let power = -(&huge * 2u8);
    let adams = p.adams(&power);
    assert_eq!(adams.coefficient(&[&huge * &power]), Some(&half));
    assert_eq!(adams.coefficient(&[0.into()]), Some(&third));
    let at_identity = p.adams(&BigInt::ZERO);
    assert_eq!(
        at_identity,
        LaurentPolynomial::monomial([0.into()], half + third)
    );
    assert_eq!(
        q.normalized_haar(&[torus::WeylFactor::Su2]),
        Ok(BigRational::ZERO)
    );
    assert_eq!(
        torus::u1_character(i64::MIN).normalized_haar(&[torus::WeylFactor::Su2]),
        Ok(BigRational::ZERO)
    );
}

#[test]
fn normalized_haar_projects_nonclass_monomials_with_full_weyl_density() {
    use num_rational::BigRational;
    use torus::{LaurentPolynomial, WeylFactor::*};

    let one = BigRational::from_integer(1.into());
    let monomial = |weight| LaurentPolynomial::monomial([BigInt::from(weight)], one.clone());
    assert_eq!(monomial(0).normalized_haar(&[Su2]), Ok(one.clone()));
    assert_eq!(monomial(0).normalized_haar(&[U1]), Ok(one.clone()));
    assert_eq!(monomial(2).normalized_haar(&[U1]), Ok(BigRational::ZERO));
    let su2_root = BigRational::new((-1).into(), 2.into());
    assert_eq!(monomial(2).normalized_haar(&[Su2]), Ok(su2_root.clone()));
    assert_eq!(monomial(-2).normalized_haar(&[Su2]), Ok(su2_root));
    let su3_root = LaurentPolynomial::monomial([1.into(), (-1).into()], one.clone());
    assert_eq!(
        su3_root.normalized_haar(&[Su3]),
        Ok(BigRational::new((-1).into(), 3.into()))
    );
    let spin4_root_product = LaurentPolynomial::monomial([2.into(), (-2).into()], one.clone());
    assert_eq!(
        spin4_root_product.normalized_haar(&[Spin4]),
        Ok(BigRational::new(1.into(), 4.into()))
    );
    assert_eq!(
        spin4_root_product.normalized_haar(&[Su2, Su2]),
        spin4_root_product.normalized_haar(&[Spin4])
    );

    let weight = [0, 2, 1, -1, 2, -2].map(BigInt::from);
    let product = LaurentPolynomial::monomial(weight, one.clone());
    assert_eq!(
        product.normalized_haar(&[U1, Su2, Su3, Spin4]),
        Ok(BigRational::new(1.into(), 24.into()))
    );
    assert_eq!(LaurentPolynomial::<0>::one().normalized_haar(&[]), Ok(one));
}

#[test]
fn rational_characters_preserve_gauge_and_lorentz_singlets() {
    use num_rational::BigRational;
    use torus::{TorusError, WeylFactor::*};

    let triplet = torus::su3_character(Su3Rep::new(1, 0));
    let antitriplet = torus::su3_character(Su3Rep::new(0, 1));
    let charge = torus::u1_character(3);
    let vector = torus::spin4_character([1, 1]);
    let scalar_pair = triplet
        .multiply(&antitriplet)
        .tensor_product::<1, 3>(&charge.multiply(&charge.adams(&(-1).into())))
        .expect("rank three");
    let gauge_and_lorentz = scalar_pair
        .tensor_product::<2, 5>(&vector.multiply(&vector))
        .expect("rank five");
    assert_eq!(
        gauge_and_lorentz.normalized_haar(&[Su3, U1, Spin4]),
        Ok(BigRational::from_integer(1.into()))
    );
    assert_eq!(
        triplet.normalized_haar(&[Su2]),
        Err(TorusError::HaarRank {
            polynomial: 2,
            factors: 1
        })
    );
    assert_eq!(
        triplet.tensor_product::<1, 2>(&charge),
        Err(TorusError::TensorRank {
            left: 2,
            right: 1,
            output: 2
        })
    );
    let doublet_squared = torus::su2_character(1).adams(&2.into());
    assert_eq!(
        doublet_squared.normalized_haar(&[Su2]),
        Ok(BigRational::from_integer((-1).into()))
    );
}

fn field(kind: FieldKind, gauge: GaugeRep, flavors: u16) -> Field {
    Field::new(
        kind,
        gauge,
        NonZeroU16::new(flavors).expect("nonzero test flavor count"),
    )
}

fn count(fields: &[Field], powers: &[u16], derivatives: u16) -> BigInt {
    hilbert_coefficient(fields, powers, derivatives).expect("valid test class")
}
