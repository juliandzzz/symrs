use std::collections::BTreeMap;

use super::*;

#[test]
fn scalar_exchange_normalization_and_truncation() {
    let scalar = MackPolynomial::new(4, &integer(4), 0).unwrap();
    assert_eq!(scalar.coefficients(), &[vec![integer(1)]]);
    let delta = integer(4);
    let pole = scalar.exchange_pole(&delta, 1).unwrap();
    assert_eq!(pole.location, integer(6));
    assert_eq!(pole.normalization.prefactor, -integer(2));
    assert_eq!(pole.normalization.beta, integer(2));
    assert_eq!(pole.normalization.external_gap, integer(2));
    assert_eq!(pole.relative_residue(&integer(7)), integer(1) / integer(3));
    assert!(
        scalar
            .exchange_pole(&delta, 2)
            .unwrap()
            .relative_residue(&integer(7))
            .is_zero()
    );
}

#[test]
fn spinning_polynomials_have_monic_and_exchange_symmetries() {
    let delta = integer(3);
    let s = integer(6);
    let t = integer(4);
    let u = integer(4) * &delta - &s - &t;
    let vector = MackPolynomial::new(4, &integer(4), 1).unwrap();
    assert_eq!(
        vector.evaluate(&s, &t, &delta),
        &t + &s / integer(2) - integer(2) * &delta
    );
    for spin in 1..=4 {
        let mack = MackPolynomial::new(4, &integer(spin + 3), spin).unwrap();
        let sign = if spin % 2 == 0 {
            integer(1)
        } else {
            -integer(1)
        };
        assert_eq!(
            mack.evaluate(&s, &t, &delta),
            &sign * mack.evaluate(&s, &u, &delta)
        );
        for level in 0..=3 {
            assert_eq!(
                mack.coefficients_at_pole(level)[spin as usize],
                &sign * integer(2).pow(spin as i32)
            );
        }
    }
}

#[test]
fn spin_two_satellite_reproduces_four_dimensional_block() {
    for half_twist in [1, 2] {
        // Test a conserved and a generic spin-two exchange.
        let mack = MackPolynomial::new(4, &integer(2 * half_twist + 2), 2).unwrap();
        let delta = integer(half_twist + 2);
        let primary = mack.exchange_pole(&delta, 0).unwrap();
        let descendant = mack.exchange_pole(&delta, 1).unwrap();
        assert_eq!(descendant.location, integer(2 * half_twist + 2));
        assert_eq!(primary.normalization, descendant.normalization);
        let beta = half_twist + 2;
        assert_eq!(primary.normalization.beta, integer(beta));
        assert_eq!(primary.normalization.external_gap, integer(2));
        let normalization = &primary.normalization.prefactor * gamma(2 * beta)
            / (gamma(beta).pow(4) * gamma(2).pow(2));
        let primary_moment = barnes_moment(&primary, half_twist, 2);
        assert_eq!(
            -&normalization * gamma(2).pow(2) * primary_moment / integer(2),
            integer(1)
        );
        // At V=1, the DO block starts as U^a (z^3-zbar^3)/(z-zbar), with a=twist/2.
        // Since z+zbar=U, the U^(a+1) coefficient is -1; higher descendants of either
        // k-function cannot contribute at this order.
        let descendant_moment = barnes_moment(&descendant, half_twist + 1, 0);
        assert_eq!(
            -normalization * gamma(1).pow(2) * descendant_moment / integer(2),
            -integer(1)
        );
    }
}

#[test]
fn two_dimensional_mack_limit_reproduces_spinning_satellite() {
    let mack = MackPolynomial::new(2, &integer(6), 2).unwrap();
    let satellite = mack.exchange_pole(&integer(4), 1).unwrap();
    let normalization = &satellite.normalization.prefactor * gamma(8) / gamma(4).pow(4);
    // The global 2D block has leading U^2 (z^2+zbar^2) at V=1, with
    // z^2+zbar^2 = U^2-2U. The U^3 coefficient probes the finite h=1 limit.
    assert_eq!(
        -normalization * barnes_moment(&satellite, 3, 0) / integer(2),
        -integer(2)
    );
}

#[test]
fn spin_four_second_satellite_reproduces_four_dimensional_block() {
    let mack = MackPolynomial::new(4, &integer(8), 4).unwrap();
    let satellite = mack.exchange_pole(&integer(5), 2).unwrap();
    assert_eq!(satellite.location, integer(8));
    // At V=1 the leading DO numerator divided by z-zbar is
    // (z^5-zbar^5)/(z-zbar) = U^4-3U^3+U^2. The U^4 coefficient
    // in the block comes from U^2 times this U^2 term, hence is +1.
    let normalization =
        &satellite.normalization.prefactor * gamma(12) / (gamma(6).pow(4) * gamma(3).pow(2));
    assert_eq!(
        -normalization * barnes_moment(&satellite, 4, 0) / integer(2),
        integer(1)
    );
}

#[test]
fn exact_work_limits_reject_untrusted_labels() {
    let size = |requested, limit| Err(MellinError::Size { requested, limit });
    assert_eq!(
        MackPolynomial::new(4, &integer(2), u32::MAX),
        size(u32::MAX, MAX_MACK_SPIN)
    );
    let mack = MackPolynomial::new(4, &integer(2), 0).unwrap();
    assert_eq!(
        mack.exchange_pole(&integer(2), u32::MAX),
        Err(MellinError::Size {
            requested: u32::MAX,
            limit: MAX_MELLIN_LABEL
        })
    );
    for (n, spin) in [(u32::MAX, 0), (0, u32::MAX)] {
        assert_eq!(
            gff_ope_data(4, &integer(2), n, spin),
            Err(MellinError::Size {
                requested: u32::MAX,
                limit: MAX_MELLIN_LABEL
            })
        );
    }
    assert_eq!(mack.coefficients_at_pole(u32::MAX), vec![integer(1)]);
}

#[test]
fn shortened_and_invalid_representations_are_distinguished() {
    let short_scalar = MackPolynomial::new(4, &integer(1), 0).unwrap();
    assert_eq!(
        short_scalar.exchange_pole(&integer(2), 1),
        Err(MellinError::ShortScalarExchange)
    );
    let stress = MackPolynomial::new(4, &integer(4), 2).unwrap();
    assert_eq!(stress.coefficients_at_pole(2)[2], integer(4));
    assert_eq!(
        MackPolynomial::new(2, &integer(2), 2),
        Err(MellinError::InvalidSpinningDimension)
    );
    assert_eq!(
        gff_ope_data(1, &integer(2), 0, 2),
        Err(MellinError::SpinInOneDimension)
    );
    assert_eq!(
        gff_ope_data(0, &integer(1), 0, 0),
        Err(MellinError::InvalidSpacetimeDimension)
    );
    assert_eq!(
        gff_ope_data(4, &BigRational::zero(), 0, 0),
        Err(MellinError::InvalidScalarDimension)
    );
    assert!(
        gff_ope_data(4, &integer(2), 0, 1)
            .unwrap()
            .coefficient_squared
            .is_zero()
    );
    assert!(
        gff_ope_data(4, &integer(1), 1, 0)
            .unwrap()
            .coefficient_squared
            .is_zero()
    );
}

#[test]
fn contact_vertices_are_crossing_symmetric() {
    let delta = integer(2);
    let channels = [integer(1), integer(2), integer(5)];
    for s in &channels {
        for t in channels.iter().filter(|t| *t != s) {
            assert_eq!(ContactVertex::Constant.evaluate(&delta, s, t), integer(1));
            assert_eq!(ContactVertex::Quadratic.evaluate(&delta, s, t), integer(30));
        }
    }
}

#[test]
fn normalized_poles_extract_the_constant_contact_anomalous_dimension() {
    let delta = integer(2);
    // At s=4 the spin-zero Barnes moment is Γ(2)^4/Γ(4)=1/6. With a_0=2 the
    // unperturbed pole of the projected, measure-included coefficient is -24.
    let moment = gamma(2).pow(4) / gamma(4);
    let leading_simple =
        -integer(2) * gff_ope_data(4, &delta, 0, 0).unwrap().coefficient_squared / moment;
    // Γ(2-s/2)^2 supplies a double-pole coefficient 4. M=1 only projects onto spin zero.
    let first_order_double =
        integer(4) * ContactVertex::Constant.evaluate(&delta, &integer(4), &integer(2));
    assert_eq!(
        anomalous_dimension_from_poles(&leading_simple, &first_order_double),
        Ok(-integer(1) / integer(6))
    );
    assert_eq!(
        anomalous_dimension_from_poles(&BigRational::zero(), &first_order_double),
        Err(MellinError::MissingLeadingPole)
    );
}

#[test]
fn one_dimensional_gff_crosses_coefficientwise() {
    let order = 12;
    for delta in [1, 2] {
        let exponent = 2 * delta;
        let weight = one_minus_power(exponent, 0, order);
        let u_power = monomial(exponent, 0);
        let mut ope = monomial(0, 0);
        for n in 0..=(order - exponent) / 2 {
            let data = gff_ope_data(1, &integer(delta), n, 0).unwrap();
            let primary = exponent + 2 * n;
            assert_eq!(data.dimension, integer(primary));
            add_separated(
                &mut ope,
                (primary, &k_series(primary, order)),
                (0, &[integer(1)]),
                &data.coefficient_squared,
                order,
            );
        }
        let lhs = multiply(&ope, &weight, order);
        let mut wick = multiply(&u_power, &weight, order);
        add_separated(
            &mut wick,
            (exponent, &[integer(1)]),
            (0, &[integer(1)]),
            &integer(1),
            order,
        );
        add_separated(
            &mut wick,
            (0, &binomial_series(exponent)),
            (0, &[integer(1)]),
            &integer(1),
            order,
        );
        assert_eq!(lhs, nonzero_terms(wick));
        assert_eq!(lhs, reflect(&lhs, order));
    }
}

#[test]
fn four_dimensional_gff_crosses_coefficientwise() {
    let order = 13;
    for delta in [1, 2] {
        let weight = one_minus_power(delta, delta, order);
        let difference = Series::from([((1, 0), integer(1)), ((0, 1), -integer(1))]);
        // Test the numerator of the four-dimensional Dolan–Osborn blocks, so no
        // division by (z-zbar) is needed in the truncated bivariate power series.
        let mut ope = difference.clone();
        for n in 0..=(order - 2 * delta - 1) / 2 {
            let low = delta + n - 1;
            for spin in (0..=order - 2 * (delta + n) - 1).step_by(2) {
                let high = delta + n + spin;
                let data = gff_ope_data(4, &integer(delta), n, spin).unwrap();
                assert_eq!(data.dimension, integer(2 * (delta + n) + spin));
                let left = k_series(high, order);
                let right = k_series(low, order);
                add_separated(
                    &mut ope,
                    (high + 1, &left),
                    (low + 1, &right),
                    &data.coefficient_squared,
                    order,
                );
                add_separated(
                    &mut ope,
                    (low + 1, &right),
                    (high + 1, &left),
                    &-data.coefficient_squared,
                    order,
                );
            }
        }
        let lhs = multiply(&ope, &weight, order);
        let mut wick = weight.clone();
        let axis = binomial_series(delta);
        add_separated(
            &mut wick,
            (delta, &axis),
            (delta, &axis),
            &integer(1),
            order,
        );
        add_separated(
            &mut wick,
            (delta, &[integer(1)]),
            (delta, &[integer(1)]),
            &integer(1),
            order,
        );
        assert_eq!(lhs, multiply(&difference, &wick, order));
        assert_eq!(
            lhs,
            reflect(&lhs, order)
                .into_iter()
                .map(|(degree, c)| (degree, -c))
                .collect()
        );
    }
}

type Series = BTreeMap<(u32, u32), BigRational>;

fn gamma(argument: u32) -> BigRational {
    BigRational::from_integer(factorial(argument - 1))
}

fn barnes_moment(pole: &ExchangePole, half_s: u32, w_power: u32) -> BigRational {
    // Barnes' first lemma with (delta-t/2)_n from the residue and
    // (delta-t/2)_w_power/w_power! from V^((t-2 delta)/2) at V=1-w.
    (0..)
        .zip(pole.relative_coefficients())
        .map(|(n, coefficient)| {
            coefficient * gamma(half_s + n).pow(2) * gamma(half_s + w_power).pow(2)
                / (gamma(2 * half_s + n + w_power) * BigRational::from_integer(factorial(w_power)))
        })
        .sum()
}

fn k_series(a: u32, order: u32) -> Vec<BigRational> {
    if a == 0 {
        return vec![integer(1)];
    }
    let mut coefficient = integer(1);
    (0..=order)
        .map(|k| {
            let current = coefficient.clone();
            coefficient *= integer(a + k).pow(2) / (integer(2 * a + k) * integer(k + 1));
            current
        })
        .collect()
}

fn monomial(z_degree: u32, zbar_degree: u32) -> Series {
    Series::from([((z_degree, zbar_degree), integer(1))])
}

fn binomial_series(power: u32) -> Vec<BigRational> {
    let mut coefficient = integer(1);
    (0..=power)
        .map(|k| {
            let current = coefficient.clone();
            coefficient *= -integer(power - k) / integer(k + 1);
            current
        })
        .collect()
}

fn one_minus_power(z_degree: u32, zbar_degree: u32, order: u32) -> Series {
    let mut out = Series::new();
    add_separated(
        &mut out,
        (0, &binomial_series(z_degree)),
        (0, &binomial_series(zbar_degree)),
        &integer(1),
        order,
    );
    out
}

fn add_separated(
    dst: &mut Series,
    (left_power, left): (u32, &[BigRational]),
    (right_power, right): (u32, &[BigRational]),
    scale: &BigRational,
    order: u32,
) {
    for (i, a) in (left_power..).zip(left) {
        for (j, b) in (right_power..)
            .zip(right)
            .take_while(|(j, _)| i + j <= order)
        {
            *dst.entry((i, j)).or_default() += scale * a * b;
        }
    }
}

fn multiply(left: &Series, right: &Series, order: u32) -> Series {
    let mut product = Series::new();
    for (&(i, j), a) in left {
        for (&(k, l), b) in right {
            if i + j + k + l <= order {
                *product.entry((i + k, j + l)).or_default() += a * b;
            }
        }
    }
    nonzero_terms(product)
}

fn reflect(poly: &Series, order: u32) -> Series {
    let mut reflected = Series::new();
    for (&(i, j), coefficient) in poly {
        add_separated(
            &mut reflected,
            (0, &binomial_series(i)),
            (0, &binomial_series(j)),
            coefficient,
            order,
        );
    }
    nonzero_terms(reflected)
}

fn nonzero_terms(mut poly: Series) -> Series {
    poly.retain(|_, coefficient| !coefficient.is_zero());
    poly
}
