use std::error::Error;

use symrs::RationalFunction;
use symrs_core::{Expr, int, rat, sym};
use symrs_gravity::cosmology::{
    perturbations::{FlrwBackground, ScalarMetric, mukhanov_sasaki, slow_roll_spectrum},
    structure::{eds_second_order, eds_third_order, power_counterterm},
};

fn equivalent(a: &Expr, b: &Expr) -> Result<bool, Box<dyn Error>> {
    Ok(RationalFunction::from_expr_algebraic(&(a - b))?.is_zero())
}

#[test]
fn empty_de_sitter_and_de_sitter_pump() -> Result<(), Box<dyn Error>> {
    // H_phys=const, a(η)=−1/(H_phys η), Λ=3H_phys².
    let h = sym("H");
    let eta = sym("eta");
    let bg = FlrwBackground {
        scale_factor: -(&h * &eta).pow_i64(-1)?,
        conformal_hubble: -eta.pow_i64(-1)?,
        curvature: int(0),
        cosmological_constant: 3 * &h * &h,
        newton: int(1),
    };
    for residual in bg.friedmann(&int(0), &int(0), &eta.pow_i64(-2)?)? {
        assert!(equivalent(&residual, &int(0))?);
    }
    let zero_mode = mukhanov_sasaki(&int(0), &int(1), &eta.pow_i64(-1)?, &(2 * eta.pow_i64(-3)?))?;
    assert!(equivalent(&zero_mode.value, &(-2 * eta.pow_i64(-2)?))?);
    Ok(())
}

#[test]
fn gauge_modes_leave_bardeen_and_comoving_curvature_invariant() -> Result<(), Box<dyn Error>> {
    let (h, t, tp, lp, lpp) = (sym("H"), sym("T"), sym("Tp"), sym("Lp"), sym("Lpp"));
    let metric = ScalarMetric {
        lapse: sym("A"),
        curvature: sym("psi"),
        shift: sym("B"),
        shift_prime: sym("Bp"),
        spatial_shear_prime: sym("Ep"),
        spatial_shear_second: sym("Epp"),
    };
    let transformed = ScalarMetric {
        lapse: &metric.lapse - &h * &t - &tp,
        curvature: &metric.curvature + &h * &t,
        shift: &metric.shift + &t - &lp,
        shift_prime: &metric.shift_prime + &tp - &lpp,
        spatial_shear_prime: &metric.spatial_shear_prime - &lp,
        spatial_shear_second: &metric.spatial_shear_second - &lpp,
    };
    for (a, b) in metric.bardeen(&h).iter().zip(transformed.bardeen(&h)) {
        assert!(equivalent(a, &b)?);
    }
    let (dp, p) = (sym("delta_phi"), sym("phip"));
    assert!(equivalent(
        &metric.comoving_curvature(&h, &dp, &p)?,
        &transformed.comoving_curvature(&h, &(&dp - &p * &t), &p)?
    )?);
    let inflation = slow_roll_spectrum(&sym("eps"), &sym("eta"));
    assert!(equivalent(
        &inflation.tensor_to_scalar,
        &(-8 * inflation.tensor_tilt)
    )?);
    Ok(())
}

#[test]
fn eds_average_pair_cancellation_and_galilean_soft_pole() -> Result<(), Box<dyn Error>> {
    let f = |mu: &Expr| eds_second_order(&int(1), &int(1), mu);
    // Exact angular mean for all quadratics in μ by Simpson quadrature.
    let mean = (f(&int(-1))?.density + 4 * f(&int(0))?.density + f(&int(1))?.density) * rat(1, 6)?;
    assert_eq!(mean, rat(17, 21)?);
    let opposite = f(&int(-1))?;
    assert!(opposite.density.is_zero() && opposite.velocity.is_zero());
    let q = sym("q");
    let soft = eds_second_order(&(&q * &q), &int(1), &q)?;
    // For parallel modes the Galilean displacement gives k/(2q); the
    // two remaining terms are analytic as q→0.
    assert!(equivalent(
        &soft.density,
        &(rat(1, 2)? * q.pow_i64(-1)? + 1 + rat(1, 2)? * &q)
    )?);
    assert_eq!(power_counterterm(&int(3), &int(4), &int(5)), int(-120));
    Ok(())
}

#[test]
fn eds_third_order_matches_plane_parallel_exact_solution() -> Result<(), Box<dyn Error>> {
    let ks = [2, 3, -3].map(|n| [int(n), int(0), int(0)]);
    let expected = rat(8, 6 * 2 * 3 * (-3))?; // (Σk)³/(3! Πk)
    for [i, j, k] in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
        assert_eq!(eds_third_order([&ks[i], &ks[j], &ks[k]])?, expected);
    }
    let x = [int(1), int(0), int(0)];
    assert_eq!(eds_third_order([&x, &x, &x])?, rat(9, 2)?);
    assert!(eds_third_order([&x, &x, &[int(0), int(0), int(0)]]).is_err());
    Ok(())
}

#[test]
fn eds_collinear_specialization_cancels_the_internal_pole() -> Result<(), Box<dyn Error>> {
    use std::collections::{BTreeMap, HashMap};
    use symrs::math::{BinaryPrecision, NumericEvaluationError, evaluate_real};
    use symrs_core::substitute;

    let k = sym("k");
    let q = sym("q");
    for direction in [[1, 0, 0], [1, 2, -3]] {
        let momenta = [k.clone(), q.clone(), -&q].map(|x| direction.map(|d| d * &x));
        let kernel = eds_third_order(momenta.each_ref())?;
        assert!(equivalent(
            &kernel,
            &(rat(-1, 6)? * &k * &k * q.pow_i64(-2)?)
        )?);
        let specialized = substitute(&kernel, &HashMap::from([(q.clone(), k.clone())]))?;
        assert_eq!(specialized.without_conditions(), rat(-1, 6)?);
        let zero = substitute(&specialized, &HashMap::from([(k.clone(), int(0))]))?;
        assert!(matches!(
            evaluate_real(&zero, &BTreeMap::new(), BinaryPrecision::new(80)?),
            Err(NumericEvaluationError::DomainViolation(_))
        ));
    }
    Ok(())
}

#[test]
fn eds_third_order_keeps_the_noncollinear_pair_contribution() -> Result<(), Box<dyn Error>> {
    let [p, q, r] = [[1, 0, 0], [0, 1, 0], [1, 1, 0]].map(|v| v.map(int));
    // The three unaveraged SPT terms are 1382/35, 1382/35 and 136/7.
    for momenta in [[&p, &q, &r], [&r, &q, &p]] {
        assert_eq!(eds_third_order(momenta)?, rat(82, 45)?);
    }
    Ok(())
}

#[test]
fn radiation_potential_has_constant_and_decaying_superhorizon_modes() -> Result<(), Box<dyn Error>>
{
    use symrs_gravity::cosmology::perturbations::flat_fluid_potential;
    let eta = sym("eta");
    let inv_eta = eta.pow_i64(-1)?;
    let ode = flat_fluid_potential(&int(0), &rat(1, 3)?, &inv_eta, &(-&inv_eta * &inv_eta));
    assert!(equivalent(&ode.value, &int(0))?);
    assert!(equivalent(
        &ode.residual(
            &eta.pow_i64(-3)?,
            &(-3 * eta.pow_i64(-4)?),
            &(12 * eta.pow_i64(-5)?)
        ),
        &int(0)
    )?);
    Ok(())
}

#[test]
fn integrated_constant_bulk_cubic_agrees_with_its_dirichlet_integral() -> Result<(), Box<dyn Error>>
{
    use std::collections::BTreeMap;
    use symrs::math::{BinaryPrecision, evaluate_real};
    use symrs::{ln, pi};
    use symrs_gravity::cosmology::conformal::BulkConformalCubic;
    let theory = BulkConformalCubic::new(&int(1), &int(1))?;
    let left = [&int(1), &int(1)];
    let right = [&int(1), &int(2)];
    let coefficient = theory.psi4_exchange_channel(left, right, &int(1))?;
    let actual = evaluate_real(&coefficient, &BTreeMap::new(), BinaryPrecision::new(52)?)?
        .to_f64()
        .ok_or("non-finite")?;
    // Independent quadrature: integrate out the left vertex energy, then set
    // v = B exp(t) in ∫_B^∞ log[(A+v)/(A+s)]/(v²−s²) dv.
    let n = 4096;
    let step = 48.0 / f64::from(n);
    let expected = (0..=n)
        .map(|k| {
            let v = 3.0 * (f64::from(k) * step).exp();
            let weight = if k == 0 || k == n {
                1.0
            } else if k % 2 == 0 {
                2.0
            } else {
                4.0
            };
            weight * v * ((2.0 + v) / 3.0).ln() / (v * v - 1.0)
        })
        .sum::<f64>()
        * step
        / 3.0;
    assert!((actual - expected).abs() < 2e-10, "{actual} vs {expected}");
    let folded = [&int(1), &int(1)];
    assert_eq!(
        theory.psi4_exchange_channel(folded, folded, &int(2))?,
        rat(1, 24)? * pi() * pi()
    );
    assert_eq!(
        theory.psi4_exchange_channel(folded, folded, &int(0))?,
        ln(int(2))
    );
    Ok(())
}

#[test]
fn conformal_cubic_log_discontinuity_and_renormalization_scale() -> Result<(), Box<dyn Error>> {
    use symrs::{differentiate, pi};
    use symrs_core::{ExactConstant, Symbol};
    use symrs_gravity::cosmology::conformal::BulkConformalCubic;
    let theory = BulkConformalCubic::new(&int(4), &int(2))?;
    let e = sym("E");
    let psi = theory.psi3([&int(1), &int(2), &(&e - 3)], &int(7))?;
    let slope = differentiate(&psi, &Symbol::new("E"))?;
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    assert!(equivalent(&slope.div(&i)?, &(-2 * e.pow_i64(-1)?))?);
    let at_scale = theory.psi3([&int(1), &int(2), &int(4)], &int(7))?;
    // The local term log(E/μ) vanishes here, leaving the universal real part.
    let re = symrs::simplify_elementary(&at_scale)?;
    assert_eq!(re, pi());
    Ok(())
}

#[test]
fn in_in_contractions_include_both_bulk_and_boundary_exchange() -> Result<(), Box<dyn Error>> {
    use symrs_gravity::cosmology::bootstrap::{
        ScalarInteraction,
        equal_time::{self, BoundaryExchange},
    };
    let seed = ScalarInteraction::ConformalRescaledCubic { coupling: int(3) };
    let k = int(2);
    let s = int(1);
    let pk = equal_time::power_spectrum(&k)?;
    let ps = equal_time::power_spectrum(&s)?;
    let cubic = seed.psi3([&k, &k, &s])?;
    let channel = seed.psi4_exchange_channel([&k, &k], [&k, &k], &s)?;
    assert_eq!(
        equal_time::connected_bispectrum([&pk, &pk, &ps], &cubic),
        rat(-3, 80)?
    );
    let in_in = equal_time::connected_trispectrum(
        [&pk; 4],
        &channel,
        [BoundaryExchange {
            left_cubic_real: &cubic,
            right_cubic_real: &cubic,
            internal_power: &ps,
        }],
    );
    // Equal-time channel from the two Wick time orderings and the cross-branch
    // contraction: 2g²(s+E)/(s E L R) times four external powers.
    assert_eq!(in_in, rat(2 * 9 * 9, 8 * 5 * 5 * 256)?);
    Ok(())
}
