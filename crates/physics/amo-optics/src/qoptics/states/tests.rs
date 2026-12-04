use std::f64::consts::PI;

use symrs::math::numeric::{OptimizedProgram, optimize_for_evaluation_with_variables};
use symrs_core::{AlgebraicRewrite, DomainCondition, RewriteRule, Symbol};

use super::*;

#[test]
fn vacuum_conventions_and_gaussian_limits() {
    let zero = Expr::integer(0);
    let vacuum = SingleModeState::fock(0);
    assert_eq!(vacuum.wigner(&zero, &zero).unwrap(), inverse_pi().unwrap());
    assert_eq!(
        vacuum.husimi_q(&zero, &zero).unwrap(),
        Expr::mul([fraction(1, 2), inverse_pi().unwrap()])
    );
    assert!(matches!(
        SingleModeState::cat(origin(), CatParity::Odd),
        Err(StateError::ZeroOddCat)
    ));
    for state in [
        SingleModeState::coherent(origin()),
        SingleModeState::cat(origin(), CatParity::Even).unwrap(),
        SingleModeState::squeezed_vacuum(zero.clone(), Expr::symbol("theta")),
    ] {
        let z = [Expr::symbol("x"), Expr::symbol("p")];
        assert_eq!(
            state.wigner(&z[0], &z[1]).unwrap(),
            vacuum.wigner(&z[0], &z[1]).unwrap()
        );
        assert_eq!(
            state.husimi_q(&z[0], &z[1]).unwrap(),
            vacuum.husimi_q(&z[0], &z[1]).unwrap()
        );
        assert_eq!(
            state.glauber_p().delta_expansion(),
            vacuum.glauber_p().delta_expansion()
        );
        assert_eq!(state.wigner_negativity().unwrap(), None);
    }
}

#[test]
fn finite_p_distributions_and_exact_fock_masses() {
    let center = [Expr::integer(1), Expr::integer(-2)];
    let state = SingleModeState::coherent(center.clone());
    let p = state.glauber_p();
    let atom = p.delta_expansion().unwrap();
    assert_eq!(atom.center(), &center);
    assert_eq!(atom.laplacian_weights(), &[BigRational::one()]);
    assert_eq!(
        p.characteristic(&Expr::integer(1), &Expr::integer(1))
            .unwrap(),
        Expr::apply(
            "exp",
            [Expr::mul([
                Expr::integer(-1),
                Expr::exact_constant(ExactConstant::ImaginaryUnit)
            ])]
        )
    );

    let fock = SingleModeState::fock(2);
    assert_eq!(
        fock.glauber_p()
            .delta_expansion()
            .unwrap()
            .laplacian_weights(),
        &[
            BigRational::one(),
            BigRational::one(),
            BigRational::new(1.into(), 8.into())
        ]
    );
    assert_eq!(
        fock.glauber_p()
            .characteristic(&Expr::integer(2), &Expr::integer(0))
            .unwrap(),
        Expr::integer(-1)
    );

    // Normalized Gaussian moments of |z|² are j! for W and 2^j j! for Q.
    for n in 0..=16 {
        let state = SingleModeState::fock(n);
        let delta = state.glauber_p().delta_expansion().unwrap();
        let weights = delta.laplacian_weights();
        let mut moment = BigInt::from(1);
        let w_mass: BigRational = weights
            .iter()
            .enumerate()
            .map(|(j, coefficient)| {
                if j > 0 {
                    moment *= -4 * BigInt::from(j);
                }
                coefficient * &moment
            })
            .sum();
        assert_eq!(
            w_mass,
            BigRational::from_integer(if n.is_multiple_of(2) {
                1.into()
            } else {
                (-1).into()
            })
        );
        let q_moment = (1..=n).map(|j| 2 * BigInt::from(j)).product::<BigInt>();
        assert_eq!(&weights[n as usize] * q_moment, BigRational::one());
    }
}

#[test]
fn normally_ordered_characteristics_are_exactly_normalized() {
    let d = [Expr::symbol("a"), Expr::symbol("b")];
    let zero = Expr::integer(0);
    for state in [
        SingleModeState::fock(6),
        SingleModeState::coherent(d.clone()),
        SingleModeState::squeezed_vacuum(Expr::symbol("r"), Expr::symbol("theta")),
        SingleModeState::cat(d.clone(), CatParity::Even).unwrap(),
        SingleModeState::cat(d, CatParity::Odd).unwrap(),
    ] {
        let characteristic = state.glauber_p().characteristic(&zero, &zero).unwrap();
        assert_eq!(characteristic.without_conditions(), Expr::integer(1));
    }
}

#[test]
fn singular_p_uses_characteristic_without_inventing_a_density() {
    let zero = Expr::integer(0);
    let high = Expr::integer(4);
    let squeeze = SingleModeState::squeezed_vacuum(fraction(1, 2), zero.clone());
    assert!(squeeze.glauber_p().delta_expansion().is_none());
    assert!(evaluate(&squeeze.glauber_p().characteristic(&high, &zero).unwrap()) > 1.0);
    assert!(squeeze.wigner_negativity().unwrap().is_none());
    for parity in [CatParity::Even, CatParity::Odd] {
        let cat = SingleModeState::cat([Expr::integer(1), zero.clone()], parity).unwrap();
        assert!(cat.glauber_p().delta_expansion().is_none());
        assert!(evaluate(&cat.glauber_p().characteristic(&zero, &high).unwrap()).abs() > 1.0);
    }
}

#[test]
fn fock_and_rotated_cats_have_negative_wigner_witnesses() {
    for state in (1..=16).map(SingleModeState::fock).chain([
        SingleModeState::cat([Expr::integer(1), fraction(1, 2)], CatParity::Even).unwrap(),
        SingleModeState::cat([Expr::integer(1), fraction(1, 2)], CatParity::Odd).unwrap(),
    ]) {
        let witness = state.wigner_negativity().unwrap().unwrap();
        let [x, p] = witness.point();
        let certified_value = evaluate(witness.value());
        assert!(certified_value < 0.0);
        close(evaluate(&state.wigner(x, p).unwrap()), certified_value);
        assert!(evaluate(&state.husimi_q(x, p).unwrap()) >= -1e-12);
    }
}

#[test]
fn symbolic_cat_witnesses_keep_their_restrictions() {
    let displacement = [Expr::symbol("a"), Expr::integer(0)];
    let even = SingleModeState::cat(displacement.clone(), CatParity::Even).unwrap();
    let witness = even.wigner_negativity().unwrap().unwrap();
    let nonzero_radius = DomainCondition::NonZero(norm_squared(&displacement));
    assert!(
        witness
            .value()
            .domain_conditions()
            .contains(&nonzero_radius)
    );
    assert!(
        witness
            .point()
            .iter()
            .all(|coordinate| coordinate.domain_conditions().contains(&nonzero_radius))
    );

    let odd = SingleModeState::cat(displacement, CatParity::Odd).unwrap();
    let witness = odd.wigner_negativity().unwrap().unwrap();
    let at_origin = odd
        .glauber_p()
        .characteristic(&Expr::integer(0), &Expr::integer(0))
        .unwrap();
    assert!(at_origin.domain_conditions().contains(&nonzero_radius));
    assert!(
        witness
            .value()
            .domain_conditions()
            .contains(&nonzero_radius)
    );
}

#[test]
fn densities_normalize_and_have_the_expected_fourier_smoothing() {
    let kx = fraction(2, 3);
    let kp = fraction(1, 2);
    let k2 = (2.0_f64 / 3.0).powi(2) + 0.5_f64.powi(2);
    let displacement = [Expr::integer(1), fraction(1, 2)];
    let coherent = SingleModeState::coherent(displacement.clone());
    let coherent_phase = 2.0_f64 / 3.0 + 1.0 / 4.0;
    check_fourier_moments(&coherent, k2, [coherent_phase.cos(), coherent_phase.sin()]);
    for state in [
        SingleModeState::fock(7),
        SingleModeState::squeezed_vacuum(fraction(1, 2), fraction(1, 3)),
        SingleModeState::cat(displacement.clone(), CatParity::Even).unwrap(),
        SingleModeState::cat(displacement, CatParity::Odd).unwrap(),
    ] {
        let characteristic = state.glauber_p().characteristic(&kx, &kp).unwrap();
        check_fourier_moments(&state, k2, [evaluate(&characteristic), 0.0]);
    }
}

#[test]
fn rotated_squeeze_has_the_declared_axis() {
    let rotation = Expr::mul([fraction(1, 2), pi()]);
    let state = SingleModeState::squeezed_vacuum(fraction(1, 2), rotation);
    let zero = Expr::integer(0);
    let one = Expr::integer(1);
    close(
        evaluate(&state.wigner(&one, &zero).unwrap()),
        (-(-1.0_f64).exp()).exp() / PI,
    );
    close(
        evaluate(&state.wigner(&zero, &one).unwrap()),
        (-1.0_f64.exp()).exp() / PI,
    );
}

fn check_fourier_moments(state: &SingleModeState, k2: f64, chi: [f64; 2]) {
    let x = Expr::symbol("x");
    let p = Expr::symbol("p");
    for (density, width) in [
        (state.wigner(&x, &p).unwrap(), 1.0),
        (state.husimi_q(&x, &p).unwrap(), 2.0),
    ] {
        let program = compile(&density, &[Symbol::new("x"), Symbol::new("p")]);
        let mut moments = [0.0; 3];
        let step = 1.0 / 6.0;
        for i in -72..72 {
            for j in -72..72 {
                let x = (f64::from(i) + 0.5) * step;
                let p = (f64::from(j) + 0.5) * step;
                let density = program.eval_point_f64(&[x, p]).unwrap() * step * step;
                let phase = (2.0 / 3.0) * x + 0.5 * p;
                moments[0] += density;
                moments[1] += density * phase.cos();
                moments[2] += density * phase.sin();
            }
        }
        let damping = (-width * k2 / 4.0).exp();
        close(moments[0], 1.0);
        close(moments[1], chi[0] * damping);
        close(moments[2], chi[1] * damping);
    }
}

fn compile(expr: &Expr, variables: &[Symbol]) -> OptimizedProgram {
    // These samples satisfy every guard. The binary64 compiler does not lower
    // nullary exact constants or guarded expressions.
    let numeric = AlgebraicRewrite.rewrite(expr, &NumericPi).unwrap();
    optimize_for_evaluation_with_variables(&numeric, variables)
        .unwrap_or_else(|error| panic!("failed to compile {numeric}: {error}"))
}

fn evaluate(expr: &Expr) -> f64 {
    compile(expr, &[]).eval_point_f64(&[]).unwrap()
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
}

struct NumericPi;

impl RewriteRule for NumericPi {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        (expression == &pi())
            .then(|| Expr::from_normalized_rational(BigRational::from_float(PI).unwrap()))
    }
}
