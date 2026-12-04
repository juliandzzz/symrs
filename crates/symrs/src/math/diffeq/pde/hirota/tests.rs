use super::{ExponentialTerm, SolitonEquation, SolitonError, hirota_d};
use crate::{DifferentiationError, DomainCondition, Expr, Symbol};
use num_bigint::BigInt;
use num_rational::BigRational;

#[test]
fn mixed_hirota_derivatives_use_left_minus_right() {
    let (t, x) = (Symbol::new("t"), Symbol::new("x"));
    let (te, xe) = (Expr::symbol(t.name()), Expr::symbol(x.name()));
    let f = Expr::mul([
        Expr::pow(te.clone(), 2).unwrap(),
        Expr::pow(xe.clone(), 3).unwrap(),
    ]);
    let g = Expr::mul([te.clone(), xe.clone()]);
    let mixed = Expr::mul([Expr::integer(24), te, xe]);
    assert_eq!(hirota_d(&f, &g, &t, &x, 2, 3).unwrap(), mixed);
    assert_eq!(
        hirota_d(&g, &f, &t, &x, 2, 3).unwrap(),
        Expr::mul([Expr::integer(-1), mixed]),
    );
    assert_eq!(hirota_d(&f, &g, &t, &x, 0, 0).unwrap(), Expr::mul([f, g]));
}

#[test]
fn hirota_weights_exceed_machine_integers_without_overflow() {
    let (t, x) = (Symbol::new("t"), Symbol::new("x"));
    let f = Expr::pow(Expr::symbol(x.name()), 34).unwrap();
    let factorial = (1..=68).fold(BigInt::from(1), |acc, n| acc * n);
    assert_eq!(
        hirota_d(&f, &f, &t, &x, 0, 68).unwrap(),
        Expr::integer(factorial)
    );
}

#[test]
fn hirota_preserves_domain_conditions_when_terms_cancel() {
    let (t, x) = (Symbol::new("t"), Symbol::new("x"));
    let xe = Expr::symbol(x.name());
    let f = Expr::pow(xe.clone(), -1).unwrap();
    let residual = hirota_d(&f, &f, &t, &x, 0, 1).unwrap();
    assert_eq!(residual.as_rational(), Some(&q(0, 1)));
    assert!(
        residual
            .domain_conditions()
            .contains(&DomainCondition::NonZero(xe))
    );
}

#[test]
fn hirota_propagates_unsupported_derivatives() {
    let (t, x) = (Symbol::new("t"), Symbol::new("x"));
    let f = Expr::apply("unknown", [Expr::symbol(x.name())]);
    assert!(matches!(
        hirota_d(&f, &Expr::integer(1), &t, &x, 0, 1),
        Err(DifferentiationError::UnsupportedFunction { .. }),
    ));
}

#[test]
fn kdv_one_soliton_verifies_and_materializes_as_tau() {
    let tau = SolitonEquation::Kdv
        .one_soliton(&integral_term(2, 1, -1))
        .unwrap();
    assert_eq!(tau, [integral_term(1, 0, 0), integral_term(2, 1, -1)]);
    assert!(SolitonEquation::Kdv.bilinear_residual(&tau).is_empty());
    let (x, t) = (Symbol::new("x"), Symbol::new("t"));
    let phase = Expr::add([
        Expr::symbol(x.name()),
        Expr::mul([Expr::integer(-1), Expr::symbol(t.name())]),
    ]);
    assert_eq!(
        Expr::add(tau.iter().map(|term| term.to_expr(&x, &t))),
        Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(2), Expr::apply("exp", [phase])])
        ]),
    );
}

#[test]
fn kdv_two_soliton_cancels_the_shared_phase_sum() {
    let equation = SolitonEquation::Kdv;
    let first = integral_term(2, 1, -1);
    let second = integral_term(3, 2, -8);
    let tau = equation.two_soliton(&first, &second).unwrap();
    assert_eq!(tau[3].amplitude(), &q(2, 3));
    assert_eq!(tau[3].phase(), &[q(3, 1), q(-9, 1)]);
    assert!(equation.bilinear_residual(&tau).is_empty());
    assert_eq!(
        equation.bilinear_residual(&tau[..3]),
        [integral_term(-72, 3, -9)]
    );
    let mut wrong_coupling = tau.clone();
    wrong_coupling[3] = integral_term(1, 3, -9);
    assert_eq!(
        equation.bilinear_residual(&wrong_coupling),
        [integral_term(36, 3, -9)]
    );
    let reversed = equation.two_soliton(&second, &first).unwrap();
    assert_eq!(reversed[3], tau[3]);
    assert!(equation.bilinear_residual(&reversed).is_empty());
}

#[test]
fn kdv_rejects_bad_waves_and_resonant_pairs() {
    let equation = SolitonEquation::Kdv;
    let wave = integral_term(1, 1, -1);
    let off_dispersion = integral_term(1, 1, 1);
    assert_eq!(
        equation.one_soliton(&off_dispersion),
        Err(SolitonError::OffDispersion)
    );
    assert_eq!(
        equation.two_soliton(&wave, &off_dispersion),
        Err(SolitonError::OffDispersion)
    );
    assert_eq!(
        equation.bilinear_residual(&[integral_term(1, 0, 0), off_dispersion]),
        [integral_term(4, 1, 1)],
    );
    assert_eq!(
        equation.one_soliton(&integral_term(1, 0, 0)),
        Err(SolitonError::ZeroWaveNumber)
    );
    assert_eq!(
        equation.one_soliton(&integral_term(0, 1, -1)),
        Err(SolitonError::NonPositiveAmplitude),
    );
    assert_eq!(
        equation.two_soliton(&wave, &integral_term(1, -1, 1)),
        Err(SolitonError::SumResonance),
    );
    assert_eq!(
        equation.two_soliton(&wave, &wave),
        Err(SolitonError::DifferenceResonance)
    );
}

#[test]
fn boussinesq_certifies_rational_waves_with_nonzero_temporal_slopes() {
    let equation = SolitonEquation::Boussinesq;
    let first = term(q(1, 1), q(3, 5), q(12, 25));
    let second = term(q(1, 1), q(4, 5), q(12, 25));
    let one = equation.one_soliton(&first).unwrap();
    assert!(equation.bilinear_residual(&one).is_empty());
    let two = equation.two_soliton(&first, &second).unwrap();
    assert_eq!(two[3], term(q(1, 73), q(7, 5), q(24, 25)));
    assert!(equation.bilinear_residual(&two).is_empty());
    assert_eq!(
        equation.bilinear_residual(&two[..3]),
        [term(q(-48, 625), q(7, 5), q(24, 25))],
    );
    let invalid = term(q(1, 1), q(3, 5), q(0, 1));
    assert_eq!(
        equation.one_soliton(&invalid),
        Err(SolitonError::OffDispersion)
    );
    assert_eq!(
        equation.bilinear_residual(&[integral_term(1, 0, 0), invalid]),
        [term(q(-288, 625), q(3, 5), q(0, 1))],
    );
}

#[test]
fn boussinesq_rejects_resonance_and_distinguishes_singular_bilinear_solutions() {
    let equation = SolitonEquation::Boussinesq;
    let first = term(q(1, 1), q(3, 5), q(12, 25));
    let opposite = term(q(1, 1), q(-3, 5), q(-12, 25));
    assert_eq!(
        equation.two_soliton(&first, &opposite),
        Err(SolitonError::SumResonance)
    );
    let second = term(q(1, 1), q(4, 5), q(-12, 25));
    assert_eq!(
        equation.two_soliton(&first, &second),
        Err(SolitonError::NegativeCoupling)
    );
    let singular_tau = [
        integral_term(1, 0, 0),
        first,
        second,
        term(q(-23, 49), q(7, 5), q(0, 1)),
    ];
    assert!(equation.bilinear_residual(&singular_tau).is_empty());
}

#[test]
fn exponential_term_normalizes_raw_ratios_at_the_boundary() {
    let raw = BigRational::new_raw(6.into(), (-8).into());
    let normalized = term(raw, q(1, 1), q(-1, 1));
    assert_eq!(normalized, term(q(-3, 4), q(1, 1), q(-1, 1)));
    assert_eq!(
        ExponentialTerm::new(q(1, 1), q(1, 1), BigRational::new_raw(0.into(), 0.into())),
        Err(SolitonError::ZeroDenominator),
    );
}

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn term(amplitude: BigRational, k: BigRational, omega: BigRational) -> ExponentialTerm {
    ExponentialTerm::new(amplitude, k, omega).unwrap()
}

fn integral_term(amplitude: i64, k: i64, omega: i64) -> ExponentialTerm {
    term(q(amplitude, 1), q(k, 1), q(omega, 1))
}
