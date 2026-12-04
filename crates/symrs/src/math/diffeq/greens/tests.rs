use num_traits::Zero;

use super::*;
use crate::math::PredicateDecision::True;
use crate::{differentiate, exp, pi};

fn x() -> Symbol {
    Symbol::new("x")
}
fn s() -> Symbol {
    Symbol::new("s")
}
fn r() -> Symbol {
    Symbol::new("r")
}
fn t() -> Symbol {
    Symbol::new("t")
}
fn radial() -> SpacetimeCoordinates {
    SpacetimeCoordinates::Radial(r())
}
fn evolution() -> SpacetimeCoordinates {
    SpacetimeCoordinates::RadialTime {
        radius: r(),
        time: t(),
    }
}
fn assumptions() -> Assumptions {
    Assumptions::new()
}
fn limits() -> GreenLimits {
    GreenLimits::default()
}
fn one() -> Expr {
    Expr::integer(1)
}
fn zero() -> Expr {
    Expr::integer(0)
}
fn ratio(n: i64, d: i64) -> Expr {
    Expr::rational(n, d).unwrap()
}

fn negative_second_derivative(boundary: [BoundaryCondition; 2]) -> SturmLiouvilleProblem {
    SturmLiouvilleProblem {
        coordinate: x(),
        interval: [zero(), one()],
        p: Expr::integer(-1),
        q: zero(),
        boundary,
        basis: [one(), sym(&x())],
    }
}

#[test]
fn dirichlet_tent_and_weighted_derivative_jump() {
    let problem =
        negative_second_derivative([BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet]);
    let kernel = sturm_liouville_green(&problem, &s(), &assumptions(), limits()).unwrap();
    let expected_left = Expr::mul([sym(&x()), difference(one(), sym(&s()))]);
    let expected_right = Expr::mul([sym(&s()), difference(one(), sym(&x()))]);
    assert_eq!(
        normalized(
            &difference(kernel.x_le_source.clone(), expected_left),
            limits()
        )
        .unwrap(),
        zero()
    );
    assert_eq!(
        normalized(
            &difference(kernel.x_ge_source.clone(), expected_right),
            limits()
        )
        .unwrap(),
        zero()
    );
    let derivative_jump = difference(
        differentiate(&kernel.x_ge_source, &x()).unwrap(),
        differentiate(&kernel.x_le_source, &x()).unwrap(),
    );
    assert_eq!(
        normalized(&at(&derivative_jump, &x(), &sym(&s())).unwrap(), limits()).unwrap(),
        Expr::integer(-1)
    );
}

#[test]
fn weighted_variable_coefficient_neumann_robin_and_resonance() {
    let mut problem = negative_second_derivative([
        BoundaryCondition::Neumann,
        BoundaryCondition::Robin {
            value: one(),
            derivative: one(),
        },
    ]);
    let kernel = sturm_liouville_green(&problem, &s(), &assumptions(), limits()).unwrap();
    assert_eq!(
        normalized(
            &difference(kernel.x_le_source, difference(Expr::integer(2), sym(&s()))),
            limits()
        )
        .unwrap(),
        zero()
    );
    problem.boundary[1] = BoundaryCondition::Neumann;
    assert!(matches!(
        sturm_liouville_green(&problem, &s(), &assumptions(), limits()),
        Err(GreenError::Resonant)
    ));
    problem.boundary = [BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet];
    problem.p = Expr::pow(Expr::add([one(), sym(&x())]), 2).unwrap();
    problem.basis[1] = quotient(one(), Expr::add([one(), sym(&x())])).unwrap();
    let weighted = sturm_liouville_green(&problem, &s(), &assumptions(), limits()).unwrap();
    assert_eq!(
        weighted.normalization.as_rational(),
        ratio(1, 2).as_rational()
    );
}

#[test]
fn helmholtz_boundary_problem_with_symbolic_positive_k() {
    let mut problem =
        negative_second_derivative([BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet]);
    let k = Expr::symbol("k");
    let kx = Expr::mul([k.clone(), sym(&x())]);
    problem.q = Expr::pow(k.clone(), 2).unwrap();
    problem.basis = [exp(&kx), exp(neg(kx))];
    let mut facts = assumptions();
    facts.assume(Predicate::positive(k), true).unwrap();
    let kernel = sturm_liouville_green(&problem, &s(), &facts, limits()).unwrap();
    assert_ne!(kernel.normalization, zero());
    assert!(matches!(
        sturm_liouville_green(&problem, &s(), &assumptions(), limits()),
        Err(GreenError::Undecidable(_))
    ));
}

#[test]
fn sturm_liouville_invalid_inputs_have_typed_errors() {
    let mut problem =
        negative_second_derivative([BoundaryCondition::Dirichlet, BoundaryCondition::Dirichlet]);
    problem.p = sym(&x());
    assert!(matches!(
        sturm_liouville_green(&problem, &s(), &assumptions(), limits()),
        Err(GreenError::Singular(_))
    ));
    problem.p = Expr::integer(-1);
    problem.basis[1] = Expr::integer(2);
    assert!(matches!(
        sturm_liouville_green(&problem, &s(), &assumptions(), limits()),
        Err(GreenError::Singular(_))
    ));
    problem.basis[1] = Expr::pow(sym(&x()), 2).unwrap();
    assert!(matches!(
        sturm_liouville_green(&problem, &s(), &assumptions(), limits()),
        Err(GreenError::VerificationFailed(_))
    ));
    assert!(matches!(
        sturm_liouville_green(&problem, &x(), &assumptions(), limits()),
        Err(GreenError::InvalidCoordinates)
    ));
}

fn assert_residual_zero(solution: &FundamentalSolution) {
    let residual = solution.classical_residual(limits()).unwrap().unwrap();
    assert!(
        residual.as_rational().is_some_and(Zero::is_zero),
        "{residual}"
    );
}

#[test]
fn elliptic_radial_formulas_and_classical_residuals() {
    for dimension in 2..=6 {
        let kernel = fundamental_solution(
            PdeOperator::Laplace,
            dimension,
            radial(),
            &assumptions(),
            limits(),
        )
        .unwrap();
        assert_eq!(kernel.support(), &DistributionSupport::AllSpace);
        assert_eq!(
            kernel.regular_part().unwrap().0,
            ClassicalRegion::AwayFromOrigin
        );
        assert_residual_zero(&kernel);
    }
    let laplace4 =
        fundamental_solution(PdeOperator::Laplace, 4, radial(), &assumptions(), limits()).unwrap();
    let scaled = Expr::mul([
        Expr::pow(pi(), 2).unwrap(),
        Expr::pow(sym(&r()), 2).unwrap(),
        laplace4.regular_part().unwrap().1.clone(),
    ]);
    assert_eq!(
        normalized(&scaled, limits()).unwrap().as_rational(),
        ratio(1, 4).as_rational()
    );
    for dimension in 1..=6 {
        let kernel = fundamental_solution(
            PdeOperator::Biharmonic,
            dimension,
            radial(),
            &assumptions(),
            limits(),
        )
        .unwrap();
        assert_residual_zero(&kernel);
    }
    for dimension in [1, 2, 3] {
        let kernel = fundamental_solution(
            PdeOperator::OutgoingHelmholtz {
                wave_number: Expr::integer(2),
            },
            dimension,
            radial(),
            &assumptions(),
            limits(),
        )
        .unwrap();
        assert!(
            kernel
                .regular_part()
                .unwrap()
                .1
                .to_string()
                .contains(if dimension == 2 { "BesselY" } else { "sin" })
        );
        assert_residual_zero(&kernel);
    }
}

#[test]
fn heat_and_wave_separate_support_from_classical_region() {
    let kappa = Expr::symbol("kappa");
    let mut facts = assumptions();
    facts
        .assume(Predicate::positive(kappa.clone()), true)
        .unwrap();
    for dimension in 1..=4 {
        let heat = fundamental_solution(
            PdeOperator::Heat {
                diffusivity: kappa.clone(),
            },
            dimension,
            evolution(),
            &facts,
            limits(),
        )
        .unwrap();
        assert_eq!(heat.support(), &DistributionSupport::FutureTimeHalfSpace);
        assert_eq!(
            heat.regular_part().unwrap().0,
            ClassicalRegion::PositiveTime
        );
        assert_residual_zero(&heat);
    }
    let speed = Expr::integer(2);
    for dimension in [1, 2, 3] {
        let wave = fundamental_solution(
            PdeOperator::Wave {
                speed: speed.clone(),
            },
            dimension,
            evolution(),
            &assumptions(),
            limits(),
        )
        .unwrap();
        if dimension == 3 {
            assert_eq!(
                wave.support(),
                &DistributionSupport::ForwardConeShell {
                    speed: speed.clone()
                }
            );
            assert!(wave.regular_part().is_none());
            assert!(wave.classical_residual(limits()).unwrap().is_none());
            let expected = quotient(
                crate::math::analysis::integral_transforms::dirac_delta(difference(
                    sym(&t()),
                    quotient(sym(&r()), speed.clone()).unwrap(),
                )),
                Expr::mul([Expr::integer(16), pi(), sym(&r())]),
            )
            .unwrap();
            assert_eq!(wave.shell(), Some(&expected));
        } else {
            assert_eq!(
                wave.support(),
                &DistributionSupport::ClosedForwardCone {
                    speed: speed.clone()
                }
            );
            assert_eq!(
                wave.regular_part().unwrap().0,
                ClassicalRegion::ForwardConeInterior
            );
            assert!(wave.shell().is_none());
            if dimension == 1 {
                assert_eq!(wave.regular_part().unwrap().1, &ratio(1, 4));
            }
            assert_residual_zero(&wave);
        }
    }
}

#[test]
fn klein_gordon_massless_limit_and_shell_preserving_duhamel() {
    let speed = Expr::integer(2);
    for d in 1..=3 {
        let wave = fundamental_solution(
            PdeOperator::Wave {
                speed: speed.clone(),
            },
            d,
            evolution(),
            &assumptions(),
            limits(),
        )
        .unwrap();
        let kg0 = fundamental_solution(
            PdeOperator::KleinGordon {
                speed: speed.clone(),
                mass: zero(),
            },
            d,
            evolution(),
            &assumptions(),
            limits(),
        )
        .unwrap();
        assert_eq!(kg0.support(), wave.support());
        assert_eq!(kg0.regular_part(), wave.regular_part());
        assert_eq!(kg0.shell(), wave.shell());
        let kg = fundamental_solution(
            PdeOperator::KleinGordon {
                speed: speed.clone(),
                mass: one(),
            },
            d,
            evolution(),
            &assumptions(),
            limits(),
        )
        .unwrap();
        assert_eq!(
            kg.regular_part().unwrap().0,
            ClassicalRegion::ForwardConeInterior
        );
        assert!(
            kg.regular_part()
                .unwrap()
                .1
                .to_string()
                .contains(if d == 2 { "cos" } else { "BesselJ" })
        );
        assert_eq!(kg.shell(), wave.shell());
        assert_residual_zero(&kg);
        if d == 3 {
            let field = [x(), Symbol::new("y"), Symbol::new("z")];
            let source = [Symbol::new("xi"), Symbol::new("eta"), Symbol::new("zeta")];
            let forcing = Expr::mul([sym(&source[0]), sym(&s())]);
            let duhamel =
                DuhamelConvolution::new(&kg, &field, &source, s(), forcing.clone(), limits())
                    .unwrap();
            assert_eq!(duhamel.lag, difference(sym(&t()), sym(&s())));
            assert_eq!(duhamel.forcing, forcing);
            assert_eq!(duhamel.kernel.shell(), kg.shell());
            for symbol in field.iter().chain(&source) {
                assert!(duhamel.radius.contains_symbol(symbol));
            }
            assert!(matches!(
                DuhamelConvolution::new(&kg, &field, &field, s(), forcing, limits()),
                Err(GreenError::InvalidCoordinates)
            ));
        }
    }
}

#[test]
fn pde_boundary_validation() {
    let wave = PdeOperator::Wave { speed: one() };
    assert!(matches!(
        fundamental_solution(wave.clone(), 4, evolution(), &assumptions(), limits()),
        Err(GreenError::InvalidDimension(4))
    ));
    assert!(matches!(
        fundamental_solution(wave.clone(), 1, radial(), &assumptions(), limits()),
        Err(GreenError::InvalidCoordinates)
    ));
    assert!(matches!(
        fundamental_solution(
            wave.clone(),
            1,
            evolution(),
            &assumptions(),
            limits().with_max_nodes(0)
        ),
        Err(GreenError::InvalidLimits)
    ));
    assert!(matches!(
        fundamental_solution(
            wave,
            3,
            evolution(),
            &assumptions(),
            limits().with_max_dimension(2)
        ),
        Err(GreenError::ResourceLimit(_))
    ));
    let heat = PdeOperator::Heat {
        diffusivity: zero(),
    };
    assert!(matches!(
        fundamental_solution(heat, 2, evolution(), &assumptions(), limits()),
        Err(GreenError::InvalidParameter(_))
    ));
    let k = Expr::symbol("k");
    let outgoing = PdeOperator::OutgoingHelmholtz {
        wave_number: k.clone(),
    };
    assert!(matches!(
        fundamental_solution(outgoing.clone(), 2, radial(), &assumptions(), limits()),
        Err(GreenError::Undecidable(_))
    ));
    let mut facts = assumptions();
    facts.assume(Predicate::positive(k.clone()), true).unwrap();
    assert_eq!(facts.decide(&Predicate::positive(k)), True);
    assert!(fundamental_solution(outgoing, 2, radial(), &facts, limits()).is_ok());
}
