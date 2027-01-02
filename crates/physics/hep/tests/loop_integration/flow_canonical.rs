//! Public canonicalization tests with exact gauge and physics oracles.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_algebra::{
    ParametricPolynomial, Polynomial, RationalFunction as Rat, RationalFunctionMatrix,
};
use symrs_core::Symbol;
use symrs_hep::flow::{
    BoundarySeed, CanonicalError, CanonicalSystem, DifferentialEquationSystem, EvaluationOptions,
    IntegralEvaluator, LaurentSeries,
};
use symrs_hep::hyperlog::{algebra::HyperlogExpr, numeric};
use symrs_hep::{IntegralFamily, IntegralId, SeedBounds};

#[test]
fn removes_double_and_triple_finite_poles() {
    let (x, _) = variables();
    let p = x.sub(&rat(2)).unwrap();
    for (order, numerator) in [(2, -1), (3, -2)] {
        // d[(x-2)^(1-order)] is a removable nilpotent term.
        let off_diagonal = rat(numerator).div(&p.pow(order).unwrap()).unwrap();
        assert_removes_nilpotent_pole(off_diagonal);
    }
}

#[test]
fn removes_double_and_triple_poles_at_infinity() {
    let (x, _) = variables();
    // In z=1/x, dx and 2x dx have double and triple poles respectively.
    for off_diagonal in [Rat::one(), rat(2).mul(&x).unwrap()] {
        assert_removes_nilpotent_pole(off_diagonal);
    }
}

#[test]
fn fuchsianizes_a_moser_pencil_with_a_nonconstant_kernel() {
    let (x, _) = variables();
    let zero = Rat::zero();
    // A₀=E₁₂ and A₁=E₃₁: the Moser pencil on ker(A₀) has kernel (-λ,1).
    let system = x_system(vec![
        vec![
            zero.clone(),
            x.pow(2).unwrap().reciprocal().unwrap(),
            zero.clone(),
        ],
        vec![zero.clone(), zero.clone(), zero.clone()],
        vec![x.reciprocal().unwrap(), zero.clone(), zero],
    ]);
    let canonical = system.canonicalize().unwrap();
    assert_exact_gauge(&system, &canonical);
    assert_letters(&canonical, &[x]);
}

#[test]
fn normalization_removes_the_apparent_pole_created_by_moser() {
    let (x, eps) = variables();
    let diagonal = eps.div(&x).unwrap();
    let off_diagonal = x
        .pow(2)
        .unwrap()
        .reciprocal()
        .unwrap()
        .add(&diagonal)
        .unwrap();
    // Using infinity as a balance endpoint moves the irregular term there.
    // A regular finite endpoint becomes apparent and must then disappear.
    let system = x_system(vec![
        vec![diagonal.clone(), off_diagonal],
        vec![Rat::zero(), diagonal],
    ]);
    let canonical = system.canonicalize().unwrap();
    assert_exact_gauge(&system, &canonical);
    assert_letters(&canonical, &[x]);
}

#[test]
fn rejects_moser_irregularity_and_unsupported_pole_locations() {
    let (x, eps) = variables();
    let irregular = x_system(vec![vec![x.pow(2).unwrap().reciprocal().unwrap()]]);
    assert!(matches!(
        irregular.canonicalize(),
        Err(CanonicalError::Fuchsianization(_))
    ));
    for denominator in [
        x.sub(&eps).unwrap(),
        x.pow(2).unwrap().add(&Rat::one()).unwrap(),
    ] {
        let unsupported = x_system(vec![vec![denominator.reciprocal().unwrap()]]);
        assert!(matches!(
            unsupported.canonicalize(),
            Err(CanonicalError::Unsupported(_))
        ));
    }
}

#[test]
fn factorization_uses_generic_regulator_not_a_degenerate_sample() {
    let (x, eps) = variables();
    // The rank jumps at ε=1, so specializing the intertwining equations there
    // would incorrectly find no invertible solution.
    let coefficient = eps
        .mul(&eps.sub(&Rat::one()).unwrap())
        .unwrap()
        .div(&x)
        .unwrap();
    let system = x_system(vec![
        vec![Rat::zero(), coefficient],
        vec![Rat::zero(), Rat::zero()],
    ]);
    let canonical = system.canonicalize().unwrap();
    assert_exact_gauge(&system, &canonical);
    assert_letters(&canonical, &[x]);
}

#[test]
fn invertible_intertwiner_requires_combining_singular_basis_matrices() {
    let (x, eps) = variables();
    let coefficient = eps.div(&x).unwrap();
    // Distinct slopes give two rank-one intertwining directions. Their generic
    // linear combination is invertible, but neither basis matrix is.
    let system = x_system(vec![
        vec![coefficient.clone(), eps.mul(&coefficient).unwrap()],
        vec![Rat::zero(), rat(2).mul(&coefficient).unwrap()],
    ]);
    let canonical = system.canonicalize().unwrap();
    assert_exact_gauge(&system, &canonical);
    assert_letters(&canonical, &[x]);
}

#[test]
fn normalized_but_nonlinear_regulator_dependence_cannot_be_factored() {
    let (x, eps) = variables();
    let denominator = x.mul(&Rat::one().add(&eps).unwrap()).unwrap();
    let system = x_system(vec![vec![eps.div(&denominator).unwrap()]]);
    assert!(matches!(
        system.canonicalize(),
        Err(CanonicalError::Factorization(_))
    ));
}

#[test]
fn canonicalizes_triangle_and_two_mass_kite_on_the_threshold_cover() {
    // The massive triangle in the (tadpole,bubble,triangle) basis and the
    // (1,4,5) cut of the kite with a massless bridge in (I, <z>) at m²=1.
    let triangle = cut_system(
        [
            ["0", "0", "0"],
            ["-2+2*eps", "2-eps*x", "0"],
            ["1-eps", "-1+2*eps", "4-x"],
        ],
        "x*(x-4)",
    );
    let kite = cut_system(
        [
            ["4-4*eps*x-2*eps+3*x", "-6+6*eps"],
            ["-eps*x-eps*x^2+2*eps+x^2", "-2-x+2*eps+eps*x"],
        ],
        "x*(x-4)",
    );
    for (system, poles) in [
        (triangle, vec![q(-1), q(0)]),
        (kite, vec![q(-1), q(0), q(1)]),
    ] {
        let canonical = system.canonicalize().unwrap();
        assert_ne!(*canonical.parameter(), system.parameter());
        let t = Rat::variable(canonical.parameter().clone());
        let cover = t
            .sub(&Rat::one())
            .unwrap()
            .pow(2)
            .unwrap()
            .div(&t)
            .unwrap()
            .neg();
        assert_eq!(canonical.variable_map(), Some(&cover));
        assert!(
            canonical
                .residues()
                .iter()
                .map(|(p, _)| p.as_rational().unwrap())
                .eq(poles)
        );
        assert_exact_gauge(&system, &canonical);
    }
}

#[test]
fn handles_shifted_thresholds_and_ramification_at_infinity() {
    let shifted = cut_system([["x-3+eps"]], "(x-1)*(x-5)");
    let infinity = cut_system([["1/2+eps"]], "x-3");
    for system in [shifted, infinity] {
        let canonical = system.canonicalize().unwrap();
        assert!(canonical.variable_map().is_some());
        assert_exact_gauge(&system, &canonical);
    }
    let rational = cut_system([["2+eps"]], "x");
    assert!(rational.canonicalize().unwrap().variable_map().is_none());
}

#[test]
fn reports_obstructions_without_claiming_unverified_ellipticity() {
    // The extra pole at 1 pulls back to x²−x+1, outside the rational dlog alphabet.
    let nonsplit = cut_system([["(x-2)*(x-1)+eps*x*(x-4)"]], "x*(x-4)*(x-1)");
    assert!(
        matches!(nonsplit.canonicalize(), Err(CanonicalError::QuadraticCover { source, .. }) if matches!(*source, CanonicalError::Unsupported(_)))
    );
    let four = cut_system([["3*x^2-6*x+2"]], "2*x*(x-1)*(x-2)");
    assert!(
        matches!(four.canonicalize(), Err(CanonicalError::HalfIntegerOffsets { finite, infinity: true }) if finite.len() == 3)
    );
    let third = cut_system([["1/3"]], "x");
    assert!(matches!(
        third.canonicalize(),
        Err(CanonicalError::Normalization(_))
    ));
}

#[test]
fn recognizes_the_regulated_equal_mass_sunrise_quotient() {
    // S₃ quotient on the equal-mass cut, basis (I, <z²>), D = 4 − 2ε.
    let sunrise = cut_system(
        [
            ["6-9/2*eps-5/2*eps*x^2-eps*x+2*x^2+8*x", "-6+9/2*eps"],
            [
                "15-18*eps*x-27/2*eps-9*eps*x^2-2*eps*x^3-1/6*eps*x^4+1/3*x^4+14*x^2+56*x",
                "-15-18*x-1/2*eps*x^2+11*eps*x+27/2*eps+x^2",
            ],
        ],
        "x*(x-1)*(x-9)",
    );
    let error = sunrise.canonicalize().unwrap_err();
    assert!(
        matches!(error, CanonicalError::EllipticObstruction(_)),
        "{error}"
    );
    assert!(error.to_string().contains("equal-mass sunrise"));
}

fn cut_system<const N: usize>(
    numerators: [[&str; N]; N],
    denominator: &str,
) -> DifferentialEquationSystem {
    let parse = |s: &str| Rat::from_expr_algebraic(&symrs::parse_expr(s).unwrap()).unwrap();
    let denominator = parse(denominator);
    x_system(
        numerators
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|entry| parse(entry).div(&denominator).unwrap())
                    .collect()
            })
            .collect(),
    )
}

#[test]
fn canonicalizes_the_rationalized_equal_mass_bubble_ibp_system() {
    let rho_symbol = Symbol::new("rho");
    let rho_variable = Rat::variable(rho_symbol.clone());
    let (x, _) = variables();
    let family = IntegralFamily::equal_mass_bubble(Rat::one(), rho_variable.neg()).unwrap();
    let basis = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
    let bubble = DifferentialEquationSystem::from_family(
        &family,
        &basis,
        rho_symbol.clone(),
        Symbol::new("eps"),
        SeedBounds::new(2, 1),
    )
    .unwrap();

    // rho=-s/m²=(1-x)²/x makes sqrt(rho*(rho+4))=(1-x²)/x for 0<x<1.
    let rho = x.sub(&Rat::one()).unwrap().pow(2).unwrap().div(&x).unwrap();
    let drho_dx = Rat::one()
        .sub(&x.pow(2).unwrap().reciprocal().unwrap())
        .unwrap();
    let substitutions = [(rho_symbol, rho)].into();
    let matrix = bubble
        .matrix()
        .iter()
        .map(|row| {
            row.iter()
                .map(|entry| {
                    entry
                        .substitute(&substitutions)
                        .unwrap()
                        .mul(&drho_dx)
                        .unwrap()
                })
                .collect()
        })
        .collect();
    let system = x_system(matrix);

    let canonical = system.canonicalize().unwrap();

    assert_exact_gauge(&system, &canonical);
    assert_letters(&canonical, &[x.clone(), x.add(&Rat::one()).unwrap()]);
    let traces: BTreeMap<_, _> = canonical
        .residues()
        .iter()
        .map(|(pole, residue)| {
            (
                pole.as_rational().unwrap(),
                residue[0][0]
                    .add(&residue[1][1])
                    .unwrap()
                    .as_rational()
                    .unwrap(),
            )
        })
        .collect();
    assert_eq!(traces, BTreeMap::from([(q(-1), q(-2)), (q(0), q(1))]));
}

#[test]
fn massless_box_weight_two_hyperlogs_match_original_numerical_flow() {
    let (x, _) = variables();
    let x_plus_one = x.add(&Rat::one()).unwrap();
    let system = massless_box_connection();
    // Rational initial data excites mixed words; these are not physical box boundary constants.
    let boundary = [
        vec![q(1), q(0), q(0)],
        vec![q(0), q(0), q(1)],
        vec![q(0), q(0), q(2)],
    ];
    let x0 = q(1);

    let canonical = system.canonicalize().unwrap();
    let expansion = canonical.expand_hyperlogs(&x0, &boundary, 2).unwrap();

    assert_exact_gauge(&system, &canonical);
    assert_letters(&canonical, &[x, x_plus_one]);
    assert_eq!(expansion.len(), 3);
    assert!(expansion[0][2].terms().next().is_none());
    assert_eq!(
        word_coefficients(&expansion[1][2]),
        BTreeMap::from([(vec![], q(1)), (vec![q(-2)], q(-1))])
    );
    // The base point is x0=1, so physical poles 0 and -1 become letters -1 and -2.
    let a = q(-1);
    let b = q(-2);
    assert_eq!(
        word_coefficients(&expansion[2][2]),
        BTreeMap::from([
            (vec![], q(2)),
            (vec![a.clone()], q(-1)),
            (vec![b.clone()], q(1)),
            (vec![a, b.clone()], q(1)),
            (vec![b.clone(), b], q(-1)),
        ])
    );

    let seed = BoundarySeed::new(
        1.0.into(),
        (0..system.dimension())
            .map(|component| {
                LaurentSeries::new(
                    0,
                    boundary
                        .iter()
                        .map(|order| order[component].to_f64().unwrap().into())
                        .collect(),
                )
                .unwrap()
            })
            .collect(),
    );
    let evaluator = IntegralEvaluator::new(
        &system,
        EvaluationOptions {
            epsilon_order: 2,
            ..EvaluationOptions::default()
        },
    )
    .unwrap();
    let destination = 1.5;
    let (values, _) = evaluator.evaluate(&seed, destination.into()).unwrap();
    let exact = evaluate_hyperlogs(&expansion[2][2], destination - x0.to_f64().unwrap());
    let transported = values[2].coefficient(2);
    let error = (exact.re - transported.re).hypot(exact.im - transported.im);
    assert!(error < 1e-11, "MPL={exact:?}, transport={transported:?}");
}

#[test]
fn physical_massless_box_matches_its_gamma_normalized_finite_part() {
    let system = massless_box_connection();
    let canonical = system.canonicalize().unwrap();
    let x0 = q(1);
    // B_s=1, B_t=x^(-ε). At the symmetric point the physical normalized
    // box has F=2+0·ε−(π²/2) ε². Propagate its rational boundary terms and
    // add the independent weight-two constant by linearity.
    let expansion = canonical
        .expand_hyperlogs(&x0, &[vec![q(1), q(1), q(2)]], 2)
        .unwrap();
    assert!(matches!(
        canonical.expand_hyperlogs(&q(0), &[vec![q(1), q(1), q(2)]], 2),
        Err(CanonicalError::InvalidBoundary(_))
    ));
    let x: f64 = 1.5;
    let z = x - 1.0;
    let logarithm = x.ln();
    let constant = -std::f64::consts::PI.powi(2) / 2.0;
    // F=(1+x^(−ε))−ε²(log²(x)+π²)/2+O(ε³) for s=−1, t=−x.
    let reference = [
        2.0,
        -logarithm,
        logarithm.powi(2) / 2.0 - (logarithm.powi(2) + std::f64::consts::PI.powi(2)) / 2.0,
    ];
    for (order, expected) in reference.into_iter().enumerate() {
        let mut mpl = evaluate_hyperlogs(&expansion[order][2], z);
        if order == 2 {
            mpl.re += constant;
        }
        assert!(
            (mpl.re - expected).hypot(mpl.im) < 1e-11,
            "ε^{order}: {mpl:?} vs {expected}"
        );
    }
}

#[test]
fn equal_mass_sunrise_picard_fuchs_block_is_not_rational_epsilon_form() {
    let (x, _) = variables();
    let a = x.sub(&rat(1)).unwrap();
    let b = x.sub(&rat(9)).unwrap();
    // D=2 homogeneous block: (p S')' + (x-3) S = 0, p=x(x-1)(x-9),
    // with x=s/m² (Adams, Bogner, Weinzierl, arXiv:1302.7004). The basis
    // (S, x S') is Fuchsian, but its periods are elliptic, not rational MPLs.
    let system = x_system(vec![
        vec![Rat::zero(), x.reciprocal().unwrap()],
        vec![
            rat(3).sub(&x).unwrap().div(&a.mul(&b).unwrap()).unwrap(),
            a.reciprocal()
                .unwrap()
                .add(&b.reciprocal().unwrap())
                .unwrap()
                .neg(),
        ],
    ]);

    let result = system.canonicalize();

    assert!(
        matches!(result, Err(CanonicalError::EllipticObstruction(_))),
        "{result:?}"
    );
}

fn assert_removes_nilpotent_pole(off_diagonal: Rat) {
    let (x, eps) = variables();
    let diagonal = eps.div(&x).unwrap();
    let system = x_system(vec![
        vec![diagonal.clone(), off_diagonal],
        vec![Rat::zero(), diagonal],
    ]);
    let canonical = system.canonicalize().unwrap();

    assert_exact_gauge(&system, &canonical);
    assert_letters(&canonical, &[x]);
    assert_eq!(
        canonical.residues(),
        &[(rat(0), vec![vec![rat(1), rat(0)], vec![rat(0), rat(1)]])]
    );
    assert_eq!(
        canonical.infinity_residue().unwrap(),
        vec![vec![rat(-1), rat(0)], vec![rat(0), rat(-1)]]
    );
}

fn massless_box_connection() -> DifferentialEquationSystem {
    // At s=-1, t=-x use normalized bubbles B_s, B_t with B_t=x^(-eps) B_s.
    // The scalar box with its gamma and 1/(s*t*eps²) factors removed is
    // F=B_s H(1+1/x)+B_t H(1+x), H(z)=2F1(1,-eps;1-eps;z).
    // Differentiating z H'=eps*(H-1/(1-z)) gives the row below in (B_s,B_t,F).
    let (x, eps) = variables();
    let at_zero = eps.div(&x).unwrap();
    let at_minus_one = eps.div(&x.add(&Rat::one()).unwrap()).unwrap();
    let difference = at_zero.sub(&at_minus_one).unwrap();
    x_system(vec![
        vec![Rat::zero(), Rat::zero(), Rat::zero()],
        vec![Rat::zero(), at_zero.neg(), Rat::zero()],
        vec![at_minus_one.neg(), difference.clone(), difference.neg()],
    ])
}

fn assert_exact_gauge(system: &DifferentialEquationSystem, canonical: &CanonicalSystem) {
    // I=T J implies A T = T' + T eps Σ R_a/(x-a). Certify this identity
    // directly over Q(x,eps), using the public algebra rather than flow internals.
    let x = Rat::variable(canonical.parameter().clone());
    let epsilon = Rat::variable(system.epsilon());
    let mut connection =
        RationalFunctionMatrix::zeros(system.dimension(), system.dimension()).unwrap();
    for (pole, residue) in canonical.residues() {
        let kernel = epsilon.div(&x.sub(pole).unwrap()).unwrap();
        let term = RationalFunctionMatrix::from_rows(
            residue
                .iter()
                .map(|row| row.iter().map(|entry| kernel.mul(entry).unwrap()).collect())
                .collect(),
        )
        .unwrap();
        connection = connection.add(&term).unwrap();
    }
    let transform = RationalFunctionMatrix::from_rows(canonical.gauge().to_vec()).unwrap();
    assert!(!transform.determinant().unwrap().is_zero());
    let mut matrix = system.matrix().to_vec();
    if let Some(map) = canonical.variable_map() {
        let substitution = [(system.parameter(), map.clone())].into();
        let jacobian = differentiate(map, canonical.parameter());
        for entry in matrix.iter_mut().flatten() {
            *entry = entry
                .substitute(&substitution)
                .unwrap()
                .mul(&jacobian)
                .unwrap();
        }
    } else {
        assert_eq!(*canonical.parameter(), system.parameter());
    }
    let a = RationalFunctionMatrix::from_rows(matrix).unwrap();
    let derivative = RationalFunctionMatrix::from_rows(
        canonical
            .gauge()
            .iter()
            .map(|row| {
                row.iter()
                    .map(|entry| differentiate(entry, canonical.parameter()))
                    .collect()
            })
            .collect(),
    )
    .unwrap();
    let residual = a
        .mul(&transform)
        .unwrap()
        .sub(&transform.mul(&connection).unwrap())
        .unwrap()
        .sub(&derivative)
        .unwrap();
    assert!(
        residual.entries().iter().all(Rat::is_zero),
        "nonzero gauge residual: {residual:?}"
    );
}

fn differentiate(f: &Rat, x: &Symbol) -> Rat {
    let derivative = |poly: &Polynomial| {
        let dx = ParametricPolynomial::from_expr(&poly.to_expr(), x)
            .unwrap()
            .derivative()
            .unwrap();
        Rat::from_expr_algebraic(&dx.to_expr().unwrap()).unwrap()
    };
    let num = Rat::from_polynomial(f.numerator().clone());
    let denom = Rat::from_polynomial(f.denominator().clone());
    let first = derivative(f.numerator()).mul(&denom).unwrap();
    let second = num.mul(&derivative(f.denominator())).unwrap();
    first
        .sub(&second)
        .unwrap()
        .div(&denom.pow(2).unwrap())
        .unwrap()
}

fn assert_letters(system: &CanonicalSystem, expected: &[Rat]) {
    let letters = system.dlog_letters().unwrap();
    assert_eq!(letters.len(), expected.len());
    for letter in expected {
        assert!(letters.contains(letter), "missing dlog letter {letter}");
    }
}

fn word_coefficients(expression: &HyperlogExpr) -> BTreeMap<Vec<BigRational>, BigRational> {
    expression
        .terms()
        .map(|(word, coefficient)| {
            (
                word.letters()
                    .iter()
                    .map(|letter| letter.as_rational().unwrap().clone())
                    .collect(),
                coefficient.as_rational().unwrap().clone(),
            )
        })
        .collect()
}

fn evaluate_hyperlogs(expression: &HyperlogExpr, z: f64) -> numeric::Complex64 {
    expression
        .terms()
        .fold(numeric::Complex64::ZERO, |sum, (word, coefficient)| {
            let letters: Vec<_> = word
                .letters()
                .iter()
                .map(|letter| letter.as_rational().unwrap().to_f64().unwrap())
                .collect();
            let term = numeric::evaluate(&letters, numeric::Complex64::from_real(z)).unwrap();
            sum + term.value * coefficient.as_rational().unwrap().to_f64().unwrap()
        })
}

fn x_system(matrix: Vec<Vec<Rat>>) -> DifferentialEquationSystem {
    DifferentialEquationSystem::from_matrix(Symbol::new("x"), Symbol::new("eps"), matrix).unwrap()
}

fn variables() -> (Rat, Rat) {
    (
        Rat::variable(Symbol::new("x")),
        Rat::variable(Symbol::new("eps")),
    )
}

fn rat(value: i64) -> Rat {
    Rat::from_rational(q(value))
}

fn q(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}
