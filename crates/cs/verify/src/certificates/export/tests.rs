use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs_algebra::{Polynomial, RationalFunction};
use symrs_core::Symbol;

use super::{ExportError, ProofCertificate, export_coq, export_isabelle, export_lean4};
use crate::certificates::{
    NullstellensatzCertificate, PositivstellensatzSosCertificate, RealAlgebraicWitnessCertificate,
    WitnessValue, WzTelescopingCertificate, WzTelescopingKind,
};
use symrs::math::real_geometry::formula::RelationOp;

#[test]
fn all_script_formats_preserve_the_claim_and_have_no_placeholders() {
    let exporters = [export_lean4, export_coq, export_isabelle];
    for (name, certificate) in examples() {
        for export in exporters {
            let script = export(&certificate).unwrap();
            for placeholder in ["sorry", "admit", "axiom", "Admitted", "Axiom"] {
                assert!(!script.contains(placeholder), "{name}: {script}");
            }
            match name {
                "nullstellensatz" => {
                    assert!(script.contains("False") && script.contains("h_identity"))
                }
                "sos" => assert!(
                    script.contains("h_ge0")
                        && script.contains("h_eq0")
                        && script.contains("h_zero")
                ),
                "preordering" => {
                    assert!(
                        script.contains("h_ge0")
                            && script.contains("h_ge1")
                            && script.contains("h_ge2")
                    );
                    assert!(!script.contains("h_ge3"));
                    assert!(
                        script.contains("mul_nonneg")
                            || script.contains("Rmult_le_pos")
                            || script.contains("mult_nonneg_nonneg")
                    );
                }
                "mixed discrete" => {
                    assert!(script.contains("symrs_wz_telescoping"));
                    assert!(script.contains(" + ") && script.contains("79"));
                }
                "discrete" | "continuous" => {
                    assert!(script.contains("symrs_wz_telescoping"));
                    assert!(script.contains("symrs_wz_ratios_commute"));
                    assert!(script.contains("h_den0"));
                }
                "witness" => assert!(script.contains("exists") || script.contains('∃')),
                _ => {}
            }
            assert_eq!(script, export(&certificate).unwrap());
        }
    }
}

#[test]
fn large_sparse_discrete_telescoper_omits_zero_terms() {
    // F(n,k) = 2^k, R = 1: even a shift by 10,000 leaves F unchanged.
    let mut coefficients = vec![RationalFunction::zero(); 10_000];
    coefficients.push(RationalFunction::one());
    let proof = ProofCertificate::WzTelescoping(Box::new(WzTelescopingCertificate {
        kind: WzTelescopingKind::Discrete,
        parameter: symbol("n"),
        index: symbol("k"),
        coefficients,
        parameter_ratio: RationalFunction::one(),
        index_ratio: rational("2", "1"),
        multiplier: RationalFunction::one(),
    }));
    for export in [export_lean4, export_coq, export_isabelle] {
        let script = export(&proof).unwrap();
        assert!(script.contains("symrs_wz_telescoping"));
        assert!(script.contains("symrs_wz_ratios_commute"));
        assert!(!script.contains(" + "));
        assert!(script.len() < 1024 + 10_000 * 32, "{} bytes", script.len());
    }
}

#[test]
fn dense_discrete_telescoper_has_linear_size() {
    // For F(n,k) = (-1)^n 2^k the alternating sum from 0 through 128 is 1.
    let proof = ProofCertificate::WzTelescoping(Box::new(WzTelescopingCertificate {
        kind: WzTelescopingKind::Discrete,
        parameter: symbol("n"),
        index: symbol("k"),
        coefficients: vec![RationalFunction::one(); 129],
        parameter_ratio: rational("-1", "1"),
        index_ratio: rational("2", "1"),
        multiplier: RationalFunction::one(),
    }));
    for export in [export_lean4, export_coq, export_isabelle] {
        let script = export(&proof).unwrap();
        assert!(script.len() < 1024 + 128 * 64, "{} bytes", script.len());
        assert_eq!(script, export(&proof).unwrap());
    }
}

#[test]
fn invalid_and_unsupported_certificates_are_explicit_errors() {
    let invalid = ProofCertificate::Nullstellensatz(NullstellensatzCertificate {
        terms: vec![(poly("x"), poly("1"))],
    });
    let polynomial = poly("x^2-2");
    let roots = symrs::real_roots(&polynomial).unwrap();
    let algebraic = ProofCertificate::RealAlgebraicWitness(RealAlgebraicWitnessCertificate {
        assignments: BTreeMap::from([(symbol("x"), WitnessValue::Algebraic(roots[1].clone()))]),
        constraints: vec![(polynomial, RelationOp::Eq), (poly("x"), RelationOp::Gt)],
    });
    for export in [export_lean4, export_coq, export_isabelle] {
        assert!(matches!(
            export(&invalid),
            Err(ExportError::InvalidCertificate(_))
        ));
        assert!(matches!(
            export(&algebraic),
            Err(ExportError::Unsupported(_))
        ));
    }
}

#[test]
#[ignore = "requires prebuilt Mathlib in SYMRS_MATHLIB_DIR or LEAN_PATH"]
fn lean_examples_kernel_check() {
    crate::certificates::tests::check_mathlib(examples().into_iter().map(|(_, certificate)| {
        let mut source = export_lean4(&certificate).unwrap();
        if matches!(certificate, ProofCertificate::WzTelescoping(_)) {
            source.push_str(
                "#print axioms symrs_wz_telescoping\n#print axioms symrs_wz_ratios_commute\n",
            );
        } else {
            source.push_str("#print axioms symrs_certificate\n");
        }
        source
    }));
}

fn examples() -> Vec<(&'static str, ProofCertificate)> {
    let half = BigRational::new(1.into(), 2.into());
    let n = symbol("n");
    let k = symbol("k");
    vec![
        (
            "nullstellensatz",
            ProofCertificate::Nullstellensatz(NullstellensatzCertificate {
                terms: vec![(poly("x"), poly("1/2")), (poly("2-x"), poly("1/2"))],
            }),
        ),
        (
            "sos",
            ProofCertificate::PositivstellensatzSos(PositivstellensatzSosCertificate {
                target: poly("1/2*x^2 + y*(x+1)^2 - 1/3*(x-y)*y"),
                squares: vec![(half.clone(), poly("x"))],
                inequalities: vec![(
                    poly("y"),
                    vec![(BigRational::from_integer(1.into()), poly("x+1"))],
                )],
                products: vec![],
                equalities: vec![(poly("x-y"), poly("-1/3*y"))],
            }),
        ),
        (
            "zero sos",
            ProofCertificate::PositivstellensatzSos(PositivstellensatzSosCertificate {
                target: Polynomial::zero(),
                squares: vec![],
                inequalities: vec![],
                products: vec![],
                equalities: vec![],
            }),
        ),
        (
            "preordering",
            ProofCertificate::PositivstellensatzSos(PositivstellensatzSosCertificate {
                target: poly("a*b + a*b*c"),
                squares: vec![],
                inequalities: vec![
                    (poly("a"), vec![]),
                    (poly("b"), vec![]),
                    (poly("c"), vec![]),
                ],
                products: vec![
                    (
                        vec![0, 1],
                        vec![(BigRational::from_integer(1.into()), poly("1"))],
                    ),
                    (
                        vec![0, 1, 2],
                        vec![(BigRational::from_integer(1.into()), poly("1"))],
                    ),
                ],
                equalities: vec![],
            }),
        ),
        (
            "discrete",
            ProofCertificate::WzTelescoping(Box::new(WzTelescopingCertificate {
                kind: WzTelescopingKind::Discrete,
                parameter: n.clone(),
                index: k.clone(),
                coefficients: vec![
                    RationalFunction::zero(),
                    RationalFunction::zero(),
                    rational("n", "n+2"),
                ],
                parameter_ratio: rational("n+1", "n"),
                index_ratio: rational("k+1", "k"),
                multiplier: rational("1/2*(k-1)", "1"),
            })),
        ),
        (
            "mixed discrete",
            ProofCertificate::WzTelescoping(Box::new(WzTelescopingCertificate {
                kind: WzTelescopingKind::Discrete,
                parameter: n.clone(),
                index: k.clone(),
                coefficients: vec![
                    rational("3", "1"),
                    RationalFunction::zero(),
                    rational("5", "1"),
                    rational("7", "1"),
                ],
                parameter_ratio: rational("2", "1"),
                index_ratio: rational("2", "1"),
                // 3 + 2² · 5 + 2³ · 7 = 79.
                multiplier: rational("79", "1"),
            })),
        ),
        (
            "continuous",
            ProofCertificate::WzTelescoping(Box::new(WzTelescopingCertificate {
                kind: WzTelescopingKind::Continuous,
                parameter: n,
                index: k,
                coefficients: vec![
                    RationalFunction::zero(),
                    RationalFunction::zero(),
                    rational("1/2*a*n^2", "1"),
                ],
                parameter_ratio: rational("2", "n"),
                index_ratio: rational("1", "k"),
                multiplier: rational("1/2*a*k", "1"),
            })),
        ),
        (
            "witness",
            ProofCertificate::RealAlgebraicWitness(RealAlgebraicWitnessCertificate {
                assignments: BTreeMap::from([
                    (symbol("x"), WitnessValue::Rational(-half)),
                    (
                        symbol("y"),
                        WitnessValue::Rational(BigRational::from_integer(2.into())),
                    ),
                ]),
                constraints: vec![
                    (poly("x*y+1"), RelationOp::Eq),
                    (poly("x^2-y"), RelationOp::Ne),
                    (poly("x"), RelationOp::Lt),
                    (poly("x*y+1"), RelationOp::Le),
                    (poly("y"), RelationOp::Gt),
                    (poly("x+y-x*y"), RelationOp::Ge),
                ],
            }),
        ),
        (
            "empty witness",
            ProofCertificate::RealAlgebraicWitness(RealAlgebraicWitnessCertificate {
                assignments: BTreeMap::new(),
                constraints: vec![],
            }),
        ),
    ]
}

fn symbol(name: &str) -> Symbol {
    poly(name).variables()[0].clone()
}

fn poly(source: &str) -> Polynomial {
    let expression = symrs::parse_expr(source).unwrap_or_else(|error| panic!("{source}: {error}"));
    Polynomial::from_expr(&expression).unwrap_or_else(|error| panic!("{source}: {error}"))
}

fn rational(numerator: &str, denominator: &str) -> RationalFunction {
    RationalFunction::new(poly(numerator), poly(denominator)).unwrap()
}
