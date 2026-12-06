use std::collections::BTreeMap;
use std::io::Write as _;
use std::process::{Command, Stdio};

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
#[ignore = "requires Lean 4 and a prebuilt Mathlib checkout in SYMRS_MATHLIB_DIR"]
fn lean_examples_kernel_check() {
    let mathlib =
        std::env::var_os("SYMRS_MATHLIB_DIR").expect("provide prebuilt Mathlib directory");
    for (name, certificate) in examples() {
        let mut source = export_lean4(&certificate).unwrap();
        if matches!(&certificate, ProofCertificate::WzTelescoping(_)) {
            source.push_str(
                "#print axioms symrs_wz_telescoping\n#print axioms symrs_wz_ratios_commute\n",
            );
        } else {
            source.push_str("#print axioms symrs_certificate\n");
        }
        let mut lean = Command::new("lake")
            .args(["env", "lean", "--stdin"])
            .current_dir(&mathlib)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn Lean");
        lean.stdin
            .take()
            .unwrap()
            .write_all(source.as_bytes())
            .unwrap();
        let result = lean.wait_with_output().unwrap();
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            result.status.success(),
            "{name}: {stdout}\n{stderr}\n{source}"
        );
        for axiom_list in stdout
            .lines()
            .filter_map(|line| line.split_once("depends on axioms: ["))
        {
            let axioms = axiom_list.1.strip_suffix(']').unwrap();
            for axiom in axioms.split(", ") {
                assert!(
                    matches!(axiom, "propext" | "Classical.choice" | "Quot.sound"),
                    "{name}: {stdout}"
                );
            }
        }
        assert!(
            stdout.contains("axioms") && !stdout.contains("sorryAx"),
            "{name}: {stdout}"
        );
    }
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
                equalities: vec![(poly("x-y"), poly("-1/3*y"))],
            }),
        ),
        (
            "zero sos",
            ProofCertificate::PositivstellensatzSos(PositivstellensatzSosCertificate {
                target: Polynomial::zero(),
                squares: vec![],
                inequalities: vec![],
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
