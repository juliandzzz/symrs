use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::{parse_expr, real_roots};
use symrs_algebra::{Monomial, RationalFunction as Rat};

use crate::polynomial::PolynomialResource;

use crate::smt::RelationOp;
use crate::sos::{SosOptions, decompose_sos, putinar_certificate};

use super::*;

#[test]
fn nullstellensatz_checks_the_exact_unit_identity() {
    let mut proof = NullstellensatzCertificate {
        terms: vec![(poly("x^2-1"), poly("-1")), (poly("x"), poly("x"))],
    };
    assert_eq!(
        verify_certificate(&ProofCertificate::Nullstellensatz(proof.clone())).unwrap(),
        CertificateAudit::Nullstellensatz { generators: 2 },
    );
    proof.terms[1].1 = poly("-x");
    assert!(matches!(
        verify_certificate(&ProofCertificate::Nullstellensatz(proof)),
        Err(CertificateError::IdentityMismatch),
    ));
}

#[test]
fn unchecked_polynomial_internals_cannot_reach_arithmetic() {
    let forged = Polynomial {
        variables: vec![Symbol::new("x")],
        terms: BTreeMap::from([(Monomial(Box::new([])), BigRational::one())]),
    };
    let proof = ProofCertificate::Nullstellensatz(NullstellensatzCertificate {
        terms: vec![(forged, Polynomial::one())],
    });
    assert!(matches!(
        verify_certificate(&proof),
        Err(CertificateError::InvalidPolynomial)
    ));

    let forged = Polynomial {
        variables: vec![],
        terms: BTreeMap::from([(
            Monomial(Box::new([])),
            BigRational::new_raw(1.into(), 0.into()),
        )]),
    };
    let proof = ProofCertificate::Nullstellensatz(NullstellensatzCertificate {
        terms: vec![(forged, Polynomial::one())],
    });
    assert!(matches!(
        verify_certificate(&proof),
        Err(CertificateError::InvalidRational)
    ));
}

#[test]
fn replays_solver_sos_and_putinar_proofs_without_the_solver() {
    let target = poly("(2/3)*(x^2 + x*y - y^2)^2");
    let certificate = decompose_sos(&target, SosOptions::default())
        .unwrap()
        .unwrap();
    let proof = PositivstellensatzSosCertificate::from_sos(&target, &certificate).unwrap();
    assert_eq!(
        verify_certificate(&ProofCertificate::PositivstellensatzSos(proof)).unwrap(),
        CertificateAudit::PositivstellensatzSos {
            inequalities: 0,
            equalities: 0
        },
    );
    assert!(matches!(
        PositivstellensatzSosCertificate::from_sos(&Polynomial::one(), &certificate),
        Err(CertificateError::IdentityMismatch),
    ));

    let target = poly("1-x^2-y^2+x*y");
    let inequalities = [poly("1-x^2-y^2")];
    let equalities = [poly("y")];
    let certificate = putinar_certificate(
        &target,
        &inequalities,
        &equalities,
        2,
        SosOptions::default(),
    )
    .unwrap()
    .unwrap();
    let proof = PositivstellensatzSosCertificate::from_putinar(
        &target,
        &inequalities,
        &equalities,
        &certificate,
    )
    .unwrap();
    assert_eq!(
        verify_certificate(&ProofCertificate::PositivstellensatzSos(proof)).unwrap(),
        CertificateAudit::PositivstellensatzSos {
            inequalities: 1,
            equalities: 1
        },
    );
    assert!(matches!(
        PositivstellensatzSosCertificate::from_putinar(&target, &inequalities, &[], &certificate),
        Err(CertificateError::ConstraintCount),
    ));
    assert!(matches!(
        PositivstellensatzSosCertificate::from_putinar(
            &target,
            &[poly("x")],
            &equalities,
            &certificate
        ),
        Err(CertificateError::IdentityMismatch),
    ));
}

#[test]
fn square_weights_are_strictly_positive_even_when_the_identity_is_true() {
    for weight in [BigRational::zero(), -BigRational::one()] {
        let proof = ProofCertificate::PositivstellensatzSos(PositivstellensatzSosCertificate {
            target: Polynomial::zero(),
            squares: vec![(weight, Polynomial::zero())],
            inequalities: Vec::new(),
            products: Vec::new(),
            equalities: Vec::new(),
        });
        assert!(matches!(
            verify_certificate(&proof),
            Err(CertificateError::NonPositiveSquareWeight)
        ));
    }
}

#[test]
fn replays_and_validates_preordering_product_certificates() {
    let generators = [poly("a"), poly("b"), poly("c")];
    for (source, expected_indices, degree) in [("a*b", vec![0, 1], 2), ("a*b*c", vec![0, 1, 2], 3)]
    {
        let target = poly(source);
        let cert = putinar_certificate(
            &target,
            &generators,
            &[],
            degree,
            SosOptions::default().with_preordering(true),
        )
        .unwrap()
        .expect("preordering certificate");
        let proof =
            PositivstellensatzSosCertificate::from_putinar(&target, &generators, &[], &cert)
                .unwrap();
        assert_eq!(proof.products.len(), 1);
        assert_eq!(proof.products[0].0, expected_indices);
        assert_eq!(
            verify_certificate(&ProofCertificate::PositivstellensatzSos(proof.clone())).unwrap(),
            CertificateAudit::PositivstellensatzSos {
                inequalities: 3,
                equalities: 0,
            },
        );
        // Tampering with indices must fail independent replay.
        for bad_indices in [vec![], vec![0], vec![1, 0], vec![0, 0], vec![0, 3]] {
            let mut forged = proof.clone();
            forged.products[0].0 = bad_indices;
            assert!(matches!(
                verify_certificate(&ProofCertificate::PositivstellensatzSos(forged)),
                Err(CertificateError::InvalidProductIndex)
            ));
        }
    }
}

#[test]
fn discrete_wz_replays_higher_shifts_in_the_formal_field() {
    // F(n,k) = (n+1)/(n+k); after rescaling, S_n^2 on F is S_k^2.
    let proof = WzTelescopingCertificate {
        kind: WzTelescopingKind::Discrete,
        parameter: Symbol::new("n"),
        index: Symbol::new("k"),
        coefficients: vec![rat("-1"), Rat::zero(), fraction("n+1", "n+3")],
        parameter_ratio: fraction("(n+2)*(n+k)", "(n+1)*(n+k+1)"),
        index_ratio: fraction("n+k", "n+k+1"),
        multiplier: fraction("2*n+2*k+1", "n+k+1"),
    };
    assert_eq!(
        verify_certificate(&ProofCertificate::WzTelescoping(Box::new(proof.clone()))).unwrap(),
        CertificateAudit::WzTelescoping {
            kind: WzTelescopingKind::Discrete,
            order: 2
        },
    );

    let mut wrong = proof.clone();
    wrong.coefficients[2] = Rat::one();
    assert!(matches!(
        verify_certificate(&ProofCertificate::WzTelescoping(Box::new(wrong))),
        Err(CertificateError::IdentityMismatch)
    ));

    let mut invalid = proof.clone();
    invalid.coefficients[0] = rat("k");
    assert!(matches!(
        verify_certificate(&ProofCertificate::WzTelescoping(Box::new(invalid))),
        Err(CertificateError::IndexDependentCoefficient(0))
    ));

    let mut incompatible = proof;
    incompatible.index_ratio = rat("n+1");
    assert!(matches!(
        verify_certificate(&ProofCertificate::WzTelescoping(Box::new(incompatible))),
        Err(CertificateError::IncompatibleRatios)
    ));
}

#[test]
fn differential_wz_replays_the_quotient_and_product_rules() {
    // F = 1/(n+k) has L(F) = D_n^2(F) = D_k(D_k(F)).
    let mut proof = WzTelescopingCertificate {
        kind: WzTelescopingKind::Continuous,
        parameter: Symbol::new("n"),
        index: Symbol::new("k"),
        coefficients: vec![Rat::zero(), Rat::zero(), Rat::one()],
        parameter_ratio: fraction("-1", "n+k"),
        index_ratio: fraction("-1", "n+k"),
        multiplier: fraction("-1", "n+k"),
    };
    assert_eq!(
        verify_certificate(&ProofCertificate::WzTelescoping(Box::new(proof.clone()))).unwrap(),
        CertificateAudit::WzTelescoping {
            kind: WzTelescopingKind::Continuous,
            order: 2
        },
    );
    proof.multiplier = fraction("1", "n+k");
    assert!(matches!(
        verify_certificate(&ProofCertificate::WzTelescoping(Box::new(proof))),
        Err(CertificateError::IdentityMismatch)
    ));
}

#[test]
fn wz_degree_budget_applies_to_the_expanded_denominator() {
    // F = 1+k^65 and R = 1/F make both sides zero, but R′ has denominator degree 130.
    let proof = WzTelescopingCertificate {
        kind: WzTelescopingKind::Continuous,
        parameter: Symbol::new("n"),
        index: Symbol::new("k"),
        coefficients: vec![Rat::zero(), Rat::one()],
        parameter_ratio: Rat::zero(),
        index_ratio: fraction("65*k^64", "1+k^65"),
        multiplier: fraction("1", "1+k^65"),
    };
    let mut work = Work::new(PolynomialLimits::default().with_max_degree(128));
    assert!(matches!(
        proof.check(&mut work),
        Err(CertificateError::Expansion(ExpansionError::Limit(
            PolynomialResource::Degree
        ))),
    ));
    let audit = verify_certificate(&ProofCertificate::WzTelescoping(Box::new(proof))).unwrap();
    assert_eq!(
        audit,
        CertificateAudit::WzTelescoping {
            kind: WzTelescopingKind::Continuous,
            order: 1
        }
    );
}

#[test]
fn algebraic_witness_checks_the_selected_root_and_all_constraints() {
    let defining = poly("x^2-2");
    let roots = real_roots(&defining).unwrap();
    let x = Symbol::new("x");
    let y = Symbol::new("y");
    let mut proof = RealAlgebraicWitnessCertificate {
        assignments: BTreeMap::from([
            (x.clone(), WitnessValue::Algebraic(roots[1].clone())),
            (
                y.clone(),
                WitnessValue::Rational(BigRational::new(1.into(), 3.into())),
            ),
        ]),
        constraints: vec![
            (defining, RelationOp::Eq),
            (poly("3*y-1"), RelationOp::Eq),
            (poly("x-y-1"), RelationOp::Gt),
            (poly("x*y"), RelationOp::Ne),
        ],
    };
    assert_eq!(
        verify_certificate(&ProofCertificate::RealAlgebraicWitness(proof.clone())).unwrap(),
        CertificateAudit::RealAlgebraicWitness {
            assignments: 2,
            constraints: 4
        },
    );

    proof
        .assignments
        .insert(x, WitnessValue::Algebraic(roots[0].clone()));
    assert!(matches!(
        verify_certificate(&ProofCertificate::RealAlgebraicWitness(proof.clone())),
        Err(CertificateError::UnsatisfiedWitness)
    ));
    proof.assignments.remove(&y);
    assert!(
        matches!(verify_certificate(&ProofCertificate::RealAlgebraicWitness(proof)), Err(CertificateError::MissingWitnessVariable(missing)) if missing == y)
    );
}

fn poly(source: &str) -> Polynomial {
    Polynomial::from_expr(&parse_expr(source).unwrap()).unwrap()
}

fn rat(source: &str) -> Rat {
    Rat::from_polynomial(poly(source))
}

fn fraction(numerator: &str, denominator: &str) -> Rat {
    Rat::new(poly(numerator), poly(denominator)).unwrap()
}

/// Load Mathlib once per suite while keeping each module’s declarations isolated.
pub(super) fn check_mathlib(modules: impl IntoIterator<Item = String>) {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut source = String::from("import Mathlib\n");
    for (i, module) in modules.into_iter().enumerate() {
        let body = module
            .strip_prefix("import Mathlib\n")
            .expect("Mathlib header");
        source.push_str(&format!("namespace Example{i}\n{body}\nend Example{i}\n"));
    }
    let mut cmd = if let Some(mathlib) = std::env::var_os("SYMRS_MATHLIB_DIR") {
        let mut cmd = Command::new("lake");
        cmd.args(["env", "lean"]).current_dir(mathlib);
        cmd
    } else {
        Command::new("lean")
    };
    let mut child = cmd
        .arg("--stdin")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn Lean");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(source.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{stdout} {}\n{source}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected = source.matches("#print axioms ").count();
    let mut checked = 0;
    for line in stdout.lines() {
        if let Some((_, tail)) = line.split_once("depends on axioms: [") {
            checked += 1;
            for axiom in tail.strip_suffix(']').unwrap().split(", ") {
                assert!(
                    matches!(axiom, "propext" | "Classical.choice" | "Quot.sound"),
                    "{stdout}"
                );
            }
        } else if line.contains("does not depend on any axioms") {
            checked += 1;
        }
    }
    assert!(expected > 0 && checked == expected, "{stdout}");
}
