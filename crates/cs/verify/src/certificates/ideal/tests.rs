use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Duration;

use symrs::io::json::{Json, JsonCodec};
use symrs::parse_expr;

use super::{CertificateError, IdealWitness, Order, Polynomial, SparsePolynomial, Symbol};

fn variables() -> [Symbol; 2] {
    [Symbol::new("z"), Symbol::new("a")]
}

fn p(source: &str) -> SparsePolynomial {
    let poly = Polynomial::from_expr(&parse_expr(source).unwrap()).unwrap();
    SparsePolynomial::from_polynomial(&poly, &variables()).unwrap()
}

fn examples() -> [IdealWitness; 5] {
    [
        IdealWitness::Membership {
            generators: vec![p("z"), p("a")],
            target: p("z+a"),
            cofactors: vec![p("1")],
            row: vec![0, 0],
        },
        IdealWitness::Radical {
            generators: vec![p("z^2 + 2*z*a + a^2")],
            target: p("z+a"),
            power: 2,
            cofactors: vec![p("1")],
            row: vec![0],
        },
        IdealWitness::Nullstellensatz {
            generators: vec![p("z^2-1"), p("z")],
            cofactors: vec![p("-1"), p("z")],
            row: vec![0, 1],
        },
        IdealWitness::Equality {
            left: vec![p("z+a^2"), p("a^2")],
            right: vec![p("z"), p("a^2")],
            cofactors: vec![p("1"), p("0"), p("-1")],
            left_in_right: vec![vec![0, 0], vec![1, 0]],
            right_in_left: vec![vec![0, 2], vec![1, 0]],
        },
        IdealWitness::Groebner {
            basis: vec![p("2*z+a^2"), p("a"), p("1")],
            order: Order::Lex,
            cofactors: vec![p("0"), p("1/2*a^2")],
            pairs: vec![vec![0, 1, 0], vec![0, 0, 1], vec![0, 0, 0]],
        },
    ]
}

#[test]
fn exact_roundtrip_and_closed_schema() {
    for witness in examples() {
        let json = witness.to_json_value().stringify().unwrap();
        let mut data = Json::parse(&json).unwrap();
        let decoded = IdealWitness::from_json_value(&data).unwrap();
        assert_eq!(decoded, witness);
        let lean = decoded.to_lean4(&variables()).unwrap();
        assert!(lean.contains("theorem symrs_ideal :"));
        for forbidden in ["sorry", "admit", "native_decide", "axiom"] {
            assert!(!lean.contains(forbidden));
        }
        let Json::Object(fields) = &mut data else {
            unreachable!()
        };
        fields.insert("trusted".into(), Json::Bool(true));
        assert!(IdealWitness::from_json_value(&data).is_err());
    }
}

#[test]
fn malformed_or_unreferenced_table_entries_fail_closed() {
    for row in [vec![], vec![0], vec![0, usize::MAX], vec![0, 0, 0]] {
        let witness = IdealWitness::Membership {
            generators: vec![p("z"), p("a")],
            target: p("z+a"),
            cofactors: vec![p("1")],
            row,
        };
        assert!(witness.verify(&variables()).is_err());
    }
    let [mut member, ..] = examples();
    if let IdealWitness::Membership { cofactors, .. } = &mut member {
        cofactors.push(p("0"));
    }
    assert!(member.verify(&variables()).is_err());
    let bad_order = r#"{"kind":"groebner","basis":[],"order":"local","cofactors":[],"pairs":[]}"#;
    assert!(IdealWitness::from_json_value(&Json::parse(bad_order).unwrap()).is_err());
}

#[test]
fn failed_identities_never_reach_export() {
    let [mut member, mut radical, mut unit, mut equality, mut gb] = examples();
    if let IdealWitness::Membership { target, .. } = &mut member {
        *target = p("a");
    }
    if let IdealWitness::Radical { power, .. } = &mut radical {
        *power = 1;
    }
    if let IdealWitness::Nullstellensatz { row, .. } = &mut unit {
        row.swap(0, 1);
    }
    if let IdealWitness::Equality { right_in_left, .. } = &mut equality {
        right_in_left[0][1] = 0;
    }
    if let IdealWitness::Groebner { pairs, .. } = &mut gb {
        pairs.swap(0, 2);
    }
    for witness in [member, radical, unit, equality, gb] {
        assert!(matches!(
            witness.to_lean4(&variables()),
            Err(CertificateError::IdentityMismatch)
        ));
    }
}

#[test]
fn radical_rejects_vacuous_power_and_checked_exponent_overflow() {
    let mut target = p("z");
    target.0[0].e[0].1 = u32::MAX;
    for power in [0, 2] {
        let proof = IdealWitness::Radical {
            generators: vec![p("1")],
            target: target.clone(),
            power,
            cofactors: vec![p("1")],
            row: vec![0],
        };
        assert!(proof.verify(&variables()).is_err());
    }
    let proof = IdealWitness::Radical {
        generators: vec![target],
        target: p("z"),
        power: u32::MAX,
        cofactors: vec![p("1")],
        row: vec![0],
    };
    proof.verify(&variables()).unwrap();
}

#[test]
fn both_inclusions_and_every_pair_are_mandatory() {
    let [_, _, _, mut equality, mut gb] = examples();
    if let IdealWitness::Equality { right_in_left, .. } = &mut equality {
        right_in_left.pop();
    }
    assert!(equality.verify(&variables()).is_err());
    if let IdealWitness::Groebner { pairs, .. } = &mut gb {
        pairs.pop();
    }
    assert!(gb.verify(&variables()).is_err());
    if let IdealWitness::Groebner { pairs, .. } = &mut gb {
        pairs.extend([vec![0; 3], vec![0; 3]]);
    }
    assert!(gb.verify(&variables()).is_err());
    let zero = IdealWitness::Groebner {
        basis: vec![p("0")],
        order: Order::Lex,
        cofactors: vec![],
        pairs: vec![],
    };
    assert!(zero.verify(&variables()).is_err());
}

#[test]
fn a_true_identity_with_cancelling_leaders_is_not_a_standard_representation() {
    for cofactors in [vec![p("a"), p("-z")], vec![p("z*a"), p("-z^2")]] {
        let gb = IdealWitness::Groebner {
            basis: vec![p("z"), p("a")],
            order: Order::Lex,
            cofactors,
            pairs: vec![vec![0, 1]],
        };
        assert!(matches!(
            gb.verify(&variables()),
            Err(CertificateError::InvalidWitness(_))
        ));
    }
}

#[test]
fn leading_terms_use_declared_slots_and_exact_degree() {
    let mut gb = IdealWitness::Groebner {
        basis: vec![p("2*z+a^2"), p("a")],
        order: Order::Lex,
        cofactors: vec![p("0"), p("1/2*a^2")],
        pairs: vec![vec![0, 1]],
    };
    gb.verify(&variables()).unwrap();
    if let IdealWitness::Groebner { order, .. } = &mut gb {
        *order = Order::Grevlex;
    }
    assert!(gb.verify(&variables()).is_err());
    if let IdealWitness::Groebner { basis, .. } = &mut gb {
        basis[0] = p("2*z^2+a^2");
    }
    gb.verify(&variables()).unwrap();
}

#[test]
fn trivial_s_identity_does_not_certify_a_non_basis() {
    // z+a and z generate a, but both lead with z. S = (z+a) - z is not strict.
    let gb = IdealWitness::Groebner {
        basis: vec![p("z+a"), p("z")],
        order: Order::Lex,
        cofactors: vec![p("1"), p("-1")],
        pairs: vec![vec![0, 1]],
    };
    assert!(matches!(
        gb.verify(&variables()),
        Err(CertificateError::InvalidWitness(_))
    ));
}

#[test]
fn grevlex_distinguishes_reverse_ties_from_graded_lex() {
    let vars = [Symbol::new("z"), Symbol::new("b"), Symbol::new("a")];
    let poly = |s: &str| {
        let value = Polynomial::from_expr(&parse_expr(s).unwrap()).unwrap();
        SparsePolynomial::from_polynomial(&value, &vars).unwrap()
    };
    // b² outranks za only when breaking degree ties from the right.
    let gb = IdealWitness::Groebner {
        basis: vec![poly("z*a+b^2"), poly("z")],
        order: Order::Grevlex,
        cofactors: vec![poly("0"), poly("z*a")],
        pairs: vec![vec![0, 1]],
    };
    gb.verify(&vars).unwrap();
}

#[test]
fn shared_zero_handles_every_pair_of_a_large_monomial_basis() {
    let basis: Vec<_> = (1..=32).map(|d| p(&format!("z^{d}"))).collect();
    let n = basis.len();
    let proof = IdealWitness::Groebner {
        basis,
        order: Order::Lex,
        cofactors: vec![p("0")],
        pairs: vec![vec![0; n]; n * (n - 1) / 2],
    };
    proof.verify(&variables()).unwrap();
}

#[test]
fn cancellation_reaches_the_checker() {
    let [proof, ..] = examples();
    let result = symrs_core::with_timeout(Duration::ZERO, || proof.verify(&variables()));
    assert!(matches!(result, Err(CertificateError::Cancelled(_))));
}

#[test]
#[ignore = "requires lean on PATH (tested with Lean 4.37.1)"]
fn kernel_replays_every_claim_and_rejects_tampered_pair() {
    for witness in examples() {
        let mut source = witness.to_lean4(&variables()).unwrap();
        source.push_str("#print axioms symrs_ideal\n");
        let output = lean(&source);
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{stdout} {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("[propext, Classical.choice, Quot.sound]"),
            "{stdout}"
        );
        if matches!(witness, IdealWitness::Groebner { .. }) {
            let changed = source.replace(".lex basis pool", ".grevlex basis pool");
            let rejected = lean(&changed);
            assert!(!rejected.status.success());
            let negative = changed.replace(
                "= true := by decide +kernel",
                "= false := by decide +kernel",
            );
            assert!(lean(&negative).status.success());
        }
    }
}

fn lean(source: &str) -> std::process::Output {
    let mut lean = Command::new("lean")
        .arg("--stdin")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    lean.stdin
        .take()
        .unwrap()
        .write_all(source.as_bytes())
        .unwrap();
    lean.wait_with_output().unwrap()
}
