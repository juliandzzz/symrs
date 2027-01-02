use num_rational::BigRational as Q;
use num_traits::{One, Zero};
use symrs::math::real_geometry::formula::{PolyConstraint, RelationOp};
use symrs::{Polynomial, parse_expr};
use symrs_algebra::{
    RationalFunction as Rat,
    ball::{self, BallEvalLimits, RealBall},
    high_precision::BinaryPrecision,
};

use super::super::{WzTelescopingKind, ideal::Order};
use super::*;

fn poly(text: &str) -> Polynomial {
    Polynomial::from_expr(&parse_expr(text).unwrap()).unwrap()
}
fn vars() -> Vec<Symbol> {
    vec![Symbol::new("x"), Symbol::new("y")]
}
fn p(text: &str) -> SparsePolynomial {
    SparsePolynomial::from_polynomial(&poly(text), &vars()).unwrap()
}
fn q(n: i64) -> Q {
    Q::from_integer(n.into())
}
fn claim(kind: WitnessKind) -> ProofWitness {
    ProofWitness {
        variables: vars(),
        claim: kind,
    }
}

fn gram() -> GramWitness {
    GramWitness {
        target: p("1/2*(x-y)^2"),
        basis: vec![vec![1, 0], vec![0, 1]],
        matrix: [[1, -1], [-1, 1]]
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|n| Rational(Q::new(n.into(), 2.into())))
                    .collect()
            })
            .collect(),
    }
}

fn enclosure() -> BallWitness {
    let prec = BinaryPrecision::new(80).unwrap();
    let polynomial = poly("1/3*x^2 - 2*x*y + y^3");
    let inputs = [
        RealBall::from_bounds(q(-2), q(3), prec).unwrap(),
        RealBall::from_bounds(q(1), q(2), prec).unwrap(),
    ];
    let bindings = vars().into_iter().zip(inputs.iter().cloned()).collect();
    let output =
        ball::evaluate_polynomial(&polynomial, prec, &bindings, BallEvalLimits::unbounded())
            .unwrap();
    BallWitness::from_balls(&polynomial, &vars(), &inputs, &output).unwrap()
}

fn cover() -> CellCover {
    let atoms = [
        PolyConstraint::new(poly("x^2+y^2-1"), RelationOp::Eq),
        PolyConstraint::new(poly("x-2"), RelationOp::Ge),
    ];
    CellCover::prove(&vars(), &atoms).unwrap().unwrap()
}

fn ore(kind: WzTelescopingKind) -> WitnessKind {
    // Shift: F = 2^y, S_x F = Δ_y F. Continuous: F = exp(x+y).
    let index_ratio = if kind == WzTelescopingKind::Discrete {
        Rat::from_rational(q(2))
    } else {
        Rat::one()
    };
    WitnessKind::Telescoping(Box::new(WzTelescopingCertificate {
        kind,
        parameter: Symbol::new("x"),
        index: Symbol::new("y"),
        coefficients: vec![Rat::zero(), Rat::one()],
        parameter_ratio: Rat::one(),
        index_ratio,
        multiplier: Rat::one(),
    }))
}

fn examples() -> Vec<WitnessKind> {
    vec![
        WitnessKind::Ideal(IdealWitness::Groebner {
            basis: vec![p("x"), p("y")],
            order: Order::Grevlex,
            cofactors: vec![p("0")],
            pairs: vec![vec![0, 0]],
        }),
        WitnessKind::Ball(enclosure()),
        WitnessKind::Gram(gram()),
        WitnessKind::CellCover(cover()),
        WitnessKind::Sos(PositivstellensatzSosCertificate {
            target: poly("1+x*y^2+x*y+(x-1)*y"),
            squares: vec![(Q::one(), poly("1"))],
            inequalities: vec![
                (poly("x"), vec![(Q::one(), poly("y"))]),
                (poly("y"), vec![]),
            ],
            products: vec![(vec![0, 1], vec![(Q::one(), poly("1"))])],
            equalities: vec![(poly("x-1"), poly("y"))],
        }),
        ore(WzTelescopingKind::Continuous),
        ore(WzTelescopingKind::Discrete),
    ]
}

#[test]
fn version_one_closed_roundtrip_for_every_claim() {
    for kind in examples() {
        let proof = claim(kind);
        let json = proof.to_json().unwrap();
        let rest = ProofWitness::from_json(&json).unwrap();
        rest.verify().unwrap();
        assert_eq!(json, rest.to_json().unwrap());
        let lean = rest.to_lean4().unwrap();
        assert_eq!(lean, proof.to_lean4().unwrap());
        assert!(lean.starts_with("import ") && lean.contains("theorem symrs_"));
        for forbidden in ["sorry", "admit", "axiom", "native_decide"] {
            assert!(!lean.contains(forbidden));
        }
        for bad in [
            json.replace("\"version\":1", "\"version\":2"),
            json.replace("\"variables\":", "\"trust\":true,\"variables\":"),
            json.replace("\"x\",\"y\"", "\"x\",\"x\""),
        ] {
            assert!(ProofWitness::from_json(&bad).is_err(), "{bad}");
        }
    }
}

#[test]
fn invalid_conclusions_and_ill_formed_exponents_are_not_interchangeable() {
    let proof = claim(WitnessKind::Ball(BallWitness {
        polynomial: p("x"),
        inputs: vec![(q(-1), q(1)), (q(0), q(0))],
        bounds: (q(-1), q(1)),
    }));
    let json = proof.to_json().unwrap();
    for (from, to) in [
        ("[[0,1]]", "[[2,1]]"),
        ("[[0,1]]", "[[0,1],[0,2]]"),
        ("[[0,1]]", "[[0,0]]"),
        ("\"c\":[1,1]", "\"c\":[2,2]"),
        ("\"c\":[1,1]", "\"c\":[2,1]"),
        ("\"bounds\":[[-1,1]", "\"bounds\":[[0,1]"),
    ] {
        assert!(json.contains(from));
        assert!(
            ProofWitness::from_json(&json.replace(from, to)).is_err(),
            "{to}"
        );
    }
    let mut proof = enclosure();
    proof.bounds = (Q::zero(), Q::zero());
    assert!(claim(WitnessKind::Ball(proof)).to_json().is_err());
    let mut fake = ore(WzTelescopingKind::Discrete);
    if let WitnessKind::Telescoping(w) = &mut fake {
        w.multiplier = Rat::zero();
    }
    assert!(claim(fake).verify().is_err());
}

#[test]
fn psd_is_separate_from_reconstruction() {
    let mut g = gram();
    g.target = p("x^2");
    assert!(claim(WitnessKind::Gram(g)).verify().is_err());
    for (a, b) in [(-1, 0), (1, 1), (1, -1)] {
        let mut g = gram();
        g.target = p(&format!("{}*x*y", a + b));
        g.matrix = vec![
            vec![Rational(q(0)), Rational(q(a))],
            vec![Rational(q(b)), Rational(q(0))],
        ];
        assert!(claim(WitnessKind::Gram(g)).verify().is_err());
    }
}

#[test]
fn powered_sparse_roundtrip_and_untrusted_names() {
    let vars = vec![Symbol::new("λ\n\" end"), Symbol::new("🐙")];
    let witness = ProofWitness {
        variables: vars,
        claim: WitnessKind::Ball(BallWitness {
            polynomial: SparsePolynomial(vec![super::super::SparseTerm {
                c: Rational(q(1)),
                e: vec![(0, 1_000_000)],
            }]),
            inputs: vec![(q(-1), q(1)); 2],
            bounds: (q(0), q(1)),
        }),
    };
    let decoded = ProofWitness::from_json(&witness.to_json().unwrap()).unwrap();
    let lean = decoded.to_lean4().unwrap();
    assert!(!lean.contains("🐙") && !lean.contains("λ"));
    assert!(lean.len() < 20000);
}

#[test]
#[ignore = "requires prebuilt Mathlib in SYMRS_MATHLIB_DIR or LEAN_PATH"]
fn check_mathlib_witnesses() {
    crate::certificates::tests::check_mathlib(examples().into_iter().filter_map(|p| {
        let checks = match &p {
            WitnessKind::Ideal(_) => return None, // Tested separately using only Lean Std.
            WitnessKind::CellCover(_) => "#print axioms symrs_cover",
            WitnessKind::Ball(_) => "#print axioms symrs_enclosure",
            WitnessKind::Telescoping(_) => {
                "#print axioms symrs_wz_telescoping\n#print axioms symrs_wz_ratios_commute"
            }
            _ => "#print axioms symrs_certificate",
        };
        Some(format!("{}\n{checks}\n", claim(p).to_lean4().unwrap()))
    }));
}
