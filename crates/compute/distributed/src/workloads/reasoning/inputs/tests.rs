use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::{Monomial, Polynomial};
use symrs_core::Symbol;

use super::*;
use crate::DistError;
use crate::wire::encode_frame;

#[test]
fn formula_round_trips_preserve_variants_and_exact_values() {
    use SmtFormula as S;
    let coefficient = BigRational::new(-(BigInt::from(1) << 150usize), 9.into());
    let polynomial = Polynomial {
        variables: vec![Symbol::new("unused"), Symbol::new("x_λ")],
        terms: [(Monomial(Box::new([0, 3])), coefficient)]
            .into_iter()
            .collect(),
    };
    let atoms = [
        RelationOp::Eq,
        RelationOp::Ne,
        RelationOp::Lt,
        RelationOp::Le,
        RelationOp::Gt,
        RelationOp::Ge,
    ]
    .map(|relation| S::Atom(polynomial.clone(), relation));
    let smt = S::Implies(
        Box::new(S::And(Vec::from(atoms))),
        Box::new(S::Iff(
            Box::new(S::Prop("guard λ".into())),
            Box::new(S::Not(Box::new(S::Or(vec![S::False, S::True])))),
        )),
    );
    assert_eq!(decode_smt(&encode_smt(&smt).unwrap()).unwrap(), smt);

    use PresburgerFormula as P;
    let huge: BigInt = BigInt::from(1) << 170usize;
    let affine = LinearTerm::new(huge.clone(), [("β", -&huge), ("ξ", BigInt::from(3))]);
    let other = LinearTerm::new(-huge, [("β", 7)]);
    let sentence = P::forall(
        "β",
        P::exists(
            "ξ",
            P::Implies(
                Box::new(P::And(vec![
                    P::lt(&affine, &other),
                    P::le(&other, &affine),
                    P::False,
                ])),
                Box::new(P::Or(vec![
                    P::eq(&other, &affine),
                    P::True,
                    P::Not(Box::new(P::divides(-17, affine))),
                ])),
            ),
        ),
    );
    assert_eq!(
        decode_presburger(&encode_presburger(&sentence).unwrap()).unwrap(),
        sentence
    );
}

#[test]
fn sequents_and_graphs_round_trip_without_canonicalizing_away_information() {
    use ModalFormula as M;
    let sequent = Sequent {
        antecedent: vec![M::Diamond(Box::new(M::And(
            Box::new(M::atom("π")),
            Box::new(M::Top),
        )))],
        succedent: vec![M::Imp(
            Box::new(M::Box(Box::new(M::Bot))),
            Box::new(M::Iff(
                Box::new(M::Not(Box::new(M::atom("q")))),
                Box::new(M::Or(Box::new(M::Bot), Box::new(M::Top))),
            )),
        )],
    };
    for logic in [
        SequentLogic::Classical,
        SequentLogic::Intuitionistic,
        SequentLogic::K,
        SequentLogic::T,
        SequentLogic::S4,
        SequentLogic::S5,
    ] {
        let value = (sequent.clone(), logic);
        assert_eq!(
            decode_sequent(&encode_sequent(&value).unwrap()).unwrap(),
            value
        );
    }

    let graph = WeightedGraph::new(
        4,
        vec![
            (1, 0, BigRational::new((-5).into(), 13.into())),
            (0, 1, BigRational::from_integer(0.into())),
            (
                2,
                2,
                BigRational::new(1.into(), (BigInt::from(1) << 100usize) + 1),
            ),
        ],
    )
    .unwrap();
    assert_eq!(decode_graph(&encode_graph(&graph).unwrap()).unwrap(), graph);
}

#[test]
fn valid_frames_with_invalid_syntax_are_rejected() {
    for (body, error) in [
        (vec![250], WireError::InvalidValue("SMT formula variant")),
        (vec![0, 1], WireError::Trailing),
        (vec![4, 0, 0, 0, 255], WireError::ValueItems),
        (vec![4, 2, 0, 0, 0, 1], WireError::Truncated),
    ] {
        let frame = encode_frame(SMT_FORMULA_KIND, &body).unwrap();
        assert!(matches!(decode_smt(&frame), Err(DistError::Wire(actual)) if actual == error));
    }

    let too_deep = (0..=MAX_SYNTAX_DEPTH).fold(SmtFormula::True, |inner, _| {
        SmtFormula::Not(Box::new(inner))
    });
    assert!(matches!(
        encode_smt(&too_deep),
        Err(DistError::Wire(WireError::ValueDepth))
    ));
    let mut body = vec![6; MAX_SYNTAX_DEPTH + 1];
    body.push(0);
    let frame = encode_frame(SMT_FORMULA_KIND, &body).unwrap();
    assert!(matches!(
        decode_smt(&frame),
        Err(DistError::Wire(WireError::ValueDepth))
    ));
}
