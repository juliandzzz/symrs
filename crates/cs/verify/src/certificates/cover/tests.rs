use symrs::io::json::{Json, JsonCodec};
use symrs::math::real_geometry::formula::RelationOp::*;
use symrs::parse_expr;

use super::*;

fn atom(p: &str, op: RelationOp) -> PolyConstraint {
    PolyConstraint::new(Polynomial::from_expr(&parse_expr(p).unwrap()).unwrap(), op)
}

fn replay(variables: &[Symbol], atoms: &[PolyConstraint]) -> CellCover {
    let proof = CellCover::prove(variables, atoms)
        .unwrap()
        .expect("expected refutation");
    let text = proof.to_json_value().stringify().unwrap();
    let wire = Json::parse(&text).unwrap();
    let decoded = CellCover::from_json_value(&wire).unwrap();
    assert_eq!(decoded, proof);
    assert_eq!(decoded.constraints(variables).unwrap(), atoms);
    decoded.verify(variables).unwrap();
    decoded
}

#[test]
fn algebraic_sections_with_conjugate_roots_and_repeated_factors() {
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let atoms = [
        atom("x^2-2", Eq),
        atom("x", Gt),
        atom("y-x", Eq),
        atom("(y^2-2)^2", Ne),
    ];
    let mut proof = replay(&variables, &atoms);
    assert!(CellCover::prove(&variables, &atoms[..3]).unwrap().is_none());
    let Step::Cover { cells, .. } = proof.steps.last_mut().unwrap() else {
        panic!()
    };
    let root = cells
        .iter_mut()
        .find_map(|branch| match &mut branch.sample {
            Sample::Root { root, .. } => Some(root),
            Sample::Rational(_) => None,
        })
        .unwrap();
    *root = usize::MAX;
    assert!(proof.verify(&variables).is_err());
}

#[test]
fn cross_premise_resultant_is_required_even_for_linear_fibers() {
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let atoms = [atom("x", Le), atom("y", Gt), atom("y-x", Le)];
    let mut proof = replay(&variables, &atoms);
    let projection = proof
        .steps
        .iter_mut()
        .find_map(|step| match step {
            Step::Cover { projection, .. } if !projection.is_empty() => Some(projection),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        projection,
        &[SparsePolynomial::from_polynomial(atoms[0].polynomial(), &variables).unwrap()]
    );
    projection.clear();
    assert!(matches!(
        proof.verify(&variables),
        Err(InvalidWitness("incorrect covering projection"))
    ));
}

#[test]
fn nullified_polynomial_and_degree_drop_pin_lower_coefficients() {
    let variables = [Symbol::new("z"), Symbol::new("x"), Symbol::new("y")];
    for last in [atom("x*y^3+z*y", Ne), atom("x*y^3+z*y+1", Eq)] {
        replay(&variables, &[atom("z", Eq), atom("x", Eq), last]);
    }
}

#[test]
fn both_infinite_sectors_and_their_touching_section_are_essential() {
    let variables = [Symbol::new("x")];
    let proof = replay(&variables, &[atom("x", Eq), atom("x", Ne)]);
    for missing in [-1, 0, 1] {
        let mut bad = proof.clone();
        let Step::Cover { cells, .. } = bad.steps.last_mut().unwrap() else {
            panic!()
        };
        let other = cells.iter().find(|c| c.signs != [missing]).unwrap().clone();
        let cell = cells.iter_mut().find(|c| c.signs == [missing]).unwrap();
        cell.sample = other.sample;
        cell.signs = other.signs;
        let premise = cell.premise;
        bad.steps[premise] = bad.steps[other.premise].clone();
        assert!(matches!(
            bad.verify(&variables),
            Err(InvalidWitness("uncovered real section or sector"))
        ));
    }
}

#[test]
fn rejects_false_signs_bad_references_wrong_claim_and_unknown_fields() {
    let variables = [Symbol::new("x")];
    let proof = replay(&variables, &[atom("x^2+1", Lt)]);
    for (premise, sign) in [(0, -1), (0, 2), (1, 1), (usize::MAX, 1)] {
        let mut bad = proof.clone();
        let Step::Cover { cells, .. } = bad.steps.last_mut().unwrap() else {
            panic!()
        };
        cells[0].premise = premise;
        cells[0].signs = vec![sign];
        assert!(bad.verify(&variables).is_err());
    }
    let text = proof.to_json_value().stringify().unwrap();
    let forged = text.replace("\"lt\"", "\"gt\"");
    let bad = CellCover::from_json_value(&Json::parse(&forged).unwrap()).unwrap();
    assert!(bad.verify(&variables).is_err());
    let extra = text.replace("\"atom\":0", "\"atom\":0,\"trusted\":true");
    assert!(CellCover::from_json_value(&Json::parse(&extra).unwrap()).is_err());
}

#[test]
fn constants_missing_variables_and_deep_iterative_lifting() {
    let x = Symbol::new("x");
    let atoms = [atom("x^2+1", Eq)];
    assert!(CellCover::prove(&[], &atoms).is_err());
    assert!(CellCover::prove(&[x.clone(), x.clone()], &atoms).is_err());
    assert!(CellCover::prove(&[], &[]).unwrap().is_none());
    replay(&[], &[atom("0", Ne)]);
    let mut variables: Vec<_> = (0..256).map(|i| Symbol::new(format!("t{i}"))).collect();
    variables.push(x);
    replay(&variables, &atoms);
}

#[test]
fn accepts_external_overlapping_sectors_without_following_search_order() {
    // x < 0 and x > 1. The two open sectors (-∞, 1) and (0, ∞)
    // overlap; no endpoint sections need to be supplied separately.
    let wire = r#"{
      "constraints": [
        [[{"c":[1,1],"e":[[0,1]]}],"lt"],
        [[{"c":[-1,1],"e":[]},{"c":[1,1],"e":[[0,1]]}],"gt"]
      ],
      "steps": [
        {"rule":"conflict","atom":1},
        {"rule":"conflict","atom":0},
        {"rule":"cover","projection":[],"cells":[
          {"premise":1,"sample":{"rational":[5,2]},"signs":[1]},
          {"premise":0,"sample":{"rational":[-3,4]},"signs":[-1]}
        ]}
      ]
    }"#;
    let variables = [Symbol::new("x")];
    let parse = |text| CellCover::from_json_value(&Json::parse(text).unwrap()).unwrap();
    parse(wire).verify(&variables).unwrap();
    // Moving the second boundary to -1 leaves a gap, although both
    // conflicts still hold at the supplied samples after moving the latter.
    let gap = wire.replace("[-1,1]", "[1,1]").replace("[-3,4]", "[-5,4]");
    assert!(matches!(
        parse(&gap).verify(&variables),
        Err(InvalidWitness("uncovered real section or sector"))
    ));
}
