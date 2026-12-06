//! Exact JSON codec tests for built-in and composite physics models.

use num_rational::BigRational;
use symrs_hep::{
    ColorRepresentation, Expr, InteractionVertex, Model, ModelError, Particle, Spin, Statistics,
};

fn assert_exact_roundtrip(model: Model) {
    let text = model.to_json();
    assert!(
        text.ends_with('\n'),
        "serialization must end with a newline"
    );
    assert_eq!(text, model.to_json(), "serialization must be deterministic");
    let decoded =
        Model::from_json(&text).unwrap_or_else(|error| panic!("{}: {error}\n{text}", model.name()));
    assert_eq!(decoded, model, "{} changed across roundtrip", model.name());
    assert_eq!(
        decoded.to_json(),
        text,
        "{} re-serialization differs",
        model.name()
    );
    assert_eq!(decoded.particles(), model.particles());
    assert_eq!(decoded.vertices(), model.vertices());
}

#[test]
fn built_in_models_roundtrip() {
    for model in [
        Model::phi3(),
        Model::phi_3_4(),
        Model::qed(),
        Model::qcd(),
        Model::standard_model(),
    ] {
        assert_exact_roundtrip(model);
    }
}

#[test]
fn composite_symbolic_expressions_roundtrip() {
    let momentum = Expr::symbol("k");
    let mass = Expr::symbol("m");
    let scalar = Particle {
        name: "φ".to_owned(),
        anti_name: "φ".to_owned(),
        pdg: 900,
        spin: Spin::Scalar,
        statistics: Statistics::Boson,
        color: ColorRepresentation::Singlet,
        mass: Expr::add([
            Expr::mul([Expr::rational(2, 3).expect("valid rational"), mass.clone()]),
            Expr::pow(mass.clone(), 2).expect("valid power"),
        ]),
        propagator_numerator: Expr::pow_rational(
            Expr::symbol("g"),
            BigRational::new(3.into(), 2.into()),
        )
        .expect("valid rational power"),
        propagator_denominator: Expr::add([
            Expr::apply("dot", [momentum.clone(), momentum.clone()]),
            Expr::mul([
                Expr::integer(-1),
                Expr::pow(mass.clone(), 2).expect("valid power"),
            ]),
        ]),
    };
    let ghost = Particle {
        name: "c".to_owned(),
        anti_name: "c~".to_owned(),
        pdg: 901,
        spin: Spin::Scalar,
        statistics: Statistics::Fermion,
        color: ColorRepresentation::Adjoint,
        mass: Expr::integer(0),
        propagator_numerator: Expr::integer(1),
        propagator_denominator: Expr::apply("dot", [momentum.clone(), momentum.clone()]),
    };
    let ghost_anti = Particle {
        name: "c~".to_owned(),
        anti_name: "c".to_owned(),
        pdg: -901,
        ..ghost.clone()
    };
    let vertex = InteractionVertex {
        particles: vec!["φ".to_owned(), "c".to_owned(), "c~".to_owned()],
        coupling: Expr::mul([
            Expr::symbol("g"),
            Expr::pow(Expr::symbol("m"), -1).expect("nonzero guard"),
        ]),
        lorentz_factor: Expr::mul([
            Expr::apply("slash", [momentum.clone()]),
            Expr::arctanh(Expr::symbol("r")),
        ]),
        color_factor: Expr::log_abs(Expr::symbol("q")),
    };
    let model = Model::new(
        "Composite φ model",
        vec![scalar, ghost, ghost_anti],
        vec![vertex],
    )
    .expect("composite model is valid");
    assert_exact_roundtrip(model);
}

#[test]
fn malformed_documents_are_rejected_at_the_public_boundary() {
    for source in [
        "",
        "{\"name\":\"x\",\"particles\":[],\"vertices\":[],}",
        "{\"name\":\"x\",\"particles\":[],\"vertices\":[],\"extra\":1}",
    ] {
        match Model::from_json(source) {
            Err(ModelError::Json(message)) => {
                assert!(
                    message.starts_with("$") || message.starts_with("syntax error"),
                    "{message}"
                );
            }
            other => panic!("expected JSON error, got {other:?}"),
        }
    }
}
