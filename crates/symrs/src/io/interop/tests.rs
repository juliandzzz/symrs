//! Public format contracts, including external field names and coordinate conventions.

use std::time::Duration;

use num_bigint::BigInt;
use symrs_core::with_timeout;

use super::*;
use crate::io::json::{Json, JsonCodec, JsonError};

#[test]
fn exact_integer_matrices_roundtrip() {
    let big = (BigInt::from(1) << 8192usize) + 37;
    let rows = vec![vec![big, (-8).into()], vec![2.into(), 7.into()]];
    assert_eq!(parse_fplll(&export_fplll(&rows).unwrap()).unwrap(), rows);
    assert_eq!(
        parse_fplll(" [[+1 2][-3 4]] ").unwrap()[1][0],
        BigInt::from(-3)
    );
    for kind in ["vertices", "cone", "inequalities", "inhom_inequalities"] {
        let pm = export_polymake(kind, &rows).unwrap();
        let nm = export_normaliz(kind, &rows).unwrap();
        let (tag, matrix) = parse_polymake(&pm).unwrap();
        assert_eq!(tag, kind);
        assert_eq!(matrix, rows);
        assert_eq!(parse_normaliz(&nm).unwrap(), (tag, matrix));
    }
}

#[test]
fn normaliz_offsets_and_polymake_properties() {
    let normaliz = "amb_space 2\nvertices 3\n1 0 2\n0 -3 1\n0 0 1\n";
    let (kind, rows) = parse_normaliz(normaliz).unwrap();
    assert_eq!(rows[0], vec![2.into(), 1.into(), 0.into()]);
    assert_eq!(export_normaliz(&kind, &rows).unwrap(), normaliz);
    let text = r#"{"_type":"polytope::Polytope<Rational>","POINTS":[["2",1,0],[1,0,-3],[1,0,0]]}"#;
    assert_eq!(parse_polymake(text).unwrap(), (kind, rows));
    for (name, property, values) in [
        ("cone", "INPUT_RAYS", "3 -1"),
        ("inequalities", "INEQUALITIES", "3 -1"),
        ("inhom_inequalities", "INEQUALITIES", "-1 3"),
    ] {
        let matrix = vec![vec![3.into(), (-1).into()]];
        let pm = export_polymake(name, &matrix).unwrap();
        assert!(pm.contains(property));
        assert!(
            export_normaliz(name, &matrix)
                .unwrap()
                .ends_with(&format!("{values}\n"))
        );
    }
}

#[test]
fn malformed_integer_formats() {
    for text in [
        "[]",
        "[[]]",
        "[[1] [1 2]]",
        "[[1,2]]",
        "[[1_2]]",
        "[[2.5]]",
        "[[1]",
        "[[1]]junk",
    ] {
        assert!(parse_fplll(text).is_err(), "{text}");
    }
    for text in [
        "amb_space 2 vertices 1 1 2 0",
        "amb_space 2 cone 1 1",
        "amb_space 1 cone 1 1 2",
        "amb_space 1 unknown 1 1",
        "amb_space 1 cone 0",
        "amb_space 18446744073709551615 vertices 1",
    ] {
        assert!(parse_normaliz(text).is_err(), "{text}");
    }
    for text in [
        r#"{"_type":"polytope::Polytope<Rational>","POINTS":[[0,1]]}"#,
        r#"{"_type":"polytope::Cone<Rational>","POINTS":[[1,2]]}"#,
        r#"{"_type":"polytope::Cone<Rational>","INPUT_RAYS":[[1],[2,1]]}"#,
        r#"{"_type":"polytope::Cone<Rational>","INPUT_RAYS":[[1.1]]}"#,
        r#"{"_type":"polytope::Cone<Rational>","INPUT_RAYS":[[2]],"ignored":[]}"#,
    ] {
        assert!(parse_polymake(text).is_err(), "{text}");
    }
    assert!(export_polymake("vertices", &[vec![1.into()]]).is_err());
    assert!(export_normaliz("cone", &[vec![0.into()], vec![]]).is_err());
    assert!(export_fplll(&[]).is_err());
}

const HIGHS: &str = r#"{
    "solver":"highs",
    "col_cost":[1,-1],
    "col_bounds":[[0,null],[0,2]],
    "row_bounds":[[2,null],[null,6]],
    "A":{"m":2,"n":2,"colptr":[0,2,3],"rowval":[0,1,1],"nzval":[1,1,2]},
    "Q":null}"#;

const HIGHS_REPORT: &str = r#"{
    "solver":"highs",
    "status":"Optimal",
    "col_value":[2,2],
    "row_value":[2,6],
    "col_dual":[0,-1],
    "row_dual":[1,0],
    "objective_function_value":0}"#;

const CLARABEL: &str = r#"{
    "solver":"clarabel",
    "P":{"m":2,"n":2,"colptr":[0,1,3],"rowval":[0,0,1],"nzval":[2,1,2]},
    "q":[-2,-1],
    "A":{"m":4,"n":2,"colptr":[0,2,3],"rowval":[0,2,3],"nzval":[1,1,1]},
    "b":[1,2,0,0],
    "cones":[{"ZeroConeT":1},{"SecondOrderConeT":3}]}"#;

const CLARABEL_REPORT: &str = r#"{
    "solver":"clarabel",
    "status":"Solved",
    "x":[1,0],
    "z":[0,0,0,0],
    "s":[0,2,-1,0],
    "obj_val":-1}"#;

const IPOPT: &str = r#"{
    "solver":"ipopt",
    "variables":["x","y"],
    "objective":"x^2 + y^2",
    "constraints":["x*y"],
    "x_bounds":[[0,null],[0,null]],
    "g_bounds":[[1,null]],
    "x0":[2,3],
    "jacobian":[[0,0],[0,1]],
    "hessian":[[0,0],[1,0],[1,1]]}"#;

const IPOPT_REPORT: &str = r#"{
    "solver":"ipopt",
    "status":0,
    "x":[1,1],
    "g":[1],
    "mult_g":[-2],
    "mult_x_L":[0,0],
    "mult_x_U":[0,0],
    "obj_val":2}"#;

#[test]
fn solver_reports_and_descriptors_roundtrip() {
    for (problem, solution, primal, objective) in [
        (HIGHS, HIGHS_REPORT, "[2,2]", ":0}"),
        (CLARABEL, CLARABEL_REPORT, "[1,0]", ":-1}"),
        (IPOPT, IPOPT_REPORT, "[1,1]", ":2}"),
    ] {
        let model = SolverProblem::from_json(problem).unwrap();
        let encoded = model.to_json().unwrap();
        assert_eq!(SolverProblem::from_json(&encoded).unwrap(), model);
        assert_eq!(model.descriptor(), &Json::parse(problem).unwrap());
        let result = model.parse_solution(solution).unwrap();
        assert_eq!(
            model.parse_solution(&result.to_json().unwrap()).unwrap(),
            result
        );
        assert_eq!(result.report(), &Json::parse(solution).unwrap());
        assert!(
            model
                .parse_solution(&solution.replace(primal, "[]"))
                .is_err()
        );
        assert!(
            model
                .parse_solution(&solution.replace(objective, ":1e999}"))
                .is_err()
        );
    }
    let qp = HIGHS.replace(
        r#""Q":null"#,
        r#""Q":{"m":2,"n":2,"colptr":[0,2,3],"rowval":[0,1,1],"nzval":[2,1,2]}"#,
    );
    let qp = SolverProblem::from_json(&qp).unwrap();
    assert_eq!(
        SolverProblem::from_json(&qp.to_json().unwrap()).unwrap(),
        qp
    );
    assert!(qp.parse_solution(CLARABEL_REPORT).is_err());
}

#[test]
fn clarabel_cone_sizes_count_packed_rows() {
    let soc = r#"{"SecondOrderConeT":3}"#;
    for cone in [
        r#"{"NonnegativeConeT":3}"#,
        r#"{"PSDTriangleConeT":2}"#,
        r#""ExponentialConeT""#,
        r#"{"PowerConeT":0.7}"#,
    ] {
        let model = SolverProblem::from_json(&CLARABEL.replace(soc, cone)).unwrap();
        assert_eq!(
            SolverProblem::from_json(&model.to_json().unwrap()).unwrap(),
            model
        );
    }
    for cone in [
        r#"{"PowerConeT":1}"#,
        r#"{"PSDTriangleConeT":3}"#,
        r#"{"UnknownConeT":3}"#,
    ] {
        assert!(SolverProblem::from_json(&CLARABEL.replace(soc, cone)).is_err());
    }
}

#[test]
fn reject_invalid_sparsity_bounds_and_dimensions() {
    for text in [
        HIGHS.replace("[0,2,3]", "[0,2,2]"),
        HIGHS.replace("[0,2,3]", "[0,3,2]"),
        HIGHS.replace("[0,1,1]", "[0,0,1]"),
        HIGHS.replace("[0,1,1]", "[0,2,1]"),
        HIGHS.replace("[null,6]", "[7,6]"),
        HIGHS.replace("[1,-1]", "[1,1e999]"),
        CLARABEL.replace("[0,0,1]", "[1,0,1]"),
        CLARABEL.replace(r#"SecondOrderConeT":3"#, r#"SecondOrderConeT":2"#),
        CLARABEL.replace(
            r#"SecondOrderConeT":3"#,
            r#"PSDTriangleConeT":18446744073709551615"#,
        ),
        IPOPT.replace("[1,0]", "[0,1]"),
        IPOPT.replace("[0,1]", "[0,0]"),
        IPOPT.replace("[0,1]", "[1,1]"),
        IPOPT.replace("[2,3]", "[]"),
        IPOPT.replace(r#""y""#, r#""x""#),
        IPOPT.replace("x*y", " "),
    ] {
        assert!(SolverProblem::from_json(&text).is_err(), "{text}");
    }
}

#[test]
fn sparse_csc_storage_scales_with_nonzeros() {
    let n = 16_384usize;
    let matrix = Json::object([
        ("m", n.to_json_value()),
        ("n", n.to_json_value()),
        ("colptr", (0..=n).collect::<Vec<_>>().to_json_value()),
        ("rowval", (0..n).collect::<Vec<_>>().to_json_value()),
        ("nzval", vec![1.0; n].to_json_value()),
    ]);
    let bounds = vec![(Some(0.0), None::<f64>); n];
    let problem = SolverProblem::new(Json::object([
        ("solver", Json::String("highs".into())),
        ("col_cost", vec![1.0; n].to_json_value()),
        ("col_bounds", bounds.to_json_value()),
        ("row_bounds", bounds.to_json_value()),
        ("A", matrix),
        ("Q", Json::Null),
    ]))
    .unwrap();
    let text = problem.to_json().unwrap();
    assert_eq!(SolverProblem::from_json(&text).unwrap(), problem);
    let result = with_timeout(Duration::ZERO, || SolverProblem::from_json(&text));
    assert!(matches!(result, Err(JsonError::Cancelled(_))));
}
