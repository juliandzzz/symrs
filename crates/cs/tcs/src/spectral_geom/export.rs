//! Deterministic JSON and standalone Lean 4 scripts for dual certificates.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::Polynomial;
use symrs_verify::certificates::{ProofCertificate, WeightedSquare, export_lean4};
use symrs_verify::smt::RelationOp;

use super::dual::{DualLpCertificate, NonlinearMetricCertificate, NonlinearProofMethod};
use super::ir::{AxiomProfile, LinearSpectralExpr, subset_var_name};
use crate::{Result, TcsError};

/// Serializes a Farkas proof, including the exact target and its active premises.
#[must_use]
pub fn dual_lp_to_json(cert: &DualLpCertificate) -> String {
    let mut out = json_header("dual_lp", cert.site_count, &cert.axiom_profile);
    let multipliers = json_array(cert.multipliers.iter().map(|(row, weight)| {
        format!(
            r#"{{"axiom":{},"label":{},"lhs":{},"rhs":{},"relation":{},"weight":{},"extra":{}}}"#,
            json_string(&row.axiom.tag()),
            json_string(&row.label),
            linear_json(&row.lhs),
            json_rational(&row.rhs),
            json_string(if row.is_equality { "=" } else { "<=" }),
            json_rational(weight),
            cert.extra_constraints().contains(row),
        )
    }));
    let slack = cert
        .slack_weights
        .iter()
        .map(|(mask, weight)| format!(r#""{mask}":{}"#, json_rational(weight)))
        .collect::<Vec<_>>()
        .join(",");
    let _ = write!(
        out,
        r#""target":{},"claimed_upper_bound":{},"tight_lp_bound":{},"multipliers":{multipliers},"slack_weights":{{{slack}}}}}"#,
        linear_json(&cert.target),
        json_rational(&cert.claimed_upper_bound),
        json_rational(&cert.tight_lp_bound)
    );
    out
}

/// Exports a Farkas proof as a Mathlib theorem with only the active hypotheses.
pub fn dual_lp_to_lean4(cert: &DualLpCertificate, theorem_name: &str) -> Result<String> {
    let name = lean_identifier(theorem_name)?;
    cert.verify()?;
    let mut out = "import Mathlib\n\n".to_owned();
    out.push_str(&lean_profile(&cert.axiom_profile));
    if cert
        .multipliers
        .iter()
        .any(|(row, _)| cert.extra_constraints().contains(row))
    {
        out.push_str("-- This claim also uses explicit additional premises.\n");
    }
    let masks = cert
        .target
        .coefficients()
        .keys()
        .copied()
        .chain(
            cert.multipliers
                .iter()
                .flat_map(|(row, _)| row.lhs.coefficients().keys().copied()),
        )
        .chain(
            cert.slack_weights
                .iter()
                .filter(|(_, c)| !c.is_zero())
                .map(|(&m, _)| m),
        )
        .collect::<BTreeSet<_>>();
    let _ = write!(out, "theorem {name}");
    write_variables(&mut out, masks.into_iter().map(subset_var_name));
    let mut hypotheses = Vec::new();
    for (i, (row, _)) in cert.multipliers.iter().enumerate() {
        let h = format!("h_{i}");
        let relation = if row.is_equality { "=" } else { "≤" };
        let _ = write!(
            out,
            "\n    ({h} : {} {relation} {})",
            lean_linear(&row.lhs),
            lean_rational(&row.rhs)
        );
        hypotheses.push(h);
    }
    for (&mask, weight) in &cert.slack_weights {
        if weight.is_zero() {
            continue;
        }
        let h = format!("nonneg_{mask}");
        let _ = write!(out, "\n    ({h} : 0 ≤ {})", subset_var_name(mask));
        hypotheses.push(h);
    }
    let _ = writeln!(
        out,
        " :\n    {} ≤ {} := by\n  linarith only [{}]",
        lean_linear(&cert.target),
        lean_rational(&cert.claimed_upper_bound),
        hypotheses.join(", ")
    );
    Ok(out)
}

/// Serializes the claimed polynomial, premise labels and exact SOS identity when available.
#[must_use]
pub fn nonlinear_metric_to_json(cert: &NonlinearMetricCertificate) -> String {
    let mut out = json_header("nonlinear_metric", cert.site_count, &cert.axiom_profile);
    let used = json_array(cert.used_axioms.iter().map(|(id, label)| {
        format!(
            r#"{{"axiom":{},"label":{}}}"#,
            json_string(&id.tag()),
            json_string(label)
        )
    }));
    let normalization = cert
        .normalize_edge
        .map_or_else(|| "null".to_owned(), |(i, j)| format!("[{i},{j}]"));
    let extras = json_array(
        cert.extra_constraints
            .iter()
            .map(|(label, poly, relation)| {
                format!(
                    r#"{{"label":{},"polynomial":{},"relation":{}}}"#,
                    json_string(label),
                    polynomial_json(poly),
                    json_string(lean_relation(*relation))
                )
            }),
    );
    let method = match &cert.method {
        NonlinearProofMethod::SmtNra(backend) => format!(
            r#"{{"kind":"smt_nra","backend":{}}}"#,
            json_string(&format!("{backend:?}"))
        ),
        NonlinearProofMethod::QuadraticLpSos(weights) => {
            let weights = json_array(weights.iter().map(|(label, value)| {
                format!("[{},{}]", json_string(label), json_rational(value))
            }));
            format!(r#"{{"kind":"quadratic_lp_sos","weights":{weights}}}"#)
        }
        NonlinearProofMethod::PositivstellensatzSos(proof) => sos_json(proof),
    };
    let _ = write!(
        out,
        r#""target_nonnegative":{},"used_axioms":{used},"normalize_edge":{normalization},"extra_constraints":{extras},"method":{method}}}"#,
        polynomial_json(&cert.target_nonnegative)
    );
    out
}

/// Exports an exact SOS proof, or a Lean `nlinarith` script for an SMT-only result.
/// A general UNSAT result need not have a proof that Lean can reconstruct with `nlinarith`.
pub fn nonlinear_metric_to_lean4(
    cert: &NonlinearMetricCertificate,
    theorem_name: &str,
) -> Result<String> {
    let name = lean_identifier(theorem_name)?;
    cert.verify()?;
    match &cert.method {
        NonlinearProofMethod::PositivstellensatzSos(proof) => lean_sos(proof, cert, &name),
        NonlinearProofMethod::QuadraticLpSos(weights) => {
            lean_sos(&cert.quadratic_proof(weights)?, cert, &name)
        }
        NonlinearProofMethod::SmtNra(_) => lean_smt(cert, &name),
    }
}

fn lean_sos(
    proof: &ProofCertificate,
    cert: &NonlinearMetricCertificate,
    name: &str,
) -> Result<String> {
    let source =
        export_lean4(proof).map_err(|_| TcsError::InvalidCertificate("Lean SOS export"))?;
    let declaration = "theorem symrs_certificate";
    if !source.contains(declaration) {
        return Err(TcsError::InvalidCertificate(
            "missing SOS theorem declaration",
        ));
    }
    Ok(source.replacen(
        declaration,
        &format!("{}theorem {name}", lean_profile(&cert.axiom_profile)),
        1,
    ))
}

fn lean_smt(cert: &NonlinearMetricCertificate, name: &str) -> Result<String> {
    let (axioms, extras) = cert.premises()?;
    let premises = axioms
        .iter()
        .map(|(_, _, p, r)| (p, r))
        .chain(extras.iter().map(|(_, p, r)| (p, r)))
        .collect::<Vec<_>>();
    let variables = premises
        .iter()
        .map(|(p, _)| *p)
        .chain([&cert.target_nonnegative])
        .flat_map(|poly| poly.variables().iter().map(|s| s.name()))
        .collect::<BTreeSet<_>>();
    let mut out = format!(
        "import Mathlib\n\n{}theorem {name}",
        lean_profile(&cert.axiom_profile)
    );
    write_variables(&mut out, variables);
    let mut hypotheses = Vec::new();
    for (i, (poly, relation)) in premises.into_iter().enumerate() {
        let h = format!("h_{i}");
        let _ = write!(
            out,
            "\n    ({h} : {} {} 0)",
            lean_polynomial(poly),
            lean_relation(*relation)
        );
        hypotheses.push(h);
    }
    let _ = writeln!(
        out,
        " :\n    0 ≤ {} := by\n  nlinarith only [{}]",
        lean_polynomial(&cert.target_nonnegative),
        hypotheses.join(", ")
    );
    Ok(out)
}

fn json_header(kind: &str, site_count: usize, profile: &AxiomProfile) -> String {
    let tags = json_array(profile.tags().iter().map(|tag| json_string(tag)));
    format!(
        r#"{{"schema_version":1,"kind":"{kind}","site_count":{site_count},"axiom_profile":{{"name":{},"axioms":{tags}}},"#,
        json_string(profile.name())
    )
}

fn linear_json(linear: &LinearSpectralExpr) -> String {
    let terms = json_array(
        linear
            .coefficients()
            .iter()
            .map(|(mask, c)| format!("[{mask},{}]", json_rational(c))),
    );
    format!(
        r#"{{"constant":{},"terms":{terms}}}"#,
        json_rational(linear.constant())
    )
}

fn polynomial_json(polynomial: &Polynomial) -> String {
    let variables = json_array(
        polynomial
            .variables()
            .iter()
            .map(|symbol| json_string(symbol.name())),
    );
    let terms = json_array(polynomial.terms().map(|(exponents, c)| {
        let exponents = json_array(exponents.iter().map(u32::to_string));
        format!("[{exponents},{}]", json_rational(c))
    }));
    format!(r#"{{"variables":{variables},"terms":{terms}}}"#)
}

fn sos_json(proof: &ProofCertificate) -> String {
    let ProofCertificate::PositivstellensatzSos(proof) = proof else {
        return r#"{"kind":"invalid_positivstellensatz_sos"}"#.to_owned();
    };
    let inequalities =
        json_array(proof.inequalities.iter().map(|(poly, squares)| {
            format!("[{},{}]", polynomial_json(poly), squares_json(squares))
        }));
    let equalities = json_array(proof.equalities.iter().map(|(poly, multiplier)| {
        format!(
            "[{},{}]",
            polynomial_json(poly),
            polynomial_json(multiplier)
        )
    }));
    if proof.products.is_empty() {
        format!(
            r#"{{"kind":"positivstellensatz_sos","target":{},"squares":{},"inequalities":{inequalities},"equalities":{equalities}}}"#,
            polynomial_json(&proof.target),
            squares_json(&proof.squares)
        )
    } else {
        let products = json_array(proof.products.iter().map(|(indices, squares)| {
            let idx = json_array(indices.iter().map(usize::to_string));
            format!("[{idx},{}]", squares_json(squares))
        }));
        format!(
            r#"{{"kind":"positivstellensatz_sos","target":{},"squares":{},"inequalities":{inequalities},"products":{products},"equalities":{equalities}}}"#,
            polynomial_json(&proof.target),
            squares_json(&proof.squares)
        )
    }
}

fn squares_json(squares: &[WeightedSquare]) -> String {
    json_array(
        squares
            .iter()
            .map(|(weight, poly)| format!("[{},{}]", json_rational(weight), polynomial_json(poly))),
    )
}

fn json_array(items: impl Iterator<Item = String>) -> String {
    format!("[{}]", items.collect::<Vec<_>>().join(","))
}

fn json_rational(value: &BigRational) -> String {
    json_string(&value.to_string())
}

fn json_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0}'..='\u{1f}' => {
                let _ = write!(out, "\\u{:04x}", u32::from(ch));
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn lean_identifier(name: &str) -> Result<String> {
    let mut chars = name.chars();
    if !chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        || !chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '\'')
        || name == "_"
    {
        return Err(TcsError::InvalidInput(
            "expected a simple Lean theorem name",
        ));
    }
    Ok(name.to_owned())
}

fn lean_profile(profile: &AxiomProfile) -> String {
    let name = profile
        .name()
        .replace("/-", "/ -")
        .replace("-/", "- /")
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>();
    format!(
        "/-- Axiom profile: {name}. Tags: {}. -/\n",
        profile.tags().join(", ")
    )
}

fn write_variables(out: &mut String, names: impl IntoIterator<Item = impl AsRef<str>>) {
    let names = names
        .into_iter()
        .map(|s| s.as_ref().to_owned())
        .collect::<Vec<_>>();
    if !names.is_empty() {
        let _ = write!(out, " ({} : Real)", names.join(" "));
    }
}

fn lean_linear(linear: &LinearSpectralExpr) -> String {
    let terms = linear
        .coefficients()
        .iter()
        .map(|(&mask, c)| format!("{} * {}", lean_rational(c), subset_var_name(mask)));
    std::iter::once(lean_rational(linear.constant()))
        .chain(terms)
        .collect::<Vec<_>>()
        .join(" + ")
}

fn lean_polynomial(polynomial: &Polynomial) -> String {
    let terms = polynomial
        .terms()
        .map(|(powers, c)| {
            let factors = polynomial.variables().iter().zip(powers).filter_map(
                |(symbol, &power)| match power {
                    0 => None,
                    1 => Some(symbol.name().to_owned()),
                    n => Some(format!("{} ^ {n}", symbol.name())),
                },
            );
            std::iter::once(lean_rational(c))
                .chain(factors)
                .collect::<Vec<_>>()
                .join(" * ")
        })
        .collect::<Vec<_>>();
    if terms.is_empty() {
        "(0 : Real)".to_owned()
    } else {
        terms.join(" + ")
    }
}

fn lean_rational(value: &BigRational) -> String {
    if value.denom().is_one() {
        format!("({} : Real)", value.numer())
    } else {
        format!("({} / {} : Real)", value.numer(), value.denom())
    }
}

fn lean_relation(relation: RelationOp) -> &'static str {
    match relation {
        RelationOp::Eq => "=",
        RelationOp::Ne => "≠",
        RelationOp::Lt => "<",
        RelationOp::Le => "≤",
        RelationOp::Gt => ">",
        RelationOp::Ge => "≥",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectral_geom::dual::{
        LinearProofOutcome, MetricProofOutcome, prove_linear_bound_lp, prove_metric_inequality_smt,
    };
    use crate::spectral_geom::{
        SpectralGeomLimits, WeightedHypergraphTensor, pair_mask, subset_symbol,
    };
    use symrs::Expr;
    use symrs_verify::certificates::verify_certificate;
    use symrs_verify::smt::SmtBackend;

    use crate::spectral_geom::dual::build_metric_polynomial_axioms;
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    fn euclidean_proof() -> Box<DualLpCertificate> {
        let target = WeightedHypergraphTensor::triangle().to_linear_expr();
        let profile = AxiomProfile::euclidean_triangle();
        let LinearProofOutcome::Proved(cert) = prove_linear_bound_lp(
            &target,
            BigRational::from_integer(2.into()),
            &profile,
            &[],
            SpectralGeomLimits::default(),
        )
        .unwrap() else {
            panic!("missing Euclidean proof");
        };
        cert
    }

    #[test]
    fn export_euclidean_triangle_farkas_proof() {
        let cert = euclidean_proof();
        let json = dual_lp_to_json(&cert);
        assert!(json.starts_with(r#"{"schema_version":1,"kind":"dual_lp""#));
        assert!(json.contains(r#""tight_lp_bound":"2""#));
        assert!(json.contains("euclid_tri(0,1,2)"));
        assert_eq!(json, dual_lp_to_json(&cert));
        let lean = dual_lp_to_lean4(&cert, "euclidean_triangle_bound").unwrap();
        assert!(lean.starts_with("import Mathlib"));
        assert!(lean.contains("theorem euclidean_triangle_bound"));
        assert!(lean.contains("euclidean_triangle_perimeter"));
        assert!(lean.contains("linarith only"));
        assert!(dual_lp_to_lean4(&cert, "invalid */ name").is_err());
    }

    fn five_cycle_proof() -> NonlinearMetricCertificate {
        let d2 = |i, j| Expr::pow(Expr::symbol(subset_symbol(pair_mask(i, j))), 2).unwrap();
        let sides = (0..5).map(|i| d2(i, (i + 1) % 5)).sum::<Expr>();
        let diagonals = (0..5).map(|i| d2(i, (i + 2) % 5)).sum::<Expr>();
        let target = Polynomial::from_expr(&(Expr::integer(3) * sides - diagonals)).unwrap();
        let MetricProofOutcome::Proved(cert) = prove_metric_inequality_smt(
            5,
            &target,
            &AxiomProfile::cat0_metric(),
            None,
            &[],
            SmtBackend::Nlsat,
            SpectralGeomLimits::default(),
        )
        .unwrap() else {
            panic!("missing CAT(0) pentagon proof");
        };
        cert
    }

    #[test]
    fn five_cycle_cat0_inequality_is_replayed_and_exported() {
        let cert = five_cycle_proof();
        let NonlinearProofMethod::PositivstellensatzSos(proof) = &cert.method else {
            panic!("expected independently replayable SOS proof");
        };
        verify_certificate(proof).unwrap();
        cert.verify().unwrap();
        let json = nonlinear_metric_to_json(&cert);
        assert!(json.starts_with(r#"{"schema_version":1,"kind":"nonlinear_metric""#));
        assert!(json.contains(r#""kind":"positivstellensatz_sos""#));
        let lean = nonlinear_metric_to_lean4(&cert, "cat0_pentagon").unwrap();
        assert!(lean.contains("theorem cat0_pentagon"));
        assert!(lean.contains("cat0_quad"));
        assert!(lean.contains("h_identity"));
    }

    fn ptolemy_smt_proof() -> NonlinearMetricCertificate {
        let profile = AxiomProfile::cat0_metric();
        let axioms = build_metric_polynomial_axioms(4, &profile, Some((0, 1))).unwrap();
        let (_, _, target, _) = axioms
            .into_iter()
            .find(|(_, label, ..)| label == "ptolemy(0,1,2,3)")
            .unwrap();
        let MetricProofOutcome::Proved(cert) = prove_metric_inequality_smt(
            4,
            &target,
            &profile,
            Some((0, 1)),
            &[],
            SmtBackend::Nlsat,
            SpectralGeomLimits::default(),
        )
        .unwrap() else {
            panic!("expected SMT to prove Ptolemy");
        };
        assert!(matches!(
            cert.method,
            NonlinearProofMethod::SmtNra(SmtBackend::Nlsat)
        ));
        cert
    }

    #[test]
    fn smt_ptolemy_trace_has_exact_hypotheses() {
        let cert = ptolemy_smt_proof();
        let script = nonlinear_metric_to_lean4(&cert, "cat0_ptolemy").unwrap();
        assert!(script.contains("theorem cat0_ptolemy"));
        assert!(script.contains("nlinarith only"));
        assert!(script.contains("(-1 : Real) + (1 : Real) * d_0_1 = 0"));
    }

    #[test]
    #[ignore = "requires Lean 4 and built Mathlib in SYMRS_MATHLIB_DIR"]
    fn exported_theorems_kernel_check() {
        let mathlib =
            std::env::var_os("SYMRS_MATHLIB_DIR").expect("provide a built Mathlib checkout");
        for (name, script) in [
            (
                "euclidean_triangle_bound",
                dual_lp_to_lean4(&euclidean_proof(), "euclidean_triangle_bound"),
            ),
            (
                "cat0_pentagon",
                nonlinear_metric_to_lean4(&five_cycle_proof(), "cat0_pentagon"),
            ),
            (
                "cat0_ptolemy",
                nonlinear_metric_to_lean4(&ptolemy_smt_proof(), "cat0_ptolemy"),
            ),
        ] {
            let source = format!("{}#print axioms {name}\n", script.unwrap());
            let mut lean = Command::new("lake")
                .args(["env", "lean", "--stdin"])
                .current_dir(&mathlib)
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
            let result = lean.wait_with_output().unwrap();
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success(),
                "{name}: {stdout}\n{}\n{source}",
                String::from_utf8_lossy(&result.stderr)
            );
            assert!(!stdout.contains("sorryAx"), "{name}: {stdout}");
            if let Some((_, axioms)) = stdout.trim().split_once("depends on axioms: [") {
                for axiom in axioms.strip_suffix(']').unwrap().split(", ") {
                    assert!(
                        matches!(axiom, "propext" | "Classical.choice" | "Quot.sound"),
                        "{name}: {stdout}"
                    );
                }
            }
        }
    }
}
