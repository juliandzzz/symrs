mod corpus;

use std::collections::BTreeSet;

use symrs_core::Symbol;
use symrs_integrate::{
    IntegrateOptions, IntegrateOutcome, VerificationMode, integrate, integrate_batch,
};

#[test]
fn textbook_and_rubi_corpora_have_distinct_integrands() {
    let mut cases = corpus::cases();
    assert_eq!(cases.len(), 477, "legacy textbook corpus changed");
    cases.extend(corpus::rubi_cases());
    assert!(
        cases.len() >= 800,
        "only {} certified corpus entries",
        cases.len()
    );
    let mut names = BTreeSet::new();
    let mut expressions = Vec::with_capacity(cases.len());
    for (name, expression) in &cases {
        assert!(names.insert(name), "duplicate case name: {name}");
        assert!(
            !expressions.contains(&expression),
            "duplicate integrand in {name}: {expression}"
        );
        expressions.push(expression);
    }
}

#[test]
fn textbook_integrals_are_solved_and_verified() {
    let x = Symbol::new("x");
    let options = IntegrateOptions::default()
        .with_verification(VerificationMode::Both)
        .with_trace(true);
    let cases = corpus::cases();
    let mut symbolic = 0;
    let mut rule_ids = BTreeSet::new();
    let mut failures = Vec::new();
    for (name, integrand) in &cases {
        let Ok(result) = integrate(integrand, &x, &options) else {
            failures.push(format!("{name}: error integrating {integrand}"));
            continue;
        };
        let IntegrateOutcome::Solved(primitive) = result.outcome() else {
            let rules: Vec<_> = result
                .trace()
                .into_iter()
                .flat_map(|trace| trace.steps())
                .map(|step| step.rule_id())
                .collect();
            failures.push(format!(
                "{name}: {integrand} not solved, {:?}, {rules:?}",
                result.stop()
            ));
            continue;
        };
        rule_ids.extend(
            result
                .trace()
                .expect("trace requested")
                .steps()
                .map(|step| step.rule_id()),
        );
        let report = result.verification().expect("verification requested");
        if report.symbolic_certified() == Some(true) {
            symbolic += 1;
        }
        if !report.is_verified() {
            failures.push(format!(
                "{name}: derivative of {primitive} did not verify for {integrand}: {report:?}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} corpus failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    println!(
        "{} verified, including {symbolic} symbolically certified; {} rule IDs exercised",
        cases.len(),
        rule_ids.len()
    );
}

#[test]
fn rubi_chapter_integrals_are_solved_and_verified() {
    let x = Symbol::new("x");
    let options = IntegrateOptions::default()
        .with_verification(VerificationMode::Both)
        .with_trace(true);
    let cases = corpus::rubi_cases();
    let batch: Vec<_> = cases.iter().map(|(_, expr)| (expr, &x)).collect();
    let mut symbolic = 0;
    let mut rules = BTreeSet::new();
    let mut failures = Vec::new();
    for ((name, integrand), result) in cases.iter().zip(integrate_batch(&batch, &options)) {
        match result {
            Ok(result) => {
                let trace = result.trace().expect("trace requested");
                if matches!(result.outcome(), IntegrateOutcome::Solved(_))
                    && let Some(report) = result.verification()
                    && report.is_verified()
                {
                    symbolic += usize::from(report.symbolic_certified() == Some(true));
                    rules.extend(trace.steps().map(|step| step.rule_id()));
                } else {
                    let path: Vec<_> = trace.steps().map(|step| step.rule_id()).collect();
                    failures.push(format!(
                        "{name}: {integrand}: {:?}, {:?}, {path:?}",
                        result.stop(),
                        result.verification()
                    ));
                }
            }
            Err(error) => failures.push(format!("{name}: {integrand}: {error}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} RUBI failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    let rubi: Vec<_> = rules
        .iter()
        .copied()
        .filter(|id| id.starts_with("rubi-"))
        .collect();
    for chapter in 1..=6 {
        assert!(
            rubi.iter()
                .any(|id| id.starts_with(&format!("rubi-{chapter}"))),
            "chapter {chapter} did not run"
        );
    }
    println!(
        "{} RUBI cases verified, including {symbolic} symbolically certified; {} RUBI rule IDs exercised",
        cases.len(),
        rubi.len()
    );
}

#[test]
fn special_antiderivatives_are_symbolically_certified() {
    let x = Symbol::new("x");
    let options = IntegrateOptions::default().with_verification(VerificationMode::Both);
    let mut failures = Vec::new();
    let cases = corpus::special::cases();
    for (name, integrand) in &cases {
        let result = integrate(integrand, &x, &options).unwrap();
        if !result
            .verification()
            .is_some_and(|r| r.symbolic_certified() == Some(true) && r.is_verified())
        {
            let derivative = if let IntegrateOutcome::Solved(primitive) = result.outcome() {
                Some(symrs::math::differentiate(primitive, &x))
            } else {
                None
            };
            failures.push(format!(
                "{name}: {integrand}: {result:?}; derivative: {derivative:?}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} special derivative failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    println!("{} special integrals symbolically certified", cases.len());
}
