//! Certified new solves from concrete instances of the pinned MIT RUBI rules.

use std::collections::BTreeSet;

use num_traits::{ToPrimitive, Zero};
use rayon::ThreadPoolBuilder;
use symrs::math::{ParseMode, SpecialFunction, eval_product_log_f64, parse_expr_with_mode};
use symrs_core::{Expr, ExprView, Symbol};
use symrs_integrate::{
    IntegrateLimits, IntegrateOptions, IntegrateOutcome, IntegrateStop, NumericVerification,
    RuleSet, VerificationMode, integrate_rubi_ir, integrate_rubi_ir_batch, integrate_with_rules,
};

const CORPUS: &str = include_str!("rubi_full_corpus_cases.tsv");

#[test]
fn pure_rubi_solves_new_cases_across_all_chapters_deterministically() {
    let x = Symbol::new("x");
    let legacy_rules = RuleSet::standard();
    let cases: Vec<_> = corpus(CORPUS).collect();
    let options = IntegrateOptions::default()
        .with_verification(VerificationMode::Both)
        .with_trace(true)
        .with_parallel_threshold(1);
    let tight = options.with_limits(IntegrateLimits::default().with_match_states(20_000));
    // Late special and miscellaneous rules need the production dispatch budget.
    let batches: Vec<_> = cases
        .chunk_by(|a, b| (a.chapter < 8) == (b.chapter < 8))
        .map(|group| {
            let inputs: Vec<_> = group.iter().map(|case| (&case.integrand, &x)).collect();
            (inputs, if group[0].chapter < 8 { tight } else { options })
        })
        .collect();
    let run = |threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                batches
                    .iter()
                    .flat_map(|(inputs, options)| integrate_rubi_ir_batch(inputs, options))
                    .collect::<Vec<_>>()
            })
    };
    let serial = run(1);
    let parallel = run(4);
    assert_eq!(serial.len(), cases.len());
    assert_eq!(parallel.len(), cases.len());

    let mut distinct = Vec::with_capacity(cases.len());
    let mut sources = [0; 9];
    let mut static_only = [0; 9];
    let mut traced = [0; 9];
    let mut failures = Vec::new();
    let mut rule_ids = BTreeSet::new();
    let (mut symbolic, mut sampled, mut quadrature) = (0, 0, 0);
    for ((case, one), four) in cases.iter().zip(serial).zip(parallel) {
        let label = || format!("{}: {}", case.source, case.integrand);
        assert_eq!(one, four, "1-vs-4 Rayon divergence: {}", label());
        assert!(
            !distinct.contains(&&case.integrand),
            "duplicate integrand: {}",
            label()
        );
        distinct.push(&case.integrand);
        let IntegrateOutcome::Solved(primitive) = one.outcome() else {
            failures.push(format!(
                "{}: pure IR did not solve ({:?})",
                label(),
                one.stop()
            ));
            continue;
        };
        sources[case.chapter - 1] += 1;
        let mut applied = [false; 9];
        for step in one.trace().expect("trace requested").steps() {
            let id = step.rule_id();
            let rule_chapter = chapter(id).unwrap_or_else(|| panic!("expected a RUBI rule: {id}"));
            applied[rule_chapter - 1] = true;
            rule_ids.insert(id);
        }
        assert!(
            applied.iter().any(|&hit| hit),
            "missing pure IR trace: {}",
            label()
        );
        for (visited, hit) in traced.iter_mut().zip(applied) {
            *visited += usize::from(hit);
        }

        let legacy = integrate_with_rules(
            &case.integrand,
            &x,
            &IntegrateOptions::default(),
            legacy_rules,
        )
        .expect("legacy integration should not raise an error");
        if matches!(
            legacy.stop(),
            Some(IntegrateStop::NoRule | IntegrateStop::Cycle)
        ) {
            static_only[case.chapter - 1] += 1;
        } else if !matches!(legacy.outcome(), IntegrateOutcome::Solved(_)) {
            failures.push(format!(
                "{}: inconclusive legacy comparison ({:?})",
                label(),
                legacy.stop()
            ));
        }

        let report = one.verification().expect("Both requested");
        if report.is_verified() {
            if report.symbolic_certified() == Some(true) {
                symbolic += 1;
            } else {
                sampled += 1;
            }
        } else if !matches!(report.numeric(), Some(NumericVerification::Mismatch { .. }))
            && case.numeric_center.is_some_and(|center| {
                agrees_with_quadrature(&case.integrand, primitive, &x, center)
            })
        {
            quadrature += 1;
        } else {
            failures.push(format!(
                "{}: derivative of {primitive} did not verify: {report:?}",
                label()
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "{} corpus failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(
        sources.iter().all(|count| *count >= 5),
        "source cases: {sources:?}"
    );
    let additional: usize = static_only.iter().sum();
    assert!(
        additional >= 150 && static_only.iter().all(|count| *count >= 5),
        "static-only witnesses by chapter: {static_only:?}",
    );
    assert!(
        traced.iter().all(|count| *count >= 5),
        "chapters exercised: {traced:?}"
    );
    println!(
        "{} integrals across source chapters {sources:?} ({additional} static-only); traced cases per chapter {traced:?}; {} trace rule IDs; evidence: {symbolic} symbolic, {sampled} numeric-only, {quadrature} independent quadrature",
        cases.len(),
        rule_ids.len()
    );
}

#[test]
fn extended_source_rules_have_certified_witnesses() {
    let x = Symbol::new("x");
    let options = IntegrateOptions::default()
        .with_limits(IntegrateLimits::default().with_match_states(500_000))
        .with_verification(VerificationMode::Both)
        .with_trace(true);
    for (input, rule, center) in [
        (
            "(1+3*x+3*x^2+x^3)/(2+x^2)",
            "1.4.1 Algebraic function simplification.m:54",
            None,
        ),
        (
            "x/((3+4*x)*(1+2*x^2))",
            "1.1.2.8 (e x)^m (c+d x)^n (a+b x^2)^p.m:542",
            None,
        ),
        ("1/(1+x^5)", "1.1.3.1 (a+b x^n)^p.m:18", Some(0.36)),
        (
            "x^2*(2+3*x)^2*(1+x^2)^(1/3)",
            "1.1.2.8 (e x)^m (c+d x)^n (a+b x^2)^p.m:219",
            Some(0.3),
        ),
        (
            "(x^2+2*x+3)*Exp[-2*x]",
            "2.3 Miscellaneous exponentials.m:5",
            Some(0.7),
        ),
    ] {
        let u = parse_expr_with_mode(input, ParseMode::MathematicaRealRationalPowers).unwrap();
        let result = integrate_rubi_ir(&u, &x, options);
        let first = result.trace().unwrap().steps().next().expect("source rule");
        assert!(
            first.rule_id().ends_with(rule),
            "{input}: {}",
            first.rule_id()
        );
        let IntegrateOutcome::Solved(primitive) = result.outcome() else {
            panic!("{input}: {:?}", result.stop());
        };
        let report = result.verification().unwrap();
        assert!(
            report.symbolic_certified() == Some(true)
                || (center.is_some_and(|point| agrees_with_quadrature(&u, primitive, &x, point))
                    && !matches!(report.numeric(), Some(NumericVerification::Mismatch { .. }))),
            "{input}: derivative of {primitive} did not verify: {report:?}"
        );
    }
}

struct Case<'a> {
    chapter: usize,
    source: &'a str,
    integrand: Expr,
    numeric_center: Option<f64>,
}

fn corpus(data: &str) -> impl Iterator<Item = Case<'_>> {
    data.lines()
        .filter(|row| !row.is_empty() && !row.starts_with('#'))
        .map(|row| {
            let (source, rest) = row.split_once('\t').expect("source and integrand");
            let (input, center) = rest.split_once('\t').unwrap_or((rest, ""));
            Case {
                chapter: chapter(source).unwrap_or_else(|| panic!("invalid chapter: {source}")),
                source,
                integrand: parse_expr_with_mode(input, ParseMode::MathematicaRealRationalPowers)
                    .unwrap_or_else(|error| panic!("{source}: {input}: {error}")),
                numeric_center: (!center.is_empty()).then(|| center.parse().unwrap()),
            }
        })
}

fn chapter(source: &str) -> Option<usize> {
    source
        .as_bytes()
        .first()
        .filter(|&ch| (b'1'..=b'9').contains(ch))
        .map(|&ch| usize::from(ch - b'0'))
}

fn agrees_with_quadrature(integrand: &Expr, primitive: &Expr, x: &Symbol, center: f64) -> bool {
    let value = |expression, point| real_value(expression, x, point);
    let f = |point| value(integrand, point);
    let half_width = 0.015 * center.abs().max(0.1);
    [-4.0, 0.0, 4.0].into_iter().all(|offset| {
        let middle = center + offset * half_width;
        let (a, b) = (middle - half_width, middle + half_width);
        let check = || {
            let coarse = gauss(f, a, b)?;
            let reference = gauss(f, a, middle)? + gauss(f, middle, b)?;
            let (left, right) = (value(primitive, a)?, value(primitive, b)?);
            let tolerance = 2.0e-8 * reference.abs() + 2.0e-12;
            Some(
                reference.abs() > 1.0e-8
                    && (coarse - reference).abs() <= tolerance
                    && (right - left - reference).abs() <= tolerance,
            )
        };
        check() == Some(true)
    })
}

// Evaluate only finite real branches used by the quadrature witnesses. An
// unsupported head invalidates the interval rather than discarding a sample.
fn real_value(expression: &Expr, x: &Symbol, point: f64) -> Option<f64> {
    let ev = |part| real_value(part, x, point);
    let value = match expression.view() {
        ExprView::Rational(r) => r.to_f64()?,
        ExprView::Symbol(symbol) if symbol == x => point,
        ExprView::Symbol(_) => return None,
        ExprView::Add(terms) => terms
            .iter()
            .try_fold(0.0, |sum, term| Some(sum + ev(term)?))?,
        ExprView::Mul(factors) => factors
            .iter()
            .try_fold(1.0, |product, factor| Some(product * ev(factor)?))?,
        ExprView::Pow { base, exponent } => ev(base)?.powi(exponent.to_i32()?),
        ExprView::RationalPow { base, exponent } => {
            let base = ev(base)?;
            let power = exponent.to_f64()?;
            if base < 0.0 && !(exponent.denom() % 2_i32).is_zero() {
                if (exponent.numer() % 2_i32).is_zero() {
                    (-base).powf(power)
                } else {
                    -(-base).powf(power)
                }
            } else {
                base.powf(power)
            }
        }
        ExprView::Function { function, args } => {
            let args = args.iter().map(ev).collect::<Option<Vec<_>>>()?;
            real_call(function.name(), &args)?
        }
    };
    value.is_finite().then_some(value)
}

fn real_call(name: &str, args: &[f64]) -> Option<f64> {
    use SpecialFunction as F;
    use std::f64::consts::{E, PI};
    let value = match (name, args) {
        ("Pi", []) => PI,
        ("E", []) => E,
        ("Power" | "real_power", [a, b]) if *a > 0.0 => a.powf(*b),
        ("Hypergeometric2F1", [a, b, c, z]) => hypergeometric(*a, *b, *c, *z)?,
        ("symrs::math::EllipticFParameter" | "symrs::math::EllipticEParameter", [phi, m])
            if *m < 1.0 =>
        {
            let integrand = |t: f64| {
                let value = (1.0 - m * t.sin().powi(2)).sqrt();
                Some(if name == "symrs::math::EllipticFParameter" {
                    value.recip()
                } else {
                    value
                })
            };
            let midpoint = phi / 2.0;
            gauss(integrand, 0.0, midpoint)? + gauss(integrand, midpoint, *phi)?
        }
        ("Gamma", [s, x]) => upper_gamma(*s, *x)?,
        ("ProductLog", [0.0, x] | [x]) => eval_product_log_f64(*x).ok()?,
        (name, [x]) => match name {
            "exp" | "Exp" => x.exp(),
            "log" | "Log" => x.ln(),
            "log_abs" => x.abs().ln(),
            "sin" | "Sin" => x.sin(),
            "cos" | "Cos" => x.cos(),
            "sinh" | "Sinh" => x.sinh(),
            "cosh" | "Cosh" => x.cosh(),
            "ArcSin" => x.asin(),
            "ArcCos" => x.acos(),
            "ArcTan" => x.atan(),
            "ArcCosh" => x.acosh(),
            "ArcSech" => x.recip().acosh(),
            "ArcCsch" => x.recip().asinh(),
            "erf" | "Erf" => F::Erf.evaluate(*x).ok()?,
            "Erfi" => F::Erfi.evaluate(*x).ok()?,
            "FresnelS" => F::FresnelS.evaluate(*x).ok()?,
            "FresnelC" => F::FresnelC.evaluate(*x).ok()?,
            "SinIntegral" => F::SinIntegral.evaluate(*x).ok()?,
            "CosIntegral" => F::CosIntegral.evaluate(*x).ok()?,
            _ => return None,
        },
        _ => return None,
    };
    Some(value)
}

fn hypergeometric(a: f64, b: f64, c: f64, z: f64) -> Option<f64> {
    // Integrating the series of 1/(1-z*t²) on [0,1] gives this 2F1 branch.
    if (a, b, c) == (1.0, 0.5, 1.5) && z < -0.7 {
        let s = (-z).sqrt();
        return Some(s.atan() / s);
    }
    // Use only the convergent 2F1 defining series, away from its circle of convergence.
    if z.abs() > 0.7 {
        return None;
    }
    let (mut term, mut sum) = (1.0, 1.0);
    for k in 0..256 {
        let n = f64::from(k);
        let ratio = (a + n) * (b + n) * z / ((c + n) * (n + 1.0));
        term *= ratio;
        sum += term;
        if k >= 24 && ratio.abs() < 0.8 && term.abs() < 2.0e-16 * sum.abs() {
            return Some(sum);
        }
    }
    None
}

fn upper_gamma(s: f64, x: f64) -> Option<f64> {
    if s <= 0.0 || !(0.0..=4.0).contains(&x) {
        return None;
    }
    // Subtract the convergent lower-gamma series only where cancellation is modest.
    let gamma = SpecialFunction::Gamma.evaluate(s).ok()?;
    let mut term = 1.0 / s;
    let mut sum = term;
    for k in 1..160 {
        term *= x / (s + f64::from(k));
        sum += term;
        if term.abs() < 2.0e-16 * sum.abs() {
            let upper = gamma - sum * x.powf(s) * (-x).exp();
            return (upper > 0.01 * gamma).then_some(upper);
        }
    }
    None
}

fn gauss(f: impl Fn(f64) -> Option<f64>, a: f64, b: f64) -> Option<f64> {
    let mid = f64::midpoint(a, b);
    let width = (b - a) / 2.0;
    // 5-point Gauss–Legendre quadrature, exact through polynomial degree nine.
    let mut sum = (128.0 / 225.0) * f(mid)?;
    for (node, weight) in [
        (0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
        (0.906_179_845_938_664, 0.236_926_885_056_189_1),
    ] {
        let offset = width * node;
        sum += weight * (f(mid - offset)? + f(mid + offset)?);
    }
    Some(width * sum)
}
