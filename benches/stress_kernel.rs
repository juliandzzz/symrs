//! Opt-in scaling probes: `cargo bench -p symrs-benches --bench stress_kernel -- --category all`.
//! Pass `--heavy` to add the larger Gröbner systems. Each row reports its sample count.

use std::{
    fmt::Write,
    hint::black_box,
    time::{Duration, Instant},
};

use num_bigint::BigInt;
use num_traits::One;
use symrs::math::real_geometry::formula::RealFormula;
use symrs::math::{
    ExprIoLimits, ParseOptions, optimize_for_evaluation, optimize_for_evaluation_with_variables,
    parse_expr, parse_expr_with, real_roots,
};
use symrs::{Expr, ExprExt, Symbol, sin};
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationOutcome, factor_multivariate_polynomial,
};
use symrs_algebra::{CompactPoly, GroebnerBasis, GroebnerLimits, MonomialOrder, Polynomial};
use symrs_sparse_ad::{
    ad::sparse_hessian,
    kkt::NlpProblem,
    nlp::{self, NlpOptions, NlpStatus},
};
use symrs_verify::smt::{SmtFormula, SmtLimits};

fn main() {
    if !symrs_benches::requested() {
        return;
    }
    let mut args = std::env::args().skip(1);
    let mut category = String::from("all");
    let mut heavy = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bench" => {}
            "--category" => category = args.next().expect("missing category"),
            "--heavy" => heavy = true,
            _ => panic!("unknown argument: {arg}"),
        }
    }
    println!(
        "{:<10} | {:<32} | {:>12} | notes",
        "category", "workload", "median"
    );
    let categories = ["algebra", "groebner", "dag", "eval", "solver", "integrate"];
    assert!(
        category == "all" || categories.contains(&category.as_str()),
        "expected all or one of {categories:?}"
    );
    for name in categories {
        if category != "all" && category != name {
            continue;
        }
        match name {
            "algebra" => algebra(),
            "groebner" => groebner(heavy),
            "dag" => dag(),
            "eval" => eval(),
            "solver" => solver(),
            "integrate" => integrate(),
            _ => unreachable!(),
        }
    }
}

fn measure<T>(
    category: &str,
    workload: &str,
    run: impl Fn() -> T,
    verify: impl FnOnce(&T) -> String,
) -> T {
    let mut times = Vec::with_capacity(3);
    let result = loop {
        let start = Instant::now();
        let result = black_box(run());
        times.push(start.elapsed());
        // Do not triple a scaling cliff or hold two large results at once.
        if times.len() == 3 || times[0] >= Duration::from_millis(500) {
            break result;
        }
    };
    let notes = verify(&result);
    times.sort_unstable();
    let median = format!("{:.3?}", times[times.len() / 2]);
    println!(
        "{category:<10} | {workload:<32} | {median:>12} | n={}; {notes}",
        times.len()
    );
    result
}

fn polynomial(source: &str) -> Polynomial {
    Polynomial::from_expr(&parse_expr(source).expect("benchmark expression")).expect("polynomial")
}

fn compact(source: &str) -> CompactPoly {
    let (p, scale) = CompactPoly::from_polynomial(&polynomial(source));
    assert!(scale.is_one());
    p
}

fn algebra() {
    dense_product();
    let g = compact("(1+x1+x2+x3+x4+x5)^4");
    let f1 = g.mul(&compact("(2*x1-x2+3*x3+x4-x5+1)^4")).unwrap();
    let f2 = g.mul(&compact("(x1+2*x2-x3+3*x4+x5-2)^4")).unwrap();
    measure(
        "algebra",
        "Zp64 GCD / 5 vars",
        || black_box(&f1).gcd_zp64(black_box(&f2)).unwrap(),
        |gcd| {
            assert_eq!(gcd, &g);
            format!(
                "{} and {} terms; gcd {} terms",
                f1.term_count(),
                f2.term_count(),
                gcd.term_count()
            )
        },
    );
    // The full mixed-radix image must fit the default degree-64 factorization budget.
    for last in ["w+2", "v+w+2"] {
        let expected = [
            (polynomial("x+y+1"), 2),
            (polynomial("z+3"), 1),
            (polynomial(last), 1),
        ];
        let input = polynomial(&format!("(x+y+1)^2*(z+3)*({last})"));
        measure(
            "algebra",
            &format!("factor / {} vars", input.variables().len()),
            || factor_multivariate_polynomial(black_box(&input)).unwrap(),
            |outcome| {
                let MultivariateFactorizationOutcome::Complete(result) = outcome else {
                    panic!("{outcome:?}")
                };
                assert!(result.unit().is_one());
                assert_eq!(result.factors().len(), expected.len());
                for (p, m) in expected {
                    assert!(
                        result
                            .factors()
                            .iter()
                            .any(|f| f.polynomial() == &p && f.multiplicity() == m)
                    );
                }
                format!("{} terms; multiplicities 2,1,1", input.term_count())
            },
        );
    }
}

fn dense_product() {
    let sum = compact("a+b+c+d+f+g");
    let power = sum.pow(14).unwrap();
    let left = power.add(&compact("3"));
    let right = power.add(&compact("5"));
    assert_eq!((left.term_count(), right.term_count()), (11_629, 11_629));
    let product = measure(
        "algebra",
        "dense multiply / 6 vars",
        || black_box(&left).mul(black_box(&right)).unwrap(),
        |p| {
            assert_eq!(p.term_count(), 248_965);
            "11629 x 11629 -> 248965 terms".into()
        },
    )
    .to_polynomial();
    // (S^14+3)(S^14+5) = S^28 + 8 S^14 + 15. All factorials fit u128.
    let mut factorial = [1_u128; 29];
    for i in 1..factorial.len() {
        factorial[i] = factorial[i - 1] * i as u128;
    }
    for (powers, coefficient) in &product {
        let degree = powers.iter().sum::<u32>() as usize;
        let scale = match degree {
            28 => 1,
            14 => 8,
            0 => 15,
            _ => panic!("unexpected degree {degree}"),
        };
        let denom = powers
            .iter()
            .map(|&e| factorial[e as usize])
            .product::<u128>();
        assert!(coefficient.denom().is_one());
        assert_eq!(
            coefficient.numer(),
            &BigInt::from(scale * factorial[degree] / denom)
        );
    }
    measure(
        "algebra",
        "Polynomial::to_expr",
        || black_box(&product).to_expr(),
        |e| {
            assert_eq!(Polynomial::from_expr(e).unwrap(), product);
            "248965 terms; exact round trip".into()
        },
    );
    let divisor = sum.pow(5).unwrap().add(&compact("1"));
    let numerator = left.mul(&divisor).unwrap();
    measure(
        "algebra",
        "cancel / exact division",
        || {
            black_box(&numerator)
                .div_exact(black_box(&divisor))
                .unwrap()
                .unwrap()
        },
        |quotient| {
            assert_eq!(quotient, &left);
            format!(
                "{} / {} -> {} terms",
                numerator.term_count(),
                divisor.term_count(),
                left.term_count()
            )
        },
    );
}

fn groebner(heavy: bool) {
    use MonomialOrder::{Grevlex, Lex};
    let cyclic5 = cyclic(5);
    basis("Cyclic-5", &cyclic5, Grevlex);
    basis("Cyclic-5", &cyclic5, Lex);
    basis("Katsura-5", &katsura(5), Grevlex);
    basis("Noon-4", &noon(4), Grevlex);
    basis("Eco-6", &eco(6), Grevlex);
    if heavy {
        basis("Noon-5", &noon(5), Grevlex);
        basis("Eco-7", &eco(7), Grevlex);
        basis("Cyclic-6", &cyclic(6), Grevlex);
    }
}

fn basis(name: &str, generators: &[Polynomial], order: MonomialOrder) {
    measure(
        "groebner",
        &format!("{name} / {order:?}"),
        || {
            GroebnerBasis::compute_with_order(
                black_box(generators).iter().cloned(),
                order,
                GroebnerLimits::default(),
            )
            .unwrap()
        },
        |basis| {
            assert!(!basis.is_empty() && !basis.contains(&Polynomial::one()).unwrap());
            assert!(generators.iter().all(|p| basis.contains(p).unwrap()));
            format!(
                "{} generators reduce to zero; {} basis elements",
                generators.len(),
                basis.len()
            )
        },
    );
}

fn cyclic(n: usize) -> Vec<Polynomial> {
    let mut system: Vec<_> = (1..n)
        .map(|degree| {
            let terms = (0..n).map(|start| {
                Expr::mul((0..degree).map(|j| Expr::symbol(format!("x{}", (start + j) % n))))
            });
            Polynomial::from_expr(&Expr::add(terms)).unwrap()
        })
        .collect();
    let product = Expr::mul((0..n).map(|i| Expr::symbol(format!("x{i}"))));
    system.push(Polynomial::from_expr(&Expr::add([product, Expr::integer(-1)])).unwrap());
    system
}

fn katsura(n: i32) -> Vec<Polynomial> {
    let u = |i: i32| Expr::symbol(format!("u{}", i.unsigned_abs()));
    let normalization = Expr::add((-n..=n).map(u).chain([Expr::integer(-1)]));
    let mut system = vec![Polynomial::from_expr(&normalization).unwrap()];
    for i in 0..n {
        let convolution = (i - n..=n).map(|j| Expr::mul([u(j), u(i - j)]));
        let equation = Expr::add(convolution.chain([Expr::mul([Expr::integer(-1), u(i)])]));
        system.push(Polynomial::from_expr(&equation).unwrap());
    }
    system
}

fn noon(n: usize) -> Vec<Polynomial> {
    (1..=n)
        .map(|i| {
            let squares = (1..=n)
                .filter(|&j| j != i)
                .map(|j| format!("x{j}^2"))
                .collect::<Vec<_>>()
                .join("+");
            polynomial(&format!("x{i}*(10*({squares})-11)+10"))
        })
        .collect()
}

fn eco(n: usize) -> Vec<Polynomial> {
    let mut normalization = String::from("1");
    let mut system = Vec::with_capacity(n);
    for i in 1..n {
        write!(normalization, "+x{i}").unwrap();
        let mut correlation = format!("x{i}");
        for j in 1..n - i {
            write!(correlation, "+x{j}*x{}", i + j).unwrap();
        }
        system.push(polynomial(&format!("({correlation})*x{n}-{i}")));
    }
    system.push(polynomial(&normalization));
    system
}

fn dag() {
    const LAYERS: usize = 30;
    let x = Expr::symbol("x");
    let mut expression = x.clone();
    let point = -0.02_f64;
    let (mut value, mut slope) = (point, 1.0);
    for _ in 0..LAYERS {
        expression = Expr::add([sin(&expression), Expr::pow(expression, 2).unwrap()]);
        slope *= value.cos() + 2.0 * value;
        value = value.sin() + value * value;
    }
    assert_eq!(expression.node_count(), 1 + 3 * LAYERS);
    measure(
        "dag",
        "diff / 30 layers",
        || black_box(&expression).diff("x").unwrap(),
        |d| {
            assert!(d.node_count() <= 12 * LAYERS);
            let actual = optimize_for_evaluation(d)
                .unwrap()
                .eval_point_f64(&[point])
                .unwrap();
            assert!((actual - slope).abs() < 1e-12);
            format!("{} derivative nodes", d.node_count())
        },
    );
    let y = Expr::symbol("y");
    measure(
        "dag",
        "subs / 30 layers",
        || {
            black_box(&expression)
                .subs([(x.clone(), y.clone())])
                .unwrap()
        },
        |e| {
            assert_eq!(e.node_count(), expression.node_count());
            let program = optimize_for_evaluation(e).unwrap();
            assert_eq!(program.variables(), &[Symbol::new("y")]);
            assert!((program.eval_point_f64(&[point]).unwrap() - value).abs() < 1e-12);
            format!("{} shared nodes", e.node_count())
        },
    );
    measure(
        "dag",
        "optimize / 30 layers",
        || optimize_for_evaluation(black_box(&expression)).unwrap(),
        |program| {
            assert!(program.instruction_count() <= 5 * LAYERS);
            assert!((program.eval_point_f64(&[point]).unwrap() - value).abs() < 1e-12);
            format!("{} instructions", program.instruction_count())
        },
    );
    large_text();
}

fn large_text() {
    let mut source = String::new();
    for i in 1..=50_000_u32 {
        if i > 1 {
            source.push('+');
        }
        write!(source, "{i}").unwrap();
        // Odd multiplication permutes the low 16 bits, so every support is distinct.
        let support = i * 40_503;
        for j in 0..16 {
            if support & (1 << j) != 0 {
                write!(source, "*coord{j:02}").unwrap();
            }
        }
    }
    let limits = ExprIoLimits {
        max_bytes: 8 << 20,
        max_nodes: 2_000_000,
        ..ExprIoLimits::default()
    };
    let options = ParseOptions::new().with_limits(limits);
    let expression = measure(
        "dag",
        "parse / 50000 terms",
        || parse_expr_with(black_box(&source), options).unwrap(),
        |e| {
            assert_eq!(e.children().len(), 50_000);
            format!("16 variables; {} bytes", source.len())
        },
    );
    measure(
        "dag",
        "to_string / 50000 terms",
        || black_box(&expression).to_string(),
        |text| {
            assert!(parse_expr_with(text, options).unwrap() == expression);
            format!("{} bytes; exact round trip", text.len())
        },
    );
}

// Two disjoint six-variable supports give a cheap independent oracle for every expanded row.
fn eval_factor(variables: &[Symbol], count: usize) -> Expr {
    Expr::add((1..=count).map(|i| {
        let mut code = i * 137;
        let powers = variables.iter().filter_map(|x| {
            let exponent = code % 3;
            code /= 3;
            (exponent != 0).then(|| Expr::pow(Expr::symbol(x.name()), exponent).unwrap())
        });
        Expr::mul(std::iter::once(Expr::integer(i)).chain(powers))
    }))
}

fn eval() {
    let variables: Vec<_> = (0..12).map(|i| Symbol::new(format!("x{i:02}"))).collect();
    let a = eval_factor(&variables[..6], 100);
    let b = eval_factor(&variables[6..], 200);
    let left = Polynomial::from_expr(&a).unwrap();
    let right = Polynomial::from_expr(&b).unwrap();
    let expanded = left.mul(&right).unwrap().to_expr();
    assert_eq!(expanded.children().len(), 20_000);
    let compile = |expr: &Expr| optimize_for_evaluation_with_variables(expr, &variables).unwrap();
    let program = measure(
        "eval",
        "compile / 20000 terms",
        || compile(black_box(&expanded)),
        |p| {
            assert_eq!(p.variables(), variables);
            format!("12 variables; {} instructions", p.instruction_count())
        },
    );
    // Distinct ternary inputs keep all products and sums exactly representable in binary64.
    let mut rows = Vec::with_capacity(120_000);
    for i in 0..10_000 {
        let mut code = i * 7919;
        for _ in &variables {
            rows.push([1.0, -1.0, 0.0][code % 3]);
            code /= 3;
        }
    }
    let stride = variables.len();
    measure(
        "eval",
        "one point / 20000 terms",
        || program.eval_point_f64(black_box(&rows[..stride])).unwrap(),
        |value| {
            assert_eq!(*value, 5050.0 * 20_100.0);
            "all ones".into()
        },
    );
    let factored = compile(&Expr::mul([a, b]));
    measure(
        "eval",
        "batch / 10000 rows",
        || {
            program
                .eval_batch_rows_f64(black_box(&rows), stride)
                .unwrap()
        },
        |values| {
            assert_eq!(values.len(), 10_000);
            for (row, &value) in rows.chunks_exact(stride).zip(values) {
                assert_eq!(value, factored.eval_point_f64(row).unwrap());
            }
            "all rows match unexpanded product".into()
        },
    );
}

fn solver() {
    let one = Polynomial::one();
    let spheres = SmtFormula::eq(&polynomial("x^2+y^2+z^2"), &one)
        & SmtFormula::eq(&polynomial("(x-2)^2+y^2+z^2"), &one);
    measure(
        "solver",
        "SMT / tangent spheres",
        || black_box(&spheres).solve().unwrap(),
        |result| {
            let model = result.model().expect("spheres touch at (1,0,0)");
            assert!(model.satisfies(&spheres, SmtLimits::default()).unwrap());
            "3 variables; exact model replay".into()
        },
    );
    let radius = polynomial("x^2+y^2+z^2");
    let upper = polynomial("t");
    let lower = polynomial("-t");
    let mut sentence = RealFormula::lt(&radius, &upper) & RealFormula::lt(&radius, &lower);
    for name in ["t", "x", "y", "z"] {
        sentence = RealFormula::exists(Symbol::new(name), sentence);
    }
    measure(
        "solver",
        "QE / open paraboloids",
        || black_box(&sentence).decide().unwrap(),
        |decision| {
            assert!(decision.is_false());
            "4 variables; disjoint interiors".into()
        },
    );
    let factors = (1..=12)
        .map(|i| format!("(x-{i})"))
        .collect::<Vec<_>>()
        .join("*");
    let wilkinson = polynomial(&format!("2^50*{factors}-x^11"));
    measure(
        "solver",
        "Wilkinson-12 / perturbed",
        || real_roots(black_box(&wilkinson)).unwrap(),
        |roots| {
            assert_eq!(roots.len(), 12);
            assert!(
                roots
                    .windows(2)
                    .all(|pair| pair[0].isolating_interval().upper()
                        <= pair[1].isolating_interval().lower())
            );
            "12 disjoint root intervals".into()
        },
    );
    sparse_solver();
}

fn sparse_solver() {
    const N: usize = 240;
    let variables: Vec<_> = (0..N).map(|i| Symbol::new(format!("x{i:03}"))).collect();
    let x: Vec<_> = variables.iter().map(|s| Expr::symbol(s.name())).collect();
    let square = |e| Expr::pow(e, 2).unwrap();
    let coupling = x.windows(2).map(|pair| {
        square(Expr::add([
            pair[0].clone(),
            Expr::mul([Expr::integer(-1), pair[1].clone()]),
        ]))
    });
    let objective = Expr::add(x.iter().cloned().map(square).chain(coupling));
    measure(
        "solver",
        "star-colored Hessian",
        || sparse_hessian(black_box(&objective), &variables).unwrap(),
        |h| {
            let pattern = h.pattern();
            assert_eq!(h.values().len(), 3 * N - 2);
            for (row, bounds) in pattern.row_offsets().windows(2).enumerate() {
                for k in bounds[0]..bounds[1] {
                    let col = pattern.column_indices()[k];
                    let expected = match row.abs_diff(col) {
                        0 if row == 0 || row == N - 1 => 4,
                        0 => 6,
                        1 => -2,
                        _ => panic!("off-band Hessian entry"),
                    };
                    assert_eq!(h.values()[k], Expr::integer(expected));
                }
            }
            format!("{N} variables; {} nonzeros", h.values().len())
        },
    );
    let constraints = x
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| Expr::add([pair[0].clone(), pair[1].clone(), Expr::integer(-2)]))
        .collect();
    let problem = NlpProblem::new(variables, objective, constraints, vec![]).unwrap();
    let options = NlpOptions {
        tolerance: 1e-11,
        max_iterations: 10,
    };
    measure(
        "solver",
        "indefinite KKT / NLP",
        || {
            nlp::solve(
                black_box(&problem),
                &[0.0; N],
                &Default::default(),
                &options,
            )
            .unwrap()
        },
        |solution| {
            assert_eq!(solution.status, NlpStatus::Converged);
            assert!(solution.primal.iter().all(|v| (v - 1.0).abs() < 1e-10));
            assert!(
                solution
                    .equality_multipliers
                    .iter()
                    .all(|v| (v + 2.0).abs() < 1e-10)
            );
            let r = solution.residuals;
            assert!(r.stationarity < 1e-10 && r.equality < 1e-10);
            format!(
                "{N} variables; {} equalities; residual {:.2e}",
                N / 2,
                r.stationarity.max(r.equality)
            )
        },
    );
}

fn integrate() {
    for (label, batch) in symrs_benches::integration::suites() {
        let serial = measure(
            "integrate",
            &format!("{label} / serial"),
            || black_box(&batch).serial(),
            |results| {
                batch.verify(results);
                format!("{} verified primitives", results.len())
            },
        );
        measure(
            "integrate",
            &format!("{label} / Rayon"),
            || black_box(&batch).parallel(),
            |results| {
                assert_eq!(results, &serial);
                format!("{} identical ordered results", results.len())
            },
        );
    }
}
