//! SciMLBenchmarks, benchmarks/DAE/caraxis.jmd: the ten-variable index-three
//! formulation (not its manually reduced coordinates), with IVP Test Set data.

use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs::{Expr, Symbol};

use super::{DaeSystem, IndexOneDae, PantelidesLimits};

type Point = BTreeMap<Symbol, f64>;
const P: [&str; 4] = ["xl", "yl", "xr", "yr"];
const V: [&str; 4] = ["ul", "vl", "ur", "vr"];
const DP: [&str; 4] = ["dxl", "dyl", "dxr", "dyr"];
const A: [&str; 4] = ["dul", "dvl", "dur", "dvr"];

#[test]
fn caraxis_three_seconds_preserves_the_original_dae_and_converges_to_ivp_positions() {
    let mut point = Point::new();
    for (name, value) in P
        .into_iter()
        .chain(V)
        .chain(["t", "l1", "l2"])
        .zip([0.0, 0.5, 1.0, 0.5, -0.5, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0])
    {
        point.insert(Symbol::new(name), value);
    }
    let chart = model()
        .reduce_at(&point, PantelidesLimits::default())
        .unwrap();
    assert_eq!((chart.structural_index(), chart.reduced_index()), (3, 1));
    assert_eq!(chart.state_derivatives().len(), 4);
    assert_eq!(chart.dummy_derivatives().len(), 8);
    assert_eq!(chart.aliases().len(), 8);
    assert_eq!(chart.unknowns().len(), 10);
    assert_eq!(chart.residuals().len(), 10);
    assert!(
        chart
            .blt()
            .blocks()
            .iter()
            .any(|b| !b.tear_residuals().is_empty())
    );
    let coarse = integrate(&chart, point.clone(), 1500);
    let fine = integrate(&chart, point, 3000);
    assert!(
        fine < 1e-7 && 8.0 * fine < coarse,
        "endpoint errors: coarse {coarse:e}, fine {fine:e}"
    );
}

fn model() -> DaeSystem {
    let half_power =
        |x, sign: i32| Expr::pow_rational(x, BigRational::new(sign.into(), 2.into())).unwrap();
    let square = |x: &Expr| x * x;
    let yb = Expr::apply("sin", [Expr::symbol("t") * 10]) * Expr::rational(1, 10).unwrap();
    let xb = half_power(1 - square(&yb), 1);
    let [xl, yl, xr, yr] = P.map(Expr::symbol);
    let (dx, dy) = (&xl - &xr, &yl - &yr);
    let spring = |x: &Expr, y: &Expr| {
        Expr::rational(1, 2).unwrap() * half_power(square(x) + square(y), -1) - 1
    };
    let left = spring(&xl, &yl);
    let right = spring(&(&xr - &xb), &(&yr - &yb));
    let k = Expr::rational(1, 2000).unwrap();
    let (l1, l2) = (Expr::symbol("l1"), Expr::symbol("l2"));
    let force = [
        &left * &xl + &l1 * &xb + 2 * &l2 * &dx,
        &left * &yl + &l1 * &yb + 2 * &l2 * &dy - &k,
        &right * (&xr - &xb) - 2 * &l2 * &dx,
        &right * (&yr - &yb) - 2 * &l2 * &dy - &k,
    ];
    let mut rows = DP
        .into_iter()
        .zip(V)
        .map(|(dp, v)| Expr::symbol(dp) - Expr::symbol(v))
        .collect::<Vec<_>>();
    rows.extend(
        A.into_iter()
            .zip(force)
            .map(|(a, f)| &k * Expr::symbol(a) - f),
    );
    rows.push(xl * xb + yl * yb);
    rows.push(square(&dx) + square(&dy) - 1);
    // No second derivatives are declared. Prolongation must allocate them.
    let chains = P
        .into_iter()
        .chain(V)
        .zip(DP.into_iter().chain(A))
        .map(|(x, dx)| vec![Symbol::new(x), Symbol::new(dx)])
        .chain([vec![Symbol::new("l1")], vec![Symbol::new("l2")]])
        .collect();
    DaeSystem::new(rows, chains, Symbol::new("t")).unwrap()
}

fn integrate(chart: &IndexOneDae, mut point: Point, steps: u32) -> f64 {
    let states = chart.state_derivatives();
    let h = 3.0 / f64::from(steps);
    let mut state: [f64; 4] = std::array::from_fn(|i| point[&states[i].0]);
    let mut rhs = |t: f64, q: [f64; 4]| -> [f64; 4] {
        point.insert(Symbol::new("t"), t);
        for ((x, _), value) in states.iter().zip(q) {
            point.insert(x.clone(), value);
        }
        chart
            .solve(&mut point, 1e-11)
            .unwrap_or_else(|e| panic!("at t={t}: {e}"));
        check_original(t, &point);
        std::array::from_fn(|i| point[&states[i].1])
    };
    for n in 0..steps {
        let t = f64::from(n) * h;
        let at = |w: f64, d: [f64; 4]| std::array::from_fn(|i| state[i] + w * h * d[i]);
        let a = rhs(t, state);
        let b = rhs(t + h / 2.0, at(0.5, a));
        let c = rhs(t + h / 2.0, at(0.5, b));
        let d = rhs(t + h, at(1.0, c));
        state = at(
            1.0 / 6.0,
            std::array::from_fn(|i| a[i] + 2.0 * (b[i] + c[i]) + d[i]),
        );
    }
    rhs(3.0, state);
    let expected = [
        0.049_345_578_427_540_28,
        0.496_989_460_230_171_15,
        1.041_742_524_885_421_5,
        0.373_911_027_265_361_24,
    ];
    P.into_iter()
        .zip(expected)
        .map(|(x, value)| (point[&Symbol::new(x)] - value).abs())
        .fold(0.0, f64::max)
}

// Independent Cartesian residuals and analytic road derivatives, evaluated
// on the recovered variables at every RK stage (including trial states).
fn check_original(t: f64, point: &Point) {
    let read = |s: &str| point[&Symbol::new(s)];
    let [x, y, u, v] = P.map(read);
    let [dx, dy, du, dv] = V.map(read);
    let [ax, ay, au, av] = A.map(read);
    let [l, m] = ["l1", "l2"].map(read);
    let b = 0.1 * (10.0 * t).sin();
    let db = (10.0 * t).cos();
    let ddb = -100.0 * b;
    let a = (1.0 - b * b).sqrt();
    let da = -b * db / a;
    let dda = -(db * db + b * ddb + da * da) / a;
    let left = 0.5 / x.hypot(y) - 1.0;
    let right = 0.5 / (u - a).hypot(v - b) - 1.0;
    let (r, s) = (x - u, y - v);
    let k = 0.0005;
    for (rate, velocity) in DP.map(read).into_iter().zip(V.map(read)) {
        assert!((rate - velocity).abs() < 2e-11);
    }
    for residual in [
        k * ax - left * x - l * a - 2.0 * m * r,
        k * (ay + 1.0) - left * y - l * b - 2.0 * m * s,
        k * au - right * (u - a) + 2.0 * m * r,
        k * (av + 1.0) - right * (v - b) + 2.0 * m * s,
        a * x + b * y,
        r * r + s * s - 1.0,
        a * dx + b * dy + da * x + db * y,
        r * (dx - du) + s * (dy - dv),
        a * ax + b * ay + 2.0 * (da * dx + db * dy) + dda * x + ddb * y,
        r * (ax - au) + s * (ay - av) + (dx - du).powi(2) + (dy - dv).powi(2),
    ] {
        assert!(residual.abs() < 3e-10, "t={t}: {residual:e}");
    }
}
