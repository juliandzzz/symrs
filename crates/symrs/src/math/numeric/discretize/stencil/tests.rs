use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::math::numeric::eval_optimize::optimize_for_evaluation;

#[test]
fn fornberg_preserves_nonuniform_input_order_and_shift() {
    let at = q(1, 2);
    let nodes = [q(2, 1), at.clone(), q(0, 1)];
    let stencil = FiniteDifferenceWeights::new(&nodes, &at, 1).unwrap();
    assert_eq!(
        stencil
            .terms()
            .map(|(r, w)| (r.clone(), w.clone()))
            .collect::<Vec<_>>(),
        [(q(3, 2), q(1, 6)), (q(0, 1), q(4, 3)), (q(-1, 2), q(-3, 2))]
    );
    assert_eq!(stencil.taylor_coefficient(0).unwrap(), q(0, 1));
    assert_eq!(stencil.taylor_coefficient(1).unwrap(), q(1, 1));
    assert_eq!(stencil.taylor_coefficient(2).unwrap(), q(0, 1));
    assert_leading(&stencil.certify(), 2, &[(&[3], q(1, 8))]);

    let exact = FiniteDifferenceWeights::new(&nodes, &at, 0).unwrap();
    assert!(exact.certify().order().is_none());
    let interpolated = FiniteDifferenceWeights::new(&[q(1, 1), q(2, 1)], &q(0, 1), 0).unwrap();
    assert_leading(&interpolated.certify(), 2, &[(&[2], q(-1, 1))]);
}

#[test]
fn fornberg_supports_higher_derivatives_on_one_sided_nodes() {
    let nodes = [4, 1, 3, 0, 2].map(|x| q(x, 1));
    let stencil = FiniteDifferenceWeights::new(&nodes, &q(0, 1), 4).unwrap();
    assert_eq!(
        stencil
            .terms()
            .map(|(_, weight)| weight.clone())
            .collect::<Vec<_>>(),
        [1, -4, -4, 1, 6].map(|w| q(w, 1)),
    );
    for degree in 0..=4 {
        assert_eq!(
            stencil.taylor_coefficient(degree).unwrap(),
            q(i64::from(degree == 4), 1)
        );
    }
    assert_leading(&stencil.certify(), 1, &[(&[5], q(2, 1))]);
}

#[test]
fn centered_weights_and_leading_moments_at_second_fourth_and_sixth_order() {
    use CenteredAccuracy::{Fourth, Second, Sixth};
    let cases = [
        (Second, &[(-1, 2), (0, 1), (1, 2)][..], q(1, 6), q(1, 12)),
        (
            Fourth,
            &[(1, 12), (-2, 3), (0, 1), (2, 3), (-1, 12)],
            q(-1, 30),
            q(-1, 90),
        ),
        (
            Sixth,
            &[
                (-1, 60),
                (3, 20),
                (-3, 4),
                (0, 1),
                (3, 4),
                (-3, 20),
                (1, 60),
            ],
            q(1, 140),
            q(1, 560),
        ),
    ];
    for (accuracy, known_weights, first_error, second_error) in cases {
        let order = accuracy.order();
        let radius = i64::try_from(order / 2).unwrap();
        let nodes = (-radius..=radius).map(|k| q(k, 1)).collect::<Vec<_>>();
        let first = FiniteDifferenceWeights::new(&nodes, &q(0, 1), 1).unwrap();
        assert_eq!(
            first
                .terms()
                .map(|(_, weight)| weight.clone())
                .collect::<Vec<_>>(),
            known_weights
                .iter()
                .map(|&(n, d)| q(n, d))
                .collect::<Vec<_>>()
        );
        for degree in 0..=order {
            assert_eq!(
                first.taylor_coefficient(degree).unwrap(),
                q(i64::from(degree == 1), 1)
            );
        }
        assert_leading(&first.certify(), order, &[(&[1 + order], first_error)]);
        let second = GridStencil::laplacian(&[q(1, 1)], accuracy).unwrap();
        for degree in 0..2 + order {
            assert_eq!(
                second.taylor_coefficient(&[degree]).unwrap(),
                q(i64::from(degree == 2), 1)
            );
        }
        assert_leading(&second.certify(), order, &[(&[2 + order], second_error)]);
    }
}

#[test]
fn anisotropic_tensor_operators_have_exact_mixed_moments() {
    let spacing = [q(2, 1), q(3, 1), q(1, 2)];
    let accuracy = CenteredAccuracy::Second;
    let gradient = GridStencil::gradient(&spacing, accuracy).unwrap();
    let advection =
        GridStencil::advection(&spacing, &[q(2, 1), q(-1, 2), q(0, 1)], accuracy).unwrap();
    let laplacian = GridStencil::laplacian(&spacing, accuracy).unwrap();
    for axis in 0..3 {
        let mut powers = [0; 3];
        powers[axis] = 1;
        for (component, stencil) in gradient.iter().enumerate() {
            assert_eq!(
                stencil.taylor_coefficient(&powers).unwrap(),
                q(i64::from(component == axis), 1)
            );
        }
        assert_eq!(
            advection.taylor_coefficient(&powers).unwrap(),
            [q(2, 1), q(-1, 2), q(0, 1)][axis]
        );
        powers[axis] = 2;
        assert_eq!(laplacian.taylor_coefficient(&powers).unwrap(), q(1, 1));
    }
    assert_leading(
        &advection.certify(),
        2,
        &[(&[3, 0, 0], q(4, 3)), (&[0, 3, 0], q(-3, 4))],
    );
    let zero = GridStencil::advection(&spacing, &[q(0, 1), q(0, 1), q(0, 1)], accuracy).unwrap();
    assert_eq!(zero.terms().len(), 0);
    assert!(zero.certify().order().is_none());

    let mixed =
        GridStencil::partial_derivative(&spacing, &[1, 2, 0], CenteredAccuracy::Sixth).unwrap();
    assert_eq!(mixed.taylor_coefficient(&[1, 2, 0]).unwrap(), q(1, 1));
    assert_eq!(mixed.taylor_coefficient(&[1, 0, 0]).unwrap(), q(0, 1));
    assert_leading(
        &mixed.certify(),
        6,
        &[(&[7, 2, 0], q(16, 35)), (&[1, 8, 0], q(729, 560))],
    );

    let biharmonic = GridStencil::biharmonic(&spacing[..2], accuracy).unwrap();
    assert_eq!(biharmonic.taylor_coefficient(&[4, 0]).unwrap(), q(1, 1));
    assert_eq!(biharmonic.taylor_coefficient(&[2, 2]).unwrap(), q(2, 1));
    assert_eq!(biharmonic.taylor_coefficient(&[0, 4]).unwrap(), q(1, 1));
    assert_leading(
        &biharmonic.certify(),
        2,
        &[
            (&[6, 0], q(2, 3)),
            (&[4, 2], q(2, 3)),
            (&[2, 4], q(3, 2)),
            (&[0, 6], q(3, 2)),
        ],
    );
}

#[test]
fn fourier_symbols_and_time_step_factors() {
    let spacing = [q(2, 1)];
    let theta = Expr::symbol("theta");
    let angles = [theta.clone()];
    let laplacian = GridStencil::laplacian(&spacing, CenteredAccuracy::Second).unwrap();
    let diffusion = laplacian.fourier_symbol(&angles).unwrap();
    let half = Expr::from_normalized_rational(q(1, 2));
    assert_eq!(
        diffusion.real(),
        &Expr::add([
            Expr::from_normalized_rational(q(-1, 2)),
            Expr::mul([half.clone(), Expr::apply("cos", [theta.clone()])]),
        ])
    );
    assert_eq!(diffusion.imaginary(), &Expr::integer(0));
    assert_eq!(
        laplacian
            .fourier_symbol(&[Expr::integer(0)])
            .unwrap()
            .real(),
        &Expr::integer(0)
    );
    let biharmonic = GridStencil::biharmonic(&spacing, CenteredAccuracy::Second)
        .unwrap()
        .fourier_symbol(&angles)
        .unwrap();
    let phase = &[1.7];
    assert!(
        (evaluate(biharmonic.real(), phase) - evaluate(diffusion.real(), phase).powi(2)).abs()
            < 1e-14
    );

    let advection = GridStencil::advection(&spacing, &[q(1, 1)], CenteredAccuracy::Second)
        .unwrap()
        .fourier_symbol(&angles)
        .unwrap();
    assert_eq!(advection.real(), &Expr::integer(0));
    assert_eq!(
        advection.imaginary(),
        &Expr::mul([half, Expr::apply("sin", [theta])])
    );
    let phase = &[std::f64::consts::FRAC_PI_2];
    let euler = advection.amplification(TimeScheme::ForwardEuler, &Expr::integer(1));
    assert!((evaluate(&euler.magnitude_squared(), phase) - 1.25).abs() < 1e-14);
    let rk4 = advection.amplification(TimeScheme::ClassicalRungeKutta4, &Expr::integer(1));
    assert!((evaluate(rk4.real(), phase) - (1.0 - 0.125 + 0.0625 / 24.0)).abs() < 1e-14);
    assert!((evaluate(rk4.imaginary(), phase) - (0.5 - 0.125 / 6.0)).abs() < 1e-14);
}

#[test]
fn malformed_or_unbounded_inputs_have_typed_errors() {
    let zero = q(0, 1);
    let one = q(1, 1);
    let accuracy = CenteredAccuracy::Second;
    assert!(matches!(
        FiniteDifferenceWeights::new(&[], &zero, 0),
        Err(StencilError::NodeCount { count: 0 })
    ));
    assert!(matches!(
        FiniteDifferenceWeights::new(
            &[one.clone(), BigRational::new_raw(2.into(), 2.into())],
            &zero,
            1
        ),
        Err(StencilError::DuplicateNodes {
            first: 0,
            second: 1
        })
    ));
    assert!(matches!(
        FiniteDifferenceWeights::new(std::slice::from_ref(&one), &zero, 1),
        Err(StencilError::DerivativeOrder { order: 1, count: 1 })
    ));
    assert!(matches!(
        FiniteDifferenceWeights::new(
            std::slice::from_ref(&one),
            &BigRational::new_raw(1.into(), 0.into()),
            0
        ),
        Err(StencilError::ZeroDenominator)
    ));
    let huge = BigRational::from_integer(
        BigInt::one() << usize::try_from(MAX_STENCIL_INPUT_BITS).unwrap(),
    );
    assert_eq!(
        GridStencil::laplacian(&[huge], accuracy).unwrap_err(),
        StencilError::RationalLimit
    );
    assert_eq!(
        GridStencil::laplacian(&[zero], accuracy).unwrap_err(),
        StencilError::NonPositiveSpacing { axis: 0 }
    );
    assert_eq!(
        GridStencil::laplacian(&[], accuracy).unwrap_err(),
        StencilError::GridDimension { dimension: 0 }
    );
    let axes = &[one.clone(), one];
    assert_eq!(
        GridStencil::partial_derivative(axes, &[2, 3], accuracy).unwrap_err(),
        StencilError::AxisDerivative { axis: 1, order: 3 }
    );
    let stencil = GridStencil::laplacian(axes, accuracy).unwrap();
    assert_eq!(
        stencil.taylor_coefficient(&[0]).unwrap_err(),
        StencilError::AxisCount {
            dimension: 2,
            count: 1
        }
    );
    assert_eq!(
        stencil.taylor_coefficient(&[usize::MAX, 1]).unwrap_err(),
        StencilError::TaylorDegreeLimit
    );
    let tiny = BigRational::new(BigInt::one(), BigInt::one() << 200);
    let stencil =
        GridStencil::partial_derivative(&[tiny.clone(), tiny.clone(), tiny], &[2, 2, 2], accuracy)
            .unwrap();
    assert!(matches!(
        stencil.emit_loop(LoopTarget::C99),
        Err(StencilError::UnrepresentableWeight { .. })
    ));
}

#[test]
fn generated_c99_biharmonic_compiles_and_runs() {
    let generated = GridStencil::biharmonic(&[q(1, 1), q(1, 1)], CenteredAccuracy::Fourth)
        .unwrap()
        .emit_loop(LoopTarget::C99)
        .unwrap();
    let driver = [
        "int main(void) {",
        "    enum { NX = 11, NY = 12, LEN = NX * NY };",
        "    const size_t shape[2] = { NX, NY };",
        "    const size_t overflow[2] = { SIZE_MAX, 2 };",
        "    const size_t narrow[2] = { 1, 1 };",
        "    double input[LEN], output[LEN];",
        "    for (size_t y = 0; y < NY; ++y) {",
        "        for (size_t x = 0; x < NX; ++x) {",
        "            input[x + NX*y] = (double)(x*x*y*y);",
        "            output[x + NX*y] = -999.0;",
        "        }",
        "    }",
        "    if (symrs_apply_stencil(input, output, shape, LEN - 1)) return 1;",
        "    if (symrs_apply_stencil(input, output, overflow, LEN)) return 2;",
        "    if (!symrs_apply_stencil(input, output, narrow, 1) || output[0] != -999.0) return 3;",
        "    if (!symrs_apply_stencil(input, output, shape, LEN)) return 4;",
        "    for (size_t y = 0; y < NY; ++y) {",
        "        for (size_t x = 0; x < NX; ++x) {",
        "            const double expected = (x >= 4 && x < NX-4 && y >= 4 && y < NY-4) ? 8.0 : -999.0;",
        "            if (fabs(output[x + NX*y] - expected) > 2e-8) return 5;",
        "        }",
        "    }",
        "    return 0;",
        "}",
    ];
    compile_and_run(LoopTarget::C99, &generated, &driver);
}

#[test]
fn generated_rust_laplacian_compiles_and_runs() {
    let generated = GridStencil::laplacian(&[q(1, 1), q(1, 1), q(1, 1)], CenteredAccuracy::Sixth)
        .unwrap()
        .emit_loop(LoopTarget::Rust)
        .unwrap();
    let driver = [
        "fn main() {",
        "    let [nx, ny, nz] = [8, 9, 10];",
        "    let mut input = vec![0.0; nx*ny*nz];",
        "    let mut output = vec![-999.0; input.len()];",
        "    for z in 0..nz { for y in 0..ny { for x in 0..nx {",
        "        input[x+nx*(y+ny*z)] = (x*x + 2*y*y + 3*z*z + x*y) as f64;",
        "    } } }",
        "    assert!(symrs_apply_stencil(&[], &mut [], [usize::MAX, 2, 0]));",
        "    assert!(!symrs_apply_stencil(&input, &mut output, [usize::MAX, 2, 1]));",
        "    assert!(!symrs_apply_stencil(&input[..1], &mut output, [nx, ny, nz]));",
        "    assert!(symrs_apply_stencil(&input, &mut output, [nx, ny, nz]));",
        "    for z in 0..nz { for y in 0..ny { for x in 0..nx {",
        "        let inside = (3..nx-3).contains(&x) && (3..ny-3).contains(&y) && (3..nz-3).contains(&z);",
        "        let expected = if inside { 12.0 } else { -999.0 };",
        "        assert!((output[x+nx*(y+ny*z)] - expected).abs() < 1e-10);",
        "    } } }",
        "}",
    ];
    compile_and_run(LoopTarget::Rust, &generated, &driver);
}

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn assert_leading(
    certificate: &TaylorCertificate,
    order: usize,
    expected: &[(&[usize], BigRational)],
) {
    assert_eq!(certificate.order(), Some(order));
    let actual = certificate
        .leading_terms()
        .iter()
        .map(|term| (term.powers(), term.coefficient().clone()))
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}

fn evaluate(expression: &Expr, arguments: &[f64]) -> f64 {
    optimize_for_evaluation(expression)
        .unwrap()
        .eval_point_f64(arguments)
        .unwrap()
}

fn compile_and_run(target: LoopTarget, generated: &str, driver: &[&str]) {
    let (compiler, extension, flags): (_, _, &[_]) = match target {
        LoopTarget::C99 => (
            "cc".into(),
            "c",
            &[
                "-std=c99",
                "-pedantic-errors",
                "-Wall",
                "-Wextra",
                "-Werror",
            ],
        ),
        LoopTarget::Rust => (
            std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()),
            "rs",
            &["--edition=2024", "-Dwarnings"],
        ),
    };
    let temp = TestDirectory::new();
    let source = temp.0.join(format!("kernel.{extension}"));
    let executable = temp.0.join(format!("run{}", std::env::consts::EXE_SUFFIX));
    fs::write(
        &source,
        format!(
            "{generated}
{}
",
            driver.join(
                "
"
            )
        ),
    )
    .unwrap();
    let mut command = Command::new(&compiler);
    command.args(flags).arg(source);
    if target == LoopTarget::C99 {
        command.arg("-lm");
    }
    let compilation = command.arg("-o").arg(&executable).output();
    if compilation
        .as_ref()
        .is_err_and(|error| error.kind() == ErrorKind::NotFound)
    {
        eprintln!("skipping compile/run: cannot find {compiler:?}");
        return;
    }
    let compilation = compilation.unwrap();
    assert!(
        compilation.status.success(),
        "{compiler:?}: {}",
        String::from_utf8_lossy(&compilation.stderr)
    );
    let run = Command::new(executable).output().unwrap();
    assert!(
        run.status.success(),
        "kernel failed: {} {}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
}

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let counter = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("symrs-stencil-{}-{counter}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("cannot create {}: {error}", path.display()),
            }
        }
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
