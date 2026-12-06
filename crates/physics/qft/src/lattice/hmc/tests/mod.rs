use num_rational::BigRational;

use super::*;
use crate::lattice::perturbation::GaugeAction;

const SHAPE: [usize; 2] = [1, 2];
const TARGET: [i64; 2] = [0, 0];
const WORD: [i32; 8] = [1, 2, 1, -2, -1, 2, -1, -2];
const BETA: f64 = 1.17;

#[test]
fn backward_links_and_repeated_insertions_preserve_path_order() {
    let path = LinkPath::new(vec![0, -2], &WORD).unwrap();
    let word = path.oriented_links(&SHAPE).unwrap();
    assert_eq!(
        word.iter().map(|l| (l.index, l.dagger)).collect::<Vec<_>>(),
        [
            (0, false),
            (1, false),
            (2, false),
            (1, true),
            (0, true),
            (1, false),
            (2, true),
            (1, true)
        ],
    );
    for (side, expected) in [
        (MultiplicationSide::Left, [0, 5]),
        (MultiplicationSide::Right, [1, 4]),
    ] {
        let terms = path.derivative_terms(&SHAPE, &TARGET, 0, side).unwrap();
        assert_eq!(
            terms,
            [
                DerivativeTerm {
                    sign: 1,
                    insertion: expected[0]
                },
                DerivativeTerm {
                    sign: -1,
                    insertion: expected[1]
                }
            ]
        );
    }
    let backward = LinkPath::new(vec![1, 0], &[-1]).unwrap();
    assert_eq!(
        backward.oriented_links(&[3, 2]).unwrap(),
        [OrientedLink {
            index: 0,
            dagger: true
        }]
    );
}

#[test]
fn wilson_and_rectangle_staple_multiplicities_and_exact_weights() {
    let shape = vec![3; 4];
    let target = [0; 4];
    let side = MultiplicationSide::Left;
    let force = LoopGaugeAction::wilson(shape.clone())
        .unwrap()
        .force(&target, 2, side)
        .unwrap();
    assert_eq!(force.staples().len(), 6);
    assert!(
        force
            .staples()
            .iter()
            .all(|s| s.coefficient == q(1, 1) && s.links.len() == 3)
    );
    let improved = LoopGaugeAction::from_improvement(shape, &GaugeAction::tree_symanzik()).unwrap();
    let force = improved.force(&target, 2, side).unwrap();
    assert_eq!(force.staples().len(), 24);
    assert_eq!(
        force
            .staples()
            .iter()
            .filter(|s| s.coefficient == q(5, 3) && s.links.len() == 3)
            .count(),
        6
    );
    assert_eq!(
        force
            .staples()
            .iter()
            .filter(|s| s.coefficient == q(-1, 12) && s.links.len() == 5)
            .count(),
        18
    );
}

#[test]
fn action_force_and_path_derivative_match_su2_su3_finite_differences() {
    let wilson = LoopGaugeAction::wilson(SHAPE.to_vec()).unwrap();
    let rectangle =
        LoopGaugeAction::from_improvement(SHAPE.to_vec(), &GaugeAction::tree_symanzik()).unwrap();
    let custom = custom_action();
    let path = LinkPath::new(TARGET.to_vec(), &WORD).unwrap();
    for colors in [2, 3] {
        let field = test_field(colors);
        let mut errors = [0.0_f64; 4];
        for side in [MultiplicationSide::Left, MultiplicationSide::Right] {
            let actions = [&wilson, &rectangle, &custom];
            let forces = actions.map(|a| {
                a.force(&TARGET, 0, side)
                    .unwrap()
                    .evaluate(&field, BETA)
                    .unwrap()
            });
            for rotation in generators(colors) {
                let h = rotation.generator(colors);
                let perturbed = |t| vary(&field, side, &rotation.at(colors, t));
                for (i, (action, force)) in actions.iter().zip(&forces).enumerate() {
                    let measured = central(|t| action.evaluate(&perturbed(t), BETA).unwrap());
                    let predicted = h.multiply(force).real_trace();
                    errors[i] = errors[i].max((predicted - measured).abs());
                }
                let measured = central_matrix(|t| path.evaluate(&perturbed(t)).unwrap());
                let predicted = path.derivative(&field, &TARGET, 0, &h, side).unwrap();
                errors[3] = errors[3].max(matrix_error(&predicted, &measured));
            }
        }
        eprintln!("SU({colors}) max errors [Wilson, rectangular, custom, path] = {errors:?}");
        assert!(
            errors.iter().all(|&e| e < 1e-10),
            "SU({colors}): {errors:?}"
        );
    }
}

#[test]
fn projection_clover_antisymmetry_and_covariance() {
    let field = test_field(3);
    let ordinary = field.links()[1].multiply(&field.links()[3]);
    let projected = project_su(&ordinary).unwrap();
    assert!(matrix_error(&projected, &projected.project()) < 2e-16);
    assert!(
        projected
            .entries()
            .iter()
            .any(|entry| entry[1].abs() > 1e-3)
    );
    let clover = clover_tensor(&field, &TARGET, 0, 1).unwrap();
    let reversed = clover_tensor(&field, &TARGET, 1, 0).unwrap().scale(-1.0);
    assert!(matrix_error(&clover, &reversed) < 4e-16);
    let rotations = generators(3);
    let gauges = [rotations[0].at(3, 0.41), rotations[3].at(3, -0.31)];
    let transformed = field
        .links()
        .iter()
        .enumerate()
        .map(|(i, link)| {
            let x = i / 2;
            let y = if i % 2 == 0 { x } else { 1 - x };
            gauges[x].multiply(link).multiply(&gauges[y].adjoint())
        })
        .collect();
    let transformed = GaugeField::new(SHAPE.to_vec(), transformed).unwrap();
    let covariant = clover_tensor(&transformed, &TARGET, 0, 1).unwrap();
    assert!(
        matrix_error(
            &covariant,
            &gauges[0].multiply(&clover).multiply(&gauges[0].adjoint())
        ) < 8e-16
    );
}

#[test]
fn rejects_invalid_geometry_values_and_unsupported_improvement() {
    let side = MultiplicationSide::Left;
    let field = test_field(2);
    let action = custom_action();
    assert!(matches!(
        LoopGaugeAction::wilson(vec![0, 1]),
        Err(GaugeError::InvalidShape)
    ));
    assert!(matches!(
        LoopGaugeAction::new(vec![2], vec![(vec![1], q(1, 1))]),
        Err(GaugeError::OpenLoop(0))
    ));
    let invalid = BigRational::new_raw(0.into(), 0.into());
    assert!(matches!(
        LoopGaugeAction::rectangular(SHAPE.to_vec(), q(1, 1), invalid),
        Err(GaugeError::InvalidCoefficient)
    ));
    assert!(matches!(
        LinkPath::new(vec![0], &[i32::MIN]),
        Err(GaugeError::InvalidDirection(_))
    ));
    let nonplanar = GaugeAction::custom(q(0, 1), q(0, 1), q(1, 24), q(1, 24)).unwrap();
    assert!(matches!(
        LoopGaugeAction::from_improvement(SHAPE.to_vec(), &nonplanar),
        Err(GaugeError::UnsupportedImprovement)
    ));
    assert!(matches!(
        action.evaluate(&field, f64::INFINITY),
        Err(GaugeError::NonFiniteBeta)
    ));
    assert!(matches!(
        action.force(&TARGET, 2, side),
        Err(GaugeError::InvalidAxis { .. })
    ));
    assert!(matches!(
        clover_tensor(&field, &TARGET, 1, 1),
        Err(GaugeError::DegeneratePlane)
    ));
    let path = LinkPath::new(vec![0, 0], &[]).unwrap();
    assert_eq!(path.evaluate(&field).unwrap(), GaugeMatrix::identity(2));
    assert_eq!(
        path.derivative(&field, &TARGET, 0, &GaugeMatrix::identity(2), side),
        Err(GaugeError::Generator)
    );
    let force = action.force(&TARGET, 0, side).unwrap();
    for name in ["while", "f{x}", "", "size_t", "0force", "gen"] {
        assert!(matches!(
            force.to_c(2, name),
            Err(GaugeError::KernelName(_))
        ));
    }
    assert!(matches!(
        force.to_rust(usize::MAX, "valid"),
        Err(GaugeError::KernelSize)
    ));
}

fn custom_action() -> LoopGaugeAction {
    LoopGaugeAction::new(
        SHAPE.to_vec(),
        vec![(WORD.to_vec(), q(-2, 7)), (vec![1], q(1, 5))],
    )
    .unwrap()
}

fn q(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

fn test_field(colors: usize) -> GaugeField {
    let basis = generators(colors);
    let links = (0..4)
        .map(|i| {
            basis
                .iter()
                .enumerate()
                .fold(GaugeMatrix::identity(colors), |u, (j, h)| {
                    let angle = ((i + 1) as f64 * 2.31 + (j + 1) as f64 * 1.17).sin() * 0.63;
                    u.multiply(&h.at(colors, angle))
                })
        })
        .collect();
    GaugeField::new(SHAPE.to_vec(), links).unwrap()
}

fn vary(field: &GaugeField, side: MultiplicationSide, variation: &GaugeMatrix) -> GaugeField {
    let mut links = field.links().to_vec();
    links[0] = match side {
        MultiplicationSide::Left => variation.multiply(&links[0]),
        MultiplicationSide::Right => links[0].multiply(variation),
    };
    GaugeField::new(field.shape().to_vec(), links).unwrap()
}

fn central(f: impl Fn(f64) -> f64) -> f64 {
    central_weights()
        .iter()
        .map(|&(h, c)| c * (f(h) - f(-h)))
        .sum()
}

fn central_matrix(f: impl Fn(f64) -> GaugeMatrix) -> GaugeMatrix {
    let mut derivative = GaugeMatrix::zero(f(0.0).colors());
    for (h, c) in central_weights() {
        let mut difference = f(h);
        difference.add_scaled(&f(-h), -1.0);
        derivative.add_scaled(&difference, c);
    }
    derivative
}

fn central_weights() -> [(f64, f64); 4] {
    // Eighth-order centered stencil with h large enough to control cancellation.
    let h = 0.005;
    let coefficients = [672.0, -168.0, 32.0, -3.0];
    std::array::from_fn(|k| ((k + 1) as f64 * h, coefficients[k] / (840.0 * h)))
}

fn matrix_error(a: &GaugeMatrix, b: &GaugeMatrix) -> f64 {
    a.entries()
        .iter()
        .zip(b.entries())
        .map(|(&[a, b], &[x, y])| (a - x).hypot(b - y))
        .fold(0.0, f64::max)
}

fn generators(n: usize) -> Vec<Rotation> {
    let mut out = Vec::new();
    for a in 0..n {
        for b in a + 1..n {
            out.extend([Rotation::Real(a, b), Rotation::Imaginary(a, b)]);
        }
        if a + 1 < n {
            out.push(Rotation::Diagonal(a, a + 1));
        }
    }
    out
}

enum Rotation {
    Real(usize, usize),
    Imaginary(usize, usize),
    Diagonal(usize, usize),
}

impl Rotation {
    fn at(&self, n: usize, t: f64) -> GaugeMatrix {
        let (s, c) = t.sin_cos();
        self.block(n, s, c, 1.0)
    }

    fn generator(&self, n: usize) -> GaugeMatrix {
        self.block(n, 1.0, 0.0, 0.0)
    }

    fn block(&self, n: usize, s: f64, c: f64, identity: f64) -> GaugeMatrix {
        let mut entries = vec![[0.0; 2]; n * n];
        for i in 0..n {
            entries[i * (n + 1)] = [identity, 0.0];
        }
        let (&a, &b) = match self {
            Self::Real(a, b) | Self::Imaginary(a, b) | Self::Diagonal(a, b) => (a, b),
        };
        entries[a * (n + 1)] = [c, 0.0];
        entries[b * (n + 1)] = [c, 0.0];
        match self {
            Self::Real(..) => {
                entries[a * n + b] = [s, 0.0];
                entries[b * n + a] = [-s, 0.0];
            }
            Self::Imaginary(..) => {
                entries[a * n + b] = [0.0, s];
                entries[b * n + a] = [0.0, s];
            }
            Self::Diagonal(..) => {
                entries[a * (n + 1)] = [c, s];
                entries[b * (n + 1)] = [c, -s];
            }
        }
        GaugeMatrix::new(n, entries).unwrap()
    }
}

#[cfg(unix)]
mod generated;
