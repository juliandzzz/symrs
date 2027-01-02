//! End-to-end exact and compiled assembly, boundary and scaling contracts.

use super::*;
use num_rational::BigRational;
use symrs::discretize::fem::weak::{
    Field::{Partial, Value},
    Lagrange::{self, P1, P2},
    WeakForm,
};
use symrs::discretize::stencil::{CenteredAccuracy, GridStencil};
use symrs_core::{Expr, Symbol};

fn diffusion(d: usize) -> WeakForm {
    WeakForm {
        components: 1,
        bilinear: (0..d)
            .map(|k| (Partial(0, k), Partial(0, k), Expr::integer(1)))
            .collect(),
        linear: vec![],
    }
}

fn interval(n: usize, order: Lagrange) -> SimplexMesh {
    let vertices: Vec<_> = (0..=n).map(|i| vec![i as f64 / n as f64]).collect();
    let cells: Vec<_> = (0..n).map(|i| vec![i, i + 1]).collect();
    SimplexMesh::new(order, &vertices, &cells).unwrap()
}

fn assert_symmetric(system: &LinearSystem) {
    let (p, a) = system.jacobian();
    assert_eq!(p.column_indices().len(), a.len());
    for i in 0..p.rows() {
        for (k, &j) in p.row(i).iter().enumerate() {
            let transpose = p.row(j).binary_search(&i).unwrap();
            assert_eq!(
                a[p.row_offsets()[i] + k],
                a[p.row_offsets()[j] + transpose],
                "asymmetry at ({i},{j})"
            );
        }
    }
}

#[test]
fn exact_scatter_parameters_and_residual_agree_on_nonuniform_reversed_mesh() {
    let x = [Symbol::new("x")];
    let k = Expr::symbol("k");
    let mut form = diffusion(1);
    form.bilinear[0].2 = k.clone();
    form.linear.push((Value(0), Expr::symbol("x")));
    let cells = [vec![0, 1], vec![2, 1]];
    let vertices = [0, 1, 3].map(|v| vec![Expr::integer(v)]);
    let (matrix, b) = assemble_symbolic(P1, &x, &form, &vertices, &cells).unwrap();
    assert_eq!(matrix.stored_entries(), 7);
    assert_eq!(
        matrix.entry(1, 1).unwrap(),
        &k * Expr::rational(3, 2).unwrap()
    );
    assert_eq!(matrix.entry(1, 2).unwrap(), matrix.entry(2, 1).unwrap());
    assert_eq!(
        b,
        [
            Expr::rational(1, 6).unwrap(),
            Expr::integer(2),
            Expr::rational(7, 3).unwrap()
        ]
    );
    let mesh = SimplexMesh::new(P1, &[vec![0.0], vec![1.0], vec![3.0]], &cells).unwrap();
    let plan = FemAssembly::compile(&mesh, &x, &form).unwrap();
    assert_eq!(plan.parameters(), [Symbol::new("k")]);
    assert!(plan.assemble(&[], &[], &[]).is_err());
    for conductivity in [1.0, 2.0, 4.0] {
        let system = plan.assemble(&[conductivity], &[(0, 3.0)], &[]).unwrap();
        assert_symmetric(&system);
        assert_eq!(system.jacobian().0.row_offsets(), [0, 1, 3, 5]);
        assert_eq!(system.jacobian().0.column_indices(), [0, 1, 2, 1, 2]);
        let r = system.residual(&[3.0, 4.0, 6.0]).unwrap();
        assert_eq!(r[0], 0.0);
        assert!((r[1] + 2.0).abs() < 1e-12);
        assert!((r[2] - (conductivity - 7.0 / 3.0)).abs() < 1e-12);
    }
}

#[test]
fn p2_shared_edges_and_exact_boundary_moments() {
    let vertices = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]].map(Vec::from);
    let mesh = SimplexMesh::new(P2, &vertices, &[vec![0, 1, 2], vec![3, 2, 1]]).unwrap();
    assert_eq!(mesh.nodes().len(), 9);
    assert_eq!(mesh.cells()[0][5], mesh.cells()[1][5]);
    let plan = FemAssembly::compile(&mesh, &["x", "y"].map(Symbol::new), &diffusion(2)).unwrap();
    let flux = |vertices| Neumann {
        vertices,
        component: 0,
        flux: 6.0,
    };
    let system = plan.assemble(&[], &[], &[flux(vec![1, 0])]).unwrap();
    assert_eq!(system.rhs(), [1., 1., 0., 0., 4., 0., 0., 0., 0.]);
    assert_symmetric(&system);
    for face in [vec![1, 2], vec![0, 3], vec![0, 0]] {
        assert!(plan.assemble(&[], &[], &[flux(face)]).is_err());
    }
    let xyz = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(Vec::from);
    let tetra = SimplexMesh::new(P2, &xyz, &[vec![0, 2, 1, 3]]).unwrap();
    let plan =
        FemAssembly::compile(&tetra, &["x", "y", "z"].map(Symbol::new), &diffusion(3)).unwrap();
    let system = plan.assemble(&[], &[], &[flux(vec![2, 1, 0])]).unwrap();
    assert_eq!(system.rhs(), [0., 0., 0., 0., 1., 1., 0., 1., 0., 0.]);
    assert_symmetric(&system);
    let ones = system.residual(&[1.; 10]).unwrap();
    assert!(
        ones.iter()
            .zip(system.rhs())
            .all(|(r, b)| (r + b).abs() < 1e-13)
    );
}

#[test]
fn kernel_size_is_mesh_independent_with_linear_csr_growth() {
    let mut instructions = None;
    for n in [256, 4096, 100_100] {
        let mesh = interval(n, P1);
        let plan = FemAssembly::compile(&mesh, &[Symbol::new("x")], &diffusion(1)).unwrap();
        let count = plan.kernel().instruction_count();
        assert_eq!(*instructions.get_or_insert(count), count);
        let system = plan.assemble(&[], &[], &[]).unwrap();
        assert_eq!(system.jacobian().1.len(), 3 * n + 1);
        assert_symmetric(&system);
        assert!(
            system
                .residual(&vec![1.; n + 1])
                .unwrap()
                .iter()
                .all(|r| r.abs() < 1e-9)
        );
    }
}

#[test]
fn cartesian_periodic_laplacian_converges_at_fourth_order() {
    use std::f64::consts::TAU;
    let mut previous = None;
    for n in [16usize, 32, 64] {
        let shape = [n, 2 * n];
        let spacing = shape.map(|k| BigRational::new(1.into(), k.into()));
        let lap = GridStencil::laplacian(&spacing, CenteredAccuracy::Fourth).unwrap();
        let mut u = Vec::new();
        for i in 0..n {
            for j in 0..2 * n {
                u.push((TAU * i as f64 / n as f64).cos() * (TAU * j as f64 / (2 * n) as f64).sin());
            }
        }
        let rhs: Vec<_> = u.iter().map(|value| -2.0 * TAU * TAU * value).collect();
        let system = assemble_stencil(&lap, &shape, &rhs, GridBoundary::Periodic, &[]).unwrap();
        assert_symmetric(&system);
        assert_eq!(system.jacobian().1.len(), 9 * u.len());
        let error = system
            .residual(&u)
            .unwrap()
            .iter()
            .map(|x| x.abs())
            .fold(0., f64::max);
        check_order(&mut previous, error, 16.0);
        assert!(matches!(
            assemble_stencil(&lap, &[usize::MAX, 2], &[], GridBoundary::Periodic, &[]),
            Err(AssemblyError::Size)
        ));
    }
}

#[test]
fn stencil_rows_merge_periodic_aliases_and_apply_boundary_data() {
    use GridBoundary::*;
    let h = BigRational::new(1.into(), 4.into());
    let lap = GridStencil::laplacian(&[h], CenteredAccuracy::Second).unwrap();
    let system = assemble_stencil(&lap, &[5], &[2.; 5], Dirichlet, &[(0, 0.), (4, 1.)]).unwrap();
    assert_symmetric(&system);
    assert_eq!(
        system
            .residual(&[0., 1. / 16., 0.25, 9. / 16., 1.])
            .unwrap(),
        [0.; 5]
    );
    assert!(assemble_stencil(&lap, &[5], &[0.; 5], Dirichlet, &[]).is_err());
    let periodic = assemble_stencil(&lap, &[2], &[0.; 2], Periodic, &[]).unwrap();
    assert_eq!(periodic.jacobian().1, [-32., 32., 32., -32.]);
    let even = assemble_stencil(&lap, &[5], &[0.; 5], HomogeneousNeumann, &[]).unwrap();
    assert_eq!(even.residual(&[1.; 5]).unwrap(), [0.; 5]);
    assert_eq!(
        even.residual(&[0., 1., 1., 1., 0.]).unwrap(),
        [32., -16., 0., -16., 32.]
    );
}

#[test]
fn assembly_rejects_bad_geometry_constraints_and_cancelled_work() {
    let x = [Symbol::new("x")];
    let form = diffusion(1);
    let singular = SimplexMesh::new(P1, &[vec![0.], vec![0.]], &[vec![0, 1]]).unwrap();
    assert!(
        FemAssembly::compile(&singular, &x, &form)
            .unwrap()
            .assemble(&[], &[], &[])
            .is_err()
    );
    let mesh = interval(4, P1);
    let plan = FemAssembly::compile(&mesh, &x, &form).unwrap();
    for bc in [vec![(0, 1.), (0, 0.)], vec![(5, 1.)], vec![(1, f64::NAN)]] {
        assert!(plan.assemble(&[], &bc, &[]).is_err());
    }
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    let result = symrs_core::with_cancellation(&token, || plan.assemble(&[], &[], &[]));
    assert!(matches!(result, Err(AssemblyError::Cancelled(_))));
}

#[test]
fn poisson_and_helmholtz_converge_at_the_h1_order_of_the_basis() {
    let x = Expr::symbol("x");
    let mut poisson = diffusion(1);
    // −u″ = −2, u(0)=1, u′(1)=4; u=1+2x+x².
    poisson.linear.push((Value(0), Expr::integer(-2)));
    let mut helmholtz = diffusion(1);
    // −u″−2u = −2−10x−2x³, u(0)=1, u(1)=4; u=1+2x+x³.
    helmholtz
        .bilinear
        .push((Value(0), Value(0), Expr::integer(-2)));
    helmholtz.linear.push((
        Value(0),
        Expr::integer(-2) - 10 * &x - 2 * x.pow_i64(3).unwrap(),
    ));
    for (form, order, ratio) in [(poisson, P1, 2.0), (helmholtz, P2, 4.0)] {
        let mut previous = None;
        for n in [8, 16, 32, 64] {
            let mesh = interval(n, order);
            let plan = FemAssembly::compile(&mesh, &[Symbol::new("x")], &form).unwrap();
            let system = match order {
                P1 => plan.assemble(
                    &[],
                    &[(0, 1.)],
                    &[Neumann {
                        vertices: vec![n],
                        component: 0,
                        flux: 4.,
                    }],
                ),
                P2 => plan.assemble(&[], &[(0, 1.), (n, 4.)], &[]),
            }
            .unwrap();
            let u = solve_spd(&system);
            let h = 1.0 / n as f64;
            let mut error = 0.;
            // Independent three-point Gauss rule integrates squared derivative error.
            let gauss = 0.6_f64.sqrt();
            for (i, cell) in mesh.cells().iter().enumerate() {
                let (l, r) = (u[cell[0]], u[cell[1]]);
                for (xi, w) in [(-gauss, 5. / 9.), (0., 8. / 9.), (gauss, 5. / 9.)] {
                    let x = (i as f64 + 0.5 * (1. + xi)) * h;
                    let e = match order {
                        P1 => (r - l) / h - (2. + 2. * x),
                        P2 => (r - l + 2. * xi * (l + r - 2. * u[cell[2]])) / h - (2. + 3. * x * x),
                    };
                    error += 0.5 * h * w * e * e;
                }
            }
            check_order(&mut previous, error.sqrt(), ratio);
        }
    }
}

#[test]
fn plane_elasticity_converges_with_mixed_components_and_nonzero_dirichlet() {
    // μ=1, λ=2. For u=(x²+xy,2y²−xy), Δu=(2,4), ∇div u=(1,5).
    let mut form = WeakForm {
        components: 2,
        bilinear: vec![],
        linear: vec![
            (Value(0), Expr::integer(-5)),
            (Value(1), Expr::integer(-19)),
        ],
    };
    for i in 0..2 {
        for j in 0..2 {
            form.bilinear.extend([
                (Partial(i, i), Partial(j, j), Expr::integer(2)),
                (Partial(i, j), Partial(i, j), Expr::integer(1)),
                (Partial(i, j), Partial(j, i), Expr::integer(1)),
            ]);
        }
    }
    let mut previous = None;
    for n in [4usize, 8, 16, 32] {
        let h = 1. / n as f64;
        let mut vertices = Vec::new();
        let mut cells = Vec::new();
        let mut boundary = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                let (x, y) = (i as f64 * h, j as f64 * h);
                let a = vertices.len();
                vertices.push(vec![x, y]);
                if i == 0 || j == 0 || i == n || j == n {
                    boundary.extend([(2 * a, x * x + x * y), (2 * a + 1, 2. * y * y - x * y)]);
                }
                if i < n && j < n {
                    cells.extend([vec![a, a + 1, a + n + 1], vec![a + n + 2, a + n + 1, a + 1]]);
                }
            }
        }
        let mesh = SimplexMesh::new(P1, &vertices, &cells).unwrap();
        let plan = FemAssembly::compile(&mesh, &["x", "y"].map(Symbol::new), &form).unwrap();
        let system = plan.assemble(&[], &boundary, &[]).unwrap();
        let u = solve_spd(&system);
        let mut error = 0.;
        for cell in &cells {
            let a = cell[0];
            // These right triangles have legs parallel to the coordinate axes.
            let derivative = |c: usize, k: usize| {
                let b = cell[k + 1];
                (u[2 * b + c] - u[2 * a + c]) / (vertices[b][k] - vertices[a][k])
            };
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                let mid = |k: usize| 0.5 * (vertices[cell[i]][k] + vertices[cell[j]][k]);
                let (x, y) = (mid(0), mid(1));
                for (c, g) in [[2. * x + y, x], [-y, 4. * y - x]].iter().enumerate() {
                    for (k, &exact) in g.iter().enumerate() {
                        error += h * h / 6. * (derivative(c, k) - exact).powi(2);
                    }
                }
            }
        }
        check_order(&mut previous, error.sqrt(), 2.0);
    }
}

fn check_order(previous: &mut Option<f64>, error: f64, ratio: f64) {
    assert!(error.is_finite() && error > 0.0);
    if let Some(coarser) = previous.replace(error) {
        assert!(
            (coarser / error - ratio).abs() < 0.03 * ratio,
            "observed ratio {}, expected {ratio}",
            coarser / error
        );
    }
}

// Independent test-only CG; never use the trial solution to build a load.
fn solve_spd(system: &LinearSystem) -> Vec<f64> {
    assert_symmetric(system);
    let (p, a) = system.jacobian();
    let mut u = vec![0.; p.rows()];
    let mut residual = system.rhs().to_vec();
    let mut v = residual.clone();
    let mut av = vec![0.; v.len()];
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    let mut norm = dot(&residual, &residual);
    for _ in 0..2 * p.rows() {
        if norm < 1e-22 {
            break;
        }
        for (i, result) in av.iter_mut().enumerate() {
            *result = p
                .row(i)
                .iter()
                .zip(&a[p.row_offsets()[i]..])
                .map(|(&j, a)| v[j] * a)
                .sum();
        }
        let alpha = norm / dot(&v, &av);
        for i in 0..p.rows() {
            u[i] += alpha * v[i];
            residual[i] -= alpha * av[i];
        }
        let next = dot(&residual, &residual);
        for (vi, ri) in v.iter_mut().zip(&residual) {
            *vi = ri + *vi * (next / norm);
        }
        norm = next;
    }
    assert!(
        system
            .residual(&u)
            .unwrap()
            .iter()
            .all(|ri| ri.abs() < 1e-9)
    );
    u
}
