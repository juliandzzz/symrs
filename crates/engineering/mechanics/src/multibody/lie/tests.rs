//! Exercise the public stage layout, not the symbolic intermediates.

use std::array::from_fn;
use std::f64::consts::PI;

use symrs::math::{BinaryPrecision, HighPrecisionReal as Real};
use symrs::{Expr, Symbol, numerics::eval_engine::stage::StageProgram};

use super::LieGroup;

const GROUPS: [LieGroup; 3] = [LieGroup::So3, LieGroup::Se3, LieGroup::UnitQuaternion];

fn eval(kernel: &StageProgram, input: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; kernel.output_len()];
    kernel.evaluate(input, &mut out).unwrap();
    out
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 4e-14 * (1.0 + expected.abs()),
        "{actual:e} != {expected:e}"
    );
}

#[test]
fn all_principal_charts_and_quaternion_hemispheres_round_trip() {
    for group in GROUPS {
        let n = group.tangent_dimension();
        let m = group.storage_dimension();
        let exp = group.exp(1).unwrap();
        let log = group.log(1).unwrap();
        for index in 0..3 {
            for angle in [
                0.0,
                1e-12,
                1e-6,
                0.125,
                0.25,
                0.375,
                0.5,
                1.0,
                PI - 1e-4,
                PI,
                4.0,
            ] {
                let mut xi = [0.0, 0.0, 0.0, 0.7, -0.5, 0.1];
                xi[index] = -angle;
                let values = eval(&exp, &xi[..n]);
                let mut state = values[..m].to_vec();
                if group == LieGroup::UnitQuaternion {
                    state.iter_mut().for_each(|x| *x = -*x);
                }
                let recovered = eval(&log, &state);
                if angle < PI {
                    for i in 0..n {
                        close(recovered[i], xi[i]);
                    }
                } else {
                    close(recovered[index].abs(), 2.0 * PI - angle);
                    let repeated = eval(&exp, &recovered[..n]);
                    let sign = if group == LieGroup::UnitQuaternion && angle > PI {
                        -1.0
                    } else {
                        1.0
                    };
                    for i in 0..m {
                        close(sign * repeated[i], values[i]);
                    }
                }
            }
        }
    }
}

#[test]
fn mapped_screw_motion_keeps_one_branchless_body_and_matches_native() {
    let group = LieGroup::Se3;
    let stages = 4096;
    let angles: Vec<_> = (0..stages)
        .map(|i| match i {
            0 => 0.,
            1 => 1e-12,
            2 => 1e-6,
            3 => 1.,
            4 => PI - 1e-4,
            _ => PI * (2. * i as f64 / stages as f64 - 1.),
        })
        .collect();
    let input: Vec<_> = angles
        .iter()
        .flat_map(|&t| [0., 0., t, 0.7 * t, 0.2 * t, -0.1 * t])
        .collect();
    let exp = group.exp(stages).unwrap();
    let log = group.log(stages).unwrap();
    assert_eq!(
        exp.instruction_count(),
        group.exp(1).unwrap().instruction_count()
    );
    assert_eq!(
        log.instruction_count(),
        group.log(1).unwrap().instruction_count()
    );
    let poses = eval(&exp, &input);
    let mut states = Vec::new();
    for (&angle, pose) in angles.iter().zip(poses.as_chunks::<48>().0) {
        let (s, c) = angle.sin_cos();
        close(pose[9], 0.7 * s - 0.2 * (1. - c));
        close(pose[10], 0.2 * s + 0.7 * (1. - c));
        close(pose[11], -0.1 * angle);
        states.extend_from_slice(&pose[..12]);
    }
    let coordinates = eval(&log, &states);
    for (row, xi) in coordinates
        .as_chunks::<42>()
        .0
        .iter()
        .zip(input.as_chunks::<6>().0)
    {
        for j in 0..6 {
            close(row[j], xi[j]);
        }
    }
    for (kernel, inputs, outputs) in [(&exp, input, poses), (&log, states, coordinates)] {
        let c = kernel.emit_c("screw").unwrap();
        let rust = kernel.emit_rust("screw").unwrap();
        assert!(!c.contains("if") && !c.contains('?'));
        assert!(!rust.split_once("for ").unwrap().1.contains("if "));
        #[cfg(unix)]
        {
            let native = kernel.native().unwrap();
            let mut actual = vec![f64::NAN; outputs.len()];
            native.evaluate(&inputs, &mut actual).unwrap();
            for (a, b) in actual.into_iter().zip(outputs) {
                close(a, b);
            }
        }
    }
}

#[test]
fn invalid_buffers_coordinates_and_cancellation_are_rejected() {
    let group = LieGroup::UnitQuaternion;
    assert!(group.exp(usize::MAX).is_err());
    assert!(group.linearize(&[], &[], 1).is_err());
    let log = group.log(1).unwrap();
    let mut out = [0.; 12];
    assert!(log.evaluate(&[0.; 4], &mut out).is_err());
    assert!(log.evaluate(&[1., 0., 0.], &mut out).is_err());
    let stop = symrs::CancellationToken::new();
    stop.cancel();
    assert!(symrs::with_cancellation(&stop, || group.exp(1024)).is_err());
}

// Test-only, fixed-point oracle. It uses neither the Rodrigues coefficients nor
// a production Exp/Log, including for the ±h samples of the finite difference.
type Pose = [[Real; 4]; 4];
type Tangent = [Real; 6];

fn real(x: f64) -> Real {
    Real::from_f64(x, BinaryPrecision::new(224).unwrap()).unwrap()
}

fn inner<const N: usize>(v: &[Real; N], u: &[Real; N]) -> Real {
    v.iter().zip(u).fold(real(0.), |s, (a, b)| {
        s.checked_add(&a.checked_mul(b).unwrap()).unwrap()
    })
}

fn product(a: &Pose, b: &Pose) -> Pose {
    let transpose: Pose = from_fn(|j| from_fn(|i| b[i][j].clone()));
    from_fn(|i| from_fn(|j| inner(&a[i], &transpose[j])))
}

// Direct 4×4 matrix exponential, summing until the scaled term rounds to zero.
fn matrix_exp(x: &Tangent) -> Pose {
    let mut algebra = from_fn(|_| from_fn(|_| real(0.)));
    for i in 0..3 {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        algebra[j][k] = x[i].negated();
        algebra[k][j] = x[i].clone();
        algebra[i][3] = x[i + 3].clone();
    }
    let mut term: Pose = from_fn(|i| from_fn(|j| real(f64::from(i == j))));
    let mut sum = term.clone();
    for n in 1.. {
        let divisor = real(f64::from(n));
        term = product(&term, &algebra).map(|row| row.map(|a| a.checked_div(&divisor).unwrap()));
        if term.iter().flatten().all(Real::is_zero) {
            break;
        }
        for (x, y) in sum.iter_mut().flatten().zip(term.iter().flatten()) {
            *x = x.checked_add(y).unwrap();
        }
    }
    sum
}

// Recover screw components parallel and perpendicular to the rotation axis.
fn matrix_log(g: &Pose) -> Tangent {
    let v: [Real; 3] = from_fn(|i| {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        g[k][j].checked_sub(&g[j][k]).unwrap()
    });
    let t: [Real; 3] = from_fn(|i| g[i][3].clone());
    let twice_sin = inner(&v, &v).sqrt().unwrap();
    if twice_sin.is_zero() {
        return from_fn(|i| if i < 3 { real(0.) } else { t[i - 3].clone() });
    }
    let twice_cos = (0..3).fold(real(-1.), |x, i| x.checked_add(&g[i][i]).unwrap());
    let theta = twice_sin.atan2(&twice_cos).unwrap();
    let half = theta.checked_mul(&real(0.5)).unwrap();
    let gain = half
        .checked_mul(&half.cos().unwrap())
        .unwrap()
        .checked_div(&half.sin().unwrap())
        .unwrap();
    let axis = v.map(|x| x.checked_div(&twice_sin).unwrap());
    let distance = inner(&axis, &t);
    let mut out: Tangent = from_fn(|_| real(0.));
    for i in 0..3 {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        let axial = axis[i].checked_mul(&distance).unwrap();
        let transverse = t[i].checked_sub(&axial).unwrap();
        let cross = axis[j]
            .checked_mul(&t[k])
            .unwrap()
            .checked_sub(&axis[k].checked_mul(&t[j]).unwrap())
            .unwrap();
        out[i] = axis[i].checked_mul(&theta).unwrap();
        out[3 + i] = axial
            .checked_add(&gain.checked_mul(&transverse).unwrap())
            .unwrap()
            .checked_sub(&half.checked_mul(&cross).unwrap())
            .unwrap();
    }
    out
}

fn quaternion(x: &Tangent) -> [Real; 4] {
    let v: [Real; 3] = from_fn(|i| x[i].clone());
    let theta = inner(&v, &v).sqrt().unwrap();
    let half = theta.checked_mul(&real(0.5)).unwrap();
    from_fn(|i| {
        if i == 0 {
            return half.cos().unwrap();
        }
        if theta.is_zero() {
            return real(0.);
        }
        v[i - 1]
            .checked_mul(&half.sin().unwrap())
            .unwrap()
            .checked_div(&theta)
            .unwrap()
    })
}

fn storage(group: LieGroup, g: &Pose, q: &[Real; 4]) -> Vec<f64> {
    let mut values = Vec::new();
    if group == LieGroup::UnitQuaternion {
        values.extend(q);
    } else {
        for row in &g[..3] {
            values.extend(&row[..3]);
        }
        if group == LieGroup::Se3 {
            values.extend(g[..3].iter().map(|row| &row[3]));
        }
    }
    values
        .into_iter()
        .map(|x: &Real| x.to_f64().unwrap())
        .collect()
}

fn diff(plus: &Real, minus: &Real, h: &Real) -> Real {
    plus.checked_sub(minus)
        .unwrap()
        .checked_div(&h.checked_add(h).unwrap())
        .unwrap()
}

fn reference_columns(x: &Tangent, g: &Pose, j: usize) -> ([f64; 6], [f64; 6], Pose, [Real; 4]) {
    let h = real(1e-18);
    let samples = [h.clone(), h.negated()].map(|step| {
        let mut shifted = x.clone();
        shifted[j] = shifted[j].checked_add(&step).unwrap();
        let mut increment = from_fn(|_| real(0.));
        increment[j] = step;
        (
            matrix_exp(&shifted),
            quaternion(&shifted),
            matrix_log(&product(g, &matrix_exp(&increment))),
        )
    });
    let [(gp, qp, lp), (gm, qm, lm)] = samples;
    let dg: Pose = from_fn(|i| from_fn(|k| diff(&gp[i][k], &gm[i][k], &h)));
    let dq = from_fn(|i| diff(&qp[i], &qm[i], &h));
    let body = product(&from_fn(|i| from_fn(|k| g[k][i].clone())), &dg);
    let dexp = from_fn(|i| {
        let x = if i < 3 {
            &body[(i + 2) % 3][(i + 1) % 3]
        } else {
            &body[i - 3][3]
        };
        x.to_f64().unwrap()
    });
    let dlog = from_fn(|i| diff(&lp[i], &lm[i], &h).to_f64().unwrap());
    (dexp, dlog, dg, dq)
}

#[test]
fn right_maps_and_residual_lifts_match_224_bit_centered_differences() {
    let kernels = GROUPS.map(|group| {
        let m = group.storage_dimension();
        let vars: Vec<_> = (0..=m).map(|i| Symbol::new(format!("x{i}"))).collect();
        let mut residuals: Vec<_> = vars[..m].iter().map(|v| Expr::symbol(v.name())).collect();
        residuals
            .push(&residuals[0] * &residuals[m - 1] + Expr::symbol(vars[m].name()) * &residuals[1]);
        residuals.push(Expr::integer(7));
        (
            group,
            group.exp(1).unwrap(),
            group.log(1).unwrap(),
            group.linearize(&vars, &residuals, 1).unwrap(),
        )
    });
    for angle in [0., 1e-12, 1e-6, 0.18, 0.375, 1., PI - 1e-4] {
        let xi = [
            -2. * angle / 7.,
            3. * angle / 7.,
            -6. * angle / 7.,
            2.4,
            -1.7,
            -0.6,
        ];
        let x = xi.map(real);
        let g = matrix_exp(&x);
        let q = quaternion(&x);
        let columns: [_; 6] = from_fn(|j| reference_columns(&x, &g, j));
        for (group, exp, log, lift) in &kernels {
            let m = group.storage_dimension();
            let n = group.tangent_dimension();
            let mut state = storage(*group, &g, &q);
            let forward = eval(exp, &xi[..n]);
            let reverse = eval(log, &state);
            state.push(2.5);
            let projected = eval(lift, &state);
            for i in 0..m {
                close(forward[i], state[i]);
            }
            for i in 0..n {
                close(reverse[i], xi[i]);
            }
            close(projected[m], state[0] * state[m - 1] + 2.5 * state[1]);
            close(projected[m + 1], 7.);
            for (j, (dexp, dlog, dg, dq)) in columns.iter().take(n).enumerate() {
                for i in 0..n {
                    close(forward[m + i * n + j], dexp[i]);
                    close(reverse[n + i * n + j], dlog[i]);
                }
                // The lift maps body velocities back into ambient matrix/quaternion rates.
                let mut expected = storage(*group, dg, dq);
                expected.push(
                    expected[0] * state[m - 1] + state[0] * expected[m - 1] + 2.5 * expected[1],
                );
                expected.push(0.);
                for (i, rate) in expected.into_iter().enumerate() {
                    let row = m + 2 + i * n;
                    close((0..n).map(|k| projected[row + k] * dexp[k]).sum(), rate);
                }
            }
        }
    }
}
