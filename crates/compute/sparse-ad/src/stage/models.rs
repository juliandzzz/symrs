//! Small control models for stage-versus-flat differential and scaling tests.

use symrs_core::{Expr, Symbol};

use super::{StageArray, StageInput};

pub(super) struct Model {
    pub(super) variables: Vec<Symbol>,
    pub(super) residuals: StageArray,
    pub(super) lagrangian: StageArray,
    states: usize,
    width: usize,
}

impl Model {
    /// Kinematic bicycle, quadratic longitudinal drag, 50 ms Euler step.
    pub(super) fn race_car() -> Self {
        Self::new(4, 2, |x, u, next| {
            let slip = scale(1, 2, u[1].clone());
            let heading = Expr::add([x[2].clone(), slip.clone()]);
            let speed = &x[3];
            let longitudinal = Expr::mul([speed.clone(), Expr::apply("cos", [slip.clone()])]);
            let rhs = [
                Expr::mul([speed.clone(), Expr::apply("cos", [heading.clone()])]),
                Expr::mul([speed.clone(), Expr::apply("sin", [heading])]),
                scale(4, 5, Expr::mul([speed.clone(), Expr::apply("sin", [slip])])),
                Expr::add([u[0].clone(), scale(-1, 20, square(&longitudinal))]),
            ];
            defects(x, &rhs, next)
        })
    }

    /// Pendulum with a smooth learned acceleration: a dense 3 -> 3 -> 1
    /// sine network. Weights are fixed rationals; the torque is a decision.
    pub(super) fn neural_mpc() -> Self {
        Self::new(2, 1, |x, u, next| {
            let weights = |rows: &[[i32; 3]]| {
                StageArray::from_rows(
                    rows.iter()
                        .map(|row| row.iter().map(|&v| Expr::rational(v, 5).unwrap()).collect())
                        .collect(),
                )
                .unwrap()
            };
            let state = column(x.iter().chain(u).cloned().collect());
            let hidden = weights(&[[2, 1, -1], [-3, 1, 2], [1, 2, 4]])
                .matmul(&state)
                .unwrap()
                .apply("sin");
            let output = weights(&[[-5, 2, 1]]).matmul(&hidden).unwrap();
            let acceleration = output.expressions().unwrap().remove(0);
            defects(x, &[x[1].clone(), acceleration], next)
        })
    }

    /// Three planar vehicles with velocity commands and a discrete barrier
    /// h(next) - 0.8 h(current) >= 0 for each pair, h = squared distance - 1.
    pub(super) fn unbumpercars() -> Self {
        Self::new(6, 6, |x, u, next| {
            let mut rows = defects(x, u, next);
            for i in [0, 2, 4] {
                for j in (0..i).step_by(2) {
                    let barrier = |z: &[Expr]| {
                        Expr::add([
                            square(&difference(&z[i], &z[j])),
                            square(&difference(&z[i + 1], &z[j + 1])),
                            Expr::integer(-1),
                        ])
                    };
                    rows.push(Expr::add([barrier(next), scale(-4, 5, barrier(x))]));
                }
            }
            rows
        })
    }

    pub(super) fn local_decisions(&self) -> &[Symbol] {
        &self.variables[..self.width + self.states]
    }

    pub(super) fn layout(&self, n: usize) -> (Vec<StageInput>, usize) {
        let decisions = self.width * n + self.states;
        let mut inputs = (0..self.local_decisions().len())
            .map(|offset| StageInput {
                offset,
                stride: self.width,
            })
            .collect::<Vec<_>>();
        let stride = self.residuals.shape().0;
        inputs.extend((0..stride).map(|i| StageInput {
            offset: decisions + i,
            stride,
        }));
        (inputs, decisions)
    }

    fn new(
        states: usize,
        controls: usize,
        build: impl FnOnce(&[Expr], &[Expr], &[Expr]) -> Vec<Expr>,
    ) -> Self {
        let width = states + controls;
        let mut variables: Vec<_> = (0..width + states)
            .map(|i| Symbol::new(format!("v{i:02}")))
            .collect();
        let local: Vec<_> = variables.iter().map(|v| Expr::symbol(v.name())).collect();
        let rows = build(&local[..states], &local[states..width], &local[width..]);
        let multipliers: Vec<_> = (0..rows.len())
            .map(|i| Symbol::new(format!("lam{i:02}")))
            .collect();
        let weighted = rows
            .iter()
            .zip(&multipliers)
            .map(|(r, w)| Expr::mul([Expr::symbol(w.name()), r.clone()]));
        let tracking = local[..width].iter().map(square);
        let cost = Expr::add(tracking.chain(weighted));
        variables.extend(multipliers);
        Self {
            variables,
            residuals: column(rows),
            lagrangian: column(vec![cost]),
            states,
            width,
        }
    }
}

fn column(entries: Vec<Expr>) -> StageArray {
    StageArray::from_rows(entries.into_iter().map(|e| vec![e]).collect()).unwrap()
}

fn defects(x: &[Expr], rhs: &[Expr], next: &[Expr]) -> Vec<Expr> {
    (0..x.len())
        .map(|i| Expr::add([difference(&x[i], &next[i]), scale(1, 20, rhs[i].clone())]))
        .collect()
}

fn difference(a: &Expr, b: &Expr) -> Expr {
    Expr::add([a.clone(), scale(-1, 1, b.clone())])
}

fn scale(num: i32, den: i32, x: Expr) -> Expr {
    Expr::mul([Expr::rational(num, den).unwrap(), x])
}

fn square(x: &Expr) -> Expr {
    Expr::pow(x.clone(), 2).unwrap()
}
