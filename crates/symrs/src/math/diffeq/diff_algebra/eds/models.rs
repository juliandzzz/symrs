//! Concrete polynomial EDS models for the Cartan test with two independent axes.

use crate::{Expr, Symbol};

use super::{ExteriorDifferentialSystem, PolynomialForm, Result};

/// Cauchy–Riemann equations on `(x, y, u, v)`, independent axes `(x, y)`.
pub fn cauchy_riemann() -> Result<ExteriorDifferentialSystem> {
    let forms = vec![
        PolynomialForm::new(
            2,
            [
                (vec![1, 2], Expr::integer(-1)),
                (vec![0, 3], Expr::integer(-1)),
            ],
        )?,
        PolynomialForm::new(
            2,
            [
                (vec![0, 2], Expr::integer(-1)),
                (vec![1, 3], Expr::integer(1)),
            ],
        )?,
    ];
    ExteriorDifferentialSystem::new(
        ["x", "y", "u", "v"].into_iter().map(Symbol::new).collect(),
        forms,
    )
}

/// Contact system for `u_t = u_xx` on `(x, t, u, p, q)`, with `p=u_x`, `q=u_t`.
pub fn heat() -> Result<ExteriorDifferentialSystem> {
    contact(PolynomialForm::new(
        2,
        [
            (vec![1, 3], Expr::integer(-1)),
            (vec![0, 1], -Expr::symbol("q")),
        ],
    )?)
}

/// Contact system for `u_tt = u_xx` on `(x, t, u, p, q)`, with `p=u_x`, `q=u_t`.
pub fn wave() -> Result<ExteriorDifferentialSystem> {
    contact(PolynomialForm::new(
        2,
        [
            (vec![1, 3], Expr::integer(-1)),
            (vec![0, 4], Expr::integer(-1)),
        ],
    )?)
}

/// Frobenius system `dz − x dx = 0` on `(x, y, z)`, independent axes `(x, y)`.
pub fn frobenius() -> Result<ExteriorDifferentialSystem> {
    let integrable = PolynomialForm::new(
        1,
        [(vec![2], Expr::integer(1)), (vec![0], -Expr::symbol("x"))],
    )?;
    ExteriorDifferentialSystem::new(
        ["x", "y", "z"].into_iter().map(Symbol::new).collect(),
        vec![integrable],
    )
}

fn contact(equation: PolynomialForm) -> Result<ExteriorDifferentialSystem> {
    let theta = PolynomialForm::new(
        1,
        [
            (vec![2], Expr::integer(1)),
            (vec![0], -Expr::symbol("p")),
            (vec![1], -Expr::symbol("q")),
        ],
    )?;
    ExteriorDifferentialSystem::new(
        ["x", "t", "u", "p", "q"]
            .into_iter()
            .map(Symbol::new)
            .collect(),
        vec![theta, equation],
    )
}
