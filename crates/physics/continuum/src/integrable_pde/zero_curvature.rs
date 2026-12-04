//! Matrix Lax compatibility in continuous space or on a one-dimensional lattice.

use symrs_core::{ExactConstant, Expr, ExprError};

use crate::symbolic::{integer, normalize, ratio};

/// A row-major square matrix of exact symbolic expressions.
pub type Matrix<const N: usize> = [[Expr; N]; N];

/// A spatial matrix `U` and time matrix `V` acting on the same auxiliary vector.
#[derive(Clone, Debug)]
pub struct LaxPair<const N: usize> {
    pub space: Matrix<N>,
    pub time: Matrix<N>,
}

impl<const N: usize> LaxPair<N> {
    /// Returns `U_t - V_x + U V - V U` for `ψ_x = U ψ`, `ψ_t = V ψ`.
    ///
    /// The caller supplies the total derivatives, including any evolution laws
    /// to impose. Entries are simplified symbolically on their source domains;
    /// a nonzero expression may still simplify to zero by other identities.
    ///
    /// # Errors
    /// Propagates an error from either derivative.
    pub fn residual<E>(
        &self,
        mut dx: impl FnMut(&Expr) -> Result<Expr, E>,
        mut dt: impl FnMut(&Expr) -> Result<Expr, E>,
    ) -> Result<Matrix<N>, E> {
        self.compatibility(&self.time, |u, v| Ok(dt(u)? - dx(v)?))
    }

    /// Returns `U̇_n - V_{n+1} U_n + U_n V_n` for `ψ_{n+1} = U_n ψ_n`,
    /// `ψ̇_n = V_n ψ_n`. `next_time` is `V_{n+1}`; no space derivative is used.
    /// Entries are simplified symbolically on their source domains.
    ///
    /// # Errors
    /// Propagates an error from the time derivative.
    pub fn lattice_residual<E>(
        &self,
        next_time: &Matrix<N>,
        mut dt: impl FnMut(&Expr) -> Result<Expr, E>,
    ) -> Result<Matrix<N>, E> {
        self.compatibility(next_time, |u, _| dt(u))
    }

    fn compatibility<E>(
        &self,
        target_time: &Matrix<N>,
        mut differential: impl FnMut(&Expr, &Expr) -> Result<Expr, E>,
    ) -> Result<Matrix<N>, E> {
        let mut residual = self.space.clone();
        for (i, row) in residual.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                let derivative = differential(entry, &self.time[i][j])?;
                let products = (0..N).map(|k| {
                    &self.space[i][k] * &self.time[k][j] - &target_time[i][k] * &self.space[k][j]
                });
                *entry = normalize(&Expr::add(std::iter::once(derivative).chain(products)));
            }
        }
        Ok(residual)
    }
}

/// Constructs the AKNS pair for the coupled nonlinear Schrödinger flow.
///
/// Uses `U = [[z, q], [r, -z]]` with constant spectral parameter `z`. The
/// off-diagonal residuals are `q_t - i(q_xx - 2q²r)` and
/// `r_t + i(r_xx - 2qr²)`. Taking `r = -conj(q)` gives focusing NLS
/// `i q_t + q_xx + 2|q|² q = 0`; `r = conj(q)` gives the defocusing sign.
/// The supplied `q_x` and `r_x` must be the spatial derivatives of `q` and `r`.
pub fn nls_lax_pair(z: &Expr, q: &Expr, r: &Expr, q_x: &Expr, r_x: &Expr) -> LaxPair<2> {
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    LaxPair {
        space: traceless(z.clone(), q.clone(), r.clone()),
        time: traceless(
            &i * (2 * z * z - q * r),
            &i * (2 * z * q + q_x),
            &i * (2 * z * r - r_x),
        ),
    }
}

/// Constructs the defocusing mKdV pair for `u_t + u_xxx - 6u²u_x = 0`.
///
/// `z` is constant and `u_x`, `u_xx` are the indicated spatial derivatives.
pub fn mkdv_lax_pair(z: &Expr, u: &Expr, u_x: &Expr, u_xx: &Expr) -> LaxPair<2> {
    let even = -4 * z * z * u - u_xx + 2 * u * u * u;
    let odd = 2 * z * u_x;
    LaxPair {
        space: traceless(z.clone(), u.clone(), u.clone()),
        time: traceless(-4 * z * z * z + 2 * z * u * u, &even - &odd, even + odd),
    }
}

/// Constructs the sine-Gordon pair for `u_xt = sin(u)` in light-cone coordinates.
///
/// `z` is a nonzero constant spectral parameter and `u_x` is the spatial
/// derivative of `u`. The nonzero condition is retained for symbolic `z`.
///
/// # Errors
/// Returns [`ExprError::UndefinedZeroPower`] for an exactly zero `z`.
pub fn sine_gordon_lax_pair(z: &Expr, u: &Expr, u_x: &Expr) -> Result<LaxPair<2>, ExprError> {
    let scale = ratio(1, 4).div(z)?;
    let sine = &scale * Expr::apply("sin", [u.clone()]);
    let cosine = scale * Expr::apply("cos", [u.clone()]);
    let half_x = ratio(1, 2) * u_x;
    Ok(LaxPair {
        space: traceless(z.clone(), -&half_x, half_x),
        time: traceless(cosine, sine.clone(), sine),
    })
}

/// Constructs the semidiscrete Toda pair at site `n`.
///
/// Here `p_n = q̇_n` and `c_n = exp(q_n - q_{n+1})`. The arguments are the
/// constant spectral parameter `z`, momenta `p_n`, `p_{n-1}` and incoming bond
/// `c_{n-1}`. Compatibility gives `ṗ_n = c_{n-1} - c_n` and
/// `ċ_{n-1} = c_{n-1}(p_{n-1} - p_n)`. Use [`toda_time_matrix`] with
/// `p_n`, `c_n` to construct the required `V_{n+1}`.
pub fn toda_lax_pair(
    z: &Expr,
    momentum: &Expr,
    previous_momentum: &Expr,
    incoming_bond: &Expr,
) -> LaxPair<2> {
    LaxPair {
        space: [[z - momentum, -incoming_bond], [integer(1), integer(0)]],
        time: toda_time_matrix(z, previous_momentum, incoming_bond),
    }
}

/// Constructs the Toda time matrix `V_n` from `z`, `p_{n-1}` and `c_{n-1}`.
pub fn toda_time_matrix(z: &Expr, previous_momentum: &Expr, incoming_bond: &Expr) -> Matrix<2> {
    [
        [integer(0), incoming_bond.clone()],
        [integer(-1), z - previous_momentum],
    ]
}

fn traceless(a: Expr, b: Expr, c: Expr) -> Matrix<2> {
    [[a.clone(), b], [c, -a]]
}

#[cfg(test)]
mod tests;
