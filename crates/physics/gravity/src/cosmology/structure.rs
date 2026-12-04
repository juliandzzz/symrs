//! Symmetrized growing-mode kernels in Einstein–de Sitter (Bernardeau et al.,
//! Phys. Rep. **367**, 1–248, §2.4). Velocities use θ = −∇·v/ℋ.

use symrs_core::{Expr, ExprError, int, rat};

/// EdS density and normalized velocity-divergence kernels at second order.
#[derive(Debug, Clone)]
pub struct SecondOrderKernels {
    pub density: Expr,
    pub velocity: Expr,
}

/// F₂ and G₂ from the squared external momenta and their Euclidean dot product.
pub fn eds_second_order(
    p_squared: &Expr,
    q_squared: &Expr,
    p_dot_q: &Expr,
) -> Result<SecondOrderKernels, ExprError> {
    let dipole = rat(1, 2)? * p_dot_q * (p_squared.pow_i64(-1)? + q_squared.pow_i64(-1)?);
    let cosine_squared = (p_dot_q * p_dot_q).div(&(p_squared * q_squared))?;
    Ok(SecondOrderKernels {
        density: rat(5, 7)? + &dipole + rat(2, 7)? * &cosine_squared,
        velocity: rat(3, 7)? + dipole + rat(4, 7)? * cosine_squared,
    })
}

/// Symmetric F₃ for three nonzero Cartesian wavevectors. This retains the soft
/// limit of the paired terms, including the loop configuration (k,q,−q).
pub fn eds_third_order(momenta: [&[Expr; 3]; 3]) -> Result<Expr, ExprError> {
    let squared = momenta.map(|k| dot(k, k));
    // The incoming modes, unlike an internal pair, must all have nonzero norm.
    let inverses: [Expr; 3] = [
        squared[0].pow_i64(-1)?,
        squared[1].pow_i64(-1)?,
        squared[2].pow_i64(-1)?,
    ];
    let mut sum = int(0);
    for i in 0..3 {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let pair: [Expr; 3] = std::array::from_fn(|a| &momenta[j][a] + &momenta[k][a]);
        let pair_squared = dot(&pair, &pair);
        if pair_squared.is_zero() {
            // F₂(q,−q+p), G₂(q,−q+p)=O(p²), while β and reversed α are at most O(1/p).
            continue;
        }
        let d = dot(momenta[i], &pair);
        let alpha = 1 + &d * &inverses[i];
        let reversed_alpha = 1 + d.div(&pair_squared)?;
        let total_squared = &squared[i] + &pair_squared + 2 * &d;
        let four_beta = (2 * total_squared * &d * &inverses[i]).div(&pair_squared)?;
        let pair_kernel = eds_second_order(&squared[j], &squared[k], &dot(momenta[j], momenta[k]))?;
        sum = sum
            + 7 * alpha * pair_kernel.density
            + (7 * reversed_alpha + four_beta) * pair_kernel.velocity;
    }
    Ok(rat(1, 54)? * sum)
}

/// Leading one-loop EFT contribution to the matter power spectrum, in the
/// convention δ_ct = −cₛ² k² δ_lin, so that the cross power has a factor of two.
pub fn power_counterterm(
    sound_speed_squared: &Expr,
    k_squared: &Expr,
    linear_power: &Expr,
) -> Expr {
    -2 * sound_speed_squared * k_squared * linear_power
}

fn dot(a: &[Expr; 3], b: &[Expr; 3]) -> Expr {
    Expr::add(a.iter().zip(b).map(|(x, y)| x * y))
}
