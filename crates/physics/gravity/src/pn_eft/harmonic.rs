//! Harmonic and ADM positions agree at 1PN, not at 2PN. See Blanchet & Iyer,
//! [Class. Quantum Grav. 20 (2003) 755](https://arxiv.org/abs/gr-qc/0209089),
//! Eqs. (4.4)–(4.6) and (5.3). The harmonic Lagrangian depends on acceleration;
//! its on-shell Noether energy is not an ordinary canonical Hamiltonian in `(x,v)`.

use symrs_core::{Expr, ExprError, rat};

use super::dynamics::TwoPnTerms;

/// Center-of-mass binding energy per reduced mass in harmonic variables.
/// `u=GM/r_harm`, `v²=|dx/dt|²`, `v_r²=(dr/dt)²`, in units c=1.
pub fn binding_energy_2pn(
    nu: &Expr,
    u: &Expr,
    v_sq: &Expr,
    radial_sq: &Expr,
) -> Result<TwoPnTerms, ExprError> {
    let nu2 = nu * nu;
    let v4 = v_sq * v_sq;
    let u2 = u * u;
    let one_pn =
        rat(3, 8)? * (1 - 3 * nu) * &v4 + rat(1, 2)? * u * ((3 + nu) * v_sq + nu * radial_sq + u);
    let two_pn = rat(5, 16)? * (1 - 7 * nu + 13 * &nu2) * v_sq * &v4
        + rat(1, 8)?
            * u
            * ((21 - 23 * nu - 27 * &nu2) * &v4 + 2 * nu * (1 - 15 * nu) * v_sq * radial_sq
                - 3 * nu * (1 - 3 * nu) * radial_sq * radial_sq)
        + rat(1, 8)?
            * &u2
            * ((4 + 69 * nu + 12 * &nu2) * radial_sq + (14 - 55 * nu + 4 * &nu2) * v_sq)
        - rat(1, 4)? * &u2 * u * (2 + 15 * nu);
    Ok(TwoPnTerms {
        newtonian: rat(1, 2)? * v_sq - u,
        one_pn,
        two_pn,
    })
}

/// The relative-position contact displacement `(X_ADM − x_harm)/(GM)`, through
/// 2PN. The input is the harmonic unit radial vector n, harmonic relative velocity
/// v, and inverse harmonic separation `u=GM/r`. The displacement starts at 2PN.
pub fn adm_position_shift(
    nu: &Expr,
    u: &Expr,
    n: &[Expr; 3],
    v: &[Expr; 3],
) -> Result<[Expr; 3], ExprError> {
    let radial = Expr::add(n.iter().zip(v).map(|(a, b)| a * b));
    let v_sq = Expr::add(v.iter().map(|a| a * a));
    let along_n = rat(1, 8)? * nu * (&radial * &radial - 5 * v_sq) - (rat(1, 4)? + 3 * nu) * u;
    let along_v = rat(9, 4)? * nu * radial;
    Ok(std::array::from_fn(|i| &along_n * &n[i] + &along_v * &v[i]))
}
