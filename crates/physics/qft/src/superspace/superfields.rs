//! Chiral translations, Wess–Zumino gauge and Abelian field strengths.

use super::{
    ComponentPolynomial, Gaussian, LorentzIndex, SpinorIndex, SuperspacePolynomial, Theta,
    bar_theta_squared, rational, sigma, theta_squared,
};

/// `φ(y) + θ^α ψ_α(y) + θ² F(y)`, where `y^μ = x^μ + i θσ^μθ̄`.
///
/// Here `ψ` is the coefficient of the linear term: pass the rescaled spinor
/// `√2 ψ_standard` when using a convention with an explicit `√2`.
pub fn chiral(
    phi: &ComponentPolynomial,
    psi: &[ComponentPolynomial; 2],
    auxiliary: &ComponentPolynomial,
) -> SuperspacePolynomial {
    let field = &(&component(phi) + &undotted_contraction(psi))
        + &(&theta_squared() * &component(auxiliary));
    translate(&field, Gaussian::imaginary_unit())
}

/// `φ̄(ȳ) + θ̄_dotα ψ̄^dotα(ȳ) + θ̄² F̄(ȳ)`, where `ȳ^μ = x^μ − i θσ^μθ̄`.
///
/// Supply `ψ̄_dotα` in the same normalization as `chiral`. The linear term
/// becomes `−θ̄^dotα ψ̄_dotα` in coordinate-first order. The barred components
/// are independent generators unless the caller identifies them as conjugates.
pub fn antichiral(
    phi_bar: &ComponentPolynomial,
    psi_bar: &[ComponentPolynomial; 2],
    auxiliary_bar: &ComponentPolynomial,
) -> SuperspacePolynomial {
    let field = &(&component(phi_bar) + &dotted_contraction(psi_bar))
        + &(&bar_theta_squared() * &component(auxiliary_bar));
    translate(&field, -Gaussian::imaginary_unit())
}

/// Vector superfield in Wess–Zumino gauge with lower-index `v_μ` components.
///
/// Constructs `−θσ^μθ̄ v_μ + i θ²(θ̄λ̄) − i θ̄²(θλ) + ½ θ²θ̄² D`.
/// Supply odd lower-index spinors `λ_α` and `λ̄_dotα`, and even `v_μ` and `D`.
pub fn vector_wz(
    vector: &[ComponentPolynomial; 4],
    gaugino: &[ComponentPolynomial; 2],
    gaugino_bar: &[ComponentPolynomial; 2],
    auxiliary: &ComponentPolynomial,
) -> SuperspacePolynomial {
    let mut result = SuperspacePolynomial::zero();
    for mu in LorentzIndex::ALL {
        result += &-&(&vector_bilinear(mu) * &component(&vector[mu.slot()]));
    }
    let theta_sq = theta_squared();
    let bar_sq = bar_theta_squared();
    let i = Gaussian::imaginary_unit();
    result += &(&theta_sq * &dotted_contraction(gaugino_bar)).scale(&i);
    result += &(&bar_sq * &undotted_contraction(gaugino)).scale(&-i);
    result += &(&(&theta_sq * &bar_sq) * &component(auxiliary)).scale(&rational(1, 2));
    result
}

/// Abelian chiral field strength `W_α = −¼ D̄² D_α V`.
pub fn w_alpha(vector: &SuperspacePolynomial, alpha: SpinorIndex) -> SuperspacePolynomial {
    vector.d(alpha).dbar_squared().scale(&rational(-1, 4))
}

/// Abelian antichiral field strength `W̄_dotα = −¼ D² D̄_dotα V`.
pub fn wbar_dot(vector: &SuperspacePolynomial, dot: SpinorIndex) -> SuperspacePolynomial {
    vector.dbar(dot).d_squared().scale(&rational(-1, 4))
}

fn translate(field: &SuperspacePolynomial, phase: Gaussian) -> SuperspacePolynomial {
    let bilinears = LorentzIndex::ALL.map(|mu| vector_bilinear(mu).scale(&phase));
    let first = transport(field, &bilinears);
    let second = transport(&first, &bilinears).scale(&rational(1, 2));
    // Each transport adds two coordinates, so the third and higher powers vanish.
    &(field + &first) + &second
}

fn transport(
    field: &SuperspacePolynomial,
    bilinears: &[SuperspacePolynomial; 4],
) -> SuperspacePolynomial {
    let mut result = SuperspacePolynomial::zero();
    for mu in LorentzIndex::ALL {
        result += &(&bilinears[mu.slot()] * &field.partial(mu));
    }
    result
}

fn vector_bilinear(mu: LorentzIndex) -> SuperspacePolynomial {
    let mut result = SuperspacePolynomial::zero();
    for alpha in SpinorIndex::ALL {
        for dot in SpinorIndex::ALL {
            let theta = SuperspacePolynomial::coordinate(Theta::Undotted(alpha));
            let bar = SuperspacePolynomial::coordinate(Theta::Dotted(dot));
            result += &(&theta * &bar).scale(&sigma(mu, alpha, dot));
        }
    }
    result
}

fn undotted_contraction(spinor: &[ComponentPolynomial; 2]) -> SuperspacePolynomial {
    let mut result = SuperspacePolynomial::zero();
    for alpha in SpinorIndex::ALL {
        let theta = SuperspacePolynomial::coordinate(Theta::Undotted(alpha));
        result += &(&theta * &component(&spinor[alpha.slot()]));
    }
    result
}

fn dotted_contraction(spinor: &[ComponentPolynomial; 2]) -> SuperspacePolynomial {
    let mut result = SuperspacePolynomial::zero();
    for dot in SpinorIndex::ALL {
        let bar = SuperspacePolynomial::coordinate(Theta::Dotted(dot));
        result += &-&(&bar * &component(&spinor[dot.slot()]));
    }
    result
}

fn component(value: &ComponentPolynomial) -> SuperspacePolynomial {
    SuperspacePolynomial::component(value.clone())
}
