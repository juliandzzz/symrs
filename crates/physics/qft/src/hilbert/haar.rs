//! Haar moments for ordinary and folded Adams-transformed jet characters.

use num_bigint::BigInt;
use num_traits::Zero;
use symrs_core::{Cancelled, check_cancelled};

use super::character::{Laurent, su2_character, su2_singlet, su3_singlet, try_su3_character};
use super::{Component, GaugeRep};

// Gauge representation, Lorentz highest weights, and full cycle length.
pub(super) type Factor = (GaugeRep, [u32; 2], u32);

/// Constant term of a product of jet characters times ∧ᵏ translations.
pub(super) fn singlets(
    factors: &[Factor],
    component: Component,
    form_degree: u16,
) -> Result<BigInt, Cancelled> {
    // Charge neutrality and the other centers were checked on the whole class.
    let weak = spin_moment(
        factors
            .iter()
            .map(|(g, _, n)| (u32::from(g.weak_highest_weight()), *n)),
        0,
    )?;
    if weak.is_zero() {
        return Ok(weak);
    }
    let color = color_moment(factors)?;
    if color.is_zero() {
        return Ok(color);
    }
    let lorentz = match component {
        Component::Connected => connected_moment(factors, form_degree)?,
        Component::Reflected => folded_moment(factors, form_degree)?,
    };
    Ok(weak * color * lorentz)
}

fn connected_moment(factors: &[Factor], degree: u16) -> Result<BigInt, Cancelled> {
    let forms: &[[u32; 2]] = match degree {
        0 | 4 => &[[0, 0]],
        1 | 3 => &[[1, 1]],
        2 => &[[2, 0], [0, 2]],
        _ => unreachable!("four-dimensional exterior degree"),
    };
    let mut total = BigInt::ZERO;
    for form in forms {
        let left = spin_moment(factors.iter().map(|(_, spins, n)| (spins[0], *n)), form[0])?;
        if !left.is_zero() {
            total +=
                left * spin_moment(factors.iter().map(|(_, spins, n)| (spins[1], *n)), form[1])?;
        }
    }
    Ok(total)
}

fn folded_moment(factors: &[Factor], degree: u16) -> Result<BigInt, Cancelled> {
    // Odd cycles can only come from scalars and trace a single spin. Even
    // cycles see both spin factors on the connected square of the reflection.
    let weights = factors.iter().flat_map(|&(_, [left, right], scale)| {
        if scale % 2 == 1 {
            [(left, scale), (0, scale)]
        } else {
            [(left, scale / 2), (right, scale / 2)]
        }
    });
    spin_moment(weights, u32::from(degree % 2))
}

fn spin_moment(
    weights: impl Iterator<Item = (u32, u32)>,
    form_weight: u32,
) -> Result<BigInt, Cancelled> {
    let mut product = su2_character(form_weight);
    for (weight, cycle) in weights.filter(|(w, _)| *w != 0) {
        check_cancelled()?;
        let factor = su2_character(weight).map_exponents(|w| w * i64::from(cycle));
        product = product.try_multiply(&factor, check_cancelled)?;
    }
    Ok(su2_singlet(&product))
}

fn color_moment(factors: &[Factor]) -> Result<BigInt, Cancelled> {
    let mut product = Laurent::one();
    for &(gauge, _, scale) in factors {
        if gauge.color().dynkin_labels() != [0, 0] {
            let factor = try_su3_character(gauge.color(), check_cancelled)?
                .map_exponents(|w| w * i64::from(scale));
            product = product.try_multiply(&factor, check_cancelled)?;
        }
    }
    Ok(su3_singlet(&product))
}
