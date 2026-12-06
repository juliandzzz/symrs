use num_bigint::BigInt;
use num_traits::Zero;

use super::GaugeRep;
use super::character::{Laurent, su2_character, su2_singlet, su3_character, su3_singlet};

/// Constant term of a product of Adams-transformed jet characters times ∧ᵏ translations.
pub(super) fn singlets(factors: &[(GaugeRep, [u32; 2], u16)], form_degree: u8) -> BigInt {
    let charge: i128 = factors
        .iter()
        .map(|(g, _, n)| i128::from(g.abelian_charge()) * i128::from(*n))
        .sum();
    if charge != 0 {
        return BigInt::zero();
    }
    let weak = spin_moment(
        factors
            .iter()
            .map(|(g, _, n)| (u32::from(g.weak_highest_weight()), *n)),
        0,
    );
    if weak.is_zero() {
        return weak;
    }
    let color = color_moment(factors);
    if color.is_zero() {
        return color;
    }
    let form_spins: &[[u32; 2]] = match form_degree {
        0 | 4 => &[[0, 0]],
        1 | 3 => &[[1, 1]],
        2 => &[[2, 0], [0, 2]],
        _ => return BigInt::zero(),
    };
    let lorentz: BigInt = form_spins
        .iter()
        .map(|form| {
            let left = spin_moment(factors.iter().map(|(_, spins, n)| (spins[0], *n)), form[0]);
            if left.is_zero() {
                left
            } else {
                left * spin_moment(factors.iter().map(|(_, spins, n)| (spins[1], *n)), form[1])
            }
        })
        .sum();
    weak * color * lorentz
}

fn spin_moment(weights: impl Iterator<Item = (u32, u16)>, form_weight: u32) -> BigInt {
    let mut product = su2_character(form_weight);
    for (weight, cycle) in weights.filter(|(w, _)| *w != 0) {
        product = product.multiply(&su2_character(weight).scaled_weights(cycle));
    }
    su2_singlet(&product)
}

fn color_moment(factors: &[(GaugeRep, [u32; 2], u16)]) -> BigInt {
    let product = factors
        .iter()
        .map(|(g, _, n)| (g.color(), *n))
        .filter(|(r, _)| r.dynkin_labels() != [0, 0])
        .fold(Laurent::one(), |product, (rep, cycle)| {
            product.multiply(&su3_character(rep).scaled_weights(cycle))
        });
    su3_singlet(&product)
}
