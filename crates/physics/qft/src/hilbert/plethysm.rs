//! Cycle-index plethysm and the exterior-translation Euler characteristic.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{Field, FieldKind, GaugeRep, haar};

pub(super) fn ibp_euler_coefficient(occupied: &[(Field, u16)], derivatives: u16) -> BigInt {
    // Multiplication by 1/P is the alternating sum of exterior powers
    // of translations, each exterior degree consuming that many derivatives.
    let mut result = BigRational::ZERO;
    for degree in 0..=4u8 {
        let Some(jet_derivatives) = derivatives.checked_sub(u16::from(degree)) else {
            break;
        };
        let mut integral = Integral {
            exterior_degree: degree,
            factors: Vec::new(),
            result: BigRational::ZERO,
        };
        integral.species(occupied, jet_derivatives, &BigRational::one());
        if degree % 2 == 0 {
            result += integral.result;
        } else {
            result -= integral.result;
        }
    }
    assert!(
        result.is_integer(),
        "plethystic coefficient is not integral"
    );
    result.to_integer()
}

struct Integral {
    exterior_degree: u8,
    factors: Vec<(GaugeRep, [u32; 2], u16)>,
    result: BigRational,
}

#[derive(Clone, Copy)]
struct Species<'a> {
    field: Field,
    rest: &'a [(Field, u16)],
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct Cycle {
    length: u16,
    derivatives: u16,
}

impl Integral {
    fn species(&mut self, occupied: &[(Field, u16)], derivatives: u16, weight: &BigRational) {
        if let Some((&(field, power), rest)) = occupied.split_first() {
            self.cycles(
                Species { field, rest },
                power,
                derivatives,
                Cycle {
                    length: 1,
                    derivatives: 0,
                },
                0,
                weight,
            );
        } else if derivatives == 0 {
            let singlets = haar::singlets(&self.factors, self.exterior_degree);
            if !singlets.is_zero() {
                self.result += weight * singlets;
            }
        }
    }

    fn cycles(
        &mut self,
        species: Species<'_>,
        fields_left: u16,
        derivatives: u16,
        previous: Cycle,
        copies: u16,
        weight: &BigRational,
    ) {
        // Each (length r, jet level d) contributes exp(s_r N_f z^r
        // t^(rd) psi_r(chi_d)/r). Visit the chosen cycles in sorted order;
        // an additional copy of the same pair supplies its factorial factor.
        for length in previous.length..=fields_left {
            let remaining = fields_left - length;
            if remaining != 0 && remaining < length {
                continue;
            }
            let min_jet = if length == previous.length {
                previous.derivatives
            } else {
                0
            };
            let max_jet = derivatives / length;
            let jet_levels = if remaining == 0 && species.rest.is_empty() {
                if !derivatives.is_multiple_of(length) || max_jet < min_jet {
                    continue;
                }
                max_jet..=max_jet
            } else {
                min_jet..=max_jet
            };
            let kind = species.field.kind();
            let sign = if matches!(kind, FieldKind::Weyl(_)) && length % 2 == 0 {
                -1
            } else {
                1
            };
            let numerator = BigInt::from(sign * i32::from(species.field.flavors().get()));
            // The factor for m copies of a cycle of length r at one jet
            // level is (sign * flavors / r)^m / m!. The ordered multiset
            // enumeration inserts one copy at a time.
            for jet in jet_levels {
                let cycle = Cycle {
                    length,
                    derivatives: jet,
                };
                let copies = if cycle == previous { copies + 1 } else { 1 };
                let denominator = BigInt::from(u32::from(length) * u32::from(copies));
                let contribution = weight * BigRational::new(numerator.clone(), denominator);
                let remaining_derivatives = derivatives - length * jet;
                self.factors.push((
                    species.field.gauge(),
                    kind.lorentz_highest_weights(jet),
                    length,
                ));
                if remaining == 0 {
                    self.species(species.rest, remaining_derivatives, &contribution);
                } else {
                    self.cycles(
                        species,
                        remaining,
                        remaining_derivatives,
                        cycle,
                        copies,
                        &contribution,
                    );
                }
                self.factors.pop();
            }
        }
    }
}
