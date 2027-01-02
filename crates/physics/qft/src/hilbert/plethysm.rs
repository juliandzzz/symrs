//! Cycle-index plethysm on both components of O(4).

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::check_cancelled;

use super::{Component, Field, HilbertError, haar};

/// `extra` excludes the mandatory first derivative on each shifted scalar.
/// On the reflected component `occupied` includes only one side of each chiral pair.
pub(super) fn ibp_euler_coefficient(
    occupied: &[(Field, u16)],
    extra: u16,
    component: Component,
) -> Result<BigInt, HilbertError> {
    // det(1 - q g) is the alternating sum of exterior powers. On O₋(4)
    // its coefficients are (1, -χ₁, 0, χ₁, -1) on the folded torus.
    let signs = match component {
        Component::Connected => [1, -1, 1, -1, 1],
        Component::Reflected => [1, -1, 0, 1, -1],
    };
    let mut result = BigRational::ZERO;
    for (degree, sign) in (0_u16..).zip(signs) {
        let Some(available) = extra.checked_sub(degree) else {
            break;
        };
        if sign == 0 {
            continue;
        }
        let term = integral(occupied, available, component, degree)?;
        if sign > 0 {
            result += term;
        } else {
            result -= term;
        }
    }
    assert!(
        result.is_integer(),
        "plethystic coefficient is not integral"
    );
    Ok(result.to_integer())
}

fn integral(
    occupied: &[(Field, u16)],
    extra: u16,
    component: Component,
    degree: u16,
) -> Result<BigRational, HilbertError> {
    let Some(&(_, power)) = occupied.first() else {
        return Ok(if extra == 0 {
            BigRational::from_integer(haar::singlets(&[], component, degree)?)
        } else {
            BigRational::ZERO
        });
    };
    let mut sum = BigRational::ZERO;
    let mut factors = Vec::new();
    let mut stack = Vec::new();
    let first = Partition::new(0, power, extra, BigRational::one());
    stack.push(first.with_choices(occupied, component));
    // Keep the search on the heap: the identity permutation can have as many
    // cycles as the sum of all input powers, even at zero excess derivatives.
    while let Some((choices, state)) = stack.last_mut() {
        check_cancelled()?;
        let Some(cycle) = choices.next() else {
            stack.pop();
            factors.pop();
            continue;
        };
        let field = occupied[state.index].0;
        let kind = field.kind();
        let copies = if state.previous == cycle {
            state.copies + 1
        } else {
            1
        };
        let mut numerator = BigInt::from(field.flavors().get());
        // A reflected cycle of k pairs has Grassmann sign −1 and Majorana
        // phase (P²)^k = (−1)^k, the same net sign as a connected k-cycle.
        if kind.is_fermion() && cycle.length.is_multiple_of(2) {
            numerator = -numerator;
        }
        // One more copy of a length-r cycle gives (±N_f/r) / (m+1).
        let denominator = BigInt::from(u32::from(cycle.length) * u32::from(copies));
        let weight = &state.weight * BigRational::new(numerator, denominator);
        let stride = component.stride(kind);
        let scale = u32::from(cycle.length) * u32::from(stride);
        let level = kind.minimum_derivatives() + cycle.extra;
        factors.try_reserve(1)?;
        factors.push((field.gauge(), kind.lorentz_highest_weights(level), scale));
        let extra = state.extra - cycle.length * cycle.extra * stride;
        let remaining = state.remaining - cycle.length;
        let next = if remaining != 0 {
            Partition {
                index: state.index,
                remaining,
                extra,
                previous: cycle,
                copies,
                weight,
            }
        } else if let Some(&(_, power)) = occupied.get(state.index + 1) {
            Partition::new(state.index + 1, power, extra, weight)
        } else {
            debug_assert_eq!(extra, 0);
            let singlets = haar::singlets(&factors, component, degree)?;
            if !singlets.is_zero() {
                sum += weight * singlets;
            }
            factors.pop();
            continue;
        };
        stack.try_reserve(1)?;
        stack.push(next.with_choices(occupied, component));
    }
    Ok(sum)
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct Cycle {
    length: u16,
    extra: u16,
}

struct Partition {
    index: usize,
    remaining: u16,
    extra: u16,
    previous: Cycle,
    copies: u16,
    weight: BigRational,
}

impl Partition {
    fn new(index: usize, remaining: u16, extra: u16, weight: BigRational) -> Self {
        Self {
            index,
            remaining,
            extra,
            previous: Cycle {
                length: 1,
                extra: 0,
            },
            copies: 0,
            weight,
        }
    }

    // Sort cycles by length and then by excess jet level to visit each multiset once.
    fn with_choices(
        self,
        occupied: &[(Field, u16)],
        component: Component,
    ) -> (impl Iterator<Item = Cycle>, Self) {
        let Self {
            index,
            remaining,
            extra,
            previous,
            ..
        } = self;
        let last = index + 1 == occupied.len();
        let stride = component.stride(occupied[index].0.kind());
        let choices = (previous.length..=remaining)
            .filter_map(move |length| {
                let left = remaining - length;
                if left != 0 && left < length {
                    return None;
                }
                let min = if length == previous.length {
                    previous.extra
                } else {
                    0
                };
                let max = extra / stride / length;
                if min > max {
                    return None;
                }
                let levels = if last && left == 0 {
                    if max * length * stride != extra {
                        return None;
                    }
                    max..=max
                } else {
                    min..=max
                };
                Some(levels.map(move |extra| Cycle { length, extra }))
            })
            .flatten();
        (choices, self)
    }
}
