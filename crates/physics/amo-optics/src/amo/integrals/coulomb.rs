use std::collections::HashMap;

use num_rational::BigRational;
use symrs_core::Expr;

use super::boys::{BoysForm, boys_table_f64};
use super::pair::{CoulombGeometry, GaussianPair, Scalar, difference};
use super::{
    CartesianGaussian, CartesianPowers, IntegralError, canonical_center, canonical_rational,
    check_degree,
};

/// Evaluates ⟨a|−Z/|r−C||b⟩ for unnormalized primitives and a nucleus at C.
///
/// # Errors
/// Rejects excess total angular degree, nonfinite geometry or charge, or
/// unsupported floating-point range.
pub fn nuclear_attraction(
    a: &CartesianGaussian,
    b: &CartesianGaussian,
    center: &[f64; 3],
    charge: f64,
) -> Result<f64, IntegralError> {
    let angular = [[a.powers, b.powers]];
    let order = check_degree([a.powers, b.powers])?;
    if !charge.is_finite() || !center.iter().all(|coordinate| coordinate.is_finite()) {
        return Err(IntegralError::InvalidGeometry);
    }
    let pair = GaussianPair::new(a, b)?;
    let kernel = pair.coulomb_nucleus(difference(&a.center, center))?;
    let base = boys_table_f64(order, kernel.argument)?;
    pair.with_nuclear_prefactor(charge, apply(&kernel, angular, base))
}

/// Constructs the exact ⟨a|−Z/|r−C||b⟩ with rational geometry and nuclear charge.
///
/// # Errors
/// Rejects excess total angular degree, malformed ratios, or an exact
/// expression construction error.
pub fn nuclear_attraction_exact(
    a: &CartesianGaussian<BigRational>,
    b: &CartesianGaussian<BigRational>,
    center: &[BigRational; 3],
    charge: BigRational,
) -> Result<Expr, IntegralError> {
    let angular = [[a.powers, b.powers]];
    let order = check_degree([a.powers, b.powers])?;
    let center = canonical_center(center)?;
    let charge = canonical_rational(charge).ok_or(IntegralError::InvalidGeometry)?;
    let pair = GaussianPair::new(a, b)?;
    let kernel = pair.coulomb_nucleus(difference(&a.center, &center))?;
    let base = BoysForm::ladder(order, &kernel.argument);
    let value = apply(&kernel, angular, base).to_expr(&kernel.argument)?;
    Ok(pair.nuclear_expression(charge, value))
}

/// Evaluates the electron-repulsion integral `(ab|cd)` in chemists’ notation.
///
/// Primitives `a,b` multiply at electron 1 and `c,d` at electron 2, with
/// Coulomb kernel `1/|r₁−r₂|`. All primitives are unnormalized.
///
/// # Errors
/// Rejects excess total angular degree or unsupported floating-point range.
pub fn electron_repulsion(
    a: &CartesianGaussian,
    b: &CartesianGaussian,
    c: &CartesianGaussian,
    d: &CartesianGaussian,
) -> Result<f64, IntegralError> {
    let angular = [[a.powers, b.powers], [c.powers, d.powers]];
    let order = check_degree([a.powers, b.powers, c.powers, d.powers])?;
    let bra = GaussianPair::new(a, b)?;
    let ket = GaussianPair::new(c, d)?;
    let kernel = bra.coulomb_pair(&ket, difference(&a.center, &c.center))?;
    let base = boys_table_f64(order, kernel.argument)?;
    bra.with_repulsion_prefactor(&ket, apply(&kernel, angular, base))
}

/// Constructs the exact unnormalized electron-repulsion integral `(ab|cd)`.
///
/// # Errors
/// Rejects excess total angular degree or propagates an exact expression construction error.
pub fn electron_repulsion_exact(
    a: &CartesianGaussian<BigRational>,
    b: &CartesianGaussian<BigRational>,
    c: &CartesianGaussian<BigRational>,
    d: &CartesianGaussian<BigRational>,
) -> Result<Expr, IntegralError> {
    let angular = [[a.powers, b.powers], [c.powers, d.powers]];
    let order = check_degree([a.powers, b.powers, c.powers, d.powers])?;
    let bra = GaussianPair::new(a, b)?;
    let ket = GaussianPair::new(c, d)?;
    let kernel = bra.coulomb_pair(&ket, difference(&a.center, &c.center))?;
    let base = BoysForm::ladder(order, &kernel.argument);
    let value = apply(&kernel, angular, base).to_expr(&kernel.argument)?;
    bra.repulsion_expression(&ket, value)
}

fn apply<T: Scalar, V: LinearValue<T>, const N: usize>(
    kernel: &CoulombGeometry<T, N>,
    angular: [[CartesianPowers; 2]; N],
    base: Vec<V>,
) -> V {
    Recurrence {
        kernel,
        base,
        memo: HashMap::new(),
    }
    .value(Index { angular, order: 0 })
}
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct Index<const N: usize> {
    angular: [[CartesianPowers; 2]; N],
    order: usize,
}

impl<const N: usize> Index<N> {
    fn next_order(self) -> Self {
        Self {
            order: self.order + 1,
            ..self
        }
    }

    fn first_nonzero(self, side: usize) -> Option<(usize, usize)> {
        self.angular.iter().enumerate().find_map(|(pair, powers)| {
            powers[side]
                .iter()
                .position(|&n| n != 0)
                .map(|axis| (pair, axis))
        })
    }
}

struct Recurrence<'a, T, V, const N: usize> {
    kernel: &'a CoulombGeometry<T, N>,
    base: Vec<V>,
    memo: HashMap<Index<N>, V>,
}

impl<T: Scalar, V: LinearValue<T>, const N: usize> Recurrence<'_, T, V, N> {
    fn value(&mut self, index: Index<N>) -> V {
        if let Some(value) = self.memo.get(&index) {
            return value.clone();
        }
        let value = if let Some((pair, axis)) = index.first_nonzero(1) {
            self.horizontal(index, pair, axis)
        } else if let Some((pair, axis)) = index.first_nonzero(0) {
            self.vertical(index, pair, axis)
        } else {
            return self.base[index.order].clone();
        };
        self.memo.insert(index, value.clone());
        value
    }

    fn horizontal(&mut self, mut lowered: Index<N>, pair: usize, axis: usize) -> V {
        lowered.angular[pair][1][axis] -= 1;
        let mut raised = lowered;
        raised.angular[pair][0][axis] += 1;
        let mut value = self.value(raised);
        let scale = &self.kernel.sides[pair].transfer[axis];
        self.add_term(&mut value, scale, lowered);
        value
    }

    fn vertical(&mut self, mut lowered: Index<N>, pair: usize, axis: usize) -> V {
        lowered.angular[pair][0][axis] -= 1;
        let side = &self.kernel.sides[pair];
        let mut value = V::zero();
        self.add_term(&mut value, &side.primary[axis], lowered);
        self.add_term(&mut value, &side.auxiliary[axis], lowered.next_order());

        let primary_power = lowered.angular[pair][0][axis];
        if primary_power != 0 {
            let mut reduced = lowered;
            reduced.angular[pair][0][axis] -= 1;
            let weight =
                T::small_integer(u16::from(primary_power)) * side.inverse_twice_width.clone();
            self.add_term(&mut value, &weight, reduced);
            self.add_term(
                &mut value,
                &(-weight * side.auxiliary_weight.clone()),
                reduced.next_order(),
            );
        }

        for other in 0..N {
            let power = lowered.angular[other][0][axis];
            if other != pair && power != 0 {
                let mut reduced = lowered;
                reduced.angular[other][0][axis] -= 1;
                let weight = T::small_integer(u16::from(power)) * self.kernel.cross.clone();
                self.add_term(&mut value, &weight, reduced.next_order());
            }
        }
        value
    }

    fn add_term(&mut self, out: &mut V, weight: &T, index: Index<N>) {
        if !weight.is_zero() {
            out.add_scaled(weight, &self.value(index));
        }
    }
}

// Nuclear and repulsion recurrences are linear in the Boys seed values.
// The same traversal can evaluate floating-point values or exact rational forms.
trait LinearValue<T>: Clone {
    fn zero() -> Self;
    fn add_scaled(&mut self, weight: &T, other: &Self);
}

impl LinearValue<f64> for f64 {
    fn zero() -> Self {
        0.0
    }

    fn add_scaled(&mut self, weight: &f64, other: &Self) {
        *self = weight.mul_add(*other, *self);
    }
}

impl LinearValue<BigRational> for BoysForm {
    fn zero() -> Self {
        BoysForm::zero()
    }

    fn add_scaled(&mut self, weight: &BigRational, other: &Self) {
        self.add_scaled(weight, other);
    }
}
