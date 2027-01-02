//! Rational incidence algebra and exact Möbius inversion.
use super::{OrderError, Poset};
use num_rational::BigRational;
use num_traits::{One, Zero};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IncidenceElement<'a> {
    poset: &'a Poset,
    table: Vec<Vec<BigRational>>,
}

impl<'a> IncidenceElement<'a> {
    pub fn new(poset: &'a Poset, mut value: impl FnMut(usize, usize) -> BigRational) -> Self {
        let mut table = vec![vec![BigRational::zero(); poset.len()]; poset.len()];
        for (x, y) in poset.relation().pairs() {
            table[x][y] = value(x, y);
        }
        Self { poset, table }
    }
    pub fn zeta(poset: &'a Poset) -> Self {
        Self::new(poset, |_, _| BigRational::one())
    }
    pub fn delta(poset: &'a Poset) -> Self {
        Self::new(poset, |x, y| {
            if x == y {
                BigRational::one()
            } else {
                BigRational::zero()
            }
        })
    }
    pub fn mobius(poset: &'a Poset) -> Self {
        let mut result = Self::delta(poset);
        let sorted = poset.topological_order();
        for (i, &x) in sorted.iter().enumerate() {
            for (j, &y) in sorted.iter().enumerate().skip(i + 1) {
                if poset.lt(x, y) {
                    result.table[x][y] = -sorted[i..j]
                        .iter()
                        .filter(|&&z| poset.lt(z, y))
                        .map(|&z| &result.table[x][z])
                        .sum::<BigRational>();
                }
            }
        }
        result
    }
    /// Returns zero off the order relation, and `None` for invalid element IDs.
    pub fn get(&self, x: usize, y: usize) -> Option<&BigRational> {
        self.table.get(x)?.get(y)
    }
    pub fn convolve(&self, right: &Self) -> Result<Self, OrderError> {
        if self.poset != right.poset {
            return Err(OrderError::DifferentCarriers);
        }
        Ok(Self::new(self.poset, |x, y| {
            (0..self.poset.len())
                .map(|z| &self.table[x][z] * &right.table[z][y])
                .sum()
        }))
    }
    /// Acts on a column of values by summing over lower intervals ending at `y`.
    pub fn lower_transform(&self, values: &[BigRational]) -> Result<Vec<BigRational>, OrderError> {
        if values.len() != self.poset.len() {
            return Err(OrderError::InvalidMap);
        }
        Ok((0..self.poset.len())
            .map(|y| {
                values
                    .iter()
                    .enumerate()
                    .map(|(x, v)| v * &self.table[x][y])
                    .sum()
            })
            .collect())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boolean_lattice_mobius_is_parity_and_inverts_zeta() {
        let order = Poset::from_edges(
            8,
            (0..8).flat_map(|x| (0..3).map(move |i| (x, x | (1 << i)))),
        )
        .unwrap();
        let zeta = IncidenceElement::zeta(&order);
        let mu = IncidenceElement::mobius(&order);
        for (x, y) in order.relation().pairs() {
            let sign = if (x ^ y).count_ones().is_multiple_of(2) {
                1
            } else {
                -1
            };
            assert_eq!(mu.get(x, y), Some(&BigRational::from_integer(sign.into())));
        }
        assert_eq!(zeta.convolve(&mu).unwrap(), IncidenceElement::delta(&order));
        assert_eq!(mu.convolve(&zeta).unwrap(), IncidenceElement::delta(&order));
        let v: Vec<_> = (0..8)
            .map(|k| BigRational::new(k.into(), 5.into()))
            .collect();
        assert_eq!(
            mu.lower_transform(&zeta.lower_transform(&v).unwrap())
                .unwrap(),
            v
        );
    }
}
