//! Projection operations on an exact Gram–Schmidt decomposition.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;

use super::GramSchmidt;

pub(super) trait Projection {
    fn project_target(&self, target: &[BigRational]) -> Vec<BigRational>;
    fn nearest_plane_coefficients(&self, target: &[BigRational]) -> Vec<BigInt>;
    fn projected_distance(&self, target: &[BigRational], coefficients: &[BigInt]) -> BigRational;
    fn projected_contribution(&self, level: usize, offset: &BigRational) -> BigRational;
    fn higher_row_contribution(&self, level: usize, higher: &[BigInt]) -> BigRational;
}

impl Projection for GramSchmidt {
    fn project_target(&self, target: &[BigRational]) -> Vec<BigRational> {
        self.orthogonal_rows()
            .iter()
            .zip(self.squared_norms())
            .map(|(row, norm)| dot(target, row) / norm)
            .collect()
    }

    fn nearest_plane_coefficients(&self, target: &[BigRational]) -> Vec<BigInt> {
        let mut coefficients = vec![BigInt::zero(); target.len()];
        for i in (0..target.len()).rev() {
            let center = &target[i] - self.higher_row_contribution(i, &coefficients[i + 1..]);
            coefficients[i] = nearest_integer(&center);
        }
        coefficients
    }

    fn projected_distance(&self, target: &[BigRational], coefficients: &[BigInt]) -> BigRational {
        target
            .iter()
            .enumerate()
            .map(|(i, coordinate)| {
                let offset = BigRational::from_integer(coefficients[i].clone())
                    + self.higher_row_contribution(i, &coefficients[i + 1..])
                    - coordinate;
                self.projected_contribution(i, &offset)
            })
            .sum()
    }

    fn projected_contribution(&self, level: usize, offset: &BigRational) -> BigRational {
        offset * offset * &self.squared_norms()[level]
    }

    fn higher_row_contribution(&self, level: usize, higher: &[BigInt]) -> BigRational {
        self.coefficients()[level + 1..][..higher.len()]
            .iter()
            .zip(higher)
            .filter(|(_, c)| !c.is_zero())
            .map(|(row, c)| &row[level] * BigRational::from_integer(c.clone()))
            .sum()
    }
}

pub(super) fn dot(left: &[BigRational], right: &[BigRational]) -> BigRational {
    assert_eq!(left.len(), right.len(), "dot-product dimensions agree");
    left.iter().zip(right).map(|(l, r)| l * r).sum()
}

pub(super) fn nearest_integer(value: &BigRational) -> BigInt {
    value.round().to_integer()
}
