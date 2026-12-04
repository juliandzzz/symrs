use std::collections::BTreeMap;

use num_bigint::{BigInt, BigUint};
use num_traits::{One, Zero};

use super::{LieSuperalgebra, Parity, SuperalgebraError, lie::Kind};

pub type WeightMultiplicities = BTreeMap<Vec<BigInt>, BigUint>;

impl LieSuperalgebra {
    /// Character of the type-I Kac module with dominant integral even highest
    /// weight, in the distinguished Borel of gl(m|n) or sl(m|n).
    pub fn kac_character(
        &self,
        highest_weight: &[i64],
    ) -> Result<WeightMultiplicities, SuperalgebraError> {
        let (kind, even, odd) = self.family();
        if kind == Kind::Osp {
            return Err(SuperalgebraError::Invalid(
                "use an explicit orthosymplectic even character",
            ));
        }
        if highest_weight.len() != even + odd {
            return Err(SuperalgebraError::Invalid("weight dimension mismatch"));
        }
        let (left, right) = highest_weight.split_at(even);
        let left = gl_character(left)?;
        let right = gl_character(right)?;
        let mut even_character = BTreeMap::new();
        for (a, x) in left {
            for (b, y) in &right {
                let mut weight = a.clone();
                weight.extend(b.iter().cloned());
                even_character.insert(weight, &x * y);
            }
        }
        self.kac_induce(&even_character)
    }

    /// Induces a known even character for a type-I superalgebra by the
    /// exterior character of its negative odd space. For sl, weights are
    /// kept in the ambient gl convention, including the central coordinate.
    pub fn kac_induce(
        &self,
        even_character: &WeightMultiplicities,
    ) -> Result<WeightMultiplicities, SuperalgebraError> {
        let (kind, even, odd) = self.family();
        let rank = if kind == Kind::Osp {
            if even != 2 && even * odd != 0 {
                return Err(SuperalgebraError::Invalid(
                    "orthosymplectic Kac induction requires type I",
                ));
            }
            even / 2 + odd / 2
        } else {
            even + odd
        };
        if even_character.keys().any(|weight| weight.len() != rank) {
            return Err(SuperalgebraError::Invalid("weight dimension mismatch"));
        }
        let mut induced = even_character.clone();
        induced.retain(|_, multiplicity| !multiplicity.is_zero());
        for (root, _) in self
            .root_system()
            .positive_roots()
            .filter(|(_, parity)| *parity == Parity::Odd)
        {
            let shifted: Vec<_> = induced
                .iter()
                .map(|(weight, multiplicity)| {
                    (
                        weight.iter().zip(root).map(|(x, &a)| x - a).collect(),
                        multiplicity.clone(),
                    )
                })
                .collect();
            for (weight, multiplicity) in shifted {
                *induced.entry(weight).or_default() += multiplicity;
            }
        }
        Ok(induced)
    }

    pub fn kac_dimension(&self, highest_weight: &[i64]) -> Result<BigUint, SuperalgebraError> {
        let (kind, even, odd) = self.family();
        if kind == Kind::Osp {
            return Err(SuperalgebraError::Invalid(
                "use an explicit orthosymplectic even character",
            ));
        }
        if highest_weight.len() != even + odd {
            return Err(SuperalgebraError::Invalid("weight dimension mismatch"));
        }
        let (left, right) = highest_weight.split_at(even);
        let dimension = weyl_dimension(left)? * weyl_dimension(right)?;
        Ok(dimension << (even * odd))
    }
}

fn gl_character(highest: &[i64]) -> Result<WeightMultiplicities, SuperalgebraError> {
    verify_dominance(highest)?;
    let mut result = BTreeMap::new();
    gelfand_tsetlin(highest, &mut Vec::with_capacity(highest.len()), &mut result);
    Ok(result)
}

fn gelfand_tsetlin(row: &[i64], coordinates: &mut Vec<BigInt>, result: &mut WeightMultiplicities) {
    if row.is_empty() {
        *result
            .entry(coordinates.iter().rev().cloned().collect())
            .or_default() += 1u32;
        return;
    }
    let weight: BigInt = row.iter().map(|&x| BigInt::from(x)).sum();
    interlacing_rows(row, &mut Vec::with_capacity(row.len() - 1), &mut |child| {
        coordinates.push(&weight - child.iter().map(|&x| BigInt::from(x)).sum::<BigInt>());
        gelfand_tsetlin(child, coordinates, result);
        coordinates.pop();
    });
}

fn interlacing_rows(parent: &[i64], row: &mut Vec<i64>, consume: &mut impl FnMut(&[i64])) {
    let i = row.len();
    if i + 1 == parent.len() {
        consume(row);
        return;
    }
    for x in parent[i + 1]..=parent[i] {
        row.push(x);
        interlacing_rows(parent, row, consume);
        row.pop();
    }
}

fn weyl_dimension(weight: &[i64]) -> Result<BigUint, SuperalgebraError> {
    verify_dominance(weight)?;
    let mut numerator = BigInt::one();
    let mut denominator = BigInt::one();
    for (i, &a) in weight.iter().enumerate() {
        for (j, &b) in weight.iter().enumerate().skip(i + 1) {
            numerator *= BigInt::from(a) - b + (j - i);
            denominator *= j - i;
        }
    }
    Ok((numerator / denominator)
        .to_biguint()
        .expect("positive Weyl dimension"))
}

fn verify_dominance(weight: &[i64]) -> Result<(), SuperalgebraError> {
    if weight.windows(2).any(|pair| pair[0] < pair[1]) {
        return Err(SuperalgebraError::Invalid(
            "even highest weight must be dominant",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kac_character_has_weyl_times_exterior_dimension_and_nontrivial_multiplicities() {
        let algebra = LieSuperalgebra::gl(2, 1).unwrap();
        let weight = [2, 0, 1];
        let character = algebra.kac_character(&weight).unwrap();
        assert_eq!(
            algebra.kac_dimension(&weight).unwrap(),
            BigUint::from(12u32)
        );
        assert_eq!(character.values().sum::<BigUint>(), BigUint::from(12u32));
        assert_eq!(
            character[&vec![1.into(), 0.into(), 2.into()]],
            BigUint::from(2u32)
        );
    }

    #[test]
    fn type_i_orthosymplectic_exterior_character_has_expected_size() {
        let algebra = LieSuperalgebra::osp(2, 2).unwrap();
        let trivial = BTreeMap::from([(vec![0.into(); 3], BigUint::one())]);
        assert_eq!(
            algebra
                .kac_induce(&trivial)
                .unwrap()
                .values()
                .sum::<BigUint>(),
            BigUint::from(16u32)
        );
        assert!(
            LieSuperalgebra::osp(3, 2)
                .unwrap()
                .kac_induce(&trivial)
                .is_err()
        );
    }
}
