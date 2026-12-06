use std::collections::BTreeMap;

use symrs_algebra::AlgExtElem;
use symrs_core::Expr;

use super::{FusionCategory, FusionError, cyclotomic};

/// Fusion channel for braiding the ordered pair of simples.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct RSymbol {
    pub inputs: [usize; 2],
    pub output: usize,
}

#[derive(Clone, Debug)]
pub struct BraidedFusionCategory {
    category: FusionCategory,
    entries: BTreeMap<RSymbol, AlgExtElem>,
}

impl BraidedFusionCategory {
    pub fn new(
        category: FusionCategory,
        entries: BTreeMap<RSymbol, Expr>,
    ) -> Result<Self, FusionError> {
        let entries = entries
            .into_iter()
            .map(|(key, x)| Ok((key, category.parse_coefficient(&x)?)))
            .collect::<Result<_, FusionError>>()?;
        Self::from_exact(category, entries)
    }

    pub fn category(&self) -> &FusionCategory {
        &self.category
    }

    pub fn r_symbol(&self, index: RSymbol) -> Option<Expr> {
        let [a, b] = index.inputs;
        if !self.category.admits(a, b, index.output) {
            return None;
        }
        Some(self.r(a, b, index.output).to_expr())
    }

    /// Checks the hexagon for the braiding and for the reversed braiding.
    pub fn verify_hexagon(&self) -> Result<bool, FusionError> {
        let cat = &self.category;
        for (a, b, c) in cat.fusion_triples() {
            for e in cat.outputs(a, b) {
                for g in cat.outputs(e, c) {
                    for f in cat.outputs(c, a).filter(|&f| cat.admits(b, f, g)) {
                        for reverse in [false, true] {
                            let crossing = |x, y, z| {
                                if reverse {
                                    self.r(y, x, z).inverse()
                                } else {
                                    Ok(self.r(x, y, z))
                                }
                            };
                            let short = if cat.admits(a, c, f) {
                                crossing(a, b, e)?
                                    .mul(&cat.f(b, a, c, g, e, f))?
                                    .mul(&crossing(a, c, f)?)?
                            } else {
                                cat.zero()
                            };
                            let long = cat
                                .outputs(b, c)
                                .filter(|&h| cat.admits(a, h, g))
                                .try_fold(cat.zero(), |acc, h| {
                                    acc.add(
                                        &cat.f(a, b, c, g, e, h)
                                            .mul(&crossing(a, h, g)?)?
                                            .mul(&cat.f(b, c, a, g, h, f))?,
                                    )
                                })?;
                            if short != long {
                                return Ok(false);
                            }
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    pub fn fibonacci() -> Result<Self, FusionError> {
        let field = cyclotomic::field(10)?;
        let z = field.generator();
        Self::from_exact(
            FusionCategory::fibonacci(field)?,
            [
                (Self::key(1, 1, 0), z.pow(-4)?),
                (Self::key(1, 1, 1), z.pow(3)?),
            ]
            .into(),
        )
    }

    pub fn ising() -> Result<Self, FusionError> {
        let field = cyclotomic::field(16)?;
        let z = field.generator();
        Self::from_exact(
            FusionCategory::ising(field)?,
            [
                (Self::key(1, 1, 0), z.pow(-1)?),
                (Self::key(1, 1, 2), z.pow(3)?),
                (Self::key(1, 2, 1), z.pow(-4)?),
                (Self::key(2, 1, 1), z.pow(-4)?),
                (Self::key(2, 2, 0), z.pow(8)?),
            ]
            .into(),
        )
    }

    pub fn semion() -> Result<Self, FusionError> {
        let field = cyclotomic::field(4)?;
        let phase = field.generator();
        Self::from_exact(
            FusionCategory::semion(field)?,
            [(Self::key(1, 1, 0), phase)].into(),
        )
    }

    fn from_exact(
        category: FusionCategory,
        entries: BTreeMap<RSymbol, AlgExtElem>,
    ) -> Result<Self, FusionError> {
        if !category.can_braid() {
            return Err(FusionError::Invalid(
                "braiding requires commutative fusion rules",
            ));
        }
        for (key, value) in &entries {
            let [a, b] = key.inputs;
            if !category.admits(a, b, key.output)
                || value.is_zero()
                || ((a == 0 || b == 0) && !value.is_one())
            {
                return Err(FusionError::Invalid(
                    "invalid R-symbol channel, value or unit braiding",
                ));
            }
        }
        for (a, b, c) in category
            .fusion_triples()
            .filter(|&(a, b, c)| a != 0 && b != 0 && category.admits(a, b, c))
        {
            if !entries.contains_key(&Self::key(a, b, c)) {
                return Err(FusionError::Invalid("missing R-symbol"));
            }
        }
        Ok(Self { category, entries })
    }

    fn r(&self, a: usize, b: usize, c: usize) -> AlgExtElem {
        if a == 0 || b == 0 {
            self.category.one()
        } else {
            self.entries[&Self::key(a, b, c)].clone()
        }
    }

    fn key(a: usize, b: usize, c: usize) -> RSymbol {
        RSymbol {
            inputs: [a, b],
            output: c,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_canonical_pentagons_and_both_hexagons() {
        for category in [
            BraidedFusionCategory::fibonacci(),
            BraidedFusionCategory::ising(),
            BraidedFusionCategory::semion(),
        ] {
            let category = category.unwrap();
            assert!(category.category.verify_pentagon().unwrap());
            assert!(category.verify_hexagon().unwrap());
        }
        assert!(
            FusionCategory::cyclic_cocycle(3, 2)
                .unwrap()
                .verify_pentagon()
                .unwrap()
        );
    }

    #[test]
    fn detects_incompatible_semion_associator_and_braiding() {
        let mut data = BraidedFusionCategory::semion().unwrap();
        data.entries
            .insert(BraidedFusionCategory::key(1, 1, 0), data.category.one());
        assert!(!data.verify_hexagon().unwrap());
    }
}
