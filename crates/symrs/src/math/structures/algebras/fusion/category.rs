use std::collections::BTreeMap;

use symrs_algebra::{AlgExtElem, AlgebraicExtension};
use symrs_core::Expr;

use super::{FusionError, FusionRing, cyclotomic};

/// Matrix index for the associator `(ab)c -> a(bc)` with fixed total output.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct FSymbol {
    pub inputs: [usize; 3],
    pub output: usize,
    pub left_channel: usize,
    pub right_channel: usize,
}

/// Fusion category data in a multiplicity-free basis. An admissible entry
/// omitted from the table is zero, except for unit associators, which default to one.
#[derive(Clone, Debug)]
pub struct FusionCategory {
    ring: FusionRing,
    field: AlgebraicExtension,
    entries: BTreeMap<FSymbol, AlgExtElem>,
}

impl FusionCategory {
    pub fn new(
        ring: FusionRing,
        field: AlgebraicExtension,
        entries: BTreeMap<FSymbol, Expr>,
    ) -> Result<Self, FusionError> {
        let entries = entries
            .into_iter()
            .map(|(key, value)| Ok((key, field.from_expr(&value)?)))
            .collect::<Result<_, FusionError>>()?;
        Self::from_exact(ring, field, entries)
    }

    pub fn ring(&self) -> &FusionRing {
        &self.ring
    }

    pub fn f_symbol(&self, index: FSymbol) -> Expr {
        let [a, b, c] = index.inputs;
        self.f(
            a,
            b,
            c,
            index.output,
            index.left_channel,
            index.right_channel,
        )
        .to_expr()
    }

    /// Checks the two paths around the pentagon in every four-object fusion space.
    pub fn verify_pentagon(&self) -> Result<bool, FusionError> {
        for (a, b, c) in self.ring.triples() {
            for d in self.ring.simples() {
                for e in self.outputs(a, b) {
                    for f in self.outputs(e, c) {
                        for g in self.outputs(f, d) {
                            for h in self.outputs(c, d) {
                                for i in self.outputs(b, h).filter(|&i| self.ring.admits(a, i, g)) {
                                    let short =
                                        self.f(e, c, d, g, f, h).mul(&self.f(a, b, h, g, e, i))?;
                                    let long = self.outputs(b, c).try_fold(
                                        self.field.zero(),
                                        |acc, j| {
                                            acc.add(
                                                &self
                                                    .f(a, b, c, f, e, j)
                                                    .mul(&self.f(a, j, d, g, f, i))?
                                                    .mul(&self.f(b, c, d, i, j, h))?,
                                            )
                                        },
                                    )?;
                                    if short != long {
                                        return Ok(false);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    /// Pointed Vec_(Z/n)^omega with the normalized cocycle
    /// omega(a,b,c) = exp(2 pi i * class * a * floor((b+c)/n) / n).
    pub fn cyclic_cocycle(order: usize, class: usize) -> Result<Self, FusionError> {
        let ring = FusionRing::cyclic(order)?;
        Self::pointed(ring, cyclotomic::field(order)?, |a, b, c, field| {
            let exponent = if b + c >= order {
                ((class % order) * a) % order
            } else {
                0
            };
            Ok(field.generator().pow(exponent as i64)?)
        })
    }

    /// General pointed input via a multiplication table and a normalized 3-cocycle.
    pub fn vec_group_cocycle(
        group: Vec<Vec<usize>>,
        field: AlgebraicExtension,
        cocycle: impl Fn(usize, usize, usize) -> Expr,
    ) -> Result<Self, FusionError> {
        let n = group.len();
        if n == 0
            || group
                .iter()
                .any(|row| row.len() != n || row.iter().any(|&a| a >= n))
        {
            return Err(FusionError::Invalid("invalid pointed group table"));
        }
        let duals = group
            .iter()
            .map(|row| row.iter().position(|&a| a == 0))
            .collect::<Option<Vec<_>>>()
            .ok_or(FusionError::Invalid("group inverse does not exist"))?;
        let table = &group;
        let coeff = (0..n)
            .flat_map(|a| {
                (0..n).flat_map(move |b| {
                    (0..n).map(move |c| num_bigint::BigUint::from(u8::from(table[a][b] == c)))
                })
            })
            .collect();
        let data = Self::pointed(FusionRing::new(duals, coeff)?, field, |a, b, c, field| {
            Ok(field.from_expr(&cocycle(a, b, c))?)
        })?;
        if !data.verify_pentagon()? {
            return Err(FusionError::Invalid("pointed associator is not a cocycle"));
        }
        Ok(data)
    }

    pub(super) fn fibonacci(field: AlgebraicExtension) -> Result<Self, FusionError> {
        let ring = FusionRing::fibonacci();
        let mut data = Self::scalar_associators(ring, field);
        let z = data.field.generator();
        let u = z.add(&z.inverse()?)?.inverse()?;
        for (e, f, v) in [
            (0, 0, u.clone()),
            (0, 1, data.field.one()),
            (1, 0, u.clone()),
            (1, 1, u.neg()),
        ] {
            data.entries.insert(Self::key(1, 1, 1, 1, e, f), v);
        }
        Ok(data)
    }

    pub(super) fn ising(field: AlgebraicExtension) -> Result<Self, FusionError> {
        let mut data = Self::scalar_associators(FusionRing::ising(), field);
        let z = data.field.generator();
        let u = z.pow(2)?.add(&z.pow(-2)?)?.inverse()?;
        for e in [0, 2] {
            for f in [0, 2] {
                data.entries.insert(
                    Self::key(1, 1, 1, 1, e, f),
                    if e == 2 && f == 2 { u.neg() } else { u.clone() },
                );
            }
        }
        for (a, b, c, d, e, f) in [(2, 1, 2, 1, 1, 1), (1, 2, 1, 2, 1, 1)] {
            data.entries
                .insert(Self::key(a, b, c, d, e, f), data.field.one().neg());
        }
        Ok(data)
    }

    pub(super) fn semion(field: AlgebraicExtension) -> Result<Self, FusionError> {
        Self::pointed(FusionRing::cyclic(2)?, field, |a, b, c, field| {
            Ok(if a * b * c == 1 {
                field.one().neg()
            } else {
                field.one()
            })
        })
    }

    pub(super) fn parse_coefficient(&self, x: &Expr) -> Result<AlgExtElem, FusionError> {
        Ok(self.field.from_expr(x)?)
    }

    pub(super) fn zero(&self) -> AlgExtElem {
        self.field.zero()
    }

    pub(super) fn one(&self) -> AlgExtElem {
        self.field.one()
    }

    pub(super) fn fusion_triples(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.ring.triples()
    }

    pub(super) fn admits(&self, a: usize, b: usize, c: usize) -> bool {
        self.ring
            .coefficient(a, b, c)
            .is_some_and(|x| *x != 0u8.into())
    }

    pub(super) fn can_braid(&self) -> bool {
        self.ring.verify_commutativity()
    }

    pub(super) fn outputs(&self, a: usize, b: usize) -> impl Iterator<Item = usize> + '_ {
        self.ring
            .simples()
            .filter(move |&c| self.ring.admits(a, b, c))
    }

    pub(super) fn f(
        &self,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        e: usize,
        f: usize,
    ) -> AlgExtElem {
        let key = Self::key(a, b, c, d, e, f);
        if !self.admissible(key) {
            return self.field.zero();
        }
        self.entries.get(&key).cloned().unwrap_or_else(|| {
            if key.inputs.contains(&0) {
                self.field.one()
            } else {
                self.field.zero()
            }
        })
    }

    fn from_exact(
        ring: FusionRing,
        field: AlgebraicExtension,
        entries: BTreeMap<FSymbol, AlgExtElem>,
    ) -> Result<Self, FusionError> {
        let data = Self {
            ring,
            field,
            entries,
        };
        if !data.ring.multiplicity_free() {
            return Err(FusionError::Invalid(
                "F-symbols require multiplicity-free fusion",
            ));
        }
        for (&key, value) in &data.entries {
            if !data.admissible(key) || (key.inputs.contains(&0) && !value.is_one()) {
                return Err(FusionError::Invalid(
                    "invalid F-symbol channel or unit associator",
                ));
            }
        }
        data.check_invertibility()?;
        Ok(data)
    }

    fn check_invertibility(&self) -> Result<(), FusionError> {
        for (a, b, c) in self.ring.triples() {
            for d in self.ring.simples() {
                let left: Vec<_> = self
                    .outputs(a, b)
                    .filter(|&e| self.ring.admits(e, c, d))
                    .collect();
                let right: Vec<_> = self
                    .outputs(b, c)
                    .filter(|&f| self.ring.admits(a, f, d))
                    .collect();
                let mut matrix: Vec<Vec<_>> = left
                    .iter()
                    .map(|&e| right.iter().map(|&f| self.f(a, b, c, d, e, f)).collect())
                    .collect();
                for k in 0..matrix.len() {
                    let pivot = (k..matrix.len())
                        .find(|&i| !matrix[i][k].is_zero())
                        .ok_or(FusionError::Invalid("singular associator"))?;
                    matrix.swap(k, pivot);
                    for i in k + 1..matrix.len() {
                        let scale = matrix[i][k].div(&matrix[k][k])?;
                        for j in k + 1..matrix.len() {
                            matrix[i][j] = matrix[i][j].sub(&scale.mul(&matrix[k][j])?)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn admissible(&self, key: FSymbol) -> bool {
        let [a, b, c] = key.inputs;
        let FSymbol {
            output: d,
            left_channel: e,
            right_channel: f,
            ..
        } = key;
        [a, b, c, d, e, f].into_iter().all(|i| i < self.ring.rank())
            && self.ring.admits(a, b, e)
            && self.ring.admits(e, c, d)
            && self.ring.admits(b, c, f)
            && self.ring.admits(a, f, d)
    }

    fn key(a: usize, b: usize, c: usize, d: usize, e: usize, f: usize) -> FSymbol {
        FSymbol {
            inputs: [a, b, c],
            output: d,
            left_channel: e,
            right_channel: f,
        }
    }

    fn scalar_associators(ring: FusionRing, field: AlgebraicExtension) -> Self {
        let mut data = Self {
            ring,
            field,
            entries: BTreeMap::new(),
        };
        for (a, b, c) in data.ring.triples() {
            for (d, e, f) in data.ring.triples() {
                let key = Self::key(a, b, c, d, e, f);
                if data.admissible(key) {
                    data.entries.insert(key, data.field.one());
                }
            }
        }
        data
    }

    fn pointed(
        ring: FusionRing,
        field: AlgebraicExtension,
        coefficient: impl Fn(
            usize,
            usize,
            usize,
            &AlgebraicExtension,
        ) -> Result<AlgExtElem, FusionError>,
    ) -> Result<Self, FusionError> {
        let mut entries = BTreeMap::new();
        let product = |a, b| {
            ring.simples()
                .find(|&c| ring.admits(a, b, c))
                .expect("pointed product")
        };
        for (a, b, c) in ring.triples() {
            let e = product(a, b);
            let f = product(b, c);
            let d = product(e, c);
            entries.insert(Self::key(a, b, c, d, e, f), coefficient(a, b, c, &field)?);
        }
        Self::from_exact(ring, field, entries)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pointed_nonabelian_category_keeps_ordered_fusion_rules() {
        // S3 as Z3 ⋊ Z2, encoded by a + 3b.
        let table = (0..6)
            .map(|x| {
                (0..6)
                    .map(|y| {
                        let (a, b, c, d) = (x % 3, x / 3, y % 3, y / 3);
                        ((a + if b == 0 { c } else { 3 - c }) % 3) + 3 * ((b + d) % 2)
                    })
                    .collect()
            })
            .collect();
        let category =
            FusionCategory::vec_group_cocycle(table, cyclotomic::field(1).unwrap(), |_, _, _| {
                Expr::integer(1)
            })
            .unwrap();
        assert!(!category.ring().verify_commutativity());
        assert!(category.verify_pentagon().unwrap());
        assert_eq!(
            category.ring().quantum_dimensions().unwrap(),
            vec![Expr::integer(1); 6]
        );
    }
}
