use std::cmp::Ordering;

use num_bigint::BigInt;
use num_traits::{One, Zero};

use super::{
    CompactPoly, PackedMonomial, PolynomialError, SmallInt, Term, gcd_image::gcd_image,
    union_variables,
};
#[cfg(test)]
use crate::modular::large_primes;
use crate::modular::{PrimePool, Zp64, crt_bigint, large_prime_fields};

impl CompactPoly {
    /// Computes the GCD over the integers in the union of the input rings.
    /// The nonzero result has positive graded-lexicographic leading coefficient.
    ///
    /// Modular images only propose candidates. A total-degree upper bound and
    /// exact integer division certify maximality; exhausted images use exact PRS.
    pub fn gcd_zp64(&self, other: &Self) -> Result<Self, PolynomialError> {
        self.gcd_with_fields(other, large_prime_fields(12))
    }

    /// Computes the exact GCD using only the supplied fields for the modular
    /// phase. If they cannot certify a candidate, exact primitive PRS takes over.
    pub fn gcd_zp64_with_primes(
        &self,
        other: &Self,
        primes: &PrimePool,
    ) -> Result<Self, PolynomialError> {
        self.gcd_with_fields(other, primes.fields())
    }

    fn gcd_with_fields(
        &self,
        other: &Self,
        fields: impl Iterator<Item = Zp64>,
    ) -> Result<Self, PolynomialError> {
        let variables = union_variables(self.variables(), other.variables());
        let left = self.in_ring(&variables);
        let right = other.in_ring(&variables);
        if left.is_zero() {
            return Ok(right.into_owned().into_positive_grlex());
        }
        if right.is_zero() {
            return Ok(left.into_owned().into_positive_grlex());
        }

        let left_content = left.content();
        let right_content = right.content();
        let content = left_content.gcd(&right_content);
        let monomial = left.common_monomial(&right);
        if left.terms.len() == 1 || right.terms.len() == 1 {
            return Ok(Self {
                variables,
                terms: vec![Term {
                    monomial,
                    coefficient: content,
                }],
            });
        }
        let a = left
            .remove_content(&left_content)
            .remove_monomial(&monomial);
        let b = right
            .remove_content(&right_content)
            .remove_monomial(&monomial);
        let primitive = if a == b {
            a
        } else if let Some(candidate) = a.gcd_modular(&b, fields)? {
            candidate
        } else {
            a.gcd_exact_primitive(&b)?
        };
        let mut result = primitive.into_positive_grlex();
        for term in &mut result.terms {
            term.monomial = term
                .monomial
                .mul(&monomial)
                .expect("GCD degrees are bounded by the input degrees");
            term.coefficient = term.coefficient.mul(&content);
        }
        Ok(result)
    }

    fn gcd_modular(
        &self,
        other: &Self,
        fields: impl Iterator<Item = Zp64>,
    ) -> Result<Option<Self>, PolynomialError> {
        let a = self.leading_grlex().expect("nonzero primitive input");
        let b = other.leading_grlex().expect("nonzero primitive input");
        let leading_bound = a.coefficient.gcd(&b.coefficient);
        let degrees = (a.monomial.total_degree(), b.monomial.total_degree());
        let mut active = vec![false; self.variables.len()];
        for term in self.terms.iter().chain(&other.terms) {
            for (slot, exponent) in active.iter_mut().zip(term.monomial.exponents()) {
                *slot |= exponent != 0;
            }
        }
        let active = active
            .iter()
            .enumerate()
            .filter_map(|(i, &used)| used.then_some(i))
            .collect::<Vec<_>>();
        let mut lift = None::<CrtLift>;
        // Each prime gets a new direction and shift grid; exact PRS owns the hard tail.
        for (attempt, field) in fields.enumerate() {
            let bound = leading_bound.reduce_zp64(field);
            if bound == 0 {
                continue;
            }
            let left = self.field_terms(field, &active);
            let right = other.field_terms(field, &active);
            let Some((degree, image)) =
                gcd_image(field, &left, &right, active.len(), degrees, attempt as u64)
            else {
                continue;
            };
            if degree == 0 {
                return Ok(Some(Self::constant(
                    self.variables.clone(),
                    SmallInt::from(1),
                )));
            }
            if lift.as_ref().is_some_and(|state| degree > state.degree) {
                continue;
            }
            if lift.as_ref().is_none_or(|state| degree < state.degree) {
                lift = Some(CrtLift::new(degree));
            }
            let state = lift.as_mut().unwrap();
            let mut powers = vec![0; self.variables.len()];
            let mut image = image
                .into_iter()
                .map(|(exponents, residue)| {
                    for (&index, &exponent) in active.iter().zip(&exponents) {
                        powers[index] = exponent;
                    }
                    (PackedMonomial::new(&powers), residue)
                })
                .collect::<Vec<_>>();
            let Some((_, leading)) = image.iter().max_by(|a, b| a.0.cmp_grlex(&b.0)) else {
                continue;
            };
            let scale = field
                .div(bound, *leading)
                .expect("image leading residue is nonzero");
            for (_, residue) in &mut image {
                *residue = field.mul(*residue, scale);
            }
            image.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            state.merge(field, image);
            let candidate = Self {
                variables: self.variables.clone(),
                terms: state.symmetric_terms(),
            }
            .primitive_part();
            // Degree preservation on the line bounds the *integer* GCD degree
            // from above, even if a specialization gains a spurious factor.
            if candidate
                .leading_grlex()
                .is_some_and(|term| term.monomial.total_degree() == degree)
                && self.div_exact(&candidate)?.is_some()
                && other.div_exact(&candidate)?.is_some()
            {
                return Ok(Some(candidate));
            }
        }
        Ok(None)
    }

    fn field_terms(&self, field: Zp64, active: &[usize]) -> Vec<(Box<[u32]>, u64)> {
        self.terms
            .iter()
            .filter_map(|term| {
                let residue = term.coefficient.reduce_zp64(field);
                (residue != 0).then(|| {
                    (
                        active.iter().map(|&i| term.monomial.exponent(i)).collect(),
                        residue,
                    )
                })
            })
            .collect()
    }

    fn leading_grlex(&self) -> Option<&Term> {
        self.terms
            .iter()
            .max_by(|a, b| a.monomial.cmp_grlex(&b.monomial))
    }

    fn into_positive_grlex(mut self) -> Self {
        if self
            .leading_grlex()
            .is_some_and(|term| term.coefficient.is_negative())
        {
            for term in &mut self.terms {
                term.coefficient = term.coefficient.neg();
            }
        }
        self
    }

    fn common_monomial(&self, other: &Self) -> PackedMonomial {
        let mut exponents = self.terms[0].monomial.exponents().collect::<Vec<_>>();
        for term in self.terms.iter().skip(1).chain(&other.terms) {
            for (minimum, exponent) in exponents.iter_mut().zip(term.monomial.exponents()) {
                *minimum = (*minimum).min(exponent);
            }
        }
        PackedMonomial::new(&exponents)
    }

    fn remove_monomial(mut self, divisor: &PackedMonomial) -> Self {
        if divisor.total_degree() != 0 {
            for term in &mut self.terms {
                term.monomial = term
                    .monomial
                    .div_exact(divisor)
                    .expect("monomial content divides every term");
            }
        }
        self
    }
}

struct CrtLift {
    degree: u64,
    modulus: BigInt,
    residues: Vec<(PackedMonomial, BigInt)>,
}

impl CrtLift {
    fn new(degree: u64) -> Self {
        Self {
            degree,
            modulus: BigInt::one(),
            residues: Vec::new(),
        }
    }

    fn merge(&mut self, field: Zp64, image: Vec<(PackedMonomial, u64)>) {
        let prime = BigInt::from(field.characteristic());
        if self.modulus.is_one() {
            self.residues = image
                .into_iter()
                .map(|(key, value)| (key, value.into()))
                .collect();
            self.modulus = prime;
            return;
        }
        let merge = |old: BigInt, value: u64| {
            crt_bigint(&[(old, self.modulus.clone()), (value.into(), prime.clone())])
                .expect("successive image primes are distinct")
                .0
        };
        let mut old = std::mem::take(&mut self.residues).into_iter().peekable();
        let mut new = image.into_iter().peekable();
        let mut merged = Vec::with_capacity(old.len().max(new.len()));
        while let (Some((a, _)), Some((b, _))) = (old.peek(), new.peek()) {
            match a.cmp(b) {
                Ordering::Greater => {
                    let (key, residue) = old.next().unwrap();
                    merged.push((key, merge(residue, 0)));
                }
                Ordering::Less => {
                    let (key, residue) = new.next().unwrap();
                    merged.push((key, merge(BigInt::zero(), residue)));
                }
                Ordering::Equal => {
                    let (key, residue) = old.next().unwrap();
                    let (_, next) = new.next().unwrap();
                    merged.push((key, merge(residue, next)));
                }
            }
        }
        merged.extend(old.map(|(key, residue)| (key, merge(residue, 0))));
        merged.extend(new.map(|(key, residue)| (key, merge(BigInt::zero(), residue))));
        self.residues = merged;
        self.modulus *= prime;
    }

    fn symmetric_terms(&self) -> Vec<Term> {
        let midpoint = &self.modulus >> 1;
        self.residues
            .iter()
            .map(|(monomial, residue)| Term {
                monomial: monomial.clone(),
                coefficient: SmallInt::from(if residue > &midpoint {
                    residue - &self.modulus
                } else {
                    residue.clone()
                }),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Polynomial};

    #[test]
    fn large_affine_grid_gives_the_same_certified_gcd_across_pools() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let compact = |expr| CompactPoly::from_polynomial(&Polynomial::from_expr(&expr).unwrap()).0;
        let g = compact(Expr::add([
            Expr::pow(x.clone(), 32).unwrap(),
            Expr::pow(y, 32).unwrap(),
            Expr::integer(1),
        ]));
        let left = g
            .mul(&compact(Expr::add([x.clone(), Expr::integer(3)])))
            .unwrap();
        let right = g.mul(&compact(Expr::add([x, Expr::integer(5)]))).unwrap();
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                assert_eq!(
                    left.gcd_modular(&right, large_prime_fields(12)).unwrap(),
                    Some(g.clone())
                );
                assert_eq!(left.gcd_zp64(&right).unwrap(), g);
            });
        }
    }

    #[test]
    fn modular_lift_recovers_missing_support_across_multiple_primes() {
        let [x, y, z, t, u] = ["x", "y", "z", "t", "u"].map(Expr::symbol);
        let p = BigInt::from(large_primes(1).next().unwrap());
        let g = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::mul([Expr::integer(p), y.clone(), z.clone()]),
            Expr::mul([Expr::integer(BigInt::one() << 124), u]),
            Expr::integer(1),
        ]);
        let compact = |expr| CompactPoly::from_polynomial(&Polynomial::from_expr(&expr).unwrap()).0;
        let g = compact(g);
        let a = g
            .mul(&compact(Expr::add([
                x.clone(),
                t.clone(),
                Expr::integer(2),
            ])))
            .unwrap();
        let b = g
            .mul(&compact(Expr::add([x, t, Expr::integer(3)])))
            .unwrap();
        assert_eq!(
            a.gcd_modular(&b, large_prime_fields(12)).unwrap(),
            Some(g.in_ring(a.variables()).into_owned())
        );
    }

    #[test]
    fn lower_degree_images_reset_unlucky_crt_before_lifting() {
        let compact = |expr| CompactPoly::from_polynomial(&Polynomial::from_expr(&expr).unwrap()).0;
        let x = Expr::symbol("x");
        let g = compact(Expr::add([x.clone(), Expr::integer(12_500)]));
        let x2 = Expr::pow(x, 2).unwrap();
        let left = g
            .mul(&compact(Expr::add([x2.clone(), Expr::integer(2)])))
            .unwrap();
        let right = g
            .mul(&compact(Expr::add([x2, Expr::integer(387)])))
            .unwrap();
        let primes = [5, 7, 11, 13, 17, 19, 23];
        for count in [3, 6] {
            let pool = PrimePool::new(&primes[..count]).unwrap();
            assert_eq!(left.gcd_modular(&right, pool.fields()).unwrap(), None);
            assert_eq!(left.gcd_zp64_with_primes(&right, &pool).unwrap(), g);
        }
        let pool = PrimePool::new(&primes).unwrap();
        assert_eq!(left.gcd_modular(&right, pool.fields()).unwrap(), Some(g));
    }
}
