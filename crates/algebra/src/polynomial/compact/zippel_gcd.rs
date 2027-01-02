use std::{
    borrow::Cow,
    ops::ControlFlow::{self, Break, Continue},
};

use num_bigint::BigInt;
#[cfg(test)]
use num_traits::One;
use num_traits::Zero;

use super::{
    CompactPoly, GcdLimits, PackedMonomial, PolynomialError, SmallInt, Term,
    gcd_image::{GcdPlan, Target, Witness},
    union_variables,
};
#[cfg(test)]
use crate::modular::large_primes;
use crate::modular::{CrtPrimeStep, PrimePool, Zp64, large_prime_fields};

/// A normalized integer GCD problem or its answer when no primes are needed.
#[derive(Clone, Debug)]
pub enum CompactGcdPlan {
    /// Zero, monomial or equal primitive inputs were resolved during setup.
    Trivial(CompactPoly),
    /// Independent worker images can now be computed in any order.
    Modular(Box<CompactGcdSession>),
}

/// An immutable, owned problem shared by prime-image workers.
#[derive(Clone, Debug)]
pub struct CompactGcdSession {
    left: CompactPoly,
    right: CompactPoly,
    common: Term,
    plan: GcdPlan,
}

/// Transportable proposal from one prime. No field is trusted as proof.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompactGcdImage {
    /// Prime characteristic of the coefficient field.
    pub prime: u64,
    /// Deterministic specialization seed used by the worker.
    pub attempt: u64,
    /// Upper bound rank: total degree, or the sum of partial degrees.
    pub degree: u64,
    /// Canonical residues of the selected GCD or cofactor in descending
    /// lex order. Empty exactly for a coprimality proposal.
    pub terms: Vec<(PackedMonomial, u64)>,
}

/// Coordinator-local CRT state for one normalized problem.
pub struct CompactGcdLifter<'a> {
    session: &'a CompactGcdSession,
    lift: Option<CrtLift>,
}

impl CompactGcdPlan {
    /// Normalizes both inputs once and owns all data needed by the workers.
    pub fn new(left: &CompactPoly, right: &CompactPoly) -> Self {
        Self::new_with_limits(left, right, GcdLimits::default())
    }

    /// Normalizes a pair and shares the same resource limits across workers.
    pub fn new_with_limits(left: &CompactPoly, right: &CompactPoly, limits: GcdLimits) -> Self {
        match left.prepare_gcd(right) {
            Break(gcd) => Self::Trivial(gcd),
            Continue(([left, right], common)) => {
                let plan = GcdPlan::new(&left.terms, &right.terms, left.variables.len(), limits);
                Self::Modular(Box::new(CompactGcdSession {
                    left: left.into_owned(),
                    right: right.into_owned(),
                    common,
                    plan,
                }))
            }
        }
    }
}

impl CompactGcdSession {
    /// Computes one worker image. `None` means no image was available,
    /// including resource exhaustion. Use [`Self::try_image`] to distinguish
    /// a workspace limit from a bad characteristic or specialization.
    pub fn image(&self, field: Zp64, attempt: u64) -> Option<CompactGcdImage> {
        self.try_image(field, attempt).ok().flatten()
    }

    /// Returns `Ok(None)` for an unlucky field and a resource error when
    /// the attempt index or interpolation or sparse work exceeds the limits.
    pub fn try_image(
        &self,
        field: Zp64,
        attempt: u64,
    ) -> Result<Option<CompactGcdImage>, PolynomialError> {
        let image = self
            .plan
            .gcd_image([&self.left.terms, &self.right.terms], field, attempt)?;
        Ok(image.map(|(bound, terms)| CompactGcdImage {
            prime: field.characteristic(),
            attempt,
            degree: bound.rank(),
            terms,
        }))
    }

    /// Starts a fresh reconstruction without consuming or copying the inputs.
    pub fn lifter(&self) -> CompactGcdLifter<'_> {
        CompactGcdLifter {
            session: self,
            lift: None,
        }
    }

    /// Explicitly requests integer primitive PRS instead of more images.
    pub fn exact_fallback(&self) -> Result<CompactPoly, PolynomialError> {
        Ok(self
            .left
            .gcd_exact_primitive(&self.right)?
            .restore_gcd(&self.common))
    }
}

impl CompactGcdLifter<'_> {
    /// Incorporates one image, returning a certified integer GCD as soon
    /// as possible. Malformed, duplicate and unlucky images yield `Ok(None)`,
    /// as does a valid but insufficient CRT prefix. Never invokes exact PRS.
    pub fn push(&mut self, image: CompactGcdImage) -> Result<Option<CompactPoly>, PolynomialError> {
        symrs_core::check_cancelled()?;
        let Some(field) = Zp64::new(image.prime) else {
            return Ok(None);
        };
        let CompactGcdSession {
            left,
            right,
            common,
            plan,
        } = self.session;
        let Some(bound) = plan.check_image(
            [&left.terms, &right.terms],
            field,
            image.attempt,
            image.degree,
            &image.terms,
        )?
        else {
            return Ok(None);
        };
        let result = left.lift_image(right, &mut self.lift, field, bound, image.terms)?;
        Ok(result.map(|g| g.restore_gcd(common)))
    }
}

impl CompactPoly {
    /// Computes the GCD over the integers in the union of the input rings.
    /// The nonzero result has positive graded-lexicographic leading coefficient.
    ///
    /// Modular images only propose candidates. Projection degree bounds and
    /// exact integer division certify maximality. Returns a resource error
    /// if interpolation, sparse remainder work or the prime budget is exhausted.
    pub fn gcd_zp64(&self, other: &Self) -> Result<Self, PolynomialError> {
        self.gcd_zp64_with_limits(other, GcdLimits::default())
    }

    /// Computes the certified integer GCD with explicit resource bounds.
    pub fn gcd_zp64_with_limits(
        &self,
        other: &Self,
        limits: GcdLimits,
    ) -> Result<Self, PolynomialError> {
        self.gcd_with_fields(other, None, limits)
    }

    /// Computes the exact GCD using only the supplied fields for the modular
    /// phase. If they cannot certify a candidate, exact primitive PRS takes over.
    pub fn gcd_zp64_with_primes(
        &self,
        other: &Self,
        primes: &PrimePool,
    ) -> Result<Self, PolynomialError> {
        self.gcd_with_fields(
            other,
            Some(primes),
            GcdLimits::default().with_max_primes(primes.fields().count()),
        )
    }

    fn gcd_with_fields(
        &self,
        other: &Self,
        primes: Option<&PrimePool>,
        limits: GcdLimits,
    ) -> Result<Self, PolynomialError> {
        symrs_core::check_cancelled()?;
        match self.prepare_gcd(other) {
            Break(gcd) => Ok(gcd),
            Continue(([a, b], common)) => {
                let primitive = if let Some(primes) = primes {
                    match a.gcd_modular(&b, primes.fields(), limits)? {
                        Some(gcd) => gcd,
                        None => a.gcd_exact_primitive(&b)?,
                    }
                } else {
                    let count = limits.max_primes;
                    a.gcd_modular(&b, large_prime_fields(count), limits)?
                        .ok_or_else(|| {
                            PolynomialError::ResourceLimit(format!(
                                "modular GCD exhausted {count} prime attempts"
                            ))
                        })?
                };
                Ok(primitive.restore_gcd(&common))
            }
        }
    }

    fn prepare_gcd<'a>(&'a self, other: &'a Self) -> ControlFlow<Self, ([Cow<'a, Self>; 2], Term)> {
        let variables = union_variables(self.variables(), other.variables());
        let left = self.in_ring(&variables);
        let right = other.in_ring(&variables);
        if left.is_zero() {
            return Break(right.into_owned().into_positive_grlex());
        }
        if right.is_zero() {
            return Break(left.into_owned().into_positive_grlex());
        }

        let left_content = left.content();
        let right_content = right.content();
        let content = left_content.gcd(&right_content);
        let monomial = left.common_monomial(&right);
        let common = Term {
            monomial,
            coefficient: content,
        };
        if left.terms.len() == 1 || right.terms.len() == 1 {
            return Break(Self {
                variables,
                terms: vec![common],
            });
        }
        let a = Self::primitive_input(left, &left_content, &common.monomial);
        let b = Self::primitive_input(right, &right_content, &common.monomial);
        if a == b {
            Break(a.into_owned().restore_gcd(&common))
        } else {
            Continue(([a, b], common))
        }
    }

    fn restore_gcd(self, common: &Term) -> Self {
        let mut result = self.into_positive_grlex();
        for term in &mut result.terms {
            term.monomial = term
                .monomial
                .mul(&common.monomial)
                .expect("GCD degrees are bounded by the input degrees");
            term.coefficient = term.coefficient.mul(&common.coefficient);
        }
        result
    }

    fn gcd_modular(
        &self,
        other: &Self,
        fields: impl Iterator<Item = Zp64>,
        limits: GcdLimits,
    ) -> Result<Option<Self>, PolynomialError> {
        let plan = GcdPlan::new(&self.terms, &other.terms, self.variables.len(), limits);
        let mut lift = None;
        for (attempt, field) in fields.enumerate() {
            if let Some((bound, image)) =
                plan.gcd_image([&self.terms, &other.terms], field, attempt as u64)?
                && let Some(candidate) = self.lift_image(other, &mut lift, field, bound, image)?
            {
                return Ok(Some(candidate));
            }
        }
        Ok(None)
    }

    fn lift_image(
        &self,
        other: &Self,
        lift: &mut Option<CrtLift>,
        field: Zp64,
        witness: Witness,
        mut image: Vec<(PackedMonomial, u64)>,
    ) -> Result<Option<Self>, PolynomialError> {
        let Witness { bound, target } = witness;
        let degree = bound.rank();
        if degree == 0 {
            return Ok(Some(Self::constant(
                self.variables.clone(),
                SmallInt::from(1),
            )));
        }
        if let Some(state) = lift {
            if state.rejects(degree, field, target) {
                return Ok(None);
            }
            if degree < state.degree {
                *lift = None;
            }
        }
        let terms = if let Some(state) = lift {
            state.merge(field, std::mem::take(&mut image))?;
            state.symmetric_terms()
        } else {
            let p = field.characteristic();
            image
                .iter()
                .map(|&(ref monomial, r)| {
                    let signed = if r > p / 2 {
                        -((p - r) as i64)
                    } else {
                        r as i64
                    };
                    Term {
                        monomial: monomial.clone(),
                        coefficient: signed.into(),
                    }
                })
                .collect()
        };
        let candidate = Self {
            variables: self.variables.clone(),
            terms,
        }
        .primitive_part();
        // Projections only bound the GCD. Even agreeing samples over
        // an entire small field can be Frobenius aliases.
        if let Some([source, other]) = target.select([[self, other], [other, self]]) {
            if let Some(gcd) = source.div_exact(&candidate)?
                && bound.attained(&gcd.terms)
                && other.div_exact(&gcd)?.is_some()
            {
                return Ok(Some(gcd));
            }
        } else if bound.attained(&candidate.terms) && candidate.divides_both(self, other)? {
            return Ok(Some(candidate));
        }
        if lift.is_none() {
            *lift = Some(CrtLift::new(degree, target, field, image));
        }
        Ok(None)
    }

    fn divides_both(&self, a: &Self, b: &Self) -> Result<bool, PolynomialError> {
        if a.term_count().min(b.term_count()) >= 4096 {
            let active = symrs_core::ActiveCancellation::snapshot();
            let (left, right) = rayon::join(
                || active.enter(|| a.div_exact(self)),
                || active.enter(|| b.div_exact(self)),
            );
            Ok(left?.is_some() && right?.is_some())
        } else {
            Ok(a.div_exact(self)?.is_some() && b.div_exact(self)?.is_some())
        }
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
        if self.terms.last().unwrap().monomial.total_degree() == 0
            || other.terms.last().unwrap().monomial.total_degree() == 0
        {
            return PackedMonomial::zero(self.variables.len());
        }
        let mut exponents = self.terms[0].monomial.exponents().collect::<Vec<_>>();
        for term in self.terms.iter().skip(1).chain(&other.terms) {
            for (minimum, exponent) in exponents.iter_mut().zip(term.monomial.exponents()) {
                *minimum = (*minimum).min(exponent);
            }
        }
        PackedMonomial::new(&exponents)
    }

    fn primitive_input<'a>(
        mut poly: Cow<'a, Self>,
        content: &SmallInt,
        divisor: &PackedMonomial,
    ) -> Cow<'a, Self> {
        if !content.is_one() {
            poly = Cow::Owned(poly.remove_content(content));
        }
        if divisor.total_degree() != 0 {
            for term in &mut poly.to_mut().terms {
                term.monomial = term
                    .monomial
                    .div_exact(divisor)
                    .expect("monomial content divides every term");
            }
        }
        poly
    }
}

struct CrtLift {
    degree: u64,
    target: Target,
    modulus: BigInt,
    residues: Vec<(PackedMonomial, BigInt)>,
}

impl CrtLift {
    fn new(degree: u64, target: Target, field: Zp64, image: Vec<(PackedMonomial, u64)>) -> Self {
        Self {
            degree,
            target,
            modulus: field.characteristic().into(),
            residues: image.into_iter().map(|(m, c)| (m, c.into())).collect(),
        }
    }

    fn rejects(&self, degree: u64, field: Zp64, target: Target) -> bool {
        degree > self.degree
            || (degree == self.degree && self.target != target)
            || field.reduce_bigint(&self.modulus) == 0
    }

    fn merge(
        &mut self,
        field: Zp64,
        image: impl IntoIterator<Item = (PackedMonomial, u64)>,
    ) -> Result<(), symrs_core::Cancelled> {
        let step = CrtPrimeStep::new(&self.modulus, field).expect("distinct primes");
        let mut old = self.residues.iter().peekable();
        let image = image.into_iter();
        let mut merged = Vec::with_capacity(old.len().max(image.size_hint().0));
        let zero = BigInt::zero();
        for (key, value) in image {
            symrs_core::check_cancelled()?;
            while let Some((m, residue)) = old.next_if(|(m, _)| m > &key) {
                symrs_core::check_cancelled()?;
                merged.push((m.clone(), step.merge(residue, 0)));
            }
            let residue = old.next_if(|(m, _)| m == &key).map_or(&zero, |(_, c)| c);
            merged.push((key, step.merge(residue, value)));
        }
        for (m, residue) in old {
            symrs_core::check_cancelled()?;
            merged.push((m.clone(), step.merge(residue, 0)));
        }
        self.modulus = step.combined_modulus();
        self.residues = merged;
        Ok(())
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

    fn affine_power(coefficients: &[i64], constant: i64, power: u32, shift: i64) -> CompactPoly {
        let linear = Expr::add(
            coefficients
                .iter()
                .enumerate()
                .map(|(i, &c)| Expr::mul([Expr::integer(c), Expr::symbol(format!("x{}", i + 1))]))
                .chain([Expr::integer(constant)]),
        );
        let base = CompactPoly::from_polynomial(&Polynomial::from_expr(&linear).unwrap()).0;
        base.pow(power)
            .unwrap()
            .add(&CompactPoly::constant(base.variables.clone(), shift.into()))
    }

    #[test]
    fn six_variable_cross_products_are_coprime() {
        for degree in [4, 6, 14] {
            let [a, b, c, d] =
                [1, 2, 3, 4].map(|k| affine_power(&[k, 1, 1, 1, 1, 1], 0, degree, k + 2));
            let start = std::time::Instant::now();
            let num = a.mul(&d).unwrap().sub(&c.mul(&b).unwrap());
            let den = b.mul(&d).unwrap();
            let products = start.elapsed();
            assert_eq!(
                num.terms[0].coefficient,
                SmallInt::from(4i64.pow(degree) - 6i64.pow(degree))
            );
            assert_eq!(den.terms[0].coefficient, SmallInt::from(8i64.pow(degree)));
            let start = std::time::Instant::now();
            let gcd = num.gcd_zp64(&den).unwrap();
            eprintln!(
                "degree {degree} products: {products:?}; gcd: {:?}",
                start.elapsed()
            );
            assert_eq!(gcd, CompactPoly::constant(a.variables, SmallInt::from(1)));
        }
    }

    fn sparse_xy(terms: &[([u32; 2], i64)]) -> CompactPoly {
        CompactPoly::from_sorted_terms(
            vec![crate::Symbol::new("x"), crate::Symbol::new("y")],
            terms
                .iter()
                .map(|(e, c)| (PackedMonomial::new(e), SmallInt::from(*c)))
                .collect(),
        )
        .unwrap()
    }

    fn modular_session(
        a: &CompactPoly,
        b: &CompactPoly,
        limits: GcdLimits,
    ) -> Box<CompactGcdSession> {
        let CompactGcdPlan::Modular(session) = CompactGcdPlan::new_with_limits(a, b, limits) else {
            panic!("expected a nontrivial GCD");
        };
        session
    }

    #[test]
    fn brown_eligible_quadratic_beats_a_lower_main_degree() {
        let poly = |terms: &[([u32; 6], i64)]| {
            CompactPoly::from_sorted_terms(
                (1..=6)
                    .map(|i| crate::Symbol::new(format!("x{i}")))
                    .collect(),
                terms
                    .iter()
                    .map(|(e, c)| (PackedMonomial::new(e), SmallInt::from(*c)))
                    .collect(),
            )
            .unwrap()
        };
        let g = affine_power(&[1; 6], 1, 10, 0)
            .add(&poly(&[([1, 0, 0, 0, 0, 1], 3), ([0, 1, 0, 0, 1, 0], -5)]));
        assert_eq!(g.term_count(), 8008);
        let a = poly(&[
            ([2, 0, 0, 0, 0, 0], 1),
            ([0, 1, 1, 0, 0, 0], -2),
            ([0, 0, 0, 1, 0, 0], 3),
            ([0, 0, 0, 0, 1, 0], -1),
            ([0, 0, 0, 0, 0, 1], 5),
            ([0; 6], 7),
        ]);
        let b = poly(&[
            ([1, 1, 0, 0, 0, 0], 2),
            ([0, 0, 2, 0, 0, 0], 1),
            ([0, 0, 0, 1, 1, 0], -3),
            ([0, 0, 0, 0, 0, 2], 5),
            ([0; 6], -11),
        ]);
        let left = g.mul(&a).unwrap();
        let right = g.mul(&b).unwrap();
        for (f, h) in [(&left, &right), (&right, &left)] {
            let session = modular_session(f, h, GcdLimits::default());
            let image = session
                .try_image(large_prime_fields(1).next().unwrap(), 0)
                .unwrap()
                .unwrap();
            // Only a has a pure power of the main variable of degree two.
            assert_eq!(image.terms.len(), a.term_count());
            assert!(image.terms.iter().any(|(m, _)| m.exponent(0) == 2));
            assert_eq!(session.lifter().push(image).unwrap().as_ref(), Some(&g));
        }
    }

    #[test]
    fn asymmetric_interpolation_lifts_either_tiny_cofactor() {
        let a = affine_power(&[2, -1, 1, 1, 1, 1, 1], 1, 1, 0);
        let b = affine_power(&[1, 1, 1, 1, 1, 1, 1], 3, 3, 2);
        let field = large_prime_fields(1).next().unwrap();
        for (degree, terms) in [(5, 792), (6, 1716), (7, 3432)] {
            let g = affine_power(&[1; 7], 1, degree, 1);
            assert_eq!(g.term_count(), terms);
            let left = a.mul(&g).unwrap();
            let right = b.mul(&g).unwrap();
            let limits = GcdLimits::default().with_max_primes(1);
            for (f, h, expected) in [
                (&left, &right, Target::LeftCofactor),
                (&right, &left, Target::RightCofactor),
            ] {
                let start = std::time::Instant::now();
                let session = modular_session(f, h, limits);
                let image = session.try_image(field, 0).unwrap().unwrap();
                assert_eq!(image.terms.len(), a.term_count());
                assert_eq!(image.degree, u64::from(degree));
                let proof = session
                    .plan
                    .check_image(
                        [&session.left.terms, &session.right.terms],
                        field,
                        0,
                        image.degree,
                        &image.terms,
                    )
                    .unwrap()
                    .unwrap();
                assert_eq!(proof.target, expected);
                assert_eq!(session.lifter().push(image).unwrap().as_ref(), Some(&g));
                eprintln!(
                    "{expected:?} {terms} -> {} terms: {:?}",
                    a.term_count(),
                    start.elapsed()
                );
            }
            assert_eq!(left.gcd_zp64_with_limits(&right, limits).unwrap(), g);
        }
    }

    #[test]
    fn cheap_main_axis_avoids_a_degree_128_wang_multiplier() {
        let x = affine_power(&[1, 0, 0], 0, 1, 0);
        let y = affine_power(&[0, 1, 0], 0, 1, 0);
        let z = affine_power(&[0, 0, 1], 0, 1, 0);
        let g = affine_power(&[1, 1, 1], 1, 1, 0);
        let one = CompactPoly::constant(g.variables.clone(), 1.into());
        let lc = y.pow(128).unwrap().add(&z.pow(128).unwrap());
        let a = x.mul(&lc).unwrap().add(&one);
        let b = a.add(&one);
        let limits = GcdLimits::default()
            .with_max_primes(1)
            .with_max_interpolation_bytes(2048);
        let f = g.mul(&a).unwrap();
        let h = g.mul(&b).unwrap();
        assert_eq!(f.gcd_zp64_with_limits(&h, limits).unwrap(), g);
    }

    #[test]
    fn single_main_row_has_monic_cofactor_content() {
        let x = affine_power(&[1, 0, 0], 0, 1, 0);
        let a = x.mul(&affine_power(&[0, 2, 0], 3, 1, 0)).unwrap();
        let b = x.add(&affine_power(&[0, 1, 1], 1, 12, 0));
        let g = affine_power(&[0, 1, 0], 1, 8, 0)
            .mul(&affine_power(&[0, 0, 1], 1, 8, 0))
            .unwrap();
        let f = a.mul(&g).unwrap();
        let h = b.mul(&g).unwrap();
        let session = modular_session(&f, &h, GcdLimits::default());
        let image = session
            .try_image(large_prime_fields(1).next().unwrap(), 0)
            .unwrap()
            .unwrap();
        assert_eq!(image.terms.len(), a.term_count());
        assert_eq!(
            session.lifter().push(image).unwrap(),
            Some(g.in_ring(f.variables()).into_owned())
        );
    }

    #[test]
    fn substituted_cofactor_of_the_right_degree_still_needs_second_division() {
        let a = affine_power(&[1, 1], 1, 1, 0);
        let b = affine_power(&[1, 1], 0, 2, 3);
        let alternative = affine_power(&[1, 1], 2, 1, 0);
        let g = alternative.pow(5).unwrap();
        let f = g.mul(&a).unwrap();
        let h = g.mul(&b).unwrap();
        let session = modular_session(&f, &h, GcdLimits::default());
        let mut image = session
            .try_image(large_prime_fields(1).next().unwrap(), 0)
            .unwrap()
            .unwrap();
        assert_eq!(image.terms.len(), a.term_count());
        image.terms.last_mut().unwrap().1 = 2;
        let false_gcd = f.div_exact(&alternative).unwrap().unwrap();
        assert!(h.div_exact(&false_gcd).unwrap().is_none());
        assert_eq!(session.lifter().push(image).unwrap(), None);
    }

    #[test]
    fn cofactor_can_be_much_taller_than_the_other_input() {
        let g = affine_power(&[1, 1], 1, 5, 0);
        let a = affine_power(&[1, 1], 0, 1, 0).add(&CompactPoly::constant(
            g.variables.clone(),
            SmallInt::from(BigInt::one() << 2300usize),
        ));
        let b = affine_power(&[1, 1], 0, 3, 1);
        let f = a.mul(&g).unwrap();
        let h = b.mul(&g).unwrap();
        assert!(h.terms.iter().all(|term| term.coefficient.bits() < 64));
        assert_eq!(f.gcd_zp64(&h).unwrap(), g);
    }

    #[test]
    fn wang_excess_leading_factor_is_not_part_of_the_gcd() {
        let x = affine_power(&[1, 0, 0], 0, 1, 0);
        let y = affine_power(&[0, 1, 0], 0, 1, 0);
        let z = affine_power(&[0, 0, 1], 0, 1, 0);
        // Each choice of main variable has a shared nonconstant LC of degree d.
        let xy = x.mul(&y).unwrap();
        let yz = y.mul(&z).unwrap();
        let zx = z.mul(&x).unwrap();
        let g = affine_power(&[2, 3, 5], 7, 1, 0);
        let one = CompactPoly::constant(g.variables.clone(), 1.into());
        for d in [4, 6, 8] {
            let a = xy.add(&yz).add(&zx).add(&one).pow(d).unwrap().add(&one);
            let b = a.add(&one);
            require_image((g.mul(&a).unwrap(), g.mul(&b).unwrap(), g.clone()), 1);
        }
    }

    #[test]
    fn nonmonic_cofactor_restores_content_and_exclusive_axes() {
        let x = affine_power(&[1, 0, 0, 0], 0, 1, 0);
        let y = affine_power(&[0, 1, 0, 0], 0, 1, 0);
        let z = affine_power(&[0, 0, 1, 0], 0, 1, 0);
        let yz = y.mul(&z).unwrap();
        let g = x
            .mul(&y.add(&z))
            .unwrap()
            .add(&yz)
            .pow(4)
            .unwrap()
            .mul(&affine_power(&[0, 1, 1, 0], 3, 1, 0))
            .unwrap();
        let a = x
            .mul(&y)
            .unwrap()
            .add(&affine_power(&[0, 0, 1, 1], 1, 1, 0))
            .mul(&affine_power(&[0, 2, 1, 0], 9, 1, 0))
            .unwrap();
        let b = affine_power(&[1, 1, 1, 0], 2, 4, 1);
        let left = g.mul(&a).unwrap();
        let right = g.mul(&b).unwrap();
        let session = modular_session(&left, &right, GcdLimits::default());
        let image = session
            .try_image(large_prime_fields(1).next().unwrap(), 0)
            .unwrap()
            .unwrap();
        assert_eq!(image.terms.len(), a.term_count());
        let expected = g.in_ring(left.variables());
        assert_eq!(
            session.lifter().push(image).unwrap().as_ref(),
            Some(expected.as_ref())
        );
    }

    fn wide_skeleton_case(width: u32) -> Case {
        const N: usize = 14;
        let variables: Vec<_> = (0..N)
            .map(|i| crate::Symbol::new(format!("v{i:02}")))
            .collect();
        let term = |e: [u32; N]| Term {
            monomial: PackedMonomial::new(&e),
            coefficient: 1.into(),
        };
        let x = |d| {
            let mut e = [0; N];
            e[0] = d;
            term(e)
        };
        let mut terms: Vec<_> = (0..=N as u32).map(x).collect();
        for j in 1..width {
            let mut e = [0; N];
            for (i, p) in e[1..].iter_mut().enumerate() {
                *p = (j >> i) & 1;
            }
            terms.push(term(e));
        }
        for i in width.ilog2() as usize + 1..N {
            let mut e = [0; N];
            e[i] = 1;
            terms.push(term(e));
        }
        terms.sort_unstable_by(|a, b| b.monomial.cmp(&a.monomial));
        let g = CompactPoly { variables, terms };
        let a = CompactPoly {
            variables: g.variables.clone(),
            terms: vec![x(N as u32), x(0)],
        };
        let b = a.add(&CompactPoly::constant(g.variables.clone(), 1.into()));
        (a.mul(&g).unwrap(), b.mul(&g).unwrap(), g)
    }

    #[test]
    fn zippel_batch_lifts_non_simplex_multivariate_gcd() {
        let variables: Vec<_> = ["x", "y", "z"].map(crate::Symbol::new).into();
        let polynomial = |terms: Vec<([u32; 3], i64)>| {
            let mut terms: Vec<_> = terms
                .into_iter()
                .map(|(e, c)| (PackedMonomial::new(&e), SmallInt::from(c)))
                .collect();
            terms.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            CompactPoly::from_sorted_terms(variables.clone(), terms).unwrap()
        };
        for d in [15, 32, 65, 128] {
            let mut terms = vec![([2, 0, 0], 1), ([1, 1, 0], 1), ([0, 0, 7], 1)];
            terms.extend((0..=d).map(|i| ([0, i, 0], i64::from(i) + 1)));
            let g = polynomial(terms);
            // Mixed leading term prevents a total-degree simplex; the two
            // cofactors differ by one, so their gcd is independently known.
            let input = |c| {
                g.mul(&polynomial(vec![
                    ([3, 0, 0], 1),
                    ([0, d + 1, 8], 1),
                    ([0, 0, 0], c),
                ]))
                .unwrap()
            };
            let (a, b) = (input(1), input(2));
            let session = modular_session(&a, &b, GcdLimits::default().with_max_primes(1));
            let image = session
                .try_image(large_prime_fields(1).next().unwrap(), 0)
                .unwrap()
                .unwrap();
            assert_eq!(image.terms.len(), g.term_count());
            assert_eq!(session.lifter().push(image).unwrap().as_ref(), Some(&g));
            assert_eq!(session.exact_fallback().unwrap(), g);
        }
    }

    #[test]
    fn wide_skeleton_interpolation_fits_ragged_budget() {
        // 15 x-powers, only the constant slice is wide. At t=256 even the
        // first two columns of a rectangular sample table need 60 KiB.
        let limits = GcdLimits::default()
            .with_max_primes(1)
            .with_max_interpolation_bytes(16 << 10);
        for width in [64, 128, 256] {
            let (f, h, g) = wide_skeleton_case(width);
            assert_eq!(g.variables.len(), 14);
            let start = std::time::Instant::now();
            let actual = f.gcd_zp64_with_limits(&h, limits).unwrap();
            eprintln!(
                "14 variables, width {width}, {} terms: {:?}",
                g.term_count(),
                start.elapsed()
            );
            assert_eq!(actual, g);
        }
    }

    #[test]
    fn interpolation_sparse_merge_and_session_prime_limits_are_enforced() {
        let (f, h, g) = dense_five();
        let limits = GcdLimits::default()
            .with_max_interpolation_bytes(8)
            .with_max_primes(1);
        let field = large_prime_fields(1).next().unwrap();
        let session = modular_session(&f, &h, limits);
        assert!(matches!(
            session.try_image(field, 0),
            Err(PolynomialError::ResourceLimit(_))
        ));
        assert!(matches!(
            f.gcd_zp64_with_limits(&h, limits),
            Err(PolynomialError::ResourceLimit(_))
        ));
        let limits = limits.with_max_interpolation_bytes(1 << 20);
        assert_eq!(f.gcd_zp64_with_limits(&h, limits).unwrap(), g);
        let session = modular_session(&f, &h, limits);
        assert!(session.try_image(field, 0).unwrap().is_some());
        assert!(matches!(
            session.try_image(field, 1),
            Err(PolynomialError::ResourceLimit(_))
        ));
        let sparse = |c| sparse_xy(&[([30_000, 0], 1), ([15_000, 0], 1), ([0, 0], c)]);
        let (a, b) = (sparse(1), sparse(2));
        assert!(matches!(
            a.gcd_zp64_with_limits(&b, limits.with_max_sparse_merge_work(5)),
            Err(PolynomialError::ResourceLimit(_))
        ));
        assert_eq!(
            a.gcd_zp64_with_limits(&b, limits.with_max_sparse_merge_work(6))
                .unwrap(),
            CompactPoly::constant(a.variables.clone(), 1.into())
        );
    }

    #[test]
    fn derivative_cofactor_needs_three_primes_and_both_exact_divisions() {
        let linear = affine_power(&[1, 1], 0, 1, 0);
        let linear = linear.add(&CompactPoly::constant(
            linear.variables.clone(),
            SmallInt::from((BigInt::one() << 140usize) + 3),
        ));
        let base = linear
            .pow(2)
            .unwrap()
            .add(&CompactPoly::constant(linear.variables.clone(), 3.into()));
        let f = base.pow(5).unwrap();
        let h = f.partial_derivative(0);
        let g = base.pow(4).unwrap();
        let session = modular_session(&f, &h, GcdLimits::default());
        let mut lifter = session.lifter();
        for (i, field) in large_prime_fields(3).enumerate() {
            let image = session.try_image(field, i as u64).unwrap().unwrap();
            assert_eq!(image.terms.len(), linear.term_count());
            if i == 0 {
                let mut invalid = image.clone();
                invalid.terms.truncate(1);
                assert_eq!(session.lifter().push(invalid).unwrap(), None);
            }
            let candidate = lifter.push(image).unwrap();
            assert_eq!(candidate.as_ref(), (i == 2).then_some(&g));
        }
        let limits = GcdLimits::default().with_max_primes(2);
        assert!(matches!(
            f.gcd_zp64_with_limits(&h, limits),
            Err(PolynomialError::ResourceLimit(_))
        ));
        assert_eq!(
            f.gcd_zp64_with_limits(&h, limits.with_max_primes(3))
                .unwrap(),
            g
        );
        assert_eq!(f.div_exact(&g).unwrap(), Some(base));
        assert_eq!(h.div_exact(&g).unwrap(), Some(linear.scale(&10.into())));
    }

    #[test]
    fn sparse_huge_bivariate_inputs_do_not_allocate_the_degree_rectangle() {
        let g = sparse_xy(&[([1, 1], 1), ([0, 0], 1)]);
        for d in [65_535, u32::MAX - 1] {
            let product = |c| {
                g.mul(&sparse_xy(&[([d, 0], 1), ([0, d], 1), ([0, 0], c)]))
                    .unwrap()
            };
            let (a, b) = (product(1), product(2));
            assert_eq!((a.term_count(), b.term_count()), (6, 6));
            assert_eq!(
                a.gcd_modular(&b, large_prime_fields(1), GcdLimits::default())
                    .unwrap()
                    .as_ref(),
                Some(&g)
            );
            assert_eq!(a.gcd_zp64(&b).unwrap(), g);
        }
    }

    #[test]
    fn oversized_interpolation_output_is_a_resource_error_not_a_bad_prime() {
        let g = sparse_xy(&[([1, 100_000_000], 1), ([0, 1], 1), ([0, 0], 1)]);
        let product = |c| g.mul(&sparse_xy(&[([1, 0], 1), ([0, 0], c)])).unwrap();
        let (a, b) = (product(1), product(2));
        let limits = GcdLimits::default().with_max_interpolation_bytes(1 << 20);
        let session = modular_session(&a, &b, limits);
        let field = large_prime_fields(1).next().unwrap();
        assert!(matches!(
            session.try_image(field, 0),
            Err(PolynomialError::ResourceLimit(_))
        ));
        assert!(matches!(
            a.gcd_zp64_with_limits(&b, limits),
            Err(PolynomialError::ResourceLimit(_))
        ));
        // The dense table exceeds the storage guard even without a work budget.
        assert!(matches!(
            a.gcd_zp64(&b),
            Err(PolynomialError::ResourceLimit(_))
        ));
    }

    #[test]
    fn gcd_respects_large_prime_budgets_and_cancellation() {
        let (f, h, expected) = dense_five();
        let field = large_prime_fields(1).next().unwrap();
        let limits = GcdLimits::unbounded().with_max_primes(4_097);
        let session = modular_session(&f, &h, limits);
        assert!(session.try_image(field, 4_096).is_ok());
        assert!(matches!(
            session.try_image(field, 4_097),
            Err(PolynomialError::ResourceLimit(_))
        ));
        assert_eq!(
            f.gcd_zp64_with_limits(&h, GcdLimits::unbounded()),
            Ok(expected)
        );
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(
                session.try_image(field, 0),
                Err(PolynomialError::Cancelled(_))
            ));
            assert!(matches!(
                session.exact_fallback(),
                Err(PolynomialError::Cancelled(_))
            ));
            assert!(matches!(f.gcd_zp64(&h), Err(PolynomialError::Cancelled(_))));
        });
    }

    #[test]
    fn default_stream_certifies_beyond_256_primes() {
        let x = affine_power(&[1], 0, 1, 0);
        let g = x.add(&CompactPoly::constant(
            x.variables.clone(),
            SmallInt::from(BigInt::one() << 16_500usize),
        ));
        let a = g.mul(&affine_power(&[1], 1, 1, 0)).unwrap();
        let b = g.mul(&affine_power(&[1], 2, 1, 0)).unwrap();
        assert!(matches!(
            a.gcd_zp64_with_limits(&b, GcdLimits::unbounded().with_max_primes(256)),
            Err(PolynomialError::ResourceLimit(_))
        ));
        assert_eq!(a.gcd_zp64(&b).unwrap(), g);
    }

    #[test]
    fn sparse_trinomial_fill_is_bounded_before_materializing_the_frontier() {
        let d = 1u32 << 30;
        let a = sparse_xy(&[([2 * d, 0], 1), ([0, 0], 1)]);
        let b = sparse_xy(&[([d, 0], 1), ([d - 1, 0], 1), ([0, 0], 1)]);
        let limits = GcdLimits::default().with_max_sparse_merge_work(1 << 16);
        assert!(matches!(
            a.gcd_zp64_with_limits(&b, limits),
            Err(PolynomialError::ResourceLimit(_))
        ));
    }

    fn dense_seven() -> Case {
        let a = affine_power(&[3, 5, 7, 9, 11, 13, 15], 1, 7, -1);
        let b = affine_power(&[-3, -5, -7, 9, -11, -13, 15], 1, 7, 1);
        let g = affine_power(&[3, 5, 7, 9, 11, 13, -15], 1, 7, 3);
        (a.mul(&g).unwrap(), b.mul(&g).unwrap(), g)
    }

    type Case = (CompactPoly, CompactPoly, CompactPoly);

    fn dense_five() -> Case {
        let g = affine_power(&[1; 5], 1, 4, 0);
        let a = affine_power(&[2, -1, 3, 1, -1], 1, 4, 0);
        let b = affine_power(&[1, 2, -1, 3, 1], -2, 4, 0);
        (a.mul(&g).unwrap(), b.mul(&g).unwrap(), g)
    }

    fn sparse_eight(degree: u32) -> Case {
        let factor = |seed: usize| {
            let mut terms: Vec<_> = (0..19)
                .map(|i: usize| {
                    let mut e = [0; 8];
                    e[i % 8] = degree - 2 - (i / 8) as u32;
                    e[(i + seed + 1) % 8] = 1 + (i / 8) as u32;
                    e[(i + seed + 4) % 8] = 1;
                    Term {
                        monomial: PackedMonomial::new(&e),
                        coefficient: SmallInt::from((2 * i + seed + 1) as i64),
                    }
                })
                .collect();
            terms.sort_by(|a, b| b.monomial.cmp(&a.monomial));
            terms.push(Term {
                monomial: PackedMonomial::zero(8),
                coefficient: SmallInt::from(1),
            });
            CompactPoly {
                variables: (1..=8)
                    .map(|i| crate::Symbol::new(format!("x{i}")))
                    .collect(),
                terms,
            }
        };
        let g = factor(0);
        (factor(1).mul(&g).unwrap(), factor(2).mul(&g).unwrap(), g)
    }

    fn high_univariate() -> Case {
        let g = affine_power(&[1], 1, 3, 3);
        let factor = |seed: u32| CompactPoly {
            variables: g.variables.clone(),
            terms: (0..=2048u32)
                .rev()
                .map(|i| Term {
                    monomial: PackedMonomial::new(&[i]),
                    coefficient: SmallInt::from(i64::from((i * i + seed * i + seed) % 101 + 1)),
                })
                .collect(),
        };
        (factor(5).mul(&g).unwrap(), factor(13).mul(&g).unwrap(), g)
    }

    fn wide(bits: usize) -> Case {
        let a = affine_power(&[1, 2], 1, 2, 1);
        let b = affine_power(&[2, 3], 1, 2, 2);
        let g = affine_power(&[1, 1], 1, 3, 0).add(&CompactPoly::constant(
            a.variables.clone(),
            SmallInt::from(BigInt::one() << bits),
        ));
        (a.mul(&g).unwrap(), b.mul(&g).unwrap(), g)
    }

    fn require_image((a, b, g): Case, primes: usize) {
        let gcd = a
            .gcd_modular(&b, large_prime_fields(primes), GcdLimits::default())
            .unwrap();
        assert_eq!(gcd.as_ref(), Some(g.in_ring(a.variables()).as_ref()));
    }

    #[test]
    fn sessions_share_normalization_and_certify_out_of_order_images() {
        fn worker_safe<T: Send + Sync>() {}
        worker_safe::<CompactGcdPlan>();
        worker_safe::<CompactGcdImage>();
        let (a, b, g) = wide(165);
        let common = affine_power(&[0, 1], 0, 1, 0).scale(&SmallInt::from(6));
        let a = a.mul(&common).unwrap().scale(&SmallInt::from(-3));
        let b = b.mul(&common).unwrap().scale(&SmallInt::from(5));
        let expected = g.mul(&common).unwrap();
        let CompactGcdPlan::Modular(session) = CompactGcdPlan::new(&a, &b) else {
            panic!("distinct cofactors")
        };
        let mut images: Vec<_> = large_prime_fields(3)
            .enumerate()
            .map(|(i, f)| session.image(f, i as u64).unwrap())
            .collect();
        let mut lifter = session.lifter();
        let first = images.pop().unwrap();
        let mut invalid = first.clone();
        invalid.degree = 0;
        invalid.terms.clear();
        assert_eq!(lifter.push(invalid).unwrap(), None);
        let mut invalid = first.clone();
        invalid.terms[0].1 = invalid.prime;
        assert_eq!(lifter.push(invalid).unwrap(), None);
        assert_eq!(lifter.push(first.clone()).unwrap(), None);
        assert_eq!(lifter.push(first).unwrap(), None);
        assert_eq!(lifter.push(images.pop().unwrap()).unwrap(), None);
        assert_eq!(
            lifter.push(images.pop().unwrap()).unwrap(),
            Some(expected.clone())
        );
        assert_eq!(session.exact_fallback().unwrap(), expected);
    }

    #[test]
    fn sessions_short_circuit_trivial_pairs_and_restore_degree_zero_content() {
        let x = affine_power(&[1], 0, 1, 0);
        let a = affine_power(&[1], 1, 1, 0);
        for b in [CompactPoly::default(), a.clone(), x.clone()] {
            let CompactGcdPlan::Trivial(gcd) = CompactGcdPlan::new(&a, &b) else {
                panic!("trivial GCD")
            };
            assert_eq!(gcd, a.gcd_zp64(&b).unwrap());
        }
        let b = affine_power(&[1], 2, 1, 0);
        let common = x.scale(&SmallInt::from(7));
        let CompactGcdPlan::Modular(session) =
            CompactGcdPlan::new(&a.mul(&common).unwrap(), &b.mul(&common).unwrap())
        else {
            panic!("distinct cofactors")
        };
        let image = session.image(Zp64::new(5).unwrap(), 0).unwrap();
        assert!(image.terms.is_empty());
        assert_eq!(image.degree, 0);
        assert_eq!(session.lifter().push(image).unwrap(), Some(common));
    }

    #[test]
    fn dense_projection_and_degree_recheck_propagate_cancellation_and_lift_exact_gcd() {
        let (a, b, g) = high_univariate();
        let session = modular_session(&a, &b, GcdLimits::default());
        let field = large_prime_fields(1).next().unwrap();
        symrs_core::with_timeout(std::time::Duration::ZERO, || {
            assert!(matches!(
                session.try_image(field, 0),
                Err(PolynomialError::Cancelled(_))
            ));
        });
        let image = session.try_image(field, 0).unwrap().unwrap();
        let mut lifter = session.lifter();
        symrs_core::with_timeout(std::time::Duration::ZERO, || {
            assert!(matches!(
                lifter.push(image.clone()),
                Err(PolynomialError::Cancelled(_))
            ));
        });
        assert_eq!(lifter.push(image).unwrap(), Some(g));
    }

    #[test]
    fn dense_and_sparse_images_do_not_exhaust_the_modular_path() {
        require_image(dense_five(), 1);
        for degree in [10, 12] {
            require_image(sparse_eight(degree), 1);
        }
        require_image(high_univariate(), 1);
    }

    #[test]
    fn dense_degree_fourteen_reconstructs_on_the_first_prime() {
        let (a, b, g) = dense_seven();
        assert_eq!(
            (a.term_count(), b.term_count(), g.term_count()),
            (70_660, 61_918, 3432)
        );
        require_image((a, b, g), 1);
    }

    #[test]
    fn brown_corrects_nonconstant_leading_content_and_restores_invisible_factors() {
        let x = affine_power(&[1, 0, 0], 0, 1, 0);
        let y = affine_power(&[0, 1, 0], 0, 1, 0);
        let z = affine_power(&[0, 0, 1], 0, 1, 0);
        let h = y.add(&z).mul(&x).unwrap();
        let a = h.add(&y.pow(4).unwrap());
        let b = h.add(&z.pow(4).unwrap());
        let content = affine_power(&[0, 1, 0], 2, 1, 0);
        let primitive = h.add(&affine_power(&[0, 2, 3], 1, 1, 0));
        let g = content.mul(&primitive).unwrap();
        require_image((a.mul(&g).unwrap(), b.mul(&g).unwrap(), g), 1);
        let g = content.mul(&affine_power(&[0, 0, 1], 2, 1, 0)).unwrap();
        let a = affine_power(&[1, 0, 0], -3, 1, 0);
        let b = affine_power(&[1, 0, 0], -4, 1, 0);
        require_image((a.mul(&g).unwrap(), b.mul(&g).unwrap(), g), 1);
    }

    #[test]
    fn garner_keeps_lifting_beyond_twelve_primes() {
        require_image(wide(165), 3);
        require_image(wide(807), 13);
    }

    #[test]
    #[ignore = "release scaling ladder; includes two 11.8M-product exact divisions"]
    fn gcd_scaling_ladder() {
        let measure = |label: &str, (a, b, g): &Case| {
            let start = std::time::Instant::now();
            let modular = a
                .gcd_modular(b, large_prime_fields(4), GcdLimits::default())
                .unwrap();
            let direct = start.elapsed();
            assert_eq!(modular.as_ref(), Some(g));
            let start = std::time::Instant::now();
            let actual = a.gcd_zp64(b).unwrap();
            let elapsed = start.elapsed();
            assert_eq!(&actual, g);
            eprintln!(
                "{label}, terms {}/{} -> {}: modular {:.3} ms; gcd_zp64 {:.3} ms",
                a.term_count(),
                b.term_count(),
                g.term_count(),
                direct.as_secs_f64() * 1000.,
                elapsed.as_secs_f64() * 1000.
            );
        };
        measure("dense 5/4", &dense_five());
        let dense = dense_seven();
        measure("dense 7/7", &dense);
        measure("sparse 8/10", &sparse_eight(10));
        measure("univariate 2051", &high_univariate());
        measure("wide 165", &wide(165));
        let (a, b, _) = dense;
        let one = CompactPoly::constant(a.variables.clone(), SmallInt::from(1));
        measure("coprime 7/14", &(a, b.add(&one), one));
    }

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
                    left.gcd_modular(&right, large_prime_fields(12), GcdLimits::default())
                        .unwrap(),
                    Some(g.clone())
                );
                assert_eq!(left.gcd_zp64(&right).unwrap(), g);
            });
        }
    }

    #[test]
    fn cancelled_sparse_crt_merge_is_atomic_and_retryable() {
        let [p, q] = [5, 7].map(|p| Zp64::new(p).unwrap());
        let x = |e| PackedMonomial::new(&[e]);
        let mut lift = CrtLift::new(4, Target::Gcd, p, vec![(x(4), 3), (x(2), 4), (x(1), 2)]);
        let original = lift.residues.clone();
        let next = [(x(3), 6), (x(2), 5)];
        let token = symrs_core::CancellationToken::new();
        let partial = next.clone().into_iter().inspect(|(key, _)| {
            if key == &x(2) {
                token.cancel();
            }
        });
        let err = symrs_core::with_cancellation(&token, || lift.merge(q, partial));
        assert_eq!(err, Err(symrs_core::Cancelled::requested()));
        assert_eq!(lift.modulus, BigInt::from(5));
        assert_eq!(lift.residues, original);
        lift.merge(q, next).unwrap();
        assert_eq!(lift.modulus, BigInt::from(35));
        assert_eq!(
            lift.residues,
            [
                (x(4), 28.into()),
                (x(3), 20.into()),
                (x(2), 19.into()),
                (x(1), 7.into())
            ]
        );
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
            a.gcd_modular(&b, large_prime_fields(12), GcdLimits::default())
                .unwrap(),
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
            assert_eq!(
                left.gcd_modular(&right, pool.fields(), GcdLimits::default())
                    .unwrap(),
                None
            );
            assert_eq!(left.gcd_zp64_with_primes(&right, &pool).unwrap(), g);
        }
        let pool = PrimePool::new(&primes).unwrap();
        assert_eq!(
            left.gcd_modular(&right, pool.fields(), GcdLimits::default())
                .unwrap(),
            Some(g)
        );
    }
}
