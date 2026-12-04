use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use rayon::prelude::*;
use symrs_core::{DomainCondition, Expr, Symbol, substitute};

use crate::math::simplify_elementary;

use super::CliffordError;

/// The diagonal metric, with positive basis vectors first, then negative, then null.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MetricSignature {
    p: usize,
    q: usize,
    r: usize,
}

/// A sparse exact Clifford element. Blade masks encode ascending exterior
/// basis order: bit `i` denotes the `i`th basis vector, and mask zero is scalar.
/// Scalar restrictions apply to the entire element, even if a product or grade
/// projection eliminates the coefficient that introduced them.
#[derive(Clone, Debug)]
pub struct Multivector {
    signature: MetricSignature,
    terms: BTreeMap<u16, Expr>,
    guard: Expr,
}

impl MetricSignature {
    pub const MAX_DIMENSION: usize = 12;
    pub const G3: Self = Self { p: 3, q: 0, r: 0 };
    pub const STA: Self = Self { p: 1, q: 3, r: 0 };
    pub const PGA_3D: Self = Self { p: 3, q: 0, r: 1 };
    pub const CGA_3D: Self = Self { p: 4, q: 1, r: 0 };

    pub fn new(p: usize, q: usize, r: usize) -> Result<Self, CliffordError> {
        if p.saturating_add(q).saturating_add(r) > Self::MAX_DIMENSION {
            return Err(CliffordError::DimensionLimit(Self::MAX_DIMENSION));
        }
        Ok(Self { p, q, r })
    }

    pub fn dimension(self) -> usize {
        self.p + self.q + self.r
    }

    pub fn basis_square(self, index: usize) -> Result<i32, CliffordError> {
        match index {
            i if i < self.p => Ok(1),
            i if i < self.p + self.q => Ok(-1),
            i if i < self.dimension() => Ok(0),
            i => Err(CliffordError::BasisIndex(i)),
        }
    }

    pub fn pseudoscalar_mask(self) -> u16 {
        low_bits(self.dimension())
    }

    fn check_blade(self, mask: u16) -> Result<(), CliffordError> {
        if mask > self.pseudoscalar_mask() {
            return Err(CliffordError::InvalidBlade(mask));
        }
        Ok(())
    }

    fn blade_sign(self, left: u16, right: u16, overlap: u16) -> i32 {
        let non_null = low_bits(self.p + self.q);
        if overlap & !non_null != 0 {
            return 0;
        }
        let negative = non_null ^ low_bits(self.p);
        permutation_sign(left, right) * parity_sign((overlap & negative).count_ones())
    }

    fn pseudoscalar_square(self) -> i32 {
        let mask = self.pseudoscalar_mask();
        self.blade_sign(mask, mask, mask)
    }
}

impl Multivector {
    /// Maximum input terms, including repeated masks, in one sparse constructor.
    pub const MAX_INPUT_TERMS: usize = 1 << 16;
    /// Maximum candidate blade pairs evaluated by any single binary product.
    pub const MAX_PRODUCT_PAIRS: usize = 1 << 20;
    /// Maximum structural nodes of any one coefficient before exact substitution.
    pub const MAX_SUBSTITUTION_NODES: usize = 4096;

    pub fn from_terms(
        signature: MetricSignature,
        terms: impl IntoIterator<Item = (u16, Expr)>,
    ) -> Result<Self, CliffordError> {
        let mut buckets = BTreeMap::<_, Vec<_>>::new();
        for (i, (mask, coefficient)) in terms.into_iter().enumerate() {
            if i == Self::MAX_INPUT_TERMS {
                return Err(CliffordError::LimitExceeded {
                    resource: "input terms",
                    limit: Self::MAX_INPUT_TERMS,
                });
            }
            signature.check_blade(mask)?;
            buckets.entry(mask).or_default().push(coefficient);
        }
        Ok(Self::from_buckets(signature, buckets, Expr::integer(0)))
    }

    pub fn zero(signature: MetricSignature) -> Self {
        Self::scalar(signature, Expr::integer(0))
    }

    pub fn scalar(signature: MetricSignature, coefficient: Expr) -> Self {
        Self::from_normalized(signature, [(0, coefficient)], Expr::integer(0))
    }

    pub fn basis_vector(signature: MetricSignature, index: usize) -> Result<Self, CliffordError> {
        signature.basis_square(index)?;
        Self::basis_blade(signature, 1 << index)
    }

    pub fn basis_blade(signature: MetricSignature, mask: u16) -> Result<Self, CliffordError> {
        signature.check_blade(mask)?;
        Ok(Self::from_normalized(
            signature,
            [(mask, Expr::integer(1))],
            Expr::integer(0),
        ))
    }

    pub fn signature(&self) -> MetricSignature {
        self.signature
    }

    pub fn domain_conditions(&self) -> &[DomainCondition] {
        self.guard.domain_conditions()
    }

    /// Returns only nonzero blade values, each carrying the common domain.
    pub fn terms(&self) -> impl Iterator<Item = (u16, Expr)> + '_ {
        self.terms
            .iter()
            .map(|(&mask, value)| (mask, self.restrict(value)))
    }

    pub fn coefficient(&self, mask: u16) -> Result<Expr, CliffordError> {
        self.signature.check_blade(mask)?;
        Ok(self.coefficient_at(mask))
    }

    /// True for a zero value on its domain, including restricted zero.
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn is_pure_grade(&self, grade: u32) -> bool {
        self.terms.keys().all(|mask| mask.count_ones() == grade)
    }

    pub fn add(&self, rhs: &Self) -> Result<Self, CliffordError> {
        self.require_signature(rhs.signature)?;
        let mut buckets = BTreeMap::<_, Vec<_>>::new();
        for (&mask, value) in self.terms.iter().chain(&rhs.terms) {
            buckets.entry(mask).or_default().push(value.clone());
        }
        Ok(Self::from_buckets(
            self.signature,
            buckets,
            self.merge_guards(rhs),
        ))
    }

    pub fn scale(&self, scalar: Expr) -> Self {
        let terms = self
            .terms
            .iter()
            .map(|(&mask, value)| (mask, Expr::mul([value.clone(), scalar.clone()])));
        Self::from_normalized(
            self.signature,
            terms,
            self.guard
                .with_conditions(scalar.domain_conditions().iter().cloned()),
        )
    }

    pub fn geometric_product(&self, rhs: &Self) -> Result<Self, CliffordError> {
        self.product(rhs, Product::Geometric)
    }

    pub fn outer_product(&self, rhs: &Self) -> Result<Self, CliffordError> {
        self.product(rhs, Product::Exterior)
    }

    pub fn left_contraction(&self, rhs: &Self) -> Result<Self, CliffordError> {
        self.product(rhs, Product::LeftContraction)
    }

    pub fn right_contraction(&self, rhs: &Self) -> Result<Self, CliffordError> {
        self.product(rhs, Product::RightContraction)
    }

    /// Hestenes inner product, excluding grade-zero operands.
    pub fn inner_product(&self, rhs: &Self) -> Result<Self, CliffordError> {
        self.product(rhs, Product::Hestenes)
    }

    /// Scalar part of `self * rhs`, with no implicit reversion.
    pub fn scalar_product(&self, rhs: &Self) -> Result<Expr, CliffordError> {
        self.require_signature(rhs.signature)?;
        let value = Expr::add(self.terms.iter().filter_map(|(&mask, a)| {
            let b = rhs.terms.get(&mask)?;
            let sign = self.signature.blade_sign(mask, mask, mask);
            (sign != 0).then(|| Expr::mul([Expr::integer(sign), a.clone(), b.clone()]))
        }));
        Ok(value.with_conditions(self.merge_guards(rhs).domain_conditions().iter().cloned()))
    }

    /// Exterior join defined by the Poincaré complement, also in degenerate algebras.
    pub fn regressive_product(&self, rhs: &Self) -> Result<Self, CliffordError> {
        Ok(self.dual().outer_product(&rhs.dual())?.undual())
    }

    pub fn grade(&self, grade: u32) -> Self {
        Self::from_normalized(
            self.signature,
            self.terms
                .iter()
                .filter(|(mask, _)| mask.count_ones() == grade)
                .map(|(&mask, value)| (mask, value.clone())),
            self.guard.clone(),
        )
    }

    pub fn grade_involution(&self) -> Self {
        self.grade_sign(parity_sign)
    }
    pub fn reverse(&self) -> Self {
        self.grade_sign(|k| parity_sign(k * k.saturating_sub(1) / 2))
    }
    pub fn conjugate(&self) -> Self {
        self.grade_sign(|k| parity_sign(k * (k + 1) / 2))
    }

    /// Right Poincaré complement: for a unit basis blade, `A ∧ dual(A) = I`.
    pub fn dual(&self) -> Self {
        self.complement(permutation_sign)
    }

    /// Inverse of the right Poincaré complement.
    pub fn undual(&self) -> Self {
        self.complement(|a, b| permutation_sign(b, a))
    }

    /// Metric/Hodge dual in the right-pseudoscalar convention: `A * I⁻¹`.
    pub fn metric_dual(&self) -> Result<Self, CliffordError> {
        self.pseudoscalar_product(true)
    }

    /// Inverse Hodge dual: `A * I`.
    pub fn metric_undual(&self) -> Result<Self, CliffordError> {
        self.pseudoscalar_product(false)
    }

    /// Signed scalar part of `self * reverse(self)`.
    pub fn norm_squared(&self) -> Expr {
        self.scalar_product(&self.reverse())
            .expect("reversion preserves the signature")
    }

    /// Certifies a two-sided inverse by checking the reverse products agree and
    /// are scalar. An unknown scalar norm adds an explicit nonzero domain condition.
    pub fn inverse(&self) -> Result<Self, CliffordError> {
        let reverse = self.reverse();
        let left = self.geometric_product(&reverse)?.simplified()?;
        let right = reverse.geometric_product(self)?.simplified()?;
        if !left.is_pure_grade(0) || left.is_zero() || left != right {
            return Err(CliffordError::NoReverseInverse);
        }
        Ok(reverse.scale(Expr::pow(left.coefficient_at(0), -1)?))
    }

    /// `self * element * reverse(self)`. This is a rigid action for a unit rotor.
    pub fn sandwich(&self, element: &Self) -> Result<Self, CliffordError> {
        self.geometric_product(element)?
            .geometric_product(&self.reverse())
    }

    /// Applies a hyperplane reflection (or conformal inversion) using a vector
    /// normal: `self * grade_involution(element) * inverse(self)`.
    pub fn reflect(&self, element: &Self) -> Result<Self, CliffordError> {
        if !self.is_pure_grade(1) {
            return Err(CliffordError::InvalidReflectionVector);
        }
        self.geometric_product(&element.grade_involution())?
            .geometric_product(&self.inverse()?)
    }

    /// Constructs `exp(-angle * B / 2)` after normalizing a non-null bivector
    /// `B` by `sqrt(|B²|)`. A null plane needs no normalization and uses the
    /// terminating exponential. The angle may be symbolic.
    pub fn rotor(&self, angle: Expr) -> Result<Self, CliffordError> {
        if !self.is_pure_grade(2) {
            return Err(CliffordError::InvalidRotationPlane);
        }
        let square = self.geometric_product(self)?.simplified()?;
        if !square.is_pure_grade(0) {
            return Err(CliffordError::InvalidRotationPlane);
        }
        let scalar = square.coefficient_at(0);
        let norm = scalar
            .as_rational()
            .ok_or(CliffordError::InvalidRotationPlane)?;
        let half_angle = Expr::mul([ratio(1, 2), angle])
            .with_conditions(square.domain_conditions().iter().cloned());
        let (cosine, sine) = rotation_components(norm, half_angle)?;
        Self::scalar(self.signature, cosine).add(&self.scale(Expr::mul([Expr::integer(-1), sine])))
    }

    /// Applies the bounded elementary scalar simplifier to each coefficient.
    pub fn simplified(&self) -> Result<Self, CliffordError> {
        self.map_coefficients(|coefficient| Ok(simplify_elementary(coefficient)?))
    }

    /// Maps each nonzero coefficient, retaining the original domain and any
    /// conditions introduced by the mapped values. Zero coefficients stay zero.
    pub fn map_coefficients(
        &self,
        mut map: impl FnMut(&Expr) -> Result<Expr, CliffordError>,
    ) -> Result<Self, CliffordError> {
        let terms = self
            .terms
            .iter()
            .map(|(&mask, value)| Ok((mask, map(value)?)))
            .collect::<Result<Vec<_>, CliffordError>>()?;
        Ok(Self::from_normalized(
            self.signature,
            terms,
            self.guard.clone(),
        ))
    }

    /// Substitutes exact rational values for symbols in both values and guards.
    /// Repeated assignments use the last supplied value.
    pub fn specialize_rational(
        &self,
        replacements: impl IntoIterator<Item = (Symbol, BigRational)>,
    ) -> Result<Self, CliffordError> {
        let replacements = replacements
            .into_iter()
            .take(Self::MAX_INPUT_TERMS + 1)
            .collect::<Vec<_>>();
        if replacements.len() > Self::MAX_INPUT_TERMS {
            return Err(CliffordError::LimitExceeded {
                resource: "substitution entries",
                limit: Self::MAX_INPUT_TERMS,
            });
        }
        let replacements: HashMap<_, _> = replacements
            .into_iter()
            .map(|(symbol, rational)| {
                Ok((Expr::symbol(symbol.name()), Expr::from_rational(rational)?))
            })
            .collect::<Result<_, CliffordError>>()?;
        let apply = |value: &Expr| {
            if value.node_count() > Self::MAX_SUBSTITUTION_NODES {
                return Err(CliffordError::LimitExceeded {
                    resource: "substitution nodes",
                    limit: Self::MAX_SUBSTITUTION_NODES,
                });
            }
            Ok(substitute(value, &replacements)?)
        };
        let domain = apply(&self.guard)?;
        if domain
            .domain_conditions()
            .iter()
            .any(|condition| rational_condition(condition) == Some(false))
        {
            return Err(CliffordError::OutsideDomain);
        }
        let terms = self
            .terms
            .iter()
            .map(|(&mask, value)| Ok((mask, apply(value)?)))
            .collect::<Result<Vec<_>, CliffordError>>()?;
        Ok(Self::from_normalized(self.signature, terms, domain))
    }

    /// Extracts an exact sparse rational result when the domain has been
    /// certified by exact rational arithmetic.
    pub fn rational_terms(&self) -> Result<BTreeMap<u16, BigRational>, CliffordError> {
        for condition in self.domain_conditions() {
            match rational_condition(condition) {
                Some(true) => {}
                Some(false) => return Err(CliffordError::OutsideDomain),
                None => return Err(CliffordError::UncertifiedRationalDomain),
            }
        }
        self.terms
            .iter()
            .map(|(&mask, value)| {
                Ok((
                    mask,
                    value
                        .as_rational()
                        .ok_or(CliffordError::NonRationalCoefficient(mask))?
                        .clone(),
                ))
            })
            .collect()
    }

    pub(super) fn require_signature(
        &self,
        signature: MetricSignature,
    ) -> Result<(), CliffordError> {
        if self.signature != signature {
            return Err(CliffordError::SignatureMismatch);
        }
        Ok(())
    }

    fn coefficient_at(&self, mask: u16) -> Expr {
        self.terms
            .get(&mask)
            .map_or_else(|| self.guard.clone(), |value| self.restrict(value))
    }

    fn restrict(&self, value: &Expr) -> Expr {
        value.with_conditions(self.domain_conditions().iter().cloned())
    }

    fn merge_guards(&self, rhs: &Self) -> Expr {
        self.restrict(&rhs.guard)
    }

    fn from_buckets(
        signature: MetricSignature,
        buckets: BTreeMap<u16, Vec<Expr>>,
        guard: Expr,
    ) -> Self {
        Self::from_normalized(
            signature,
            buckets
                .into_iter()
                .map(|(mask, terms)| (mask, Expr::add(terms))),
            guard,
        )
    }

    fn from_normalized(
        signature: MetricSignature,
        terms: impl IntoIterator<Item = (u16, Expr)>,
        guard: Expr,
    ) -> Self {
        let mut normalized = BTreeMap::new();
        let mut conditions = Vec::new();
        for (mask, value) in terms {
            conditions.extend(value.domain_conditions().iter().cloned());
            if !value.as_rational().is_some_and(Zero::is_zero) {
                normalized.insert(mask, value);
            }
        }
        Self {
            signature,
            terms: normalized,
            guard: guard.with_conditions(conditions),
        }
    }

    fn product(&self, rhs: &Self, product: Product) -> Result<Self, CliffordError> {
        self.require_signature(rhs.signature)?;
        let candidates = self.terms.len() * rhs.terms.len();
        if candidates > Self::MAX_PRODUCT_PAIRS {
            return Err(CliffordError::LimitExceeded {
                resource: "blade pairs",
                limit: Self::MAX_PRODUCT_PAIRS,
            });
        }
        let mut buckets = BTreeMap::<_, Vec<_>>::new();
        let mut accumulate = |(mask, term)| buckets.entry(mask).or_default().push(term);
        if candidates >= 16_384 {
            let rows: Vec<_> = self
                .terms
                .iter()
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|(&left, a)| {
                    product
                        .row_terms(self.signature, left, a, &rhs.terms)
                        .collect::<Vec<_>>()
                })
                .collect();
            rows.into_iter().flatten().for_each(accumulate);
        } else {
            for (&left, a) in &self.terms {
                product
                    .row_terms(self.signature, left, a, &rhs.terms)
                    .for_each(&mut accumulate);
            }
        }
        Ok(Self::from_buckets(
            self.signature,
            buckets,
            self.merge_guards(rhs),
        ))
    }

    fn grade_sign(&self, sign: impl Fn(u32) -> i32) -> Self {
        let terms = self
            .terms
            .iter()
            .map(|(&mask, value)| (mask, signed_value(value, sign(mask.count_ones()))));
        Self::from_normalized(self.signature, terms, self.guard.clone())
    }

    fn complement(&self, sign: impl Fn(u16, u16) -> i32) -> Self {
        let all = self.signature.pseudoscalar_mask();
        let terms = self.terms.iter().map(|(&mask, value)| {
            let complement = all ^ mask;
            (complement, signed_value(value, sign(mask, complement)))
        });
        Self::from_normalized(self.signature, terms, self.guard.clone())
    }

    fn pseudoscalar_product(&self, inverse: bool) -> Result<Self, CliffordError> {
        let square = self.signature.pseudoscalar_square();
        if square == 0 {
            return Err(CliffordError::DegenerateMetric);
        }
        let sign = if inverse { square } else { 1 };
        let all = self.signature.pseudoscalar_mask();
        Ok(self.complement(|mask, _| sign * self.signature.blade_sign(mask, all, mask)))
    }
}

impl PartialEq for Multivector {
    fn eq(&self, other: &Self) -> bool {
        self.signature == other.signature
            && self.guard == other.guard
            && self.terms().eq(other.terms())
    }
}
impl Eq for Multivector {}

#[derive(Clone, Copy)]
enum Product {
    Geometric,
    Exterior,
    LeftContraction,
    RightContraction,
    Hestenes,
}

impl Product {
    fn row_terms<'a>(
        self,
        signature: MetricSignature,
        left: u16,
        a: &'a Expr,
        right_terms: &'a BTreeMap<u16, Expr>,
    ) -> impl Iterator<Item = (u16, Expr)> + 'a {
        right_terms
            .iter()
            .filter_map(move |(&right, b)| self.term(signature, left, a, right, b))
    }

    fn term(
        self,
        signature: MetricSignature,
        left: u16,
        a: &Expr,
        right: u16,
        b: &Expr,
    ) -> Option<(u16, Expr)> {
        let overlap = left & right;
        let selected = match self {
            Self::Geometric => true,
            Self::Exterior => overlap == 0,
            Self::LeftContraction => overlap == left,
            Self::RightContraction => overlap == right,
            Self::Hestenes => left != 0 && right != 0 && (overlap == left || overlap == right),
        };
        if !selected {
            return None;
        }
        let sign = signature.blade_sign(left, right, overlap);
        (sign != 0).then(|| {
            (
                left ^ right,
                Expr::mul([Expr::integer(sign), a.clone(), b.clone()]),
            )
        })
    }
}

fn rational_condition(condition: &DomainCondition) -> Option<bool> {
    match condition {
        DomainCondition::NonZero(value) => value.as_rational().map(|n| !n.is_zero()),
        DomainCondition::Predicate { .. } => None,
    }
}

fn rotation_components(
    norm: &BigRational,
    half_angle: Expr,
) -> Result<(Expr, Expr), CliffordError> {
    let one = Expr::integer(1).with_conditions(half_angle.domain_conditions().iter().cloned());
    if norm.is_zero() || half_angle.as_rational().is_some_and(Zero::is_zero) {
        return Ok((one, half_angle));
    }
    let (cos, sin) = if norm.is_negative() {
        ("cos", "sin")
    } else {
        ("cosh", "sinh")
    };
    let renormalize = Expr::pow_rational(
        Expr::from_normalized_rational(norm.abs()),
        BigRational::new((-1).into(), 2.into()),
    )?;
    Ok((
        Expr::apply(cos, [half_angle.clone()]),
        Expr::mul([renormalize, Expr::apply(sin, [half_angle])]),
    ))
}

fn low_bits(bit_count: usize) -> u16 {
    (1 << bit_count) - 1
}

fn permutation_sign(mut left: u16, right: u16) -> i32 {
    let mut inversions = 0;
    while left != 0 {
        inversions += (right & low_bits(left.trailing_zeros() as usize)).count_ones();
        left &= left - 1;
    }
    parity_sign(inversions)
}

fn parity_sign(n: u32) -> i32 {
    if n.is_multiple_of(2) { 1 } else { -1 }
}

fn signed_value(value: &Expr, sign: i32) -> Expr {
    if sign == 1 {
        value.clone()
    } else {
        Expr::mul([Expr::integer(sign), value.clone()])
    }
}

pub(super) fn ratio(numerator: i32, denominator: i32) -> Expr {
    Expr::rational(numerator, denominator).expect("fixed nonzero denominator")
}
