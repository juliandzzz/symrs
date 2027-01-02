//! Toric Griffiths–Dwork reduction for rational diagonals.
//!
//! Put T = X₁⋯Xₘ, U = u₁⋯uₘ₋₁ and substitute X = (u, t/U). Then
//! t^j ∂ₜ^j = Xₘ^j ∂ₘ^j and uᵢ ∂ᵤᵢ = Dᵢ := Xᵢ ∂ᵢ - Xₘ ∂ₘ.
//! We keep X coordinates until display: the change of variables is birational,
//! so polynomial identities before substitution are exact certificates.

use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{
    CompactPoly, PackedMonomial, PolynomialError, RationalFunctionError, SmallInt, UniPolynomial,
};

use super::super::support::order;
use super::macaulay::{Macaulay, split};
use super::{
    DifferentialOreOperator, Expr, HolonomicError, HolonomicFunction, HolonomicLimits, Rat, Symbol,
    expansion,
};

// Inclusive comparison through coefficient order(L) + 10.
const VERIFIED_MARGIN: usize = 11;

/// A rational diagonal with an exact divergence witness for its annihilator.
/// The last input variable denotes `t`; the others are the residue variables.
#[derive(Clone, Debug)]
pub struct MultivariateDiagonalCertificate {
    input: Rat,
    variables: Vec<Symbol>,
    function: HolonomicFunction,
    witness: Divergence,
    macaulay_entries: usize,
}

/// Extracts `sum_n [X₁^n ⋯ Xₘ^n] f(X) t^n` for a rational germ at zero.
/// The two-variable case retains the univariate residue fast path.
/// For more variables the result is constructed only after verifying the
/// rational divergence and its diagonal prefix.
pub fn diagonal_multivariate(
    f: &Rat,
    variables: &[Symbol],
    limits: HolonomicLimits,
) -> Result<HolonomicFunction, HolonomicError> {
    if let [x, y] = variables {
        return super::diagonal(f, x, y, limits);
    }
    Ok(diagonal_multivariate_certificate(f, variables, limits)?.function)
}

/// Finds and algebraically checks a telescoper and its rational primitives.
/// The bounded search increases the common pole order; exhaustion is an
/// error, not evidence that a diagonal is non-holonomic.
///
/// `variables` must contain at least two distinct symbols and cover both
/// polynomials. The denominator must be nonzero at the origin. The degree
/// limit also bounds the pole order, and `matrix_entries` bounds sparse
/// Macaulay terms and product work. Verification requires at least eleven
/// terms past the larger of the order and the exceptional seed length.
pub fn diagonal_multivariate_certificate(
    f: &Rat,
    variables: &[Symbol],
    limits: HolonomicLimits,
) -> Result<MultivariateDiagonalCertificate, HolonomicError> {
    crate::check_cancelled()?;
    let form = Torus::new(f, variables, limits)?;
    let (operator, witness, macaulay_entries) = form.telescope(limits)?;
    if !witness.verify(&form, &operator, limits)? {
        return Err(HolonomicError::InvalidAnnihilator);
    }
    let differential_order = order(&operator)?;
    let mut prefix = Vec::new();
    let function =
        HolonomicFunction::from_taylor(operator, BigRational::zero(), limits, |needed| {
            let count = differential_order.max(needed) + VERIFIED_MARGIN;
            prefix = expansion::coefficients(f, variables, count, limits)?;
            Ok(prefix[..needed].to_vec())
        })?;
    if function.coefficients(prefix.len())? != prefix {
        return Err(HolonomicError::InvalidAnnihilator);
    }
    Ok(MultivariateDiagonalCertificate {
        input: f.clone(),
        variables: variables.to_vec(),
        function,
        witness,
        macaulay_entries,
    })
}

impl MultivariateDiagonalCertificate {
    /// Nonzero terms assembled at the successful pole order, before combining
    /// projected entries with the same row and column.
    pub fn macaulay_entries(&self) -> usize {
        self.macaulay_entries
    }

    pub fn operator(&self) -> &DifferentialOreOperator {
        self.function.annihilator()
    }

    pub fn function(&self) -> &HolonomicFunction {
        &self.function
    }

    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// The form coefficient `f(u, t/U)/U` with respect to `du₁ ⋯ duₘ₋₁`.
    pub fn integrand(&self) -> Expr {
        self.form().integrand()
    }

    /// Rational `g_i` in input order, such that `L(integrand) = sum_i ∂ᵤᵢ g_i`.
    pub fn certificates(&self) -> Vec<Expr> {
        self.form().primitives(&self.witness)
    }

    /// Replays the polynomial divergence and independent diagonal extraction.
    pub fn verify(&self) -> bool {
        let limits = self.function.limits();
        self.function
            .verify_taylor(
                VERIFIED_MARGIN,
                |operator| self.witness.verify(&self.form(), operator, limits),
                |count| expansion::coefficients(&self.input, &self.variables, count, limits),
            )
            .unwrap_or(false)
    }

    fn form(&self) -> Torus {
        Torus::new(&self.input, &self.variables, self.function.limits()).expect("validated input")
    }
}

/// Both polynomials are integral in the same sorted ambient ring. `axes`
/// maps the user-supplied residue order back to that ring.
struct Torus {
    p: CompactPoly,
    q: CompactPoly,
    axes: Vec<usize>,
    last: usize,
}

impl Torus {
    fn new(f: &Rat, variables: &[Symbol], limits: HolonomicLimits) -> Result<Self, HolonomicError> {
        if variables.len() < 2 {
            return Err(HolonomicError::InvalidDiagonalVariables);
        }
        // The primitive vector contains one ambient ring per residue variable.
        limits.check_matrix(variables.len(), variables.len())?;
        let mut ring = variables.to_vec();
        ring.sort();
        if ring.windows(2).any(|w| w[0] == w[1]) {
            return Err(HolonomicError::InvalidDiagonalVariables);
        }
        let axis = |v: &Symbol| {
            ring.binary_search(v)
                .map_err(|_| HolonomicError::InvalidDiagonalVariables)
        };
        let mut axes = variables.iter().map(axis).collect::<Result<Vec<_>, _>>()?;
        let last = axes.pop().expect("at least two variables");
        let mut scale = num_bigint::BigInt::one();
        for poly in [f.numerator(), f.denominator()] {
            limits.check_matrix(poly.term_count(), variables.len())?;
            for v in poly.variables() {
                axis(v)?;
            }
            for (monomial, coefficient) in poly.terms() {
                limits.check_degree(monomial.iter().copied().max().unwrap_or(0) as usize)?;
                limits.check_rational(coefficient)?;
                scale = symrs_algebra::integer_lcm(&scale, coefficient.denom());
                super::super::support::limit(
                    "diagonal scaling bits",
                    scale.bits(),
                    limits.coefficient_bits(),
                )?;
            }
        }
        if super::constant_term(f.denominator()).is_zero() {
            return Err(HolonomicError::NonOrdinaryPoint);
        }
        let (p, dp) = CompactPoly::from_polynomial(f.numerator());
        let (q, dq) = CompactPoly::from_polynomial(f.denominator());
        let zero = CompactPoly::from_sorted_terms(ring, vec![]).expect("sorted variables");
        let p = zero.add(&p.scale(&(&scale / dp).into()));
        let q = zero.add(&q.scale(&(scale / dq).into()));
        Ok(Self { p, q, axes, last })
    }

    fn parameter(&self) -> &Symbol {
        &self.q.variables()[self.last]
    }

    fn coordinates(&self) -> (Vec<Expr>, Expr) {
        let mut x: Vec<_> = self.q.variables().iter().cloned().map(Expr::from).collect();
        let inverse = reciprocal(Expr::mul(self.axes.iter().map(|&i| x[i].clone())));
        x[self.last] = Expr::mul([x[self.last].clone(), inverse.clone()]);
        (x, inverse)
    }

    fn integrand(&self) -> Expr {
        let (coordinates, inverse) = self.coordinates();
        Expr::mul([
            evaluate(&self.p, &coordinates),
            inverse,
            reciprocal(evaluate(&self.q, &coordinates)),
        ])
    }

    fn primitives(&self, witness: &Divergence) -> Vec<Expr> {
        let (coordinates, inverse) = self.coordinates();
        let denominator = witness.factor.to_polynomial(self.parameter()).to_expr();
        let scale = Expr::mul([
            inverse,
            reciprocal(denominator),
            Expr::pow(evaluate(&self.q, &coordinates), -(witness.pole as i64))
                .expect("nonzero denominator"),
        ]);
        self.axes
            .iter()
            .zip(&witness.numerators)
            .map(|(&axis, h)| {
                Expr::mul([
                    scale.clone(),
                    coordinates[axis].clone(),
                    evaluate(h, &coordinates),
                ])
            })
            .collect()
    }

    fn telescope(
        &self,
        limits: HolonomicLimits,
    ) -> Result<(DifferentialOreOperator, Divergence, usize), HolonomicError> {
        limits.check_terms(VERIFIED_MARGIN)?;
        let mut derivatives = vec![self.p.clone()];
        let mut support: BTreeSet<_> = self.p.terms().map(|(m, _)| split(m.clone()).0).collect();
        for pole in 1..=limits.degree() {
            crate::check_cancelled()?;
            self.raise(&mut derivatives, limits)?;
            // Project the Minkowski support P + pole*Q, not a dense box.
            limits.check_matrix(support.len(), self.q.term_count())?;
            let mut projected = BTreeSet::new();
            for m in &support {
                crate::check_cancelled()?;
                for (b, _) in self.q.terms() {
                    crate::check_cancelled()?;
                    projected.insert(split(product(m, b)?).0);
                }
            }
            support = projected;
            limits.check_matrix(support.len(), self.axes.len())?;
            let mut matrix = Macaulay::default();
            for &axis in &self.axes {
                for m in &support {
                    crate::check_cancelled()?;
                    // -Q^(s+1) D_i(X^a/Q^s): the log-Jacobian term lowers
                    // the pole and the derivative of X^a retains its correction.
                    let weight = |a: &PackedMonomial| {
                        i64::from(a.exponent(axis)) - i64::from(a.exponent(self.last))
                    };
                    matrix.push(
                        self.q.terms().map(|(b, c)| {
                            let w = (pole as i64)
                                .checked_mul(weight(b))
                                .and_then(|w| w.checked_sub(weight(m)))
                                .ok_or(HolonomicError::SizeOverflow)?;
                            Ok((product(m, b)?, c.mul(&SmallInt::from(w))))
                        }),
                        limits,
                    )?;
                }
            }
            for d in &derivatives {
                matrix.push(d.terms().map(|(m, c)| Ok((m.clone(), c.clone()))), limits)?;
            }
            if let Some(relation) = matrix.relation(derivatives.len(), self.parameter(), limits)? {
                let (operator, witness) = Divergence::lift(self, pole, &support, relation, limits)?;
                return Ok((operator, witness, matrix.entries()));
            }
        }
        Err(HolonomicError::ResourceLimit {
            resource: "diagonal pole order",
            actual: (limits.degree() as u64).saturating_add(1),
            maximum: limits.degree() as u64,
        })
    }

    /// After step s, entry j is `Q^(s+1) Xₘ^j ∂ₘ^j(P/Q)`.
    fn raise(
        &self,
        derivatives: &mut Vec<CompactPoly>,
        limits: HolonomicLimits,
    ) -> Result<(), HolonomicError> {
        let s = derivatives.len() as i64;
        let n = derivatives.last().expect("zeroth derivative");
        let dn = euler(n, self.last).sub(&n.scale(&SmallInt::from(s - 1)));
        let dq = euler(&self.q, self.last).scale(&SmallInt::from(s));
        let next = multiply(&dn, &self.q, limits)?.sub(&multiply(n, &dq, limits)?);
        for d in derivatives.iter_mut() {
            crate::check_cancelled()?;
            *d = multiply(d, &self.q, limits)?;
        }
        derivatives.push(next);
        Ok(())
    }
}

/// The i-th primitive is `(u_i/U) H_i(X) / (factor(t) Q(X)^pole)`.
#[derive(Clone, Debug)]
struct Divergence {
    pole: usize,
    factor: UniPolynomial,
    numerators: Vec<CompactPoly>,
}

impl Divergence {
    fn lift(
        form: &Torus,
        pole: usize,
        support: &BTreeSet<PackedMonomial>,
        mut relation: Vec<UniPolynomial>,
        limits: HolonomicLimits,
    ) -> Result<(DifferentialOreOperator, Self), HolonomicError> {
        // One integral scaling for both sides permits replay entirely in Z[X].
        let mut scale = num_bigint::BigInt::one();
        for c in relation.iter().flat_map(UniPolynomial::coefficients) {
            crate::check_cancelled()?;
            scale = symrs_algebra::integer_lcm(&scale, c.denom());
            super::super::support::limit(
                "diagonal lifting bits",
                scale.bits(),
                limits.coefficient_bits(),
            )?;
        }
        let scale = BigRational::from_integer(scale);
        for p in &mut relation {
            *p = p.scale(&scale);
            limits.check_polynomial(p)?;
        }
        let mut ode = relation.split_off(support.len() * form.axes.len());
        for (j, p) in ode.iter_mut().enumerate() {
            *p = p.mul(&UniPolynomial::monomial(j, BigRational::one()));
        }
        // Dividing the operator by its content also divides every primitive.
        let factor = ode.iter().fold(UniPolynomial::zero(), |g, p| g.gcd(p));
        let mut terms = Vec::new();
        for (j, p) in ode.iter().enumerate() {
            crate::check_cancelled()?;
            let c = p
                .exact_quotient(&factor)
                .ok_or(HolonomicError::InvalidAnnihilator)?;
            for (i, coefficient) in c.coefficients().iter().enumerate() {
                if !coefficient.is_zero() {
                    terms.push((i, j, coefficient.clone()));
                }
            }
        }
        let operator = DifferentialOreOperator::from_terms(terms)?;
        let mut numerators = Vec::new();
        let mut coefficients = relation.iter();
        for _ in &form.axes {
            let mut terms = Vec::new();
            for (m, h) in support.iter().zip(&mut coefficients) {
                crate::check_cancelled()?;
                extend(&mut terms, m, h, limits)?;
            }
            terms.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            numerators.push(compact(form.q.variables(), terms)?);
        }
        Ok((
            operator,
            Self {
                pole,
                factor,
                numerators,
            },
        ))
    }

    /// Clear T^s, the scalar factor and Q^(s+1). Unlike the search, this
    /// differentiates the assembled H_i and never projects or samples T.
    fn verify(
        &self,
        form: &Torus,
        operator: &DifferentialOreOperator,
        limits: HolonomicLimits,
    ) -> Result<bool, HolonomicError> {
        let s = self.pole;
        if order(operator)? > s || self.factor.is_zero() || form.axes.len() != self.numerators.len()
        {
            return Ok(false);
        }
        let mut derivatives = vec![form.p.clone()];
        for _ in 0..s {
            crate::check_cancelled()?;
            form.raise(&mut derivatives, limits)?;
        }
        let ring = form.q.variables();
        let mut action = vec![UniPolynomial::zero(); s + 1];
        for (i, j, c) in operator.terms() {
            action[j] = action[j].add(&UniPolynomial::monomial(i + s - j, c.clone()));
        }
        let diagonal = |polynomial: &UniPolynomial| {
            let mut terms = Vec::new();
            extend(
                &mut terms,
                &PackedMonomial::zero(ring.len()),
                polynomial,
                limits,
            )?;
            terms.reverse();
            compact(ring, terms)
        };
        let mut lhs = CompactPoly::default();
        for (d, c) in derivatives.iter().zip(action) {
            let multiplier = diagonal(&c.mul(&self.factor))?;
            lhs = lhs.add(&multiply(d, &multiplier, limits)?);
        }
        let mut rhs = CompactPoly::default();
        for (&axis, h) in form.axes.iter().zip(&self.numerators) {
            let derivative = |p| euler(p, axis).sub(&euler(p, form.last));
            let a = multiply(&derivative(h), &form.q, limits)?;
            let b = multiply(h, &derivative(&form.q), limits)?;
            rhs = rhs.add(&a.sub(&b.scale(&SmallInt::from(s as i64))));
        }
        let power = diagonal(&UniPolynomial::monomial(s, BigRational::one()))?;
        Ok(lhs.sub(&multiply(&rhs, &power, limits)?).is_zero())
    }
}

fn euler(poly: &CompactPoly, axis: usize) -> CompactPoly {
    let terms = poly
        .terms()
        .filter_map(|(m, c)| {
            let degree = m.exponent(axis);
            (degree != 0).then(|| (m.clone(), c.mul(&SmallInt::from(i64::from(degree)))))
        })
        .collect();
    CompactPoly::from_sorted_terms(poly.variables().to_vec(), terms).expect("Euler preserves order")
}

fn multiply(
    a: &CompactPoly,
    b: &CompactPoly,
    limits: HolonomicLimits,
) -> Result<CompactPoly, HolonomicError> {
    limits.check_matrix(a.term_count(), b.term_count())?;
    crate::check_cancelled()?;
    a.mul(b).map_err(|error| match error {
        PolynomialError::Cancelled(e) => HolonomicError::Cancelled(e),
        other => RationalFunctionError::from(other).into(),
    })
}

fn product(a: &PackedMonomial, b: &PackedMonomial) -> Result<PackedMonomial, HolonomicError> {
    a.mul(b).ok_or(HolonomicError::SizeOverflow)
}

fn compact(
    ring: &[Symbol],
    terms: Vec<(PackedMonomial, SmallInt)>,
) -> Result<CompactPoly, HolonomicError> {
    CompactPoly::from_sorted_terms(ring.to_vec(), terms).ok_or(HolonomicError::InvalidAnnihilator)
}

/// Embed a univariate multiplier via `t = X₁⋯Xₘ`.
fn extend(
    terms: &mut Vec<(PackedMonomial, SmallInt)>,
    m: &PackedMonomial,
    p: &UniPolynomial,
    limits: HolonomicLimits,
) -> Result<(), HolonomicError> {
    for (i, c) in p.coefficients().iter().enumerate() {
        if c.is_zero() {
            continue;
        }
        if !c.is_integer() {
            return Err(HolonomicError::InvalidAnnihilator);
        }
        limits.check_matrix(terms.len() + 1, 1)?;
        limits.check_rational(c)?;
        let shift = PackedMonomial::new(&vec![
            u32::try_from(i)
                .map_err(|_| HolonomicError::SizeOverflow)?;
            m.exponents().len()
        ]);
        terms.push((product(m, &shift)?, c.numer().clone().into()));
    }
    Ok(())
}

fn reciprocal(value: Expr) -> Expr {
    Expr::pow(value, -1).expect("nonzero polynomial")
}

fn evaluate(poly: &CompactPoly, coordinates: &[Expr]) -> Expr {
    Expr::add(poly.terms().map(|(m, c)| {
        let powers = m
            .exponents()
            .zip(coordinates)
            .filter(|(e, _)| *e > 0)
            .map(|(e, x)| Expr::pow(x.clone(), e).expect("positive power"));
        Expr::mul(std::iter::once(Expr::integer(c.to_bigint())).chain(powers))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn algebraic_and_initial_value_checks_are_independent() {
        let vars = ["a", "b", "c"].map(Symbol::new);
        let q = vars
            .iter()
            .fold(Rat::one(), |q, x| q.sub(&Rat::variable(x.clone())).unwrap());
        let certificate = diagonal_multivariate_certificate(
            &q.reciprocal().unwrap(),
            &vars,
            HolonomicLimits::default(),
        )
        .unwrap();
        let mut corrupted = certificate.clone();
        corrupted
            .witness
            .numerators
            .iter_mut()
            .for_each(|p| *p = p.neg());
        assert!(!corrupted.verify());
        let mut wrong_seed = certificate;
        wrong_seed.function = wrong_seed.function.scale(&BigRational::zero()).unwrap();
        assert!(!wrong_seed.verify());
    }
}
