//! Exact discrete masses at concrete or symbolic counts.

use num_traits::{Signed, ToPrimitive};
use symrs::{Piecewise, Predicate};
use symrs_core::Expr;

use super::expressions::{
    binomial_mass, bounded_count, complement, div, exp, factorial, floor, int, mul, neg, one, pow,
    real, sub, zero,
};
use super::{Distribution, Law, MAX_EXACT_COUNT, ProbabilityError, piecewise};

impl Distribution {
    /// PMF at an integer, returning zero outside the support.
    pub fn pmf(&self, k: i64) -> Result<Expr, ProbabilityError> {
        self.mass_at_count(u64::try_from(k).ok())
    }

    /// PMF at a real or symbolic argument, returning zero at noninteger points.
    /// The symbolic branch uses exact powers and combinatorial function heads;
    /// branches at support endpoints implement the empty-product convention.
    pub fn pmf_at(&self, k: &Expr) -> Result<Piecewise, ProbabilityError> {
        if !self.0.is_discrete() {
            return Err(ProbabilityError::Undefined(
                "PMF of a continuous law; use PDF",
            ));
        }
        let argument = real(k.clone())?;
        let restrict = |value: Expr| {
            self.0
                .guard(value.with_conditions(argument.domain_conditions().iter().cloned()))
        };
        if let Some(value) = k.as_rational() {
            if value.is_negative() || !value.is_integer() {
                return Ok(piecewise([], restrict(zero())));
            }
            if let Some(count) = value.to_u64() {
                return Ok(piecewise([], restrict(self.mass_at_count(Some(count))?)));
            }
        }
        if let Some(point) = self.0.point_mass() {
            return Ok(piecewise(
                [(restrict(one()), Predicate::equal(k.clone(), int(point)))],
                restrict(zero()),
            ));
        }
        let (branches, default) = self.symbolic_mass(k);
        Ok(piecewise(
            branches
                .into_iter()
                .map(|(value, condition)| (restrict(value), condition)),
            restrict(default),
        ))
    }

    fn mass_at_count(&self, count: Option<u64>) -> Result<Expr, ProbabilityError> {
        if let Some(point) = self.0.point_mass() {
            return Ok(self.0.guard(int(u8::from(count == Some(point)))));
        }
        Ok(self.0.guard(match (&self.0, count) {
            (Law::Bernoulli(p), Some(0)) => complement(p.clone()),
            (Law::Bernoulli(p), Some(1)) => p.clone(),
            (Law::Binomial(n, p), Some(k)) if k <= *n => {
                bounded_count(*n)?;
                binomial_mass(*n, p, k)
            }
            (Law::Poisson(rate), Some(k)) => {
                bounded_count(k)?;
                mul([
                    exp(neg(rate.clone())),
                    div(pow(rate.clone(), k), int(factorial(k))),
                ])
            }
            (Law::Geometric(p), Some(k)) if k > 0 => {
                bounded_count(k - 1)?;
                mul([p.clone(), pow(complement(p.clone()), k - 1)])
            }
            (Law::Bernoulli(_) | Law::Binomial(..) | Law::Poisson(_) | Law::Geometric(_), _) => {
                zero()
            }
            _ => {
                return Err(ProbabilityError::Undefined(
                    "PMF of a continuous law; use PDF",
                ));
            }
        }))
    }

    fn symbolic_mass(&self, k: &Expr) -> (Vec<(Expr, Predicate)>, Expr) {
        let eq = |point| Predicate::equal(k.clone(), int(point));
        let lt = |point| Predicate::negative(sub(k.clone(), int(point)));
        let noninteger = || Predicate::not_equal(k.clone(), floor(k.clone()));
        match &self.0 {
            Law::Bernoulli(p) => (
                vec![(complement(p.clone()), eq(0)), (p.clone(), eq(1))],
                zero(),
            ),
            Law::Binomial(n, p) => {
                let q = complement(p.clone());
                let branches = vec![
                    (count_power(q.clone(), *n), eq(0)),
                    (count_power(p.clone(), *n), eq(*n)),
                    (zero(), lt(0)),
                    (zero(), Predicate::positive(sub(k.clone(), int(*n)))),
                    (zero(), noninteger()),
                ];
                let value = mul([
                    Expr::apply("Binomial", [int(*n), k.clone()]),
                    formal_power(p.clone(), k.clone()),
                    formal_power(q, sub(int(*n), k.clone())),
                ]);
                (branches, value)
            }
            Law::Poisson(r) => {
                let p_zero = exp(neg(r.clone()));
                let branches = vec![
                    (p_zero.clone(), eq(0)),
                    (zero(), lt(0)),
                    (zero(), noninteger()),
                ];
                let value = mul([
                    p_zero,
                    div(
                        formal_power(r.clone(), k.clone()),
                        Expr::apply("Factorial", [k.clone()]),
                    ),
                ]);
                (branches, value)
            }
            Law::Geometric(p) => {
                let branches = vec![(p.clone(), eq(1)), (zero(), lt(1)), (zero(), noninteger())];
                let value = mul([
                    p.clone(),
                    formal_power(complement(p.clone()), sub(k.clone(), one())),
                ]);
                (branches, value)
            }
            _ => unreachable!("symbolic mass is constructed only for discrete laws"),
        }
    }
}

fn count_power(base: Expr, exponent: u64) -> Expr {
    if exponent <= MAX_EXACT_COUNT {
        pow(base, exponent)
    } else {
        formal_power(base, int(exponent))
    }
}

fn formal_power(base: Expr, exponent: Expr) -> Expr {
    Expr::apply("Power", [base, exponent])
}
