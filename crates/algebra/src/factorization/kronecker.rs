use std::borrow::Cow;

use super::{
    Failure, MultivariateFactorizationResource, MultivariateFactorizationResourceLimit,
    RecombinationBudget,
};
use crate::factorization::{FactorizationError, FactorizationOutcome, PolynomialFactorization};
use crate::{CompactPoly, Monomial, Polynomial, PolynomialError, Symbol};

#[derive(Clone, Copy)]
pub(super) enum ImageOrder {
    DegreeSorted,
    MinimizeThreeVariables,
}

// The mixed-radix encoding is a ring homomorphism, injective on the degree
// box of the input. All exact factors lie in that box, since degrees add
// in each variable. Their images must therefore be among the multisets of
// the certified irreducible univariate image factors.
pub(super) struct Chart {
    order: Vec<usize>,
    degrees: Vec<u32>,
}

impl Chart {
    pub(super) fn new(polynomial: &Polynomial) -> Self {
        let mut degrees = vec![0; polynomial.variables().len()];
        for (exponents, _) in polynomial.terms() {
            for (bound, &degree) in degrees.iter_mut().zip(exponents) {
                *bound = (*bound).max(degree);
            }
        }
        let mut order = (0..degrees.len())
            .filter(|&i| degrees[i] != 0)
            .collect::<Vec<_>>();
        order.sort_by_key(|&i| degrees[i]);
        Self { order, degrees }
    }

    fn minimize_three_variable_degree(mut self, polynomial: &Polynomial) -> Self {
        let &[a, b, c] = self.order.as_slice() else {
            return self;
        };
        // The degree fits in 96 bits. A smaller leading coefficient also
        // limits coefficient growth in the univariate monic transform.
        let orders = [
            [a, b, c],
            [a, c, b],
            [b, a, c],
            [b, c, a],
            [c, a, b],
            [c, b, a],
        ];
        let order = orders
            .into_iter()
            .min_by_key(|&[a, b, c]| {
                let ra = u128::from(self.degrees[a]) + 1;
                let rb = u128::from(self.degrees[b]) + 1;
                polynomial
                    .terms()
                    .map(|(powers, coefficient)| {
                        let degree = u128::from(powers[a])
                            + ra * (u128::from(powers[b]) + rb * u128::from(powers[c]));
                        (degree, coefficient.numer().magnitude())
                    })
                    .max_by_key(|&(degree, _)| degree)
                    .expect("nonzero square-free component")
            })
            .expect("three variables have six possible orders");
        self.order.copy_from_slice(&order);
        self
    }

    pub(super) fn check_degree(
        &self,
        polynomial: &Polynomial,
        limit: usize,
    ) -> Result<(), Failure> {
        for (exponents, _) in polynomial.terms() {
            self.checked_power(exponents, limit)?;
        }
        Ok(())
    }

    fn checked_power(&self, exponents: &[u32], limit: usize) -> Result<u32, Failure> {
        let limit = limit.min(u32::MAX as usize);
        let mut power = 0u32;
        for &i in self.order.iter().rev() {
            let next =
                u64::from(power) * (u64::from(self.degrees[i]) + 1) + u64::from(exponents[i]);
            if next > limit as u64 {
                return Err(Failure::limit(
                    MultivariateFactorizationResource::ImageDegree,
                    limit,
                ));
            }
            power = next as u32;
        }
        Ok(power)
    }

    fn encode(
        &self,
        polynomial: Polynomial,
        limit: usize,
    ) -> Result<(Polynomial, Vec<Symbol>), Failure> {
        let terms = polynomial
            .terms
            .into_iter()
            .map(|(monomial, coefficient)| {
                let power = self.checked_power(&monomial.0, limit)?;
                Ok((Monomial(Box::new([power])), coefficient))
            })
            .collect::<Result<_, Failure>>()?;
        Ok((
            Polynomial {
                variables: vec![Symbol::new("__kronecker")],
                terms,
            },
            polynomial.variables,
        ))
    }

    fn decode(&self, image: &CompactPoly, variables: &[Symbol]) -> CompactPoly {
        let terms = image
            .to_polynomial()
            .terms
            .into_iter()
            .map(|(monomial, coefficient)| {
                let mut power = u64::from(monomial.0[0]);
                let mut exponents = vec![0; self.degrees.len()];
                for &i in &self.order {
                    let radix = u64::from(self.degrees[i]) + 1;
                    exponents[i] = (power % radix) as u32;
                    power /= radix;
                }
                // Every subset product divides the image, so its degree fits the chart.
                debug_assert_eq!(power, 0);
                (Monomial(exponents.into_boxed_slice()), coefficient)
            })
            .collect();
        CompactPoly::from_polynomial(&Polynomial {
            variables: variables.to_vec(),
            terms,
        })
        .0
    }
}

pub(super) fn split(
    mut remaining: CompactPoly,
    max_image_degree: usize,
    image_order: ImageOrder,
    budget: &mut RecombinationBudget,
    factor_image: &impl Fn(&Polynomial) -> Result<FactorizationOutcome, FactorizationError>,
) -> Result<Vec<CompactPoly>, Failure> {
    let expanded = remaining.to_polynomial();
    let chart = Chart::new(&expanded);
    let chart = match image_order {
        ImageOrder::DegreeSorted => chart,
        ImageOrder::MinimizeThreeVariables => chart.minimize_three_variable_degree(&expanded),
    };
    let (image, variables) = chart.encode(expanded, max_image_degree)?;
    let factored = image_factors(factor_image(&image)?)?;
    if let [atom] = factored.factors()
        && atom.multiplicity() == 1
    {
        return Ok(vec![remaining]);
    }
    let (atoms, mut multiplicities): (Vec<_>, Vec<_>) = factored
        .factors()
        .iter()
        .map(|factor| {
            // Clearing the reduced denominators of a monic polynomial gives a primitive.
            (
                CompactPoly::from_polynomial(factor.polynomial()).0,
                factor.multiplicity(),
            )
        })
        .unzip();
    let mut factors = Vec::new();
    loop {
        let atom_count = multiplicities.iter().sum::<u32>();
        let mut found = None;
        // Any proper split has a side with at most half the remaining atoms.
        // Testing smaller multisets first makes the first exact divisor irreducible.
        'subsets: for size in 1..=atom_count / 2 {
            let mut selected = vec![0; atoms.len()];
            fill_first(&mut selected, &multiplicities, size);
            loop {
                budget.charge()?;
                let image_factor = image_product(&atoms, &selected)?;
                let candidate = chart.decode(&image_factor, &variables);
                if let Some(quotient) = remaining.div_exact(&candidate)? {
                    found = Some((candidate, quotient, selected));
                    break 'subsets;
                }
                if !advance(&mut selected, &multiplicities) {
                    break;
                }
            }
        }
        let Some((candidate, quotient, selected)) = found else {
            factors.push(remaining);
            return Ok(factors);
        };
        factors.push(candidate);
        remaining = quotient;
        for (remaining, used) in multiplicities.iter_mut().zip(selected) {
            *remaining -= used;
        }
    }
}

fn image_factors(outcome: FactorizationOutcome) -> Result<PolynomialFactorization, Failure> {
    match outcome {
        FactorizationOutcome::Complete(result) if !result.factors().is_empty() => Ok(result),
        FactorizationOutcome::ResourceExhausted(limit) => {
            Err(Failure::Exhausted(MultivariateFactorizationResourceLimit {
                resource: MultivariateFactorizationResource::Univariate(limit.resource),
                limit: limit.limit,
            }))
        }
        _ => Err(Failure::invariant(
            "a nonconstant square-free component had no univariate image factors",
        )),
    }
}

fn image_product<'a>(
    atoms: &'a [CompactPoly],
    selected: &[u32],
) -> Result<Cow<'a, CompactPoly>, PolynomialError> {
    let mut factors = atoms
        .iter()
        .zip(selected)
        .filter(|&(_, &power)| power != 0)
        .map(|(atom, &power)| {
            if power == 1 {
                Ok(Cow::Borrowed(atom))
            } else {
                atom.pow(power).map(Cow::Owned)
            }
        });
    let first = factors.next().expect("selected multiset is nonempty")?;
    factors.try_fold(first, |product, factor| {
        product.mul(&*factor?).map(Cow::Owned)
    })
}

fn fill_first(selected: &mut [u32], available: &[u32], mut size: u32) {
    for (count, &capacity) in selected.iter_mut().zip(available) {
        *count = size.min(capacity);
        size -= *count;
    }
    debug_assert_eq!(size, 0);
}

fn advance(selected: &mut [u32], available: &[u32]) -> bool {
    let mut suffix_selected = 0;
    let mut suffix_space = 0;
    for i in (0..selected.len()).rev() {
        if selected[i] != 0 && suffix_space != 0 {
            selected[i] -= 1;
            fill_first(
                &mut selected[i + 1..],
                &available[i + 1..],
                suffix_selected + 1,
            );
            return true;
        }
        suffix_selected += selected[i];
        suffix_space += available[i] - selected[i];
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;

    #[test]
    fn minimizes_the_actual_three_variable_image_degree() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let g = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            y.clone(),
            Expr::integer(3),
        ]);
        let h = Expr::add([
            Expr::mul([Expr::integer(2), x]),
            Expr::mul([Expr::integer(3), y]),
            z,
            Expr::integer(5),
        ]);
        let input = Polynomial::from_expr(&Expr::mul([g, h])).unwrap();
        let original = Chart::new(&input);
        assert!(original.check_degree(&input, 18).is_ok());
        assert!(original.check_degree(&input, 17).is_err());
        let minimized = original.minimize_three_variable_degree(&input);
        assert!(minimized.check_degree(&input, 16).is_ok());
        assert!(minimized.check_degree(&input, 15).is_err());
        let (image, _) = minimized
            .encode(input, 16)
            .unwrap_or_else(|_| panic!("fits the chart"));
        assert_eq!(
            image.terms.values().next_back(),
            Polynomial::one().terms.values().next_back(),
        );
    }
}
