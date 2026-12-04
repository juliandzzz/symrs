use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::Polynomial;
use symrs_core::{Expr, Symbol, free_symbols};

use super::{
    BalancePowers, LaurentCompatibility, PainleveError, RESONANCE_VARIABLE, RecurrenceExclusion,
    ResonanceSpectrum, SpatialTerm, falling, rational_expr,
};
use crate::symbolic::{diff, integer};

pub(super) fn check(
    terms: &[SpatialTerm<'_>],
    powers: &BalancePowers,
    amplitude: &BigRational,
    spectrum: &ResonanceSpectrum,
    spatial_order: u32,
    limit: usize,
) -> Result<LaurentCompatibility, PainleveError> {
    let through = match recurrence_end(powers, spectrum, spatial_order, limit) {
        Ok(through) => through,
        Err(reason) => return Ok(LaurentCompatibility::NotChecked(reason)),
    };
    Recurrence::new(terms, powers, amplitude).run(&spectrum.polynomial, through)
}

fn recurrence_end(
    powers: &BalancePowers,
    spectrum: &ResonanceSpectrum,
    spatial_order: u32,
    limit: usize,
) -> Result<usize, RecurrenceExclusion> {
    if !powers.leading.is_integer() {
        return Err(RecurrenceExclusion::FractionalLeadingPower);
    }
    let roots = &spectrum.rational_roots;
    if spectrum.nonrational_roots || roots.iter().any(|r| !r.is_integer()) {
        return Err(RecurrenceExclusion::NonintegerResonance);
    }
    let [first, positive @ .., last] = roots.as_slice() else {
        return Err(RecurrenceExclusion::NonprincipalSpectrum);
    };
    if roots.len() as u64 != u64::from(spatial_order)
        || *first != -BigRational::one()
        || !last.is_positive()
        || positive.iter().any(|r| !r.is_positive())
        || roots.windows(2).any(|pair| pair[0] == pair[1])
    {
        return Err(RecurrenceExclusion::NonprincipalSpectrum);
    }
    let highest = last.to_integer();
    highest
        .to_usize()
        .filter(|&j| j <= limit)
        .ok_or(RecurrenceExclusion::IndexLimit { highest, limit })
}

struct Recurrence<'a> {
    spatial_terms: Vec<(usize, &'a SpatialTerm<'a>)>,
    transport_lag: Option<usize>,
    power: &'a BigRational,
    coefficients: Vec<Expr>,
    jets: Jets,
}

impl<'a> Recurrence<'a> {
    fn run(
        mut self,
        resonance_polynomial: &Polynomial,
        through: usize,
    ) -> Result<LaurentCompatibility, PainleveError> {
        let variable = Symbol::new(RESONANCE_VARIABLE);
        for j in 1..=through {
            let residual = self.residual(j)?;
            let multiplier =
                resonance_polynomial.evaluate(&[(variable.clone(), BigInt::from(j))].into())?;
            if multiplier.is_zero() {
                if !residual.is_zero() {
                    return Ok(LaurentCompatibility::Obstructed {
                        resonance: j,
                        residual: residual.to_expr(),
                    });
                }
                let arbitrary = self.jets.variable(JetFamily::Coefficient(j), 0);
                self.coefficients.push(arbitrary);
            } else {
                self.coefficients
                    .push(rational_expr(-multiplier.recip()) * residual.to_expr());
            }
        }
        Ok(LaurentCompatibility::Compatible {
            coefficients: self.coefficients,
        })
    }

    fn new(
        terms: &'a [SpatialTerm<'a>],
        powers: &'a BalancePowers,
        amplitude: &BigRational,
    ) -> Self {
        let spatial_terms = terms
            .iter()
            .filter_map(|term| {
                let lag = (term.exponent(&powers.leading) - &powers.dominant).to_usize()?;
                Some((lag, term))
            })
            .collect();
        let transport_lag = (&powers.leading - BigRational::one() - &powers.dominant).to_usize();
        Self {
            spatial_terms,
            transport_lag,
            power: &powers.leading,
            coefficients: vec![rational_expr(amplitude.clone())],
            jets: Jets::default(),
        }
    }

    fn residual(&mut self, index: usize) -> Result<Polynomial, PainleveError> {
        // Set a_j to zero; then compute [φ^(q+j)] from the previously determined
        // coefficients. The coefficient of a_j is precisely the indicial polynomial at j.
        let mut summands = Vec::new();
        if let Some(i) = self.transport_lag.and_then(|lag| index.checked_sub(lag)) {
            let exponent = self.power + BigInt::from(i);
            let speed = self.jets.variable(JetFamily::Manifold, 1);
            summands.push(Expr::mul([
                rational_expr(-exponent),
                speed,
                self.coefficients[i].clone(),
            ]));
            if let Some(i) = i.checked_sub(1) {
                summands.push(self.jets.total_derivative(&self.coefficients[i])?);
            }
        }
        for &(lag, term) in &self.spatial_terms {
            if let Some(i) = index.checked_sub(lag) {
                summands.push(self.spatial_coefficient(term, i));
            }
        }
        Ok(Polynomial::from_expr(&Expr::add(summands))?)
    }

    fn spatial_coefficient(&self, term: &SpatialTerm<'_>, index: usize) -> Expr {
        let mut product = vec![integer(0); index + 1];
        product[0] = rational_expr(term.coefficient.clone());
        for &order in term.orders {
            let derivative: Vec<_> = self
                .coefficients
                .iter()
                .enumerate()
                .take(index + 1)
                .map(|(i, a)| a * rational_expr(falling(&(self.power + BigInt::from(i)), order)))
                .collect();
            product = (0..=index)
                .map(|k| {
                    Expr::add(product.iter().enumerate().take(k + 1).filter_map(|(i, a)| {
                        let b = derivative.get(k - i)?;
                        if a.is_zero() || b.is_zero() {
                            None
                        } else {
                            Some(a * b)
                        }
                    }))
                })
                .collect();
        }
        product.swap_remove(index)
    }
}

#[derive(Clone, Copy)]
enum JetFamily {
    Manifold,
    Coefficient(usize),
}

#[derive(Default)]
struct Jets {
    variables: BTreeMap<Symbol, (JetFamily, usize)>,
}

impl Jets {
    fn variable(&mut self, family: JetFamily, order: usize) -> Expr {
        let name = match family {
            JetFamily::Manifold => format!("xi[{order}]"),
            JetFamily::Coefficient(index) => format!("a{index}[{order}]"),
        };
        self.variables.insert(Symbol::new(&name), (family, order));
        Expr::symbol(name)
    }

    fn total_derivative(&mut self, expression: &Expr) -> Result<Expr, PainleveError> {
        let mut terms = Vec::new();
        for symbol in free_symbols(expression) {
            // The input expression contains only rationals and jets created here.
            let (family, order) = self.variables[&symbol];
            terms.push(diff(expression, &symbol)? * self.variable(family, order + 1));
        }
        Ok(Expr::add(terms))
    }
}
