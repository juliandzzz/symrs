use num_rational::BigRational;

use super::error::CommutativeAlgebraError;
use crate::{Expr, Polynomial, Symbol, ideal::ideals::ModuleIdealError};

pub(super) fn check_ring(
    polynomial: &Polynomial,
    variables: &[Symbol],
) -> Result<(), CommutativeAlgebraError> {
    if let Some(outside) = polynomial
        .variables()
        .iter()
        .find(|var| variables.binary_search(var).is_err())
    {
        return Err(ModuleIdealError::UndeclaredVariable(outside.name().to_owned()).into());
    }
    Ok(())
}

pub(super) fn polynomial(
    variables: &[Symbol],
    terms: impl IntoIterator<Item = (Vec<u32>, BigRational)>,
) -> Result<Polynomial, CommutativeAlgebraError> {
    let symbols: Vec<_> = variables
        .iter()
        .map(|symbol| Expr::symbol(symbol.name()))
        .collect();
    Ok(Polynomial::from_expr(&Expr::add(terms.into_iter().map(
        |(powers, coefficient)| {
            debug_assert_eq!(powers.len(), symbols.len());
            Expr::mul(
                std::iter::once(Expr::from_normalized_rational(coefficient)).chain(
                    symbols
                        .iter()
                        .zip(powers)
                        .filter_map(|(symbol, power)| match power {
                            0 => None,
                            1 => Some(symbol.clone()),
                            _ => Some(
                                Expr::pow(symbol.clone(), power)
                                    .expect("nonnegative polynomial exponent"),
                            ),
                        }),
                ),
            )
        },
    )))?)
}

pub(super) fn exponents(support: &[Symbol], powers: &[u32], variables: &[Symbol]) -> Vec<u32> {
    variables
        .iter()
        .map(|var| support.binary_search(var).map_or(0, |index| powers[index]))
        .collect()
}

pub(super) fn auxiliary(variables: &[Symbol]) -> Symbol {
    (0..=variables.len())
        .map(|index| Symbol::new(format!("\0symrs::ideal::{index}")))
        .find(|candidate| variables.binary_search(candidate).is_err())
        .expect("one of n + 1 distinct symbols is fresh")
}

pub(super) fn lex_symbols(count: usize) -> Vec<Symbol> {
    (0..count)
        .map(|i| Symbol::new(format!("symrs::ideal::lex::{i:016x}")))
        .collect()
}

pub(super) fn rename(
    p: &Polynomial,
    source: &[Symbol],
    target: &[Symbol],
) -> Result<Polynomial, CommutativeAlgebraError> {
    let variables = p
        .variables()
        .iter()
        .map(|symbol| {
            target[source
                .iter()
                .position(|v| v == symbol)
                .expect("chart covers the ring")]
            .clone()
        })
        .collect::<Vec<_>>();
    polynomial(
        &variables,
        p.terms()
            .map(|(powers, coefficient)| (powers.to_vec(), coefficient.clone())),
    )
}

pub(super) fn extend(variables: &[Symbol]) -> (Symbol, Vec<Symbol>) {
    let aux = auxiliary(variables);
    let mut variables = variables.to_vec();
    variables.push(aux.clone());
    variables.sort_unstable();
    (aux, variables)
}
