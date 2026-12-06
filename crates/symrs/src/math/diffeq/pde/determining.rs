//! Exact coefficient matching for bounded polynomial point-symmetry ansätze.

#![allow(clippy::mutable_key_type)] // Expr substitution keys have only a derived hash cache.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::{
    Expr, Polynomial, RationalFunction, SparseMatrixLimits, SparseRationalFunctionMatrix, Symbol,
    substitute,
};

use super::analysis::{PdeAnalysisError, normal_form};
use super::jet::{JetAxis, JetCoordinate, JetFrame, SolvedJetEquation};
use super::lie_symmetry::LiePointSymmetry;

const MAX_ANSATZ_DEGREE: u8 = 3;
const MAX_PARAMETER_COUNT: usize = 2;
const MAX_PARAMETER_DEGREE: u32 = 4;
const MAX_COLUMNS: usize = 60;
const MAX_COEFFICIENT_TERMS: usize = 8_192;
const LIMITS: SparseMatrixLimits = SparseMatrixLimits {
    max_rows: 2_048,
    max_columns: MAX_COLUMNS,
    max_nonzeros: MAX_COEFFICIENT_TERMS,
    max_input_entries: MAX_COEFFICIENT_TERMS,
    max_field_operations: 200_000,
    max_dense_entries: MAX_COEFFICIENT_TERMS,
};

/// Computes a basis of point symmetries with `xi`, `tau`, and `eta` polynomial
/// in `(x,t,u)` through total degree `degree` (at most three). The PDE must
/// be polynomial or affine in `sin(u)` and `cos(u)` with polynomial jet
/// coefficients. Other symbols are generic constant parameters, so
/// specializing them can enlarge the symmetry space.
/// Each returned generator is rechecked on its own domain.
pub fn polynomial_point_symmetries(
    equation: &SolvedJetEquation,
    degree: u8,
) -> Result<Vec<LiePointSymmetry>, PdeAnalysisError> {
    if degree > MAX_ANSATZ_DEGREE {
        return Err(PdeAnalysisError::ResourceLimit);
    }
    let jet = equation;
    let mut jet_symbols: Vec<_> = jet.all_symbols().cloned().collect();
    let residual = normal_form(equation.residual())?;
    let parameter_symbols: BTreeSet<_> = residual
        .free_symbols_iter()
        .filter(|s| !jet_symbols.contains(s))
        .cloned()
        .collect();
    if parameter_symbols.len() > MAX_PARAMETER_COUNT {
        return Err(PdeAnalysisError::ResourceLimit);
    }
    let trig = TrigAtoms::in_residual(&residual, jet.coordinate(JetCoordinate::U), &jet_symbols);
    if let Some(trig) = &trig {
        jet_symbols.extend(trig.symbols.iter().cloned());
    }
    let normalized = determining_polynomial(&residual, trig.as_ref())?;
    validate_parameter_degree(&normalized, &parameter_symbols)?;
    let vars = [
        Expr::symbol(jet.independent(JetAxis::X).name()),
        Expr::symbol(jet.independent(JetAxis::T).name()),
        jet.coordinate(JetCoordinate::U),
    ];
    let monomials = monomial_basis(&vars, degree)?;
    let matrix = determining_matrix(equation, &jet_symbols, &monomials, trig.as_ref())?;
    let basis = matrix.nullspace_basis_with_limits(LIMITS)?;
    let result = recover_generators(&basis, &monomials)?;
    for generator in &result {
        if !generator.is_symmetry(equation)? {
            return Err(PdeAnalysisError::VerificationFailed(
                "determining-equation nullspace",
            ));
        }
    }
    Ok(result)
}

fn determining_matrix(
    equation: &SolvedJetEquation,
    jet_symbols: &[Symbol],
    monomials: &[Expr],
    trig: Option<&TrigAtoms>,
) -> Result<SparseRationalFunctionMatrix, PdeAnalysisError> {
    let columns = 3 * monomials.len();
    let mut row_indices = BTreeMap::new();
    let mut coefficients: BTreeMap<(usize, usize), Vec<Expr>> = BTreeMap::new();
    let mut total_terms = 0;
    for column in 0..columns {
        let mut infinitesimals = std::array::from_fn(|_| Expr::integer(0));
        infinitesimals[column / monomials.len()] = monomials[column % monomials.len()].clone();
        let [xi, tau, eta] = infinitesimals;
        let residual = LiePointSymmetry::new(xi, tau, eta).invariance_residual(equation)?;
        let polynomial = determining_polynomial(&residual, trig)?;
        let variable_indices: Vec<_> = polynomial
            .variables()
            .iter()
            .map(|symbol| {
                jet_symbols
                    .iter()
                    .position(|jet_symbol| jet_symbol == symbol)
            })
            .collect();
        for (powers, coefficient) in polynomial.terms() {
            total_terms += 1;
            if total_terms > MAX_COEFFICIENT_TERMS {
                return Err(PdeAnalysisError::ResourceLimit);
            }
            let mut jet_powers = vec![0; jet_symbols.len()];
            let mut parameter_factors = vec![Expr::from_normalized_rational(coefficient.clone())];
            for (i, &power) in powers
                .iter()
                .enumerate()
                .filter(|(_, exponent)| **exponent != 0)
            {
                if let Some(position) = variable_indices[i] {
                    jet_powers[position] = power;
                } else {
                    parameter_factors.push(Expr::pow(
                        Expr::symbol(polynomial.variables()[i].name()),
                        power,
                    )?);
                }
            }
            let next_row = row_indices.len();
            let row = *row_indices.entry(jet_powers).or_insert(next_row);
            coefficients
                .entry((row, column))
                .or_default()
                .push(Expr::mul(parameter_factors));
        }
    }
    let entries = coefficients
        .into_iter()
        .map(|((row, column), terms)| {
            Ok((
                row,
                column,
                RationalFunction::from_expr_algebraic(&Expr::add(terms))?,
            ))
        })
        .collect::<Result<Vec<_>, PdeAnalysisError>>()?;
    Ok(SparseRationalFunctionMatrix::from_triplets_with_limits(
        row_indices.len(),
        columns,
        entries,
        LIMITS,
    )?)
}

fn recover_generators(
    basis: &SparseRationalFunctionMatrix,
    monomials: &[Expr],
) -> Result<Vec<LiePointSymmetry>, PdeAnalysisError> {
    let mut result = Vec::with_capacity(basis.columns());
    for column in 0..basis.columns() {
        let mut terms: [Vec<Expr>; 3] = std::array::from_fn(|_| Vec::new());
        for (index, monomial) in monomials.iter().enumerate() {
            for (component, terms) in terms.iter_mut().enumerate() {
                if let Some(coefficient) = basis.get(component * monomials.len() + index, column) {
                    terms.push(Expr::mul([coefficient.to_expr()?, monomial.clone()]));
                }
            }
        }
        let [xi, tau, eta] = terms.map(Expr::add);
        result.push(LiePointSymmetry::new(xi, tau, eta));
    }
    Ok(result)
}

struct TrigAtoms {
    symbols: [Symbol; 2],
    replacements: HashMap<Expr, Expr>,
}

impl TrigAtoms {
    fn in_residual(expression: &Expr, value: Expr, jets: &[Symbol]) -> Option<Self> {
        let functions = ["sin", "cos"].map(|head| Expr::apply(head, [value.clone()]));
        let mut present = false;
        expression.visit_unique(|node| present |= functions.contains(node));
        if !present {
            return None;
        }
        let symbols = ["_pde_sin", "_pde_cos"].map(|name| {
            let mut symbol = Symbol::new(name);
            while expression.contains_symbol(&symbol) || jets.contains(&symbol) {
                symbol = Symbol::new(format!("_{}", symbol.name()));
            }
            symbol
        });
        let replacements = functions
            .into_iter()
            .zip(symbols.iter().map(|symbol| Expr::symbol(symbol.name())))
            .collect();
        Some(Self {
            symbols,
            replacements,
        })
    }
}

fn determining_polynomial(
    expression: &Expr,
    trig: Option<&TrigAtoms>,
) -> Result<Polynomial, PdeAnalysisError> {
    let Some(trig) = trig else {
        return as_polynomial(expression);
    };
    let polynomial = as_polynomial(&substitute(expression, &trig.replacements)?)?;
    let indices: Vec<_> = polynomial
        .variables()
        .iter()
        .enumerate()
        .filter_map(|(i, symbol)| trig.symbols.contains(symbol).then_some(i))
        .collect();
    // 1, sin(u), cos(u) are independent over polynomials in the jets and u.
    // Higher powers do not have this property (e.g. sin(u)^2 + cos(u)^2 = 1).
    if polynomial
        .terms()
        .any(|(powers, _)| indices.iter().map(|&i| u64::from(powers[i])).sum::<u64>() > 1)
    {
        return Err(PdeAnalysisError::Unsupported(
            "determining residuals must be affine in sin(u), cos(u)",
        ));
    }
    Ok(polynomial)
}

fn as_polynomial(expression: &Expr) -> Result<Polynomial, PdeAnalysisError> {
    Polynomial::from_expr(expression).map_err(|error| match error {
        crate::PolynomialError::DomainRestricted
        | crate::PolynomialError::UnsupportedExpression(_) => PdeAnalysisError::Unsupported(
            "determining equations require an unguarded polynomial or supported trigonometric PDE",
        ),
        _ => PdeAnalysisError::Polynomial(error),
    })
}

fn validate_parameter_degree(
    polynomial: &Polynomial,
    parameters: &BTreeSet<Symbol>,
) -> Result<(), PdeAnalysisError> {
    let degrees = polynomial.terms().map(|(powers, _)| {
        polynomial
            .variables()
            .iter()
            .zip(powers)
            .filter_map(|(symbol, power)| parameters.contains(symbol).then_some(power))
            .sum::<u32>()
    });
    if degrees
        .into_iter()
        .any(|degree| degree > MAX_PARAMETER_DEGREE)
    {
        return Err(PdeAnalysisError::ResourceLimit);
    }
    Ok(())
}

fn monomial_basis(variables: &[Expr; 3], degree: u8) -> Result<Vec<Expr>, PdeAnalysisError> {
    let mut monomials = Vec::new();
    for total in 0..=degree {
        for x in 0..=total {
            for t in 0..=total - x {
                let u = total - x - t;
                let factors = variables
                    .iter()
                    .zip([x, t, u])
                    .filter(|&(_, power)| power > 0)
                    .map(|(variable, power)| Expr::pow(variable.clone(), power))
                    .collect::<Result<Vec<_>, _>>()?;
                monomials.push(Expr::mul(factors));
            }
        }
    }
    Ok(monomials)
}
