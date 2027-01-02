//! Exact affine graph construction and the Hurwitz criterion on that graph.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use symrs::math::SymbolicMatrixLimits;
use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::{Expr, Polynomial, RationalFunction, Symbol, SymbolicExprMatrix};
use symrs_algebra::Monomial;

use crate::dynamics::HurwitzAnalysis;
use crate::error::CrntError;

use super::domain::{self, clear_denominators};
use super::{FastSlowSystem, ReducedSystem, conservation};

impl FastSlowSystem {
    /// Eliminates a square system whose rational fast RHS have numerators
    /// jointly affine in the fast coordinates. The result excludes every point
    /// where the fast numerator matrix is singular. Nonlinear or structurally
    /// singular fast equations are not treated as regular graphs.
    pub fn reduce(&self, limits: SymbolicMatrixLimits) -> Result<ReducedSystem, CrntError> {
        let mut domain = domain::SourceDomain::default();
        let slow_rhs = domain.vector_field(&self.slow)?;
        let fast_rhs = domain.vector_field(&self.fast)?;
        domain.require_positive(&self.positive)?;

        let fast_keys: Vec<_> = self.fast.iter().map(|(key, _)| key.clone()).collect();
        let (coefficients, rhs) = affine_system(&fast_keys, &fast_rhs, limits)?;
        let (determinant, graph) = solve_graph(&fast_keys, &coefficients, &rhs, limits)?;
        let domain = domain.on_graph(&graph, determinant)?;
        let slow_odes = substitute_slow_odes(&self.slow, &slow_rhs, &graph)?;
        let coordinates = self
            .parameters
            .iter()
            .chain(self.slow.iter().map(|(key, _)| key))
            .cloned()
            .collect();
        let hurwitz = hurwitz_conditions(&coefficients, &fast_rhs, &graph, &coordinates, limits)?;
        let conservation_laws =
            conservation::identify(&self.slow, &self.fast, &slow_rhs, &fast_rhs, limits)?;
        Ok(ReducedSystem {
            fast_graph: graph.into_iter().collect(),
            slow_odes,
            domain,
            hurwitz,
            coordinates,
            conservation_laws,
        })
    }
}

fn solve_graph(
    fast: &[Symbol],
    coefficients: &SymbolicExprMatrix,
    rhs: &SymbolicExprMatrix,
    limits: SymbolicMatrixLimits,
) -> Result<(Polynomial, HashMap<Symbol, RationalFunction>), CrntError> {
    let determinant = Polynomial::from_expr(&coefficients.determinant_with_limits(limits)?)?;
    if determinant.is_zero() {
        return Err(CrntError::SingularFastSubsystem);
    }
    // The adjugate introduces no restrictions from a choice of elimination pivots.
    let numerators = coefficients
        .adjugate_with_limits(limits)?
        .mul_with_limits(rhs, limits)?;
    let graph = fast
        .iter()
        .enumerate()
        .map(|(row, key)| {
            let numerator = Polynomial::from_expr(&numerators[(row, 0)])?;
            Ok((
                key.clone(),
                RationalFunction::new(numerator, determinant.clone())?,
            ))
        })
        .collect::<Result<_, CrntError>>()?;
    Ok((determinant, graph))
}

fn hurwitz_conditions(
    coefficients: &SymbolicExprMatrix,
    equations: &[RationalFunction],
    graph: &HashMap<Symbol, RationalFunction>,
    coordinates: &BTreeSet<Symbol>,
    limits: SymbolicMatrixLimits,
) -> Result<RealFormula, CrntError> {
    let jacobian = polynomial_fast_jacobian(coefficients, equations, graph, limits)?;
    let analysis =
        HurwitzAnalysis::from_jacobian(&jacobian, &spectral_symbol(coordinates), limits)?;
    let last = analysis
        .coefficients()
        .last()
        .expect("characteristic polynomial is monic");
    // Δ_n = a_n Δ_(n−1); in dimension one the required inequality is a_1 > 0.
    Ok(RealFormula::and_all(
        analysis
            .determinants()
            .chain([last])
            .map(|poly| RealFormula::atom(poly.clone(), RelationOp::Gt)),
    ))
}

fn polynomial_fast_jacobian(
    coefficients: &SymbolicExprMatrix,
    equations: &[RationalFunction],
    graph: &HashMap<Symbol, RationalFunction>,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, CrntError> {
    // For g_i = N_i / d_i and N_i = 0 on the graph, D_z g_i = D_z N_i / d_i.
    let denominators = equations
        .iter()
        .map(|equation| {
            RationalFunction::from_polynomial(equation.denominator().clone()).substitute(graph)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let fields = coefficients
        .iter_stored()
        .map(|(row, _, entry)| {
            RationalFunction::from_polynomial(Polynomial::from_expr(entry)?).div(&denominators[row])
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (denominator, numerators) = clear_denominators(&fields)?;
    // Multiplying every entry by the SAME strictly positive D² preserves the spectrum sign.
    let entries = coefficients
        .iter_stored()
        .zip(numerators)
        .map(|((row, column, _), n)| Ok((row, column, n.mul(&denominator)?.to_expr())))
        .collect::<Result<Vec<_>, CrntError>>()?;
    let dimension = equations.len();
    Ok(SymbolicExprMatrix::from_triplets_with_limits(
        dimension, dimension, entries, limits,
    )?)
}

fn substitute_slow_odes(
    equations: &[(Symbol, Expr)],
    rhs: &[RationalFunction],
    graph: &HashMap<Symbol, RationalFunction>,
) -> Result<BTreeMap<Symbol, RationalFunction>, CrntError> {
    equations
        .iter()
        .zip(rhs)
        .map(|((key, _), value)| Ok((key.clone(), value.substitute(graph)?)))
        .collect()
}

fn affine_system(
    fast: &[Symbol],
    equations: &[RationalFunction],
    limits: SymbolicMatrixLimits,
) -> Result<(SymbolicExprMatrix, SymbolicExprMatrix), CrntError> {
    let mut coefficients = Vec::with_capacity(fast.len());
    let mut rhs = Vec::with_capacity(fast.len());
    for equation in equations {
        let mut row = affine_coefficients(equation.numerator(), fast)?;
        let constant = row
            .pop()
            .expect("affine coefficient row has a constant term");
        coefficients.push(row);
        rhs.push(vec![Expr::mul([Expr::integer(-1), constant])]);
    }
    Ok((
        SymbolicExprMatrix::from_rows_with_limits(coefficients, limits)?,
        SymbolicExprMatrix::from_rows_with_limits(rhs, limits)?,
    ))
}

fn affine_coefficients(polynomial: &Polynomial, fast: &[Symbol]) -> Result<Vec<Expr>, CrntError> {
    let slots: Vec<_> = polynomial
        .variables()
        .iter()
        .map(|symbol| fast.iter().position(|key| key == symbol))
        .collect();
    let retained: Vec<_> = polynomial
        .variables()
        .iter()
        .zip(&slots)
        .filter(|(_, slot)| slot.is_none())
        .map(|(key, _)| key.clone())
        .collect();
    let constant_slot = fast.len();
    let mut coefficients = vec![
        Polynomial {
            variables: retained,
            terms: BTreeMap::new()
        };
        fast.len() + 1
    ];
    for (powers, coefficient) in polynomial.terms() {
        let mut slot = constant_slot;
        let mut rest = Vec::new();
        for (&power, &fast_slot) in powers.iter().zip(&slots) {
            match fast_slot {
                None => rest.push(power),
                Some(_) if power == 0 => (),
                Some(index) if power == 1 && slot == constant_slot => slot = index,
                Some(_) => {
                    return Err(CrntError::UnsupportedReduction {
                        reason: "the fast numerators must be jointly affine in the fast coordinates",
                    });
                }
            }
        }
        coefficients[slot]
            .terms
            .insert(Monomial(rest.into_boxed_slice()), coefficient.clone());
    }
    Ok(coefficients.iter().map(Polynomial::to_expr).collect())
}

fn spectral_symbol(coordinates: &BTreeSet<Symbol>) -> Symbol {
    let mut name = String::from("__crnt_qssa_lambda");
    loop {
        let candidate = Symbol::new(&name);
        if !coordinates.contains(&candidate) {
            return candidate;
        }
        name.push('_');
    }
}
