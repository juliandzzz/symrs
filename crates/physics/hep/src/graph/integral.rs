use std::collections::BTreeMap;

use symrs_algebra::{RationalFunction, RationalFunctionError};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

use super::{ExternalLeg, FeynmanGraph, GraphError, SymanzikPolynomials};
use crate::ibp::{
    CertificationKind, IbpSystem, IntegralFamily, IntegralFamilyError, IntegralId, Propagator,
    ReductionError, ReductionMethod, ReductionResult, ReductionStats, SeedBounds,
};

/// Invalid kinematics, basis or target in a graph-based IBP computation.
#[derive(Debug, Error)]
pub enum GraphIbpError {
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error(transparent)]
    Family(#[from] IntegralFamilyError),
    #[error(transparent)]
    Reduction(#[from] ReductionError),
    #[error(transparent)]
    Rational(#[from] RationalFunctionError),
    #[error("IBP reduction requires a graph with at least one loop")]
    NoLoops,
    #[error("supply s and t for four external legs only; for more than four specify a Gram matrix")]
    MandelstamArity,
    #[error("the Gram matrix does not reproduce the declared square of momentum {0}")]
    ExternalSquare(String),
    #[error(
        "expected {edges} edge powers or {lines} powers including numerator lines, got {found}"
    )]
    TargetArity {
        edges: usize,
        lines: usize,
        found: usize,
    },
    #[error("auxiliary line {0} is numerator-only and cannot have a positive power")]
    PositiveNumerator(usize),
}

impl FeynmanGraph {
    /// Computes the Gram matrix of all but the last incoming momentum, in
    /// attachment order. For up to three legs their declared squared momenta
    /// suffice. For four legs give `[s, t]` with `s = (p1+p2)^2` and
    /// `t = (p1+p3)^2`, numbering the legs by attachment order.
    /// For more than four legs, supply a Gram matrix directly to the family builder.
    pub fn external_gram(
        &self,
        mandelstam: Option<[Expr; 2]>,
    ) -> Result<Vec<Vec<Expr>>, GraphIbpError> {
        let squares = self
            .external_legs()
            .map(|leg| leg.mass_squared().clone())
            .collect::<Vec<_>>();
        let gram = match (squares.as_slice(), mandelstam) {
            ([], None) | ([_], None) => Vec::new(),
            ([a, _], None) => vec![vec![a.clone()]],
            ([a, b, c], None) => {
                let ab = half_difference(c.clone(), &[a, b]);
                vec![vec![a.clone(), ab.clone()], vec![ab, b.clone()]]
            }
            ([a, b, c, d], Some([s, t])) => {
                let ab = half_difference(s, &[a, b]);
                let ac = half_difference(t, &[a, c]);
                let bc = Expr::add([half_difference(d.clone(), &[a, b, c]), neg(&ab), neg(&ac)]);
                vec![
                    vec![a.clone(), ab.clone(), ac.clone()],
                    vec![ab, b.clone(), bc.clone()],
                    vec![ac, bc, c.clone()],
                ]
            }
            _ => return Err(GraphIbpError::MandelstamArity),
        };
        Ok(gram)
    }

    /// Routes a nonempty connected loop graph and builds its IBP family, or
    /// returns `None` when the Lee–Pomeransky test proves the graph scaleless.
    ///
    /// `gram` follows [`Self::external_gram`]'s incoming-momentum convention.
    /// It must be symmetric and reproduce every declared external square,
    /// including the last by momentum conservation. Both Gram entries and
    /// internal squared masses may be rational functions.
    /// Physical denominators follow edge-ID order and must be linearly
    /// independent in the scalar-product basis. Optional numerator propagators
    /// follow those lines and use the basis of [`Self::route_momenta`]. Any
    /// remaining basis coordinates are filled with pure scalar products.
    /// Only nonpositive powers are allowed on these auxiliary lines.
    /// For up to twelve edges, the same scaling test identifies zero sectors.
    pub fn to_ibp_family(
        &self,
        gram: Vec<Vec<Expr>>,
        completion: Vec<Propagator>,
        dimension: Symbol,
    ) -> Result<Option<IntegralFamily>, GraphIbpError> {
        if !self.is_connected() {
            return Err(GraphError::DisconnectedRouting.into());
        }
        let loops = self.loop_number();
        if loops == 0 {
            return Err(GraphIbpError::NoLoops);
        }
        let legs = self.external_legs().collect::<Vec<_>>();
        let products = validate_gram(&gram, &legs)?;
        let polynomials =
            SymanzikPolynomials::with_rational_coefficients(self.topology(), |cut| {
                cut_square(&gram, &legs, cut)
            })?;
        if polynomials.is_scaleless() {
            return Ok(None);
        }
        let mut builder = IntegralFamily::builder(loops, products)
            .dimension(dimension)
            .complete_basis_with(completion);
        for propagator in self.route_momenta()?.to_propagators()? {
            builder = builder.base_propagator(propagator);
        }
        for sector in polynomials.scaleless_sectors()? {
            builder = builder.zero_sector(sector);
        }
        Ok(Some(builder.build()?))
    }

    /// Reduces one graph integral with the row-pruned Rayon modular backend.
    /// Powers may cover just the physical propagators (numerators default to
    /// zero), or include the completion lines. The result uses the padded
    /// index tuple. A scaleless graph or sector gives an empty master
    /// combination without generating any identities or using any primes.
    pub fn reduce_graph_integral(
        &self,
        gram: Vec<Vec<Expr>>,
        completion: Vec<Propagator>,
        dimension: Symbol,
        powers: &[i32],
        bounds: SeedBounds,
    ) -> Result<ReductionResult, GraphIbpError> {
        let family = self.to_ibp_family(gram, completion, dimension)?;
        let edges = self.internal_edge_count();
        let loops = self.loop_number();
        let independent = self.external_leg_count().saturating_sub(1);
        let lines = family.as_ref().map_or_else(
            || edges.max(loops * (loops + 1) / 2 + loops * independent),
            IntegralFamily::line_count,
        );
        if powers.len() != edges && powers.len() != lines {
            return Err(GraphIbpError::TargetArity {
                edges,
                lines,
                found: powers.len(),
            });
        }
        if let Some(line) = powers[edges..].iter().position(|&power| power > 0) {
            return Err(GraphIbpError::PositiveNumerator(edges + line));
        }
        let mut powers = powers.to_vec();
        powers.resize(lines, 0);
        let target = IntegralId::new(powers);
        let Some(family) = family.filter(|family| !family.is_zero_sector(&target)) else {
            return Ok(zero_reduction(target));
        };
        let targets = &[target];
        let system = IbpSystem::generate(&family, targets, bounds)?;
        Ok(system.reduce_modular(targets, &BTreeMap::new(), 2)?)
    }
}

fn validate_gram(
    gram: &[Vec<Expr>],
    legs: &[&ExternalLeg],
) -> Result<Vec<Vec<RationalFunction>>, GraphIbpError> {
    let expected = legs.len().saturating_sub(1);
    if gram.len() != expected || gram.iter().any(|row| row.len() != expected) {
        return Err(IntegralFamilyError::ExternalProductShape { expected }.into());
    }
    let gram = gram
        .iter()
        .map(|row| {
            row.iter()
                .map(RationalFunction::from_expr_algebraic)
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    for i in 0..expected {
        for j in 0..i {
            if gram[i][j] != gram[j][i] {
                return Err(IntegralFamilyError::ExternalProductNotSymmetric.into());
            }
        }
    }
    if let Some((last, independent)) = legs.split_last() {
        for (i, leg) in independent.iter().enumerate() {
            check_square(leg, &gram[i][i])?;
        }
        let square = gram
            .iter()
            .flatten()
            .try_fold(RationalFunction::zero(), |sum, term| sum.add(term))?;
        check_square(last, &square)?;
    }
    Ok(gram)
}

fn check_square(leg: &ExternalLeg, square: &RationalFunction) -> Result<(), GraphIbpError> {
    if !leg.matches_mass_shell(square)? {
        return Err(GraphIbpError::ExternalSquare(
            leg.momentum_name().to_owned(),
        ));
    }
    Ok(())
}

fn cut_square(gram: &[Vec<Expr>], legs: &[&ExternalLeg], cut: &[&ExternalLeg]) -> Expr {
    let contains = |leg: &ExternalLeg| {
        cut.iter()
            .any(|member| member.momentum_name() == leg.momentum_name())
    };
    let complement = contains(legs.last().expect("a nonempty cut has external legs"));
    let selected = (0..gram.len()).filter(|&i| contains(legs[i]) != complement);
    Expr::add(
        selected
            .clone()
            .flat_map(|i| selected.clone().map(move |j| gram[i][j].clone())),
    )
}

fn half_difference(left: Expr, right: &[&Expr]) -> Expr {
    Expr::mul([
        Expr::rational(1, 2).expect("one half is rational"),
        Expr::add(std::iter::once(left).chain(right.iter().map(|expr| neg(expr)))),
    ])
}

fn neg(expr: &Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expr.clone()])
}

fn zero_reduction(target: IntegralId) -> ReductionResult {
    ReductionResult {
        masters: Vec::new(),
        solutions: BTreeMap::from([(target, BTreeMap::new())]),
        stats: ReductionStats {
            identities: 0,
            columns: 0,
            masters: 0,
            method: ReductionMethod::Modular,
            primes: 0,
            samples: 0,
            certified: true,
            certification: CertificationKind::Exact,
        },
    }
}
