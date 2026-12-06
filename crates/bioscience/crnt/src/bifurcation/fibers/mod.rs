use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::real_geometry::CadLimits;
use symrs::real_geometry::cad::{CadCell, CadTree, cylindrical_algebraic_decomposition};
use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::real_geometry::qe::choose_variable_order;
use symrs::{Expr, Polynomial, RealAlgebraic, RealAlgebraicLimits, Symbol, real_roots_with_limits};
use symrs_core::substitute;

use crate::CrntError;
use crate::network::ReactionNetwork;

use super::PositiveSteadyStates;

pub(super) fn univariate(
    network: &ReactionNetwork,
    species: &Symbol,
    parameters: &BTreeMap<Symbol, BigRational>,
    limits: RealAlgebraicLimits,
) -> Result<PositiveSteadyStates, CrntError> {
    if parameters.values().any(|value| !value.is_positive()) {
        return Ok(PositiveSteadyStates::Finite(Vec::new()));
    }
    let ode = Polynomial::from_expr(&rational_substitution(parameters)(
        &network.mass_action_odes()?[0],
    )?)?;
    if ode.is_zero() {
        return Ok(PositiveSteadyStates::Infinite {
            sample: BTreeMap::from([(
                species.clone(),
                RealAlgebraic::from_rational(BigRational::one())?,
            )]),
        });
    }
    if ode.variables().is_empty() {
        return Ok(PositiveSteadyStates::Finite(Vec::new()));
    }
    let zero = RealAlgebraic::from_rational(BigRational::zero())?;
    let mut points = Vec::new();
    for root in real_roots_with_limits(&ode, limits)? {
        if root.compare_with_limits(&zero, limits)? == Ordering::Greater {
            points.push(BTreeMap::from([(species.clone(), root)]));
        }
    }
    Ok(PositiveSteadyStates::Finite(points))
}

pub(super) fn specialize(
    formula: &RealFormula,
    parameters: &BTreeMap<Symbol, BigRational>,
) -> Result<RealFormula, CrntError> {
    map_atoms(formula, &mut rational_substitution(parameters))
}

#[expect(
    clippy::mutable_key_type,
    reason = "Expr only caches its immutable structural hash"
)]
fn rational_substitution(
    parameters: &BTreeMap<Symbol, BigRational>,
) -> impl Fn(&Expr) -> Result<Expr, CrntError> {
    let replacements: HashMap<_, _> = parameters
        .iter()
        .map(|(symbol, rational)| {
            (
                Expr::symbol(symbol.name()),
                Expr::from_normalized_rational(rational.clone()),
            )
        })
        .collect();
    move |expression| Ok(substitute(expression, &replacements)?)
}

pub(super) fn map_atoms(
    formula: &RealFormula,
    map: &mut impl FnMut(&Expr) -> Result<Expr, CrntError>,
) -> Result<RealFormula, CrntError> {
    Ok(match formula {
        RealFormula::True | RealFormula::False => formula.clone(),
        RealFormula::Atom(atom) => {
            let (polynomial, relation) = atom.clone().into_parts();
            RealFormula::atom(
                Polynomial::from_expr(&map(&polynomial.to_expr())?)?,
                relation,
            )
        }
        RealFormula::And(terms) | RealFormula::Or(terms) => {
            let mapped = terms
                .iter()
                .map(|term| map_atoms(term, map))
                .collect::<Result<Vec<_>, _>>()?;
            if matches!(formula, RealFormula::And(_)) {
                RealFormula::and_all(mapped)
            } else {
                RealFormula::or_all(mapped)
            }
        }
        _ => unreachable!("equilibrium loci use only and/or of polynomial atoms"),
    })
}

pub(super) fn matching_cells(
    formula: &RealFormula,
    variables: &[Symbol],
    limits: CadLimits,
) -> Result<(CadTree, CellPredicate), CrntError> {
    let mut polynomials = Vec::new();
    let predicate = CellPredicate::compile(formula, &mut polynomials);
    let order = choose_variable_order(&polynomials, variables);
    let tree = cylindrical_algebraic_decomposition(&polynomials, &order, limits)?;
    Ok((tree, predicate))
}

pub(super) enum CellPredicate {
    Constant(bool),
    Atom(usize, RelationOp),
    And(Vec<Self>),
    Or(Vec<Self>),
}

impl CellPredicate {
    pub(super) fn holds(&self, cell: &CadCell) -> bool {
        match self {
            Self::Constant(value) => *value,
            Self::Atom(index, relation) => {
                relation.holds(cell.sign_table()[*index].expect("full CAD samples have all signs"))
            }
            Self::And(children) => children.iter().all(|child| child.holds(cell)),
            Self::Or(children) => children.iter().any(|child| child.holds(cell)),
        }
    }

    fn compile(formula: &RealFormula, polynomials: &mut Vec<Polynomial>) -> Self {
        match formula {
            RealFormula::True => Self::Constant(true),
            RealFormula::False => Self::Constant(false),
            RealFormula::Atom(atom) => {
                let (polynomial, relation) = atom.clone().into_parts();
                let index = polynomials.len();
                polynomials.push(polynomial);
                Self::Atom(index, relation)
            }
            RealFormula::And(children) => Self::And(
                children
                    .iter()
                    .map(|child| Self::compile(child, polynomials))
                    .collect(),
            ),
            RealFormula::Or(children) => Self::Or(
                children
                    .iter()
                    .map(|child| Self::compile(child, polynomials))
                    .collect(),
            ),
            _ => unreachable!("equilibrium loci use only and/or of polynomial atoms"),
        }
    }
}
