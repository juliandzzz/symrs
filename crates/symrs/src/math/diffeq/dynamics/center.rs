//! Exact Taylor jets of center manifolds and their reduced vector fields.

use symrs_algebra::polynomial::Monomial;
use thiserror::Error;

use crate::math::{PredicateDecision, SymbolicMatrixError, SymbolicMatrixLimits};
use crate::simplification::complex_re;
use crate::{Expr, Symbol, SymbolicExprMatrix};

use super::equilibrium::spectral_symbol;
use super::normal_form::{
    JetError, JetLimits,
    jet::{self, Jet, Work, compose, jacobian_product, neg, prove_zero, zero_decision},
};

/// Optional jet and exact symbolic matrix bounds.
#[derive(Clone, Copy, Debug, Default)]
pub struct CenterManifoldLimits {
    jet: JetLimits,
    matrix: SymbolicMatrixLimits,
}

impl CenterManifoldLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            jet: JetLimits::unbounded(),
            matrix: SymbolicMatrixLimits::unbounded(),
        }
    }

    #[must_use]
    pub const fn with_jet_limits(mut self, jet: JetLimits) -> Self {
        self.jet = jet;
        self
    }

    #[must_use]
    pub const fn with_matrix_limits(mut self, matrix: SymbolicMatrixLimits) -> Self {
        self.matrix = matrix;
        self
    }
}

/// Linear coordinates in which the first `center_dimension` entries are the center block.
#[derive(Clone, Copy, Debug)]
pub enum CenterSplit<'a> {
    /// The caller has already expressed the field in split coordinates.
    Coordinates { center_dimension: usize },
    /// The columns of `basis` are the split basis vectors in the input coordinates:
    /// `x = basis · (u, v)`. New coordinate labels are taken from the input state list.
    Basis {
        center_dimension: usize,
        basis: &'a SymbolicExprMatrix,
    },
}

/// A Taylor graph `v = h(u)` and reduced dynamics `u' = F_c(u, h(u))`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CenterManifoldJet {
    pub order: u32,
    pub center_variables: Vec<Symbol>,
    pub hyperbolic_variables: Vec<Symbol>,
    /// Hyperbolic coordinates of the graph; every component starts at degree two.
    pub graph: Vec<Expr>,
    pub reduced_field: Vec<Expr>,
    /// The verified residual `F_h(u, h(u)) - Dh · F_c(u, h(u))` through `order`.
    pub invariance_residual: Vec<Expr>,
}

/// Failure to certify a splitting or solve its homological equation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum CenterManifoldError {
    #[error(transparent)]
    Jet(#[from] JetError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error("center dimension {center} is outside 1..={total}")]
    InvalidCenterDimension { center: usize, total: usize },
    #[error("the splitting basis must be a square {expected}-dimensional constant matrix")]
    InvalidBasis { expected: usize },
    #[error("the splitting basis is singular or its invertibility domain cannot be certified")]
    UncertifiedBasis,
    #[error(
        "the linear entry ({row}, {column}) across the proposed blocks is not certified zero: {entry}"
    )]
    UnsplitLinearPart {
        row: usize,
        column: usize,
        entry: Expr,
    },
    #[error("eigenvalue {eigenvalue} does not belong to the purported {block} block")]
    WrongSpectrum {
        block: &'static str,
        eigenvalue: Expr,
    },
    #[error("could not certify eigenvalue {eigenvalue} in the purported {block} block")]
    UndecidableSpectrum {
        block: &'static str,
        eigenvalue: Expr,
    },
    #[error("the homogeneous degree-{degree} center-manifold operator is singular")]
    SingularHomologicalOperator { degree: u32 },
    #[error(
        "could not certify the inverse of the homogeneous degree-{degree} center-manifold operator"
    )]
    UndecidableHomologicalOperator { degree: u32 },
}

/// Computes the total-degree Taylor jet of a center manifold at the origin.
///
/// The first block must have purely imaginary spectrum (including zero), and
/// every eigenvalue in the second block must have nonzero real part. Neither
/// block needs to be diagonal or semisimple. The expansion uses the exact local
/// smooth fragment supported by [`crate::math::multivariate_series::multivariate_taylor`]
/// or a polynomial with state-independent coefficients. The result certifies
/// a finite invariance equation; it does not assert an analytic center manifold.
///
/// # Errors
/// Rejects invalid dimensions or orders, uncertified equilibria or spectra,
/// noninvertible bases, and homological systems outside the exact rational-function
/// matrix solver or whose inverses cannot be certified on the supplied data.
pub fn center_manifold(
    variables: &[Symbol],
    field: &[Expr],
    split: CenterSplit<'_>,
    order: u32,
    limits: CenterManifoldLimits,
) -> Result<CenterManifoldJet, CenterManifoldError> {
    let dimension = variables.len();
    let mut work = Work::new(variables, field, order, limits.jet)?;
    let center_dimension = match split {
        CenterSplit::Coordinates { center_dimension }
        | CenterSplit::Basis {
            center_dimension, ..
        } => center_dimension,
    };
    if !(1..=dimension).contains(&center_dimension) {
        return Err(CenterManifoldError::InvalidCenterDimension {
            center: center_dimension,
            total: dimension,
        });
    }
    let mut field = work.field(variables, field, order)?;
    if let CenterSplit::Basis { basis, .. } = split {
        field =
            change_linear_coordinates(&field, variables, basis, order, limits.matrix, &mut work)?;
    }
    let blocks = LinearBlocks::extract(&field, center_dimension, limits.matrix)?;
    let center_variables = &variables[..center_dimension];
    let hyperbolic_variables = &variables[center_dimension..];
    let mut parameterization = Jet::identity(center_dimension);
    parameterization.resize_with(dimension, Jet::default);
    solve_graph(
        &field,
        &mut parameterization,
        &blocks,
        order,
        limits.matrix,
        &mut work,
    )?;
    let on_graph = compose(&field, &parameterization, order, &mut work)?;
    let (reduced, hyperbolic) = on_graph.split_at(center_dimension);
    let graph = &parameterization[center_dimension..];
    let tangent = jacobian_product(graph, reduced, order, &mut work)?;
    let invariance_residual = jet::verify_residual(hyperbolic, &tangent, &mut work)?;
    Ok(CenterManifoldJet {
        order,
        center_variables: center_variables.to_vec(),
        hyperbolic_variables: hyperbolic_variables.to_vec(),
        graph: jet::expressions(graph, center_variables),
        reduced_field: jet::expressions(reduced, center_variables),
        invariance_residual,
    })
}

fn change_linear_coordinates(
    field: &[Jet],
    variables: &[Symbol],
    basis: &SymbolicExprMatrix,
    order: u32,
    limits: SymbolicMatrixLimits,
    work: &mut Work,
) -> Result<Vec<Jet>, CenterManifoldError> {
    let dimension = variables.len();
    if basis.shape() != (dimension, dimension)
        || basis.iter_stored().any(|(_, _, value)| {
            value
                .free_symbols_iter()
                .any(|symbol| variables.contains(symbol))
        })
    {
        return Err(CenterManifoldError::InvalidBasis {
            expected: dimension,
        });
    }
    if !jet::certified_guards(basis.domain_conditions()) {
        return Err(CenterManifoldError::UncertifiedBasis);
    }
    let inverse = match basis.inverse_with_limits(limits) {
        Err(SymbolicMatrixError::Singular) => return Err(CenterManifoldError::UncertifiedBasis),
        result => result?,
    };
    if !matrix_domain_is_certified(&inverse) {
        return Err(CenterManifoldError::UncertifiedBasis);
    }
    let original_coordinates = apply_matrix(basis, &Jet::identity(dimension), work)?;
    let evaluated = compose(field, &original_coordinates, order, work)?;
    Ok(apply_matrix(&inverse, &evaluated, work)?)
}

struct LinearBlocks {
    center: SymbolicExprMatrix,
    hyperbolic: SymbolicExprMatrix,
}

impl LinearBlocks {
    fn extract(
        field: &[Jet],
        center_dimension: usize,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, CenterManifoldError> {
        let mut center = Vec::new();
        let mut hyperbolic = Vec::new();
        for (row, jet) in field.iter().enumerate() {
            for column in 0..field.len() {
                let entry = jet.linear_coefficient(field.len(), column);
                if prove_zero(&entry) {
                    continue;
                }
                match (row < center_dimension, column < center_dimension) {
                    (true, true) => center.push((row, column, entry)),
                    (false, false) => {
                        hyperbolic.push((row - center_dimension, column - center_dimension, entry))
                    }
                    _ => return Err(CenterManifoldError::UnsplitLinearPart { row, column, entry }),
                }
            }
        }
        let hyperbolic_dimension = field.len() - center_dimension;
        let center = SymbolicExprMatrix::from_triplets_with_limits(
            center_dimension,
            center_dimension,
            center,
            limits,
        )?;
        let hyperbolic = SymbolicExprMatrix::from_triplets_with_limits(
            hyperbolic_dimension,
            hyperbolic_dimension,
            hyperbolic,
            limits,
        )?;
        certify_spectrum(&center, true, limits)?;
        certify_spectrum(&hyperbolic, false, limits)?;
        Ok(Self { center, hyperbolic })
    }

    fn homological_operator(
        &self,
        monomials: &[Monomial],
        limits: SymbolicMatrixLimits,
    ) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
        let count = monomials.len();
        let dimension = count.checked_mul(self.hyperbolic.rows()).ok_or(
            SymbolicMatrixError::DimensionOverflow {
                rows: count,
                columns: self.hyperbolic.rows(),
            },
        )?;
        let index = |component: usize, term: usize| component * count + term;
        // Column (k, alpha) is L(u^alpha e_k) = D(u^alpha e_k) Au - B u^alpha e_k.
        let derivative = (0..self.hyperbolic.rows()).flat_map(|component| {
            monomials
                .iter()
                .enumerate()
                .flat_map(move |(column, powers)| {
                    self.center.iter_stored().filter_map(move |(i, j, a)| {
                        let exponent = powers.0[i];
                        if exponent == 0 {
                            return None;
                        }
                        let mut image = powers.clone();
                        image.0[i] -= 1;
                        image.0[j] += 1;
                        let row = monomials
                            .binary_search(&image)
                            .expect("closed homogeneous basis");
                        Some((
                            index(component, row),
                            index(component, column),
                            Expr::mul([Expr::integer(exponent), a.clone()]),
                        ))
                    })
                })
        });
        let multiplication = self.hyperbolic.iter_stored().flat_map(|(i, j, b)| {
            (0..count).map(move |term| (index(i, term), index(j, term), neg(b.clone())))
        });
        SymbolicExprMatrix::from_triplets_with_limits(
            dimension,
            dimension,
            derivative.chain(multiplication),
            limits,
        )
    }
}

fn certify_spectrum(
    matrix: &SymbolicExprMatrix,
    center: bool,
    limits: SymbolicMatrixLimits,
) -> Result<(), CenterManifoldError> {
    if matrix.rows() == 0 {
        return Ok(());
    }
    let block = if center { "center" } else { "hyperbolic" };
    for (eigenvalue, _) in matrix.eigenvalues_with_limits(&spectral_symbol(matrix), limits)? {
        let decision = if jet::certified_guards(eigenvalue.domain_conditions()) {
            zero_decision(&complex_re(&eigenvalue.without_conditions(), None))
        } else {
            PredicateDecision::Unknown
        };
        match (center, decision) {
            (true, PredicateDecision::True) | (false, PredicateDecision::False) => {}
            (_, PredicateDecision::Unknown) => {
                return Err(CenterManifoldError::UndecidableSpectrum { block, eigenvalue });
            }
            _ => return Err(CenterManifoldError::WrongSpectrum { block, eigenvalue }),
        }
    }
    Ok(())
}

fn solve_graph(
    field: &[Jet],
    parameterization: &mut [Jet],
    blocks: &LinearBlocks,
    order: u32,
    limits: SymbolicMatrixLimits,
    work: &mut Work,
) -> Result<(), CenterManifoldError> {
    let dimension = blocks.center.rows();
    if blocks.hyperbolic.rows() == 0 {
        return Ok(());
    }
    for degree in 2..=order {
        work.charge(1)?;
        let on_graph = compose(field, parameterization, degree, work)?;
        let (reduced, hyperbolic) = on_graph.split_at(dimension);
        let graph = &mut parameterization[dimension..];
        let tangent = jacobian_product(graph, reduced, degree, work)?;
        let residual = hyperbolic
            .iter()
            .zip(&tangent)
            .map(|(flow, tangent)| flow.plus(&tangent.negated(), work))
            .collect::<Result<Vec<_>, _>>()?;
        if residual
            .iter()
            .all(|jet| jet.homogeneous(degree).all(|(_, a)| prove_zero(a)))
        {
            continue;
        }
        let monomials = homogeneous_basis(dimension, degree);
        let operator = blocks.homological_operator(&monomials, limits)?;
        let inverse = match operator.inverse_with_limits(limits) {
            Err(SymbolicMatrixError::Singular) => {
                return Err(CenterManifoldError::SingularHomologicalOperator { degree });
            }
            result => result?,
        };
        if !matrix_domain_is_certified(&inverse) {
            return Err(CenterManifoldError::UndecidableHomologicalOperator { degree });
        }
        work.charge(inverse.stored_entries())?;
        apply_homogeneous_solution(graph, &residual, &monomials, &inverse);
    }
    Ok(())
}

fn apply_homogeneous_solution(
    graph: &mut [Jet],
    forcing: &[Jet],
    monomials: &[Monomial],
    inverse: &SymbolicExprMatrix,
) {
    let count = monomials.len();
    let rhs = forcing
        .iter()
        .flat_map(|jet| monomials.iter().map(|m| jet.coefficient(m)))
        .collect::<Vec<_>>();
    for (row, column, entry) in inverse.iter_stored() {
        graph[row / count].insert(
            monomials[row % count].clone(),
            Expr::mul([entry.without_conditions(), rhs[column].clone()]),
        );
    }
}

fn homogeneous_basis(dimension: usize, degree: u32) -> Vec<Monomial> {
    fn enumerate(prefix: &mut Vec<u32>, left: usize, degree: u32, out: &mut Vec<Monomial>) {
        if left == 1 {
            prefix.push(degree);
            out.push(Monomial(prefix.clone().into_boxed_slice()));
            prefix.pop();
            return;
        }
        for power in 0..=degree {
            prefix.push(power);
            enumerate(prefix, left - 1, degree - power, out);
            prefix.pop();
        }
    }
    let mut basis = Vec::new();
    enumerate(
        &mut Vec::with_capacity(dimension),
        dimension,
        degree,
        &mut basis,
    );
    basis
}

fn apply_matrix(
    matrix: &SymbolicExprMatrix,
    field: &[Jet],
    work: &mut Work,
) -> Result<Vec<Jet>, JetError> {
    debug_assert_eq!(matrix.columns(), field.len());
    let mut result = vec![Jet::default(); matrix.rows()];
    for (row, column, entry) in matrix.iter_stored() {
        result[row] = result[row].plus(&field[column].scaled(&entry.without_conditions()), work)?;
    }
    Ok(result)
}

fn matrix_domain_is_certified(matrix: &SymbolicExprMatrix) -> bool {
    let certified = jet::certified_guards;
    certified(matrix.domain_conditions())
        && matrix
            .iter_stored()
            .all(|(_, _, entry)| certified(entry.domain_conditions()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_expr;

    fn expr(text: &str) -> Expr {
        parse_expr(text).unwrap()
    }

    fn variables<const N: usize>(names: [&str; N]) -> [Symbol; N] {
        names.map(Symbol::new)
    }

    #[test]
    fn solves_through_quintic_degree_and_reduces_the_flow() {
        let result = center_manifold(
            &variables(["x", "y"]),
            &[expr("x*y"), expr("-y+x^2")],
            CenterSplit::Coordinates {
                center_dimension: 1,
            },
            5,
            CenterManifoldLimits::default(),
        )
        .unwrap();
        assert_eq!(result.graph, [expr("x^2-2*x^4")]);
        assert_eq!(result.reduced_field, [expr("x^3-2*x^5")]);
        assert_eq!(result.invariance_residual, [Expr::integer(0)]);
    }

    #[test]
    fn exact_block_solver_handles_jordan_blocks_in_both_subspaces() {
        let result = center_manifold(
            &variables(["x", "y", "z", "w"]),
            &[expr("y"), expr("0"), expr("-z+w+x^2"), expr("-w+x^2")],
            CenterSplit::Coordinates {
                center_dimension: 2,
            },
            3,
            CenterManifoldLimits::default(),
        )
        .unwrap();
        assert_eq!(
            result.graph,
            [expr("2*x^2-6*x*y+8*y^2"), expr("x^2-2*x*y+2*y^2")]
        );
        assert_eq!(result.reduced_field, [expr("y"), expr("0")]);
        assert_eq!(
            result.invariance_residual,
            [Expr::integer(0), Expr::integer(0)]
        );
    }

    #[test]
    fn certifies_real_rotational_center_and_nontrivial_split_basis() {
        let rotation = center_manifold(
            &variables(["x", "y", "z"]),
            &[expr("-y"), expr("x"), expr("-z+x^2+y^2")],
            CenterSplit::Coordinates {
                center_dimension: 2,
            },
            3,
            CenterManifoldLimits::default(),
        )
        .unwrap();
        assert_eq!(rotation.graph, [expr("x^2+y^2")]);
        assert_eq!(rotation.reduced_field, [expr("-y"), expr("x")]);
        let basis = SymbolicExprMatrix::from_rows(vec![
            vec![expr("1"), expr("1")],
            vec![expr("0"), expr("1")],
        ])
        .unwrap();
        let result = center_manifold(
            &variables(["x", "y"]),
            &[expr("-y+(x-y)^2"), expr("-y+(x-y)^2")],
            CenterSplit::Basis {
                center_dimension: 1,
                basis: &basis,
            },
            3,
            CenterManifoldLimits::default(),
        )
        .unwrap();
        assert_eq!(result.graph, [expr("x^2")]);
        assert_eq!(result.reduced_field, [Expr::integer(0)]);
    }

    #[test]
    fn differentiates_smooth_fields_and_rejects_a_pole_at_the_equilibrium() {
        let split = CenterSplit::Coordinates {
            center_dimension: 1,
        };
        let limits = CenterManifoldLimits::default();
        let vars = variables(["x", "y"]);
        let result = center_manifold(
            &vars,
            &[
                Expr::integer(0),
                Expr::add([
                    expr("-y-x"),
                    Expr::mul([expr("x^2"), Expr::pow(expr("1+x"), -1).unwrap()]),
                    Expr::apply("sin", [Expr::symbol("x")]),
                ]),
            ],
            split,
            3,
            limits,
        )
        .unwrap();
        assert_eq!(
            result.graph,
            [Expr::add([
                expr("x^2"),
                Expr::mul([Expr::rational(-7, 6).unwrap(), expr("x^3")])
            ])]
        );
        assert_eq!(result.invariance_residual, [Expr::integer(0)]);
        assert!(matches!(
            center_manifold(
                &vars,
                &[
                    Expr::integer(0),
                    Expr::add([expr("-y"), Expr::pow(expr("x"), -1).unwrap()])
                ],
                split,
                3,
                limits,
            ),
            Err(CenterManifoldError::Jet(JetError::Taylor {
                component: 1,
                ..
            }))
        ));
    }

    #[test]
    fn certifies_reduction_with_opaque_state_independent_coefficients() {
        let a = Expr::add([
            expr("b"),
            Expr::exact_constant(crate::ExactConstant::EulerNumber),
        ]);
        let flow = Expr::add([expr("-y+y^2"), Expr::mul([a, expr("x^2")])]);
        let result = center_manifold(
            &variables(["x", "y"]),
            &[expr("x^2"), flow],
            CenterSplit::Coordinates {
                center_dimension: 1,
            },
            4,
            CenterManifoldLimits::default(),
        )
        .unwrap();
        assert_eq!(result.reduced_field, [expr("x^2")]);
        assert_eq!(result.invariance_residual, [Expr::integer(0)]);
    }

    #[test]
    fn rejects_unsplit_noncenter_unknown_spectrum_and_singular_basis() {
        let split = CenterSplit::Coordinates {
            center_dimension: 1,
        };
        let limits = CenterManifoldLimits::default();
        let vars = variables(["x", "y"]);
        assert!(matches!(
            center_manifold(&vars, &[expr("y"), expr("-y")], split, 2, limits),
            Err(CenterManifoldError::UnsplitLinearPart {
                row: 0,
                column: 1,
                ..
            })
        ));
        assert!(matches!(
            center_manifold(&vars, &[expr("x"), expr("-y")], split, 2, limits),
            Err(CenterManifoldError::WrongSpectrum {
                block: "center",
                ..
            })
        ));
        assert!(matches!(
            center_manifold(&vars, &[expr("0"), expr("a*y")], split, 2, limits),
            Err(CenterManifoldError::UndecidableSpectrum {
                block: "hyperbolic",
                ..
            })
        ));
        let basis = SymbolicExprMatrix::from_rows(vec![
            vec![expr("1"), expr("1")],
            vec![expr("1"), expr("1")],
        ])
        .unwrap();
        assert!(matches!(
            center_manifold(
                &vars,
                &[expr("0"), expr("-y")],
                CenterSplit::Basis {
                    center_dimension: 1,
                    basis: &basis
                },
                2,
                limits
            ),
            Err(CenterManifoldError::UncertifiedBasis)
        ));
    }
}
