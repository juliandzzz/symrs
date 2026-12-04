use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::{Expr, RationalFunction, Symbol, SymbolicExprMatrix, differentiate};

use super::dynamics::{at, autonomous, independent_of, jacobian_at, relation, subtract};
use super::{CompartmentalModel, DynamicsError};

/// Sufficient conditions for a local backward transcritical branch at an admissible DFE.
#[derive(Clone, Debug)]
pub struct BackwardBifurcation {
    crossing: Expr,
    curvature: Expr,
    region: RealFormula,
}

impl BackwardBifurcation {
    /// The coefficient `wᵀ (dJ/dμ) v`, using the full derivative along the DFE family.
    pub fn crossing(&self) -> &Expr {
        &self.crossing
    }

    /// The coefficient `½ wᵀ D²f[v,v]` in the center equation.
    pub fn curvature(&self) -> &Expr {
        &self.curvature
    }

    /// Conditions for a simple zero eigenvalue at `R₀ = 1`, strict stability of all
    /// other modes, and an unstable positive endemic branch on the side `μ < μ₀`.
    /// This is a local certificate, not a proof of bistability or a global fold.
    pub fn region(&self) -> &RealFormula {
        &self.region
    }
}

impl CompartmentalModel {
    /// Certify a backward transcritical branch for a supplied persistent DFE family and
    /// candidate right/left zero eigenvectors, normalized by `left·right = 1`.
    /// The DFE path contains only the uninfected coordinates. The entrywise positive
    /// infected part of the right eigenvector orients the endemically feasible branch.
    /// For feasibility the uninfected DFE coordinates and any additional model
    /// constraints must be strictly positive at the critical point.
    ///
    /// # Errors
    /// Rejects inconsistent dimensions, coordinate dependencies, a nonpersistent DFE
    /// family, and unsupported exact field, matrix or control operations.
    pub fn backward_bifurcation(
        &self,
        uninfected_path: &[Expr],
        parameter: &Symbol,
        critical: &Expr,
        right: &[Expr],
        left: &[Expr],
    ) -> Result<BackwardBifurcation, DynamicsError> {
        let states = self.states();
        let n = states.len();
        let start = self.infected_start();
        if uninfected_path.len() != start || right.len() != n || left.len() != n {
            return Err(DynamicsError::Shape("backward bifurcation data"));
        }
        if states.contains(parameter) {
            return Err(DynamicsError::CoordinateDependency(parameter.clone()));
        }
        independent_of(states, uninfected_path)?;
        independent_of(states, right)?;
        independent_of(states, left)?;
        independent_of(states, std::slice::from_ref(critical))?;
        independent_of(
            std::slice::from_ref(parameter),
            std::slice::from_ref(critical),
        )?;
        let critical_value = |value: &Expr| {
            at(
                value,
                std::slice::from_ref(parameter),
                std::slice::from_ref(critical),
            )
        };
        let specialize = |values: &[Expr]| {
            values
                .iter()
                .map(critical_value)
                .collect::<Result<Vec<_>, _>>()
        };
        let mut path = uninfected_path.to_vec();
        path.resize(n, Expr::integer(0));
        for component in self.field() {
            let residual = at(component, states, &path)?;
            if !RationalFunction::from_expr_algebraic(&residual)?.is_zero() {
                return Err(DynamicsError::NonpersistentEquilibrium);
            }
        }
        let critical_model = self.specialize(parameter, critical)?;
        let critical_dfe = critical_model.disease_free(&specialize(uninfected_path)?)?;
        let right = specialize(right)?;
        let left = specialize(left)?;
        let point = critical_dfe.equilibrium().point();
        let directions = point[..start]
            .iter()
            .chain(&right[start..])
            .map(|value| relation(value, RelationOp::Gt))
            .collect::<Result<Vec<_>, _>>()?;
        let linear = critical_dfe.equilibrium().jacobian();
        let path_linear = jacobian_at(self.field(), states, states, &path)?;
        let crossing = critical_value(&differentiate(
            &contract(&path_linear, &left, &right),
            parameter,
        )?)?;
        let curvature =
            quadratic_coefficient(critical_model.field(), states, point, &left, &right)?;
        let region = RealFormula::and_all(
            [
                critical_dfe.admissibility().clone(),
                critical_model.constraint_region(point, RelationOp::Gt)?,
                simple_center_region(linear, &left, &right)?,
                relation(&crossing, RelationOp::Gt)?,
                relation(&curvature, RelationOp::Gt)?,
            ]
            .into_iter()
            .chain(directions),
        );
        Ok(BackwardBifurcation {
            crossing,
            curvature,
            region,
        })
    }
}

fn simple_center_region(
    linear: &SymbolicExprMatrix,
    left: &[Expr],
    right: &[Expr],
) -> Result<RealFormula, DynamicsError> {
    let n = linear.rows();
    let right_column =
        SymbolicExprMatrix::from_rows(right.iter().cloned().map(|value| vec![value]).collect())?;
    let left_row = SymbolicExprMatrix::from_rows(vec![left.to_vec()])?;
    let shift = SymbolicExprMatrix::from_triplets(
        n,
        n,
        right.iter().enumerate().flat_map(|(i, v)| {
            left.iter()
                .enumerate()
                .map(move |(j, w)| (i, j, Expr::mul([Expr::integer(-1), v.clone(), w.clone()])))
        }),
    )?;
    // On the normalized kernel constraints, the rank-one shift changes only 0 to -1.
    let rest = autonomous(&linear.add(&shift)?)?
        .routh()?
        .stability_region()?;
    let j_right = linear.mul(&right_column)?;
    let left_j = left_row.mul(linear)?;
    let normalization = relation(
        &subtract(dot(left, right), Expr::integer(1)),
        RelationOp::Eq,
    )?;
    let kernels = [j_right, left_j]
        .iter()
        .flat_map(|m| m.iter_stored())
        .map(|(_, _, v)| relation(v, RelationOp::Eq))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(RealFormula::and_all(
        [rest, normalization].into_iter().chain(kernels),
    ))
}

fn contract(matrix: &SymbolicExprMatrix, left: &[Expr], right: &[Expr]) -> Expr {
    Expr::add(
        matrix
            .iter_stored()
            .map(|(i, j, value)| Expr::mul([left[i].clone(), value.clone(), right[j].clone()])),
    )
    .with_conditions(matrix.domain_conditions().iter().cloned())
}

fn quadratic_coefficient(
    field: &[Expr],
    states: &[Symbol],
    point: &[Expr],
    left: &[Expr],
    right: &[Expr],
) -> Result<Expr, DynamicsError> {
    let hessian_direction = field
        .iter()
        .map(|component| {
            let first = directional_derivative(component, states, right)?;
            at(
                &directional_derivative(&first, states, right)?,
                states,
                point,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Expr::mul([
        Expr::rational(1, 2)?,
        dot(left, &hessian_direction),
    ]))
}

fn directional_derivative(
    expr: &Expr,
    states: &[Symbol],
    direction: &[Expr],
) -> Result<Expr, DynamicsError> {
    let gradient = states
        .iter()
        .map(|state| differentiate(expr, state))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(dot(&gradient, direction))
}

fn dot(left: &[Expr], right: &[Expr]) -> Expr {
    Expr::add(
        left.iter()
            .zip(right)
            .map(|(x, y)| Expr::mul([x.clone(), y.clone()])),
    )
}
