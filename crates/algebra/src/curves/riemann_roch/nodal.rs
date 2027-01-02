use num_rational::BigRational;
use num_traits::{One, Zero};

use super::coordinates::Coordinates;
use super::nullspace::{check_shape, solve};
use crate::Symbol;
use crate::curves::CurveError;
use crate::curves::closed_points::{ClosedPointLimits, closed_points};
use crate::rational::univariate::UniPolynomial;

#[derive(Clone, Debug)]
pub(super) struct Node {
    x: BigRational,
    y: BigRational,
    // Coefficients of dx², dx dy and dy² in the tangent cone.
    cone: [BigRational; 3],
}

impl Node {
    pub(super) fn x(&self) -> &BigRational {
        &self.x
    }
    pub(super) fn y(&self) -> &BigRational {
        &self.y
    }

    pub(super) fn tangents(&self, projection_slope: &BigRational) -> UniPolynomial {
        let [a, b, d] = &self.cone;
        UniPolynomial::from_coefficients([
            a.clone(),
            b - (a + a) * projection_slope,
            a * projection_slope.pow(2) - b * projection_slope + d,
        ])
    }
}

pub(super) fn certify_nodes(
    equation: &Coordinates,
    x: &Symbol,
    y: &Symbol,
    degree: usize,
    max_entries: usize,
    closed_point: ClosedPointLimits,
) -> Result<Vec<Node>, CurveError> {
    let dx = equation.derivative(0);
    let dy = equation.derivative(1);
    let points = closed_points(
        &[
            equation.to_polynomial(x, y),
            dx.to_polynomial(x, y),
            dy.to_polynomial(x, y),
        ],
        &[x.clone(), y.clone()],
        closed_point,
    )?;
    let dxx = dx.derivative(0);
    let dxy = dx.derivative(1);
    let dyy = dy.derivative(1);
    let mut nodes = Vec::new();
    let two = BigRational::one() + BigRational::one();
    for point in points {
        symrs_core::check_cancelled()?;
        if point.degree() != 1 {
            return Err(CurveError::Unsupported(
                "non-rational affine singular point",
            ));
        }
        let [x, y] = point
            .coordinates()
            .each_ref()
            .map(|coordinate| coordinate.coefficient(0));
        let xx = dxx.restrict(&x).evaluate(&y);
        let xy = dxy.restrict(&x).evaluate(&y);
        let yy = dyy.restrict(&x).evaluate(&y);
        if xy.pow(2) == &xx * &yy {
            return Err(CurveError::Unsupported(
                "affine singularity is not an ordinary node",
            ));
        }
        nodes.push(Node {
            x,
            y,
            cone: [xx / &two, xy, yy / &two],
        });
    }
    certify_connected_normalization(&nodes, degree, max_entries)?;
    Ok(nodes)
}

pub(super) fn projection_slope(
    equation: &Coordinates,
    degree: usize,
    nodes: &[Node],
) -> Result<BigRational, CurveError> {
    // A degree-d top form and n quadratic tangent cones exclude at most d+2n slopes.
    for c in 0..=degree + 2 * nodes.len() {
        symrs_core::check_cancelled()?;
        let slope = BigRational::from_integer(c.into());
        if nodes
            .iter()
            .all(|node| node.tangents(&slope).degree() == Some(2))
            && !equation
                .terms()
                .filter(|([i, j], _)| i + j == degree)
                .map(|([i, _], coefficient)| coefficient * (-&slope).pow(i as i32))
                .sum::<BigRational>()
                .is_zero()
        {
            return Ok(slope);
        }
    }
    Err(CurveError::Arithmetic("no admissible projection slope"))
}

fn certify_connected_normalization(
    nodes: &[Node],
    degree: usize,
    max_entries: usize,
) -> Result<(), CurveError> {
    if nodes.is_empty() {
        return Ok(());
    }
    let genus_bound = crate::curves::genus::arithmetic_genus(degree as u32)?;
    if nodes.len() > genus_bound {
        return Err(CurveError::InvalidInput(
            "plane curve is geometrically reducible",
        ));
    }
    check_shape(genus_bound, nodes.len(), max_entries)?;
    check_shape(genus_bound, genus_bound, max_entries)?;
    let adjoints = (0..=degree - 3).flat_map(|weight| (0..=weight).map(move |j| (weight - j, j)));
    let rows = nodes
        .iter()
        .map(|node| {
            adjoints
                .clone()
                .map(|(i, j)| node.x.pow(i as i32) * node.y.pow(j as i32))
                .collect()
        })
        .collect();
    // The adjoint space has dimension p_a - #nodes + #components - 1.
    if solve(genus_bound, rows, max_entries)?.len() != genus_bound - nodes.len() {
        return Err(CurveError::InvalidInput(
            "plane curve is geometrically reducible",
        ));
    }
    Ok(())
}
