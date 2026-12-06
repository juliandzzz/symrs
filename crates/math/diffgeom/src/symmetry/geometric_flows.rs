//! Exact equations for fields along curves and for matrix Lie-group forms.

use symrs::{Expr, Symbol};

use super::ParametricCurve;
use crate::forms::gauge::{GaugeError, GaugeTransform, MatrixForm};
use crate::scalar::{normalize, partial};
use crate::tensor::check_vector_values;
use crate::{Connection, Curvature, GeometryError};

/// The choice of left or right translation to the group identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaurerCartanSide {
    /// The left-invariant form `g⁻¹ dg`.
    Left,
    /// The right-invariant form `(dg) g⁻¹`.
    Right,
}

/// Returns the exact residuals `DₜV = ∂ₜV + Γ(x(t))(ẋ,V)` for parallel transport.
///
/// Supply curve coordinates `x(t)` and contravariant field components `V(t)` in
/// the connection chart’s order. Each residual is set equal to zero; the curve
/// need not be geodesic or affinely parameterized. Metric restrictions are pulled
/// back to the curve; the function does not establish that the domain is nonempty.
///
/// # Errors
/// Returns an error for wrong input lengths, failed differentiation or
/// substitution, or exhausted exact-work bounds.
pub fn parallel_transport_equations(
    connection: &Connection,
    parameter: &Symbol,
    coordinates: &[Expr],
    field: &[Expr],
) -> Result<Vec<Expr>, GeometryError> {
    let curve = parameterize(connection, parameter, coordinates, field)?;
    let transport = curve.transport_coefficients(connection)?;
    curve.covariant_derivative(&transport, field)
}

/// Returns the exact Jacobi residuals `Dₜ²J + R(J,ẋ)ẋ`.
///
/// In chart order supply the coordinates of an affinely parameterized geodesic
/// and the contravariant components of a field along it. Each residual is set
/// equal to zero. This constructs the equations, without solving them or
/// checking that the supplied curve is a geodesic. Curvature is computed from
/// the same connection used for `Dₜ`, in the convention of [`Curvature::riemann`].
/// For an unknown component `j(t)`, pass `Derivative(0, j, t)`.
///
/// # Errors
/// Returns an error for wrong input lengths, failed differentiation or
/// substitution, or exhausted exact-work bounds.
pub fn jacobi_equations(
    connection: &Connection,
    parameter: &Symbol,
    coordinates: &[Expr],
    field: &[Expr],
) -> Result<Vec<Expr>, GeometryError> {
    let curve = parameterize(connection, parameter, coordinates, field)?;
    let transport = curve.transport_coefficients(connection)?;
    let first = curve.covariant_derivative(&transport, field)?;
    let second = curve.covariant_derivative(&transport, &first)?;
    let curvature = Curvature::from_connection(connection)?;
    second
        .into_iter()
        .enumerate()
        .map(|(rho, ddot)| curve.jacobi_component(&curvature, field, rho, ddot))
        .collect()
}

/// Pulls back the selected Maurer–Cartan one-form through an invertible matrix map.
///
/// `group` contains `g` and its checked inverse over the chart on which `g` is
/// defined. The result uses ordinary ordered matrix multiplication with wedge
/// products of entries.
///
/// # Errors
/// Propagates exact differentiation and matrix-form arithmetic errors.
pub fn maurer_cartan_form(
    group: &GaugeTransform,
    side: MaurerCartanSide,
) -> Result<MatrixForm, GaugeError> {
    let dg = group.matrix().exterior_derivative()?;
    match side {
        MaurerCartanSide::Left => group.inverse().wedge(&dg),
        MaurerCartanSide::Right => dg.wedge(group.inverse()),
    }
}

/// Returns the matrix-valued two-form `dθ + θ∧θ` (left) or `dθ − θ∧θ` (right).
///
/// The structure equation sets this residual to zero on the domain of `g` and
/// its inverse. Matrix wedge multiplication already gives the Lie bracket in
/// the two-form coefficients, so no additional `1/2` factor is needed.
///
/// # Errors
/// Propagates exact differentiation and matrix-form arithmetic errors.
pub fn maurer_cartan_residual(
    group: &GaugeTransform,
    side: MaurerCartanSide,
) -> Result<MatrixForm, GaugeError> {
    let theta = maurer_cartan_form(group, side)?;
    let d_theta = theta.exterior_derivative()?;
    let square = theta.wedge(&theta)?;
    match side {
        MaurerCartanSide::Left => d_theta.add(&square),
        MaurerCartanSide::Right => d_theta.subtract(&square),
    }
}

fn parameterize<'a>(
    connection: &Connection,
    parameter: &'a Symbol,
    coordinates: &[Expr],
    field: &[Expr],
) -> Result<ParametricCurve<'a>, GeometryError> {
    let position = connection.chart_substitution(coordinates)?;
    check_vector_values(coordinates.len(), field)?;
    ParametricCurve::new(
        position,
        connection.domain_conditions(),
        parameter,
        coordinates,
    )
}

impl ParametricCurve<'_> {
    fn transport_coefficients(
        &self,
        connection: &Connection,
    ) -> Result<Vec<Vec<Expr>>, GeometryError> {
        connection.transport_coefficients(&self.velocity, |gamma| self.pull_back(gamma))
    }

    fn covariant_derivative(
        &self,
        transport: &[Vec<Expr>],
        field: &[Expr],
    ) -> Result<Vec<Expr>, GeometryError> {
        transport
            .iter()
            .zip(field)
            .map(|(row, component)| {
                let d = partial(component, self.affine_param)?;
                let linear = row
                    .iter()
                    .zip(field)
                    .map(|(a, x)| Expr::mul([a.clone(), x.clone()]));
                let residual = Expr::add(std::iter::once(d).chain(linear));
                normalize(self.restrict(residual))
            })
            .collect()
    }

    fn jacobi_component(
        &self,
        curvature: &Curvature,
        field: &[Expr],
        rho: usize,
        ddot: Expr,
    ) -> Result<Expr, GeometryError> {
        curvature.jacobi_component(&self.velocity, field, rho, ddot, |r| self.pull_back(r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{negate, scale};
    use crate::{Chart, MetricTensor, Signature};
    use symrs::{DomainCondition, cos};

    #[test]
    fn radial_polar_fields_use_the_pulled_back_connection_twice() {
        let r = Expr::symbol("r");
        let connection = diagonal_surface(Expr::integer(1), square(&r))
            .connection()
            .unwrap();
        let t = Expr::symbol("t");
        let parameter = Symbol::new("t");
        let coordinates = [t.clone(), Expr::integer(0)];
        let inverse_t = t.pow_i64(-1).unwrap();
        let transported = parallel_transport_equations(
            &connection,
            &parameter,
            &coordinates,
            &[Expr::integer(0), inverse_t.clone()],
        )
        .unwrap();
        assert!(transported.iter().all(Expr::is_zero));
        assert!(
            transported[1]
                .domain_conditions()
                .contains(&DomainCondition::NonZero(t.clone()))
        );

        let residual = jacobi_equations(
            &connection,
            &parameter,
            &coordinates,
            &[Expr::integer(0), t],
        )
        .unwrap();
        assert!(residual[0].is_zero());
        assert_expr(&residual[1], scale(inverse_t, 2, 1));
    }

    #[test]
    fn sphere_equator_jacobi_equation_has_positive_normal_curvature() {
        let angular_metric = Expr::integer(1) - square(&Expr::symbol("r"));
        let connection = diagonal_surface(angular_metric.pow_i64(-1).unwrap(), angular_metric)
            .connection()
            .unwrap();
        let t = Expr::symbol("t");
        let parameter = Symbol::new("t");
        let coordinates = [Expr::integer(0), scale(t.clone(), 2, 1)];
        let jet = |order| {
            Expr::apply(
                "Derivative",
                [Expr::integer(order), Expr::symbol("j"), t.clone()],
            )
        };
        let residual = jacobi_equations(
            &connection,
            &parameter,
            &coordinates,
            &[jet(0), Expr::integer(0)],
        )
        .unwrap();
        assert_expr(&residual[0], Expr::add([jet(2), scale(jet(0), 4, 1)]));
        assert!(residual[1].is_zero());

        let solution = [cos(scale(t, 2, 1)), Expr::integer(0)];
        let zero = jacobi_equations(&connection, &parameter, &coordinates, &solution).unwrap();
        assert!(zero.iter().all(Expr::is_zero));
    }

    #[test]
    fn flow_equations_reject_wrong_curve_and_field_lengths() {
        let connection = MetricTensor::minkowski(2).unwrap().connection().unwrap();
        let parameter = Symbol::new("t");
        let valid = [Expr::integer(1), Expr::integer(2)];
        for equations in [parallel_transport_equations, jacobi_equations] {
            for (coordinates, field) in [(&valid[..], &valid[..1]), (&valid[..1], &valid[..])] {
                assert!(matches!(
                    equations(&connection, &parameter, coordinates, field),
                    Err(GeometryError::Shape {
                        expected: 2,
                        actual: 1
                    }),
                ));
            }
        }
    }

    #[test]
    fn so3_cayley_chart_satisfies_both_structure_equations() {
        let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
        let d = Expr::pow(
            Expr::add([Expr::integer(1), square(&x), square(&y), square(&z)]),
            -1,
        )
        .unwrap();
        let twice_inverse = scale(d, 2, 1);
        let diagonal = |u, v| {
            Expr::integer(1) - Expr::mul([twice_inverse.clone(), Expr::add([square(u), square(v)])])
        };
        let off_diagonal = |u: &Expr, v: &Expr, skew| {
            Expr::mul([
                twice_inverse.clone(),
                Expr::add([Expr::mul([u.clone(), v.clone()]), skew]),
            ])
        };
        let rows = vec![
            vec![
                diagonal(&y, &z),
                off_diagonal(&x, &y, negate(z.clone())),
                off_diagonal(&x, &z, y.clone()),
            ],
            vec![
                off_diagonal(&x, &y, z.clone()),
                diagonal(&x, &z),
                off_diagonal(&y, &z, negate(x.clone())),
            ],
            vec![
                off_diagonal(&x, &z, negate(y.clone())),
                off_diagonal(&y, &z, x.clone()),
                diagonal(&x, &y),
            ],
        ];
        let group = orthogonal_group(chart(["x", "y", "z"]), rows);
        assert_structure_equations(&group);
    }

    #[test]
    fn su2_unit_quaternion_chart_satisfies_both_structure_equations() {
        let [a, b, c] = ["a", "b", "c"].map(Expr::symbol);
        let norm = Expr::add([square(&a), square(&b), square(&c)]);
        let d = Expr::pow(Expr::add([Expr::integer(1), norm.clone()]), -1).unwrap();
        let w = Expr::mul([Expr::integer(1) - norm, d.clone()]);
        let [x, y, z] = [a, b, c].map(|u| scale(Expr::mul([u, d.clone()]), 2, 1));
        // Left multiplication on real quaternions is a faithful SU(2) matrix representation.
        let rows = vec![
            vec![
                w.clone(),
                negate(x.clone()),
                negate(y.clone()),
                negate(z.clone()),
            ],
            vec![x.clone(), w.clone(), negate(z.clone()), y.clone()],
            vec![y.clone(), z.clone(), w.clone(), negate(x.clone())],
            vec![z, negate(y), x, w],
        ];
        let group = orthogonal_group(chart(["a", "b", "c"]), rows);
        assert_structure_equations(&group);
    }

    #[test]
    fn sl2_real_big_cell_satisfies_both_structure_equations() {
        let [a, b, c] = ["a", "b", "c"].map(Expr::symbol);
        let d = Expr::add([Expr::integer(1), Expr::mul([b.clone(), c.clone()])])
            .div(&a)
            .unwrap();
        let rows = vec![vec![a.clone(), b.clone()], vec![c.clone(), d.clone()]];
        let inverse = vec![vec![d, negate(b)], vec![negate(c), a]];
        let chart = chart(["a", "b", "c"]);
        let group = GaugeTransform::with_inverse(
            MatrixForm::from_functions(chart.clone(), rows).unwrap(),
            MatrixForm::from_functions(chart, inverse).unwrap(),
        )
        .unwrap();
        assert_structure_equations(&group);
    }

    #[test]
    fn heisenberg_distinguishes_the_two_signs_and_matrix_orders() {
        let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
        let g = MatrixForm::from_functions(
            chart(["x", "y", "z"]),
            vec![
                vec![Expr::integer(1), x.clone(), z],
                vec![Expr::integer(0), Expr::integer(1), y.clone()],
                vec![Expr::integer(0), Expr::integer(0), Expr::integer(1)],
            ],
        )
        .unwrap();
        let group = GaugeTransform::new(g).unwrap();
        let left = maurer_cartan_form(&group, MaurerCartanSide::Left).unwrap();
        let right = maurer_cartan_form(&group, MaurerCartanSide::Right).unwrap();
        assert_expr(
            &left.entry(0, 2).unwrap().coefficient(&[1]).unwrap(),
            negate(x),
        );
        assert_expr(
            &right.entry(0, 2).unwrap().coefficient(&[0]).unwrap(),
            negate(y),
        );
        for (theta, sign) in [(left, -1), (right, 1)] {
            assert_eq!(theta.degree(), 1);
            let d_theta = theta.exterior_derivative().unwrap();
            assert_expr(
                &d_theta.entry(0, 2).unwrap().coefficient(&[0, 1]).unwrap(),
                Expr::integer(sign),
            );
            assert_expr(
                &theta
                    .wedge(&theta)
                    .unwrap()
                    .entry(0, 2)
                    .unwrap()
                    .coefficient(&[0, 1])
                    .unwrap(),
                Expr::integer(1),
            );
        }
        assert_structure_equations(&group);
    }

    fn diagonal_surface(radial_metric: Expr, angular_metric: Expr) -> MetricTensor {
        MetricTensor::with_signature(
            Chart::new(vec![Symbol::new("r"), Symbol::new("phi")]).unwrap(),
            vec![
                vec![radial_metric, Expr::integer(0)],
                vec![Expr::integer(0), angular_metric],
            ],
            Signature::new(2, 0),
        )
        .unwrap()
    }

    fn assert_structure_equations(group: &GaugeTransform) {
        for side in [MaurerCartanSide::Left, MaurerCartanSide::Right] {
            let residual = maurer_cartan_residual(group, side).unwrap();
            assert_eq!(residual.degree(), 2);
            assert!(residual.is_zero(), "{side:?}: {residual:?}");
        }
    }

    fn orthogonal_group(chart: Chart, rows: Vec<Vec<Expr>>) -> GaugeTransform {
        let transpose = (0..rows.len())
            .map(|column| rows.iter().map(|row| row[column].clone()).collect())
            .collect();
        GaugeTransform::with_inverse(
            MatrixForm::from_functions(chart.clone(), rows).unwrap(),
            MatrixForm::from_functions(chart, transpose).unwrap(),
        )
        .unwrap()
    }

    fn assert_expr(actual: &Expr, expected: Expr) {
        let difference = normalize(actual - &expected).unwrap();
        assert!(
            difference.is_zero(),
            "actual: {actual}; expected: {expected}"
        );
    }

    fn square(expr: &Expr) -> Expr {
        expr.pow_i64(2).unwrap()
    }

    fn chart(names: [&str; 3]) -> Chart {
        Chart::new(names.map(Symbol::new).to_vec()).unwrap()
    }
}
