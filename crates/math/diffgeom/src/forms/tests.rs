use num_traits::Zero;
use symrs::{Expr, Symbol};

use super::{DifferentialForm, FormError, FrameSign, Orientation, OrthonormalFrame};
use crate::GeometryError;
use crate::metric::{Chart, MetricTensor};
use crate::scalar::{negate, normalize};

#[test]
fn scalar_pullback_and_nonsingular_blades_need_no_generic_pivot_guards() {
    use super::symplectic::ChartMap;

    let source = chart(["x", "y", "z"]);
    let target = chart(["u", "v"]);
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let z = Expr::symbol("z");
    let first = &x * &y + z;
    let map = ChartMap::new(source, target.clone(), vec![first.clone(), y]).unwrap();
    let scalar = DifferentialForm::new(target.clone(), 0, [(vec![], Expr::symbol("u"))]).unwrap();
    let pulled = map.pullback(&scalar).unwrap();
    assert_eq!(pulled.coefficient(&[]).unwrap(), first);
    let volume = map.pullback(&blade(&target, &[0, 1])).unwrap();
    assert_eq!(volume.coefficient(&[0, 1]).unwrap(), Expr::symbol("y"));
    assert_eq!(volume.coefficient(&[1, 2]).unwrap(), Expr::integer(-1));
    assert!(
        volume
            .coefficient(&[1, 2])
            .unwrap()
            .domain_conditions()
            .is_empty()
    );
}

#[test]
fn dense_pfaffian_preserves_block_congruence_and_nilpotent_corrections() {
    use super::gauge::{MatrixForm, pfaffian};

    // A = S diag(ω₁J, ..., ωₘJ) Sᵀ with S = I + 1 (1, 2, ..., n).
    // The rank-one determinant lemma gives the top coefficient det S.
    for n in [6, 8, 10] {
        let chart = MetricTensor::minkowski(n).unwrap().chart().clone();
        let s = |i, j| i64::from(i == j) + (j + 1) as i64;
        let mut rows = vec![vec![DifferentialForm::zero(chart.clone(), 2); n]; n];
        for (i, row) in rows.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                let terms = (0..n).step_by(2).map(|k| {
                    let coefficient = s(i, k) * s(j, k + 1) - s(i, k + 1) * s(j, k);
                    (vec![k, k + 1], Expr::integer(coefficient))
                });
                *entry = DifferentialForm::new(chart.clone(), 2, terms).unwrap();
            }
        }
        let top = pfaffian(&MatrixForm::new(rows).unwrap()).unwrap();
        let axes: Vec<_> = (0..n).collect();
        assert_eq!(top.terms().len(), 1);
        assert_value(
            top.coefficient(&axes).unwrap(),
            Expr::integer((1 + n * (n + 1) / 2) as i64),
        );
    }
}

#[test]
fn dense_pfaffian_eliminates_proportional_tails_without_matching_enumeration() {
    use super::gauge::{MatrixForm, pfaffian};

    // Aᵢⱼ = ωᵢ for i < j. Every skew Schur correction vanishes, but every
    // matching has a nonzero product of disjoint blades before cancellation.
    for n in [14, 22, 32] {
        let chart = MetricTensor::minkowski(2 * n).unwrap().chart().clone();
        let mut rows = vec![vec![DifferentialForm::zero(chart.clone(), 2); n]; n];
        for i in 0..n {
            let pair = [2 * i, 2 * i + 1];
            let omega = blade(&chart, &pair);
            let negative = blade(&chart, &[pair[1], pair[0]]);
            for j in i + 1..n {
                rows[i][j] = omega.clone();
                rows[j][i] = negative.clone();
            }
        }
        let matrix = MatrixForm::new(rows).unwrap();
        let top = pfaffian(&matrix).unwrap();
        let axes: Vec<_> = (0..n).step_by(2).flat_map(|i| [2 * i, 2 * i + 1]).collect();
        assert_eq!(top, blade(&chart, &axes));
    }
}

#[test]
fn sparse_middle_degree_wedge_star_and_pullback_preserve_oriented_volume() {
    use super::symplectic::ChartMap;

    for n in [32, 48, 72] {
        let metric = MetricTensor::minkowski(n).unwrap();
        let chart = metric.chart();
        let axes: Vec<_> = (0..n).step_by(2).collect();
        let alpha = blade(chart, &axes);
        let star = alpha.hodge_star(&metric, Orientation::ChartOrder).unwrap();
        assert_eq!(star.terms().len(), 1);
        let top = alpha.wedge(&star).unwrap();
        assert_eq!(
            top.coefficient(&(0..n).collect::<Vec<_>>()).unwrap(),
            Expr::integer(-1)
        );
        assert_eq!(
            star.hodge_star(&metric, Orientation::Reversed).unwrap(),
            alpha
        );
        let map = ChartMap::new(
            chart.clone(),
            chart.clone(),
            chart
                .coordinates()
                .iter()
                .rev()
                .cloned()
                .map(Expr::from)
                .collect(),
        )
        .unwrap();
        let reflected = map.pullback(&alpha).unwrap();
        assert_eq!(reflected.terms().len(), 1);
        assert_eq!(map.pullback(&reflected).unwrap(), alpha);
    }
}

#[test]
fn top_wedge_pairs_only_complementary_sparse_blades() {
    for half in [6, 9, 12] {
        let chart = MetricTensor::minkowski(2 * half).unwrap().chart().clone();
        let count = 1_usize << half;
        let terms = (0..count).map(|mask| {
            let axes: Vec<_> = (0..half).map(|i| 2 * i + ((mask >> i) & 1)).collect();
            (axes, Expr::integer(1))
        });
        let left = DifferentialForm::new(chart.clone(), half as isize, terms).unwrap();
        let duals = (0..count).map(|mask| {
            let axes: Vec<_> = (0..half).map(|i| 2 * i + 1 - ((mask >> i) & 1)).collect();
            let swaps = half * (half - 1) / 2 + mask.count_ones() as usize;
            (
                axes,
                Expr::integer(if swaps.is_multiple_of(2) { 1 } else { -1 }),
            )
        });
        let right = DifferentialForm::new(chart, half as isize, duals).unwrap();
        let product = left.wedge(&right).unwrap();
        let axes: Vec<_> = (0..2 * half).collect();
        assert_eq!(
            product.coefficient(&axes).unwrap(),
            Expr::integer(count as i64)
        );
        assert!(product.wedge(&left).unwrap().is_zero());
    }
}

#[test]
fn symplectic_and_bordered_contact_inverses_scale_without_wedge_powers() {
    use super::symplectic::{ContactForm, SymplecticForm};

    for order in [8, 14, 20] {
        let n = 2 * order;
        let chart = MetricTensor::minkowski(n).unwrap().chart().clone();
        let canonical = SymplecticForm::canonical(chart.clone()).unwrap();
        let omega = SymplecticForm::new(canonical.form().clone()).unwrap();
        let q = Expr::from(chart.coordinates()[order - 1].clone());
        let flow = omega.hamiltonian_vector_field(&q).unwrap();
        assert_eq!(
            omega.form().interior_product(&flow).unwrap(),
            blade(&chart, &[order - 1])
        );

        let chart = MetricTensor::minkowski(n + 1).unwrap().chart().clone();
        let terms =
            (0..order).map(|i| (vec![order + i], Expr::from(chart.coordinates()[i].clone())));
        let alpha =
            DifferentialForm::new(chart.clone(), 1, terms.chain([(vec![n], Expr::integer(1))]))
                .unwrap();
        let contact = ContactForm::new(alpha).unwrap();
        let reeb = contact.reeb_vector_field();
        assert_eq!(reeb[n], Expr::integer(1));
        assert!(reeb[..n].iter().all(|value| *value == Expr::integer(0)));
        assert!(
            contact
                .form()
                .exterior_derivative()
                .unwrap()
                .interior_product(reeb)
                .unwrap()
                .is_zero()
        );
    }
}

#[test]
fn high_dimensional_hodge_star_visits_only_fixed_degree_blades() {
    let dimension = usize::BITS as usize + 1;
    let metric = MetricTensor::minkowski(dimension).unwrap();
    let terms = (0..4097).map(|_| (vec![0], Expr::integer(1)));
    let dx = DifferentialForm::new(metric.chart().clone(), 1, terms).unwrap();
    let star = dx.hodge_star(&metric, Orientation::ChartOrder).unwrap();
    let complement: Vec<_> = (1..dimension).collect();
    assert_value(star.coefficient(&complement).unwrap(), Expr::integer(-4097));
    assert_eq!(star.terms().len(), 1);
}

#[test]
fn sparse_pfaffian_does_not_allocate_a_power_set() {
    use super::gauge::{MatrixForm, pfaffian};

    let rank = usize::BITS as usize + 2;
    let chart = MetricTensor::minkowski(rank).unwrap().chart().clone();
    let zero = DifferentialForm::zero(chart.clone(), 2);
    let mut rows = vec![vec![zero; rank]; rank];
    for i in (0..rank).step_by(2) {
        let pair = vec![i, i + 1];
        rows[i][i + 1] =
            DifferentialForm::new(chart.clone(), 2, [(pair.clone(), Expr::integer(1))]).unwrap();
        rows[i + 1][i] =
            DifferentialForm::new(chart.clone(), 2, [(pair, Expr::integer(-1))]).unwrap();
    }
    let top = pfaffian(&MatrixForm::new(rows).unwrap()).unwrap();
    let orientation: Vec<_> = (0..rank).collect();
    assert_value(top.coefficient(&orientation).unwrap(), Expr::integer(1));
}

#[test]
fn basis_order_collects_coefficients_and_retains_canceled_domain() {
    let chart = chart(["x", "y"]);
    let fraction = Expr::pow(Expr::symbol("x"), -1).unwrap();
    let form = DifferentialForm::new(
        chart.clone(),
        2,
        [
            (vec![1, 0], Expr::integer(2)),
            (vec![0, 1], Expr::integer(5)),
            (vec![0, 0], fraction.clone()),
        ],
    )
    .unwrap();
    let coefficient = form.coefficient(&[0, 1]).unwrap();
    assert_value(coefficient.clone(), Expr::integer(3));
    assert_eq!(
        coefficient.domain_conditions(),
        fraction.domain_conditions()
    );
    assert_value(form.coefficient(&[1, 0]).unwrap(), Expr::integer(-3));
    assert_value(form.coefficient(&[1, 1]).unwrap(), Expr::integer(0));

    let one_form = DifferentialForm::new(chart, 1, [(vec![0], fraction.clone())]).unwrap();
    let square = one_form.wedge(&one_form).unwrap();
    assert!(square.is_zero());
    assert_eq!(
        square.coefficient(&[0, 1]).unwrap().domain_conditions(),
        fraction.domain_conditions()
    );
}

#[test]
fn validates_shapes_basis_degrees_and_coordinate_charts() {
    let xy = chart(["x", "y"]);
    assert!(matches!(
        DifferentialForm::new(xy.clone(), 1, [(vec![2], Expr::integer(0))]),
        Err(FormError::Geometry(GeometryError::Index { .. }))
    ));
    assert!(matches!(
        DifferentialForm::new(xy.clone(), 1, [(vec![], Expr::integer(0))]),
        Err(FormError::BasisDegree { .. })
    ));
    let form = DifferentialForm::zero(xy.clone(), 1);
    assert!(matches!(
        form.interior_product(&[]),
        Err(FormError::Geometry(GeometryError::Shape { .. }))
    ));
    assert!(matches!(
        form.add(&DifferentialForm::zero(xy, 2)),
        Err(FormError::DegreeMismatch { .. })
    ));
    assert!(matches!(
        form.wedge(&DifferentialForm::zero(chart(["y", "x"]), 1)),
        Err(FormError::Geometry(GeometryError::ChartMismatch))
    ));
}

#[test]
fn exterior_derivative_squares_to_zero() {
    let chart = chart(["x", "y", "z"]);
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let form =
        DifferentialForm::new(chart, 1, [(vec![2], Expr::mul([x.clone(), y.clone()]))]).unwrap();
    let derivative = form.exterior_derivative().unwrap();
    assert_value(derivative.coefficient(&[0, 2]).unwrap(), y);
    assert_value(derivative.coefficient(&[1, 2]).unwrap(), x);
    let second = derivative.exterior_derivative().unwrap();
    assert_eq!(second.degree(), 3);
    assert!(second.is_zero());
}

#[test]
fn cartan_lie_derivative_matches_coordinate_formula_and_scalar_case() {
    let chart = chart(["x", "y", "z"]);
    let vector = [Expr::symbol("x"), Expr::symbol("y"), Expr::symbol("z")];
    let xy = Expr::mul(vector[..2].iter().cloned());
    let form = DifferentialForm::new(chart.clone(), 1, [(vec![2], xy.clone())]).unwrap();
    let contracted = form.interior_product(&vector).unwrap();
    assert_value(
        contracted.coefficient(&[]).unwrap(),
        Expr::mul(vector.iter().cloned()),
    );
    let lie = form.lie_derivative(&vector).unwrap();
    assert_value(
        lie.coefficient(&[2]).unwrap(),
        Expr::mul([Expr::integer(3), xy.clone()]),
    );
    assert_value(lie.coefficient(&[0]).unwrap(), Expr::integer(0));
    assert_value(lie.coefficient(&[1]).unwrap(), Expr::integer(0));

    let scalar = DifferentialForm::new(chart, 0, [(vec![], xy.clone())]).unwrap();
    let contraction = scalar.interior_product(&vector).unwrap();
    assert_eq!(contraction.degree(), -1);
    assert!(contraction.is_zero());
    assert_value(
        scalar
            .lie_derivative(&vector)
            .unwrap()
            .coefficient(&[])
            .unwrap(),
        Expr::mul([Expr::integer(2), xy]),
    );
}

#[test]
fn hodge_star_uses_off_diagonal_inverse_minors_and_oriented_complements() {
    let chart = chart(["x", "y", "z", "w"]);
    let metric = mixed_metric(chart.clone(), 1);
    let alpha = blade(&chart, &[0, 2]);
    let star = alpha.hodge_star(&metric, Orientation::ChartOrder).unwrap();
    assert_value(star.coefficient(&[0, 3]).unwrap(), Expr::integer(-1));
    assert_value(star.coefficient(&[1, 3]).unwrap(), Expr::integer(-1));
    assert_value(star.coefficient(&[2, 3]).unwrap(), Expr::integer(0));
    let reverse = alpha.hodge_star(&metric, Orientation::Reversed).unwrap();
    assert_value(reverse.coefficient(&[0, 3]).unwrap(), Expr::integer(1));
    assert_value(reverse.coefficient(&[1, 3]).unwrap(), Expr::integer(1));
}

#[test]
fn hodge_star_squared_has_degree_and_signature_sign() {
    let chart = chart(["x", "y", "z", "w"]);
    for q in 0..=1 {
        let metric = mixed_metric(chart.clone(), if q == 0 { 1 } else { -1 });
        for k in 0..=4 {
            let basis: Vec<_> = (0..k).collect();
            let alpha = blade(&chart, &basis);
            let star_star = alpha
                .hodge_star(&metric, Orientation::ChartOrder)
                .unwrap()
                .hodge_star(&metric, Orientation::ChartOrder)
                .unwrap();
            let expected = if (k * (4 - k) + q) % 2 == 0 { 1 } else { -1 };
            let signed_alpha = DifferentialForm::new(
                chart.clone(),
                k as isize,
                [(basis, Expr::integer(expected))],
            )
            .unwrap();
            assert_eq!(star_star, signed_alpha);
        }
    }
}

#[test]
fn codifferential_and_laplace_de_rham_have_metric_signs() {
    let chart = chart(["x", "y"]);
    let x = Expr::symbol("x");
    let f = Expr::add([
        Expr::pow(x.clone(), 2).unwrap(),
        Expr::mul([Expr::integer(3), Expr::pow(Expr::symbol("y"), 2).unwrap()]),
    ]);
    let scalar = DifferentialForm::new(chart.clone(), 0, [(vec![], f.clone())]).unwrap();
    let alpha = DifferentialForm::new(chart.clone(), 1, [(vec![0], f)]).unwrap();
    for (sign, expected) in [(1, -8), (-1, 4)] {
        let metric = integer_metric(chart.clone(), [[1, 0], [0, sign]]);
        assert_value(
            alpha
                .codifferential(&metric)
                .unwrap()
                .coefficient(&[])
                .unwrap(),
            Expr::mul([Expr::integer(-2), x.clone()]),
        );
        assert_value(
            scalar
                .laplace_de_rham(&metric)
                .unwrap()
                .coefficient(&[])
                .unwrap(),
            Expr::integer(expected),
        );
        assert_value(
            alpha
                .laplace_de_rham(&metric)
                .unwrap()
                .coefficient(&[0])
                .unwrap(),
            Expr::integer(expected),
        );
    }
}

#[test]
fn variable_volume_enters_hodge_star_and_scalar_laplacian() {
    let chart = chart(["x", "y"]);
    let x = Expr::symbol("x");
    let x_squared = Expr::pow(x, 2).unwrap();
    let metric = MetricTensor::with_signature(
        chart.clone(),
        vec![
            vec![Expr::integer(1), Expr::integer(0)],
            vec![Expr::integer(0), x_squared.clone()],
        ],
        crate::metric::Signature::new(2, 0),
    )
    .unwrap();
    let dx = blade(&chart, &[0]);
    let star_star = dx
        .hodge_star(&metric, Orientation::ChartOrder)
        .unwrap()
        .hodge_star(&metric, Orientation::ChartOrder)
        .unwrap();
    assert_value(star_star.coefficient(&[0]).unwrap(), Expr::integer(-1));
    let scalar = DifferentialForm::new(chart, 0, [(vec![], x_squared)]).unwrap();
    assert_value(
        scalar
            .laplace_de_rham(&metric)
            .unwrap()
            .coefficient(&[])
            .unwrap(),
        Expr::integer(-4),
    );
}

#[test]
fn unit_sphere_satisfies_both_cartan_structure_equations() {
    let metric = MetricTensor::sphere2(Expr::integer(1)).unwrap();
    let chart = metric.chart();
    let theta = Expr::symbol(chart.coordinates()[0].name());
    let cos = Expr::apply("cos", [theta.clone()]);
    let sin = Expr::apply("sin", [theta]);
    let frame = OrthonormalFrame::new(
        &metric,
        vec![
            (FrameSign::Positive, blade(chart, &[0])),
            (
                FrameSign::Positive,
                DifferentialForm::new(chart.clone(), 1, [(vec![1], sin.clone())]).unwrap(),
            ),
        ],
    )
    .unwrap();
    assert_value(
        frame
            .spin_connection(0, 1)
            .unwrap()
            .coefficient(&[1])
            .unwrap(),
        negate(cos),
    );
    for a in 0..2 {
        let mut torsion = frame.coframe(a).unwrap().exterior_derivative().unwrap();
        for b in 0..2 {
            let omega = frame.spin_connection(a, b).unwrap();
            assert!(
                omega
                    .add(frame.spin_connection(b, a).unwrap())
                    .unwrap()
                    .is_zero()
            );
            torsion = torsion
                .add(&omega.wedge(frame.coframe(b).unwrap()).unwrap())
                .unwrap();
        }
        assert!(torsion.is_zero());
    }
    let curvature = frame.curvature_form(0, 1).unwrap();
    assert_value(curvature.coefficient(&[0, 1]).unwrap(), sin);
    assert_value(frame.gaussian_curvature().unwrap(), Expr::integer(1));
}

#[test]
fn timelike_coframe_has_signed_metric_compatibility_and_curvature() {
    let chart = chart(["t", "x"]);
    let t = Expr::symbol("t");
    let factor = Expr::pow(t.clone(), 2).unwrap();
    let metric = MetricTensor::new(
        chart.clone(),
        vec![
            vec![Expr::integer(-1), Expr::integer(0)],
            vec![Expr::integer(0), Expr::pow(factor.clone(), 2).unwrap()],
        ],
    )
    .unwrap();
    let wrong = OrthonormalFrame::new(
        &metric,
        vec![
            (FrameSign::Positive, blade(&chart, &[0])),
            (FrameSign::Positive, blade(&chart, &[1])),
        ],
    );
    assert!(matches!(
        wrong,
        Err(FormError::CoframeMetricMismatch { row: 0, column: 0 })
    ));
    let frame = OrthonormalFrame::new(
        &metric,
        vec![
            (FrameSign::Negative, blade(&chart, &[0])),
            (
                FrameSign::Positive,
                DifferentialForm::new(chart, 1, [(vec![1], factor)]).unwrap(),
            ),
        ],
    )
    .unwrap();
    let omega = frame.spin_connection(0, 1).unwrap();
    assert_eq!(omega, frame.spin_connection(1, 0).unwrap());
    assert_value(
        omega.coefficient(&[1]).unwrap(),
        Expr::mul([Expr::integer(2), t.clone()]),
    );
    assert_value(
        frame.gaussian_curvature().unwrap(),
        Expr::mul([Expr::integer(2), Expr::pow(t, -2).unwrap()]),
    );
}

#[test]
fn flat_spherical_coframe_cancels_connection_products_in_curvature() {
    let chart = chart(["r", "theta", "phi"]);
    let r = Expr::symbol("r");
    let angular = Expr::mul([r.clone(), Expr::apply("sin", [Expr::symbol("theta")])]);
    let zero = Expr::integer(0);
    let metric = MetricTensor::new(
        chart.clone(),
        vec![
            vec![Expr::integer(1), zero.clone(), zero.clone()],
            vec![zero.clone(), Expr::pow(r.clone(), 2).unwrap(), zero.clone()],
            vec![zero.clone(), zero, Expr::pow(angular.clone(), 2).unwrap()],
        ],
    )
    .unwrap();
    let frame = OrthonormalFrame::new(
        &metric,
        vec![
            (FrameSign::Positive, blade(&chart, &[0])),
            (
                FrameSign::Positive,
                DifferentialForm::new(chart.clone(), 1, [(vec![1], r)]).unwrap(),
            ),
            (
                FrameSign::Positive,
                DifferentialForm::new(chart, 1, [(vec![2], angular)]).unwrap(),
            ),
        ],
    )
    .unwrap();
    assert!(
        !frame
            .spin_connection(0, 2)
            .unwrap()
            .exterior_derivative()
            .unwrap()
            .is_zero()
    );
    for a in 0..3 {
        for b in 0..3 {
            assert!(
                frame.curvature_form(a, b).unwrap().is_zero(),
                "curvature ({a}, {b})"
            );
        }
    }
}

fn chart<const N: usize>(names: [&str; N]) -> Chart {
    Chart::new(names.into_iter().map(Symbol::new).collect()).unwrap()
}

fn mixed_metric(chart: Chart, sign: i64) -> MetricTensor {
    integer_metric(
        chart,
        [[2, 1, 0, 0], [1, 1, 0, 0], [0, 0, sign, 0], [0, 0, 0, 1]],
    )
}

fn integer_metric<const N: usize>(chart: Chart, rows: [[i64; N]; N]) -> MetricTensor {
    MetricTensor::new(
        chart,
        rows.into_iter()
            .map(|row| row.into_iter().map(Expr::integer).collect())
            .collect(),
    )
    .unwrap()
}

fn blade(chart: &Chart, axes: &[usize]) -> DifferentialForm {
    DifferentialForm::new(
        chart.clone(),
        axes.len() as isize,
        [(axes.to_vec(), Expr::integer(1))],
    )
    .unwrap()
}

fn assert_value(actual: Expr, expected: Expr) {
    let difference = normalize(Expr::add([actual.clone(), negate(expected.clone())])).unwrap();
    assert!(
        difference.as_rational().is_some_and(Zero::is_zero),
        "expected {expected}, got {actual}; residual {difference}"
    );
}
