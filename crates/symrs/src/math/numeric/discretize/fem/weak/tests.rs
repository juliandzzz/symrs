//! Independent polynomial moments and physical-coordinate patch tests.

use super::*;
use Field::{Partial, Value};
use Lagrange::{P1, P2};

#[test]
fn cubature_reproduces_every_monomial_through_design_degree() {
    let factorial = |k: usize| (1..=k).product::<usize>();
    for (order, degree) in [(P1, 3), (P2, 5)] {
        for d in 1..=3 {
            let rule = order.quadrature(d).unwrap();
            for p in &rule {
                assert_eq!(
                    p.barycentric.iter().sum::<BigRational>(),
                    BigRational::one()
                );
                assert!(p.barycentric.iter().all(Signed::is_positive));
            }
            for x in 0..=degree {
                for y in 0..=if d >= 2 { degree - x } else { 0 } {
                    for z in 0..=if d >= 3 { degree - x - y } else { 0 } {
                        let integral: BigRational = rule
                            .iter()
                            .map(|p| {
                                let mut value = p.weight.clone();
                                for (lambda, n) in p.barycentric[1..].iter().zip([x, y, z]) {
                                    for _ in 0..n {
                                        value *= lambda;
                                    }
                                }
                                value
                            })
                            .sum();
                        let exact = BigRational::new(
                            (factorial(x) * factorial(y) * factorial(z)).into(),
                            factorial(d + x + y + z).into(),
                        );
                        assert_eq!(integral, exact, "{order:?}, d={d}, x^{x} y^{y} z^{z}");
                    }
                }
            }
        }
    }
}

#[test]
fn tetrahedron_quadratic_mass_load_and_energy_are_exact() {
    let xyz = ["x", "y", "z"].map(Symbol::new);
    let vertices =
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]].map(|v| v.map(Expr::integer).to_vec());
    let rho = Expr::symbol("rho");
    let mut form = WeakForm {
        components: 1,
        bilinear: vec![(Value(0), Value(0), rho.clone())],
        linear: vec![(Value(0), rho.clone())],
    };
    let tensor = form.element(P2, &xyz, &vertices).unwrap();
    assert_eq!(tensor.load[0].1, Expr::rational(-1, 120).unwrap() * &rho);
    assert_eq!(tensor.load[4].1, Expr::rational(1, 30).unwrap() * &rho);
    assert_eq!(entry(&tensor, 0, 0), Expr::rational(1, 420).unwrap() * &rho);
    assert_eq!(entry(&tensor, 4, 4), Expr::rational(4, 315).unwrap() * &rho);
    assert_eq!(
        tensor.jacobian.iter().map(|(_, _, e)| e).sum::<Expr>(),
        Expr::rational(1, 6).unwrap() * rho
    );
    for (i, j, a) in &tensor.jacobian {
        assert_eq!(a, &entry(&tensor, *j, *i));
    }
    form.bilinear = (0..3)
        .map(|k| (Partial(0, k), Partial(0, k), Expr::integer(1)))
        .collect();
    let tensor = form.element(P2, &xyz, &vertices).unwrap();
    assert_eq!(entry(&tensor, 1, 1), Expr::rational(1, 10).unwrap());
    for i in 0..10 {
        assert_eq!(
            (0..10).map(|j| entry(&tensor, i, j)).sum::<Expr>(),
            Expr::integer(0)
        );
    }
}

fn entry(tensor: &ElementTensor, row: usize, col: usize) -> Expr {
    tensor
        .jacobian
        .iter()
        .find(|(i, j, _)| (*i, *j) == (row, col))
        .map_or_else(|| Expr::integer(0), |(_, _, a)| a.clone())
}

#[test]
fn reversed_sheared_tetrahedron_uses_inverse_transpose_and_physical_load() {
    let xyz = ["x", "y", "z"].map(Symbol::new);
    let vertices =
        [[1, 0, 0], [2, 1, 0], [1, 2, 0], [1, 0, -3]].map(|v| v.map(Expr::integer).to_vec());
    let form = WeakForm {
        components: 1,
        bilinear: (0..3)
            .map(|k| (Partial(0, k), Partial(0, k), Expr::integer(1)))
            .collect(),
        linear: vec![(Value(0), Expr::symbol("x"))],
    };
    let tensor = form.element(P1, &xyz, &vertices).unwrap();
    assert_eq!(tensor.measure, Expr::integer(6));
    assert_eq!(entry(&tensor, 1, 2), Expr::rational(-1, 2).unwrap());
    assert_eq!(entry(&tensor, 2, 2), Expr::rational(1, 2).unwrap());
    assert_eq!(entry(&tensor, 3, 3), Expr::rational(1, 9).unwrap());
    assert_eq!(tensor.load[1].1, Expr::rational(7, 20).unwrap());
    assert_eq!(
        tensor.load.iter().map(|(_, a)| a).sum::<Expr>(),
        Expr::rational(5, 4).unwrap()
    );
}

#[test]
fn symbolic_mass_keeps_geometry_guards_even_without_gradient_terms() {
    let x = [Symbol::new("x")];
    let h = Expr::symbol("length");
    let guard = DomainCondition::NonZero(h.clone());
    let form = WeakForm {
        components: 1,
        bilinear: vec![(Value(0), Value(0), Expr::integer(1))],
        linear: vec![],
    };
    for endpoint in [h.clone(), h.div(&h).unwrap()] {
        let tensor = form
            .element(P1, &x, &[vec![Expr::integer(0)], vec![endpoint]])
            .unwrap();
        assert!(tensor.measure.domain_conditions().contains(&guard));
        assert!(
            tensor
                .jacobian
                .iter()
                .all(|(_, _, m)| m.domain_conditions().contains(&guard))
        );
    }
}

#[test]
fn rejects_bad_fields_and_singular_cells_before_compilation() {
    let x = [Symbol::new("x")];
    let mut form = WeakForm {
        components: 1,
        bilinear: vec![],
        linear: vec![(Partial(0, usize::MAX), Expr::integer(1))],
    };
    assert_eq!(
        form.element(P1, &x, &[vec![Expr::integer(0)], vec![Expr::integer(1)]])
            .unwrap_err(),
        FemError::InvalidField
    );
    form.linear.clear();
    assert_eq!(
        form.element(P1, &x, &[vec![Expr::integer(1)], vec![Expr::integer(1)]])
            .unwrap_err(),
        FemError::SingularMap
    );
    form.components = usize::MAX;
    assert_eq!(
        form.element(P1, &x, &[]).unwrap_err(),
        FemError::InvalidComponents
    );
}
