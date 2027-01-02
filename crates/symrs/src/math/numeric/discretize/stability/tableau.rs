//! Exact Butcher coefficients, stability determinants and rooted-tree order conditions.

use crate::math::hopf::rooted_trees::RootedTree;
use num_rational::BigRational;
use symrs_algebra::linear::{
    FieldRing, charpoly, exact_field::FieldError, exact_ldl, normal_forms::DenseMatrix,
};
use symrs_algebra::rational::univariate::UniPolynomial;
use symrs_core::Expr;

use super::{
    StabilityError, StabilityFunction,
    certificate::q,
    quadratic::{Quadratic, QuadraticField},
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ButcherTableau {
    a: Vec<Vec<Quadratic>>,
    b: Vec<Quadratic>,
    c: Vec<Quadratic>,
}

impl ButcherTableau {
    pub fn new(
        a: Vec<Vec<BigRational>>,
        b: Vec<BigRational>,
        c: Vec<BigRational>,
    ) -> Result<Self, StabilityError> {
        if b.is_empty()
            || a.len() != b.len()
            || c.len() != b.len()
            || a.iter()
                .zip(&c)
                .any(|(row, c)| row.len() != b.len() || row.iter().sum::<BigRational>() != *c)
        {
            return Err(StabilityError::Parameters);
        }
        Ok(Self {
            a: a.into_iter()
                .map(|r| r.into_iter().map(Quadratic::from).collect())
                .collect(),
            b: b.into_iter().map(Quadratic::from).collect(),
            c: c.into_iter().map(Quadratic::from).collect(),
        })
    }

    pub fn euler() -> Self {
        rational(&[&[(0, 1)]], &[(1, 1)])
    }

    pub fn midpoint() -> Self {
        rational(&[&[(0, 1), (0, 1)], &[(1, 2), (0, 1)]], &[(0, 1), (1, 1)])
    }

    pub fn heun() -> Self {
        rational(&[&[(0, 1), (0, 1)], &[(1, 1), (0, 1)]], &[(1, 2), (1, 2)])
    }

    pub fn rk4() -> Self {
        let z = (0, 1);
        rational(
            &[
                &[z, z, z, z],
                &[(1, 2), z, z, z],
                &[z, (1, 2), z, z],
                &[z, z, (1, 1), z],
            ],
            &[(1, 6), (1, 3), (1, 3), (1, 6)],
        )
    }

    pub fn implicit_midpoint() -> Self {
        rational(&[&[(1, 2)]], &[(1, 1)])
    }

    /// The two-stage Radau IIA method, of order three.
    pub fn radau_iia() -> Self {
        rational(
            &[&[(5, 12), (-1, 12)], &[(3, 4), (1, 4)]],
            &[(3, 4), (1, 4)],
        )
    }

    pub fn gauss_legendre_two_stage() -> Self {
        let (quarter, half, sixth) = (ratio(1, 4), ratio(1, 2), ratio(1, 6));
        let diagonal = Quadratic::from(quarter.clone());
        let a = vec![
            vec![diagonal.clone(), Quadratic::new(quarter.clone(), -&sixth)],
            vec![Quadratic::new(quarter, sixth), diagonal],
        ];
        Self::with_derived_c(a, vec![Quadratic::from(half); 2])
    }

    pub fn a(&self) -> Vec<Vec<Expr>> {
        self.a
            .iter()
            .map(|r| r.iter().map(Quadratic::as_expr).collect())
            .collect()
    }
    pub fn b(&self) -> Vec<Expr> {
        self.b.iter().map(Quadratic::as_expr).collect()
    }
    pub fn c(&self) -> Vec<Expr> {
        self.c.iter().map(Quadratic::as_expr).collect()
    }

    /// Uses the matrix determinant lemma to form `P=det(I−z(A−1bᵀ))`,
    /// `Q=det(I−zA)` before exact cancellation.
    pub fn stability_function(&self) -> Result<StabilityFunction, StabilityError> {
        symrs_core::check_cancelled()?;
        let n = self.b.len();
        let numerator = det_identity_minus_z(n, |i, j| self.a[i][j].sub(&self.b[j]))?;
        let denominator = det_identity_minus_z(n, |i, j| self.a[i][j].clone())?;
        Ok(StabilityFunction::reduced(numerator, denominator))
    }

    /// Nonnegative b and `diag(b)A + Aᵀdiag(b) − bbᵀ` positive semidefinite.
    /// Algebraic stability implies B-stability under the usual RK hypotheses.
    pub fn is_algebraically_stable(&self) -> Result<bool, StabilityError> {
        symrs_core::check_cancelled()?;
        if self.b.iter().any(Quadratic::is_negative) {
            return Ok(false);
        }
        let n = self.b.len();
        let matrix = DenseMatrix::from_fn(n, n, |i, j| {
            self.b[i]
                .mul(&self.a[i][j])
                .add(&self.a[j][i].mul(&self.b[j]))
                .sub(&self.b[i].mul(&self.b[j]))
        })
        .map_err(|_| StabilityError::Parameters)?;
        exact_ldl::is_positive_semidefinite(&QuadraticField, &matrix).map_err(tableau_error)
    }

    pub fn elementary_weight(&self, tree: &RootedTree) -> Expr {
        self.weight(tree).as_expr()
    }

    pub fn verifies_order(&self, order: usize) -> bool {
        RootedTree::through_order(order).iter().all(|tree| {
            self.weight(tree) == Quadratic::from(BigRational::new(1.into(), tree.density()))
        })
    }

    fn with_derived_c(a: Vec<Vec<Quadratic>>, b: Vec<Quadratic>) -> Self {
        let c = a
            .iter()
            .map(|r| r.iter().fold(Quadratic::default(), |sum, c| sum.add(c)))
            .collect();
        Self { a, b, c }
    }

    fn weight(&self, tree: &RootedTree) -> Quadratic {
        dot(&self.b, &self.stage_weights(tree))
    }

    fn stage_weights(&self, tree: &RootedTree) -> Vec<Quadratic> {
        let mut weights = vec![Quadratic::from(q(1)); self.b.len()];
        for branch in tree.children() {
            let branch = self.stage_weights(branch);
            for (stage, row) in weights.iter_mut().zip(&self.a) {
                *stage = stage.mul(&dot(row, &branch));
            }
        }
        weights
    }
}

fn rational(rows: &[&[(i64, i64)]], b: &[(i64, i64)]) -> ButcherTableau {
    let convert = |row: &[(i64, i64)]| {
        row.iter()
            .map(|&(a, b)| Quadratic::from(ratio(a, b)))
            .collect()
    };
    ButcherTableau::with_derived_c(rows.iter().map(|r| convert(r)).collect(), convert(b))
}

fn det_identity_minus_z(
    n: usize,
    entry: impl FnMut(usize, usize) -> Quadratic,
) -> Result<UniPolynomial, StabilityError> {
    let matrix = DenseMatrix::from_fn(n, n, entry).map_err(|_| StabilityError::Parameters)?;
    // Descending coefficients of det(λI−A) are ascending coefficients of det(I−zA).
    let coefficients =
        charpoly::characteristic_polynomial_with(&FieldRing(&QuadraticField), &matrix)
            .map_err(tableau_error)?
            .ok_or(StabilityError::Parameters)?;
    Ok(UniPolynomial::from_coefficients(
        coefficients.into_iter().map(Quadratic::into_rational),
    ))
}

fn tableau_error(error: FieldError<std::convert::Infallible>) -> StabilityError {
    match error {
        FieldError::Cancelled(e) => StabilityError::Cancelled(e),
        FieldError::Arithmetic(never) => match never {},
        FieldError::NonUnit | FieldError::Shape(_) => StabilityError::Parameters,
    }
}

fn dot(left: &[Quadratic], right: &[Quadratic]) -> Quadratic {
    left.iter()
        .zip(right)
        .fold(Quadratic::default(), |sum, (a, b)| sum.add(&a.mul(b)))
}

fn ratio(n: i64, d: i64) -> BigRational {
    BigRational::new(n.into(), d.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stability_keeps_generation_order_on_hopf_trees() {
        assert!(RootedTree::through_order(0).is_empty());
        let densities: Vec<_> = RootedTree::through_order(4)
            .iter()
            .map(RootedTree::density)
            .collect();
        assert_eq!(
            densities,
            [1, 2, 3, 6, 4, 8, 12, 24].map(num_bigint::BigInt::from)
        );
    }

    #[test]
    fn classical_methods_and_collocation_pass_exact_tree_conditions() {
        assert_eq!(RootedTree::through_order(4).len(), 8);
        assert_eq!(RootedTree::through_order(5).len(), 17);
        for (method, order) in [
            (ButcherTableau::euler(), 1),
            (ButcherTableau::midpoint(), 2),
            (ButcherTableau::heun(), 2),
            (ButcherTableau::rk4(), 4),
            (ButcherTableau::implicit_midpoint(), 2),
            (ButcherTableau::radau_iia(), 3),
            (ButcherTableau::gauss_legendre_two_stage(), 4),
        ] {
            assert!(method.verifies_order(order));
            assert!(!method.verifies_order(order + 1));
        }
    }

    #[test]
    fn cancelled_stability_checks_do_not_report_instability() {
        let token = crate::CancellationToken::new();
        token.cancel();
        let method = ButcherTableau::gauss_legendre_two_stage();
        crate::with_cancellation(&token, || {
            assert!(matches!(
                method.stability_function(),
                Err(StabilityError::Cancelled(_))
            ));
            assert!(matches!(
                method.is_algebraically_stable(),
                Err(StabilityError::Cancelled(_))
            ));
        });
    }

    #[test]
    fn rational_pade_polynomials_and_a_l_algebraic_stability() {
        let radau = ButcherTableau::radau_iia();
        let r = radau.stability_function().unwrap();
        assert_eq!(r.numerator().coefficients(), &[q(1), ratio(1, 3)]);
        assert_eq!(
            r.denominator().coefficients(),
            &[q(1), ratio(-2, 3), ratio(1, 6)]
        );
        assert_eq!(r.e_polynomial(), UniPolynomial::monomial(2, ratio(1, 36)));
        assert!(
            r.is_a_stable().unwrap()
                && r.is_l_stable().unwrap()
                && radau.is_algebraically_stable().unwrap()
        );
        for method in [
            ButcherTableau::implicit_midpoint(),
            ButcherTableau::gauss_legendre_two_stage(),
        ] {
            let r = method.stability_function().unwrap();
            assert!(r.e_polynomial().is_zero());
            assert!(
                r.is_a_stable().unwrap()
                    && !r.is_l_stable().unwrap()
                    && method.is_algebraically_stable().unwrap()
            );
        }
        assert!(
            !ButcherTableau::rk4()
                .stability_function()
                .unwrap()
                .is_a_stable()
                .unwrap()
        );
        assert!(!ButcherTableau::rk4().is_algebraically_stable().unwrap());
        let wrong_pole =
            ButcherTableau::new(vec![vec![ratio(-1, 2)]], vec![q(-1)], vec![ratio(-1, 2)]).unwrap();
        assert!(
            wrong_pole
                .stability_function()
                .unwrap()
                .e_polynomial()
                .is_zero()
        );
        assert!(
            !wrong_pole
                .stability_function()
                .unwrap()
                .is_a_stable()
                .unwrap()
        );
    }
}
