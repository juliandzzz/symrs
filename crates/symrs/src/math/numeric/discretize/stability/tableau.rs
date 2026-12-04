//! Exact Butcher coefficients, stability determinants and rooted-tree order conditions.

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::rational::univariate::UniPolynomial;
use symrs_core::Expr;

use super::{StabilityError, StabilityFunction, certificate::q, quadratic::Quadratic};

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
    pub fn stability_function(&self) -> StabilityFunction {
        let shifted = self
            .a
            .iter()
            .map(|r| r.iter().zip(&self.b).map(|(a, b)| a.sub(b)).collect())
            .collect::<Vec<_>>();
        StabilityFunction::reduced(
            characteristic_coefficients(&shifted),
            characteristic_coefficients(&self.a),
        )
    }

    /// Nonnegative b and `diag(b)A + Aᵀdiag(b) − bbᵀ` positive semidefinite.
    /// Algebraic stability implies B-stability under the usual RK hypotheses.
    pub fn is_algebraically_stable(&self) -> bool {
        if self.b.iter().any(Quadratic::is_negative) {
            return false;
        }
        let n = self.b.len();
        let mut matrix = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        self.b[i]
                            .mul(&self.a[i][j])
                            .add(&self.a[j][i].mul(&self.b[j]))
                            .sub(&self.b[i].mul(&self.b[j]))
                    })
                    .collect()
            })
            .collect::<Vec<Vec<_>>>();
        for i in 0..n {
            let pivot = matrix[i][i].clone();
            if pivot.is_negative() {
                return false;
            }
            if pivot.is_zero() {
                if matrix[i][i + 1..].iter().any(|entry| !entry.is_zero()) {
                    return false;
                }
            } else {
                let row = matrix[i].clone();
                for (j, current) in matrix.iter_mut().enumerate().skip(i + 1) {
                    let scale = row[j].div(&pivot);
                    for k in i + 1..n {
                        current[k] = current[k].sub(&scale.mul(&row[k]));
                    }
                }
            }
        }
        true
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
        for branch in &tree.0 {
            let branch = self.stage_weights(branch);
            for (stage, row) in weights.iter_mut().zip(&self.a) {
                *stage = stage.mul(&dot(row, &branch));
            }
        }
        weights
    }
}

/// An isomorphism class of unlabeled nonplanar rooted trees.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct RootedTree(Vec<RootedTree>);

impl RootedTree {
    pub fn new(mut branches: Vec<Self>) -> Self {
        branches.sort_unstable();
        Self(branches)
    }

    pub fn order(&self) -> usize {
        1 + self.0.iter().map(Self::order).sum::<usize>()
    }

    pub fn density(&self) -> BigInt {
        BigInt::from(self.order()) * self.0.iter().map(Self::density).product::<BigInt>()
    }

    pub fn through_order(max_order: usize) -> Vec<Self> {
        let mut trees = Vec::new();
        for n in 1..=max_order {
            let mut next = Vec::new();
            attach(&trees, 0, n - 1, &mut Vec::new(), &mut next);
            trees.extend(next);
        }
        trees
    }
}

fn attach(
    available: &[RootedTree],
    start: usize,
    remaining: usize,
    branches: &mut Vec<RootedTree>,
    target: &mut Vec<RootedTree>,
) {
    if remaining == 0 {
        target.push(RootedTree::new(branches.clone()));
    } else {
        for (i, tree) in available.iter().enumerate().skip(start) {
            let order = tree.order();
            if order > remaining {
                break;
            }
            branches.push(tree.clone());
            attach(available, i, remaining - order, branches, target);
            branches.pop();
        }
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

fn characteristic_coefficients(matrix: &[Vec<Quadratic>]) -> UniPolynomial {
    let n = matrix.len();
    let mut previous = vec![vec![Quadratic::default(); n]; n];
    for (i, row) in previous.iter_mut().enumerate() {
        row[i] = Quadratic::from(q(1));
    }
    let transposed: Vec<Vec<_>> = (0..n)
        .map(|j| matrix.iter().map(|r| r[j].clone()).collect())
        .collect();
    let mut coefficients = vec![q(1)];
    for k in 1..=n {
        previous = previous
            .iter()
            .map(|r| transposed.iter().map(|c| dot(r, c)).collect())
            .collect();
        let trace = previous
            .iter()
            .enumerate()
            .fold(Quadratic::default(), |sum, (i, r)| sum.add(&r[i]));
        let coefficient = trace.div(&Quadratic::from(BigRational::from_integer(-BigInt::from(
            k,
        ))));
        for (i, row) in previous.iter_mut().enumerate() {
            row[i] = row[i].add(&coefficient);
        }
        coefficients.push(coefficient.into_rational());
    }
    UniPolynomial::from_coefficients(coefficients)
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
    fn rational_pade_polynomials_and_a_l_algebraic_stability() {
        let radau = ButcherTableau::radau_iia();
        let r = radau.stability_function();
        assert_eq!(r.numerator().coefficients(), &[q(1), ratio(1, 3)]);
        assert_eq!(
            r.denominator().coefficients(),
            &[q(1), ratio(-2, 3), ratio(1, 6)]
        );
        assert_eq!(r.e_polynomial(), UniPolynomial::monomial(2, ratio(1, 36)));
        assert!(
            r.is_a_stable().unwrap() && r.is_l_stable().unwrap() && radau.is_algebraically_stable()
        );
        for method in [
            ButcherTableau::implicit_midpoint(),
            ButcherTableau::gauss_legendre_two_stage(),
        ] {
            let r = method.stability_function();
            assert!(r.e_polynomial().is_zero());
            assert!(
                r.is_a_stable().unwrap()
                    && !r.is_l_stable().unwrap()
                    && method.is_algebraically_stable()
            );
        }
        assert!(
            !ButcherTableau::rk4()
                .stability_function()
                .is_a_stable()
                .unwrap()
        );
        assert!(!ButcherTableau::rk4().is_algebraically_stable());
        let wrong_pole =
            ButcherTableau::new(vec![vec![ratio(-1, 2)]], vec![q(-1)], vec![ratio(-1, 2)]).unwrap();
        assert!(wrong_pole.stability_function().e_polynomial().is_zero());
        assert!(!wrong_pole.stability_function().is_a_stable().unwrap());
    }
}
