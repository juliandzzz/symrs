//! Learned scaled dot-product attention in the wide-head, many-head limit.

use symrs::math::{SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource};
use symrs::{Expr, SymbolicExprMatrix, exp};

use super::gaussian_expectation::{fresh_axis_scope, gaussian_axis, gaussian_moment};
use super::{Affine, Kernel, KernelError, attention_keys};

/// Computes exact NNGP and NTK recursions for learned softmax scores `q·k/√d`.
///
/// Q, K, and V are the already projected streams on the same fixed finite set
/// of sites. Each query has a fixed nonempty support of allowed key sites;
/// use the mask to exclude cross-sequence entries. The caller establishes the
/// real PSD feature and tangent Grams, the common site order, and the
/// following limit and decoupling assumptions:
///
/// - As the head feature widths grow, the centered independent query and key
///   channels satisfy a joint CLT for the allowed scores. Their covariance is
///   `Σ[(i,a),(j,b)] = K_Q[i,j] K_K[a,b]`. The score tangent contractions
///   self-average to `T[(i,a),(j,b)] = Θ_Q[i,j] K_K[a,b] + K_Q[i,j] Θ_K[a,b]`.
///   Mixed query/key contractions must vanish, even when upstreams are shared.
/// - The value stream and its tangent contractions decouple from the score
///   path so the value Grams can be inserted into the Gaussian expectations
///   and the mixed score/value gradient contractions vanish. Convergence of
///   the per-head Gram terms must be sufficient for taking their expectations
///   (e.g. joint convergence and uniform integrability of the contractions).
/// - Take the wide-head limit followed by a law of large numbers over
///   independent heads, with an independent output projection scaled by
///   `1/√(head_count * value_width)` times its weight standard deviation.
///   There must be no trainable cross-head parameter sharing unless the mixed
///   gradient contractions vanish. A fixed number of heads does not justify
///   replacing the random softmax factors by these expectations.
///
/// For query pair `(i,j)`, the pre-output NNGP is `E[A_i K_V A_jᵀ]` and the
/// NTK is `E[A_i Θ_V A_jᵀ + Σ_pq (J_iᵀ K_V J_j)[p,q] T[(i,p),(j,q)]]`,
/// where `A_i` is a softmax row and `J_i = diag(A_i) - A_iᵀ A_i` is its
/// Jacobian, restricted to the allowed keys. These are exact symbolic Gaussian
/// integrals, not integrals of a plug-in mean score. A one-key row gives a
/// zero score derivative; forward-tied scores with multiple keys still have
/// a Jacobian and can carry a nonzero score tangent.
///
/// # Errors
/// Rejects inconsistent site counts, malformed masks, and exhausted symbolic
/// work budgets, and propagates exact scalar or matrix arithmetic errors.
pub fn learned_attention(
    query: &Kernel,
    key: &Kernel,
    value: &Kernel,
    mask: &[&[bool]],
    output: &Affine,
) -> Result<Kernel, KernelError> {
    let sites = query.nngp().rows();
    if [key.nngp().rows(), value.nngp().rows()] != [sites; 2] {
        return Err(KernelError::AttentionSites {
            query: sites,
            key: key.nngp().rows(),
            value: value.nngp().rows(),
        });
    }
    let allowed = attention_keys(mask, sites)?;
    let moments = AttentionMoments { query, key, value };
    let scope = fresh_axis_scope(moments.input_grams());
    let rows = allowed
        .into_iter()
        .enumerate()
        .map(|(site, keys)| moments.row(site, keys, &scope, sites))
        .collect::<Result<Vec<_>, _>>()?;
    check_pair_budget(&rows)?;
    moments.before_output(&rows)?.project(output)
}

struct AttentionMoments<'a> {
    query: &'a Kernel,
    key: &'a Kernel,
    value: &'a Kernel,
}

struct ScoreRow {
    site: usize,
    keys: Vec<usize>,
    axes: Vec<Expr>,
    weights: Vec<Expr>,
}

impl AttentionMoments<'_> {
    fn input_grams(&self) -> [&SymbolicExprMatrix; 6] {
        [
            self.query.nngp(),
            self.key.nngp(),
            self.value.nngp(),
            self.query.ntk(),
            self.key.ntk(),
            self.value.ntk(),
        ]
    }

    fn row(
        &self,
        site: usize,
        keys: Vec<usize>,
        scope: &Expr,
        sites: usize,
    ) -> Result<ScoreRow, KernelError> {
        let (axes, weights) = if self.forward_tied(site, &keys)? {
            (Vec::new(), vec![Expr::rational(1, keys.len())?; keys.len()])
        } else {
            let axes: Vec<_> = keys
                .iter()
                .map(|&key| gaussian_axis(scope, site * sites + key))
                .collect();
            let numerators: Vec<_> = axes.iter().map(exp).collect();
            // These inputs are real bound coordinates with no incoming guards;
            // the sum of their exponentials is strictly positive everywhere.
            let inverse =
                Expr::pow(Expr::add(numerators.iter().cloned()), -1)?.without_conditions();
            let weights = numerators
                .into_iter()
                .map(|numerator| Expr::mul([numerator, inverse.clone()]))
                .collect();
            (axes, weights)
        };
        Ok(ScoreRow {
            site,
            keys,
            axes,
            weights,
        })
    }

    fn forward_tied(&self, site: usize, keys: &[usize]) -> Result<bool, SymbolicMatrixError> {
        let [first, rest @ ..] = keys else {
            unreachable!("mask rows have nonempty support")
        };
        if rest.is_empty() || self.query.nngp().entry(site, site)?.is_zero() {
            return Ok(true);
        }
        let first_variance = self.key.nngp().entry(*first, *first)?;
        for &key in rest {
            let difference_variance = Expr::add([
                first_variance.clone(),
                self.key.nngp().entry(key, key)?,
                Expr::mul([Expr::integer(-2), self.key.nngp().entry(*first, key)?]),
            ]);
            if !difference_variance.is_zero() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn before_output(&self, rows: &[ScoreRow]) -> Result<Kernel, KernelError> {
        let sites = rows.len();
        let mut nngp = vec![vec![Expr::integer(0); sites]; sites];
        let mut ntk = nngp.clone();
        for (i, left) in rows.iter().enumerate() {
            for (j, right) in rows.iter().enumerate().skip(i) {
                let (moment, tangent) = self.pair(left, right)?;
                nngp[i][j] = moment.clone();
                nngp[j][i] = moment;
                ntk[i][j] = tangent.clone();
                ntk[j][i] = tangent;
            }
        }
        let grams = self.input_grams();
        nngp[0][0] = nngp[0][0].with_conditions(
            grams[..3]
                .iter()
                .flat_map(|gram| gram.domain_conditions().iter().cloned()),
        );
        ntk[0][0] = ntk[0][0].with_conditions(
            grams
                .iter()
                .flat_map(|gram| gram.domain_conditions().iter().cloned()),
        );
        Kernel::new(
            SymbolicExprMatrix::from_rows(nngp)?,
            SymbolicExprMatrix::from_rows(ntk)?,
        )
    }

    fn pair(&self, left: &ScoreRow, right: &ScoreRow) -> Result<(Expr, Expr), SymbolicMatrixError> {
        let value_cov = value_block(self.value.nngp(), left, right)?;
        let right_weighted: Vec<_> = value_cov
            .iter()
            .map(|row| weighted(&right.weights, row))
            .collect();
        let moment = weighted(&left.weights, &right_weighted);
        let value_tangent = Expr::add(
            value_block(self.value.ntk(), left, right)?
                .iter()
                .zip(&left.weights)
                .map(|(row, weight)| Expr::mul([weight.clone(), weighted(&right.weights, row)])),
        );
        let tangent = if left.keys.len() == 1 || right.keys.len() == 1 {
            value_tangent
        } else {
            let score_tangent =
                self.score_tangent(left, right, &value_cov, &right_weighted, &moment)?;
            Expr::add([value_tangent, score_tangent])
        };
        let (axes, covariance) = self.marginal(left, right)?;
        Ok((
            gaussian_moment(&axes, &covariance, moment),
            gaussian_moment(&axes, &covariance, tangent),
        ))
    }

    fn score_tangent(
        &self,
        left: &ScoreRow,
        right: &ScoreRow,
        value_cov: &[Vec<Expr>],
        right_weighted: &[Expr],
        moment: &Expr,
    ) -> Result<Expr, SymbolicMatrixError> {
        let k_q = self.query.nngp().entry(left.site, right.site)?;
        let theta_q = self.query.ntk().entry(left.site, right.site)?;
        let left_weighted: Vec<_> = (0..right.keys.len())
            .map(|b| {
                Expr::add(
                    value_cov
                        .iter()
                        .zip(&left.weights)
                        .map(|(row, weight)| Expr::mul([row[b].clone(), weight.clone()])),
                )
            })
            .collect();
        let mut terms = Vec::new();
        for (a, &p) in left.keys.iter().enumerate() {
            for (b, &q) in right.keys.iter().enumerate() {
                let score_gram = Expr::add([
                    Expr::mul([theta_q.clone(), self.key.nngp().entry(p, q)?]),
                    Expr::mul([k_q.clone(), self.key.ntk().entry(p, q)?]),
                ]);
                // (J_iᵀ K_V J_j)[a,b] is A_i[a] A_j[b] times K_V
                // centered by its two attention rows.
                let centered = Expr::add([
                    value_cov[a][b].clone(),
                    moment.clone(),
                    Expr::mul([Expr::integer(-1), right_weighted[a].clone()]),
                    Expr::mul([Expr::integer(-1), left_weighted[b].clone()]),
                ]);
                terms.push(Expr::mul([
                    centered,
                    left.weights[a].clone(),
                    right.weights[b].clone(),
                    score_gram,
                ]));
            }
        }
        Ok(Expr::add(terms))
    }

    fn marginal(
        &self,
        left: &ScoreRow,
        right: &ScoreRow,
    ) -> Result<(Vec<Expr>, Vec<Expr>), SymbolicMatrixError> {
        let mut axes = Vec::new();
        let mut positions = Vec::new();
        for row in [left, right]
            .into_iter()
            .take(if left.site == right.site { 1 } else { 2 })
        {
            for (&key, axis) in row.keys.iter().zip(&row.axes) {
                positions.push((row.site, key));
                axes.push(axis.clone());
            }
        }
        let mut covariance = Vec::with_capacity(axes.len() * axes.len());
        for &(i, a) in &positions {
            for &(j, b) in &positions {
                covariance.push(Expr::mul([
                    self.query.nngp().entry(i, j)?,
                    self.key.nngp().entry(a, b)?,
                ]));
            }
        }
        Ok((axes, covariance))
    }
}

fn check_pair_budget(rows: &[ScoreRow]) -> Result<(), SymbolicMatrixError> {
    let limit = SymbolicMatrixLimits::default().max_scalar_operations;
    let mut remaining = limit;
    for (i, left) in rows.iter().enumerate() {
        for (j, right) in rows.iter().enumerate().skip(i) {
            let axes = left.axes.len() + if i != j { right.axes.len() } else { 0 };
            let blocks = axes * axes + left.keys.len() * right.keys.len();
            remaining =
                remaining
                    .checked_sub(blocks)
                    .ok_or(SymbolicMatrixError::ResourceLimit {
                        resource: SymbolicMatrixResource::ScalarOperations,
                        limit,
                    })?;
        }
    }
    Ok(())
}

fn value_block(
    gram: &SymbolicExprMatrix,
    left: &ScoreRow,
    right: &ScoreRow,
) -> Result<Vec<Vec<Expr>>, SymbolicMatrixError> {
    left.keys
        .iter()
        .map(|&row| {
            right
                .keys
                .iter()
                .map(|&column| gram.entry(row, column))
                .collect()
        })
        .collect()
}

fn weighted(weights: &[Expr], values: &[Expr]) -> Expr {
    Expr::add(
        weights
            .iter()
            .zip(values)
            .map(|(weight, value)| Expr::mul([weight.clone(), value.clone()])),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scaling::kernels::{GaussianExpectation, Parameter};
    use symrs::DomainCondition;

    const FULL_MASK: [&[bool]; 2] = [&[true; 2], &[true; 2]];

    #[test]
    fn tied_logits_keep_the_learned_score_tangent() {
        let query = kernel([[2, 1], [1, 3]], [[5, 2], [2, 5]]);
        let key = kernel([[1, 1], [1, 1]], [[1, 0], [0, 1]]);
        let value = kernel([[4, 0], [0, 8]], [[2, 0], [0, 6]]);
        let output = Affine::new(Parameter::Frozen(int(2)), Parameter::Trainable(int(3))).unwrap();
        let result = learned_attention(&query, &key, &value, &FULL_MASK, &output).unwrap();

        // A=(1/2,1/2). The query tangent proportional to all-ones is killed
        // by the Jacobian, while the key part contributes (3/2)K_Q(i,j).
        assert_eq!(result.nngp(), &matrix([[9, 9], [9, 9]]));
        assert_eq!(result.ntk(), &matrix([[13, 10], [10, 16]]));
    }

    #[test]
    fn zero_query_covariance_keeps_the_query_tangent_with_tied_logits() {
        let query = kernel([[0, 0], [0, 0]], [[2, 1], [1, 3]]);
        let key = kernel([[1, 0], [0, 1]], [[7, 0], [0, 7]]);
        let value = kernel([[4, 0], [0, 8]], [[0, 0], [0, 0]]);
        let result = learned_attention(&query, &key, &value, &FULL_MASK, &identity()).unwrap();
        assert_eq!(result.nngp(), &matrix([[3, 3], [3, 3]]));
        assert_eq!(result.ntk().entry(0, 0).unwrap(), int(3));
        assert_eq!(
            result.ntk().entry(0, 1).unwrap(),
            Expr::rational(3, 2).unwrap()
        );
        assert_eq!(
            result.ntk().entry(1, 1).unwrap(),
            Expr::rational(9, 2).unwrap()
        );
    }

    #[test]
    fn one_key_rows_route_value_grams_without_any_score_term() {
        let query = kernel([[2, 0], [0, 2]], [[3, 0], [0, 3]]);
        let key = kernel([[3, 0], [0, 3]], [[4, 0], [0, 4]]);
        let value = kernel([[7, 2], [2, 5]], [[9, 3], [3, 6]]);
        let result = learned_attention(
            &query,
            &key,
            &value,
            &[&[false, true], &[true, false]],
            &identity(),
        )
        .unwrap();
        assert_eq!(result.nngp(), &matrix([[5, 2], [2, 7]]));
        assert_eq!(result.ntk(), &matrix([[6, 3], [3, 9]]));
    }

    #[test]
    fn exposed_joint_functional_accepts_a_thin_factor_for_singular_scores() {
        let guard = DomainCondition::NonZero(Expr::symbol("external"));
        let query_covariance = SymbolicExprMatrix::from_rows(vec![
            vec![int(1), int(1).with_domain_condition(guard.clone())],
            vec![int(1), int(1)],
        ])
        .unwrap();
        let query = Kernel::new(query_covariance, matrix([[1, 0], [0, 1]])).unwrap();
        let key = kernel([[1, 0], [0, 4]], [[1, 0], [0, 1]]);
        let value = kernel([[2, 1], [1, 3]], [[1, 0], [0, 1]]);
        let result = learned_attention(&query, &key, &value, &FULL_MASK, &identity()).unwrap();
        let entry = result.nngp().entry(0, 1).unwrap();
        let functional = GaussianExpectation::from_expr(&entry).unwrap();
        assert_eq!(functional.coordinates().len(), 4);
        let covariance = [1, 0, 1, 0, 0, 4, 0, 4, 1, 0, 1, 0, 0, 4, 0, 4].map(int);
        assert!(
            functional
                .covariance()
                .iter()
                .zip(&covariance)
                .all(|(actual, expected)| actual.without_conditions() == *expected)
        );
        assert!(functional.integrand().free_symbols_iter().next().is_none());

        let [u, v] = [Expr::symbol("u"), Expr::symbol("v")];
        let factor = matrix([[1, 0], [0, 2], [1, 0], [0, 2]]);
        let pulled = functional
            .pullback(&factor, &[u.clone(), v.clone()])
            .unwrap();
        assert!(pulled.domain_conditions().contains(&guard));
        let [e_u, e_2v] = [exp(u), exp(Expr::mul([int(2), v]))];
        let inv_sum = Expr::pow(Expr::add([e_u.clone(), e_2v.clone()]), -1).unwrap();
        let a = Expr::mul([e_u, inv_sum.clone()]);
        let b = Expr::mul([e_2v, inv_sum]);
        let expected = Expr::add([
            Expr::mul([
                a.clone(),
                Expr::add([Expr::mul([int(2), a.clone()]), b.clone()]),
            ]),
            Expr::mul([b.clone(), Expr::add([a, Expr::mul([int(3), b])])]),
        ]);
        assert_eq!(pulled.without_conditions(), expected.without_conditions());
        assert!(matches!(
            functional.pullback(&factor, &[int(0)]),
            Err(KernelError::GaussianFactorShape { .. })
        ));
        assert!(GaussianExpectation::from_expr(&result.ntk().entry(0, 1).unwrap()).is_some());
    }

    #[test]
    fn composing_attention_does_not_capture_upstream_gaussian_coordinates() {
        let stream = kernel([[1, 0], [0, 1]], [[1, 0], [0, 1]]);
        let mask: &[&[bool]] = &FULL_MASK;
        let first = learned_attention(&stream, &stream, &stream, mask, &identity()).unwrap();
        let second = learned_attention(&stream, &stream, &first, mask, &identity()).unwrap();
        let inner_expr = first.nngp().entry(0, 1).unwrap();
        let outer_expr = second.nngp().entry(0, 1).unwrap();
        let inner = GaussianExpectation::from_expr(&inner_expr).unwrap();
        let outer = GaussianExpectation::from_expr(&outer_expr).unwrap();
        assert!(
            inner
                .coordinates()
                .iter()
                .all(|coordinate| !outer.coordinates().contains(coordinate))
        );
        let function = outer
            .pullback(
                &SymbolicExprMatrix::identity(4).unwrap(),
                &[int(0), int(0), int(0), int(0)],
            )
            .unwrap();
        let mut found_inner = false;
        function.visit_unique(|node| {
            if let Some(functional) = GaussianExpectation::from_expr(node) {
                found_inner |= functional.coordinates() == inner.coordinates();
            }
        });
        assert!(found_inner);
    }

    #[test]
    fn learned_attention_validates_shared_site_layout_and_fixed_mask() {
        let two = kernel([[1, 0], [0, 1]], [[1, 0], [0, 1]]);
        let one = kernel([[1]], [[1]]);
        assert_eq!(
            learned_attention(&two, &one, &two, &FULL_MASK, &identity()),
            Err(KernelError::AttentionSites {
                query: 2,
                key: 1,
                value: 2
            }),
        );
        assert_eq!(
            learned_attention(&two, &two, &two, &[&[true; 2], &[false; 2]], &identity()),
            Err(KernelError::EmptyMaskRow { row: 1 }),
        );
    }

    fn kernel<const N: usize>(covariance: [[i32; N]; N], tangent: [[i32; N]; N]) -> Kernel {
        Kernel::new(matrix(covariance), matrix(tangent)).unwrap()
    }

    fn matrix<const R: usize, const C: usize>(rows: [[i32; C]; R]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(rows.into_iter().map(|row| row.map(int).to_vec()).collect())
            .unwrap()
    }

    fn int(value: i32) -> Expr {
        Expr::integer(value)
    }

    fn identity() -> Affine {
        Affine::new(Parameter::Frozen(int(1)), Parameter::Frozen(int(0))).unwrap()
    }
}
