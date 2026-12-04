//! Learned scaled dot-product attention in the wide-head, many-head limit.

use symrs::{
    Expr, SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    exp,
};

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
mod tests;
