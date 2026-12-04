//! Exact NNGP and neural tangent kernel recursions on a fixed set of sites.
//!
//! A site is an example or a token position. The kernels are the limiting
//! channel averages of feature products and of inner products of parameter
//! gradients, respectively. In particular, the NNGP after a non-centered
//! activation is a second moment, not a centered covariance.
//!
//! Each rule assumes the deterministic, self-averaging width limit under the
//! parameterization documented on the operation. Callers establish real
//! symmetric positive semidefinite Gram inputs, a common site order, and the
//! indicated independence and limit hypotheses. The API checks dimensions
//! and mask support; it does not certify positive semidefiniteness or network
//! provenance from symbolic entries.

use num_rational::BigRational;
use symrs::math::{RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, real_arcsin};
use symrs::{
    DomainCondition, Expr, ExprError, PredicateDecision, SymbolicExprMatrix, SymbolicMatrixError,
    SymbolicMatrixLimits, SymbolicMatrixResource, is_exact_negative, pi,
};
use thiserror::Error;

mod gaussian_expectation;
mod learned_attention;

pub use gaussian_expectation::GaussianExpectation;
pub use learned_attention::learned_attention;

/// NNGP second moments and NTK inner products on the same ordered sites.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Kernel {
    nngp: SymbolicExprMatrix,
    ntk: SymbolicExprMatrix,
}

/// A fixed variance multiplier for an affine parameter block.
#[derive(Clone, Debug)]
pub enum Parameter {
    /// Differentiate with respect to the underlying unit-variance parameters.
    Trainable(Expr),
    /// Sample the same parameters at initialization but do not optimize them.
    Frozen(Expr),
}

/// An independent centered Gaussian affine projection in NTK parameterization.
#[derive(Clone, Debug)]
pub struct Affine {
    weight_variance: Expr,
    bias_variance: Expr,
    train_weights: bool,
    train_bias: bool,
}

/// Pointwise activation of centered Gaussian preactivations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Activation {
    /// `max(0, z)`, with `ReLU'(0) = 0` at an identically zero preactivation.
    Relu,
    /// The unscaled error function `erf(z)`.
    Erf,
}

/// Failure to construct a kernel or apply a recursion.
#[derive(Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum KernelError {
    /// The Gram matrices do not have the same nonempty square shape.
    #[error("expected equal nonempty square Gram matrices, got NNGP {nngp:?} and NTK {ntk:?}")]
    GramShape {
        nngp: (usize, usize),
        ntk: (usize, usize),
    },
    /// A variance is provably negative.
    #[error("{parameter} variance must be nonnegative")]
    NegativeVariance { parameter: &'static str },
    /// The mask row count does not equal the number of sites.
    #[error("attention mask has {actual} rows, expected {expected}")]
    MaskRows { expected: usize, actual: usize },
    /// A mask row does not have one entry per site.
    #[error("attention mask row {row} has {actual} columns, expected {expected}")]
    MaskColumns {
        row: usize,
        expected: usize,
        actual: usize,
    },
    /// Softmax on an empty support is undefined.
    #[error("attention mask row {row} allows no keys")]
    EmptyMaskRow { row: usize },
    /// Q, K, and V must use the same site layout.
    #[error("learned attention expects equal Q, K, V site counts, got {query}, {key}, {value}")]
    AttentionSites {
        query: usize,
        key: usize,
        value: usize,
    },
    /// The input to the Gaussian pullback does not match the covariance factor.
    #[error("Gaussian factor shape {actual:?} does not match expected {expected:?}")]
    GaussianFactorShape {
        actual: (usize, usize),
        expected: (usize, usize),
    },
    /// Exact matrix arithmetic or its resource limits rejected the operation.
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    /// Checked scalar arithmetic rejected the operation.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl Affine {
    /// Configures the weight and site-shared bias blocks. The variance
    /// multipliers are fixed real expressions even for trainable blocks.
    ///
    /// # Errors
    /// Rejects a provably negative variance; an unknown sign is retained as a
    /// nonnegativity condition on the resulting kernel.
    pub fn new(weight: Parameter, bias: Parameter) -> Result<Self, KernelError> {
        let (weight_variance, train_weights) = projection_parameter(weight, "weight")?;
        let (bias_variance, train_bias) = projection_parameter(bias, "bias")?;
        Ok(Self {
            weight_variance,
            bias_variance,
            train_weights,
            train_bias,
        })
    }
}

impl Kernel {
    /// Wraps externally supplied Grams; see the module-level trust boundary.
    ///
    /// # Errors
    /// Rejects empty, rectangular, mismatched, or over-budget Gram shapes.
    pub fn new(nngp: SymbolicExprMatrix, ntk: SymbolicExprMatrix) -> Result<Self, KernelError> {
        let (rows, columns) = nngp.shape();
        if rows == 0 || rows != columns || ntk.shape() != nngp.shape() {
            return Err(KernelError::GramShape {
                nngp: nngp.shape(),
                ntk: ntk.shape(),
            });
        }
        // Pointwise updates visit every cell, even for sparse input matrices.
        let limit = SymbolicMatrixLimits::default().max_input_entries;
        if rows > limit / rows {
            return Err(SymbolicMatrixError::ResourceLimit {
                resource: SymbolicMatrixResource::InputEntries,
                limit,
            }
            .into());
        }
        Ok(Self { nngp, ntk })
    }

    /// The Gram of feature second moments.
    pub fn nngp(&self) -> &SymbolicExprMatrix {
        &self.nngp
    }

    /// The Gram of gradients over the trained parameters.
    pub fn ntk(&self) -> &SymbolicExprMatrix {
        &self.ntk
    }

    /// Projects features as `sqrt(v_w/n) W h + sqrt(v_b) b`, where `W,b` have
    /// independent standard normal entries, independent of upstream features
    /// and gradients; the same bias is used at all sites. The wide-channel
    /// contraction of the input gradient Gram must self-average.
    ///
    /// `K' = v_w K + v_b` and `Θ' = v_w Θ + [train W] v_w K + [train b] v_b`,
    /// with the scalar bias term broadcast to every entry. Freezing either
    /// parameter block does not remove its forward contribution.
    ///
    /// # Errors
    /// Propagates exact matrix resource errors.
    pub fn project(&self, affine: &Affine) -> Result<Self, KernelError> {
        self.update_entries(|_, _, covariance, tangent| {
            let weighted = Expr::mul([affine.weight_variance.clone(), covariance]);
            let nngp = Expr::add([weighted.clone(), affine.bias_variance.clone()]);
            let mut ntk = Expr::mul([affine.weight_variance.clone(), tangent]);
            if affine.train_weights {
                ntk += weighted;
            }
            if affine.train_bias {
                ntk += &affine.bias_variance;
            }
            Ok((nngp, ntk))
        })
    }

    /// Takes the Gaussian second moment `E[φ(u) φ(v)]` entrywise and multiplies
    /// the NTK entrywise by `E[φ'(u) φ'(v)]`. Here `u,v` are centered joint
    /// Gaussians with covariance given by `K`. The preactivation tangent Gram
    /// must decouple from the activation derivatives in the channel average.
    /// In particular the output of one activation is not in general a Gaussian
    /// input for another; apply a fresh Gaussian projection between them.
    ///
    /// ReLU uses the zero derivative if an input variance is exactly zero in
    /// the supplied expressions. Other variances are assumed strictly positive
    /// for the ReLU formula; specialize input Grams before applying this rule
    /// when a symbolic variance becomes zero.
    ///
    /// # Errors
    /// Propagates checked real-power and exact matrix resource errors.
    pub fn activate(&self, activation: Activation) -> Result<Self, KernelError> {
        let variances = (0..self.nngp.rows())
            .map(|site| self.nngp.entry(site, site))
            .collect::<Result<Vec<_>, _>>()?;
        let inv_pi = Expr::pow(pi(), -1)?;
        self.update_entries(|row, column, covariance, tangent| {
            let left = &variances[row];
            let right = &variances[column];
            let (moment, derivative) = match activation {
                Activation::Relu => relu_moments(left, right, covariance, &inv_pi)?,
                Activation::Erf => erf_moments(left, right, covariance, &inv_pi)?,
            };
            Ok((moment, Expr::mul([tangent, derivative])))
        })
    }

    /// Adds a centered residual branch whose cross terms with the skip vanish.
    ///
    /// This rule for `skip + branch` requires both cross feature moments and
    /// mixed gradient inner products to vanish in the limit. Separate trainable
    /// parameters suffice for the latter only if there are no shared upstream
    /// parameters; with shared upstreams the caller must establish decoupling
    /// (e.g. due to a fresh independent centered final projection of the
    /// branch whose mixed contractions self-average). Centering alone does not
    /// imply NTK decoupling.
    ///
    /// # Errors
    /// Returns an error if branch dimensions differ or matrix limits are exceeded.
    pub fn add_residual(&self, branch: &Self) -> Result<Self, KernelError> {
        Ok(Self {
            nngp: self.nngp.add(&branch.nngp)?,
            ntk: self.ntk.add(&branch.ntk)?,
        })
    }

    /// Applies value and output projections around frozen masked-uniform attention.
    ///
    /// The fixed mask has one query row and one key column per ordered site.
    /// Allowed positions have identical fixed logits and exclusions have zero
    /// mass. The resulting softmax matrix `A` is a deterministic row-wise
    /// average with no logit parameters or query/key gradients. For separate
    /// sequences the caller must mask cross-sequence entries. This is not a
    /// limit formula for learnable softmax attention with standard score scaling.
    ///
    /// This also gives the limit of detached scores `q·k/d` as the head
    /// feature dimension `d` grows with a fixed set of sites. Conditional on
    /// incoming features, Q and K are centered and independent, and the score
    /// products across channels are uncorrelated with uniformly bounded second
    /// moments. The scores then have mean zero and variance `O(1/d)` and masked
    /// softmax converges in probability to `A`. With stop-gradient on the scores,
    /// the value-path Grams already transform by the finite-width mixing matrix
    /// at each width, and their deterministic limits give the update below.
    /// Stop-gradient is essential to this NTK argument: convergence of scores
    /// does not justify omitting derivatives of learned scores.
    ///
    /// After the value projection, the update sends the two Grams to `A K Aᵀ`
    /// and `A Θ Aᵀ`, then applies the independent output projection.
    ///
    /// # Errors
    /// Rejects a wrong mask shape or an all-excluded row and propagates matrix
    /// resource errors.
    pub fn frozen_attention(
        &self,
        mask: &[&[bool]],
        value: &Affine,
        output: &Affine,
    ) -> Result<Self, KernelError> {
        let mixing = uniform_attention_mask(mask, self.nngp.rows())?;
        let transposed = mixing.transpose()?;
        let values = self.project(value)?;
        let mixed = Self {
            nngp: mixing.mul(&values.nngp)?.mul(&transposed)?,
            ntk: mixing.mul(&values.ntk)?.mul(&transposed)?,
        };
        mixed.project(output)
    }

    fn update_entries(
        &self,
        mut update: impl FnMut(usize, usize, Expr, Expr) -> Result<(Expr, Expr), KernelError>,
    ) -> Result<Self, KernelError> {
        let sites = self.nngp.rows();
        let mut nngp = Vec::with_capacity(sites);
        let mut ntk = Vec::with_capacity(sites);
        for row in 0..sites {
            let mut nngp_row = Vec::with_capacity(sites);
            let mut ntk_row = Vec::with_capacity(sites);
            for column in 0..sites {
                let (moment, tangent) = update(
                    row,
                    column,
                    self.nngp.entry(row, column)?,
                    self.ntk.entry(row, column)?,
                )?;
                nngp_row.push(moment);
                ntk_row.push(tangent);
            }
            nngp.push(nngp_row);
            ntk.push(ntk_row);
        }
        // Matrix guards may originate at implicit zero cells, so copying only
        // stored scalar guards would drop restrictions from the input.
        nngp[0][0] = nngp[0][0].with_conditions(self.nngp.domain_conditions().iter().cloned());
        ntk[0][0] = ntk[0][0].with_conditions(
            self.nngp
                .domain_conditions()
                .iter()
                .chain(self.ntk.domain_conditions())
                .cloned(),
        );
        Ok(Self {
            nngp: SymbolicExprMatrix::from_rows(nngp)?,
            ntk: SymbolicExprMatrix::from_rows(ntk)?,
        })
    }
}

fn projection_parameter(
    parameter: Parameter,
    name: &'static str,
) -> Result<(Expr, bool), KernelError> {
    let (variance, trainable) = match parameter {
        Parameter::Trainable(variance) => (variance, true),
        Parameter::Frozen(variance) => (variance, false),
    };
    let variance = match is_exact_negative(&variance) {
        PredicateDecision::True => return Err(KernelError::NegativeVariance { parameter: name }),
        PredicateDecision::False => variance,
        PredicateDecision::Unknown => variance.with_domain_condition(DomainCondition::predicate(
            RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
            [variance.clone()],
        )),
    };
    Ok((variance, trainable))
}

fn relu_moments(
    q_left: &Expr,
    q_right: &Expr,
    c: Expr,
    inv_pi: &Expr,
) -> Result<(Expr, Expr), ExprError> {
    if q_left.is_zero() || q_right.is_zero() {
        return Ok((Expr::integer(0), Expr::integer(0)));
    }
    let half = Expr::rational(1, 2)?;
    let q_product = Expr::mul([q_left.clone(), q_right.clone()]);
    let correlation = Expr::mul([c.clone(), half_power(q_product.clone(), -1)?]);
    let angle = if correlation.is_zero() {
        correlation
    } else {
        real_arcsin(correlation)
    };
    let gate = Expr::add([
        Expr::rational(1, 4)?,
        Expr::mul([half.clone(), inv_pi.clone(), angle]),
    ]);
    let determinant = Expr::add([
        q_product,
        Expr::mul([Expr::integer(-1), Expr::pow(c.clone(), 2)?]),
    ]);
    let moment = Expr::add([
        Expr::mul([half, inv_pi.clone(), half_power(determinant, 1)?]),
        Expr::mul([c, gate.clone()]),
    ]);
    Ok((moment, gate))
}

fn erf_moments(
    q_left: &Expr,
    q_right: &Expr,
    c: Expr,
    inv_pi: &Expr,
) -> Result<(Expr, Expr), ExprError> {
    let diagonal =
        |q: &Expr| Expr::add([Expr::integer(1), Expr::mul([Expr::integer(2), q.clone()])]);
    let product = Expr::mul([diagonal(q_left), diagonal(q_right)]);
    let twice_c = Expr::mul([Expr::integer(2), c]);
    let moment = if twice_c.is_zero() {
        twice_c.clone()
    } else {
        let normalized = Expr::mul([twice_c.clone(), half_power(product.clone(), -1)?]);
        Expr::mul([Expr::integer(2), inv_pi.clone(), real_arcsin(normalized)])
    };
    let determinant = Expr::add([
        product,
        Expr::mul([Expr::integer(-1), Expr::pow(twice_c, 2)?]),
    ]);
    let derivative = Expr::mul([
        Expr::integer(4),
        inv_pi.clone(),
        half_power(determinant, -1)?,
    ]);
    Ok((moment, derivative))
}

fn half_power(base: Expr, numerator: i32) -> Result<Expr, ExprError> {
    Expr::pow_rational(base, BigRational::new(numerator.into(), 2.into()))
}

fn uniform_attention_mask(
    mask: &[&[bool]],
    sites: usize,
) -> Result<SymbolicExprMatrix, KernelError> {
    let mut entries = Vec::new();
    for (row, keys) in attention_keys(mask, sites)?.into_iter().enumerate() {
        let weight = Expr::rational(1, keys.len())?;
        entries.extend(keys.into_iter().map(|column| (row, column, weight.clone())));
    }
    Ok(SymbolicExprMatrix::from_triplets(sites, sites, entries)?)
}

fn attention_keys(mask: &[&[bool]], sites: usize) -> Result<Vec<Vec<usize>>, KernelError> {
    if mask.len() != sites {
        return Err(KernelError::MaskRows {
            expected: sites,
            actual: mask.len(),
        });
    }
    mask.iter()
        .enumerate()
        .map(|(row, keys)| {
            if keys.len() != sites {
                return Err(KernelError::MaskColumns {
                    row,
                    expected: sites,
                    actual: keys.len(),
                });
            }
            let allowed: Vec<_> = keys
                .iter()
                .enumerate()
                .filter_map(|(column, &allowed)| allowed.then_some(column))
                .collect();
            if allowed.is_empty() {
                return Err(KernelError::EmptyMaskRow { row });
            }
            Ok(allowed)
        })
        .collect()
}

#[cfg(test)]
mod tests;
