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
use symrs::math::{
    PredicateDecision, RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource, is_exact_negative,
    is_exact_positive, real_arcsin,
};
use symrs::{DomainCondition, Expr, ExprError, SymbolicExprMatrix, pi};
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
        Self::with_input_limit(
            nngp,
            ntk,
            SymbolicMatrixLimits::unbounded().max_input_entries,
        )
    }

    /// Accepts external Grams only if each pointwise update fits `max_entries` cells.
    pub fn with_input_limit(
        nngp: SymbolicExprMatrix,
        ntk: SymbolicExprMatrix,
        max_entries: usize,
    ) -> Result<Self, KernelError> {
        let (rows, columns) = nngp.shape();
        if rows == 0 || rows != columns || ntk.shape() != nngp.shape() {
            return Err(KernelError::GramShape {
                nngp: nngp.shape(),
                ntk: ntk.shape(),
            });
        }
        // Pointwise updates visit every cell, even for sparse input matrices.
        if rows > max_entries / rows {
            return Err(SymbolicMatrixError::ResourceLimit {
                resource: SymbolicMatrixResource::InputEntries,
                limit: max_entries,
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
                Activation::Relu if row == column => relu_diagonal(covariance)?,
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

fn relu_diagonal(variance: Expr) -> Result<(Expr, Expr), ExprError> {
    if variance.is_zero() {
        return Ok((Expr::integer(0), Expr::integer(0)));
    }
    let half = Expr::rational(1, 2)?;
    let derivative = if is_exact_positive(&variance) == PredicateDecision::True {
        half
    } else {
        half.with_domain_condition(DomainCondition::predicate(
            REAL_POSITIVE_DOMAIN_PREDICATE,
            [variance.without_conditions()],
        ))
    };
    Ok((variance * &derivative, derivative))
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
mod tests {
    use super::*;

    #[test]
    fn affine_projection_separates_forward_variance_from_trainability() {
        let input = input_kernel();
        let train_weights = affine(Parameter::Trainable(int(2)), Parameter::Frozen(int(5)));
        let train_bias = affine(Parameter::Frozen(int(2)), Parameter::Trainable(int(5)));
        let weights = input.project(&train_weights).unwrap();
        let bias = input.project(&train_bias).unwrap();

        assert_eq!(weights.nngp(), &matrix([[9, 7], [7, 11]]));
        assert_eq!(bias.nngp(), weights.nngp());
        assert_eq!(weights.ntk(), &matrix([[10, 6], [6, 14]]));
        assert_eq!(bias.ntk(), &matrix([[11, 9], [9, 13]]));
    }

    #[test]
    fn relu_at_unequal_variances_and_nonzero_correlation() {
        let input = Kernel::new(matrix([[4, 3], [3, 9]]), matrix([[2, 1], [1, 3]])).unwrap();
        let activated = input.activate(Activation::Relu).unwrap();

        // Correlation 1/2: joint positivity is 1/3, and the second moment is
        // 1 + sqrt(27)/(2 pi). Keep arcsine in exact CAS form.
        let inv_pi = Expr::pow(pi(), -1).unwrap();
        let joint_positive = Expr::add([
            rat(1, 4),
            Expr::mul([rat(1, 2), inv_pi.clone(), real_arcsin(rat(1, 2))]),
        ]);
        let root = Expr::pow_rational(int(27), BigRational::new(1.into(), 2.into())).unwrap();
        let expected = Expr::add([
            Expr::mul([rat(1, 2), inv_pi, root]),
            Expr::mul([int(3), joint_positive.clone()]),
        ]);
        assert_eq!(activated.nngp().entry(0, 1).unwrap(), expected);
        assert_eq!(activated.nngp().entry(1, 0).unwrap(), expected);
        assert_eq!(activated.ntk().entry(0, 1).unwrap(), joint_positive);
    }

    #[test]
    fn relu_diagonal_composes_across_fresh_gaussian_layers() {
        let initial = Kernel::new(matrix([[1]]), matrix([[1]])).unwrap();
        let projection = affine(Parameter::Frozen(int(2)), Parameter::Frozen(int(0)));
        let result = initial
            .activate(Activation::Relu)
            .unwrap()
            .project(&projection)
            .unwrap()
            .activate(Activation::Relu)
            .unwrap();
        assert_eq!(result.nngp().entry(0, 0).unwrap(), rat(1, 2));
        assert_eq!(result.ntk().entry(0, 0).unwrap(), rat(1, 2));

        let variance = Expr::symbol("variance");
        let (moment, derivative) = relu_diagonal(variance.clone()).unwrap();
        let domain = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [variance.clone()]);
        assert!(moment.domain_conditions().contains(&domain));
        assert!(derivative.domain_conditions().contains(&domain));
        assert_eq!(moment.without_conditions(), variance * rat(1, 2));
    }

    #[test]
    fn relu_zero_variance_annihilates_both_kernel_rows() {
        let input = Kernel::new(matrix([[0, 0], [0, 4]]), matrix([[2, 1], [1, 3]])).unwrap();
        let activated = input.activate(Activation::Relu).unwrap();
        for gram in [activated.nngp(), activated.ntk()] {
            for site in 0..2 {
                assert_eq!(gram.entry(0, site).unwrap(), int(0));
                assert_eq!(gram.entry(site, 0).unwrap(), int(0));
            }
        }
    }

    #[test]
    fn erf_scales_the_covariance_and_the_tangent_differently() {
        let c = rat(12, 5);
        let nngp = SymbolicExprMatrix::from_rows(vec![vec![rat(3, 2), c.clone()], vec![c, int(4)]])
            .unwrap();
        let input = Kernel::new(nngp, matrix([[3, 2], [2, 5]])).unwrap();
        let activated = input.activate(Activation::Erf).unwrap();
        let inv_pi = Expr::pow(pi(), -1).unwrap();

        // The normalizing square root is 6, while the derivative denominator
        // has square root 18/5. Input tangent is 2.
        assert_eq!(
            activated.nngp().entry(0, 1).unwrap(),
            Expr::mul([int(2), inv_pi.clone(), real_arcsin(rat(4, 5))]),
        );
        assert_eq!(
            activated.ntk().entry(0, 1).unwrap(),
            Expr::mul([rat(20, 9), inv_pi]),
        );
    }

    #[test]
    fn erf_keeps_the_nonzero_derivative_at_zero_variance() {
        let input = Kernel::new(matrix([[0]]), matrix([[2]])).unwrap();
        let activated = input.activate(Activation::Erf).unwrap();
        assert_eq!(activated.nngp(), &matrix([[0]]));
        assert_eq!(
            activated.ntk().entry(0, 0).unwrap(),
            Expr::mul([int(8), Expr::pow(pi(), -1).unwrap()]),
        );
    }

    #[test]
    fn decoupled_residual_adds_both_kernels() {
        let skip = input_kernel();
        let branch = Kernel::new(matrix([[4, -1], [-1, 2]]), matrix([[2, 1], [1, 1]])).unwrap();
        let combined = skip.add_residual(&branch).unwrap();
        assert_eq!(combined.nngp(), &matrix([[6, 0], [0, 5]]));
        assert_eq!(combined.ntk(), &matrix([[5, 3], [3, 5]]));

        let wrong = Kernel::new(matrix([[1]]), matrix([[1]])).unwrap();
        assert!(matches!(
            skip.add_residual(&wrong),
            Err(KernelError::Matrix(
                SymbolicMatrixError::ShapeMismatch { .. }
            )),
        ));
    }

    #[test]
    fn frozen_attention_transports_both_grams_through_asymmetric_mask() {
        let value = affine(Parameter::Trainable(int(2)), Parameter::Frozen(int(1)));
        let output = affine(Parameter::Frozen(int(3)), Parameter::Trainable(int(2)));
        let result = input_kernel()
            .frozen_attention(&[&[true, false], &[true, true]], &value, &output)
            .unwrap();
        let expected_nngp =
            SymbolicExprMatrix::from_rows(vec![vec![int(17), int(14)], vec![int(14), rat(31, 2)]])
                .unwrap();
        assert_eq!(result.nngp(), &expected_nngp);
        assert_eq!(result.ntk(), &matrix([[32, 26], [26, 29]]));
    }

    #[test]
    fn frozen_attention_rejects_bad_mask_dimensions_and_empty_support() {
        let input = input_kernel();
        let projection = affine(Parameter::Frozen(int(1)), Parameter::Frozen(int(0)));
        let run = |mask: &[&[bool]]| input.frozen_attention(mask, &projection, &projection);
        assert_eq!(
            run(&[]),
            Err(KernelError::MaskRows {
                expected: 2,
                actual: 0
            }),
        );
        assert_eq!(
            run(&[&[true, true], &[true]]),
            Err(KernelError::MaskColumns {
                row: 1,
                expected: 2,
                actual: 1
            }),
        );
        assert_eq!(
            run(&[&[true, true], &[false, false]]),
            Err(KernelError::EmptyMaskRow { row: 1 }),
        );
    }

    #[test]
    fn kernel_checks_external_gram_shapes_before_dense_work() {
        for (nngp, ntk) in [
            (matrix([[1, 2]]), matrix([[1, 2]])),
            (matrix([[1, 2], [2, 4]]), matrix([[1]])),
            (
                SymbolicExprMatrix::zeros(0, 0).unwrap(),
                SymbolicExprMatrix::zeros(0, 0).unwrap(),
            ),
        ] {
            let error = KernelError::GramShape {
                nngp: nngp.shape(),
                ntk: ntk.shape(),
            };
            assert_eq!(Kernel::new(nngp, ntk), Err(error));
        }

        let sparse = SymbolicExprMatrix::zeros(9000, 9000).unwrap();
        assert!(Kernel::new(sparse.clone(), sparse.clone()).is_ok());
        assert!(matches!(
            Kernel::with_input_limit(sparse.clone(), sparse, 64_000_000),
            Err(KernelError::Matrix(SymbolicMatrixError::ResourceLimit {
                resource: SymbolicMatrixResource::InputEntries,
                ..
            })),
        ));
    }

    #[test]
    fn negative_variance_is_rejected_and_symbolic_variance_is_guarded() {
        assert!(matches!(
            Affine::new(Parameter::Frozen(int(1)), Parameter::Trainable(int(-1))),
            Err(KernelError::NegativeVariance { parameter: "bias" }),
        ));

        let v = Expr::symbol("v");
        let spec = affine(Parameter::Trainable(v.clone()), Parameter::Frozen(int(0)));
        let result = input_kernel().project(&spec).unwrap();
        let guard = DomainCondition::predicate(RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [v]);
        assert!(result.nngp().domain_conditions().contains(&guard));
        assert!(result.ntk().domain_conditions().contains(&guard));
    }

    #[test]
    fn projection_preserves_matrix_domain_guards_from_implicit_zeros() {
        let guard = DomainCondition::NonZero(Expr::symbol("x"));
        let zero = int(0).with_domain_condition(guard.clone());
        let nngp = SymbolicExprMatrix::from_rows(vec![vec![zero]]).unwrap();
        assert_eq!(nngp.stored_entries(), 0);
        let input = Kernel::new(nngp, matrix([[0]])).unwrap();
        let identity = affine(Parameter::Frozen(int(1)), Parameter::Frozen(int(0)));
        let result = input.project(&identity).unwrap();
        assert_eq!(
            result.nngp().domain_conditions(),
            std::slice::from_ref(&guard)
        );
        assert_eq!(result.ntk().domain_conditions(), &[guard]);
    }

    fn input_kernel() -> Kernel {
        Kernel::new(matrix([[2, 1], [1, 3]]), matrix([[3, 2], [2, 4]])).unwrap()
    }

    fn matrix<const R: usize, const C: usize>(values: [[i32; C]; R]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(
            values
                .into_iter()
                .map(|row| row.map(int).to_vec())
                .collect(),
        )
        .unwrap()
    }

    fn affine(weight: Parameter, bias: Parameter) -> Affine {
        Affine::new(weight, bias).unwrap()
    }

    fn int(value: i32) -> Expr {
        Expr::integer(value)
    }

    fn rat(numerator: i32, denominator: i32) -> Expr {
        Expr::rational(numerator, denominator).unwrap()
    }
}
