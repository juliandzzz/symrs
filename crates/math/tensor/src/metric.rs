//! Explicit metric attachments and inverse-metric contraction.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;

use super::budget::TensorError;
use super::model::{Label, TensorFactor, TensorHead, TensorProduct, Variance};

/// A symmetric, nondegenerate metric and its inverse on the index space.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorMetric {
    covariant: TensorHead,
    contravariant: TensorHead,
}

impl TensorMetric {
    /// Declares a metric. The same name denotes the same metric and inverse.
    pub fn new(name: impl Into<Arc<str>>) -> Self {
        let name = name.into();
        Self {
            covariant: TensorHead::metric(name.clone(), Variance::Covariant),
            contravariant: TensorHead::metric(name, Variance::Contravariant),
        }
    }

    /// The common name of the lower metric and its inverse.
    pub fn name(&self) -> &str {
        self.covariant.name()
    }

    /// The metric factor with two lower slots.
    pub fn covariant(&self, first: &str, second: &str) -> TensorFactor {
        named_pair(self.covariant.clone(), first, second)
    }

    /// The inverse metric factor with two upper slots.
    pub fn contravariant(&self, first: &str, second: &str) -> TensorFactor {
        named_pair(self.contravariant.clone(), first, second)
    }

    /// The mixed identity tensor, independent of the metric.
    pub fn identity(upper: &str, lower: &str) -> TensorFactor {
        named_pair(TensorHead::identity(), upper, lower)
    }

    /// Raises the selected lower free index using an inverse metric attachment.
    ///
    /// # Errors
    /// The name must select a free covariant index.
    pub fn raise(&self, product: &TensorProduct, name: &str) -> Result<TensorProduct, TensorError> {
        attach_metric(product, name, Variance::Covariant, &self.contravariant)
    }

    /// Lowers the selected upper free index using a metric attachment.
    ///
    /// # Errors
    /// The name must select a free contravariant index.
    pub fn lower(&self, product: &TensorProduct, name: &str) -> Result<TensorProduct, TensorError> {
        attach_metric(product, name, Variance::Contravariant, &self.covariant)
    }

    pub(super) fn with_labels(&self, variance: Variance, labels: [Label; 2]) -> TensorFactor {
        let head = match variance {
            Variance::Covariant => &self.covariant,
            Variance::Contravariant => &self.contravariant,
        };
        TensorFactor::with_labels(head.clone(), labels)
    }
}

pub(super) fn contract_metrics(
    product: &TensorProduct,
    dimension: Option<NonZeroUsize>,
) -> (TensorProduct, BigRational) {
    let mut factors = product.clone().into_factors();
    let mut scalar = BigInt::one();
    while let Some(step) = metric_rewrite(&factors, dimension) {
        match step {
            MetricRewrite::Trace { factor, dimension } => {
                factors.remove(factor);
                scalar *= BigInt::from(dimension.get());
            }
            MetricRewrite::Substitute { factor, from, to } => {
                factors.remove(factor);
                for factor in &mut factors {
                    factor.rename(&from, &to);
                }
            }
            MetricRewrite::ToIdentity {
                first,
                second,
                upper,
                lower,
            } => {
                factors.remove(first.max(second));
                factors.remove(first.min(second));
                factors.push(TensorFactor::with_labels(
                    TensorHead::identity(),
                    [upper, lower],
                ));
            }
        }
    }
    (
        TensorProduct::from_valid_factors(factors),
        BigRational::from_integer(scalar),
    )
}

fn attach_metric(
    product: &TensorProduct,
    name: &str,
    variance: Variance,
    metric: &TensorHead,
) -> Result<TensorProduct, TensorError> {
    let free_indices = product.free_indices();
    let source = free_indices
        .iter()
        .find(|index| index.name() == Some(name) && index.variance() == variance)
        .ok_or_else(|| TensorError::MetricTarget {
            name: name.to_owned(),
        })?;
    let used: BTreeSet<_> = product
        .indices()
        .filter_map(|index| match index.label() {
            Label::Dummy(id) => Some(*id),
            Label::Named(_) => None,
        })
        .collect();
    let unused = (0..=used.len())
        .find(|id| !used.contains(id))
        .expect("unused dummy id");
    let dummy = Label::Dummy(unused);
    let mut factors = product.clone().into_factors();
    for factor in &mut factors {
        factor.rename(source.label(), &dummy);
    }
    factors.push(TensorFactor::with_labels(
        metric.clone(),
        [source.label().clone(), dummy],
    ));
    Ok(TensorProduct::from_valid_factors(factors))
}

fn metric_rewrite(
    factors: &[TensorFactor],
    dimension: Option<NonZeroUsize>,
) -> Option<MetricRewrite> {
    let positions: BTreeMap<_, _> = factors
        .iter()
        .enumerate()
        .flat_map(|(i, factor)| {
            factor
                .indices()
                .iter()
                .enumerate()
                .map(move |(j, index)| ((index.variance(), index.label()), (i, j)))
        })
        .collect();
    for (i, factor) in factors.iter().enumerate() {
        if factor.head().is_identity() {
            let upper = factor.indices()[0].label();
            let lower = factor.indices()[1].label();
            if upper == lower {
                if let Some(dimension) = dimension {
                    return Some(MetricRewrite::Trace {
                        factor: i,
                        dimension,
                    });
                }
            } else if positions.contains_key(&(Variance::Covariant, upper)) {
                return Some(MetricRewrite::Substitute {
                    factor: i,
                    from: upper.clone(),
                    to: lower.clone(),
                });
            } else if positions.contains_key(&(Variance::Contravariant, lower)) {
                return Some(MetricRewrite::Substitute {
                    factor: i,
                    from: lower.clone(),
                    to: upper.clone(),
                });
            }
        } else {
            for (slot, index) in factor.indices().iter().enumerate() {
                if let Some(&(j, other_slot)) =
                    positions.get(&(index.variance().opposite(), index.label()))
                    && factor.head().is_covariant_inverse_of(factors[j].head())
                {
                    return Some(MetricRewrite::ToIdentity {
                        first: i,
                        second: j,
                        upper: factors[j].indices()[1 - other_slot].label().clone(),
                        lower: factor.indices()[1 - slot].label().clone(),
                    });
                }
            }
        }
    }
    None
}

enum MetricRewrite {
    Trace {
        factor: usize,
        dimension: NonZeroUsize,
    },
    Substitute {
        factor: usize,
        from: Label,
        to: Label,
    },
    ToIdentity {
        first: usize,
        second: usize,
        upper: Label,
        lower: Label,
    },
}

fn named_pair(head: TensorHead, first: &str, second: &str) -> TensorFactor {
    TensorFactor::with_labels(
        head,
        [Label::Named(first.into()), Label::Named(second.into())],
    )
}
