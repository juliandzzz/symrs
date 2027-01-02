//! Python views of exact contraction frontiers and binary schedules.

use std::collections::BTreeMap;

use num_bigint::BigUint;
use pyo3::prelude::*;
use symrs_amo_optics::amo::manybody::{
    TensorEquation,
    contraction::{
        ContractionError, ContractionLimits, ContractionPlan as NativePlan,
        ContractionTree as NativeTree, OrbitalPolynomial, plan_contractions,
    },
};

use crate::display::html::card;

/// One schedule with exact polynomial costs in the occupied and virtual dimensions.
#[pyclass(frozen, module = "symrs.amo_optics.manybody")]
pub(super) struct ContractionPlan {
    native: NativePlan,
    is_balanced: bool,
}

#[pymethods]
impl ContractionPlan {
    #[getter]
    fn tree(&self) -> ContractionTree {
        ContractionTree(self.native.tree().clone())
    }

    /// FLOP count as {(occupied exponent, virtual exponent): coefficient}.
    #[getter]
    fn flops(&self) -> CostTerms {
        cost_terms(self.native.flops())
    }

    /// Peak scratch in elements: the pointwise maximum of these polynomials (empty means zero).
    #[getter]
    fn peak_scratch(&self) -> Vec<CostTerms> {
        self.native.peak_scratch().iter().map(cost_terms).collect()
    }

    /// Whether code generation selects this plan using the balanced asymptotic cost model.
    #[getter]
    fn is_balanced(&self) -> bool {
        self.is_balanced
    }

    fn flops_at(&self, n_occupied: usize, n_virtual: usize) -> BigUint {
        self.native.flops().evaluate(n_occupied, n_virtual)
    }

    fn scratch_at(&self, n_occupied: usize, n_virtual: usize) -> BigUint {
        self.native.scratch_at(n_occupied, n_virtual)
    }

    fn _repr_html_(&self) -> String {
        let model = if self.is_balanced {
            "Selected for emission"
        } else {
            "Alternative schedule"
        };
        let scratch = self
            .native
            .peak_scratch()
            .iter()
            .map(cost_text)
            .collect::<Vec<_>>();
        let scratch = match scratch.as_slice() {
            [] => "0".into(),
            [single] => single.clone(),
            _ => format!("max({})", scratch.join(", ")),
        };
        card(
            "Contraction plan",
            model,
            &[
                ("FLOPs", cost_text(self.native.flops())),
                ("Peak scratch (elements)", scratch),
            ],
        )
    }
}

impl ContractionPlan {
    pub(super) fn for_equation(
        equation: &TensorEquation,
        limits: ContractionLimits,
    ) -> Result<Vec<Vec<Self>>, ContractionError> {
        Ok(plan_contractions(equation, limits)?
            .into_iter()
            .map(Self::from_frontier)
            .collect())
    }

    fn from_frontier(schedules: Vec<NativePlan>) -> Vec<Self> {
        let selected = NativePlan::select_balanced(&schedules).and_then(|selected| {
            schedules
                .iter()
                .position(|plan| std::ptr::eq(plan, selected))
        });
        schedules
            .into_iter()
            .enumerate()
            .map(|(index, native)| Self {
                native,
                is_balanced: selected == Some(index),
            })
            .collect()
    }
}

/// A unit, factor read, or binary contraction in a left-before-right execution schedule.
#[pyclass(frozen, module = "symrs.amo_optics.manybody")]
pub(super) struct ContractionTree(pub(super) NativeTree);

#[pymethods]
impl ContractionTree {
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            NativeTree::Unit => "unit",
            NativeTree::Factor { .. } => "factor",
            NativeTree::Contract { .. } => "contract",
        }
    }

    /// Zero-based index of the factor read by this node, if any.
    #[getter]
    fn factor(&self) -> Option<usize> {
        match &self.0 {
            NativeTree::Factor { factor, .. } => Some(*factor),
            NativeTree::Unit | NativeTree::Contract { .. } => None,
        }
    }

    #[getter]
    fn kept(&self) -> Vec<usize> {
        match &self.0 {
            NativeTree::Unit => Vec::new(),
            NativeTree::Factor { kept, .. } | NativeTree::Contract { kept, .. } => kept.clone(),
        }
    }

    #[getter]
    fn reduced(&self) -> Vec<usize> {
        match &self.0 {
            NativeTree::Unit => Vec::new(),
            NativeTree::Factor { reduced, .. } | NativeTree::Contract { reduced, .. } => {
                reduced.clone()
            }
        }
    }

    #[getter]
    fn children(&self) -> Vec<Self> {
        match &self.0 {
            NativeTree::Contract { left, right, .. } => {
                vec![Self(left.as_ref().clone()), Self(right.as_ref().clone())]
            }
            NativeTree::Unit | NativeTree::Factor { .. } => Vec::new(),
        }
    }

    fn _repr_html_(&self) -> String {
        let mut rows = vec![
            ("Kept axes", format!("{:?}", self.kept())),
            ("Reduced axes", format!("{:?}", self.reduced())),
        ];
        if let Some(factor) = self.factor() {
            rows.push(("Factor index", factor.to_string()));
        }
        card("Contraction tree node", self.kind(), &rows)
    }
}

pub(super) fn limits(
    max_factors: Option<usize>,
    max_axes: Option<usize>,
    max_candidates: Option<usize>,
) -> ContractionLimits {
    let mut limits = ContractionLimits::default();
    if let Some(value) = max_factors {
        limits = limits.with_max_factors(value);
    }
    if let Some(value) = max_axes {
        limits = limits.with_max_axes(value);
    }
    if let Some(value) = max_candidates {
        limits = limits.with_max_candidates(value);
    }
    limits
}

type CostTerms = BTreeMap<(usize, usize), usize>;

fn cost_terms(polynomial: &OrbitalPolynomial) -> CostTerms {
    polynomial
        .terms()
        .iter()
        .map(|(&[occupied, virtual_], &count)| ((occupied, virtual_), count))
        .collect()
}

fn cost_text(polynomial: &OrbitalPolynomial) -> String {
    polynomial
        .terms()
        .iter()
        .map(|(&[occupied, virtual_], &count)| {
            let mut factors = vec![count.to_string()];
            for (dimension, exponent) in [("n_occ", occupied), ("n_virt", virtual_)] {
                match exponent {
                    0 => (),
                    1 => factors.push(dimension.to_owned()),
                    _ => factors.push(format!("{dimension}^{exponent}")),
                }
            }
            factors.join(" × ")
        })
        .collect::<Vec<_>>()
        .join(" + ")
}
