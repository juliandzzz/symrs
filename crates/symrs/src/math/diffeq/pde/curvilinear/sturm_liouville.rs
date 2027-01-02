//! Extraction and coefficient-wise certification of the separated equations.

use std::collections::{BTreeMap, BTreeSet};

use symrs_core::check_cancelled;

use super::{
    ChartPde, OrthogonalChart, PdeAnalysisError, neg, normal_form, reduce, second_derivative, zero,
};
use crate::{DomainCondition, Expr, ExprView, Symbol, differentiate};

/// One spatial equation `−(p X′)′ + q X = λ w X` on the chart interior.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SturmLiouville {
    pub coordinate: Symbol,
    pub p: Expr,
    pub q: Expr,
    pub weight: Expr,
    pub eigenvalue: Expr,
}

/// A product reduction whose differential and zeroth-order coefficients
/// reconstruct the original equation identically, without dividing by the solution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProductSeparation {
    spatial: Vec<SturmLiouville>,
    eigenvalue: Expr,
    temporal: Option<(Symbol, u8, Expr)>,
    conditions: Vec<DomainCondition>,
}

impl OrthogonalChart {
    /// Separates a product of Cartesian or iteratively warped factors. For Laplace
    /// and Helmholtz supply n−1 constants in coordinate order, omitting the first
    /// unwarped axis. For evolution equations prepend the total spatial eigenvalue.
    /// Thus on a cylinder the constants are `[m², k_z²]`; on a sphere in R³
    /// they are `[ℓ(ℓ+1), m²]`. Other charts may use `certify_separation`.
    pub fn separate(
        &self,
        equation: &ChartPde,
        constants: &[Expr],
    ) -> Result<ProductSeparation, PdeAnalysisError> {
        let (total, constants) = match equation {
            ChartPde::Laplace => (Expr::integer(0), constants),
            ChartPde::Helmholtz { eigenvalue } => (eigenvalue.clone(), constants),
            _ => {
                let (total, rest) = constants
                    .split_first()
                    .ok_or(PdeAnalysisError::Unsupported("missing spatial eigenvalue"))?;
                (total.clone(), rest)
            }
        };
        if constants.len() != self.variables.len() - 1 {
            return Err(PdeAnalysisError::Unsupported(
                "expected one separation constant per remaining coordinate",
            ));
        }
        let spatial = extract(&self.variables, &self.scale_factors, &total, constants)?;
        self.certify_separation(equation, total, spatial)
    }

    /// Checks user-supplied separated equations even for non-product scale factors.
    /// Each row must be univariate. Its leading coefficient is required nonzero
    /// on the regular chart, just like the scale factors.
    pub fn certify_separation(
        &self,
        equation: &ChartPde,
        total: Expr,
        spatial: Vec<SturmLiouville>,
    ) -> Result<ProductSeparation, PdeAnalysisError> {
        self.validate(equation)?;
        if spatial.len() != self.variables.len() {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        let mut conditions = BTreeSet::new();
        let mut require_zero = |expr: Expr, message| -> Result<(), PdeAnalysisError> {
            let residual = reduce(expr)?;
            if !zero(&residual) {
                return Err(PdeAnalysisError::VerificationFailed(message));
            }
            conditions.extend(residual.domain_conditions().iter().cloned());
            Ok(())
        };
        let temporal = match equation {
            ChartPde::Laplace => {
                require_zero(total.clone(), "Laplace spatial eigenvalue")?;
                None
            }
            ChartPde::Helmholtz { eigenvalue } => {
                require_zero(
                    Expr::add([total.clone(), neg(eigenvalue.clone())]),
                    "Helmholtz spatial eigenvalue",
                )?;
                None
            }
            ChartPde::Wave { time, speed } => Some((
                time.clone(),
                2,
                Expr::mul([Expr::pow(speed.clone(), 2)?, total.clone()]),
            )),
            ChartPde::Diffusion { time, diffusivity } => Some((
                time.clone(),
                1,
                Expr::mul([diffusivity.clone(), total.clone()]),
            )),
        };
        let variables = self
            .variables
            .iter()
            .chain(temporal.iter().map(|(time, _, _)| time))
            .collect::<BTreeSet<_>>();
        check_dependencies(&total, &variables, None)?;
        let volume = Expr::mul(self.scale_factors.iter().cloned());
        let mut potential = vec![neg(total.clone())];
        for ((x, h), row) in self.variables.iter().zip(&self.scale_factors).zip(&spatial) {
            check_cancelled()?;
            if x != &row.coordinate || zero(&row.p) || zero(&row.weight) {
                return Err(PdeAnalysisError::InvalidCoordinates);
            }
            for coefficient in [&row.p, &row.q, &row.weight] {
                check_dependencies(coefficient, &variables, Some(x))?;
            }
            check_dependencies(&row.eigenvalue, &variables, None)?;
            // Cross-multiply ∂ᵢ log pᵢ = ∂ᵢ log(H / hᵢ²) to avoid spurious poles.
            let p = &row.p;
            require_zero(
                Expr::add([
                    Expr::mul([differentiate(p, x)?, volume.clone(), h.clone()]),
                    neg(Expr::mul([
                        p.clone(),
                        differentiate(&volume, x)?,
                        h.clone(),
                    ])),
                    Expr::mul([
                        Expr::integer(2),
                        p.clone(),
                        volume.clone(),
                        differentiate(h, x)?,
                    ]),
                ]),
                "Sturm–Liouville first derivative",
            )?;
            potential.push(Expr::mul([
                row.potential(&row.eigenvalue),
                Expr::pow(p.clone(), -1)?,
                Expr::pow(h.clone(), -2)?,
            ]));
        }
        require_zero(
            Expr::add(potential),
            "separation constants do not reconstruct the PDE",
        )?;
        if let Some((_, _, multiplier)) = &temporal {
            conditions.extend(multiplier.domain_conditions().iter().cloned());
        }
        Ok(ProductSeparation {
            spatial,
            eigenvalue: total,
            temporal,
            conditions: conditions.into_iter().collect(),
        })
    }
}

impl ProductSeparation {
    /// Equations in the original chart order.
    pub fn spatial(&self) -> &[SturmLiouville] {
        &self.spatial
    }

    /// The common eigenvalue of `−Δ`.
    pub fn eigenvalue(&self) -> &Expr {
        &self.eigenvalue
    }

    /// Joint chart, coefficient and regularity restrictions of the proof.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.conditions
    }

    /// `(t, j, a)` represents `T⁽ʲ⁾ + a T = 0`.
    pub fn temporal(&self) -> Option<(&Symbol, u8, &Expr)> {
        self.temporal.as_ref().map(|(t, order, a)| (t, *order, a))
    }

    /// Evaluates each separated residual, taking the time factor last when present.
    pub fn factor_residuals(&self, factors: &[Expr]) -> Result<Vec<Expr>, PdeAnalysisError> {
        let variables = self
            .spatial
            .iter()
            .map(|row| &row.coordinate)
            .chain(self.temporal.iter().map(|(t, _, _)| t))
            .collect::<BTreeSet<_>>();
        if factors.len() != variables.len() {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        let mut residuals = Vec::with_capacity(factors.len());
        for (row, factor) in self.spatial.iter().zip(factors) {
            check_dependencies(factor, &variables, Some(&row.coordinate))?;
            residuals.push(row.residual(factor)?);
        }
        if let Some((time, order, multiplier)) = self.temporal() {
            let factor = &factors[self.spatial.len()];
            check_dependencies(factor, &variables, Some(time))?;
            let derivative = if order == 1 {
                differentiate(factor, time)?
            } else {
                second_derivative(factor, time)?
            };
            residuals.push(reduce(Expr::add([
                derivative,
                Expr::mul([multiplier.clone(), factor.clone()]),
            ]))?);
        }
        Ok(residuals)
    }
}

impl SturmLiouville {
    /// Evaluates `−(p X′)′ + (q − λ w) X`.
    pub fn residual(&self, factor: &Expr) -> Result<Expr, PdeAnalysisError> {
        self.residual_at(factor, &self.eigenvalue)
    }

    pub(super) fn residual_at(
        &self,
        factor: &Expr,
        eigenvalue: &Expr,
    ) -> Result<Expr, PdeAnalysisError> {
        check_cancelled()?;
        let x = &self.coordinate;
        let flux = Expr::mul([self.p.clone(), differentiate(factor, x)?]);
        reduce(neg(Expr::add([
            differentiate(&flux, x)?,
            Expr::mul([self.potential(eigenvalue), factor.clone()]),
        ])))
    }

    fn potential(&self, eigenvalue: &Expr) -> Expr {
        Expr::add([
            Expr::mul([eigenvalue.clone(), self.weight.clone()]),
            neg(self.q.clone()),
        ])
    }
}

fn check_dependencies(
    value: &Expr,
    variables: &BTreeSet<&Symbol>,
    allowed: Option<&Symbol>,
) -> Result<(), PdeAnalysisError> {
    check_cancelled()?;
    if value
        .free_symbols_iter()
        .any(|x| Some(x) != allowed && variables.contains(x))
    {
        return Err(PdeAnalysisError::InvalidCoordinates);
    }
    Ok(())
}

// Write hᵢ = bᵢ(xᵢ) ρᵢ, where each outer warp ρᵢ is either 1 or
// ρⱼ fᵢ(xⱼ). The latter contributes λᵢ / fᵢ² to its parent's potential.
fn extract(
    variables: &[Symbol],
    scales: &[Expr],
    total: &Expr,
    constants: &[Expr],
) -> Result<Vec<SturmLiouville>, PdeAnalysisError> {
    let axes: BTreeMap<_, _> = variables.iter().enumerate().map(|(i, x)| (x, i)).collect();
    let mut stretches = Vec::with_capacity(axes.len());
    let mut warps = Vec::with_capacity(axes.len());
    let mut densities = vec![Vec::new(); axes.len()];
    for (i, scale) in scales.iter().enumerate() {
        check_cancelled()?;
        let mut stretch = Vec::new();
        let mut warp = BTreeMap::<usize, Vec<Expr>>::new();
        // Restrictions belong to the joint chart, not to an arbitrary axis.
        // Certification above uses the original scales and collects those guards.
        let scale = scale.without_conditions();
        let factors = match scale.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(&scale),
        };
        for factor in factors {
            let mut ids = factor
                .free_symbols_iter()
                .filter_map(|x| axes.get(x).copied());
            let j = ids.next().unwrap_or(i);
            if ids.any(|k| k != j) {
                return Err(PdeAnalysisError::Unsupported(
                    "scale factor couples multiple coordinates",
                ));
            }
            if i == j {
                stretch.push(factor.clone());
            } else {
                warp.entry(j).or_default().push(factor.clone());
                densities[j].push(factor.clone());
            }
        }
        stretches.push(Expr::mul(stretch));
        warps.push(warp);
    }
    let root = warps
        .iter()
        .position(BTreeMap::is_empty)
        .ok_or(PdeAnalysisError::Unsupported("no unwarped coordinate"))?;
    let mut values = constants.to_vec();
    values.insert(root, total.clone());
    let mut potentials = vec![Vec::new(); axes.len()];
    let mut unwarped = vec![total.clone()];
    for (i, warp) in warps.iter().enumerate() {
        check_cancelled()?;
        if warp.is_empty() {
            if i != root {
                unwarped.push(neg(values[i].clone()));
            }
            continue;
        }
        let (&parent, factors) = warp
            .iter()
            .find(|&(j, _)| {
                let outer = &warps[*j];
                outer.len() == warp.len() - 1 && outer.iter().all(|(k, f)| warp.get(k) == Some(f))
            })
            .ok_or(PdeAnalysisError::Unsupported(
                "scale factors are not nested warps",
            ))?;
        potentials[parent].push(Expr::mul([
            values[i].clone(),
            Expr::pow(Expr::mul(factors.iter().cloned()), -2)?,
        ]));
    }
    values[root] = Expr::add(unwarped);
    let mut rows = Vec::with_capacity(axes.len());
    for (i, coordinate) in variables.iter().enumerate() {
        check_cancelled()?;
        let density = Expr::mul(densities[i].drain(..));
        let p = Expr::mul([density.clone(), Expr::pow(stretches[i].clone(), -1)?]);
        let weight = Expr::mul([density, stretches[i].clone()]);
        let q = normal_form(Expr::mul([
            weight.clone(),
            Expr::add(potentials[i].drain(..)),
        ]))?;
        rows.push(SturmLiouville {
            coordinate: coordinate.clone(),
            p,
            q,
            weight,
            eigenvalue: values[i].clone(),
        });
    }
    Ok(rows)
}
