//! Cartan’s torsion-free metric connection in an orthonormal coframe.

use num_traits::Zero;
use symrs::Expr;

use super::{DifferentialForm, FormError, inverse_components, signed};
use crate::GeometryError;
use crate::metric::MetricTensor;
use crate::scalar::{normalize, scale};

/// The squared length of one member of a pseudo-orthonormal frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameSign {
    Positive,
    Negative,
}

/// An ordered pseudo-orthonormal coframe, with its torsion-free metric connection.
///
/// Connection and curvature forms have a raised first index and a lowered
/// second index. They use `dθᵃ + ωᵃₑ ∧ θᵉ = 0` and `Ω = dω + ω ∧ ω`.
#[derive(Clone, Debug)]
pub struct OrthonormalFrame {
    coframe: Vec<(FrameSign, DifferentialForm)>,
    dual: Vec<Vec<Expr>>,
    connection: Vec<Vec<DifferentialForm>>,
}

impl OrthonormalFrame {
    /// Certifies `g = Σₐ εₐ θᵃ ⊗ θᵃ` before constructing the connection.
    ///
    /// Signs are attached to individual coframe elements in the supplied order.
    /// A metric residual that does not normalize to exact zero is rejected.
    pub fn new(
        metric: &MetricTensor,
        coframe: Vec<(FrameSign, DifferentialForm)>,
    ) -> Result<Self, FormError> {
        let components = coframe_components(metric, &coframe)?;
        certify_metric(metric, &coframe, &components)?;
        let dual = dual_components(metric, &coframe, &components)?;
        let connection = spin_connection(metric, &coframe, &dual)?;
        Ok(Self {
            coframe,
            dual,
            connection,
        })
    }

    /// The signed coframe in its declared order.
    pub fn signed_coframe(&self) -> &[(FrameSign, DifferentialForm)] {
        &self.coframe
    }

    /// Returns the indexed orthonormal one-form.
    pub fn coframe(&self, index: usize) -> Result<&DifferentialForm, FormError> {
        self.check_index(index)?;
        Ok(&self.coframe[index].1)
    }

    /// Returns the connection one-form `ωᵃ_b`.
    pub fn spin_connection(&self, a: usize, b: usize) -> Result<&DifferentialForm, FormError> {
        self.check_index(a)?;
        self.check_index(b)?;
        Ok(&self.connection[a][b])
    }

    /// Computes the curvature two-form `Ωᵃ_b` by Cartan’s second equation.
    pub fn curvature_form(&self, a: usize, b: usize) -> Result<DifferentialForm, FormError> {
        let mut curvature = self.spin_connection(a, b)?.exterior_derivative()?;
        for c in 0..self.coframe.len() {
            curvature = curvature.add(&self.connection[a][c].wedge(&self.connection[c][b])?)?;
        }
        Ok(curvature)
    }

    /// Computes Gaussian curvature on a two-dimensional (possibly indefinite) chart.
    pub fn gaussian_curvature(&self) -> Result<Expr, FormError> {
        let [_, (sign, _)] = self.coframe.as_slice() else {
            return Err(FormError::GaussianDimension(self.coframe.len()));
        };
        let curvature = self.curvature_form(0, 1)?;
        Ok(normalize(signed(
            curvature.evaluate_two(&self.dual[0], &self.dual[1]),
            sign.is_negative(),
        ))?)
    }

    fn check_index(&self, index: usize) -> Result<(), FormError> {
        let dimension = self.coframe.len();
        if index >= dimension {
            return Err(GeometryError::Index { index, dimension }.into());
        }
        Ok(())
    }
}

impl FrameSign {
    fn is_negative(self) -> bool {
        self == Self::Negative
    }
}

fn coframe_components(
    metric: &MetricTensor,
    coframe: &[(FrameSign, DifferentialForm)],
) -> Result<Vec<Vec<Expr>>, FormError> {
    let expected = metric.dimension();
    if coframe.len() != expected {
        return Err(GeometryError::Shape {
            expected,
            actual: coframe.len(),
        }
        .into());
    }
    coframe
        .iter()
        .enumerate()
        .map(|(index, (_, form))| {
            metric.require_chart(form.chart())?;
            if form.degree() != 1 {
                return Err(FormError::CoframeDegree {
                    index,
                    actual: form.degree(),
                });
            }
            (0..expected)
                .map(|axis| form.coefficient(&[axis]))
                .collect()
        })
        .collect()
}

fn certify_metric(
    metric: &MetricTensor,
    coframe: &[(FrameSign, DifferentialForm)],
    components: &[Vec<Expr>],
) -> Result<(), FormError> {
    for row in 0..coframe.len() {
        for column in row..coframe.len() {
            let reconstructed = coframe
                .iter()
                .zip(components)
                .map(|((sign, _), component)| {
                    signed(
                        Expr::mul([component[row].clone(), component[column].clone()]),
                        sign.is_negative(),
                    )
                });
            let actual = metric.component(row, column)?;
            let residual = normalize(Expr::add(reconstructed.chain([signed(actual, true)])))?;
            if !residual.as_rational().is_some_and(Zero::is_zero) {
                return Err(FormError::CoframeMetricMismatch { row, column });
            }
        }
    }
    Ok(())
}

fn dual_components(
    metric: &MetricTensor,
    coframe: &[(FrameSign, DifferentialForm)],
    components: &[Vec<Expr>],
) -> Result<Vec<Vec<Expr>>, FormError> {
    let inverse = inverse_components(metric)?;
    coframe
        .iter()
        .zip(components)
        .map(|((sign, _), covector)| {
            inverse
                .iter()
                .map(|row| {
                    let component = Expr::add(
                        row.iter()
                            .zip(covector)
                            .map(|(g, theta)| Expr::mul([g.clone(), theta.clone()])),
                    );
                    Ok(normalize(signed(component, sign.is_negative()))?)
                })
                .collect()
        })
        .collect()
}

fn spin_connection(
    metric: &MetricTensor,
    coframe: &[(FrameSign, DifferentialForm)],
    dual: &[Vec<Expr>],
) -> Result<Vec<Vec<DifferentialForm>>, FormError> {
    let n = coframe.len();
    let derivatives = coframe_derivatives(coframe, dual)?;
    let reference = &coframe[0].1;
    let chart = reference.chart();
    let mut domain = reference.metric_accumulator(metric);
    for (_, form) in coframe {
        domain.include_form_domain(form);
    }
    for component in dual
        .iter()
        .flatten()
        .chain(derivatives.iter().flatten().flatten())
    {
        domain.include(component.domain_conditions());
    }
    let zero = domain.finish(chart.clone(), 1)?;
    let mut connection = vec![vec![zero.clone(); n]; n];
    for a in 0..n {
        for b in a + 1..n {
            let coefficients = koszul_coefficients(coframe, &derivatives, a, b);
            let mut terms = zero.accumulator();
            for ((_, theta), coefficient) in coframe.iter().zip(coefficients) {
                terms.push_scaled_form(theta, &coefficient);
            }
            let omega = terms.finish(chart.clone(), 1)?;
            let odd = coframe[a].0 == coframe[b].0;
            connection[b][a] = omega.clone().with_sign(odd);
            connection[a][b] = omega;
        }
    }
    Ok(connection)
}

fn coframe_derivatives(
    coframe: &[(FrameSign, DifferentialForm)],
    dual: &[Vec<Expr>],
) -> Result<Vec<Vec<Vec<Expr>>>, FormError> {
    coframe
        .iter()
        .map(|(_, theta)| {
            let dtheta = theta.exterior_derivative()?;
            Ok(dual
                .iter()
                .map(|left| {
                    dual.iter()
                        .map(|right| dtheta.evaluate_two(left, right))
                        .collect()
                })
                .collect())
        })
        .collect()
}

fn koszul_coefficients(
    coframe: &[(FrameSign, DifferentialForm)],
    derivatives: &[Vec<Vec<Expr>>],
    a: usize,
    b: usize,
) -> impl Iterator<Item = Expr> {
    let sign_a = coframe[a].0;
    let sign_b = coframe[b].0;
    coframe.iter().enumerate().map(move |(c, (sign_c, _))| {
        // dθᵃ(e_b, e_c) = −θᵃ([e_b, e_c]); raise the output index with εₐ.
        scale(
            Expr::add([
                derivatives[a][b][c].clone(),
                signed(derivatives[c][a][b].clone(), sign_a == *sign_c),
                signed(derivatives[b][c][a].clone(), sign_a != sign_b),
            ]),
            1,
            2,
        )
    })
}
