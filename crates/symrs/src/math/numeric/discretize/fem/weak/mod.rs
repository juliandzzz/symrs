//! Symbolic Galerkin forms on oriented affine simplices in one to three dimensions.
//! Local unknowns are node-major, component-minor. P2 edge nodes follow the
//! vertices in lexicographic *local* vertex-pair order.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_core::{DomainCondition, Expr, Symbol, check_cancelled, traversal::substitute_symbols};

use super::{FemError, SymbolicExprMatrix, check_dimension, rational};

/// Nodal polynomial degree on the unit simplex (`0 ≤ x_i`, `Σ x_i ≤ 1`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Lagrange {
    P1,
    P2,
}

/// One point of a signed simplex cubature. Weights include the reference volume.
#[derive(Clone, Debug)]
pub struct QuadraturePoint {
    pub barycentric: Vec<BigRational>,
    pub weight: BigRational,
}

/// A component of the test or trial field, or its physical partial derivative.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Field {
    Value(usize),
    Partial(usize, usize),
}

/// `a(v,u) = ∫ Σ c(x) T(v) U(u)`, `ℓ(v) = ∫ Σ f(x) T(v)`.
/// Each bilinear tuple is `(test, trial, coefficient)`; each linear tuple is
/// `(test, coefficient)`. Symbols other than physical coordinates are parameters.
#[derive(Clone, Debug)]
pub struct WeakForm {
    pub components: usize,
    pub bilinear: Vec<(Field, Field, Expr)>,
    pub linear: Vec<(Field, Expr)>,
}

/// Nonzero local entries of `r(u) = J u − b`, in row-major order. Guarded
/// zeros are retained so compiling the sparse outputs cannot lose a condition.
#[derive(Clone, Debug)]
pub struct ElementTensor {
    /// Absolute Jacobian determinant (physical volume times `dimension!`).
    pub measure: Expr,
    pub jacobian: Vec<(usize, usize, Expr)>,
    pub load: Vec<(usize, Expr)>,
}

impl WeakForm {
    /// Integrate on an arbitrary affine segment, triangle or tetrahedron.
    /// Vertices may be exact rational points or symbolic real parameters.
    /// Uses exact rational quadrature of precision 3 (P1) or 5 (P2), so
    /// stiffness and mass with affine coefficients are integrated exactly.
    /// General expressions produce the symbolic **quadrature approximation**.
    pub fn element(
        &self,
        order: Lagrange,
        coordinates: &[Symbol],
        vertices: &[Vec<Expr>],
    ) -> Result<ElementTensor, FemError> {
        check_cancelled()?;
        let dimension = coordinates.len();
        let nodes = order.node_pairs(dimension)?;
        if coordinates.iter().collect::<BTreeSet<_>>().len() != dimension {
            return Err(FemError::DuplicateCoordinate);
        }
        if self.components == 0 || nodes.len().checked_mul(self.components).is_none() {
            return Err(FemError::InvalidComponents);
        }
        let (measure, gradients) = affine_geometry(vertices, dimension)?;
        let points = order.quadrature(dimension)?;
        let basis = Basis::new(order, &nodes, &points, &gradients);
        let rule = PhysicalRule::new(coordinates, vertices, &points);
        let block = |field: Field| basis.block(field, self.components);
        let mut matrix = BTreeMap::<_, Vec<Expr>>::new();
        let mut load = BTreeMap::<_, Vec<Expr>>::new();
        for (test, trial, coefficient) in &self.bilinear {
            check_cancelled()?;
            let weights = rule.weighted(coefficient)?;
            let columns = block(*trial)?;
            for (row, left) in block(*test)? {
                for &(col, right) in &columns {
                    matrix
                        .entry((row, col))
                        .or_default()
                        .push(contract(&weights, left, right));
                }
            }
        }
        let unit = [Factor::unit(points.len())];
        for (test, coefficient) in &self.linear {
            check_cancelled()?;
            let weights = rule.weighted(coefficient)?;
            for (row, left) in block(*test)? {
                load.entry(row)
                    .or_default()
                    .push(contract(&weights, left, &unit));
            }
        }
        let integrate = |terms| {
            let value = &measure * Expr::add(terms);
            (!value.is_zero() || !value.domain_conditions().is_empty()).then_some(value)
        };
        let jacobian = matrix
            .into_iter()
            .filter_map(|((i, j), terms)| integrate(terms).map(|v| (i, j, v)))
            .collect();
        let load = load
            .into_iter()
            .filter_map(|(i, terms)| integrate(terms).map(|v| (i, v)))
            .collect();
        Ok(ElementTensor {
            measure,
            jacobian,
            load,
        })
    }
}

impl Lagrange {
    /// A vertex `i` maps to `(i,i)`; an edge midpoint maps to `(i,j)`, `i < j`.
    pub fn node_pairs(self, dimension: usize) -> Result<Vec<(usize, usize)>, FemError> {
        validate_dimension(dimension)?;
        let mut nodes: Vec<_> = (0..=dimension).map(|i| (i, i)).collect();
        if self == Self::P2 {
            nodes.extend((0..dimension).flat_map(|i| (i + 1..=dimension).map(move |j| (i, j))));
        }
        Ok(nodes)
    }

    /// Grundmann–Möller rules of degree `2s + 1`, with `s` the basis degree.
    pub fn quadrature(self, dimension: usize) -> Result<Vec<QuadraturePoint>, FemError> {
        validate_dimension(dimension)?;
        let s = match self {
            Self::P1 => 1,
            Self::P2 => 2,
        };
        let precision = 2 * s + 1;
        let factorial = |n: usize| (1..=n).product::<usize>();
        let mut points = Vec::new();
        for i in 0..=s {
            let d = dimension + precision - 2 * i;
            let denominator = (1 << (2 * s)) * factorial(i) * factorial(dimension + precision - i);
            let mut weight = BigRational::new(d.pow(precision as u32).into(), denominator.into());
            if i % 2 != 0 {
                weight = -weight;
            }
            // Weak compositions of s-i (0, 1 or 2) index this symmetric orbit.
            let pairs: Vec<_> = match s - i {
                0 => vec![(None, None)],
                1 => (0..=dimension).map(|a| (Some(a), None)).collect(),
                _ => (0..=dimension)
                    .flat_map(|a| (a..=dimension).map(move |b| (Some(a), Some(b))))
                    .collect(),
            };
            for (a, b) in pairs {
                let barycentric = (0..=dimension)
                    .map(|j| {
                        let count = usize::from(a == Some(j)) + usize::from(b == Some(j));
                        BigRational::new((2 * count + 1).into(), d.into())
                    })
                    .collect();
                points.push(QuadraturePoint {
                    barycentric,
                    weight: weight.clone(),
                });
            }
        }
        Ok(points)
    }
}

fn validate_dimension(dimension: usize) -> Result<(), FemError> {
    if (1..=3).contains(&dimension) {
        Ok(())
    } else {
        Err(FemError::SimplexDimension)
    }
}

fn affine_geometry(
    vertices: &[Vec<Expr>],
    dimension: usize,
) -> Result<(Expr, Vec<Vec<Expr>>), FemError> {
    check_dimension("simplex vertices", dimension + 1, vertices.len())?;
    for vertex in vertices {
        check_dimension("vertex coordinates", dimension, vertex.len())?;
    }
    let edges = vertices[1..]
        .iter()
        .map(|vertex| {
            vertex
                .iter()
                .zip(&vertices[0])
                .map(|(x, o)| x - o)
                .collect()
        })
        .collect();
    let jacobian_transpose = SymbolicExprMatrix::from_rows(edges)?;
    let det = jacobian_transpose.determinant()?;
    if det.is_zero() {
        return Err(FemError::SingularMap);
    }
    let measure = match det.as_rational() {
        Some(q) => Expr::from_normalized_rational(q.abs())
            .with_conditions(det.domain_conditions().iter().cloned()),
        None => crate::abs(&det).with_domain_condition(DomainCondition::NonZero(det.clone())),
    };
    let adj = jacobian_transpose.adjugate()?;
    let mut gradients = vec![vec![Expr::integer(0); dimension]; dimension + 1];
    for (axis, i, value) in adj.iter_stored() {
        let derivative = value.div(&det)?;
        gradients[0][axis] -= &derivative;
        gradients[i + 1][axis] = derivative;
    }
    Ok((measure, gradients))
}

struct PhysicalRule {
    samples: Vec<(Expr, HashMap<Symbol, Expr>)>,
}

impl PhysicalRule {
    fn new(coordinates: &[Symbol], vertices: &[Vec<Expr>], points: &[QuadraturePoint]) -> Self {
        let samples = points
            .iter()
            .map(|point| {
                let position = coordinates
                    .iter()
                    .enumerate()
                    .map(|(axis, name)| {
                        let x = point
                            .barycentric
                            .iter()
                            .zip(vertices)
                            .map(|(lambda, vertex)| {
                                Expr::from_normalized_rational(lambda.clone()) * &vertex[axis]
                            })
                            .sum();
                        (name.clone(), x)
                    })
                    .collect();
                (
                    Expr::from_normalized_rational(point.weight.clone()),
                    position,
                )
            })
            .collect();
        Self { samples }
    }

    fn weighted(&self, coefficient: &Expr) -> Result<Vec<Expr>, FemError> {
        self.samples
            .iter()
            .map(|(weight, position)| {
                let c = substitute_symbols(coefficient, position, |name, args| {
                    Ok(Expr::apply(name, args))
                })?;
                Ok(weight * c)
            })
            .collect()
    }
}

// Keep the geometry out of the quadrature sum: on affine cells each physical
// derivative is a linear combination of at most two reference factors.
struct Factor {
    metric: Expr,
    samples: Vec<BigRational>,
}

impl Factor {
    fn unit(count: usize) -> Self {
        Self {
            metric: Expr::integer(1),
            samples: vec![BigRational::one(); count],
        }
    }
}

struct Basis {
    // First block: values. Remaining blocks: one per physical derivative.
    blocks: Vec<Vec<Vec<Factor>>>,
}

impl Basis {
    fn new(
        order: Lagrange,
        nodes: &[(usize, usize)],
        points: &[QuadraturePoint],
        gradients: &[Vec<Expr>],
    ) -> Self {
        let values = nodes
            .iter()
            .map(|&(i, j)| {
                let samples = points
                    .iter()
                    .map(|point| {
                        let lambda = &point.barycentric;
                        match order {
                            Lagrange::P1 => lambda[i].clone(),
                            Lagrange::P2 if i == j => {
                                &lambda[i] * (rational(2, 1) * &lambda[i] - BigRational::one())
                            }
                            Lagrange::P2 => rational(4, 1) * &lambda[i] * &lambda[j],
                        }
                    })
                    .collect();
                vec![Factor {
                    metric: Expr::integer(1),
                    samples,
                }]
            })
            .collect();
        let mut blocks = vec![values];
        for (axis, _) in gradients[0].iter().enumerate() {
            let partial = |i: usize, j: usize| {
                let samples = points
                    .iter()
                    .map(|p| match order {
                        Lagrange::P1 => BigRational::one(),
                        Lagrange::P2 => {
                            rational(4, 1) * &p.barycentric[j] - rational(i32::from(i == j), 1)
                        }
                    })
                    .collect();
                Factor {
                    metric: gradients[i][axis].clone(),
                    samples,
                }
            };
            blocks.push(
                nodes
                    .iter()
                    .map(|&(i, j)| {
                        if i == j {
                            vec![partial(i, j)]
                        } else {
                            vec![partial(i, j), partial(j, i)]
                        }
                    })
                    .collect(),
            );
        }
        Self { blocks }
    }

    fn block(&self, field: Field, components: usize) -> Result<Vec<(usize, &[Factor])>, FemError> {
        let (component, index) = match field {
            Field::Value(c) => (c, 0),
            Field::Partial(c, axis) if axis < self.blocks.len() - 1 => (c, axis + 1),
            _ => return Err(FemError::InvalidField),
        };
        if component >= components {
            return Err(FemError::InvalidField);
        }
        Ok(self.blocks[index]
            .iter()
            .enumerate()
            .map(|(node, factors)| (node * components + component, factors.as_slice()))
            .collect())
    }
}

fn contract(weights: &[Expr], left: &[Factor], right: &[Factor]) -> Expr {
    Expr::add(left.iter().flat_map(|a| {
        right.iter().map(move |b| {
            let moment = Expr::add(
                weights
                    .iter()
                    .zip(&a.samples)
                    .zip(&b.samples)
                    .map(|((w, x), y)| w * Expr::from_normalized_rational(x * y)),
            );
            Expr::mul([a.metric.clone(), b.metric.clone(), moment])
        })
    }))
}

#[cfg(test)]
mod tests;
