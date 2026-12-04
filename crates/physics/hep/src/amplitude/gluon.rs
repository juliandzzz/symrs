//! Correlated Lorentz and color kernels for Yang–Mills tree diagrams.

use std::collections::{BTreeMap, HashMap};

use symrs_core::{Expr, substitute};

use super::diagram::{Diagram, LineRef};
use super::{AmplitudeError, AmplitudeOptions, chain, reduce, vertex};
use crate::color::{ColorError, ColorExpr};
use crate::index::{Dimensions, Index, IndexSpace};
use crate::kinematics::Momentum;
use crate::model::{ColorRepresentation, Particle, Spin};
use crate::tensor::TensorExpr;

#[derive(Clone)]
struct Kernel {
    lorentz: TensorExpr,
    color: ColorExpr,
}

impl Kernel {
    fn product(&self, other: &Self) -> Self {
        Self {
            lorentz: self.lorentz.mul(&other.lorentz),
            color: self.color.mul(&other.color),
        }
    }
}

fn massless_adjoint(p: &Particle) -> bool {
    p.spin == Spin::Vector && p.color == ColorRepresentation::Adjoint && p.mass == Expr::integer(0)
}

pub(super) fn applies(diagram: &Diagram<'_>) -> bool {
    let gluons = diagram
        .legs
        .iter()
        .filter(|leg| massless_adjoint(&leg.particle))
        .count();
    (gluons > 0 && gluons == diagram.legs.len())
        || (gluons == 2
            && diagram.legs.len() == 4
            && diagram.fermion_lines.len() == 1
            && diagram
                .legs
                .iter()
                .all(|leg| massless_adjoint(&leg.particle) || fundamental_quark(&leg.particle)))
}

fn fundamental_quark(particle: &Particle) -> bool {
    particle.spin == Spin::Fermion
        && matches!(
            particle.color,
            ColorRepresentation::Fundamental | ColorRepresentation::AntiFundamental
        )
}

pub(super) fn interference(
    left: &Diagram<'_>,
    right: &Diagram<'_>,
    options: &AmplitudeOptions,
) -> Result<Expr, AmplitudeError> {
    let mut flows = BTreeMap::new();
    let (left_prefactor, left_kernels) = assemble(left, "L", &options.dimensions, &mut flows)?;
    let (right_prefactor, right_kernels) = assemble(right, "R", &options.dimensions, &mut flows)?;
    let mut prefactors = vec![left_prefactor, right_prefactor];
    let gluons: Vec<_> = left
        .legs
        .iter()
        .enumerate()
        .filter_map(|(i, leg)| massless_adjoint(&leg.particle).then_some(i))
        .collect();
    let mut projectors = Vec::new();
    for (index, &leg) in gluons.iter().enumerate() {
        let reference = if gluons.len().is_multiple_of(2) {
            index ^ 1
        } else {
            (index + 1) % gluons.len()
        };
        let (normalization, projector) = axial_projector(leg, gluons[reference])?;
        prefactors.push(normalization);
        projectors.push(projector);
    }
    let spin_trace = match (
        left.fermion_lines.as_slice(),
        right.fermion_lines.as_slice(),
    ) {
        ([], []) => TensorExpr::one(),
        ([a], [b]) if a.key() == b.key() => chain::fermion_line_trace(left, right, a, b, options)?,
        _ => {
            return Err(AmplitudeError::InconsistentDiagram(
                "mismatched QCD fermion lines".to_owned(),
            ));
        }
    };
    let colors = Dimensions::symbolic();
    let specialize_nc = HashMap::from([(
        Expr::symbol("Nc"),
        options.dimensions.dimension(IndexSpace::ColorFund),
    )]);
    let mut result = Vec::new();
    for a in &left_kernels {
        for b in &right_kernels {
            let color = a
                .color
                .mul(&b.color)
                .contract(&colors)
                .map_err(color_error)?
                .scalar_value()
                .ok_or(AmplitudeError::FreeIndices)?;
            if color == Expr::integer(0) {
                continue;
            }
            let mut tensor = a
                .lorentz
                .mul(&b.lorentz)
                .mul(&spin_trace)
                .contract(&options.dimensions)?;
            for projector in &projectors {
                tensor = tensor.mul(projector).contract(&options.dimensions)?;
            }
            let lorentz = tensor.scalar_value().ok_or(AmplitudeError::FreeIndices)?;
            result.push(Expr::mul([substitute(&color, &specialize_nc)?, lorentz]));
        }
    }
    prefactors.push(Expr::add(result));
    reduce::reduce_expression(left.process, &Expr::mul(prefactors), &flows)
}

fn assemble(
    diagram: &Diagram<'_>,
    side: &str,
    dimensions: &Dimensions,
    flows: &mut BTreeMap<String, Vec<(usize, i32)>>,
) -> Result<(Expr, Vec<Kernel>), AmplitudeError> {
    let mut coefficient =
        Expr::mul((0..diagram.vertices.len()).map(|vertex| diagram.rule(vertex).coupling.clone()));
    let mut kernels = vec![Kernel {
        lorentz: TensorExpr::one(),
        color: quark_color(diagram, side)?,
    }];
    for (vertex_index, vertex) in diagram.vertices.iter().enumerate() {
        let rule = diagram.rule(vertex_index);
        let lines: Vec<_> = vertex
            .lines
            .iter()
            .map(|line| match *line {
                LineRef::External(external) => Slot {
                    lorentz: Index::lorentz_down(format!("{side}x{external}")),
                    color: Index::color_adj(format!("x{external}")),
                    momentum: Momentum::new(format!("k{external}")),
                    sign: diagram.legs[external].sign,
                },
                LineRef::Internal(internal) => {
                    let from = diagram.edges[internal].from.0 == vertex_index;
                    let endpoint = if from { 'a' } else { 'b' };
                    Slot {
                        lorentz: Index::lorentz_down(format!("{side}e{internal}{endpoint}")),
                        color: Index::color_adj(format!("{side}g{internal}")),
                        momentum: Momentum::new(format!("q{side}{internal}")),
                        sign: if from { -1 } else { 1 },
                    }
                }
            })
            .collect();
        let rules = match (
            rule.lorentz_factor.as_symbol().map(|s| s.name()),
            rule.color_factor.as_symbol().map(|s| s.name()),
            lines.as_slice(),
        ) {
            (Some("gamma"), Some("generator"), [_, _, _]) if !diagram.fermion_lines.is_empty() => {
                continue;
            }
            (Some("vector3"), Some("structure_constant"), [a, b, c]) => {
                let mut kernel = cubic([a, b, c])?;
                if !diagram.fermion_lines.is_empty() {
                    kernel.color = ColorExpr::scalar(Expr::integer(1));
                }
                vec![kernel]
            }
            (Some("yang_mills4"), Some("yang_mills4_color"), [a, b, c, d]) => {
                quartic([a, b, c, d], format!("{side}contact{vertex_index}"))?
            }
            _ => {
                return Err(AmplitudeError::UnsupportedLorentz(
                    rule.lorentz_factor.to_string(),
                ));
            }
        };
        kernels = kernels
            .iter()
            .flat_map(|current| rules.iter().map(move |next| current.product(next)))
            .collect();
    }
    for (internal, edge) in diagram.edges.iter().enumerate() {
        let momentum = format!("q{side}{internal}");
        flows.insert(
            momentum.clone(),
            edge.flow.iter().map(|(&l, &c)| (l, c)).collect(),
        );
        let denominator = reduce::substitute_propagator_momentum(
            &edge.particle.propagator_denominator,
            &momentum,
        )?;
        coefficient *= Expr::pow(denominator, -1)?;
        if fundamental_quark(&edge.particle) {
            continue;
        }
        if !massless_adjoint(&edge.particle) {
            return Err(AmplitudeError::UnsupportedPolarization(
                edge.particle.name.clone(),
            ));
        }
        coefficient *= -1;
        let link = TensorExpr::metric(
            Index::lorentz(format!("{side}e{internal}a")),
            Index::lorentz(format!("{side}e{internal}b")),
        )?;
        for kernel in &mut kernels {
            kernel.lorentz = kernel.lorentz.mul(&link).contract(dimensions)?;
        }
    }
    Ok((coefficient, kernels))
}

fn quark_color(diagram: &Diagram<'_>, side: &str) -> Result<ColorExpr, AmplitudeError> {
    let Some(line) = diagram.fermion_lines.first() else {
        return Ok(ColorExpr::scalar(Expr::integer(1)));
    };
    let mut words = vec![(Vec::new(), 1)];
    for &vertex in line.vertices.iter().rev() {
        let slot = vertex::gamma_vector_slot(diagram.model(), diagram.rule(vertex))?;
        match diagram.vertices[vertex].lines[slot] {
            LineRef::External(gluon) => {
                for (word, _) in &mut words {
                    word.push(gluon);
                }
            }
            LineRef::Internal(gluon) => {
                let edge = &diagram.edges[gluon];
                let (root, root_slot) = if edge.from.0 == vertex {
                    edge.to
                } else {
                    edge.from
                };
                let [a, b, c] = diagram.vertices[root].lines.as_slice() else {
                    return Err(AmplitudeError::UnsupportedColor(
                        "a quark current needs a three-gluon vertex".to_owned(),
                    ));
                };
                let [LineRef::External(a), LineRef::External(b)] = [
                    [a, b, c][(root_slot + 1) % 3],
                    [a, b, c][(root_slot + 2) % 3],
                ] else {
                    return Err(AmplitudeError::UnsupportedColor(
                        "a quark current needs two external gluons".to_owned(),
                    ));
                };
                // The quark-current convention gives −i f^{abc} T^c = [T^b,T^a].
                words = words
                    .into_iter()
                    .flat_map(|(mut word, sign)| {
                        let mut reversed = word.clone();
                        word.extend([*a, *b]);
                        reversed.extend([*b, *a]);
                        [(word, -sign), (reversed, sign)]
                    })
                    .collect();
            }
        }
    }
    let mut result = ColorExpr::zero();
    let (row, col) = if side == "L" {
        (line.left_leg, line.right_leg)
    } else {
        (line.right_leg, line.left_leg)
    };
    for (mut word, sign) in words {
        if side == "R" {
            word.reverse();
        }
        let mut term = ColorExpr::scalar(Expr::integer(sign));
        let mut from = Index::color_fund(format!("q{row}"));
        for (i, &gluon) in word.iter().enumerate() {
            let to = if i + 1 == word.len() {
                Index::color_fund(format!("q{col}"))
            } else {
                Index::color_fund(format!("q{side}{i}"))
            };
            let generator =
                ColorExpr::generator(Index::color_adj(format!("x{gluon}")), from, to.clone())
                    .map_err(color_error)?;
            term = term.mul(&generator);
            from = to;
        }
        result = result.add(&term);
    }
    Ok(result)
}

struct Slot {
    lorentz: Index,
    color: Index,
    momentum: Momentum,
    sign: i32,
}

impl Slot {
    fn at(&self, index: &Index, orientation: i32) -> TensorExpr {
        TensorExpr::momentum(self.momentum.clone(), index.clone())
            .scale(Expr::integer(self.sign * orientation))
    }
}

fn cubic(lines: [&Slot; 3]) -> Result<Kernel, AmplitudeError> {
    let mut lorentz = TensorExpr::zero();
    for (a, b, c) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
        let [a, b, c] = [lines[a], lines[b], lines[c]];
        let metric = TensorExpr::metric(a.lorentz.clone(), b.lorentz.clone())?;
        let difference = a.at(&c.lorentz, 1).add(&b.at(&c.lorentz, -1));
        lorentz = lorentz.add(&metric.mul(&difference));
    }
    let [a, b, c] = lines;
    Ok(Kernel {
        lorentz,
        color: structure(a, b, &c.color)?,
    })
}

fn quartic(
    [a, b, c, d]: [&Slot; 4],
    internal_color: String,
) -> Result<Vec<Kernel>, AmplitudeError> {
    let internal_color = Index::color_adj(internal_color);
    let mut kernels = Vec::new();
    for [a, b, c, d] in [[a, b, c, d], [a, c, b, d], [a, d, b, c]] {
        let metric = |u: &Slot, v: &Slot| TensorExpr::metric(u.lorentz.clone(), v.lorentz.clone());
        // Stripping the common cubic-vertex phase supplies a minus sign per contact vertex.
        let lorentz = metric(a, d)?
            .mul(&metric(b, c)?)
            .add(&metric(a, c)?.mul(&metric(b, d)?).scale(Expr::integer(-1)));
        let color = structure(a, b, &internal_color)?.mul(&structure(c, d, &internal_color)?);
        kernels.push(Kernel { lorentz, color });
    }
    Ok(kernels)
}

fn structure(a: &Slot, b: &Slot, c: &Index) -> Result<ColorExpr, AmplitudeError> {
    ColorExpr::structure_constant(a.color.clone(), b.color.clone(), c.clone()).map_err(color_error)
}

fn color_error(error: ColorError) -> AmplitudeError {
    AmplitudeError::UnsupportedColor(error.to_string())
}

fn axial_projector(leg: usize, reference: usize) -> Result<(Expr, TensorExpr), AmplitudeError> {
    let left = Index::lorentz(format!("Lx{leg}"));
    let right = Index::lorentz(format!("Rx{leg}"));
    let k = Momentum::new(format!("k{leg}"));
    let n = Momentum::new(format!("k{reference}"));
    let norm = k.dot(&n);
    let metric = TensorExpr::metric(left.clone(), right.clone())?
        .scale(Expr::mul([Expr::integer(-1), norm.clone()]));
    let first = TensorExpr::momentum(k.clone(), left.clone())
        .mul(&TensorExpr::momentum(n.clone(), right.clone()));
    let second = TensorExpr::momentum(n.clone(), left).mul(&TensorExpr::momentum(k.clone(), right));
    // The chosen reference is another on-shell massless external momentum.
    Ok((Expr::pow(norm, -1)?, metric.add(&first).add(&second)))
}
