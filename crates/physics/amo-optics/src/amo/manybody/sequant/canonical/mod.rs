//! Signed incidence-graph canonicalization via the tensor Butler–Portugal engine.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_tensor::{
    Index, Sign, SignedPermutation, TensorError, TensorFactor, TensorHead, TensorProduct,
    TensorSum, Variance,
};

use super::{Axis, Basis, Factor, Kind, Network, NetworkError, Space};

/// Give each incidence a fresh two-ended dummy. An axis becomes a vertex
/// with fully symmetric incoming incidences and ordered outgoing protoindices.
/// Vertex colors preserve the sector, basis, free labels and tensor species.
pub(super) fn representative(network: Network) -> Result<Option<(Network, Sign)>, NetworkError> {
    if network.axes.len() - network.output_rank <= 1
        && network.factors.iter().all(|factor| match &factor.kind {
            Kind::Tensor { generators, .. } => generators.is_empty(),
            Kind::Ones | Kind::Overlap(_) => true,
            _ => false,
        })
    {
        let mut fixed = network;
        fixed.factors.sort_unstable();
        return Ok(Some((fixed, Sign::Positive)));
    }
    let output_rank = network.output_rank;
    let vertices = incidence_graph(network)?;
    let mut heads = BTreeMap::new();
    for (i, color) in vertices
        .iter()
        .map(|(color, _)| color)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .enumerate()
    {
        symrs_core::check_cancelled()?;
        heads.insert(color, color.head(format!("{i:020}"))?);
    }
    let factors = vertices
        .iter()
        .map(|(color, indices)| TensorFactor::new(heads[color].clone(), indices.clone()))
        .collect::<Result<_, _>>()?;
    let sum =
        TensorSum::new([(BigRational::one(), TensorProduct::new(factors)?)])?.canonicalize()?;
    let Some((coefficient, product)) = sum.into_iter().next() else {
        return Ok(None);
    };
    let sign = if coefficient.is_negative() {
        Sign::Negative
    } else {
        Sign::Positive
    };
    let colors = heads
        .into_iter()
        .map(|(color, head)| (head, color))
        .collect();
    Ok(Some((decode(&product, output_rank, &colors), sign)))
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Color {
    Tensor(Kind, usize),
    Edge {
        external: Option<usize>,
        space: Space,
        basis: Basis,
        incoming: usize,
        parents: usize,
    },
}

fn incidence_graph(network: Network) -> Result<Vec<(Color, Vec<Index>)>, NetworkError> {
    let mut incoming = vec![Vec::new(); network.axes.len()];
    // A single exposed occurrence is already a BP free index. Attaching
    // artificial dummy rays here would hide the fixed labels from slot sorting.
    let mut exposed = vec![0usize; network.output_rank];
    for &axis in network
        .factors
        .iter()
        .flat_map(|f| &f.axes)
        .chain(network.axes.iter().flat_map(|a| &a.parents))
    {
        symrs_core::check_cancelled()?;
        if axis < network.output_rank {
            exposed[axis] += 1;
        }
    }
    let mut labels = 0usize..;
    let mut attach = |axes: &[usize]| -> Vec<Index> {
        axes.iter()
            .zip(&mut labels)
            .map(|(&axis, id)| {
                if exposed.get(axis) == Some(&1) {
                    return Index::covariant(format!("f{axis:020}"));
                }
                let label = id.to_string();
                incoming[axis].push(Index::contravariant(label.clone()));
                Index::covariant(label)
            })
            .collect()
    };
    let mut vertices: Vec<_> = network
        .factors
        .into_iter()
        .map(|factor| {
            (
                Color::Tensor(factor.kind, factor.axes.len()),
                attach(&factor.axes),
            )
        })
        .collect();
    let dependencies: Vec<_> = network
        .axes
        .iter()
        .map(|axis| attach(&axis.parents))
        .collect();
    for (id, ((axis, mut indices), parents)) in network
        .axes
        .into_iter()
        .zip(incoming)
        .zip(dependencies)
        .enumerate()
    {
        let color = Color::Edge {
            external: (id < network.output_rank).then_some(id),
            space: axis.space,
            basis: axis.basis,
            incoming: indices.len(),
            parents: parents.len(),
        };
        indices.extend(parents);
        vertices.push((color, indices));
    }
    Ok(vertices)
}

impl Color {
    fn head(&self, name: String) -> Result<TensorHead, TensorError> {
        use Variance::{Contravariant, Covariant};
        let mut generators = Vec::new();
        let slots = match self {
            Self::Tensor(kind, rank) => {
                match kind {
                    Kind::Tensor {
                        generators: action, ..
                    } => generators.clone_from(action),
                    Kind::Normal { creators, .. } => {
                        adjacent(&mut generators, *rank, 0..*creators, Sign::Negative)?;
                        adjacent(&mut generators, *rank, *creators..*rank, Sign::Negative)?;
                    }
                    Kind::SpinFree(_) => {
                        let half = rank / 2;
                        for i in 1..half {
                            let mut images: Vec<_> = (0..*rank).collect();
                            images.swap(i - 1, i);
                            images.swap(half + i - 1, half + i);
                            generators.push(SignedPermutation::new(images, Sign::Positive)?);
                        }
                    }
                    Kind::Delta(_) => adjacent(&mut generators, *rank, 0..2, Sign::Positive)?,
                    Kind::Ones | Kind::Overlap(_) => {}
                }
                vec![Covariant; *rank]
            }
            Self::Edge {
                incoming, parents, ..
            } => {
                adjacent(
                    &mut generators,
                    incoming + parents,
                    0..*incoming,
                    Sign::Positive,
                )?;
                let mut slots = vec![Contravariant; *incoming];
                slots.extend(std::iter::repeat_n(Covariant, *parents));
                slots
            }
        };
        TensorHead::new(name, slots, generators)
    }
}

fn adjacent(
    generators: &mut Vec<SignedPermutation>,
    rank: usize,
    group: Range<usize>,
    sign: Sign,
) -> Result<(), TensorError> {
    for i in group.skip(1) {
        symrs_core::check_cancelled()?;
        let mut images: Vec<_> = (0..rank).collect();
        images.swap(i - 1, i);
        generators.push(SignedPermutation::new(images, sign)?);
    }
    Ok(())
}

fn decode(
    product: &TensorProduct,
    output_rank: usize,
    colors: &BTreeMap<TensorHead, &Color>,
) -> Network {
    let mut wires = BTreeMap::new();
    let mut next = output_rank;
    let mut edges = BTreeMap::new();
    for vertex in product.factors() {
        let Color::Edge {
            external,
            space,
            basis,
            incoming,
            ..
        } = colors[vertex.head()]
        else {
            continue;
        };
        let axis = external.unwrap_or_else(|| {
            next += 1;
            next - 1
        });
        let (incidences, parents) = vertex.indices().split_at(*incoming);
        for incidence in incidences {
            wires.insert(incidence.dummy_id().expect("paired incidence"), axis);
        }
        edges.insert(axis, (space, basis, parents));
    }
    let labels = |slots: &[Index]| {
        slots
            .iter()
            .map(|index| match index.dummy_id() {
                Some(id) => wires[&id],
                None => index.name().expect("exposed label")[1..]
                    .parse()
                    .expect("output id"),
            })
            .collect()
    };
    let axes = edges
        .into_values()
        .map(|(space, basis, parents)| Axis {
            space: space.clone(),
            basis: basis.clone(),
            parents: labels(parents),
        })
        .collect();
    let factors = product
        .factors()
        .iter()
        .filter_map(|vertex| {
            let Color::Tensor(kind, _) = colors[vertex.head()] else {
                return None;
            };
            Some(Factor {
                kind: kind.clone(),
                axes: labels(vertex.indices()),
            })
        })
        .collect();
    Network {
        output_rank,
        axes,
        factors,
    }
}
