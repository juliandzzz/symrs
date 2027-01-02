//! Reduce projected Kronecker kernels without expanding a union of sectors.

use std::collections::BTreeSet;

use super::{Axis, Basis, Factor, Kind, Network, NetworkError, Space};

pub(super) fn reduce(network: Network) -> Result<Option<Network>, NetworkError> {
    let roots = equivalences(&network)?;
    let mut support: Vec<_> = network.axes.iter().map(|axis| axis.space.clone()).collect();
    for (axis, &root) in roots.iter().enumerate() {
        narrow(&mut support[root], &network.axes[axis].space);
    }
    let mut metrics = Vec::new();
    let mut factors = Vec::new();
    for mut factor in network.factors {
        symrs_core::check_cancelled()?;
        for id in &mut factor.axes {
            *id = roots[*id];
        }
        match &mut factor.kind {
            Kind::Delta(space) | Kind::Overlap(space) => {
                let (a, b) = (factor.axes[0], factor.axes[1]);
                if orthonormal(&network.axes[a], &network.axes[b], &roots) {
                    narrow(&mut support[a], space);
                } else if matches!(factor.kind, Kind::Delta(_)) {
                    return Err(NetworkError::IncompatibleDelta);
                } else {
                    metrics.push(factor);
                }
            }
            Kind::Ones => {}
            Kind::Tensor { generators, .. } => {
                generators.sort_unstable();
                generators.dedup();
                factors.push(factor);
            }
            _ if factor.axes.is_empty() => {}
            _ => factors.push(factor),
        }
    }
    if !project_overlaps(&mut metrics, &mut support)? || support.iter().any(|s| s.0.is_empty()) {
        return Ok(None);
    }
    if factors.iter().any(pauli_zero) {
        return Ok(None);
    }
    // Named outputs cannot be substituted away. A spanning star is sufficient,
    // including the projector on the root in a one-output component.
    let mut linked: BTreeSet<_> = metrics
        .iter()
        .flat_map(|f| f.axes.iter().copied())
        .collect();
    for (id, &root) in roots.iter().take(network.output_rank).enumerate() {
        if id != root {
            linked.insert(root);
            factors.push(delta(root, id, &support[root]));
        }
    }
    for (id, &root) in roots.iter().take(network.output_rank).enumerate() {
        if id == root && !linked.contains(&id) && support[id] != network.axes[id].space {
            factors.push(delta(id, id, &support[id]));
        }
    }
    factors.extend(metrics);
    let mut ids = vec![0; roots.len()];
    let mut axes = Vec::new();
    for (i, mut axis) in network.axes.into_iter().enumerate() {
        if i >= network.output_rank {
            if roots[i] != i {
                continue;
            }
            axis.space = std::mem::take(&mut support[i]);
            for parent in &mut axis.parents {
                *parent = roots[*parent];
            }
        }
        ids[i] = axes.len();
        axes.push(axis);
    }
    let mut used = vec![false; axes.len()];
    for id in factors
        .iter_mut()
        .flat_map(|f| &mut f.axes)
        .chain(axes.iter_mut().flat_map(|a| &mut a.parents))
    {
        *id = ids[*id];
        used[*id] = true;
    }
    for (axis, &incident) in used.iter().enumerate().skip(network.output_rank) {
        if !incident {
            factors.push(Factor {
                kind: Kind::Ones,
                axes: vec![axis],
            });
        }
    }
    Ok(Some(Network {
        output_rank: network.output_rank,
        axes,
        factors,
    }))
}

fn pauli_zero(factor: &Factor) -> bool {
    let (split, capacity) = match factor.kind {
        Kind::Normal { creators, .. } => (creators, 1),
        Kind::SpinFree(_) => (factor.axes.len() / 2, 2),
        _ => return false,
    };
    let (creators, annihilators) = factor.axes.split_at(split);
    [creators, annihilators].into_iter().any(|slots| {
        let mut counts = std::collections::BTreeMap::new();
        slots.iter().any(|&axis| {
            let count = counts.entry(axis).or_insert(0usize);
            *count += 1;
            *count > capacity
        })
    })
}

/// A delta on the protoindices can turn an overlap between local bases into
/// another delta. Close over those dependencies, preferring external roots.
fn equivalences(network: &Network) -> Result<Vec<usize>, NetworkError> {
    let mut roots: Vec<_> = (0..network.axes.len()).collect();
    loop {
        let mut changed = false;
        for factor in &network.factors {
            symrs_core::check_cancelled()?;
            if !matches!(factor.kind, Kind::Delta(_) | Kind::Overlap(_)) {
                continue;
            }
            let root = |mut i: usize| {
                while roots[i] != i {
                    i = roots[i];
                }
                i
            };
            let (a, b) = (root(factor.axes[0]), root(factor.axes[1]));
            if a != b && orthonormal(&network.axes[a], &network.axes[b], &roots) {
                roots[a.max(b)] = a.min(b);
                changed = true;
            }
        }
        if !changed {
            return Ok(roots);
        }
        for id in 0..roots.len() {
            roots[id] = roots[roots[id]];
        }
    }
}

fn orthonormal(a: &Axis, b: &Axis, roots: &[usize]) -> bool {
    a.basis != Basis::Pao
        && a.basis == b.basis
        && a.parents
            .iter()
            .map(|&i| roots[i])
            .eq(b.parents.iter().map(|&i| roots[i]))
}

fn delta(a: usize, b: usize, space: &Space) -> Factor {
    Factor {
        kind: Kind::Delta(space.clone()),
        axes: vec![a, b],
    }
}

/// Overlap kernels are block diagonal in the orthogonal sectors. They share
/// support along a chain but **not** a coordinate across different bases.
fn project_overlaps(metrics: &mut [Factor], support: &mut [Space]) -> Result<bool, NetworkError> {
    loop {
        let mut changed = false;
        for factor in &mut *metrics {
            symrs_core::check_cancelled()?;
            let Kind::Overlap(space) = &mut factor.kind else {
                unreachable!()
            };
            for &id in &factor.axes {
                changed |= narrow(space, &support[id]);
            }
            if space.0.is_empty() {
                return Ok(false);
            }
            for &id in &factor.axes {
                changed |= narrow(&mut support[id], space);
            }
        }
        if !changed {
            return Ok(true);
        }
    }
}

fn narrow(space: &mut Space, constraint: &Space) -> bool {
    let old_len = space.0.len();
    space.0.retain(|sector| constraint.0.contains(sector));
    old_len != space.0.len()
}
