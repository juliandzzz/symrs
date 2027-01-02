//! Scope-safe Einstein products and alpha equivalence of summation indices.

use std::collections::BTreeMap;

use symrs_core::{Expr, check_cancelled};

use super::kernel::{DimExpr, IndexId, Op, Result, TensorError, TensorExpr};

impl TensorExpr {
    /// Contract a commutative product with one label per input axis.
    /// Repeated labels select a diagonal. Each distinct label absent from
    /// `output` is summed once; the order of `output` fixes the result axes.
    /// The empty product is scalar one.
    ///
    /// # Errors
    /// Returns [`TensorError::Index`] for wrong label counts, duplicate output
    /// labels or an absent output label, and [`TensorError::Shape`] for unequal
    /// extents on a shared label. Canonicalization is cancellable.
    pub fn einsum(mut factors: Vec<(Self, Vec<IndexId>)>, output: &[IndexId]) -> Result<Self> {
        check_cancelled()?;
        let mut sizes = Self::bind(&mut factors, output)?;
        let axes = sizes[..output.len()].to_vec();
        if factors.iter().any(|(x, _)| x.is_zero()) {
            return Ok(Self::zeros(axes));
        }
        let mut factors = Self::flatten(factors, &mut sizes)?;
        Self::eliminate_identities(&mut factors, &sizes, axes.len())?;
        if factors.is_empty() {
            return Ok(Self::ones(axes));
        }
        if let [(x, labels)] = factors.as_slice()
            && labels.iter().copied().eq((0..axes.len()).map(IndexId))
        {
            return Ok(x.clone());
        }
        let factors = canonicalize(factors, axes.len())?;
        Ok(Self::new(axes, Op::Contract(factors)))
    }

    /// Distribute Einstein products over tensor sums, stopping at other
    /// operations. This is explicit because a product of sums may have
    /// exponentially many summands even when its factored DAG is small.
    ///
    /// # Errors
    /// Returns an error if expansion or contraction is cancelled.
    pub fn expand_linearity(&self) -> Result<Self> {
        let output: Vec<_> = (0..self.rank()).map(IndexId).collect();
        let mut pending = vec![self.clone()];
        let mut terms = Vec::new();
        while let Some(term) = pending.pop() {
            check_cancelled()?;
            match term.op() {
                Op::Add(children) => pending.extend_from_slice(children),
                Op::Contract(factors) => {
                    let choice = factors.iter().enumerate().find_map(|(i, (x, _))| {
                        if let Op::Add(children) = x.op() {
                            Some((i, children))
                        } else {
                            None
                        }
                    });
                    let Some((i, children)) = choice else {
                        terms.push(term);
                        continue;
                    };
                    for child in children {
                        let mut product = factors.clone();
                        product[i].0 = child.clone();
                        pending.push(Self::einsum(product, &output)?);
                    }
                }
                _ if !term.is_zero() => terms.push(term),
                _ => {}
            }
        }
        terms.sort_unstable();
        Ok(match terms.len() {
            0 => Self::zeros(self.axes().to_vec()),
            1 => terms.pop().expect("one summand"),
            _ => Self::new(self.axes().to_vec(), Op::Add(terms)),
        })
    }

    // The external labels may be sparse, even usize::MAX. Reserve the prefix for
    // free axes before assigning any bound names; no arithmetic uses a caller id.
    fn bind(factors: &mut [Factor<Self>], output: &[IndexId]) -> Result<Vec<DimExpr>> {
        let mut names: BTreeMap<_, _> = output.iter().copied().zip((0..).map(IndexId)).collect();
        if names.len() != output.len() {
            return Err(TensorError::Index);
        }
        let mut sizes = vec![None; output.len()];
        for (x, labels) in factors {
            check_cancelled()?;
            if x.rank() != labels.len() {
                return Err(TensorError::Index);
            }
            for (label, size) in labels.iter_mut().zip(x.axes()) {
                *label = *names.entry(*label).or_insert_with(|| {
                    let id = IndexId(sizes.len());
                    sizes.push(None);
                    id
                });
                let bound = sizes[label.0].get_or_insert_with(|| size.clone());
                if bound != size {
                    return Err(TensorError::Shape);
                }
            }
        }
        sizes
            .into_iter()
            .map(|size| size.ok_or(TensorError::Index))
            .collect()
    }

    fn flatten(factors: Vec<Factor<Self>>, sizes: &mut Vec<DimExpr>) -> Result<Vec<Factor<Self>>> {
        let mut flat = Vec::with_capacity(factors.len());
        for (x, labels) in factors {
            let Op::Contract(inner) = x.op() else {
                flat.push((x, labels));
                continue;
            };
            // Fresh names per occurrence, even for two references to the same DAG node.
            let mut names: BTreeMap<_, _> = (0..).map(IndexId).zip(labels).collect();
            for (child, axes) in inner {
                check_cancelled()?;
                let mapped = axes
                    .iter()
                    .zip(child.axes())
                    .map(|(&id, size)| {
                        *names.entry(id).or_insert_with(|| {
                            let fresh = IndexId(sizes.len());
                            sizes.push(size.clone());
                            fresh
                        })
                    })
                    .collect();
                flat.push((child.clone(), mapped));
            }
        }
        Ok(flat)
    }

    fn eliminate_identities(
        factors: &mut Vec<Factor<Self>>,
        sizes: &[DimExpr],
        rank: usize,
    ) -> Result<()> {
        let mut equal = Classes::new(sizes.len());
        let mut scalars = Vec::new();
        factors.retain(|(x, labels)| {
            match x.op() {
                Op::Delta => equal.join(labels[0], labels[1]),
                Op::Ones => {}
                Op::Scalar(value) => scalars.push(value.clone()),
                _ => return true,
            }
            false
        });
        let mut used = vec![false; sizes.len()];
        for (_, labels) in &mut *factors {
            check_cancelled()?;
            for id in labels {
                *id = equal.root(*id);
                used[id.0] = true;
            }
        }
        // A delta can identify two output coordinates but cannot remove either.
        // The least label of the class anchors its unique spanning star.
        for (i, size) in sizes[..rank].iter().enumerate() {
            let root = equal.root(IndexId(i));
            if root.0 != i {
                factors.push((Self::delta(size.clone()), vec![root, IndexId(i)]));
                used[root.0] = true;
                used[i] = true;
            }
        }
        let mut broadcast = Vec::new();
        for (i, size) in sizes.iter().enumerate() {
            check_cancelled()?;
            if used[i] || equal.root(IndexId(i)).0 != i {
                continue;
            }
            if i < rank {
                broadcast.push(IndexId(i));
            } else {
                factors.push((Self::extent(size.clone()), vec![]));
            }
        }
        if !broadcast.is_empty() {
            let axes = broadcast.iter().map(|id| sizes[id.0].clone()).collect();
            factors.push((Self::ones(axes), broadcast));
        }
        if !scalars.is_empty() {
            let coefficient = Self::scalar(Expr::mul(scalars));
            if !coefficient.is_one() {
                factors.push((coefficient, vec![]));
            }
        }
        Ok(())
    }
}

type Factor<T> = (T, Vec<IndexId>);

struct Classes(Vec<IndexId>);

impl Classes {
    fn new(len: usize) -> Self {
        Self((0..len).map(IndexId).collect())
    }

    fn root(&mut self, mut id: IndexId) -> IndexId {
        while self.0[id.0] != id {
            self.0[id.0] = self.0[self.0[id.0].0];
            id = self.0[id.0];
        }
        id
    }

    fn join(&mut self, a: IndexId, b: IndexId) {
        let a = self.root(a);
        let b = self.root(b);
        self.0[a.max(b).0] = a.min(b);
    }
}

// Refine index colors by tensor and ordered port incidence. A singleton has
// an intrinsic name. After fixing these, disconnected sets of tied indices
// can be solved independently (e.g. a product of identical traces).
fn canonicalize<T: Clone + Ord>(
    mut factors: Vec<Factor<T>>,
    rank: usize,
) -> Result<Vec<Factor<T>>> {
    let mut colors = dummy_colors(&factors, rank);
    if colors.is_empty() {
        factors.sort_unstable();
        return Ok(factors);
    }
    let mut cells = refine(&factors, &mut colors, rank)?;
    cells.sort_by_key(Vec::len);
    let singletons = cells.partition_point(|cell| cell.len() == 1);
    let fixed = rank
        .checked_add(singletons)
        .ok_or(TensorError::DimensionOverflow)?;
    let end = rank
        .checked_add(colors.len())
        .ok_or(TensorError::DimensionOverflow)?;
    for (id, name) in cells.into_iter().flatten().zip(rank..end) {
        colors.insert(id, IndexId(name));
    }
    relabel(&mut factors, &colors);
    if fixed == end {
        return Ok(factors);
    }
    let mut connected = Classes::new(end);
    for (_, labels) in &factors {
        let mut dummies = labels.iter().copied().filter(|id| id.0 >= fixed);
        if let Some(first) = dummies.next() {
            for other in dummies {
                connected.join(first, other);
            }
        }
    }
    let mut resolved = Vec::new();
    let mut parts = BTreeMap::<_, Vec<Factor<T>>>::new();
    for factor in factors {
        if let Some(&id) = factor.1.iter().find(|id| id.0 >= fixed) {
            parts.entry(connected.root(id)).or_default().push(factor);
        } else {
            resolved.push(factor);
        }
    }
    let mut components = Vec::with_capacity(parts.len());
    for part in parts.into_values() {
        components.push(label_component(&part, fixed)?);
    }
    components.sort_unstable();
    let mut offset = 0usize;
    for (component, count) in components {
        for (x, mut labels) in component {
            for id in labels.iter_mut().filter(|id| id.0 >= fixed) {
                id.0 =
                    id.0.checked_add(offset)
                        .ok_or(TensorError::DimensionOverflow)?;
            }
            resolved.push((x, labels));
        }
        offset = offset
            .checked_add(count)
            .ok_or(TensorError::DimensionOverflow)?;
    }
    resolved.sort_unstable();
    Ok(resolved)
}

fn dummy_colors<T>(factors: &[Factor<T>], fixed: usize) -> Colors {
    factors
        .iter()
        .flat_map(|(_, labels)| labels)
        .copied()
        .filter(|id| id.0 >= fixed)
        .map(|id| (id, IndexId(fixed)))
        .collect()
}

type Colors = BTreeMap<IndexId, IndexId>;

fn relabel<T: Ord>(factors: &mut [Factor<T>], names: &Colors) {
    for (_, labels) in &mut *factors {
        for id in labels {
            if let Some(&name) = names.get(id) {
                *id = name;
            }
        }
    }
    factors.sort_unstable();
}

// Refinement alone cannot distinguish regular networks. Individualize each
// possible vertex of the same intrinsic cell and take the least exact code.
fn label_component<T: Clone + Ord>(
    factors: &[Factor<T>],
    fixed: usize,
) -> Result<(Vec<Factor<T>>, usize)> {
    let initial = dummy_colors(factors, fixed);
    let count = initial.len();
    let mut pending = vec![(initial, Vec::<IndexId>::new())];
    let mut best = None;
    while let Some((mut colors, mut choices)) = pending.pop() {
        if let Some(id) = choices.pop() {
            if !choices.is_empty() {
                pending.push((colors.clone(), choices));
            }
            let split = colors[&id]
                .0
                .checked_add(1)
                .ok_or(TensorError::DimensionOverflow)?;
            colors.insert(id, IndexId(split));
        }
        let cells = refine(factors, &mut colors, fixed)?;
        if let Some(cell) = cells
            .into_iter()
            .filter(|cell| cell.len() > 1)
            .min_by_key(Vec::len)
        {
            if interchangeable(factors, &cell)? {
                let start = colors[&cell[0]].0;
                let end = start
                    .checked_add(cell.len())
                    .ok_or(TensorError::DimensionOverflow)?;
                for (id, name) in cell.into_iter().zip(start..end) {
                    colors.insert(id, IndexId(name));
                }
                pending.push((colors, Vec::new()));
            } else {
                pending.push((colors, cell));
            }
        } else {
            let mut candidate = factors.to_vec();
            relabel(&mut candidate, &colors);
            if best.as_ref().is_none_or(|old| &candidate < old) {
                best = Some(candidate);
            }
        }
    }
    Ok((
        best.expect("a finite partition has a discrete refinement"),
        count,
    ))
}

// Swaps with one anchor generate all permutations of the cell. Only discard
// their branches after checking that each swap preserves the entire network.
fn interchangeable<T: Clone + Ord>(factors: &[Factor<T>], cell: &[IndexId]) -> Result<bool> {
    let first = cell[0];
    for &other in &cell[1..] {
        check_cancelled()?;
        let mut image = factors.to_vec();
        relabel(
            &mut image,
            &BTreeMap::from([(first, other), (other, first)]),
        );
        if image != factors {
            return Ok(false);
        }
    }
    Ok(true)
}

fn refine<T: Ord>(
    factors: &[Factor<T>],
    colors: &mut Colors,
    fixed: usize,
) -> Result<Vec<Vec<IndexId>>> {
    loop {
        check_cancelled()?;
        let mut edges = Vec::with_capacity(factors.len());
        for (x, labels) in factors {
            let pattern: Vec<_> = labels
                .iter()
                .map(|id| colors.get(id).unwrap_or(id))
                .collect();
            edges.push(((x, pattern), labels));
        }
        edges.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut signatures = BTreeMap::<_, Vec<_>>::new();
        for (kind, group) in edges.chunk_by(|a, b| a.0 == b.0).enumerate() {
            for (_, labels) in group {
                for (port, &id) in labels.iter().enumerate() {
                    if id.0 >= fixed {
                        signatures.entry(id).or_default().push((kind, port));
                    }
                }
            }
        }
        let mut partition = BTreeMap::<_, Vec<_>>::new();
        for (id, mut ports) in signatures {
            ports.sort_unstable();
            partition.entry((colors[&id], ports)).or_default().push(id);
        }
        let mut start = fixed;
        let mut changed = false;
        for cell in partition.values() {
            for &id in cell {
                changed |= colors.insert(id, IndexId(start)) != Some(IndexId(start));
            }
            start = start
                .checked_add(cell.len())
                .ok_or(TensorError::DimensionOverflow)?;
        }
        if !changed {
            return Ok(partition.into_values().collect());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::{CancellationToken, with_cancellation};

    fn variable(name: &str, rank: usize) -> TensorExpr {
        TensorExpr::variable(name, vec![DimExpr::named("n"); rank])
    }

    fn factor(x: &TensorExpr, labels: &[usize]) -> Factor<TensorExpr> {
        (x.clone(), labels.iter().copied().map(IndexId).collect())
    }

    #[test]
    fn validate_even_if_a_zero_would_annihilate_the_product() {
        let n = DimExpr::named("n");
        let m = DimExpr::named("m");
        let z = TensorExpr::zeros(vec![n, m]);
        let x = variable("x", 1);
        for output in [vec![IndexId(0), IndexId(0)], vec![IndexId(2)]] {
            assert!(matches!(
                TensorExpr::einsum(vec![factor(&z, &[0, 1])], &output),
                Err(TensorError::Index)
            ));
        }
        assert!(matches!(
            TensorExpr::einsum(vec![factor(&z, &[0])], &[]),
            Err(TensorError::Index)
        ));
        assert!(matches!(
            TensorExpr::einsum(vec![factor(&z, &[0, 0])], &[]),
            Err(TensorError::Shape)
        ));
        assert!(matches!(
            TensorExpr::einsum(vec![factor(&z, &[0, 1]), factor(&x, &[1])], &[]),
            Err(TensorError::Shape)
        ));
        let result =
            TensorExpr::einsum(vec![factor(&z, &[0, 1]), factor(&x, &[0])], &[IndexId(1)]).unwrap();
        assert_eq!(result, TensorExpr::zeros(vec![DimExpr::named("m")]));
    }

    #[test]
    fn nested_products_bind_private_dummies_per_occurrence() -> Result<()> {
        let a = variable("A", 2);
        let row_sums = TensorExpr::einsum(vec![factor(&a, &[1, 0])], &[IndexId(1)])?;
        let nested = TensorExpr::einsum(
            vec![
                factor(&row_sums, &[usize::MAX]),
                factor(&row_sums, &[usize::MAX]),
            ],
            &[],
        )?;
        let independent = TensorExpr::einsum(vec![factor(&a, &[0, 1]), factor(&a, &[0, 2])], &[])?;
        let captured = TensorExpr::einsum(vec![factor(&a, &[0, 1]), factor(&a, &[0, 1])], &[])?;
        assert_eq!(nested, independent);
        assert_ne!(nested, captured);
        Ok(())
    }

    #[test]
    fn delta_classes_preserve_free_constraints_and_closed_loops() -> Result<()> {
        let n = DimExpr::named("n");
        let d = TensorExpr::delta(n.clone());
        let x = variable("x", 1);
        let ones = TensorExpr::ones(vec![n.clone()]);
        let output = [IndexId(0), IndexId(1)];
        let chain = vec![
            factor(&d, &[2, 0]),
            factor(&d, &[1, 2]),
            factor(&d, &[0, 1]),
        ];
        assert_eq!(TensorExpr::einsum(chain.clone(), &output)?, d);
        assert_eq!(
            TensorExpr::einsum(chain.clone(), &[])?,
            TensorExpr::extent(n.clone())
        );
        assert_eq!(
            TensorExpr::einsum(vec![factor(&ones, &[3]), factor(&ones, &[3])], &[])?,
            TensorExpr::extent(n)
        );
        let mut weighted = chain;
        weighted.push(factor(&x, &[1]));
        weighted.push(factor(&ones, &[2]));
        assert_eq!(
            TensorExpr::einsum(weighted.clone(), &output)?,
            TensorExpr::einsum(vec![factor(&x, &[0]), factor(&d, &[0, 1])], &output)?
        );
        assert_eq!(TensorExpr::einsum(weighted, &output[..1])?, x);
        assert_eq!(
            TensorExpr::einsum(vec![factor(&d, &[9, 9])], &[IndexId(9)])?,
            ones
        );
        Ok(())
    }

    #[test]
    fn symmetric_networks_need_more_than_local_incidence() -> Result<()> {
        let a = variable("A", 2);
        let edge = |i, j| factor(&a, &[i, j]);
        let cycle = vec![
            edge(0, 1),
            edge(1, 2),
            edge(2, 3),
            edge(3, 4),
            edge(4, 5),
            edge(5, 0),
        ];
        let shuffled = vec![
            edge(5, 9),
            edge(3, 7),
            edge(8, 3),
            edge(9, 8),
            edge(7, 4),
            edge(4, 5),
        ];
        let triangles = vec![
            edge(0, 1),
            edge(1, 2),
            edge(2, 0),
            edge(3, 4),
            edge(4, 5),
            edge(5, 3),
        ];
        let canonical = TensorExpr::einsum(cycle, &[])?;
        assert_eq!(canonical, TensorExpr::einsum(shuffled, &[])?);
        assert_ne!(canonical, TensorExpr::einsum(triangles, &[])?);
        Ok(())
    }

    #[test]
    fn fully_exchangeable_labels_do_not_require_factorial_search() -> Result<()> {
        let x = variable("x", 2);
        let mut edges = Vec::new();
        for i in 0..12 {
            for j in 0..12 {
                if i != j {
                    edges.push(factor(&x, &[i, j]));
                }
            }
        }
        let canonical = TensorExpr::einsum(edges.clone(), &[])?;
        edges.reverse();
        assert_eq!(canonical, TensorExpr::einsum(edges, &[])?);
        Ok(())
    }

    #[test]
    fn independent_repeated_blocks_and_shared_sums_stay_factored() -> Result<()> {
        let a = variable("A", 2);
        let b = variable("B", 2);
        let sum = a.add(&b)?;
        let trace = TensorExpr::einsum(vec![factor(&sum, &[3, 3])], &[])?;
        let blocks = vec![factor(&trace, &[]); 128];
        let flat = (0..128).map(|i| factor(&sum, &[i, i])).collect();
        let product = TensorExpr::einsum(blocks, &[])?;
        assert_eq!(product, TensorExpr::einsum(flat, &[])?);
        assert_eq!(product.node_count(), 4);
        Ok(())
    }

    #[test]
    fn linearity_expansion_is_explicit_and_handles_both_sides() -> Result<()> {
        let x = variable("x", 1);
        let y = variable("y", 1);
        let sum = x.add(&y)?;
        let dot = |a, b| TensorExpr::einsum(vec![factor(a, &[2]), factor(b, &[2])], &[]);
        let product = dot(&sum, &sum)?;
        let expected = dot(&x, &x)?
            .add(&dot(&y, &y)?)?
            .add(&dot(&x, &y)?.add(&dot(&y, &x)?)?)?;
        assert_ne!(product, expected);
        let expanded = product.expand_linearity()?;
        assert_eq!(expanded, expected.expand_linearity()?);
        assert_eq!(expanded, expanded.expand_linearity()?);
        Ok(())
    }

    #[test]
    fn scalar_coefficient_identity_and_cancellation() -> Result<()> {
        let x = variable("x", 1);
        let minus = TensorExpr::scalar(Expr::integer(-1));
        let product = vec![factor(&x, &[9]), factor(&minus, &[]), factor(&minus, &[])];
        assert_eq!(TensorExpr::einsum(product, &[IndexId(9)])?, x);
        assert_eq!(TensorExpr::einsum(vec![], &[])?, TensorExpr::ones(vec![]));
        let token = CancellationToken::new();
        token.cancel();
        let cancelled = with_cancellation(&token, || TensorExpr::einsum(vec![], &[]));
        assert!(matches!(cancelled, Err(TensorError::Cancelled(_))));
        Ok(())
    }
}
