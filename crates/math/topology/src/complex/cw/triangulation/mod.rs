//! Triangulations of CW complexes specified by edge walks.

use super::{CwComplex, OrientedEdge};
use crate::complex::SimplicialComplex;
use crate::{Result, TopologyError};

impl CwComplex {
    /// Triangulates a CW complex of dimension at most two with supplied attaching data.
    ///
    /// # Errors
    /// Rejects positive-dimensional cells with unspecified attaching maps, cells
    /// above dimension two, and triangulations exceeding the address space.
    pub fn triangulate_two_dimensional(&self) -> Result<SimplicialComplex> {
        if self
            .cellular_chains()
            .cell_counts()
            .iter()
            .skip(3)
            .any(|&count| count != 0)
        {
            return Err(TopologyError::UnsupportedCwTriangulation);
        }
        let (vertices, edges, words) = self.two_skeleton()?;
        let mut model = SimplicialModel {
            next_vertex: vertices,
            facets: (0..vertices).map(|vertex| vec![vertex]).collect(),
        };
        let edges = edges
            .iter()
            .map(|&edge| model.subdivide_edge(edge))
            .collect::<Result<Vec<_>>>()?;
        for word in words {
            model.attach_disk(word, &edges)?;
        }
        SimplicialComplex::new(model.facets)
    }
}

struct SimplicialModel {
    next_vertex: usize,
    facets: Vec<Vec<usize>>,
}

impl SimplicialModel {
    fn subdivide_edge(&mut self, [from, to]: [usize; 2]) -> Result<[usize; 4]> {
        let [a, b] = [self.vertex()?, self.vertex()?];
        self.facets.extend([vec![from, a], vec![a, b], vec![b, to]]);
        Ok([from, a, b, to])
    }

    fn attach_disk(&mut self, word: &[OrientedEdge], edges: &[[usize; 4]]) -> Result<()> {
        if word.is_empty() {
            // A constant attaching map yields a 2-sphere meeting the graph only at vertex 0.
            let [a, b, c] = [self.vertex()?, self.vertex()?, self.vertex()?];
            self.facets
                .extend([vec![0, a, b], vec![0, a, c], vec![0, b, c], vec![a, b, c]]);
            return Ok(());
        }
        let bottom: Vec<_> = word
            .iter()
            .flat_map(|&OrientedEdge { edge, reversed }| {
                let [from, a, b, to] = edges[edge];
                if reversed { [to, b, a] } else { [from, a, b] }
            })
            .collect();
        let top = (0..bottom.len())
            .map(|_| self.vertex())
            .collect::<Result<Vec<_>>>()?;
        let center = self.vertex()?;
        // Triangulate the mapping cylinder of the boundary walk and cone off
        // its free circle. Distinct top vertices retain repeated edge traversals.
        for i in 0..bottom.len() {
            let j = (i + 1) % bottom.len();
            self.facets.extend([
                vec![bottom[i], bottom[j], top[j]],
                vec![bottom[i], top[i], top[j]],
                vec![center, top[i], top[j]],
            ]);
        }
        Ok(())
    }

    fn vertex(&mut self) -> Result<usize> {
        let index = self.next_vertex;
        self.next_vertex = index.checked_add(1).ok_or(TopologyError::SizeOverflow)?;
        Ok(index)
    }
}
