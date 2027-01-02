use std::collections::BTreeSet;

use symrs::Symbol;

use crate::GeometryError;

/// A nonempty sequence of distinct coordinates, with no fixed dimension limit.
/// Their order fixes the default orientation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Chart {
    coordinates: Vec<Symbol>,
}

impl Chart {
    pub fn new(coordinates: Vec<Symbol>) -> Result<Self, GeometryError> {
        if coordinates.is_empty() {
            return Err(GeometryError::EmptyChart);
        }
        let mut seen = BTreeSet::new();
        for coordinate in &coordinates {
            symrs::check_cancelled()?;
            if !seen.insert(coordinate) {
                return Err(GeometryError::DuplicateCoordinate(coordinate.clone()));
            }
        }
        Ok(Self { coordinates })
    }

    pub fn dimension(&self) -> usize {
        self.coordinates.len()
    }

    pub fn coordinates(&self) -> &[Symbol] {
        &self.coordinates
    }

    pub fn coordinate(&self, index: usize) -> Result<&Symbol, GeometryError> {
        self.coordinates.get(index).ok_or(GeometryError::Index {
            index,
            dimension: self.dimension(),
        })
    }
}
