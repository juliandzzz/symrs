use std::collections::BTreeSet;

use symrs::Symbol;

use crate::GeometryError;

/// Maximum number of independent coordinates in one chart.
pub const MAX_CHART_DIMENSION: usize = 6;

/// Ordered independent coordinates. The order also fixes the default orientation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Chart {
    coordinates: Vec<Symbol>,
}

impl Chart {
    pub fn new(coordinates: Vec<Symbol>) -> Result<Self, GeometryError> {
        check_dimension(coordinates.len())?;
        let mut seen = BTreeSet::new();
        for coordinate in &coordinates {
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

pub(crate) fn check_dimension(actual: usize) -> Result<(), GeometryError> {
    if !(1..=MAX_CHART_DIMENSION).contains(&actual) {
        return Err(GeometryError::Dimension {
            actual,
            limit: MAX_CHART_DIMENSION,
        });
    }
    Ok(())
}
