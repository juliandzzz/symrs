//! Periodic lattice indexing and signed hops.

use super::GaugeError;

/// Positive link index in dense field order, optionally read as its adjoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrientedLink {
    pub index: usize,
    pub dagger: bool,
}

impl OrientedLink {
    pub(super) fn adjoint(self) -> Self {
        Self {
            dagger: !self.dagger,
            ..self
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Step {
    axis: usize,
    backward: bool,
}

impl Step {
    pub(super) fn new(direction: i32, dimensions: usize) -> Result<Self, GaugeError> {
        if direction == 0 || direction == i32::MIN {
            return Err(GaugeError::InvalidDirection(direction));
        }
        let axis = direction.unsigned_abs() as usize - 1;
        validate_axis(axis, dimensions)?;
        Ok(Self {
            axis,
            backward: direction < 0,
        })
    }

    pub(super) fn signed(self) -> i32 {
        let direction = (self.axis + 1) as i32;
        if self.backward { -direction } else { direction }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Geometry {
    shape: Vec<usize>,
    strides: Vec<usize>,
    volume: usize,
}

impl Geometry {
    pub(super) fn new(shape: Vec<usize>) -> Result<Self, GaugeError> {
        if shape.is_empty() || shape.len() > i32::MAX as usize {
            return Err(GaugeError::InvalidShape);
        }
        let mut volume = 1_usize;
        let mut strides = vec![0; shape.len()];
        for (extent, stride) in shape.iter().zip(&mut strides).rev() {
            if *extent == 0 || i64::try_from(*extent).is_err() {
                return Err(GaugeError::InvalidShape);
            }
            *stride = volume;
            volume = volume
                .checked_mul(*extent)
                .ok_or(GaugeError::InvalidShape)?;
        }
        volume
            .checked_mul(shape.len())
            .ok_or(GaugeError::InvalidShape)?;
        Ok(Self {
            shape,
            strides,
            volume,
        })
    }

    pub(super) fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub(super) fn dimensions(&self) -> usize {
        self.shape.len()
    }

    pub(super) fn volume(&self) -> usize {
        self.volume
    }

    pub(super) fn link_count(&self) -> usize {
        self.volume * self.dimensions()
    }

    pub(super) fn validate_axis(&self, axis: usize) -> Result<(), GaugeError> {
        validate_axis(axis, self.dimensions())
    }

    pub(super) fn site(&self, site: &[i64]) -> Result<usize, GaugeError> {
        if site.len() != self.dimensions() {
            return Err(GaugeError::SiteDimension {
                expected: self.dimensions(),
                actual: site.len(),
            });
        }
        Ok(site
            .iter()
            .zip(&self.shape)
            .zip(&self.strides)
            .map(|((&x, &extent), &stride)| x.rem_euclid(extent as i64) as usize * stride)
            .sum())
    }

    pub(super) fn link(&self, site: &[i64], axis: usize) -> Result<usize, GaugeError> {
        self.validate_axis(axis)?;
        Ok(self.index(self.site(site)?, axis))
    }

    pub(super) fn index(&self, site: usize, axis: usize) -> usize {
        site * self.dimensions() + axis
    }

    /// Periodic translation taking `relative` to `target`.
    pub(super) fn translation(&self, target: usize, relative: usize) -> usize {
        self.shape
            .iter()
            .zip(&self.strides)
            .map(|(&extent, &stride)| {
                let a = (target / stride) % extent;
                let b = (relative / stride) % extent;
                let coordinate = if a >= b { a - b } else { extent - (b - a) };
                coordinate * stride
            })
            .sum()
    }

    pub(super) fn advance(&self, site: &mut usize, step: Step) -> OrientedLink {
        let stride = self.strides[step.axis];
        let extent = self.shape[step.axis];
        let coordinate = (*site / stride) % extent;
        let wrap = (extent - 1) * stride;
        let origin = if step.backward {
            *site = if coordinate == 0 {
                *site + wrap
            } else {
                *site - stride
            };
            *site
        } else {
            let origin = *site;
            *site = if coordinate == extent - 1 {
                *site - wrap
            } else {
                *site + stride
            };
            origin
        };
        OrientedLink {
            index: self.index(origin, step.axis),
            dagger: step.backward,
        }
    }
}

fn validate_axis(axis: usize, dimensions: usize) -> Result<(), GaugeError> {
    if axis >= dimensions {
        return Err(GaugeError::InvalidAxis { axis, dimensions });
    }
    Ok(())
}
