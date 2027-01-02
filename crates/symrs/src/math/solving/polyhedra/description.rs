//! Incremental Motzkin–Burger double description of homogeneous cones.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::{PolyhedronError, PolyhedronResource, Work};

/// Extreme rays in a complement to the current cone lineality.
pub(super) struct Cone {
    rays: Vec<Ray>,
    lineality: Vec<Vec<BigRational>>,
}

impl Cone {
    /// Intersects homogeneous halfspaces `normal · x >= 0` in input order.
    pub(super) fn intersect(
        dimension: usize,
        normals: impl IntoIterator<Item = Vec<BigRational>>,
        work: &mut Work,
    ) -> Result<Self, PolyhedronError> {
        work.check_size(PolyhedronResource::Rows, dimension)?;
        let cells = dimension
            .checked_mul(dimension)
            .ok_or(PolyhedronError::Allocation)?;
        std::alloc::Layout::array::<BigRational>(cells).map_err(|_| PolyhedronError::Allocation)?;
        work.charge(cells)?;
        let mut lineality = Vec::with_capacity(dimension);
        for column in 0..dimension {
            crate::check_cancelled()?;
            let mut vector = vec![BigRational::zero(); dimension];
            vector[column] = BigRational::one();
            lineality.push(vector);
        }
        let mut cone = Self {
            rays: Vec::new(),
            lineality,
        };
        for (index, normal) in normals.into_iter().enumerate() {
            work.charge(1)?;
            cone.cut(index, &normal, work)?;
        }
        Ok(cone)
    }

    pub(super) fn into_generators(self) -> (Vec<Vec<BigRational>>, Vec<Vec<BigRational>>) {
        let rays = self.rays.into_iter().map(|ray| ray.vector).collect();
        (rays, self.lineality)
    }

    fn cut(
        &mut self,
        index: usize,
        normal: &[BigRational],
        work: &mut Work,
    ) -> Result<(), PolyhedronError> {
        for (line, vector) in self.lineality.iter().enumerate() {
            let value = work.dot(vector, normal)?;
            if !value.is_zero() {
                return self.cut_lineality(index, normal, line, value, work);
            }
        }
        self.cut_rays(index, normal, work)
    }

    fn cut_lineality(
        &mut self,
        index: usize,
        normal: &[BigRational],
        line: usize,
        mut pivot_value: BigRational,
        work: &mut Work,
    ) -> Result<(), PolyhedronError> {
        let mut pivot = self.lineality.remove(line);
        if pivot_value.is_negative() {
            pivot_value = -pivot_value;
            for coordinate in &mut pivot {
                *coordinate = -&*coordinate;
            }
        }
        // Move every retained generator onto the new boundary along the cut line.
        for vector in &mut self.lineality {
            shear(vector, &pivot, &pivot_value, normal, work)?;
        }
        for ray in &mut self.rays {
            shear(&mut ray.vector, &pivot, &pivot_value, normal, work)?;
            ray.tight.push(index);
        }
        self.rays.push(Ray {
            vector: pivot,
            tight: (0..index).collect(),
        });
        Ok(())
    }

    fn cut_rays(
        &mut self,
        index: usize,
        normal: &[BigRational],
        work: &mut Work,
    ) -> Result<(), PolyhedronError> {
        let mut positive = Vec::new();
        let mut negative = Vec::new();
        let mut keep = Vec::with_capacity(self.rays.len());
        for (i, ray) in self.rays.iter_mut().enumerate() {
            let value = work.dot(&ray.vector, normal)?;
            keep.push(match value.cmp(&BigRational::zero()) {
                Ordering::Greater => {
                    positive.push((i, value));
                    true
                }
                Ordering::Less => {
                    negative.push((i, value));
                    false
                }
                Ordering::Equal => {
                    ray.tight.push(index);
                    true
                }
            });
        }
        let mut boundary = Vec::new();
        let retained = self.rays.len() - negative.len() + self.lineality.len();
        for (left, p) in &positive {
            for (right, n) in &negative {
                if let Some(mut tight) = adjacent_support(&self.rays, *left, *right, work)? {
                    work.check_size(PolyhedronResource::Rows, retained + boundary.len() + 1)?;
                    tight.push(index);
                    let mut vector = self.rays[*left]
                        .vector
                        .iter()
                        .zip(&self.rays[*right].vector)
                        .map(|(u, v)| p * v - n * u)
                        .collect::<Vec<_>>();
                    work.charge(vector.len())?;
                    work.primitive_row(&mut vector, None)?;
                    boundary.push(Ray { vector, tight });
                }
            }
        }
        let mut keep = keep.into_iter();
        self.rays
            .retain(|_| keep.next().expect("one classification per ray"));
        self.rays.extend(boundary);
        Ok(())
    }
}

struct Ray {
    vector: Vec<BigRational>,
    tight: Vec<usize>,
}

fn shear(
    vector: &mut [BigRational],
    pivot: &[BigRational],
    pivot_value: &BigRational,
    normal: &[BigRational],
    work: &mut Work,
) -> Result<(), PolyhedronError> {
    let value = work.dot(vector, normal)?;
    if !value.is_zero() {
        work.charge(vector.len())?;
        for (lhs, rhs) in vector.iter_mut().zip(pivot) {
            *lhs = pivot_value * &*lhs - &value * rhs;
        }
        work.primitive_row(vector, None)?;
    }
    Ok(())
}

fn adjacent_support(
    rays: &[Ray],
    left: usize,
    right: usize,
    work: &mut Work,
) -> Result<Option<Vec<usize>>, PolyhedronError> {
    let a = &rays[left].tight;
    let b = &rays[right].tight;
    work.charge(a.len() + b.len() + 1)?;
    let common = a
        .iter()
        .copied()
        .filter(|row| b.binary_search(row).is_ok())
        .collect::<Vec<_>>();
    // The pair is adjacent exactly when its minimal face has no third quotient ray.
    for (i, ray) in rays.iter().enumerate() {
        if i != left && i != right {
            work.charge(common.len() + 1)?;
            if common
                .iter()
                .all(|row| ray.tight.binary_search(row).is_ok())
            {
                return Ok(None);
            }
        }
    }
    Ok(Some(common))
}
