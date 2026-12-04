//! Exact homogeneous resultants, plane intersections, and point blowups over the rationals.

mod blowup;
mod coordinates;
mod intersection;
mod resultant;

pub use blowup::{
    BlowupChart, BlowupLimits, PlaneBlowup, blowup_charts, blowup_charts_with_limits,
};
pub use intersection::{
    IntersectionLimits, ProjectiveIntersection, ProjectiveIntersectionPoint,
    projective_intersection, projective_intersection_with_limits,
};
pub use resultant::{MacaulayLimits, macaulay_resultant, macaulay_resultant_with_limits};

#[cfg(test)]
mod tests;
