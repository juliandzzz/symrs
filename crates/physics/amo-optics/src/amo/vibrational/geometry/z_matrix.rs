use symrs::math::simplify_elementary;
use symrs_core::{Expr, ExprView};

use super::{Cartesian, InternalCoordinate, cross, difference, unit};
use crate::amo::vibrational::domain::{pi, positive, real, sqrt};
use crate::amo::vibrational::{Result, VibrationalError};

/// Ordered references into the already placed atoms of a Z-matrix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ZReference {
    Origin,
    Bond(usize),
    /// `[bond, angle]` references.
    Angle([usize; 2]),
    /// `[bond, angle, torsion]` references.
    Torsion([usize; 3]),
}

/// A Z-matrix row, with length units inherited from Cartesian input and angles in radians.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ZRow {
    Origin,
    Bond {
        atom: usize,
        length: Expr,
    },
    Angle {
        atoms: [usize; 2],
        length: Expr,
        angle: Expr,
    },
    Torsion {
        atoms: [usize; 3],
        length: Expr,
        angle: Expr,
        torsion: Expr,
    },
}

/// An ordered Z-matrix on a noncollinear chart for rows involving angles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ZMatrix {
    rows: Vec<ZRow>,
}

impl ZMatrix {
    /// Checks the layout, positive distances and angles strictly between zero and π.
    /// Unproved symbolic domain premises remain attached to row values.
    pub fn new(rows: Vec<ZRow>) -> Result<Self> {
        if rows.is_empty() {
            return Err(VibrationalError::InvalidInput(
                "a Z-matrix needs an origin atom",
            ));
        }
        Ok(Self {
            rows: rows
                .into_iter()
                .enumerate()
                .map(|(i, row)| validate_row(i, row))
                .collect::<Result<_>>()?,
        })
    }

    pub fn rows(&self) -> &[ZRow] {
        &self.rows
    }

    /// Extracts the chart specified by `references`, without choosing references heuristically.
    pub fn from_cartesian(positions: &[Cartesian], references: &[ZReference]) -> Result<Self> {
        if positions.len() != references.len() {
            return Err(VibrationalError::InvalidInput(
                "one Z reference per Cartesian site required",
            ));
        }
        let mut rows = Vec::with_capacity(positions.len());
        for (i, &reference) in references.iter().enumerate() {
            let row = match reference {
                ZReference::Origin => ZRow::Origin,
                ZReference::Bond(j) => {
                    check_references(i, &[j])?;
                    ZRow::Bond {
                        atom: j,
                        length: InternalCoordinate::Bond([i, j]).evaluate(positions)?,
                    }
                }
                ZReference::Angle(atoms @ [j, k]) => {
                    check_references(i, &atoms)?;
                    ZRow::Angle {
                        atoms,
                        length: InternalCoordinate::Bond([i, j]).evaluate(positions)?,
                        angle: InternalCoordinate::Angle([i, j, k]).evaluate(positions)?,
                    }
                }
                ZReference::Torsion(atoms @ [j, k, l]) => {
                    check_references(i, &atoms)?;
                    ZRow::Torsion {
                        atoms,
                        length: InternalCoordinate::Bond([i, j]).evaluate(positions)?,
                        angle: InternalCoordinate::Angle([i, j, k]).evaluate(positions)?,
                        torsion: InternalCoordinate::Torsion([i, j, k, l]).evaluate(positions)?,
                    }
                }
            };
            rows.push(row);
        }
        Self::new(rows)
    }

    /// Places the first site at the origin, the second on `+x`, and the third
    /// in the `xy` half-plane with positive `y`. Later sites retain signed torsions.
    pub fn to_cartesian(&self) -> Result<Vec<Cartesian>> {
        let mut points = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            let value = match row {
                ZRow::Origin => [0, 0, 0].map(Expr::integer),
                ZRow::Bond { length, .. } => [length.clone(), Expr::integer(0), Expr::integer(0)],
                ZRow::Angle {
                    atoms: [j, k],
                    length,
                    angle,
                } => {
                    let e = unit(&difference(&points[*k], &points[*j]))?;
                    place(
                        &points[*j],
                        length,
                        angle,
                        &e,
                        &[0, 1, 0].map(Expr::integer),
                    )?
                }
                ZRow::Torsion {
                    atoms: [j, k, l],
                    length,
                    angle,
                    torsion,
                } => {
                    let e = unit(&difference(&points[*k], &points[*j]))?;
                    let w = difference(&points[*l], &points[*k]);
                    let normal = unit(&cross(&e, &w))?;
                    let in_plane = cross(&normal, &e);
                    let (sin, cos) = sin_cos(torsion)?;
                    let transverse =
                        std::array::from_fn(|i| &cos * &in_plane[i] - &sin * &normal[i]);
                    place(&points[*j], length, angle, &e, &transverse)?
                }
            };
            points.push(value);
        }
        Ok(points)
    }
}

fn validate_row(i: usize, row: ZRow) -> Result<ZRow> {
    match row {
        ZRow::Origin => {
            check_references(i, &[])?;
            Ok(ZRow::Origin)
        }
        ZRow::Bond { atom, length } => {
            check_references(i, &[atom])?;
            Ok(ZRow::Bond {
                atom,
                length: positive(&length, "positive bond length required")?,
            })
        }
        ZRow::Angle {
            atoms,
            length,
            angle,
        } => {
            check_references(i, &atoms)?;
            Ok(ZRow::Angle {
                atoms,
                length: positive(&length, "positive bond length required")?,
                angle: checked_angle(angle)?,
            })
        }
        ZRow::Torsion {
            atoms,
            length,
            angle,
            torsion,
        } => {
            check_references(i, &atoms)?;
            Ok(ZRow::Torsion {
                atoms,
                length: positive(&length, "positive bond length required")?,
                angle: checked_angle(angle)?,
                torsion: real(&torsion, "real torsion required")?,
            })
        }
    }
}

fn checked_angle(angle: Expr) -> Result<Expr> {
    const RANGE: &str = "Z-matrix bond angle must be strictly between zero and π";
    if (pi() - angle.without_conditions()).is_zero() {
        return Err(VibrationalError::InvalidInput(RANGE));
    }
    let lower = positive(&angle, RANGE)?;
    let upper = positive(&(pi() - &angle), RANGE)?;
    Ok(lower.with_conditions(upper.domain_conditions().iter().cloned()))
}

fn check_references(index: usize, atoms: &[usize]) -> Result<()> {
    if atoms.len() != index.min(3)
        || atoms
            .iter()
            .enumerate()
            .any(|(i, atom)| *atom >= index || atoms[..i].contains(atom))
    {
        return Err(VibrationalError::InvalidInput(
            "each Z row needs distinct earlier references",
        ));
    }
    Ok(())
}

fn place(
    origin: &Cartesian,
    length: &Expr,
    angle: &Expr,
    axis: &Cartesian,
    transverse: &Cartesian,
) -> Result<Cartesian> {
    let (sin, cos) = sin_cos(angle)?;
    let each = |i: usize| {
        simplify_elementary(&(&origin[i] + length * (&cos * &axis[i] + &sin * &transverse[i])))
    };
    Ok([each(0)?, each(1)?, each(2)?])
}

fn sin_cos(angle: &Expr) -> Result<(Expr, Expr)> {
    if let ExprView::Function {
        function,
        args: [x, y],
    } = angle.view()
        && function.name() == "ArcTan"
    {
        let radius = sqrt(positive(
            &(x.pow_i64(2)? + y.pow_i64(2)?),
            "undefined polar angle",
        )?)?;
        let guards = || angle.domain_conditions().iter().cloned();
        return Ok((
            y.div(&radius)?.with_conditions(guards()),
            x.div(&radius)?.with_conditions(guards()),
        ));
    }
    Ok((
        simplify_elementary(&Expr::apply("sin", [angle.clone()]))?,
        simplify_elementary(&Expr::apply("cos", [angle.clone()]))?,
    ))
}
