//! Kira configuration export without changing the integral-index basis.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use num_traits::One;
use symrs_algebra::RationalFunction;

use super::propagator::LineDefinition;
use super::{IntegralFamily, ScalarProduct};
use crate::ibp::IbpInteropError;

/// The two configuration files expected under Kira’s `config/` directory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KiraExport {
    /// Contents of `integralfamilies.yaml`.
    pub integralfamilies_yaml: String,
    /// Contents of `kinematics.yaml`.
    pub kinematics_yaml: String,
}

impl IntegralFamily {
    /// Exports a single Kira family in the existing line order, including ISP slots.
    ///
    /// The external momenta are an independent basis with no momentum eliminated.
    /// Symbols in the masses and Gram matrix are declared as squared scales
    /// (mass dimension two); no automatic mass rescaling is selected. Kira
    /// determines its own symmetries and scaleless sectors from these inputs.
    ///
    /// # Errors
    /// Rejects names outside the supported ASCII identifier syntax, zero-loop
    /// or overcomplete families, a dimension symbol other than `d`, and
    /// nonconstant momentum-routing coefficients.
    pub fn to_kira_yaml(&self, family_name: &str) -> Result<KiraExport, IbpInteropError> {
        if !valid_identifier(family_name) {
            return Err(export_error("expected an ASCII family identifier"));
        }
        if self.loop_count() == 0 || self.line_count() != self.base_line_count() {
            return Err(export_error(
                "Kira requires a nonempty independent inverse-propagator basis",
            ));
        }
        if self.dimension().name() != "d" {
            return Err(export_error("Kira reserves d for the space-time dimension"));
        }
        let invariants = self.kira_invariants()?;
        let loops = momentum_names("k", self.loop_count(), &invariants);
        let externals = momentum_names("p", self.external_count(), &invariants);
        Ok(KiraExport {
            integralfamilies_yaml: self.kira_family(family_name, &loops, &externals)?,
            kinematics_yaml: self.kira_kinematics(&externals, &invariants),
        })
    }

    fn kira_invariants(&self) -> Result<BTreeSet<&str>, IbpInteropError> {
        self.lines
            .iter()
            .map(|line| &line.mass_squared)
            .chain(self.external_products.iter().flatten())
            .flat_map(|value| {
                value
                    .numerator()
                    .variables()
                    .iter()
                    .chain(value.denominator().variables())
            })
            .map(|symbol| {
                let name = symbol.name();
                if name == "d" || !valid_identifier(name) {
                    return Err(export_error(format!(
                        "invalid kinematic invariant {name:?}"
                    )));
                }
                Ok(name)
            })
            .collect()
    }

    fn kira_family(
        &self,
        name: &str,
        loops: &[String],
        externals: &[String],
    ) -> Result<String, IbpInteropError> {
        let top_sector = self
            .lines
            .iter()
            .enumerate()
            .filter(|(_, line)| !line.scalar_product)
            .fold(0_u64, |mask, (index, _)| mask | (1 << index));
        let mut yaml = format!(
            concat!(
                "integralfamilies:\n",
                r#"  - name: "{name}""#,
                "\n",
                "    loop_momenta: [{}]\n",
                "    top_level_sectors: [{top_sector}]\n",
                "    propagators:\n",
            ),
            loops.join(", "),
            name = name,
            top_sector = top_sector,
        );
        if top_sector == 0 {
            return Err(export_error(
                "Kira requires at least one physical propagator",
            ));
        }
        for line in &self.lines {
            match &line.definition {
                LineDefinition::Square {
                    loops: loop_coefficients,
                    externals: external_coefficients,
                } => {
                    let momentum = momentum_expression(
                        loops
                            .iter()
                            .chain(externals)
                            .zip(loop_coefficients.iter().chain(external_coefficients)),
                    )?;
                    writeln!(
                        yaml,
                        r#"      - ["{momentum}", "{}"]"#,
                        rational_infix(&line.mass_squared)
                    )
                    .unwrap();
                }
                LineDefinition::ScalarProduct(product) => {
                    let (left, right) = match *product {
                        ScalarProduct::LoopLoop { first, second } => {
                            (&loops[first], &loops[second])
                        }
                        ScalarProduct::LoopExternal {
                            loop_index,
                            external_index,
                        } => (&loops[loop_index], &externals[external_index]),
                    };
                    writeln!(yaml, r#"      - {{bilinear: [["{left}", "{right}"], 0]}}"#).unwrap();
                }
            }
        }
        Ok(yaml)
    }

    fn kira_kinematics(&self, externals: &[String], invariants: &BTreeSet<&str>) -> String {
        let mut yaml = format!(
            "kinematics:
  incoming_momenta: [{}]
  outgoing_momenta: []
  momentum_conservation: []
",
            externals.join(", ")
        );
        if invariants.is_empty() {
            yaml.push_str(
                "  kinematic_invariants: []
",
            );
        } else {
            yaml.push_str(
                "  kinematic_invariants:
",
            );
            for invariant in invariants {
                writeln!(yaml, r#"    - ["{invariant}", 2]"#).unwrap();
            }
        }
        if externals.is_empty() {
            yaml.push_str(
                "  scalarproduct_rules: []
",
            );
        } else {
            yaml.push_str(
                "  scalarproduct_rules:
",
            );
            for (i, left) in externals.iter().enumerate() {
                for (j, right) in externals.iter().enumerate().skip(i) {
                    let coefficient = rational_infix(&self.external_products[i][j]);
                    writeln!(yaml, r#"    - [[{left}, {right}], "{coefficient}"]"#).unwrap();
                }
            }
        }
        yaml
    }
}

fn valid_identifier(name: &str) -> bool {
    name.as_bytes().split_first().is_some_and(|(first, rest)| {
        first.is_ascii_alphabetic() && rest.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_')
    })
}

fn momentum_names(prefix: &str, count: usize, invariants: &BTreeSet<&str>) -> Vec<String> {
    (1..)
        .map(|index| format!("{prefix}{index}"))
        .filter(|name| !invariants.contains(name.as_str()))
        .take(count)
        .collect()
}

fn momentum_expression<'a>(
    terms: impl Iterator<Item = (&'a String, &'a RationalFunction)>,
) -> Result<String, IbpInteropError> {
    let mut parts = Vec::new();
    for (name, coefficient) in terms.filter(|(_, coefficient)| !coefficient.is_zero()) {
        let coefficient = coefficient
            .as_rational()
            .ok_or_else(|| export_error("momentum routing must have constant coefficients"))?;
        parts.push(if coefficient.is_one() {
            name.clone()
        } else {
            format!("({coefficient})*{name}")
        });
    }
    Ok(parts.join("+"))
}

fn rational_infix(value: &RationalFunction) -> String {
    if let Some(constant) = value.as_rational() {
        return constant.to_string();
    }
    let numerator = value.numerator().to_expr();
    if value.denominator().variables().is_empty() {
        numerator.to_string()
    } else {
        format!("({numerator})/({})", value.denominator().to_expr())
    }
}

fn export_error(message: impl Into<String>) -> IbpInteropError {
    IbpInteropError::KiraExport(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_algebra::Symbol;

    #[test]
    fn preserves_kinematics_and_isp_slots_in_the_two_kira_documents() {
        let sunrise =
            IntegralFamily::massless_sunrise(RationalFunction::variable(Symbol::new("s"))).unwrap();
        let files = sunrise.to_kira_yaml("sunrise").unwrap();
        assert!(
            files
                .integralfamilies_yaml
                .contains(r#"  - name: "sunrise""#)
        );
        assert!(
            files
                .integralfamilies_yaml
                .contains("    top_level_sectors: [7]")
        );
        assert!(
            files
                .integralfamilies_yaml
                .contains(r#"{bilinear: [["k1", "k2"], 0]}"#)
        );
        assert!(
            files
                .integralfamilies_yaml
                .contains(r#"{bilinear: [["k1", "p1"], 0]}"#)
        );
        assert_eq!(
            files.kinematics_yaml,
            concat!(
                "kinematics:\n  incoming_momenta: [p1]\n  outgoing_momenta: []\n",
                "  momentum_conservation: []\n  kinematic_invariants:\n",
                r#"    - ["s", 2]"#,
                "\n  scalarproduct_rules:\n",
                r#"    - [[p1, p1], "s"]"#,
                "\n",
            )
        );
    }

    #[test]
    fn vacuum_uses_empty_external_lists_and_rejects_unsafe_identifiers() {
        let family = IntegralFamily::massive_tadpole(RationalFunction::one()).unwrap();
        let files = family.to_kira_yaml("tadpole").unwrap();
        assert!(
            files
                .integralfamilies_yaml
                .contains(r#"      - ["k1", "1"]"#)
        );
        assert!(files.kinematics_yaml.contains("  incoming_momenta: []"));
        assert!(files.kinematics_yaml.contains("  scalarproduct_rules: []"));
        assert!(family.to_kira_yaml("tadpole\n- propagators:").is_err());
    }
}
