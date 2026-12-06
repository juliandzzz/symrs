use super::{
    ExchangeError, MAX_EXCHANGE_BYTES,
    metadata::number,
    xml::{self, Element},
};

/// The Chroma `<chroma>` input subset with four-dimensional `Param/nrow`.
/// A `Cfg` descriptor, inline measurement names/frequencies and action identifiers
/// are read as metadata. Unknown namespace-free element data is preserved, not executed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChromaConfig {
    dimensions: [u32; 4],
    config: Option<GaugeConfig>,
    inline_measurements: Vec<ChromaMeasurement>,
    fermion_actions: Vec<String>,
    gauge_actions: Vec<String>,
    canonical_xml: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct GaugeConfig {
    kind: String,
    file: Option<String>,
}

/// The identity and optional update frequency of a Chroma inline measurement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChromaMeasurement {
    pub name: String,
    pub frequency: Option<u32>,
}

impl ChromaConfig {
    /// Read Chroma input XML without interpreting action parameters or opening `cfg_file`.
    /// `<FermionAction>/<FermAct>` and `<GaugeAction>/<Name>` supply opaque identifiers.
    ///
    /// # Errors
    /// Rejects documents outside the bounded XML subset, invalid dimensions,
    /// and malformed or duplicated recognized configuration fields.
    pub fn from_xml(input: &str) -> Result<Self, ExchangeError> {
        let root = xml::parse(input)?;
        if root.name != "chroma" {
            return Err(ExchangeError::Schema("expected <chroma> input".into()));
        }
        let param = root.require("Param")?;
        let dimensions = parse_dimensions(param.require("nrow")?)?;
        let config = root.optional("Cfg")?.map(parse_config).transpose()?;
        let inline_measurements = param
            .optional("InlineMeasurements")?
            .map(parse_measurements)
            .transpose()?
            .unwrap_or_default();
        let mut fermion_actions = Vec::new();
        let mut gauge_actions = Vec::new();
        collect_actions(&root, &mut fermion_actions, &mut gauge_actions)?;
        let canonical_xml = root.document();
        if canonical_xml.len() > MAX_EXCHANGE_BYTES {
            return Err(ExchangeError::Limit("canonical Chroma document bytes"));
        }
        Ok(Self {
            dimensions,
            config,
            inline_measurements,
            fermion_actions,
            gauge_actions,
            canonical_xml,
        })
    }

    /// Re-emit normalized XML, preserving child order and opaque data.
    /// XML declaration, comments and formatting whitespace are not preserved.
    pub fn to_xml(&self) -> &str {
        &self.canonical_xml
    }
    pub fn dimensions(&self) -> [u32; 4] {
        self.dimensions
    }
    pub fn cfg_type(&self) -> Option<&str> {
        self.config.as_ref().map(|cfg| cfg.kind.as_str())
    }
    pub fn cfg_file(&self) -> Option<&str> {
        self.config.as_ref().and_then(|cfg| cfg.file.as_deref())
    }
    pub fn inline_measurements(&self) -> &[ChromaMeasurement] {
        &self.inline_measurements
    }
    pub fn fermion_actions(&self) -> &[String] {
        &self.fermion_actions
    }
    pub fn gauge_actions(&self) -> &[String] {
        &self.gauge_actions
    }
}

fn parse_dimensions(nrow: &Element) -> Result<[u32; 4], ExchangeError> {
    let invalid =
        || ExchangeError::Schema("Chroma nrow must contain four positive integer extents".into());
    let mut extents = nrow.scalar()?.split_ascii_whitespace();
    let mut dimensions = [0; 4];
    for extent in &mut dimensions {
        *extent = extents
            .next()
            .and_then(|n| n.parse().ok())
            .filter(|&n| n > 0)
            .ok_or_else(invalid)?;
    }
    if extents.next().is_some() {
        return Err(invalid());
    }
    Ok(dimensions)
}

fn parse_config(cfg: &Element) -> Result<GaugeConfig, ExchangeError> {
    Ok(GaugeConfig {
        kind: identifier(cfg.require("cfg_type")?)?,
        file: cfg
            .optional("cfg_file")?
            .map(|file| file.scalar().map(str::to_owned))
            .transpose()?,
    })
}

fn parse_measurements(inline: &Element) -> Result<Vec<ChromaMeasurement>, ExchangeError> {
    inline.only_children(&["elem"])?;
    inline
        .children
        .iter()
        .map(|entry| {
            let name = identifier(entry.require("Name")?)?;
            let frequency = entry
                .optional("Frequency")?
                .map(number::<u32>)
                .transpose()?;
            if frequency == Some(0) {
                return Err(ExchangeError::Schema(
                    "Chroma Frequency must be positive".into(),
                ));
            }
            Ok(ChromaMeasurement { name, frequency })
        })
        .collect()
}

fn collect_actions(
    node: &Element,
    fermion: &mut Vec<String>,
    gauge: &mut Vec<String>,
) -> Result<(), ExchangeError> {
    if node.name.contains(':')
        || node
            .attributes
            .iter()
            .any(|(key, _)| key == "xmlns" || key.contains(':'))
    {
        return Err(ExchangeError::Schema(
            "namespaced Chroma elements or attributes are not supported".into(),
        ));
    }
    match node.name.as_str() {
        "FermionAction" => fermion.push(identifier(node.require("FermAct")?)?),
        "GaugeAction" => gauge.push(identifier(node.require("Name")?)?),
        _ => {}
    }
    for child in &node.children {
        collect_actions(child, fermion, gauge)?;
    }
    Ok(())
}

fn identifier(element: &Element) -> Result<String, ExchangeError> {
    let value = element.scalar()?;
    if value.is_empty() || value.contains(char::is_whitespace) {
        return Err(ExchangeError::Schema(format!(
            "expected a nonempty identifier in <{}>",
            element.name
        )));
    }
    Ok(value.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = concat!(
        "<chroma><Param><nrow>4 4 6 16</nrow><InlineMeasurements><elem>",
        "<Name>PROPAGATOR</Name><Frequency>2</Frequency><Param><FermionAction>",
        "<FermAct>WILSON</FermAct><Mass>0.05</Mass></FermionAction></Param></elem>",
        "</InlineMeasurements><GaugeAction><Name>WILSON_GAUGEACT</Name><beta>5.5</beta>",
        "</GaugeAction></Param><Cfg><cfg_type>SCIDAC</cfg_type><cfg_file>conf&amp;1</cfg_file></Cfg></chroma>"
    );

    #[test]
    fn keeps_opaque_action_parameters() {
        let c = ChromaConfig::from_xml(CONFIG).unwrap();
        assert_eq!(c.dimensions(), [4, 4, 6, 16]);
        assert_eq!(c.cfg_type(), Some("SCIDAC"));
        assert_eq!(c.cfg_file(), Some("conf&1"));
        assert_eq!(
            c.inline_measurements(),
            &[ChromaMeasurement {
                name: "PROPAGATOR".into(),
                frequency: Some(2)
            }]
        );
        assert_eq!(c.fermion_actions(), ["WILSON"]);
        assert_eq!(c.gauge_actions(), ["WILSON_GAUGEACT"]);
        assert!(c.to_xml().contains("<Mass>0.05</Mass>"));
        assert_eq!(ChromaConfig::from_xml(c.to_xml()).unwrap(), c);
    }

    #[test]
    fn rejects_dtd_entities_excess_depth_and_invalid_fields() {
        let deep = format!(
            "<chroma>{}{}{}</chroma>",
            "<nested>".repeat(32),
            CONFIG,
            "</nested>".repeat(32)
        );
        assert_eq!(
            ChromaConfig::from_xml(&deep),
            Err(ExchangeError::Limit("XML element depth"))
        );
        for invalid in [
            format!(r#"<!DOCTYPE chroma SYSTEM "file:///does-not-exist">{CONFIG}"#),
            CONFIG.replace("&amp;", "&external;"),
            CONFIG.replace("&amp;", "&#x0;"),
            CONFIG.replace("4 4 6 16", "4 4 6 0"),
            CONFIG.replace("<Frequency>2", "<Frequency>0"),
            CONFIG.replace("<chroma>", r#"<chroma xmlns="unknown">"#),
            CONFIG.replace("</FermAct>", "</Wrong>"),
        ] {
            assert!(ChromaConfig::from_xml(&invalid).is_err(), "{invalid}");
        }
    }
}
