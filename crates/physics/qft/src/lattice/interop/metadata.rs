use super::{
    ExchangeError,
    xml::{self, Element},
};

const ILDG_NAMESPACE: &str = "http://www.lqcd.org/ildg";
const SCHEMA_INSTANCE: &str = "http://www.w3.org/2001/XMLSchema-instance";
const DIMENSIONS: [&str; 4] = ["lx", "ly", "lz", "lt"];

/// ILDG v1.0 `ildg-format` metadata for four-dimensional `su3gauge` fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IldgFormat {
    dimensions: [u32; 4],
    precision: u32,
    payload_bytes: u64,
}

impl IldgFormat {
    /// Construct metadata with 32- or 64-bit real components and extents `[x, y, z, t]`.
    ///
    /// # Errors
    /// Rejects unsupported precision, zero extents, or a payload length exceeding `u64`.
    pub fn new(precision: u32, dimensions: [u32; 4]) -> Result<Self, ExchangeError> {
        if !matches!(precision, 32 | 64) {
            return Err(ExchangeError::Schema(
                "ILDG precision must be 32 or 64 bits".into(),
            ));
        }
        if dimensions.contains(&0) {
            return Err(ExchangeError::Schema(
                "ILDG extents must be positive".into(),
            ));
        }
        // Per site: four links, each a 3×3 complex matrix with no compression.
        let bytes_per_site = u64::from(precision / 8) * 4 * 3 * 3 * 2;
        let payload_bytes = dimensions
            .into_iter()
            .try_fold(bytes_per_site, |bytes, extent| {
                bytes.checked_mul(u64::from(extent))
            })
            .ok_or(ExchangeError::Limit("ILDG binary payload length"))?;
        Ok(Self {
            dimensions,
            precision,
            payload_bytes,
        })
    }

    /// Read one `ildgFormat` XML document. No schema or external references are loaded.
    ///
    /// # Errors
    /// Rejects malformed XML, unsupported fields, invalid extents or precision, and overflow.
    pub fn from_xml(text: &str) -> Result<Self, ExchangeError> {
        let root = xml::parse(text)?;
        versioned_root(&root, "ildgFormat")?;
        let mut schema = false;
        let mut schema_prefix = false;
        for (name, value) in &root.attributes {
            match (name.as_str(), value.as_str()) {
                ("xmlns", ILDG_NAMESPACE) => {}
                ("xmlns:xsi", SCHEMA_INSTANCE) => schema_prefix = true,
                ("xsi:schemaLocation", _) => schema = true,
                _ => {
                    return Err(ExchangeError::Schema(format!(
                        "unsupported ILDG root attribute {name}"
                    )));
                }
            }
        }
        if schema && !schema_prefix {
            return Err(ExchangeError::Schema(
                "undeclared xsi namespace in ildgFormat".into(),
            ));
        }
        root.only_children(&["version", "field", "precision", "lx", "ly", "lz", "lt"])?;
        if root.require("field")?.scalar()? != "su3gauge" {
            return Err(ExchangeError::Schema(
                "ILDG supports only the su3gauge field".into(),
            ));
        }
        let mut dimensions = [0; 4];
        for (extent, tag) in dimensions.iter_mut().zip(DIMENSIONS) {
            *extent = number(root.require(tag)?)?;
        }
        Self::new(number(root.require("precision")?)?, dimensions)
    }

    /// Write `ildgFormat` v1.0 XML with the ILDG namespace.
    pub fn to_xml(self) -> String {
        let mut root = Element::container(
            "ildgFormat",
            vec![
                Element::leaf("version", "1.0"),
                Element::leaf("field", "su3gauge"),
                Element::leaf("precision", self.precision.to_string()),
            ],
        );
        root.attributes
            .push(("xmlns".into(), ILDG_NAMESPACE.into()));
        root.children.extend(
            DIMENSIONS
                .into_iter()
                .zip(self.dimensions)
                .map(|(name, n)| Element::leaf(name, n.to_string())),
        );
        root.document()
    }

    pub fn dimensions(self) -> [u32; 4] {
        self.dimensions
    }
    pub fn precision(self) -> u32 {
        self.precision
    }
    /// Expected byte length of `ildg-binary-data` (no LIME header or padding).
    pub fn payload_bytes(self) -> u64 {
        self.payload_bytes
    }
}

/// Two unsigned 32-bit words stored by SciDAC in a `scidac-checksum` record.
/// This type exchanges the XML metadata; it neither computes nor validates data checksums.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScidacChecksum {
    pub suma: u32,
    pub sumb: u32,
}

impl ScidacChecksum {
    /// Read `scidacChecksum` v1.0 XML with hexadecimal `suma` and `sumb` words.
    ///
    /// # Errors
    /// Rejects malformed XML or unsupported checksum metadata.
    pub fn from_xml(text: &str) -> Result<Self, ExchangeError> {
        let root = xml::parse(text)?;
        versioned_root(&root, "scidacChecksum")?;
        root.no_attributes()?;
        root.only_children(&["version", "suma", "sumb"])?;
        let word = |name| {
            let scalar = root.require(name)?.scalar()?;
            if scalar.is_empty()
                || scalar.len() > 8
                || !scalar.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return Err(ExchangeError::Schema(format!(
                    "<{name}> must be 1–8 hexadecimal digits"
                )));
            }
            u32::from_str_radix(scalar, 16)
                .map_err(|_| ExchangeError::Schema(format!("invalid <{name}> word")))
        };
        Ok(Self {
            suma: word("suma")?,
            sumb: word("sumb")?,
        })
    }

    /// Write `scidacChecksum` v1.0 XML with eight hexadecimal digits per word.
    pub fn to_xml(self) -> String {
        Element::container(
            "scidacChecksum",
            vec![
                Element::leaf("version", "1.0"),
                Element::leaf("suma", format!("{:08x}", self.suma)),
                Element::leaf("sumb", format!("{:08x}", self.sumb)),
            ],
        )
        .document()
    }
}

fn versioned_root(root: &Element, expected: &str) -> Result<(), ExchangeError> {
    if root.name != expected || root.require("version")?.scalar()? != "1.0" {
        return Err(ExchangeError::Schema(format!(
            "expected <{expected}> version 1.0"
        )));
    }
    Ok(())
}

pub(super) fn number<T: std::str::FromStr>(element: &Element) -> Result<T, ExchangeError> {
    element
        .scalar()?
        .parse()
        .map_err(|_| ExchangeError::Schema(format!("invalid number in <{}>", element.name)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ildg_standard_namespace_and_byte_count() {
        let text = concat!(
            r#"<?xml version="1.0" encoding="UTF-8"?>"#,
            r#"<ildgFormat xmlns="http://www.lqcd.org/ildg" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance""#,
            r#" xsi:schemaLocation="http://www.lqcd.org/ildg filefmt.xsd">"#,
            "<version>1.0</version><field>su3gauge</field><precision>64</precision>",
            "<lx>2</lx><ly>3</ly><lz>4</lz><lt>8</lt></ildgFormat>",
        );
        let meta = IldgFormat::from_xml(text).unwrap();
        assert_eq!(meta.dimensions(), [2, 3, 4, 8]);
        assert_eq!(meta.payload_bytes(), 110_592);
        assert_eq!(IldgFormat::from_xml(&meta.to_xml()).unwrap(), meta);
        assert!(IldgFormat::from_xml(&text.replace("su3gauge", "su2gauge")).is_err());
        assert!(IldgFormat::from_xml(&text.replace("</lx>", "</lx><lx>2</lx>")).is_err());
        assert!(IldgFormat::new(32, [u32::MAX; 4]).is_err());
        assert!(IldgFormat::new(32, [0, 1, 1, 1]).is_err());
    }

    #[test]
    fn scidac_words_are_hex_not_decimal() {
        let meta = ScidacChecksum {
            suma: 0x11,
            sumb: u32::MAX,
        };
        let xml = meta.to_xml();
        assert!(xml.contains("<suma>00000011</suma>"));
        assert_eq!(ScidacChecksum::from_xml(&xml).unwrap(), meta);
        assert!(ScidacChecksum::from_xml(&xml.replace("ffffffff", "1ffffffff")).is_err());
    }
}
