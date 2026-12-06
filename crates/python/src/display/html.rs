//! Escaped HTML fragments for notebook displays.

use std::fmt::Write;

pub(crate) fn card(title: &str, subtitle: &str, rows: &[(&str, String)]) -> String {
    let mut body = String::new();
    for (name, value) in rows {
        write!(
            body,
            "<tr><th scope='row'>{}</th><td>{}</td></tr>",
            escape(name),
            escape(value)
        )
        .unwrap();
    }
    format!(
        r#"<section class="symrs-card" style="border:1px solid currentColor;border-inline-start:4px solid #0d9488;border-radius:6px;padding:.7em 1em;max-width:max-content;overflow-x:auto"><strong>{}</strong><div>{}</div><table><tbody>{body}</tbody></table></section>"#,
        escape(title),
        escape(subtitle)
    )
}

pub(crate) fn table(headers: &[&str], rows: &[Vec<String>]) -> String {
    let mut out = String::from("<table><thead><tr>");
    for name in headers {
        write!(out, "<th scope='col'>{}</th>", escape(name)).unwrap();
    }
    out.push_str("</tr></thead><tbody>");
    for row in rows {
        out.push_str("<tr>");
        for value in row {
            write!(out, "<td>{}</td>", escape(value)).unwrap();
        }
        out.push_str("</tr>");
    }
    out.push_str("</tbody></table>");
    out
}

pub(crate) enum Tone {
    Success,
    Caution,
}

pub(crate) fn badge(label: &str, tone: Tone) -> String {
    let color = match tone {
        Tone::Success => "#0d9488",
        Tone::Caution => "#d97706",
    };
    format!(
        r#"<span class="symrs-badge" style="border:1px solid {color};border-radius:1em;padding:.1em .6em">{}</span>"#,
        escape(label)
    )
}

/// `body` must be a fragment produced by another renderer.
pub(crate) fn details(summary: &str, body: &str) -> String {
    format!(
        "<details><summary>{}</summary>{body}</details>",
        escape(summary)
    )
}

/// Premises are recursive `gentzen_tree` fragments, not unescaped user input.
pub(crate) fn gentzen_tree(conclusion: &str, rule: &str, premises: &[String]) -> String {
    format!(
        r#"<div class="symrs-inference" style="display:inline-flex;flex-direction:column;align-items:center;margin:.3em"><div style="display:flex;align-items:flex-end;gap:.8em">{}</div><div style="border-top:1.5px solid currentColor;padding:.15em .5em">{} <small>{}</small></div></div>"#,
        premises.join(""),
        escape(conclusion),
        escape(rule)
    )
}

/// Escape text for both HTML and XML 1.0, including malformed control characters.
pub(crate) fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            '\t' | '\n' | '\r' => out.push(ch),
            '\0'..='\u{1f}' | '\u{fffe}' | '\u{ffff}' => out.push('�'),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_proofs_and_tables_keep_text_out_of_markup() {
        let atom = "x < y & z";
        let escaped = "x &lt; y &amp; z";
        let premise = gentzen_tree(atom, "ax", &[]);
        let proof = gentzen_tree("conclusion", "rule", &[premise]);
        assert_eq!(proof.matches("symrs-inference").count(), 2);
        assert!(proof.contains(escaped));
        let trace = details(atom, &table(&[atom], &[vec![atom.into()]]));
        assert_eq!(trace.matches(escaped).count(), 3);
        assert!(trace.contains("<summary>"));
        assert!(
            card(atom, atom, &[(atom, atom.into())])
                .matches(escaped)
                .count()
                == 4
        );
        for tone in [Tone::Success, Tone::Caution] {
            assert!(badge(atom, tone).contains(escaped));
        }
    }
}
