//! Import of Feynman graph topologies from Graphviz DOT text.
//!
//! [`crate::graph::FeynmanGraph::from_dot`] accepts the directed DOT subset used for physics
//! diagrams. A `digraph` contains node statements, edge statements, and the
//! `graph`, `node`, and `edge` attribute defaults of Graphviz. The parser
//! understands quoted and bare identifiers, `node:port[:compass]` endpoint
//! suffixes, edge chains, comments, and the usual optional separators.
//!
//! Internal vertices are ordinary nodes. A node marked `style=invis` (the
//! canonical external-state marker) or `external=true` is an external vertex:
//! its single incident edge becomes an [`crate::graph::ExternalLeg`] on the interaction
//! vertex at the other end. The leg keeps the external node name as its
//! momentum label unless the edge or node supplies `momentum=...`. Its
//! `particle` is retained, and an internal-to-external arrow marks the leg
//! outgoing.
//!
//! Edge attributes understood by the physics layer:
//!
//! - `id`: non-negative integer ordering internal propagators. When present on
//!   one internal edge it must be present on all of them; the canonical
//!   denominator order is the ascending `id` order.
//! - `particle`: flavor tag stored on internal edges and external legs.
//! - `mass` / `mass_squared`: optional squared-mass label, given as an integer,
//!   a rational number, or a symbol name. Unlabelled edges are massless.
//! - `dir`: `forward` (directed), `back` (directed with reversed endpoints), or
//!   `none` (undirected, the default). External legs take their outgoing flag
//!   from the raw `->` arrow; `id` on an external edge is ignored.
//! - `lmb_id`: loop-momentum-basis slot. When supplied, the labelled edges must
//!   form a complete basis `0..L-1` for the graph's `L` loops; the read-only
//!   metadata is exposed by [`crate::graph::InternalEdge::loop_momentum_id`] but does not
//!   affect canonical identity or [`crate::graph::FeynmanGraph::route_momenta`].
//! - `int_id` (aliases `vertex_rule`, `rule`) on a node: interaction-rule id
//!   stored as the vertex color, so it participates in canonicalization.
//!
//! Other Graphviz or HEP attributes (`label`, `shape`, `pdg`, `is_cut`, ...)
//! are presentation or model metadata and are ignored here.

use std::{collections::BTreeMap, mem};

use super::GraphError;

/// Attribute map with lowercased keys; last assignment wins as in Graphviz.
pub(crate) type Attrs = BTreeMap<String, String>;

pub(crate) struct NodeDef {
    pub(crate) name: String,
    pub(crate) attrs: Attrs,
    pub(crate) line: usize,
    pub(crate) column: usize,
}

pub(crate) struct EdgeDef {
    pub(crate) from: String,
    pub(crate) to: String,
    pub(crate) attrs: Attrs,
    pub(crate) line: usize,
    pub(crate) column: usize,
}

pub(crate) struct DotDocument {
    pub(crate) nodes: Vec<NodeDef>,
    pub(crate) edges: Vec<EdgeDef>,
}

struct DotParser<'a> {
    lexer: Lexer<'a>,
    token: Token,
    pub(crate) nodes: Vec<NodeDef>,
    node_index: BTreeMap<String, usize>,
    pub(crate) edges: Vec<EdgeDef>,
    node_defaults: Attrs,
    edge_defaults: Attrs,
}

impl<'a> DotParser<'a> {
    fn new(input: &'a str) -> Result<Self, GraphError> {
        let mut lexer = Lexer::new(input);
        let token = lexer.next_token()?;
        Ok(Self {
            lexer,
            token,
            nodes: Vec::new(),
            node_index: BTreeMap::new(),
            edges: Vec::new(),
            node_defaults: Attrs::new(),
            edge_defaults: Attrs::new(),
        })
    }

    fn parse(mut self) -> Result<DotDocument, GraphError> {
        self.consume_keyword("strict")?;
        if !self.consume_keyword("digraph")? {
            return Err(self.error_here("expected 'digraph'"));
        }
        if self.is_id_token() {
            self.advance()?;
        }
        self.expect(TokenKind::LBrace, "'{'")?;
        while !matches!(self.token.kind, TokenKind::RBrace) {
            if matches!(self.token.kind, TokenKind::Eof) {
                return Err(self.error_here("unterminated graph body"));
            }
            self.parse_statement()?;
        }
        self.expect(TokenKind::RBrace, "'}' or a statement")?;
        if !matches!(self.token.kind, TokenKind::Eof) {
            return Err(self.error_here("trailing input after the graph"));
        }
        Ok(DotDocument {
            nodes: self.nodes,
            edges: self.edges,
        })
    }

    fn parse_statement(&mut self) -> Result<(), GraphError> {
        if let TokenKind::Ident(word) = &self.token.kind {
            let keyword = word.to_ascii_lowercase();
            if matches!(keyword.as_str(), "graph" | "node" | "edge") {
                let next = self.peek_kind()?;
                if matches!(next, TokenKind::LBracket) {
                    self.parse_default_statement(&keyword)?;
                    return Ok(());
                }
                if matches!(next, TokenKind::Equals) {
                    self.parse_assignment()?;
                    return Ok(());
                }
            } else if keyword == "subgraph" {
                return Err(self.error_here("subgraphs are not supported"));
            }
        }
        if matches!(self.peek_kind()?, TokenKind::Equals) {
            self.parse_assignment()?;
            return Ok(());
        }
        self.parse_node_or_edge()
    }

    fn parse_default_statement(&mut self, keyword: &str) -> Result<(), GraphError> {
        self.advance()?;
        let attrs = self.parse_attr_lists()?;
        match keyword {
            "node" => merge(&mut self.node_defaults, attrs),
            "edge" => merge(&mut self.edge_defaults, attrs),
            _ => {}
        }
        self.eat_semicolon()?;
        Ok(())
    }

    fn parse_assignment(&mut self) -> Result<(), GraphError> {
        self.take_id("an attribute name")?;
        self.expect(TokenKind::Equals, "'='")?;
        self.take_id("an attribute value")?;
        self.eat_semicolon()
    }

    fn parse_node_or_edge(&mut self) -> Result<(), GraphError> {
        let (line, column) = (self.token.line, self.token.column);
        let first = self.parse_endpoint()?;
        if matches!(self.token.kind, TokenKind::Arrow) {
            let mut chain = vec![first];
            while matches!(self.token.kind, TokenKind::Arrow) {
                self.advance()?;
                chain.push(self.parse_endpoint()?);
            }
            let mut attrs = self.edge_defaults.clone();
            merge(&mut attrs, self.parse_attr_lists()?);
            for pair in chain.windows(2) {
                self.ensure_node(&pair[0], line, column);
                self.ensure_node(&pair[1], line, column);
                self.edges.push(EdgeDef {
                    from: pair[0].clone(),
                    to: pair[1].clone(),
                    attrs: attrs.clone(),
                    line,
                    column,
                });
            }
        } else {
            let attrs = self.parse_attr_lists()?;
            let index = self.ensure_node(&first, line, column);
            merge(&mut self.nodes[index].attrs, attrs);
        }
        self.eat_semicolon()
    }

    fn ensure_node(&mut self, name: &str, line: usize, column: usize) -> usize {
        if let Some(&index) = self.node_index.get(name) {
            return index;
        }
        let index = self.nodes.len();
        self.nodes.push(NodeDef {
            name: name.to_owned(),
            attrs: self.node_defaults.clone(),
            line,
            column,
        });
        self.node_index.insert(name.to_owned(), index);
        index
    }

    fn parse_endpoint(&mut self) -> Result<String, GraphError> {
        let name = self.take_id("a node name")?;
        if matches!(self.token.kind, TokenKind::Colon) {
            self.advance()?;
            self.take_id("a port name")?;
            if matches!(self.token.kind, TokenKind::Colon) {
                self.advance()?;
                self.take_id("a compass point")?;
            }
        }
        Ok(name)
    }

    fn parse_attr_lists(&mut self) -> Result<Attrs, GraphError> {
        let mut attrs = Attrs::new();
        while matches!(self.token.kind, TokenKind::LBracket) {
            self.advance()?;
            while !matches!(self.token.kind, TokenKind::RBracket) {
                let key = self.take_id("an attribute name")?.to_ascii_lowercase();
                let value = if matches!(self.token.kind, TokenKind::Equals) {
                    self.advance()?;
                    self.take_id("an attribute value")?
                } else {
                    "true".to_owned()
                };
                attrs.insert(key, value);
                if matches!(self.token.kind, TokenKind::Comma | TokenKind::Semicolon) {
                    self.advance()?;
                }
            }
            self.expect(TokenKind::RBracket, "']'")?;
        }
        Ok(attrs)
    }

    fn consume_keyword(&mut self, keyword: &str) -> Result<bool, GraphError> {
        if matches!(&self.token.kind, TokenKind::Ident(word) if word.eq_ignore_ascii_case(keyword))
        {
            self.advance()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn is_id_token(&self) -> bool {
        matches!(
            self.token.kind,
            TokenKind::Ident(_) | TokenKind::Quoted(_) | TokenKind::Number(_)
        )
    }

    fn take_id(&mut self, what: &str) -> Result<String, GraphError> {
        let text = match &self.token.kind {
            TokenKind::Ident(text) | TokenKind::Quoted(text) | TokenKind::Number(text) => {
                text.clone()
            }
            _ => return Err(self.error_here(format!("expected {what}"))),
        };
        self.advance()?;
        Ok(text)
    }

    fn peek_kind(&self) -> Result<TokenKind, GraphError> {
        Ok(self.lexer.clone().next_token()?.kind)
    }

    fn expect(&mut self, expected: TokenKind, what: &str) -> Result<(), GraphError> {
        if mem::discriminant(&self.token.kind) != mem::discriminant(&expected) {
            return Err(self.error_here(format!("expected {what}")));
        }
        self.advance()
    }

    fn eat_semicolon(&mut self) -> Result<(), GraphError> {
        if matches!(self.token.kind, TokenKind::Semicolon) {
            self.advance()?;
        }
        Ok(())
    }

    fn advance(&mut self) -> Result<(), GraphError> {
        self.token = self.lexer.next_token()?;
        Ok(())
    }

    fn error_here(&self, message: impl Into<String>) -> GraphError {
        GraphError::DotSyntax {
            line: self.token.line,
            column: self.token.column,
            message: message.into(),
        }
    }
}

fn merge(target: &mut Attrs, source: Attrs) {
    target.extend(source);
}

#[derive(Clone, Debug, PartialEq)]
enum TokenKind {
    Ident(String),
    Quoted(String),
    Number(String),
    Arrow,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semicolon,
    Comma,
    Equals,
    Colon,
    Eof,
}

struct Token {
    kind: TokenKind,
    pub(crate) line: usize,
    pub(crate) column: usize,
}

#[derive(Clone)]
struct Lexer<'a> {
    input: &'a [u8],
    position: usize,
    pub(crate) line: usize,
    pub(crate) column: usize,
}

impl<'a> Lexer<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input: input.as_bytes(),
            position: 0,
            line: 1,
            column: 1,
        }
    }

    fn next_token(&mut self) -> Result<Token, GraphError> {
        self.skip_trivia()?;
        let (line, column) = (self.line, self.column);
        let Some(byte) = self.peek() else {
            return Ok(Token {
                kind: TokenKind::Eof,
                line,
                column,
            });
        };
        let kind = match byte {
            b'{' => self.single(TokenKind::LBrace),
            b'}' => self.single(TokenKind::RBrace),
            b'[' => self.single(TokenKind::LBracket),
            b']' => self.single(TokenKind::RBracket),
            b';' => self.single(TokenKind::Semicolon),
            b',' => self.single(TokenKind::Comma),
            b'=' => self.single(TokenKind::Equals),
            b':' => self.single(TokenKind::Colon),
            b'-' if self.peek_next() == Some(b'>') => {
                self.bump();
                self.bump();
                TokenKind::Arrow
            }
            b'"' => TokenKind::Quoted(self.quoted(line, column)?),
            byte if is_id_start(byte) => TokenKind::Ident(self.identifier()?),
            byte if byte.is_ascii_digit()
                || (byte == b'-' && self.peek_next().is_some_and(is_number_start))
                || (byte == b'.' && self.peek_next().is_some_and(|next| next.is_ascii_digit())) =>
            {
                TokenKind::Number(self.number())
            }
            _ => {
                return Err(GraphError::DotSyntax {
                    line,
                    column,
                    message: format!("unexpected character {:?}", byte as char),
                });
            }
        };
        Ok(Token { kind, line, column })
    }

    fn single(&mut self, kind: TokenKind) -> TokenKind {
        self.bump();
        kind
    }

    fn identifier(&mut self) -> Result<String, GraphError> {
        let start = self.position;
        while self.peek().is_some_and(is_id_continue) {
            self.bump();
        }
        String::from_utf8(self.input[start..self.position].to_vec()).map_err(|_| {
            GraphError::DotSyntax {
                line: self.line,
                column: self.column,
                message: "identifier is not valid UTF-8".to_owned(),
            }
        })
    }

    fn number(&mut self) -> String {
        let start = self.position;
        if self.peek() == Some(b'-') {
            self.bump();
        }
        while self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
            self.bump();
        }
        if self.peek() == Some(b'.') {
            self.bump();
            while self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                self.bump();
            }
        }
        String::from_utf8_lossy(&self.input[start..self.position]).into_owned()
    }

    fn quoted(&mut self, line: usize, column: usize) -> Result<String, GraphError> {
        self.bump();
        let mut bytes = Vec::new();
        loop {
            let Some(byte) = self.peek() else {
                return Err(GraphError::DotSyntax {
                    line,
                    column,
                    message: "unterminated quoted string".to_owned(),
                });
            };
            self.bump();
            match byte {
                b'"' => break,
                b'\\' => {
                    let Some(escaped) = self.peek() else {
                        return Err(GraphError::DotSyntax {
                            line,
                            column,
                            message: "unterminated escape sequence".to_owned(),
                        });
                    };
                    self.bump();
                    match escaped {
                        b'n' => bytes.push(b'\n'),
                        b't' => bytes.push(b'\t'),
                        b'r' => bytes.push(b'\r'),
                        b'\n' => {}
                        other => bytes.push(other),
                    }
                }
                other => bytes.push(other),
            }
        }
        String::from_utf8(bytes).map_err(|_| GraphError::DotSyntax {
            line,
            column,
            message: "quoted string is not valid UTF-8".to_owned(),
        })
    }

    fn skip_trivia(&mut self) -> Result<(), GraphError> {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r' | b'\n') => self.bump(),
                Some(b'#') => self.skip_line(),
                Some(b'/') if self.peek_next() == Some(b'/') => {
                    self.skip_line();
                }
                Some(b'/') if self.peek_next() == Some(b'*') => self.skip_block_comment()?,
                _ => return Ok(()),
            }
        }
    }

    fn skip_line(&mut self) {
        while self.peek().is_some_and(|byte| byte != b'\n') {
            self.bump();
        }
    }

    fn skip_block_comment(&mut self) -> Result<(), GraphError> {
        let (line, column) = (self.line, self.column);
        self.bump();
        self.bump();
        loop {
            match (self.peek(), self.peek_next()) {
                (Some(b'*'), Some(b'/')) => {
                    self.bump();
                    self.bump();
                    return Ok(());
                }
                (Some(_), _) => self.bump(),
                (None, _) => {
                    return Err(GraphError::DotSyntax {
                        line,
                        column,
                        message: "unterminated block comment".to_owned(),
                    });
                }
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.input.get(self.position).copied()
    }

    fn peek_next(&self) -> Option<u8> {
        self.input.get(self.position + 1).copied()
    }

    fn bump(&mut self) {
        let Some(byte) = self.peek() else {
            return;
        };
        self.position += 1;
        if byte == b'\n' {
            self.line += 1;
            self.column = 1;
        } else {
            self.column += 1;
        }
    }
}

fn is_id_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_' || byte >= 0x80
}

fn is_id_continue(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte >= 0x80
}

fn is_number_start(byte: u8) -> bool {
    byte.is_ascii_digit() || byte == b'.'
}

/// Parses one DOT document.
pub(crate) fn parse(input: &str) -> Result<DotDocument, GraphError> {
    DotParser::new(input)?.parse()
}
