use super::SmtLib2Error;

// Recursive let lowering (including scope cloning) needs a bounded native stack.
pub(super) const MAX_NESTING: usize = 128;

pub(super) struct Form<'s> {
    offset: usize,
    kind: Kind<'s>,
}

enum Kind<'s> {
    List(Vec<Form<'s>>),
    Simple(&'s str),
    Quoted(&'s str),
    Number(&'s str),
    Keyword(&'s str),
    String,
}

impl<'s> Form<'s> {
    pub(super) fn call(&self) -> Result<(&Self, &[Self]), SmtLib2Error> {
        self.list()?
            .split_first()
            .ok_or_else(|| self.error("expected a nonempty application"))
    }

    pub(super) fn list(&self) -> Result<&[Self], SmtLib2Error> {
        self.as_list()
            .ok_or_else(|| self.error("expected a parenthesized list"))
    }

    pub(super) fn as_list(&self) -> Option<&[Self]> {
        match &self.kind {
            Kind::List(values) => Some(values),
            _ => None,
        }
    }

    pub(super) fn simple(&self) -> Option<&'s str> {
        match self.kind {
            Kind::Simple(name) => Some(name),
            _ => None,
        }
    }

    pub(super) fn symbol(&self) -> Result<&'s str, SmtLib2Error> {
        match self.kind {
            Kind::Simple(name) if !reserved(name) => Ok(name),
            Kind::Quoted(name) => Ok(name),
            _ => Err(self.error("expected a symbol")),
        }
    }

    pub(super) fn number(&self) -> Option<&'s str> {
        match self.kind {
            Kind::Number(number) => Some(number),
            _ => None,
        }
    }

    pub(super) fn is_keyword(&self) -> bool {
        self.keyword().is_some()
    }

    pub(super) fn keyword(&self) -> Option<&'s str> {
        match self.kind {
            Kind::Keyword(name) => Some(name),
            _ => None,
        }
    }

    pub(super) fn error(&self, message: impl Into<String>) -> SmtLib2Error {
        SmtLib2Error::input(self.offset, message)
    }
}

pub(super) fn unquoted_symbol(name: &str) -> bool {
    simple_symbol(name) && !reserved(name) && !name.starts_with(['@', '.'])
}

pub(super) fn valid_quoted_symbol(name: &str) -> bool {
    name.bytes().all(|byte| {
        matches!(byte, b'\t' | b'\r' | b'\n' | b' '..=b'~') && !matches!(byte, b'|' | b'\\')
    })
}

pub(super) struct Reader<'s> {
    script: &'s str,
    model: bool,
    offset: usize,
}

impl<'s> Reader<'s> {
    pub(super) fn new(script: &'s str) -> Self {
        Self {
            script,
            offset: 0,
            model: false,
        }
    }

    pub(super) fn model(script: &'s str) -> Self {
        Self {
            model: true,
            ..Self::new(script)
        }
    }

    pub(super) fn next(&mut self) -> Result<Option<Form<'s>>, SmtLib2Error> {
        symrs_core::check_cancelled()?;
        self.skip_trivia();
        self.peek().map(|_| self.form(0)).transpose()
    }

    fn form(&mut self, depth: usize) -> Result<Form<'s>, SmtLib2Error> {
        symrs_core::check_cancelled()?;
        let offset = self.offset;
        if depth > MAX_NESTING {
            return Err(SmtLib2Error::input(
                offset,
                "S-expression exceeds nesting limit",
            ));
        }
        let kind = match self.peek() {
            Some(b'(') => Kind::List(self.list(depth)?),
            Some(b')') => {
                return Err(SmtLib2Error::input(
                    offset,
                    "unexpected closing parenthesis",
                ));
            }
            Some(b'|') => Kind::Quoted(self.quoted_symbol()?),
            Some(b'"') => {
                self.string()?;
                Kind::String
            }
            Some(_) => self.atom()?,
            None => return Err(SmtLib2Error::input(offset, "unexpected end of script")),
        };
        Ok(Form { offset, kind })
    }

    fn list(&mut self, depth: usize) -> Result<Vec<Form<'s>>, SmtLib2Error> {
        let offset = self.offset;
        self.offset += 1;
        let mut forms = Vec::new();
        loop {
            self.skip_trivia();
            match self.peek() {
                Some(b')') => {
                    self.offset += 1;
                    return Ok(forms);
                }
                None => return Err(SmtLib2Error::input(offset, "unclosed parenthesis")),
                _ => forms.push(self.form(depth + 1)?),
            }
        }
    }

    fn quoted_symbol(&mut self) -> Result<&'s str, SmtLib2Error> {
        let offset = self.offset;
        let start = offset + 1;
        let end = self.script[start..]
            .find('|')
            .map(|n| start + n)
            .ok_or_else(|| SmtLib2Error::input(offset, "unclosed quoted symbol"))?;
        let name = &self.script[start..end];
        if !valid_quoted_symbol(name) {
            return Err(SmtLib2Error::input(
                offset,
                "invalid character in quoted symbol",
            ));
        }
        self.offset = end + 1;
        Ok(name)
    }

    fn string(&mut self) -> Result<(), SmtLib2Error> {
        let offset = self.offset;
        self.offset += 1;
        while let Some(byte) = self.peek() {
            self.offset += 1;
            if byte == b'"' {
                if self.peek() != Some(b'"') {
                    return Ok(());
                }
                self.offset += 1;
            }
        }
        Err(SmtLib2Error::input(offset, "unclosed string"))
    }

    fn atom(&mut self) -> Result<Kind<'s>, SmtLib2Error> {
        let offset = self.offset;
        while self
            .peek()
            .is_some_and(|byte| !space(byte) && !matches!(byte, b'(' | b')' | b';' | b'|' | b'"'))
        {
            self.offset += 1;
        }
        let atom = &self.script[offset..self.offset];
        if let Some(key) = atom.strip_prefix(':').filter(|key| simple_symbol(key)) {
            Ok(Kind::Keyword(key))
        } else if self.model
            && let Some(decimal) = atom.strip_suffix('?')
            && exact_number(decimal)
        {
            // A truncated decimal is only a candidate point, never a proof of equality.
            Ok(Kind::Number(decimal))
        } else if exact_number(atom) {
            Ok(Kind::Number(atom))
        } else if simple_symbol(atom) {
            Ok(Kind::Simple(atom))
        } else {
            Err(SmtLib2Error::input(offset, "invalid or unsupported token"))
        }
    }

    fn skip_trivia(&mut self) {
        loop {
            match self.peek() {
                Some(byte) if space(byte) => self.offset += 1,
                Some(b';') => {
                    while self
                        .peek()
                        .is_some_and(|byte| !matches!(byte, b'\r' | b'\n'))
                    {
                        self.offset += 1;
                    }
                }
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.script.as_bytes().get(self.offset).copied()
    }
}

fn reserved(name: &str) -> bool {
    matches!(
        name,
        "!" | "_"
            | "as"
            | "BINARY"
            | "DECIMAL"
            | "exists"
            | "HEXADECIMAL"
            | "forall"
            | "let"
            | "match"
            | "NUMERAL"
            | "par"
            | "STRING"
    )
}

fn space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r' | b'\n')
}

fn simple_symbol(atom: &str) -> bool {
    fn letter(byte: u8) -> bool {
        byte.is_ascii_alphabetic() || b"~!@$%^&*_-+=<>.?/".contains(&byte)
    }
    let mut bytes = atom.bytes();
    bytes.next().is_some_and(letter) && bytes.all(|byte| letter(byte) || byte.is_ascii_digit())
}

fn exact_number(atom: &str) -> bool {
    fn numeral(digits: &str) -> bool {
        !digits.is_empty()
            && (digits == "0" || !digits.starts_with('0'))
            && digits.bytes().all(|byte| byte.is_ascii_digit())
    }
    match atom.split_once('.') {
        Some((whole, fraction)) => {
            numeral(whole)
                && !fraction.is_empty()
                && fraction.bytes().all(|byte| byte.is_ascii_digit())
        }
        None => numeral(atom),
    }
}
