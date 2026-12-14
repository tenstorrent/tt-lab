// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! JSON parsing: enough for Hugging Face's config, tokenizer and safetensors files and serve's requests (untrusted
//! input), into a Value.
//! Numbers: JSON's grammar first (no leading zeros, `inf` or `nan`), then the longest decimal form ("1." included) as
//! the nearest double, refused if it rounds to infinity or underflows to zero.
//!
//! Writing: a value as compact JSON, as Rust's serde_json writes it (write_value): members in their order, integers as
//! written, other numbers in the shortest form that reads back the same ("1.5", "3.0", "1e21", "1e-7"), strings with
//! control characters escaped and bytes that aren't well-formed UTF-8 as U+FFFD, one each.

/// Containers deeper than this are refused.
const MAX_DEPTH: usize = 64;

/// Why a parse stopped, at the byte offset it gives.
#[derive(Clone, Copy)]
enum Refusal {
    Trailing,
    Malformed,
    BadUEscape,
    Unterminated,
    Control,
    Unpaired,
    BadEscape,
    TooDeep,
    Missing,
    MalformedValue,
    NotUtf8,
}

impl Refusal {
    fn message(self) -> &'static str {
        match self {
            Refusal::Trailing => "trailing bytes after JSON",
            Refusal::Malformed => "malformed JSON",
            Refusal::BadUEscape => "bad \\u escape",
            Refusal::Unterminated => "unterminated string",
            Refusal::Control => "control character in string",
            Refusal::Unpaired => "unpaired surrogate",
            Refusal::BadEscape => "bad string escape",
            Refusal::TooDeep => "JSON nested too deeply",
            Refusal::Missing => "missing JSON value",
            Refusal::MalformedValue => "malformed JSON value",
            Refusal::NotUtf8 => "JSON text is not UTF-8",
        }
    }
}

/// A parse: the text and where it is.
struct Parser<'a> {
    text: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    /// The current byte, consumed; none at the end.
    fn next(&mut self) -> Option<u8> {
        let c = *self.text.get(self.at)?;
        self.at += 1;
        Some(c)
    }

    fn skip_space(&mut self) {
        while matches!(self.text.get(self.at), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.at += 1;
        }
    }

    /// `c` after any space, consumed if it is there.
    fn consume(&mut self, c: u8) -> bool {
        self.skip_space();
        if self.text.get(self.at) == Some(&c) {
            self.at += 1;
            return true;
        }
        false
    }

    /// `word` at the current byte (no space skipped first), consumed if it is there.
    fn literal(&mut self, word: &[u8]) -> bool {
        if self.text[self.at..].starts_with(word) {
            self.at += word.len();
            return true;
        }
        false
    }

    /// Four hex digits of a \u escape.
    fn hex4(&mut self) -> Result<u32, Refusal> {
        let digits = self.text.get(self.at..self.at + 4).ok_or(Refusal::BadUEscape)?;
        let mut value = 0;
        for &c in digits {
            value = value * 16 + char::from(c).to_digit(16).ok_or(Refusal::BadUEscape)?;
        }
        self.at += 4;
        Ok(value)
    }

    /// A string literal, unescaped.
    fn string(&mut self) -> Result<Vec<u8>, Refusal> {
        if !self.consume(b'"') {
            return Err(Refusal::Malformed);
        }
        let mut bytes = Vec::new();
        loop {
            match self.next().ok_or(Refusal::Unterminated)? {
                b'"' => return Ok(bytes),
                0..=0x1f => return Err(Refusal::Control),
                b'\\' => {}
                c => {
                    bytes.push(c);
                    continue;
                }
            }
            // Each escape letter and the byte it stands for; 'u' is four hex digits (a surrogate pair for two).
            let simple = match self.next().ok_or(Refusal::Unterminated)? {
                c @ (b'"' | b'\\' | b'/') => c,
                b'b' => 0x08,
                b'f' => 0x0c,
                b'n' => b'\n',
                b'r' => b'\r',
                b't' => b'\t',
                b'u' => {
                    let mut codepoint = self.hex4()?;
                    if (0xd800..0xdc00).contains(&codepoint) {
                        if !self.literal(b"\\u") {
                            return Err(Refusal::Unpaired);
                        }
                        let low = self.hex4()?;
                        if !(0xdc00..0xe000).contains(&low) {
                            return Err(Refusal::Unpaired);
                        }
                        codepoint = 0x10000 + ((codepoint - 0xd800) << 10) + (low - 0xdc00);
                    } else if (0xdc00..0xe000).contains(&codepoint) {
                        return Err(Refusal::Unpaired);
                    }
                    let c = char::from_u32(codepoint).unwrap();
                    bytes.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                    continue;
                }
                _ => return Err(Refusal::BadEscape),
            };
            bytes.push(simple);
        }
    }

    /// A number at the current byte: JSON's grammar, then the longest decimal form and its range.
    fn number(&mut self) -> Result<Value, Refusal> {
        let text = self.text;
        let is_digit = |at: usize| text.get(at).is_some_and(u8::is_ascii_digit);
        let digits = self.at + usize::from(text[self.at] == b'-');
        if !is_digit(digits) || (text[digits] == b'0' && is_digit(digits + 1)) {
            return Err(Refusal::MalformedValue);
        }
        // The longest decimal form: digits, a point and digits, an exponent only with a digit after its sign.
        let mut end = digits;
        let mut nonzero = false;
        while is_digit(end) {
            nonzero = nonzero || text[end] != b'0';
            end += 1;
        }
        if text.get(end) == Some(&b'.') {
            end += 1;
            while is_digit(end) {
                nonzero = nonzero || text[end] != b'0';
                end += 1;
            }
        }
        if matches!(text.get(end), Some(b'e' | b'E')) {
            let mut e = end + 1;
            if matches!(text.get(e), Some(b'+' | b'-')) {
                e += 1;
            }
            if is_digit(e) {
                while is_digit(e) {
                    e += 1;
                }
                end = e;
            }
        }
        let number = &text[self.at..end];
        let value = decimal_value(number);
        if value.is_infinite() || (value == 0.0 && nonzero) {
            return Err(Refusal::MalformedValue);
        }
        self.at = end;
        Ok(Value::Number(value, number.to_vec()))
    }

    fn value(&mut self, depth: usize) -> Result<Value, Refusal> {
        if depth > MAX_DEPTH {
            return Err(Refusal::TooDeep);
        }
        self.skip_space();
        let Some(&c) = self.text.get(self.at) else { return Err(Refusal::Missing) };
        if c == b'"' {
            return Ok(Value::String(self.string()?));
        }
        if self.consume(b'{') {
            let mut members = Vec::new();
            if !self.consume(b'}') {
                loop {
                    let key = self.string()?;
                    if !self.consume(b':') {
                        return Err(Refusal::Malformed);
                    }
                    members.push((key, self.value(depth + 1)?));
                    if !self.consume(b',') {
                        break;
                    }
                }
                if !self.consume(b'}') {
                    return Err(Refusal::Malformed);
                }
            }
            return Ok(Value::Object(members));
        }
        if self.consume(b'[') {
            let mut items = Vec::new();
            if !self.consume(b']') {
                loop {
                    items.push(self.value(depth + 1)?);
                    if !self.consume(b',') {
                        break;
                    }
                }
                if !self.consume(b']') {
                    return Err(Refusal::Malformed);
                }
            }
            return Ok(Value::Array(items));
        }
        if self.literal(b"true") {
            return Ok(Value::True);
        }
        if self.literal(b"false") {
            return Ok(Value::False);
        }
        if self.literal(b"null") {
            return Ok(Value::Null);
        }
        self.number()
    }

    /// One JSON value and nothing after it but space.
    fn document(&mut self) -> Result<Value, Refusal> {
        let value = self.value(0)?;
        self.skip_space();
        if self.at != self.text.len() {
            return Err(Refusal::Trailing);
        }
        Ok(value)
    }
}

/// A decimal number's value, correctly rounded (its grammar checked: ASCII digits, '-', '.', 'e').
fn decimal_value(text: &[u8]) -> f64 {
    let parsed: Option<f64> = match core::str::from_utf8(text) {
        Ok(s) => s.parse().ok(),
        Err(_) => None,
    };
    match parsed {
        Some(value) => value,
        None => f64::NAN,
    }
}

/// A parsed JSON value. A number keeps its text as written; an object keeps its members in order, repeats included.
#[derive(Clone)]
pub enum Value {
    Null,
    False,
    True,
    Number(f64, Vec<u8>),
    String(Vec<u8>),
    Array(Vec<Value>),
    Object(Vec<(Vec<u8>, Value)>),
}

/// Why a value isn't what its reader needs.
pub type Error = String;

/// A message from its parts: literals and text that is already UTF-8 (parsed JSON, paths from the command line).
pub fn error(parts: &[&[u8]]) -> Error {
    String::from_utf8_lossy(&parts.concat()).into_owned()
}

impl Value {
    /// The first member named `key`; an error if there is none (or this isn't an object).
    pub fn at(&self, key: &[u8]) -> Result<&Value, Error> {
        for (name, member) in self.members() {
            if name[..] == *key {
                return Ok(member);
            }
        }
        Err(error(&[b"JSON object has no member ", key]))
    }

    pub fn string(&self) -> Result<&[u8], Error> {
        match self {
            Value::String(text) => Ok(text),
            _ => Err(error(&[b"JSON value is not a string"])),
        }
    }

    /// A non-negative integer below 2^53.
    pub fn integer(&self) -> Result<u64, Error> {
        match *self {
            Value::Number(n, _) if n >= 0.0 && n < 9007199254740992.0 && n == n as u64 as f64 => Ok(n as u64),
            _ => Err(error(&[b"JSON value is not a non-negative integer"])),
        }
    }

    /// An array's items; none for anything else.
    pub fn items(&self) -> &[Value] {
        match self {
            Value::Array(items) => items,
            _ => &[],
        }
    }

    /// An object's members; none for anything else.
    pub fn members(&self) -> &[(Vec<u8>, Value)] {
        match self {
            Value::Object(members) => members,
            _ => &[],
        }
    }
}

/// `text` as a Value; an error names `place` and where the parse stopped. Text that isn't UTF-8 is refused (RFC 8259,
/// section 8.1), so every string and member name parsed is UTF-8.
pub fn parse_value(text: &[u8], place: &[u8]) -> Result<Value, Error> {
    let mut p = Parser { text, at: 0 };
    let parsed = match core::str::from_utf8(text) {
        Ok(_) => p.document(),
        Err(e) => {
            p.at = e.valid_up_to();
            Err(Refusal::NotUtf8)
        }
    };
    parsed.map_err(|refusal| {
        let at = format!(" at byte {}", p.at);
        error(&[place, b": ", refusal.message().as_bytes(), at.as_bytes()])
    })
}

/// `text` as a JSON string at the end of `out`: `"` and `\` escaped, a control character as \b \f \n \r \t or \u00xx,
/// well-formed UTF-8 copied, and each byte of anything else written as U+FFFD.
pub fn push_string(text: &[u8], out: &mut Vec<u8>) {
    out.push(b'"');
    for chunk in text.utf8_chunks() {
        for &c in chunk.valid().as_bytes() {
            match c {
                b'"' | b'\\' => out.extend_from_slice(&[b'\\', c]),
                0x08 => out.extend_from_slice(b"\\b"),
                0x0c => out.extend_from_slice(b"\\f"),
                b'\n' => out.extend_from_slice(b"\\n"),
                b'\r' => out.extend_from_slice(b"\\r"),
                b'\t' => out.extend_from_slice(b"\\t"),
                0..=0x1f => out.extend_from_slice(format!("\\u{c:04x}").as_bytes()),
                _ => out.push(c),
            }
        }
        for _ in chunk.invalid() {
            out.extend_from_slice("\u{fffd}".as_bytes());
        }
    }
    out.push(b'"');
}

/// A number as serde_json writes it, at the end of `out`. `text` is the number as written, `value` its double: an
/// integer that fits 64 bits as written, anything else as the shortest digits that read back the same double, placed
/// as Rust's ryu crate places them.
fn push_number(text: &[u8], value: f64, out: &mut Vec<u8>) {
    // An integer: its digits, with a sign only if it fits an i64 (-0 is a double).
    let (negative, digits) = match text.strip_prefix(b"-") {
        Some(digits) => (true, digits),
        None => (false, text),
    };
    let magnitude = core::str::from_utf8(digits).ok().and_then(|digits| digits.parse::<u64>().ok());
    if let Some(magnitude) = magnitude.filter(|&m| !negative || (m != 0 && m <= 1 << 63)) {
        let sign = if negative { "-" } else { "" };
        out.extend_from_slice(format!("{sign}{magnitude}").as_bytes());
        return;
    }
    // How many digits the shortest form takes (core's `{:e}`), then that many correctly rounded: where two forms
    // that short read back the same, the nearer, and of two equally near (the double exactly halfway) the one with
    // the even last digit, as ryu picks (`{:e}` takes the upper).
    let shortest = format!("{value:e}");
    let count = shortest.bytes().take_while(|&c| c != b'e').filter(u8::is_ascii_digit).count();
    let form = format!("{value:.*e}", count - 1);
    let (mantissa, exponent) = form.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    let digits: Vec<u8> = mantissa.bytes().filter(u8::is_ascii_digit).collect();
    if mantissa.starts_with('-') {
        out.push(b'-');
    }
    let length = digits.len() as i32;
    let point = exponent + 1; // where the decimal point falls after the first digit
    if point >= length && point <= 16 {
        out.extend_from_slice(&digits);
        out.resize(out.len() + (point - length) as usize, b'0');
        out.extend_from_slice(b".0");
    } else if point > 0 && point <= 16 {
        let (whole, fraction) = digits.split_at(point as usize);
        out.extend_from_slice(whole);
        out.push(b'.');
        out.extend_from_slice(fraction);
    } else if point > -5 && point <= 0 {
        out.extend_from_slice(b"0.");
        out.resize(out.len() + (-point) as usize, b'0');
        out.extend_from_slice(&digits);
    } else {
        out.push(digits[0]);
        if length > 1 {
            out.push(b'.');
            out.extend_from_slice(&digits[1..]);
        }
        out.extend_from_slice(format!("e{exponent}").as_bytes());
    }
}

/// `value` as JSON: strings and numbers as push_string and push_number write them.
pub fn write_value(value: &Value, out: &mut Vec<u8>) {
    match value {
        Value::Null => out.extend_from_slice(b"null"),
        Value::False => out.extend_from_slice(b"false"),
        Value::True => out.extend_from_slice(b"true"),
        Value::Number(number, text) => push_number(text, *number, out),
        Value::String(text) => push_string(text, out),
        Value::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_value(item, out);
            }
            out.push(b']');
        }
        Value::Object(members) => {
            out.push(b'{');
            for (i, (name, member)) in members.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                push_string(name, out);
                out.push(b':');
                write_value(member, out);
            }
            out.push(b'}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn number(value: &Value) -> f64 {
        match value {
            Value::Number(n, _) => *n,
            _ => f64::NAN,
        }
    }

    /// Hugging Face's JSON: escapes (tokenizer.json has \uXXXX and surrogate pairs), numbers, nesting, and refusals.
    #[test]
    fn parse() {
        let text =
            br#"{"a": [1, 2.5, -3e2, true, null], "s": "x\"\\\/\n\u00e9\ud83d\ude00", "o": {"k": 9007199254740991}}"#;
        let value = parse_value(text, b"test").unwrap();
        let a = value.at(b"a").unwrap().items();
        assert!(a.len() == 5 && number(&a[1]) == 2.5 && number(&a[2]) == -300.0 && matches!(a[3], Value::True));
        assert_eq!(value.at(b"s").unwrap().string().unwrap(), b"x\"\\/\n\xc3\xa9\xf0\x9f\x98\x80");
        assert_eq!(value.at(b"o").unwrap().at(b"k").unwrap().integer().unwrap(), 9007199254740991);
        assert!(value.at(b"missing").is_err());
        let refused = b"{|[1,]|\"\\ud83d\"|{\"a\" 1}|1 2|\"\\q\"|inf|nan|01|-|+1|\"a\tb\"|[1, Infinity]";
        for bad in refused.split(|&c| c == b'|') {
            assert!(parse_value(bad, b"test").is_err(), "accepted {}", bad.escape_ascii());
        }
        // Text that isn't UTF-8, in a member name or a string, is refused where the bad bytes start.
        for (bad, at) in [(&b"{\"model\": 1, \"\xff\xfe\": 1}"[..], 14), (b"[\"a\xc3\"]", 3), (b"\"\xed\xa0\x80\"", 1)]
        {
            let message = parse_value(bad, b"test").err();
            assert_eq!(message, Some(format!("test: JSON text is not UTF-8 at byte {at}")));
        }
    }

    /// Strings written as JSON: escapes, and malformed UTF-8 as U+FFFD, always parsing back.
    #[test]
    fn strings() {
        let cases: [(&[u8], &[u8]); 8] = [
            (b"plain", b"\"plain\""),
            (b"q\"b\\n\n\t\x01\x7f", b"\"q\\\"b\\\\n\\n\\t\\u0001\x7f\""),
            (b"\xc3\xa9\xe4\xb8\xad\xf0\x9f\x91\x8b", b"\"\xc3\xa9\xe4\xb8\xad\xf0\x9f\x91\x8b\""),
            (b"a\xc3", b"\"a\xef\xbf\xbd\""),
            (b"\xe4\xb8x", b"\"\xef\xbf\xbd\xef\xbf\xbdx\""),
            (b"\xc0\xaf", b"\"\xef\xbf\xbd\xef\xbf\xbd\""),
            (b"\xed\xa0\x80", b"\"\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\""),
            (b"\xf4\x90\x80\x80", b"\"\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\""),
        ];
        for (input, expected) in cases {
            let mut written = Vec::new();
            push_string(input, &mut written);
            assert_eq!(written, expected);
            assert!(parse_value(&written, b"test").is_ok());
        }
        let mut state = 3u64;
        for trial in 0..20000 {
            let input: Vec<u8> = (0..trial % 40)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (state >> 56) as u8
                })
                .collect();
            let mut written = Vec::new();
            push_string(&input, &mut written);
            // Writing what parsed back changes nothing: the U+FFFD replacements are the only change.
            let mut again = Vec::new();
            push_string(parse_value(&written, b"test").unwrap().string().unwrap(), &mut again);
            assert_eq!(again, written);
        }
    }

    /// Numbers and values written as serde_json writes them (openai-harmony prints schema defaults that way).
    #[test]
    fn values() {
        let cases: [(&[u8], &[u8]); 3] = [
            (
                b"[0, -0, -5, 3.0, 2.5, 1.50, 1E5, -0.0, 0.0001, 0.000001, 1.5e-7, 1e15, 1e16, 1e20]",
                b"[0,-0.0,-5,3.0,2.5,1.5,100000.0,-0.0,0.0001,1e-6,1.5e-7,1000000000000000.0,1e16,1e20]",
            ),
            (
                b"[18446744073709551615, 18446744073709551616, -9223372036854775808, -9223372036854775809]",
                b"[18446744073709551615,1.8446744073709552e19,-9223372036854775808,-9.223372036854776e18]",
            ),
            (
                b"{\"b\": [true, null], \"a\": {\"\\n\": \"\\u0001\\b\"}}",
                b"{\"b\":[true,null],\"a\":{\"\\n\":\"\\u0001\\b\"}}",
            ),
        ];
        for (input, expected) in cases {
            let mut written = Vec::new();
            write_value(&parse_value(input, b"test").unwrap(), &mut written);
            assert!(written == expected, "{} written as {}", input.escape_ascii(), written.escape_ascii());
        }
    }
}
