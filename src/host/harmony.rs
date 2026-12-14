// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! gpt-oss's Harmony format: a conversation rendered as openai-harmony renders it, as text or tokens (Conversation,
//! with its tools' JSON Schemas as TypeScript types), and the stream parser:
//! generated tokens after the prompt's "<|start|>assistant", parsed as they arrive into what a client is sent:
//! reasoning (the analysis channel), text (final, and commentary to no one) and tool calls (a recipient, then its
//! arguments). Text is passed on only up to the last whole UTF-8 character; the rest waits for the next token.

use crate::json::{self, Error, Value};
use crate::tokenizer::Tokenizer;

/// A delta's kind.
#[derive(Clone, Copy, PartialEq)]
pub enum Delta {
    Reasoning,
    Text,
    ToolCall,      // the recipient, as "functions.NAME"
    ToolArguments, // more of the call's arguments
}

/// The stream's state.
#[derive(Clone, Copy, PartialEq)]
pub enum State {
    Open,    // expecting more tokens
    Done,    // <|return|>: the answer is complete
    Call,    // <|call|>: a tool call is complete
    Invalid, // a token Harmony doesn't allow here; generation should stop
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Role,    // after <|start|>: the role, which must be "assistant", and maybe " to=RECIPIENT"
    Header,  // after <|channel|> or <|constrain|>: channel, recipient and content type, up to <|message|>
    Content, // after <|message|>: up to <|end|>, <|return|> or <|call|>
    Between, // after <|end|>: only <|start|> may follow
}

const CHANNEL_MARK: u8 = 0x01; // <|channel|> in a header; its name follows
const SPACE: u8 = 0x20;

pub struct Stream {
    part: Part,
    state: State,
    role: Vec<u8>,
    header: Vec<u8>,
    kind: Delta,
    held: Vec<u8>,
}

/// The bytes of text that end with a whole UTF-8 character (or with bytes that can never start or continue one).
fn whole_utf8_prefix(text: &[u8]) -> usize {
    let mut i = text.len();
    let mut continuation = 0;
    while i > 0 && continuation < 3 && text[i - 1] & 0xc0 == 0x80 {
        i -= 1;
        continuation += 1;
    }
    if i == 0 {
        return if continuation == text.len() { text.len() } else { 0 };
    }
    let lead = text[i - 1];
    let length = if lead >= 0xf0 {
        4
    } else if lead >= 0xe0 {
        3
    } else if lead >= 0xc0 {
        2
    } else {
        1
    };
    if length > continuation + 1 && lead >= 0xc0 && lead < 0xf8 { i - 1 } else { text.len() }
}

fn find(text: &[u8], pattern: &[u8], from: usize) -> Option<usize> {
    (from..(text.len() + 1).saturating_sub(pattern.len())).find(|&at| &text[at..at + pattern.len()] == pattern)
}

/// The value of "to=" in a Harmony header, or empty: the header's text with \x01 for <|channel|> and a space for
/// <|constrain|> ("\x01commentary to=functions.get_weather  json").
fn header_recipient(header: &[u8]) -> &[u8] {
    let at = match find(header, b"to=", 0) {
        Some(at) => at,
        None => return &[],
    };
    if at > 0 && header[at - 1] != SPACE && header[at - 1] != CHANNEL_MARK {
        return &[];
    }
    let mut end = at + 3;
    while end < header.len() && header[end] != SPACE && header[end] != CHANNEL_MARK {
        end += 1;
    }
    &header[at + 3..end]
}

impl Stream {
    pub fn new() -> Stream {
        // The prompt ends with "<|start|>assistant".
        Stream {
            part: Part::Header,
            state: State::Open,
            role: b"assistant".to_vec(),
            header: Vec::new(),
            kind: Delta::Text,
            held: Vec::new(),
        }
    }

    fn emit(&mut self, out: &mut dyn FnMut(Delta, &[u8]), all: bool) {
        let length = if all { self.held.len() } else { whole_utf8_prefix(&self.held) };
        if length == 0 {
            return;
        }
        out(self.kind, &self.held[..length]);
        self.held.drain(..length);
    }

    fn begin_content(&mut self, out: &mut dyn FnMut(Delta, &[u8])) {
        let mut recipient = header_recipient(&self.role);
        if recipient.is_empty() {
            recipient = header_recipient(&self.header);
        }
        let channel: &[u8] = match self.header.iter().position(|&c| c == CHANNEL_MARK) {
            Some(at) => {
                let end = find(&self.header, b" ", at).unwrap_or(self.header.len());
                &self.header[at + 1..end]
            }
            None => &[],
        };
        if !recipient.is_empty() {
            out(Delta::ToolCall, recipient);
            self.kind = Delta::ToolArguments;
        } else if channel == b"analysis" {
            self.kind = Delta::Reasoning;
        } else {
            self.kind = Delta::Text;
        }
    }

    /// A special token, by its text ("<|end|>"); its deltas (kind, text) to `out`.
    pub fn push_special(&mut self, name: &[u8], out: &mut dyn FnMut(Delta, &[u8])) -> State {
        if self.state != State::Open {
            self.state = State::Invalid;
            return self.state;
        }
        if self.part == Part::Between {
            if name != b"<|start|>" {
                self.state = State::Invalid;
                return self.state;
            }
            self.part = Part::Role;
            self.role.clear();
            self.header.clear();
            return self.state;
        }
        if self.part == Part::Role || self.part == Part::Header {
            let role_name = match self.role.iter().position(|&c| c == SPACE) {
                Some(at) => &self.role[..at],
                None => &self.role[..],
            };
            if self.part == Part::Role && role_name != b"assistant" {
                self.state = State::Invalid;
            } else if name == b"<|channel|>" || name == b"<|constrain|>" {
                self.header.push(if name == b"<|channel|>" { CHANNEL_MARK } else { SPACE });
                self.part = Part::Header;
            } else if name == b"<|message|>" {
                self.begin_content(out);
                self.part = Part::Content;
            } else {
                self.state = State::Invalid;
            }
            return self.state;
        }
        // Content.
        if name != b"<|end|>" && name != b"<|return|>" && name != b"<|call|>" {
            self.state = State::Invalid;
            return self.state;
        }
        self.emit(out, true);
        let tool = self.kind == Delta::ToolArguments;
        if name == b"<|end|>" {
            self.part = Part::Between;
        } else if name == b"<|return|>" && !tool {
            self.state = State::Done;
        } else if name == b"<|call|>" && tool {
            self.state = State::Call;
        } else {
            self.state = State::Invalid;
        }
        self.state
    }

    /// Ordinary text's bytes; its deltas to `out`.
    pub fn push_text(&mut self, bytes: &[u8], out: &mut dyn FnMut(Delta, &[u8])) -> State {
        if self.state != State::Open || self.part == Part::Between {
            self.state = State::Invalid;
            return self.state;
        }
        match self.part {
            Part::Role => self.role.extend_from_slice(bytes),
            Part::Header => self.header.extend_from_slice(bytes),
            _ => {
                self.held.extend_from_slice(bytes);
                self.emit(out, false);
            }
        }
        self.state
    }

    /// Whatever text is held back at the end of generation (an incomplete character, written as is).
    pub fn finish(&mut self, out: &mut dyn FnMut(Delta, &[u8])) {
        if self.part == Part::Content {
            self.emit(out, true);
        }
    }
}

/// A message's role.
#[derive(Clone, Copy, PartialEq)]
pub enum Role {
    User,
    Assistant,
    Tool,
}

/// A function the model may call, rendered in the developer message as a TypeScript type in `namespace functions`;
/// `parameters` its JSON Schema (null if none was given).
pub struct Tool {
    pub name: Vec<u8>,
    pub description: Vec<u8>,
    pub parameters: Value,
}

/// A message: an assistant's channel ("analysis", "commentary" or "final"); a tool call's function ("functions.NAME",
/// its arguments the content) or the function whose result a tool message is.
pub struct Message {
    pub role: Role,
    pub channel: Vec<u8>,
    pub tool: Vec<u8>,
    pub content: Vec<u8>,
}

/// A conversation, and what rendering it made.
pub struct Conversation {
    pub model_identity: Vec<u8>,
    pub date: Vec<u8>,
    pub reasoning_effort: Vec<u8>,
    pub instructions: Vec<u8>,
    pub tools: Vec<Tool>,
    pub messages: Vec<Message>,
    pub text: Vec<u8>,
    pub tokens: Vec<u32>,
    pub starts: Vec<usize>,
}

/// Builds the prompt as a run of special tokens and the text between them. Each run of text is encoded whole, as
/// tokenizing the rendered string would encode it, so the tokens match the template's string tokenized wherever the
/// message text holds no special token's text.
struct Renderer<'a> {
    tokenizer: Option<&'a Tokenizer>,
    text: Vec<u8>,
    pending: Vec<u8>,
    tokens: Vec<u32>,
}

impl Renderer<'_> {
    fn special(&mut self, name: &[u8]) -> Result<(), Error> {
        self.flush();
        self.text.extend_from_slice(name);
        if let Some(tokenizer) = self.tokenizer {
            self.tokens.push(tokenizer.special_token(name)?);
        }
        Ok(())
    }

    fn text(&mut self, parts: &[&[u8]]) {
        for part in parts {
            self.text.extend_from_slice(part);
            self.pending.extend_from_slice(part);
        }
    }

    /// Where the next token goes.
    fn position(&mut self) -> usize {
        self.flush();
        self.tokens.len()
    }

    fn flush(&mut self) {
        if let Some(tokenizer) = self.tokenizer {
            if !self.pending.is_empty() {
                tokenizer.encode(&self.pending, false, &mut self.tokens);
            }
        }
        self.pending.clear();
    }
}

fn string_member<'a>(object: &'a Value, key: &[u8]) -> Option<&'a [u8]> {
    match find_member(object, key) {
        Some(Value::String(text)) => Some(text),
        _ => None,
    }
}

fn array_member<'a>(object: &'a Value, key: &[u8]) -> Option<&'a [Value]> {
    match find_member(object, key) {
        Some(Value::Array(items)) => Some(items),
        _ => None,
    }
}

fn find_member<'a>(object: &'a Value, key: &[u8]) -> Option<&'a Value> {
    object.members().iter().find(|(name, _)| name[..] == *key).map(|(_, value)| value)
}

/// A default, after "// default: ": a string as is if enums count and the schema has one, else quoted.
fn default_text(schema: &Value, value: &Value, enums_count: bool, out: &mut Vec<u8>) {
    match value {
        Value::String(text) => {
            let enumerated = matches!(array_member(schema, b"enum"), Some(values) if !values.is_empty());
            if enums_count && enumerated {
                out.extend_from_slice(text);
            } else {
                out.extend_from_slice(&[b"\"", &text[..], b"\""].concat());
            }
        }
        _ => json::write_value(value, out),
    }
}

fn object_typescript(schema: &Value, indent: &[u8], out: &mut Vec<u8>) {
    if let Some(description) = string_member(schema, b"description") {
        out.extend_from_slice(&[indent, b"// ", description, b"\n"].concat());
    }
    out.extend_from_slice(b"{\n");
    let required = array_member(schema, b"required").unwrap_or(&[]);
    let properties = find_member(schema, b"properties").map(|p| p.members()).unwrap_or(&[]);
    for (name, property) in properties {
        if let Some(title) = string_member(property, b"title") {
            out.extend_from_slice(&[indent, b"// ", title, b"\n", indent, b"//\n"].concat());
        }
        let description = string_member(property, b"description");
        let alternatives = array_member(property, b"oneOf");
        let first = alternatives.and_then(|a| a.first()).and_then(|a| string_member(a, b"description"));
        // A oneOf's description follows the examples, and is left out if its first alternative repeats it.
        if let (Some(description), None) = (description, alternatives) {
            out.extend_from_slice(&[indent, b"// ", description, b"\n"].concat());
        }
        if let Some(examples) = array_member(property, b"examples") {
            if !examples.is_empty() {
                out.extend_from_slice(&[indent, b"// Examples:\n"].concat());
                for example in examples {
                    if let Value::String(text) = example {
                        out.extend_from_slice(&[indent, b"// - \"", text, b"\"\n"].concat());
                    }
                }
            }
        }
        if let (Some(description), Some(_)) = (description, alternatives) {
            if first != Some(description) {
                out.extend_from_slice(&[indent, b"// ", description, b"\n"].concat());
            }
        }
        let optional = !required.iter().any(|item| matches!(item, Value::String(text) if text == name));
        let value = find_member(property, b"default");
        let colon: &[u8] = if optional { b"?:" } else { b":" };
        if alternatives.is_some() {
            if let Some(value) = value {
                out.extend_from_slice(&[indent, b"// default: "].concat());
                default_text(property, value, true, out);
                out.push(b'\n');
            }
            out.extend_from_slice(&[indent, name, colon].concat());
            typescript(property, indent, true, out);
            out.extend_from_slice(&[b"\n", indent, b",\n"].concat());
        } else {
            out.extend_from_slice(&[indent, name, colon, b" "].concat());
            nullable_typescript(property, &[indent, b"    "].concat(), out);
            out.push(b',');
            if let Some(value) = value {
                out.extend_from_slice(b" // default: ");
                default_text(property, value, true, out);
            }
            out.push(b'\n');
        }
    }
    out.extend_from_slice(&[indent, b"}"].concat());
}

/// A JSON Schema as the TypeScript type openai-harmony writes for it, quirks and all: a description's newlines are
/// not commented, a oneOf is a list of alternatives, enums are strings only, and anything else is "any". A property's
/// own oneOf (`property`) differs from a nested one: its alternatives don't repeat its description, and their string
/// defaults go unquoted where they have an enum.
fn typescript(schema: &Value, indent: &[u8], property: bool, out: &mut Vec<u8>) {
    if !matches!(schema, Value::Object(_)) {
        out.extend_from_slice(b"any");
        return;
    }
    if let Some(alternatives) = array_member(schema, b"oneOf") {
        let property_description = if property { string_member(schema, b"description") } else { None };
        for (i, alternative) in alternatives.iter().enumerate() {
            out.extend_from_slice(&[b"\n", indent, b" | "].concat());
            nullable_typescript(alternative, &[indent, b"   "].concat(), out);
            let mut description = string_member(alternative, b"description");
            if let (Some(d), Some(p)) = (description, property_description) {
                if i == 0 || d == p {
                    description = None;
                }
            }
            let value = find_member(alternative, b"default");
            if description.is_some() || value.is_some() {
                out.extend_from_slice(&[b" // ", description.unwrap_or(b"")].concat());
                if let Some(value) = value {
                    out.extend_from_slice(if description.is_some() { b" default: " } else { b"default: " });
                    default_text(alternative, value, property, out);
                }
            }
        }
        return;
    }
    let start = out.len();
    match find_member(schema, b"type") {
        Some(Value::Array(names)) => {
            for name in names {
                if let Value::String(name) = name {
                    if out.len() > start {
                        out.extend_from_slice(b" | ");
                    }
                    out.extend_from_slice(if name[..] == *b"integer" { b"number" } else { &name[..] });
                }
            }
            if out.len() == start {
                out.extend_from_slice(b"any");
            }
        }
        Some(Value::String(name)) => match &name[..] {
            b"object" => object_typescript(schema, indent, out),
            b"array" => match find_member(schema, b"items") {
                Some(items) => {
                    typescript(items, indent, false, out);
                    out.extend_from_slice(b"[]");
                }
                None => out.extend_from_slice(b"Array<any>"),
            },
            b"string" => {
                let strings: Vec<&[u8]> = array_member(schema, b"enum")
                    .unwrap_or(&[])
                    .iter()
                    .filter_map(|v| if let Value::String(text) = v { Some(&text[..]) } else { None })
                    .collect();
                if strings.is_empty() {
                    out.extend_from_slice(b"string");
                }
                for (i, text) in strings.iter().enumerate() {
                    out.extend_from_slice(if i == 0 { b"\"" } else { b" | \"" });
                    out.extend_from_slice(text);
                    out.push(b'"');
                }
            }
            b"number" | b"integer" => out.extend_from_slice(b"number"),
            b"boolean" => out.extend_from_slice(b"boolean"),
            _ => out.extend_from_slice(b"any"),
        },
        _ => out.extend_from_slice(b"any"),
    }
}

/// A property's or oneOf alternative's type: with " | null" if the schema says nullable and the type doesn't
/// mention null yet.
fn nullable_typescript(schema: &Value, indent: &[u8], out: &mut Vec<u8>) {
    let start = out.len();
    typescript(schema, indent, false, out);
    let nullable = matches!(find_member(schema, b"nullable"), Some(Value::True));
    if nullable && !out[start..].windows(4).any(|w| w == b"null") {
        out.extend_from_slice(b" | null");
    }
}

impl Conversation {
    /// Renders as openai-harmony does for the assistant's next message, ending with "<|start|>assistant", into
    /// `text`, and with a tokenizer into `tokens` with where each message's tokens begin (a dropped one's: where the
    /// next begins), then where the final "<|start|>assistant" does, into `starts`. Analysis before the first final
    /// answer is dropped once the last assistant message is a final answer.
    pub fn render(&mut self, tokenizer: Option<&Tokenizer>) -> Result<(), Error> {
        let mut out = Renderer { tokenizer, text: Vec::new(), pending: Vec::new(), tokens: Vec::new() };
        let mut starts = Vec::new();
        out.special(b"<|start|>")?;
        out.text(&[b"system"]);
        out.special(b"<|message|>")?;
        out.text(&[
            &self.model_identity,
            b"\nKnowledge cutoff: 2024-06\nCurrent date: ",
            &self.date,
            b"\n\nReasoning: ",
            &self.reasoning_effort,
            b"\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.",
        ]);
        if !self.tools.is_empty() {
            out.text(&[b"\nCalls to these tools must go to the commentary channel: 'functions'."]);
        }
        out.special(b"<|end|>")?;

        if !self.instructions.is_empty() || !self.tools.is_empty() {
            out.special(b"<|start|>")?;
            out.text(&[b"developer"]);
            out.special(b"<|message|>")?;
            if !self.instructions.is_empty() {
                let after: &[u8] = if self.tools.is_empty() { b"" } else { b"\n\n" };
                out.text(&[b"# Instructions\n\n", &self.instructions, after]);
            }
            if !self.tools.is_empty() {
                let mut text = b"# Tools\n\n## functions\n\nnamespace functions {\n\n".to_vec();
                for tool in &self.tools {
                    // Each line commented, as Rust's str::lines splits them: at \n or \r\n, no line after a last \n.
                    let description = &tool.description;
                    let mut at = 0;
                    while at < description.len() {
                        let next = description[at..].iter().position(|&c| c == b'\n');
                        let end = next.map_or(description.len(), |k| at + k);
                        let cr = end > at && description[end - 1] == b'\r' && end < description.len();
                        text.extend_from_slice(b"// ");
                        text.extend_from_slice(&description[at..end - cr as usize]);
                        text.push(b'\n');
                        at = end + 1;
                    }
                    text.extend_from_slice(&[b"type ", &tool.name[..], b" = "].concat());
                    if matches!(tool.parameters, Value::Null) {
                        text.extend_from_slice(b"() => any;\n\n");
                    } else {
                        text.extend_from_slice(b"(_: ");
                        typescript(&tool.parameters, b"", false, &mut text);
                        text.extend_from_slice(b") => any;\n\n");
                    }
                }
                out.text(&[&text, b"} // namespace functions"]);
            }
            out.special(b"<|end|>")?;
        }

        let messages = &self.messages;
        let last_is_final =
            messages.iter().rev().find(|m| m.role == Role::Assistant).is_some_and(|m| m.channel[..] == *b"final");
        let mut first_final = 0;
        while last_is_final && messages[first_final].channel[..] != *b"final" {
            first_final += 1;
        }
        for (i, message) in messages.iter().enumerate() {
            let call = message.role == Role::Assistant && !message.tool.is_empty();
            starts.push(out.position());
            if message.role == Role::Assistant && message.channel[..] == *b"analysis" && i < first_final {
                continue;
            }
            out.special(b"<|start|>")?;
            if message.role == Role::User {
                out.text(&[b"user"]);
            } else if message.role == Role::Tool {
                out.text(&[&message.tool, b" to=assistant"]);
                out.special(b"<|channel|>")?;
                out.text(&[b"commentary"]);
            } else {
                if call {
                    out.text(&[b"assistant to=", &message.tool]);
                } else {
                    out.text(&[b"assistant"]);
                }
                out.special(b"<|channel|>")?;
                out.text(&[&message.channel]);
                if call {
                    out.text(&[b" "]);
                    out.special(b"<|constrain|>")?;
                    out.text(&[b"json"]);
                }
            }
            out.special(b"<|message|>")?;
            out.text(&[&message.content]);
            out.special(if call { b"<|call|>" } else { b"<|end|>" })?;
        }
        starts.push(out.position());
        out.special(b"<|start|>")?;
        out.text(&[b"assistant"]);
        out.flush();
        self.text = out.text;
        self.tokens = out.tokens;
        self.starts = starts;
        Ok(())
    }
}

use json::error as refuse;

/// A message's content: a string, or an array of text parts joined.
fn message_text(content: &Value) -> Result<Vec<u8>, Error> {
    match content {
        Value::String(text) => Ok(text.clone()),
        Value::Null => Ok(Vec::new()),
        Value::Array(parts) => {
            let mut text = Vec::new();
            for part in parts {
                match (string_member(part, b"type"), string_member(part, b"text")) {
                    (Some(b"text"), Some(value)) => text.extend_from_slice(value),
                    _ => return Err(refuse(&[b"only text content parts are supported"])),
                }
            }
            Ok(text)
        }
        _ => Err(refuse(&[b"message content must be a string or an array of text parts"])),
    }
}

fn tool_from_json(name: &Value, description: Option<&Value>, parameters: Option<&Value>) -> Result<Tool, Error> {
    let name = name.string()?.to_vec();
    if name.is_empty() || name.iter().any(|&c| c == b' ' || c == b'\n' || c == b'<') {
        return Err(refuse(&[b"bad tool name: ", &name]));
    }
    let description = match description {
        Some(Value::Null) | None => Vec::new(),
        Some(d) => d.string()?.to_vec(),
    };
    Ok(Tool { name, description, parameters: parameters.cloned().unwrap_or(Value::Null) })
}

/// The name of the function an earlier call with this ID called.
fn called_function<'a>(calls: &'a [(Vec<u8>, Vec<u8>)], id: &[u8]) -> Result<&'a [u8], Error> {
    match calls.iter().find(|(call_id, _)| call_id[..] == *id) {
        Some((_, function)) => Ok(function),
        None => Err(refuse(&[b"a tool result's ID matches no earlier tool call: ", id])),
    }
}

fn message(role: Role, channel: &[u8], tool: &[u8], content: Vec<u8>) -> Message {
    Message { role, channel: channel.to_vec(), tool: tool.to_vec(), content }
}

fn functions(name: &[u8]) -> Vec<u8> {
    [b"functions.", name].concat()
}

impl Conversation {
    fn new() -> Conversation {
        Conversation {
            model_identity: b"You are ChatGPT, a large language model trained by OpenAI.".to_vec(),
            date: Vec::new(),
            reasoning_effort: b"medium".to_vec(),
            instructions: Vec::new(),
            tools: Vec::new(),
            messages: Vec::new(),
            text: Vec::new(),
            tokens: Vec::new(),
            starts: Vec::new(),
        }
    }

    /// The conversation of an OpenAI Chat Completions request: "messages" (a first system or developer message, then
    /// user, assistant (with "reasoning_content" and "tool_calls") and tool messages), "tools", "tool_choice" and
    /// "reasoning_effort" or "reasoning". What can't be rendered is an error.
    pub fn from_chat_request(request: &Value) -> Result<Conversation, Error> {
        let mut c = Conversation::new();
        if !matches!(request, Value::Object(_)) {
            return Err(refuse(&[b"the request body must be a JSON object"]));
        }
        for key in [&b"reasoning_effort"[..], b"reasoning"] {
            if let Some(value) = find_member(request, key) {
                let effort = if key == b"reasoning" { find_member(value, b"effort") } else { Some(value) };
                match effort {
                    Some(Value::String(e)) if [&b"low"[..], b"medium", b"high"].contains(&&e[..]) => {
                        c.reasoning_effort = e.clone()
                    }
                    _ => return Err(refuse(&[b"reasoning effort must be low, medium or high"])),
                }
            }
        }
        let choice = find_member(request, b"tool_choice");
        let none = matches!(choice, Some(Value::String(t)) if t[..] == *b"none");
        let auto = matches!(choice, Some(Value::String(t)) if t[..] == *b"auto");
        if !matches!(choice, None | Some(Value::Null)) && !none && !auto {
            return Err(refuse(&[b"tool_choice must be auto or none"]));
        }
        match find_member(request, b"tools") {
            None | Some(Value::Null) => {}
            Some(Value::Array(tools)) => {
                for tool in tools {
                    let function = find_member(tool, b"function");
                    match (string_member(tool, b"type"), function) {
                        (Some(b"function"), Some(f)) => c.tools.push(tool_from_json(
                            f.at(b"name")?,
                            find_member(f, b"description"),
                            find_member(f, b"parameters"),
                        )?),
                        _ => return Err(refuse(&[b"only function tools are supported"])),
                    }
                }
            }
            Some(_) => return Err(refuse(&[b"tools must be an array"])),
        }
        let messages = match find_member(request, b"messages") {
            Some(Value::Array(items)) if !items.is_empty() => items,
            _ => return Err(refuse(&[b"messages must be a non-empty array"])),
        };
        let mut calls: Vec<(Vec<u8>, Vec<u8>)> = Vec::new(); // each tool call's ID and function
        for (i, m) in messages.iter().enumerate() {
            let role = match string_member(m, b"role") {
                Some(role) => role,
                None => return Err(refuse(&[b"each message needs a role"])),
            };
            let text = match find_member(m, b"content") {
                Some(content) => message_text(content)?,
                None => Vec::new(),
            };
            if i == 0 && (role == b"system" || role == b"developer") {
                c.instructions = text;
            } else if role == b"user" {
                c.messages.push(message(Role::User, b"", b"", text));
            } else if role == b"assistant" {
                let tool_calls: Option<&[Value]> = match find_member(m, b"tool_calls") {
                    Some(Value::Array(items)) if !items.is_empty() => Some(items),
                    _ => None,
                };
                for key in [&b"reasoning_content"[..], b"reasoning"] {
                    if let Some(reasoning) = string_member(m, key) {
                        if !reasoning.is_empty() {
                            c.messages.push(message(Role::Assistant, b"analysis", b"", reasoning.to_vec()));
                            break;
                        }
                    }
                }
                if !text.is_empty() || tool_calls.is_none() {
                    let channel: &[u8] = if tool_calls.is_some() { b"commentary" } else { b"final" };
                    c.messages.push(message(Role::Assistant, channel, b"", text));
                }
                for call in tool_calls.unwrap_or(&[]) {
                    let function = call.at(b"function")?;
                    let name = function.at(b"name")?.string()?;
                    calls.push((call.at(b"id")?.string()?.to_vec(), name.to_vec()));
                    let arguments = function.at(b"arguments")?.string()?.to_vec();
                    c.messages.push(message(Role::Assistant, b"commentary", &functions(name), arguments));
                }
            } else if role == b"tool" {
                let function = called_function(&calls, m.at(b"tool_call_id")?.string()?)?;
                c.messages.push(message(Role::Tool, b"", &functions(function), text));
            } else {
                return Err(refuse(&[b"a ", role, b" message is only supported first"]));
            }
        }
        if none {
            c.tools.clear();
        }
        Ok(c)
    }

    /// The same for an Anthropic Messages request: "system", "messages" (text, thinking, tool_use and tool_result
    /// blocks), "tools" and "tool_choice".
    pub fn from_messages_request(request: &Value) -> Result<Conversation, Error> {
        let mut c = Conversation::new();
        if !matches!(request, Value::Object(_)) {
            return Err(refuse(&[b"the request body must be a JSON object"]));
        }
        if let Some(system) = find_member(request, b"system") {
            c.instructions = anthropic_text(system)?;
        }
        let choice = find_member(request, b"tool_choice");
        let choice_type = choice.and_then(|ch| string_member(ch, b"type"));
        if !matches!(choice, None | Some(Value::Null)) && !matches!(choice_type, Some(b"auto") | Some(b"none")) {
            return Err(refuse(&[b"tool_choice must be auto or none"]));
        }
        match find_member(request, b"tools") {
            None | Some(Value::Null) => {}
            Some(Value::Array(tools)) => {
                for tool in tools {
                    if let Some(kind) = string_member(tool, b"type") {
                        if kind != b"custom" {
                            return Err(refuse(&[b"only custom tools are supported: ", kind]));
                        }
                    }
                    c.tools.push(tool_from_json(
                        tool.at(b"name")?,
                        find_member(tool, b"description"),
                        find_member(tool, b"input_schema"),
                    )?);
                }
            }
            Some(_) => return Err(refuse(&[b"tools must be an array"])),
        }
        let messages = match find_member(request, b"messages") {
            Some(Value::Array(items)) if !items.is_empty() => items,
            _ => return Err(refuse(&[b"messages must be a non-empty array"])),
        };
        let mut calls: Vec<(Vec<u8>, Vec<u8>)> = Vec::new(); // each tool_use's ID and function
        for m in messages {
            let (role, content) = match (string_member(m, b"role"), find_member(m, b"content")) {
                (Some(role), Some(content)) => (role, content),
                _ => return Err(refuse(&[b"each message needs a role and content"])),
            };
            if role != b"user" && role != b"assistant" {
                return Err(refuse(&[b"message role must be user or assistant"]));
            }
            let user = role == b"user";
            let speaker = if user { Role::User } else { Role::Assistant };
            let blocks = match content {
                Value::Array(blocks) => blocks,
                _ => {
                    let channel: &[u8] = if user { b"" } else { b"final" };
                    c.messages.push(message(speaker, channel, b"", anthropic_text(content)?));
                    continue;
                }
            };
            let calling = blocks.iter().any(|b| string_member(b, b"type") == Some(b"tool_use"));
            let text_channel: &[u8] = if user {
                b""
            } else if calling {
                b"commentary"
            } else {
                b"final"
            };
            let mut text: Option<Vec<u8>> = None; // text blocks in a row, joined
            for block in blocks {
                let kind = match string_member(block, b"type") {
                    Some(kind) => kind,
                    None => return Err(refuse(&[b"each content block needs a type"])),
                };
                if kind == b"text" {
                    let value = block.at(b"text")?.string()?;
                    match &mut text {
                        Some(t) => t.extend_from_slice(&[b"\n\n", value].concat()),
                        None => text = Some(value.to_vec()),
                    }
                    continue;
                }
                if let Some(t) = text.take() {
                    c.messages.push(message(speaker, text_channel, b"", t));
                }
                if kind == b"thinking" && !user {
                    let thinking = block.at(b"thinking")?.string()?.to_vec();
                    c.messages.push(message(Role::Assistant, b"analysis", b"", thinking));
                } else if kind == b"redacted_thinking" && !user {
                    // Not ours: nothing to render.
                } else if kind == b"tool_use" && !user {
                    let name = block.at(b"name")?.string()?;
                    calls.push((block.at(b"id")?.string()?.to_vec(), name.to_vec()));
                    let mut arguments = Vec::new();
                    json::write_value(block.at(b"input")?, &mut arguments);
                    c.messages.push(message(Role::Assistant, b"commentary", &functions(name), arguments));
                } else if kind == b"tool_result" && user {
                    let function = called_function(&calls, block.at(b"tool_use_id")?.string()?)?;
                    let result = match find_member(block, b"content") {
                        Some(result) => anthropic_text(result)?,
                        None => Vec::new(),
                    };
                    c.messages.push(message(Role::Tool, b"", &functions(function), result));
                } else {
                    return Err(refuse(&[kind, b" content blocks are not supported in ", role, b" messages"]));
                }
            }
            if let Some(t) = text.take() {
                c.messages.push(message(speaker, text_channel, b"", t));
            }
        }
        if choice_type == Some(b"none") {
            c.tools.clear();
        }
        Ok(c)
    }
}

fn anthropic_text(content: &Value) -> Result<Vec<u8>, Error> {
    match content {
        Value::String(text) => Ok(text.clone()),
        Value::Array(blocks) => {
            let mut text = Vec::new();
            for block in blocks {
                match string_member(block, b"type") {
                    Some(b"text") => {}
                    kind => {
                        let kind = kind.unwrap_or(b"untyped");
                        return Err(refuse(&[kind, b" content blocks are not supported here"]));
                    }
                }
                let value = block.at(b"text")?.string()?;
                if !text.is_empty() {
                    text.extend_from_slice(b"\n\n");
                }
                text.extend_from_slice(value);
            }
            Ok(text)
        }
        _ => Err(refuse(&[b"content must be a string or an array of content blocks"])),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requests rendered as openai-harmony 0.0.8 renders the same conversations (tests/harmony_cases.jsonl, from its
    /// renderer): tools as TypeScript, calls, results, preambles and the analysis drop, for both APIs.
    #[test]
    fn render() {
        let cases = std::fs::read("tests/harmony_cases.jsonl").expect("tests/harmony_cases.jsonl");
        let mut count = 0;
        for line in cases.split(|&c| c == b'\n').filter(|line| !line.is_empty()) {
            let test = json::parse_value(line, b"tests/harmony_cases.jsonl").unwrap();
            let request = test.at(b"request").unwrap();
            let mut conversation = match test.at(b"anthropic").unwrap() {
                Value::True => Conversation::from_messages_request(request),
                _ => Conversation::from_chat_request(request),
            }
            .unwrap();
            conversation.date = request.at(b"date").unwrap().string().unwrap().to_vec();
            assert!(conversation.render(None).is_ok());
            assert!(conversation.text == test.at(b"text").unwrap().string().unwrap(), "case {count} differs");
            count += 1;
        }
        assert!(count > 0);
    }

    /// Generated pieces (split at '/'; "<|...|>" special, anything else text) into deltas, one push at a time (more of
    /// one kind's text in a push joins its last delta, but each tool call is a new one), as text; and the final state.
    fn stream(pieces: &[u8]) -> (Vec<u8>, State) {
        let mut stream = Stream::new();
        let mut text = Vec::new();
        let mut state = State::Open;
        for piece in pieces.split(|&c| c == b'/').map(Some).chain([None]) {
            let mut deltas: Vec<(Delta, Vec<u8>)> = Vec::new();
            let mut out = |kind, text: &[u8]| match deltas.last_mut() {
                Some((last, joined)) if *last == kind && kind != Delta::ToolCall => joined.extend_from_slice(text),
                _ => deltas.push((kind, text.to_vec())),
            };
            match piece {
                Some(special) if special.len() > 4 && special.starts_with(b"<|") && special.ends_with(b"|>") => {
                    state = stream.push_special(special, &mut out)
                }
                Some(bytes) => state = stream.push_text(bytes, &mut out),
                None => stream.finish(&mut out),
            }
            for (kind, delta) in deltas {
                text.extend([&b"RTCA"[kind as usize..][..1], b"[", &delta, b"]"].concat());
            }
        }
        (text, state)
    }

    #[test]
    fn stream_deltas() {
        let cases: [(&[u8], &[u8], State); 10] = [
            (
                b"<|channel|>/analysis/<|message|>/Think/ing./<|end|>/<|start|>/assistant/<|channel|>/final/<|message|>/\
                  Hel/lo/<|return|>",
                b"R[Think]R[ing.]T[Hel]T[lo]",
                State::Done,
            ),
            // A character split across tokens waits for its last byte.
            (b"<|channel|>/final/<|message|>/caf\xc3/\xa9!/\xe4\xb8/\xad/<|return|>", b"T[caf]T[\xc3\xa9!]T[\xe4\xb8\xad]", State::Done),
            // Tool calls, the recipient after the channel or after the role.
            (
                b"<|channel|>/commentary to=functions.Bash /<|constrain|>/json/<|message|>/{\"command\":/ \"ls\"}/<|call|>",
                b"C[functions.Bash]A[{\"command\":]A[ \"ls\"}]",
                State::Call,
            ),
            (
                b"<|channel|>/analysis/<|message|>/x/<|end|>/<|start|>/assistant to=functions.Read/<|channel|>/\
                  commentary json/<|message|>/{}/<|call|>",
                b"R[x]C[functions.Read]A[{}]",
                State::Call,
            ),
            // Commentary to no one is text; the end of generation lets held bytes go.
            (b"<|channel|>/commentary/<|message|>/Let me look./\xe2\x82", b"T[Let me look.]T[\xe2\x82]", State::Open),
            // What Harmony doesn't allow.
            (b"<|channel|>/final/<|return|>", b"", State::Invalid),
            (b"<|channel|>/final/<|message|>/a/<|end|>/b", b"T[a]", State::Invalid),
            (b"<|channel|>/final/<|message|>/a/<|call|>", b"T[a]", State::Invalid),
            (b"<|channel|>/analysis/<|message|>/a/<|end|>/<|start|>/user/<|message|>", b"R[a]", State::Invalid),
            (b"<|channel|>/final/<|message|>/a/<|return|>/b", b"T[a]", State::Invalid),
        ];
        for (pieces, expected, state) in cases {
            assert!(stream(pieces) == (expected.to_vec(), state), "{}", pieces.escape_ascii());
        }
    }
}
