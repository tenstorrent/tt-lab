// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! tt-lab serve: an OpenAI- and Anthropic-compatible HTTP/1.1 server on one thread around a poll() loop. Requests are
//! read whole (bounded) before they are answered; responses are queued on their connection and written as the socket
//! takes them. Generation requests run as jobs, one at a time in order, a prefill call or a decode step a pass.

use crate::harmony::{Conversation, Delta, Message, Role, State, Stream};
use crate::json::{self, Error, Value};
use crate::sampling::{Refusal, Sampler};
use crate::tokenizer::Tokenizer;
use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
const MAX_CONNECTIONS: usize = 64;
const MAX_QUEUED_JOBS: usize = 8;
/// How long no generation request waits before the engine rests.
const IDLE_REST: Duration = Duration::from_secs(2);

/// What the first request in a connection's input is.
enum Head<'a> {
    /// Not all here yet; `continue_now`: the client waits for "100 Continue" before sending its body.
    Incomplete {
        continue_now: bool,
    },
    /// Refused: the response's status and message (the connection then closes).
    Failed {
        status: u32,
        message: &'static str,
    },
    Ready(Request<'a>),
}

/// A whole request: its method and target, whether the connection closes after it, whether it carried the API key
/// (or none is set), and its body's place in the input.
struct Request<'a> {
    method: &'a [u8],
    target: &'a [u8],
    close: bool,
    authorized: bool,
    body_begin: usize,
    body_size: usize,
}

fn find(text: &[u8], pattern: &[u8], from: usize) -> Option<usize> {
    if from > text.len() {
        return None;
    }
    text[from..].windows(pattern.len()).position(|w| w == pattern).map(|k| from + k)
}

fn trim(mut s: &[u8]) -> &[u8] {
    while let [b' ' | b'\t', rest @ ..] = s {
        s = rest;
    }
    while let [rest @ .., b' ' | b'\t'] = s {
        s = rest;
    }
    s
}

/// An HTTP token (RFC 9110, section 5.6.2): a method or a field name.
fn is_token(s: &[u8]) -> bool {
    !s.is_empty() && s.iter().all(|&c| c.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&c))
}

/// Equal in time whatever the bytes, for the API key.
fn same_secret(a: &[u8], b: &[u8]) -> bool {
    let mut difference = u8::from(a.len() != b.len());
    for (i, &x) in a.iter().enumerate() {
        difference |= x ^ b[i % b.len().max(1)];
    }
    difference == 0 && !b.is_empty()
}

/// The first whole request in `input` (a connection's received bytes), its head (line and header fields) and body no
/// larger than `max_header` and `max_body`; `api_key` the one a request must carry (empty: none).
fn parse_head<'a>(input: &'a [u8], api_key: &[u8], max_header: usize, max_body: usize) -> Head<'a> {
    let failed = |status, message| Head::Failed { status, message };
    let header_end = match find(input, b"\r\n\r\n", 0) {
        Some(end) => end,
        None if input.len() > max_header => return failed(431, "request header too large"),
        None => return Head::Incomplete { continue_now: false },
    };
    if header_end > max_header {
        return failed(431, "request header too large");
    }
    let header = &input[..header_end];
    let line_end = find(header, b"\r\n", 0).unwrap_or(header.len());
    let line = &header[..line_end];
    let space1 = line.iter().position(|&c| c == b' ');
    let space2 = space1.and_then(|s| line[s + 1..].iter().position(|&c| c == b' ').map(|k| s + 1 + k));
    // The method a token, the target visible ASCII (RFC 9112, section 3; RFC 3986's characters, percent-encoded past
    // ASCII): anything else, UTF-8 or not, is an invalid request line, answered 400.
    let (space1, space2) = match (space1, space2) {
        (Some(a), Some(b))
            if (line[b + 1..] == *b"HTTP/1.1" || line[b + 1..] == *b"HTTP/1.0")
                && is_token(&line[..a])
                && b > a + 1
                && line[a + 1..b].iter().all(|&c| c.is_ascii_graphic()) =>
        {
            (a, b)
        }
        _ => return failed(400, "malformed request line"),
    };
    let mut request = Request {
        method: &line[..space1],
        target: &line[space1 + 1..space2],
        close: line[space2 + 1..] == *b"HTTP/1.0",
        authorized: api_key.is_empty(),
        body_begin: header_end + 4,
        body_size: 0,
    };
    let mut expect_continue = false;
    let mut at = line_end;
    while at < header.len() {
        let next = find(header, b"\r\n", at + 2).unwrap_or(header.len());
        let field = &header[at + 2..next];
        at = next;
        // A field name is a token (RFC 9112, section 5: whitespace before the colon must be refused with 400). The
        // value's bytes past ASCII are opaque to HTTP (obs-text), so they are not checked here.
        let colon = match field.iter().position(|&c| c == b':') {
            Some(colon) if is_token(&field[..colon]) => colon,
            _ => return failed(400, "malformed header"),
        };
        let (name, value) = (&field[..colon], trim(&field[colon + 1..]));
        if name.eq_ignore_ascii_case(b"content-length") {
            if value.is_empty() || value.len() > 9 || !value.iter().all(u8::is_ascii_digit) {
                return failed(400, "bad Content-Length");
            }
            request.body_size = value.iter().fold(0, |n, &d| n * 10 + usize::from(d - b'0'));
        } else if name.eq_ignore_ascii_case(b"transfer-encoding") {
            return failed(501, "chunked request bodies are not supported");
        } else if name.eq_ignore_ascii_case(b"connection") {
            request.close = value.eq_ignore_ascii_case(b"close");
        } else if name.eq_ignore_ascii_case(b"expect") {
            expect_continue = value.eq_ignore_ascii_case(b"100-continue");
        } else if name.eq_ignore_ascii_case(b"authorization") && !api_key.is_empty() {
            request.authorized = value.len() > 7
                && value[..7].eq_ignore_ascii_case(b"bearer ")
                && same_secret(trim(&value[7..]), api_key);
        } else if name.eq_ignore_ascii_case(b"x-api-key") && !api_key.is_empty() {
            request.authorized = same_secret(value, api_key);
        }
    }
    if request.body_size > max_body {
        return failed(413, "request body too large");
    }
    if input.len() < request.body_begin + request.body_size {
        return Head::Incomplete { continue_now: expect_continue && input.len() == request.body_begin };
    }
    Head::Ready(request)
}

/// A request's generation settings: what the request says, else the defaults.
struct Settings {
    stream: bool,
    include_usage: bool,
    temperature: f64,
    top_p: f64,
    top_k: usize,
    seed: u64,
    max_tokens: usize,
}

fn member<'a>(value: &'a Value, key: &[u8]) -> Option<&'a Value> {
    value.members().iter().find(|(name, _)| name[..] == *key).map(|(_, v)| v)
}

use json::error as refuse;

fn number(value: &Value, name: &[u8]) -> Result<f64, Error> {
    match *value {
        Value::Number(n, _) => Ok(n),
        _ => Err(refuse(&[name, b" must be a number"])),
    }
}

fn count(value: &Value, name: &[u8]) -> Result<usize, Error> {
    let n = number(value, name)?;
    if !(n >= 0.0 && n <= 1e9) || n != n as usize as f64 {
        return Err(refuse(&[name, b" must be a non-negative integer"]));
    }
    Ok(n as usize)
}

fn none_or_empty(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Array(items) => items.is_empty(),
        _ => false,
    }
}

/// A request's conversation (harmony.rs) and generation settings, and the model it names (into `model`, else left as
/// is). Fields that would change the answer and that serve doesn't implement are refused by name rather than ignored.
fn request(
    body: &Value,
    anthropic: bool,
    default_seed: u64,
    model: &mut Vec<u8>,
) -> Result<(Conversation, Settings), Error> {
    let conversation =
        if anthropic { Conversation::from_messages_request(body)? } else { Conversation::from_chat_request(body)? };
    let mut s = Settings {
        stream: false,
        include_usage: false,
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        seed: default_seed,
        max_tokens: 0,
    };
    let skipped: &[&[u8]] = if anthropic {
        &[b"messages", b"metadata", b"service_tier", b"thinking", b"system", b"tools", b"tool_choice"]
    } else {
        &[
            b"messages",
            b"user",
            b"metadata",
            b"store",
            b"service_tier",
            b"parallel_tool_calls",
            b"tools",
            b"tool_choice",
            b"reasoning_effort",
            b"reasoning",
        ]
    };
    let mut max_tokens_given = false;
    for (key, value) in body.members() {
        let key = &key[..];
        if skipped.contains(&key) {
            continue;
        }
        match key {
            b"model" => *model = value.string()?.to_vec(),
            b"stream" => s.stream = matches!(value, Value::True),
            b"temperature" => s.temperature = number(value, key)?,
            b"top_p" => s.top_p = number(value, key)?,
            b"top_k" => s.top_k = count(value, key)?,
            b"max_tokens" if anthropic => {
                s.max_tokens = count(value, key)?;
                max_tokens_given = s.max_tokens > 0;
            }
            b"stop_sequences" if anthropic => {
                if !none_or_empty(value) {
                    return Err(refuse(&[b"stop_sequences is not supported"]));
                }
            }
            _ if anthropic => return Err(refuse(&[b"unsupported field: ", key])),
            b"stream_options" => {
                s.include_usage = matches!(member(value, b"include_usage"), Some(Value::True));
            }
            b"seed" => s.seed = count(value, key)? as u64,
            b"max_tokens" | b"max_completion_tokens" => s.max_tokens = count(value, key)?,
            b"n" => {
                if count(value, key)? != 1 {
                    return Err(refuse(&[b"n must be 1"]));
                }
            }
            b"frequency_penalty" | b"presence_penalty" => {
                if number(value, key)? != 0.0 {
                    return Err(refuse(&[key, b" is not supported"]));
                }
            }
            b"functions" | b"function_call" => return Err(refuse(&[key, b" is not supported; use tools"])),
            b"stop" => {
                if !none_or_empty(value) {
                    return Err(refuse(&[b"stop is not supported"]));
                }
            }
            b"logprobs" => {
                if matches!(value, Value::True) {
                    return Err(refuse(&[b"logprobs is not supported"]));
                }
            }
            b"response_format" => {
                if !matches!(member(value, b"type"), Some(Value::String(t)) if t[..] == *b"text") {
                    return Err(refuse(&[b"only the text response_format is supported"]));
                }
            }
            _ => return Err(refuse(&[b"unsupported field: ", key])),
        }
    }
    if anthropic && !max_tokens_given {
        return Err(refuse(&[b"max_tokens is required"]));
    }
    Ok((conversation, s))
}

/// What serve runs the model on (main.rs's DeviceEngine, or FakeEngine): one context of positions 0 to
/// context() - 1, whose K/V the engine keeps between calls. prefill computes positions [position, position +
/// tokens.len()) and decode one position; after decode, or prefill with `logits`, logits() is the last position's.
/// rest puts the engine at rest with the context held, for when no request is waiting; the next prefill or decode
/// wakes it.
pub trait Engine {
    fn context(&self) -> usize;
    fn vocabulary(&self) -> usize;
    /// The most tokens one prefill call should take, so the server can do other work between calls.
    fn prefill_tokens_per_call(&self) -> usize;
    /// Where a new prompt can continue the held context, given that `common` of its first tokens equal those of the
    /// `held` positions computed so far: positions from the returned one on are computed again (at most common).
    fn resume_point(&self, common: usize, held: usize) -> usize;
    fn prefill(&mut self, tokens: &[u32], position: usize, logits: bool) -> Result<(), Error>;
    fn decode(&mut self, token: u32, position: usize) -> Result<(), Error>;
    fn logits(&self) -> &[f32];
    fn rest(&mut self) -> Result<(), Error> {
        Ok(())
    }
}

/// Where a connection's bytes come from and go: a socket, or (--stdio) stdin and stdout.
enum Peer {
    Socket(TcpStream),
    Stdio,
}

struct Connection {
    id: u64,
    peer: Peer,
    input: Vec<u8>, // received bytes not yet answered
    out: Vec<u8>,   // bytes waiting for the socket
    close_after_write: bool,
    busy: bool,        // its generation request is running or queued; later requests wait behind it
    input_ended: bool, // the client shut down its side; what it sent is still answered
    continued: bool,   // "100 Continue" went out for the request at the start of `input`
    closed: bool,
}

fn status_text(status: u32) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        429 => "Too Many Requests",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        _ => "Internal Server Error",
    }
}

fn respond(connection: &mut Connection, status: u32, body: &[u8], close: bool) {
    let close_field = if close { "Connection: close\r\n" } else { "" };
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{close_field}\r\n",
        status_text(status),
        body.len()
    );
    connection.out.extend_from_slice(head.as_bytes());
    connection.out.extend_from_slice(body);
    connection.close_after_write |= close;
}

/// An OpenAI-style error body.
fn error_body(message: &[u8], kind: &[u8]) -> Vec<u8> {
    [b"{\"error\":{\"message\":", &json_string(message)[..], b",\"type\":", &json_string(kind), b"}}"].concat()
}

/// An Anthropic-style error body.
fn anthropic_error_body(message: &[u8], kind: &[u8]) -> Vec<u8> {
    let (kind, message) = (json_string(kind), json_string(message));
    [b"{\"type\":\"error\",\"error\":{\"type\":", &kind[..], b",\"message\":", &message, b"}}"].concat()
}

fn anthropic_event(name: &str, data: &[u8]) -> Vec<u8> {
    [b"event: ", name.as_bytes(), b"\ndata: ", data, b"\n\n"].concat()
}

fn put(out: &mut Vec<u8>, parts: &[&[u8]]) {
    for part in parts {
        out.extend_from_slice(part);
    }
}

fn json_string(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    json::push_string(text, &mut out);
    out
}

/// One line on stderr, written whole.
fn log(parts: &[&[u8]]) {
    let _ = std::io::stderr().write_all(&[&parts.concat()[..], b"\n"].concat());
}

/// Seconds since 1970 (C's time()).
fn now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

/// The UTC date of `seconds` since 1970, as YYYY-MM-DD.
fn utc_date(seconds: i64) -> Vec<u8> {
    // Days to the proleptic Gregorian calendar, in 400-year eras starting on March 1.
    let z = seconds.div_euclid(86400) + 719468;
    let era = z.div_euclid(146097);
    let day_of_era = z - era * 146097;
    let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36524 - day_of_era / 146096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let m = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * m + 2) / 5 + 1;
    let month = if m < 10 { m + 3 } else { m - 9 };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}").into_bytes()
}

fn sampling_refusal(refusal: Refusal) -> Error {
    match refusal {
        Refusal::Settings => "temperature must be 0 or 1e-6 to 1e6, and top_p above 0 and at most 1".to_string(),
        Refusal::Infinite => "sampling needs a finite largest logit".to_string(),
    }
}

/// A reply that ended in a tool call, while the held context holds it: the model's own tokens for the reply, and
/// what a client sends back for it.
#[derive(Clone)]
struct HeldCall {
    messages: usize,  // the conversation it answered had this many messages
    tokens: Vec<u32>, // as generated, through <|call|>
    reasoning: Vec<u8>,
    content: Vec<u8>,
    name: Vec<u8>,
    arguments: Vec<u8>,
}

/// A Messages stream's content block: thinking, text, or a tool_use's input JSON.
#[derive(Clone, Copy, PartialEq)]
enum Block {
    Thinking,
    Text,
    ToolUse,
}

/// A request's generation, run one decode step per pass of the server's loop.
struct Job {
    connection: u64,
    anthropic: bool, // Anthropic Messages, else OpenAI Chat Completions
    id: Vec<u8>,
    model: Vec<u8>, // the request's, if it names one
    settings: Settings,
    prompt: Vec<u32>,
    messages: usize,           // in the conversation, as the renderer counts them
    held_calls: Vec<HeldCall>, // the held calls whose tokens the prompt holds
    tools: bool,               // the request offers tools, so a tool call is returned as one
    call_id: Vec<u8>,          // the ID a tool call of this reply gets
    // Running state.
    started: bool,
    resumed_at: usize, // prompt positions taken from the held context (OpenAI's cached_tokens)
    prefilled: usize,
    generated: usize,
    harmony: Stream,
    content: Vec<u8>,
    reasoning: Vec<u8>,
    call_name: Vec<u8>, // a tool call's function, once the model has named one
    call_arguments: Vec<u8>,
    finish_reason: &'static [u8], // OpenAI's: "stop", "length" or "tool_calls"; empty until the reply ends
    open_block: Option<Block>,    // Messages streams: the content block open
    blocks: usize,                // Messages streams: content blocks started
    begin: Instant,
}

/// More of a reply's text: a stream delta of the kind before it (but a tool call's name) joins it.
fn push_delta(deltas: &mut Vec<(Delta, Vec<u8>)>, kind: Delta, text: &[u8]) {
    match deltas.last_mut() {
        Some((last, joined)) if *last == kind && kind != Delta::ToolCall => joined.extend_from_slice(text),
        _ => deltas.push((kind, text.to_vec())),
    }
}

impl Job {
    fn chunk(&self, delta: &[u8], finish_reason: &[u8]) -> Vec<u8> {
        let mut chunk =
            [b"data: {\"id\":\"", &self.id[..], b"\",\"object\":\"chat.completion.chunk\",\"created\":"].concat();
        chunk.extend_from_slice(now().to_string().as_bytes());
        chunk.extend_from_slice(b",\"model\":");
        json::push_string(&self.model, &mut chunk);
        chunk.extend_from_slice(b",\"choices\":[{\"index\":0,\"delta\":");
        chunk.extend_from_slice(delta);
        chunk.extend_from_slice(b",\"finish_reason\":");
        match finish_reason {
            b"" => chunk.extend_from_slice(b"null"),
            _ => json::push_string(finish_reason, &mut chunk),
        }
        chunk.extend_from_slice(b"}]}\n\n");
        chunk
    }

    fn usage(&self) -> Vec<u8> {
        let (prompt, generated) = (self.prompt.len(), self.generated);
        format!(
            "{{\"prompt_tokens\":{prompt},\"completion_tokens\":{generated},\"total_tokens\":{},\
             \"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}",
            prompt + generated,
            self.resumed_at
        )
        .into_bytes()
    }

    fn anthropic_usage(&self) -> Vec<u8> {
        format!(
            "{{\"input_tokens\":{},\"cache_read_input_tokens\":{},\"cache_creation_input_tokens\":0,\
             \"output_tokens\":{}}}",
            self.prompt.len() - self.resumed_at,
            self.resumed_at,
            self.generated
        )
        .into_bytes()
    }

    /// Text for a Messages stream's content block of `kind`, opening it (and closing the one before) as needed.
    fn anthropic_delta(&mut self, out: &mut Vec<u8>, kind: Block, text: &[u8]) {
        if self.open_block != Some(kind) {
            self.close_block(out);
            let block = match kind {
                Block::Thinking => b"{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}".to_vec(),
                Block::Text => b"{\"type\":\"text\",\"text\":\"\"}".to_vec(),
                Block::ToolUse => [
                    b"{\"type\":\"tool_use\",\"id\":\"",
                    &self.call_id[..],
                    b"\",\"name\":",
                    &json_string(&self.call_name),
                    b",\"input\":{}}",
                ]
                .concat(),
            };
            let start = format!("{{\"type\":\"content_block_start\",\"index\":{},\"content_block\":", self.blocks);
            out.extend(anthropic_event("content_block_start", &[start.as_bytes(), &block, b"}"].concat()));
            self.open_block = Some(kind);
            self.blocks += 1;
        }
        if text.is_empty() && kind == Block::ToolUse {
            return;
        }
        let field: &[u8] = match kind {
            Block::Thinking => b"\"thinking_delta\",\"thinking\":",
            Block::Text => b"\"text_delta\",\"text\":",
            Block::ToolUse => b"\"input_json_delta\",\"partial_json\":",
        };
        let index = format!("{{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":", self.blocks - 1);
        let delta = [index.as_bytes(), field, &json_string(text), b"}}"].concat();
        out.extend(anthropic_event("content_block_delta", &delta));
    }

    fn close_block(&mut self, out: &mut Vec<u8>) {
        if self.open_block.is_none() {
            return;
        }
        let index = self.blocks - 1;
        if self.open_block == Some(Block::Thinking) {
            // Clients send thinking back with its signature; serve doesn't check it.
            let delta = format!(
                "{{\"type\":\"content_block_delta\",\"index\":{index},\"delta\":{{\"type\":\"signature_delta\",\
                 \"signature\":\"tt-lab\"}}}}"
            );
            out.extend(anthropic_event("content_block_delta", delta.as_bytes()));
        }
        let stop = format!("{{\"type\":\"content_block_stop\",\"index\":{index}}}");
        out.extend(anthropic_event("content_block_stop", stop.as_bytes()));
        self.open_block = None;
    }

    /// The reply's deltas to the job and, in a stream, to the client.
    fn take_deltas(&mut self, out: &mut Vec<u8>, deltas: Vec<(Delta, Vec<u8>)>) {
        let stream = self.settings.stream;
        for (kind, text) in deltas {
            if kind == Delta::ToolCall && self.tools {
                self.call_name = text.strip_prefix(b"functions.").unwrap_or(&text).to_vec();
                if stream && self.anthropic {
                    self.anthropic_delta(out, Block::ToolUse, b"");
                } else if stream {
                    let field = [
                        b"{\"tool_calls\":[{\"index\":0,\"id\":\"",
                        &self.call_id[..],
                        b"\",\"type\":\"function\",\"function\":{\"name\":",
                        &json_string(&self.call_name),
                        b",\"arguments\":\"\"}}]}",
                    ]
                    .concat();
                    out.extend(self.chunk(&field, b""));
                }
            } else if kind == Delta::ToolArguments && !self.call_name.is_empty() {
                self.call_arguments.extend_from_slice(&text);
                if stream && self.anthropic {
                    self.anthropic_delta(out, Block::ToolUse, &text);
                } else if stream {
                    let field = [
                        b"{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":",
                        &json_string(&text)[..],
                        b"}}]}",
                    ]
                    .concat();
                    out.extend(self.chunk(&field, b""));
                }
            } else if kind == Delta::Reasoning || kind == Delta::Text {
                let reasoning = kind == Delta::Reasoning;
                if reasoning { &mut self.reasoning } else { &mut self.content }.extend_from_slice(&text);
                if stream && self.anthropic {
                    self.anthropic_delta(out, if reasoning { Block::Thinking } else { Block::Text }, &text);
                } else if stream {
                    let name: &[u8] = if reasoning { b"{\"reasoning_content\":" } else { b"{\"content\":" };
                    out.extend(self.chunk(&[name, &json_string(&text), b"}"].concat(), b""));
                }
            }
        }
    }

    fn finish_anthropic(&mut self, connection: &mut Connection) {
        let tool_calls = self.finish_reason == b"tool_calls";
        let stop_reason: &[u8] = match self.finish_reason {
            b"length" => b"max_tokens",
            b"tool_calls" => b"tool_use",
            _ => b"end_turn",
        };
        if self.settings.stream {
            let out = &mut connection.out;
            if self.blocks == 0 {
                self.anthropic_delta(out, Block::Text, b""); // a reply has at least one content block
            }
            self.close_block(out);
            let delta = [
                b"{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"",
                stop_reason,
                b"\",\"stop_sequence\":null},\"usage\":",
                &self.anthropic_usage(),
                b"}",
            ]
            .concat();
            out.extend(anthropic_event("message_delta", &delta));
            out.extend(anthropic_event("message_stop", b"{\"type\":\"message_stop\"}"));
            return;
        }
        let mut body = Vec::new();
        put(&mut body, &[b"{\"id\":\"", &self.id, b"\",\"type\":\"message\",\"role\":\"assistant\",\"model\":"]);
        json::push_string(&self.model, &mut body);
        body.extend_from_slice(b",\"content\":[");
        if !self.reasoning.is_empty() {
            body.extend_from_slice(b"{\"type\":\"thinking\",\"thinking\":");
            json::push_string(&self.reasoning, &mut body);
            body.extend_from_slice(b",\"signature\":\"tt-lab\"},");
        }
        if !self.content.is_empty() || !tool_calls {
            body.extend_from_slice(b"{\"type\":\"text\",\"text\":");
            json::push_string(&self.content, &mut body);
            body.extend_from_slice(b"},");
        }
        if tool_calls {
            let input = match json::parse_value(&self.call_arguments, b"the tool call's arguments") {
                Ok(input) => input,
                Err(message) => {
                    let close = connection.close_after_write;
                    respond(connection, 500, &anthropic_error_body(message.as_bytes(), b"api_error"), close);
                    return;
                }
            };
            put(&mut body, &[b"{\"type\":\"tool_use\",\"id\":\"", &self.call_id, b"\",\"name\":"]);
            json::push_string(&self.call_name, &mut body);
            body.extend_from_slice(b",\"input\":");
            json::write_value(&input, &mut body);
            body.extend_from_slice(b"},");
        }
        body.pop();
        put(&mut body, &[b"],\"stop_reason\":\"", stop_reason, b"\",\"stop_sequence\":null,\"usage\":"]);
        body.extend(self.anthropic_usage());
        body.push(b'}');
        let close = connection.close_after_write;
        respond(connection, 200, &body, close);
    }

    fn finish_openai(&self, connection: &mut Connection) {
        let tool_calls = self.finish_reason == b"tool_calls";
        if self.settings.stream {
            let out = &mut connection.out;
            out.extend(self.chunk(b"{}", self.finish_reason));
            if self.settings.include_usage {
                put(out, &[b"data: {\"id\":\"", &self.id, b"\",\"object\":\"chat.completion.chunk\",\"created\":"]);
                out.extend_from_slice(now().to_string().as_bytes());
                out.extend_from_slice(b",\"model\":");
                json::push_string(&self.model, out);
                out.extend_from_slice(b",\"choices\":[],\"usage\":");
                out.extend(self.usage());
                out.extend_from_slice(b"}\n\n");
            }
            out.extend_from_slice(b"data: [DONE]\n\n");
            return;
        }
        let mut body = Vec::new();
        put(&mut body, &[b"{\"id\":\"", &self.id, b"\",\"object\":\"chat.completion\",\"created\":"]);
        body.extend_from_slice(now().to_string().as_bytes());
        body.extend_from_slice(b",\"model\":");
        json::push_string(&self.model, &mut body);
        body.extend_from_slice(b",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if self.content.is_empty() && tool_calls {
            body.extend_from_slice(b"null");
        } else {
            json::push_string(&self.content, &mut body);
        }
        if tool_calls {
            let function = b"\",\"type\":\"function\",\"function\":{\"name\":";
            put(&mut body, &[b",\"tool_calls\":[{\"id\":\"", &self.call_id, function]);
            json::push_string(&self.call_name, &mut body);
            body.extend_from_slice(b",\"arguments\":");
            json::push_string(&self.call_arguments, &mut body);
            body.extend_from_slice(b"}}]");
        }
        if !self.reasoning.is_empty() {
            body.extend_from_slice(b",\"reasoning_content\":");
            json::push_string(&self.reasoning, &mut body);
        }
        body.extend_from_slice(b"},\"finish_reason\":");
        json::push_string(self.finish_reason, &mut body);
        body.extend_from_slice(b"}],\"usage\":");
        body.extend(self.usage());
        body.push(b'}');
        let close = connection.close_after_write;
        respond(connection, 200, &body, close);
    }
}

fn same_json(a: &[u8], b: &[u8]) -> bool {
    let write = |text: &[u8]| {
        json::parse_value(text, b"").ok().map(|value| {
            let mut out = Vec::new();
            json::write_value(&value, &mut out);
            out
        })
    };
    matches!((write(a), write(b)), (Some(x), Some(y)) if x == y)
}

/// Where a held call's reply sits in a conversation, as the client sends it back: its messages are the assistant
/// messages from held.messages to the returned end, or 0 if they don't match the reply.
fn held_call_end(held: &HeldCall, messages: &[Message]) -> usize {
    let mut end = held.messages;
    while end < messages.len() && messages[end].role == Role::Assistant {
        end += 1;
    }
    let (mut reasoning, mut content) = (Vec::new(), Vec::new());
    let mut call: Option<&Message> = None;
    for message in messages.get(held.messages..end).unwrap_or(&[]) {
        if call.is_some() {
            return 0; // only the call ends a reply
        }
        if !message.tool.is_empty() {
            call = Some(message);
        } else if message.channel[..] == *b"analysis" {
            reasoning.extend_from_slice(&message.content);
        } else {
            content.extend_from_slice(&message.content);
        }
    }
    let same = call.is_some_and(|call| {
        end < messages.len()
            && call.tool == [b"functions.", &held.name[..]].concat()
            && content == held.content
            && (reasoning.is_empty() || reasoning == held.reasoning)
            && (call.content == held.arguments || same_json(&call.content, &held.arguments))
    });
    if same { end } else { 0 }
}

/// The generation side of serve: requests' jobs, run one at a time in order, and the context the engine holds between
/// them.
struct Jobs<'a> {
    tokenizer: &'a Tokenizer,
    sampler: Sampler,
    seed: u64,
    next_job_id: u64,
    jobs: VecDeque<Job>,
    held: Vec<u32>,            // the tokens of the positions the engine holds, from 0
    held_calls: Vec<HeldCall>, // the tool calls the held context holds, in order
}

impl<'a> Jobs<'a> {
    fn new(tokenizer: &'a Tokenizer, vocabulary: usize) -> Result<Jobs<'a>, Error> {
        let sampler = Sampler::new(vocabulary)
            .ok_or_else(|| "sampling needs a vocabulary of a positive multiple of 8 tokens".to_string())?;
        Ok(Jobs {
            tokenizer,
            sampler,
            seed: now() as u64,
            next_job_id: 0,
            jobs: VecDeque::new(),
            held: Vec::new(),
            held_calls: Vec::new(),
        })
    }

    /// The connection of the job the next step runs, if any.
    fn next_connection(&self) -> Option<u64> {
        self.jobs.front().map(|job| job.connection)
    }

    /// A conversation that goes on after tool calls holds each reply as the client sends it back, which differs from
    /// the model's tokens for it (openai-harmony names the recipient in the role, the model after the channel; the
    /// arguments' spacing; reasoning left out). Each held call's own tokens take its reply's place, so the model sees
    /// what it wrote and the held context continues through every round. `starts` are the rendered messages' first
    /// tokens; returns the held calls that matched, in order.
    fn use_held_calls(&self, messages: &[Message], starts: &[usize], prompt: &mut Vec<u32>) -> Vec<HeldCall> {
        let mut used = Vec::new();
        if messages.iter().rev().find(|m| m.role == Role::Assistant).is_some_and(|m| m.channel[..] == *b"final") {
            return used; // the rendering dropped earlier analysis: the held replies don't fit there
        }
        let mut ends = Vec::new();
        for held in &self.held_calls {
            let end = held_call_end(held, messages);
            if end == 0 {
                break;
            }
            used.push(held.clone());
            ends.push(end);
        }
        let start_assistant = prompt[starts[starts.len() - 1]..].to_vec();
        for k in (0..used.len()).rev() {
            // The last first, so the earlier ones' offsets still hold.
            let spliced = [&start_assistant[..], &used[k].tokens].concat();
            prompt.splice(starts[used[k].messages]..starts[ends[k]], spliced);
        }
        used
    }

    /// A generation request's job (POST /v1/chat/completions, or /v1/messages if `anthropic`), queued on
    /// `connection` (its ID `id`, closed after this request if `close`), or refused with its response.
    fn start(
        &mut self,
        connection: &mut Connection,
        id: u64,
        body: &[u8],
        close: bool,
        anthropic: bool,
        context: usize,
    ) {
        let mut model = b"gpt-oss".to_vec();
        let prepared = (|| {
            let body = json::parse_value(body, b"request")?;
            let (mut conversation, mut settings) =
                request(&body, anthropic, self.seed.wrapping_add(self.next_job_id), &mut model)?;
            conversation.date = utc_date(now());
            conversation.render(Some(self.tokenizer))?;
            let mut prompt = core::mem::take(&mut conversation.tokens);
            let held_calls = self.use_held_calls(&conversation.messages, &conversation.starts, &mut prompt);
            let length = prompt.len();
            if length >= context {
                let message = format!("the prompt's {length} tokens leave no room in the context of {context}");
                return Err(message);
            }
            let room = context - length;
            if settings.max_tokens == 0 {
                settings.max_tokens = room;
            } else if settings.max_tokens > room {
                let message = format!(
                    "the prompt's {length} tokens and {} to generate exceed the context of {context}",
                    settings.max_tokens
                );
                return Err(message);
            }
            // Refused here, not at the first draw.
            let (mut probe, s) = (Sampler::new(8).unwrap(), &settings);
            probe.sample(&[0.0; 8], s.temperature, s.top_p, s.top_k, s.seed, 0).map_err(sampling_refusal)?;
            Ok((conversation, settings, prompt, held_calls))
        })();
        let error_json = if anthropic { anthropic_error_body } else { error_body };
        let (conversation, settings, prompt, held_calls) = match prepared {
            Ok(prepared) => prepared,
            Err(message) => {
                return respond(connection, 400, &error_json(message.as_bytes(), b"invalid_request_error"), close);
            }
        };
        if self.jobs.len() >= MAX_QUEUED_JOBS {
            return respond(connection, 429, &error_json(b"the server is busy", b"rate_limit_error"), close);
        }
        self.next_job_id += 1;
        let n = self.next_job_id;
        let (id_prefix, call_prefix) = if anthropic { ("msg_", "toolu_") } else { ("chatcmpl-", "call_") };
        connection.busy = true;
        connection.close_after_write |= close || settings.stream;
        self.jobs.push_back(Job {
            connection: id,
            anthropic,
            id: format!("{id_prefix}{n}").into_bytes(),
            model,
            // Unique across restarts too, as clients keep them in their history.
            call_id: format!("{call_prefix}{}_{n}", self.seed).into_bytes(),
            settings,
            prompt,
            messages: conversation.messages.len(),
            held_calls,
            tools: !conversation.tools.is_empty(),
            started: false,
            resumed_at: 0,
            prefilled: 0,
            generated: 0,
            harmony: Stream::new(),
            content: Vec::new(),
            reasoning: Vec::new(),
            call_name: Vec::new(),
            call_arguments: Vec::new(),
            finish_reason: b"",
            open_block: None,
            blocks: 0,
            begin: Instant::now(),
        });
    }

    /// One step of the job at the front of the queue (its prefill calls first, then a token a step), its output to
    /// `connection` (None: the client went away, and the job is dropped).
    fn step(&mut self, engine: &mut dyn Engine, connection: Option<&mut Connection>) {
        let Some(job) = self.jobs.front_mut() else {
            return;
        };
        let Some(connection) = connection else {
            log(&[b"serve: ", &job.id, format!(": client went away after {} tokens", job.generated).as_bytes()]);
            self.jobs.pop_front();
            return;
        };
        let mut deltas = Vec::new();
        let (held, held_calls, sampler) = (&mut self.held, &mut self.held_calls, &mut self.sampler);
        let tokenizer = self.tokenizer;
        let stepped = (|| -> Result<bool, Error> {
            let out = &mut connection.out;
            let (stream, anthropic) = (job.settings.stream, job.anthropic);
            if !job.started {
                job.started = true;
                *held_calls = core::mem::take(&mut job.held_calls); // what the held context will hold
                job.begin = Instant::now();
                // Continue the held context where the prompt still matches it; at least the last prompt token is
                // prefilled again, for its logits.
                let mut common = 0;
                while common < held.len() && common + 1 < job.prompt.len() && held[common] == job.prompt[common] {
                    common += 1;
                }
                job.resumed_at = engine.resume_point(common, held.len());
                job.prefilled = job.resumed_at;
                held.resize(job.resumed_at, 0);
                if stream {
                    out.extend_from_slice(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\
                          Connection: close\r\n\r\n",
                    );
                    if anthropic {
                        let start = [
                            b"{\"type\":\"message_start\",\"message\":{\"id\":\"",
                            &job.id[..],
                            b"\",\"type\":\"message\",\"role\":\"assistant\",\"model\":",
                            &json_string(&job.model),
                            b",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":",
                            &job.anthropic_usage(),
                            b"}}",
                        ]
                        .concat();
                        out.extend(anthropic_event("message_start", &start));
                    } else {
                        out.extend(job.chunk(b"{\"role\":\"assistant\",\"content\":\"\"}", b""));
                    }
                }
            }
            let length = job.prompt.len();
            if job.prefilled < length {
                // One prefill call a step, so other connections are served and a stream gets a keepalive between.
                let count = engine.prefill_tokens_per_call().min(length - job.prefilled);
                let last = job.prefilled + count == length;
                held.resize(job.prefilled, 0); // until the call returns, what it overwrites is unknown
                let tokens = &job.prompt[job.prefilled..job.prefilled + count];
                engine.prefill(tokens, job.prefilled, last)?;
                held.extend_from_slice(tokens);
                job.prefilled += count;
                if !last {
                    if stream {
                        out.extend(if anthropic {
                            anthropic_event("ping", b"{\"type\":\"ping\"}")
                        } else {
                            b": prefill\n\n".to_vec()
                        });
                    }
                    return Ok(false);
                }
            }
            let s = &job.settings;
            let token = sampler
                .sample(engine.logits(), s.temperature, s.top_p, s.top_k, s.seed, job.generated as u64)
                .map_err(sampling_refusal)?;
            job.generated += 1;
            let mut piece = Vec::new();
            tokenizer.decode(token, &mut piece)?;
            let piece = &piece[..];
            let mut sink = |kind, bytes: &[u8]| push_delta(&mut deltas, kind, bytes);
            let state = if tokenizer.is_special(token) {
                job.harmony.push_special(piece, &mut sink)
            } else {
                job.harmony.push_text(piece, &mut sink)
            };
            if state != State::Open {
                if state == State::Invalid {
                    let message = format!(": generation left Harmony at token {token}; stopped there");
                    log(&[b"serve: ", &job.id, message.as_bytes()]);
                }
                // A tool call ends the reply with its call; to a request without tools it's just the end.
                let call = state == State::Call && !job.call_name.is_empty();
                job.finish_reason = if call { b"tool_calls" } else { b"stop" };
            } else if job.generated == job.settings.max_tokens {
                job.harmony.finish(&mut sink);
                job.finish_reason = b"length";
            } else {
                let position = length + job.generated - 1;
                held.resize(position, 0);
                engine.decode(token, position)?;
                held.push(token);
            }
            Ok(true)
        })();
        match stepped {
            Ok(false) => return,
            Ok(true) => {}
            Err(message) => {
                log(&[b"serve: ", &job.id, b": ", message.as_bytes()]);
                held.clear(); // the device's context is in an unknown state
                held_calls.clear();
                if job.settings.stream && job.anthropic {
                    connection
                        .out
                        .extend(anthropic_event("error", &anthropic_error_body(message.as_bytes(), b"api_error")));
                } else if job.settings.stream {
                    let event = [b"data: ", &error_body(message.as_bytes(), b"server_error")[..], b"\n\n"].concat();
                    connection.out.extend(event);
                } else if job.anthropic {
                    respond(connection, 500, &anthropic_error_body(message.as_bytes(), b"api_error"), true);
                } else {
                    respond(connection, 500, &error_body(message.as_bytes(), b"server_error"), true);
                }
                connection.close_after_write = true;
                connection.busy = false;
                self.jobs.pop_front();
                return;
            }
        }
        job.take_deltas(&mut connection.out, deltas);
        if !job.finish_reason.is_empty() {
            self.finish(connection);
            self.jobs.pop_front();
        }
    }

    fn finish(&mut self, connection: &mut Connection) {
        let job = self.jobs.front_mut().unwrap();
        // Every generated token but the last, <|call|>, is held.
        if job.finish_reason == b"tool_calls" && self.held.len() == job.prompt.len() + job.generated - 1 {
            let call = self.tokenizer.special_token(b"<|call|>").expect("the tokenizer has <|call|>");
            self.held_calls.push(HeldCall {
                messages: job.messages,
                tokens: [&self.held[job.prompt.len()..], &[call]].concat(),
                reasoning: job.reasoning.clone(),
                content: job.content.clone(),
                name: job.call_name.clone(),
                arguments: job.call_arguments.clone(),
            });
        }
        let line = format!(
            ": {} prompt tokens (from {}), {} generated ({}), seed {}, temperature {}, {:.3} s",
            job.prompt.len(),
            job.resumed_at,
            job.generated,
            String::from_utf8_lossy(job.finish_reason),
            job.settings.seed,
            job.settings.temperature,
            job.begin.elapsed().as_secs_f64()
        );
        log(&[b"serve: ", &job.id, line.as_bytes()]);
        if job.anthropic {
            job.finish_anthropic(connection);
        } else {
            job.finish_openai(connection);
        }
        connection.busy = false;
    }
}

/// For tests with no model: every request is answered with the same short Harmony reply (reasoning, then text), its
/// tokens given logits of 0 against -1000 for all others, so any sampling draws them; a prompt that offers a tool
/// get_weather and holds fewer than two tool calls is answered with reasoning and a call to it instead. It takes 64
/// prompt tokens a prefill call, so long prompts take several.
pub struct FakeEngine<'a> {
    tokenizer: &'a Tokenizer,
    context: usize,
    logits: Vec<f32>,
    answer: Vec<u32>,
    call: Vec<u32>,
    calling: bool,    // the reply is the call
    prompt: Vec<u32>, // the prompt so far, for choosing the reply
    next: usize,
}

impl<'a> FakeEngine<'a> {
    pub fn new(tokenizer: &'a Tokenizer, context: usize) -> FakeEngine<'a> {
        let encode = |text: &[u8]| {
            let mut tokens = Vec::new();
            tokenizer.encode(text, true, &mut tokens);
            tokens
        };
        FakeEngine {
            tokenizer,
            context,
            logits: vec![-1000.0; 201088],
            answer: encode(
                b"<|channel|>analysis<|message|>The user wants a reply.<|end|><|start|>assistant<|channel|>final\
                  <|message|>Hello from tt-lab's fake engine.<|return|>",
            ),
            call: encode(
                b"<|channel|>analysis<|message|>Check the weather.<|end|><|start|>assistant<|channel|>commentary \
                  to=functions.get_weather <|constrain|>json<|message|>{\"city\": \"Paris \\\"Rive Gauche\\\"\"}\
                  <|call|>",
            ),
            calling: false,
            prompt: Vec::new(),
            next: 0,
        }
    }

    fn check(&self, count: usize, position: usize) -> Result<(), Error> {
        if count == 0 || position + count > self.context {
            return Err("fake engine: positions past the context".to_string());
        }
        Ok(())
    }

    fn reply(&self) -> &[u32] {
        if self.calling { &self.call } else { &self.answer }
    }
}

impl Engine for FakeEngine<'_> {
    fn context(&self) -> usize {
        self.context
    }
    fn vocabulary(&self) -> usize {
        self.logits.len()
    }
    fn prefill_tokens_per_call(&self) -> usize {
        64
    }
    fn resume_point(&self, common: usize, _held: usize) -> usize {
        common
    }
    fn prefill(&mut self, tokens: &[u32], position: usize, logits: bool) -> Result<(), Error> {
        self.check(tokens.len(), position)?;
        self.prompt.resize(position, 0);
        self.prompt.extend_from_slice(tokens);
        self.next = 0;
        if logits {
            // A prompt that offers get_weather and holds fewer than two tool calls gets a call to it, any other the
            // answer.
            let mut text = Vec::new();
            for &token in &self.prompt {
                self.tokenizer.decode(token, &mut text)?;
            }
            let calls = text.windows(8).filter(|w| *w == b"<|call|>").count();
            self.calling = find(&text, b"type get_weather =", 0).is_some() && calls < 2;
        }
        self.point_logits();
        Ok(())
    }
    fn decode(&mut self, _token: u32, position: usize) -> Result<(), Error> {
        self.check(1, position)?;
        self.next += 1;
        self.point_logits();
        Ok(())
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
}

impl FakeEngine<'_> {
    fn point_logits(&mut self) {
        self.logits.fill(-1000.0);
        let reply = self.reply();
        let token = reply[self.next.min(reply.len() - 1)];
        self.logits[token as usize] = 0.0;
    }
}

/// serve's options: the address to listen on (port 0: any free port, the one chosen printed), or HTTP on stdin and
/// stdout instead, one connection, for tests and transcript replays where there is no network at all; the API key a
/// request must carry (empty: none).
pub struct Options {
    pub host: String,
    pub port: u16,
    pub stdio: bool,
    pub api_key: Vec<u8>,
}

/// The server: its connections, and the jobs of their generation requests.
pub struct Server<'a> {
    options: Options,
    engine: &'a mut dyn Engine,
    jobs: Jobs<'a>,
    listener: Option<TcpListener>,
    connections: Vec<Connection>,
    next_connection_id: u64,
    idle_since: Option<Instant>, // when a generation request last waited; None once the engine rests
}

impl<'a> Server<'a> {
    pub fn new(options: Options, tokenizer: &'a Tokenizer, engine: &'a mut dyn Engine) -> Result<Server<'a>, Error> {
        let jobs = Jobs::new(tokenizer, engine.vocabulary())?;
        let idle_since = Some(Instant::now());
        Ok(Server { options, engine, jobs, listener: None, connections: Vec::new(), next_connection_id: 0, idle_since })
    }

    fn connection(&mut self, peer: Peer) {
        self.next_connection_id += 1;
        self.connections.push(Connection {
            id: self.next_connection_id,
            peer,
            input: Vec::new(),
            out: Vec::new(),
            close_after_write: false,
            busy: false,
            input_ended: false,
            continued: false,
            closed: false,
        });
    }

    /// Serves until SIGINT or SIGTERM (or, with --stdio, until stdin ends and everything is answered, or a response
    /// closes the connection): GET /health, GET /v1/models, POST /v1/chat/completions (OpenAI), POST /v1/messages and
    /// /v1/messages/count_tokens (Anthropic). The process exit status.
    pub fn run(&mut self) -> i32 {
        install_signals();
        if self.options.stdio {
            set_stdin_nonblocking();
            self.connection(Peer::Stdio);
            log(&[b"serve: on stdin and stdout"]);
        } else if !self.listen() {
            return 1;
        }
        while !STOP.load(Ordering::Relaxed)
            && !(self.options.stdio && self.connections.is_empty() && self.jobs.next_connection().is_none())
        {
            self.poll_once();
        }
        log(&[b"serve: stopping"]);
        0
    }

    fn listen(&mut self) -> bool {
        let (host, port) = (&self.options.host, self.options.port);
        let bound = match host.parse::<Ipv4Addr>() {
            Ok(address) => TcpListener::bind((address, port)).and_then(|l| l.set_nonblocking(true).map(|()| l)),
            Err(error) => Err(std::io::Error::new(ErrorKind::InvalidInput, error)),
        };
        let listener = match bound {
            Ok(listener) => listener,
            Err(error) => {
                log(&[format!("serve: cannot listen on {host}:{port}: {error}").as_bytes()]);
                return false;
            }
        };
        let chosen = listener.local_addr().map_or(port, |a| a.port());
        println!("serve: listening on {host}:{chosen}");
        let _ = std::io::stdout().flush();
        self.listener = Some(listener);
        true
    }

    fn poll_once(&mut self) {
        let listener = self.listener.as_ref().map_or(-1, |l| l.as_raw_fd());
        let mut fds = vec![PollFd { fd: listener, events: POLLIN, revents: 0 }];
        for connection in &self.connections {
            let (fd, socket) = match &connection.peer {
                Peer::Socket(stream) => (stream.as_raw_fd(), true),
                Peer::Stdio => (0, false),
            };
            let wait_to_write = !connection.out.is_empty() && socket;
            let events = (if connection.input_ended { 0 } else { POLLIN }) | (if wait_to_write { POLLOUT } else { 0 });
            fds.push(PollFd { fd, events, revents: 0 });
        }
        let idle = self.jobs.next_connection().is_none();
        if let Err(error) = poll(&mut fds, if idle { 1000 } else { 0 }) {
            if error.kind() != ErrorKind::Interrupted {
                log(&[format!("serve: poll: {error}").as_bytes()]);
                STOP.store(true, Ordering::Relaxed);
            }
            return;
        }
        for i in 0..self.connections.len() {
            if fds[i + 1].revents & (POLLIN | POLLHUP | POLLERR) != 0 {
                receive(&mut self.connections[i]);
            }
        }
        if fds[0].revents & POLLIN != 0 {
            self.accept_connections();
        }
        let next = self.jobs.next_connection();
        let connection = self.connections.iter_mut().find(|c| Some(c.id) == next && !c.closed);
        self.jobs.step(&mut *self.engine, connection);
        // After the step, so what it finished goes out without waiting for the next poll.
        for i in 0..self.connections.len() {
            self.answer_requests(i);
            send_pending(&mut self.connections[i]);
        }
        self.connections.retain(|c| !c.closed);
        // After answering, so a request that just arrived counts as waiting.
        self.rest_when_idle(self.jobs.next_connection().is_some());
    }

    /// The engine rests once no generation request has waited (`waiting`) for IDLE_REST; a request's first engine call
    /// wakes it.
    fn rest_when_idle(&mut self, waiting: bool) {
        if waiting {
            self.idle_since = Some(Instant::now());
        } else if self.idle_since.is_some_and(|since| since.elapsed() >= IDLE_REST) {
            self.idle_since = None;
            match self.engine.rest() {
                Ok(()) => log(&[b"serve: resting"]),
                Err(error) => log(&[b"serve: cannot rest: ", error.as_bytes()]),
            }
        }
    }

    fn accept_connections(&mut self) {
        while let Some(Ok((stream, _))) = self.listener.as_ref().map(|l| l.accept()) {
            if self.connections.len() >= MAX_CONNECTIONS
                || stream.set_nonblocking(true).is_err()
                || stream.set_nodelay(true).is_err()
            {
                continue;
            }
            self.connection(Peer::Socket(stream));
        }
    }

    fn answer_requests(&mut self, i: usize) {
        let Server { options, engine, jobs, connections, .. } = self;
        let connection = &mut connections[i];
        while !connection.closed && !connection.close_after_write && !connection.busy {
            let request = match parse_head(&connection.input, &options.api_key, MAX_HEADER_BYTES, MAX_BODY_BYTES) {
                Head::Incomplete { continue_now } => {
                    if continue_now && !connection.continued {
                        connection.out.extend_from_slice(b"HTTP/1.1 100 Continue\r\n\r\n");
                        connection.continued = true;
                    }
                    break;
                }
                Head::Failed { status, message } => {
                    let body = error_body(message.as_bytes(), b"invalid_request_error");
                    respond(connection, status, &body, true);
                    break;
                }
                Head::Ready(request) => request,
            };
            let (method, target) = (request.method.to_vec(), request.target.to_vec());
            let (close, authorized) = (request.close, request.authorized);
            let end = request.body_begin + request.body_size;
            let body = connection.input[request.body_begin..end].to_vec();
            connection.input.drain(..end);
            connection.continued = false;
            let path = &target[..target.iter().position(|&c| c == b'?').unwrap_or(target.len())];
            route(jobs, &**engine, connection, &method, path, &body, close, authorized);
        }
        if connection.input_ended && !connection.busy {
            connection.close_after_write = true; // nothing more will complete a partial request
        }
    }
}

fn route(
    jobs: &mut Jobs,
    engine: &dyn Engine,
    connection: &mut Connection,
    method: &[u8],
    path: &[u8],
    body: &[u8],
    close: bool,
    authorized: bool,
) {
    if path == b"/health" {
        return respond(connection, 200, b"{\"status\":\"ok\"}", close);
    }
    if !authorized {
        return respond(connection, 401, &error_body(b"missing or wrong API key", b"authentication_error"), close);
    }
    match path {
        b"/v1/models" if method != b"GET" => {
            respond(connection, 405, &error_body(b"use GET", b"invalid_request_error"), close)
        }
        b"/v1/models" => {
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"gpt-oss\",\"object\":\"model\",\"created\":0,\
                 \"owned_by\":\"tt-lab\",\"context_length\":{}}}]}}",
                engine.context()
            );
            respond(connection, 200, body.as_bytes(), close)
        }
        b"/v1/chat/completions" | b"/v1/messages" if method != b"POST" => {
            respond(connection, 405, &error_body(b"use POST", b"invalid_request_error"), close)
        }
        b"/v1/chat/completions" | b"/v1/messages" => {
            let id = connection.id;
            jobs.start(connection, id, body, close, path == b"/v1/messages", engine.context())
        }
        b"/v1/messages/count_tokens" => {
            let counted = json::parse_value(body, b"request").and_then(|request| {
                let mut conversation = Conversation::from_messages_request(&request)?;
                conversation.date = utc_date(now());
                conversation.render(Some(jobs.tokenizer))?;
                Ok(conversation.tokens.len())
            });
            match counted {
                Ok(count) => respond(connection, 200, format!("{{\"input_tokens\":{count}}}").as_bytes(), close),
                Err(message) => {
                    respond(connection, 400, &anthropic_error_body(message.as_bytes(), b"invalid_request_error"), close)
                }
            }
        }
        _ => respond(connection, 404, &error_body(b"no such route", b"invalid_request_error"), close),
    }
}

fn receive(connection: &mut Connection) {
    let mut buffer = vec![0u8; 65536];
    loop {
        let read = match &mut connection.peer {
            Peer::Socket(stream) => stream.read(&mut buffer),
            Peer::Stdio => std::io::stdin().read(&mut buffer),
        };
        match read {
            Ok(0) => connection.input_ended = true,
            Ok(count) => {
                connection.input.extend_from_slice(&buffer[..count]);
                if connection.input.len() > MAX_HEADER_BYTES + MAX_BODY_BYTES + 4 {
                    connection.closed = true; // past any request we would take; it can't be answered
                    return;
                }
                continue;
            }
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {}
            Err(_) => connection.closed = true,
        }
        return;
    }
}

fn send_pending(connection: &mut Connection) {
    while !connection.out.is_empty() && !connection.closed {
        let written = match &mut connection.peer {
            Peer::Socket(stream) => stream.write(&connection.out), // SIGPIPE is ignored
            Peer::Stdio => {
                let mut stdout = std::io::stdout().lock();
                stdout.write_all(&connection.out).and_then(|()| stdout.flush()).map(|()| connection.out.len())
            }
        };
        match written {
            Ok(count) if count > 0 => {
                connection.out.drain(..count);
            }
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => return,
            _ => connection.closed = true,
        }
    }
    if connection.out.is_empty() && connection.close_after_write && !connection.busy {
        connection.closed = true;
    }
}

// -------------------------------------------------------------------------------------------------------------------
// What serve needs from the OS that the standard library doesn't have: signals, a non-blocking stdin, poll.

static STOP: AtomicBool = AtomicBool::new(false);

/// SIGINT's and SIGTERM's handler: serve stops at the end of its pass.
extern "C" fn request_stop(_signal: i32) {
    STOP.store(true, Ordering::Relaxed);
}

/// SIGPIPE ignored (a write to a closed socket fails instead), SIGINT and SIGTERM to request_stop.
#[allow(unsafe_code)]
fn install_signals() {
    const SIGINT: i32 = 2;
    const SIGPIPE: i32 = 13;
    const SIGTERM: i32 = 15;
    const SIG_IGN: usize = 1;
    // SAFETY: request_stop only stores to an atomic.
    unsafe {
        signal(SIGPIPE, SIG_IGN);
        signal(SIGINT, request_stop as extern "C" fn(i32) as usize);
        signal(SIGTERM, request_stop as extern "C" fn(i32) as usize);
    }
}

/// stdin non-blocking, for serve --stdio.
#[allow(unsafe_code)]
fn set_stdin_nonblocking() {
    const F_GETFL: i32 = 3;
    const F_SETFL: i32 = 4;
    const O_NONBLOCK: i32 = 0o4000;
    // SAFETY: fcntl on fd 0 changes only its flags.
    unsafe {
        fcntl(0, F_SETFL, fcntl(0, F_GETFL) | O_NONBLOCK);
    }
}

/// poll(2)'s struct pollfd and the events serve uses.
#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}
const POLLIN: i16 = 0x1;
const POLLOUT: i16 = 0x4;
const POLLERR: i16 = 0x8;
const POLLHUP: i16 = 0x10;

/// Waits up to `timeout` ms for the events of `fds` (their revents set).
#[allow(unsafe_code)]
fn poll(fds: &mut [PollFd], timeout: i32) -> std::io::Result<()> {
    // SAFETY: `fds` is a live array of `fds.len()` entries.
    if unsafe { poll_fds(fds.as_mut_ptr(), fds.len() as u64, timeout) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[allow(unsafe_code)]
unsafe extern "C" {
    // The C library's.
    fn signal(signal: i32, handler: usize) -> usize;
    fn fcntl(fd: i32, command: i32, ...) -> i32;
    #[link_name = "poll"]
    fn poll_fds(fds: *mut PollFd, count: u64, timeout: i32) -> i32;
}
