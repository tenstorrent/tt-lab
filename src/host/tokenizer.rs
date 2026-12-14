// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! The gpt-4o pre-tokenizer: text split into the words BPE then merges, as Hugging Face tokenizers
//! splits it with its regex:
//!   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//!   | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//!   | \p{N}{1,3} | ' ?[^\s\p{L}\p{N}]+[\r\n/]*' | \s*[\r\n]+ | \s+(?!\S) | \s+
//! matched alternative by alternative at each position, as a backtracking regex engine matches it; the split
//! allocates nothing (the caller gives a character buffer as long as the text). Then byte-level BPE merges each
//! word's bytes into tokens (Bpe).

use crate::json::{self, Error, Value};
use core::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

/// A character's Unicode class, as far as the pattern tells them apart.
const OTHER: u8 = 0;
const UPPER: u8 = 1; // Lu, Lt
const LOWER: u8 = 2; // Ll
const OTHER_LETTER: u8 = 3; // Lm, Lo
const MARK: u8 = 4; // Mn, Mc, Me
const NUMBER: u8 = 5; // Nd, Nl, No

const UNICODE_RANGES: [(u32, u32, u8); 2353] = include!("unicode_classes.inc");

const APOSTROPHE: u32 = '\'' as u32;
const SPACE: u32 = ' ' as u32;

/// A character of the text: its code point (U+FFFD for a byte that doesn't start a well-formed sequence), its class
/// and where its bytes end.
#[derive(Clone, Copy)]
struct Character {
    codepoint: u32,
    kind: u8,
    end: usize,
}

/// The code point at text[at] and the offset after it. A bad lead byte is U+FFFD and one byte; a sequence cut short
/// by the text's end is U+FFFD to the end; a bad continuation byte is U+FFFD ending before it.
fn next_utf8(text: &[u8], at: usize) -> (u32, usize) {
    let first = text[at];
    let mut offset = at + 1;
    if first < 0x80 {
        return (first as u32, offset);
    }
    let (extra, mut result) = if first & 0xe0 == 0xc0 {
        (1, (first & 0x1f) as u32)
    } else if first & 0xf0 == 0xe0 {
        (2, (first & 0x0f) as u32)
    } else if first & 0xf8 == 0xf0 {
        (3, (first & 0x07) as u32)
    } else {
        return (0xfffd, offset);
    };
    if offset + extra > text.len() {
        return (0xfffd, text.len());
    }
    for _ in 0..extra {
        let byte = text[offset];
        if byte & 0xc0 != 0x80 {
            return (0xfffd, offset);
        }
        offset += 1;
        result = (result << 6) | (byte & 0x3f) as u32;
    }
    (result, offset)
}

fn unicode_class(c: u32) -> u8 {
    // The last range starting at or before c.
    let (mut low, mut high) = (0, UNICODE_RANGES.len());
    while low < high {
        let middle = (low + high) / 2;
        if UNICODE_RANGES[middle].0 <= c {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    if low == 0 || c > UNICODE_RANGES[low - 1].1 {
        return OTHER;
    }
    UNICODE_RANGES[low - 1].2
}

/// The pattern's \s: Unicode White_Space.
fn is_space(c: u32) -> bool {
    (c >= 0x09 && c <= 0x0d)
        || c == 0x20
        || c == 0x85
        || c == 0xa0
        || c == 0x1680
        || (c >= 0x2000 && c <= 0x200a)
        || c == 0x2028
        || c == 0x2029
        || c == 0x202f
        || c == 0x205f
        || c == 0x3000
}

fn is_newline(c: u32) -> bool {
    c == '\r' as u32 || c == '\n' as u32
}

fn is_letter(c: &Character) -> bool {
    c.kind == UPPER || c.kind == LOWER || c.kind == OTHER_LETTER
}

fn is_number(c: &Character) -> bool {
    c.kind == NUMBER
}

/// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
fn is_cased_upper(c: &Character) -> bool {
    c.kind == UPPER || c.kind == OTHER_LETTER || c.kind == MARK
}

/// [\p{Ll}\p{Lm}\p{Lo}\p{M}]
fn is_cased_lower(c: &Character) -> bool {
    c.kind == LOWER || c.kind == OTHER_LETTER || c.kind == MARK
}

/// [^\r\n\p{L}\p{N}]
fn is_word_prefix(c: &Character) -> bool {
    !is_newline(c.codepoint) && !is_letter(c) && !is_number(c)
}

/// [^\s\p{L}\p{N}]
fn is_punctuation(c: &Character) -> bool {
    !is_space(c.codepoint) && !is_letter(c) && !is_number(c)
}

/// The end of a run of [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] from `from`.
fn upper_run(chars: &[Character], mut from: usize) -> usize {
    while from < chars.len() && is_cased_upper(&chars[from]) {
        from += 1;
    }
    from
}

/// The end of a run of [\p{Ll}\p{Lm}\p{Lo}\p{M}] from `from`.
fn lower_run(chars: &[Character], mut from: usize) -> usize {
    while from < chars.len() && is_cased_lower(&chars[from]) {
        from += 1;
    }
    from
}

/// The end of (?i:'s|'t|'re|'ve|'m|'ll|'d) at i, or i if none matches; the first alternative that matches wins.
fn contraction_end(chars: &[Character], i: usize) -> usize {
    if i >= chars.len() || chars[i].codepoint != APOSTROPHE {
        return i;
    }
    let lower = |k: usize| chars.get(k).and_then(|c| char::from_u32(c.codepoint)).map(|c| c.to_ascii_lowercase());
    for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
        if suffix.chars().enumerate().all(|(k, s)| lower(i + 1 + k) == Some(s)) {
            return i + 1 + suffix.len();
        }
    }
    i
}

/// The end of the pattern's first two alternatives at i, or i if neither matches. Each optional prefix is tried
/// present, then absent, as a backtracking regex engine does.
fn word_end(chars: &[Character], i: usize) -> usize {
    let n = chars.len();
    let has_prefix = is_word_prefix(&chars[i]);
    for alternative in 0..2 {
        for start in [i + 1, i] {
            if start == i + 1 && !has_prefix {
                continue;
            }
            let upper_end = upper_run(chars, start);
            if alternative == 0 {
                // The upper run gives back characters until one can begin the lower run.
                let mut split = upper_end + 1;
                while split > start {
                    split -= 1;
                    if split < n && is_cased_lower(&chars[split]) {
                        return contraction_end(chars, lower_run(chars, split));
                    }
                }
            } else if upper_end > start {
                return contraction_end(chars, lower_run(chars, upper_end));
            }
        }
    }
    i
}

/// The end of the match at character i (after i: every alternative matches at least one character).
fn match_end(chars: &[Character], i: usize) -> usize {
    let n = chars.len();
    let mut end = word_end(chars, i);
    if end == i && is_number(&chars[i]) {
        while end < n && end - i < 3 && is_number(&chars[end]) {
            end += 1;
        }
    }
    if end == i {
        // ' ?[^\s\p{L}\p{N}]+[\r\n/]*'
        let mut from =
            if chars[i].codepoint == SPACE && i + 1 < n && is_punctuation(&chars[i + 1]) { i + 1 } else { i };
        while from < n && is_punctuation(&chars[from]) {
            from += 1;
        }
        if from > i && is_punctuation(&chars[from - 1]) {
            while from < n && (is_newline(chars[from].codepoint) || chars[from].codepoint == '/' as u32) {
                from += 1;
            }
            end = from;
        }
    }
    if end == i {
        let mut space_end = i;
        let mut last_newline = n;
        while space_end < n && is_space(chars[space_end].codepoint) {
            if is_newline(chars[space_end].codepoint) {
                last_newline = space_end;
            }
            space_end += 1;
        }
        end = if last_newline != n {
            last_newline + 1 // \s*[\r\n]+ ends at the run's last newline.
        } else if space_end == n || space_end - i < 2 {
            space_end // \s+(?!\S) at the end of the text, or else \s+.
        } else {
            space_end - 1 // \s+(?!\S) leaves the last space to the next match.
        };
    }
    // Some alternative matches every character (a character in none of \s, \p{L} and \p{N} is punctuation).
    assert!(end > i);
    end
}

/// `text` split into words: the end offset of each (a word is at least a byte).
fn split(text: &[u8]) -> Vec<usize> {
    let mut chars = Vec::with_capacity(text.len());
    let mut offset = 0;
    while offset < text.len() {
        let (codepoint, end) = next_utf8(text, offset);
        chars.push(Character { codepoint, kind: unicode_class(codepoint), end });
        offset = end;
    }
    let mut ends = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let end = match_end(&chars, i);
        ends.push(chars[end - 1].end);
        i = end;
    }
    ends
}

/// A merge: its rank (lower merges first) and the token it makes.
#[derive(Clone, Copy)]
struct Merge {
    rank: u32,
    token: u32,
}

/// Byte-level BPE: each byte's token and the merges by pair (left << 32 | right).
struct Bpe {
    byte_tokens: [u32; 256],
    merges: BTreeMap<u64, Merge>,
    count: u32,
}

/// A symbol of a word being merged: its token (None once merged into its left neighbor), the next live symbol (or the
/// word's length) and the previous one.
#[derive(Clone, Copy)]
struct Symbol {
    token: Option<u32>,
    next: usize,
    previous: usize,
}

fn pair(left: u32, right: u32) -> u64 {
    (u64::from(left) << 32) | u64::from(right)
}

impl Bpe {
    fn new(byte_tokens: &[u32; 256]) -> Bpe {
        Bpe { byte_tokens: *byte_tokens, merges: BTreeMap::new(), count: 0 }
    }

    /// Merges are added in rank order; a pair already added keeps its first merge.
    fn add_merge(&mut self, left: u32, right: u32, token: u32) {
        let rank = self.count;
        self.count += 1;
        self.merges.entry(pair(left, right)).or_insert(Merge { rank, token });
    }

    /// The merge that applies to the live symbol at `left` and its next live symbol, if there is one.
    fn merge_at(&self, symbols: &[Symbol], left: usize) -> Option<&Merge> {
        let right = symbols.get(symbols.get(left)?.next)?;
        self.merges.get(&pair(symbols[left].token?, right.token?))
    }

    /// The pair at `left` (and its next live symbol) as a candidate, if a merge applies to it.
    fn consider(&self, candidates: &mut BinaryHeap<Reverse<(u32, usize)>>, symbols: &[Symbol], left: usize) {
        if let Some(merge) = self.merge_at(symbols, left) {
            candidates.push(Reverse((merge.rank, left)));
        }
    }

    /// One word's tokens appended to `output`. Lowest rank first, the leftmost pair among equal ranks (one merge can
    /// apply at several places in a word), as Hugging Face tokenizers merges: O(n log n) in the word's length.
    fn encode_word(&self, word: &[u8], output: &mut Vec<u32>) {
        let size = word.len();
        let mut symbols: Vec<Symbol> = (0..size)
            .map(|i| Symbol {
                token: Some(self.byte_tokens[word[i] as usize]),
                next: i + 1,
                previous: i.wrapping_sub(1),
            })
            .collect();
        let mut candidates = BinaryHeap::new();
        for i in 0..size.saturating_sub(1) {
            self.consider(&mut candidates, &symbols, i);
        }
        while let Some(Reverse((rank, left))) = candidates.pop() {
            // A candidate is stale once either symbol has merged with another; a live left symbol whose pair still
            // has this rank is the same pair, since ranks are unique.
            let merge = match self.merge_at(&symbols, left) {
                Some(merge) if merge.rank == rank => *merge,
                _ => continue,
            };
            let right = symbols[left].next;
            symbols[left].token = Some(merge.token);
            symbols[right].token = None;
            symbols[left].next = symbols[right].next;
            let next = symbols[left].next;
            if next < size {
                symbols[next].previous = left;
            }
            if left > 0 {
                self.consider(&mut candidates, &symbols, symbols[left].previous);
            }
            self.consider(&mut candidates, &symbols, left);
        }
        output.extend(symbols.iter().filter_map(|symbol| symbol.token)); // the live symbols, in order
    }
}

/// GPT-4o's split, which split implements; the only pre-tokenizer accepted.
const GPT4O_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// A token's type, as Hugging Face numbers them.
const NORMAL: i32 = 1;
const CONTROL: i32 = 3;
const UNUSED: i32 = 5;

/// The code point ByteLevel writes for a byte: the printable ones as themselves, the rest from 256 up in byte order.
fn byte_codepoint(byte: u32) -> u32 {
    let printable = |b: u32| (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || b >= 0xae;
    if printable(byte) {
        return byte;
    }
    256 + (0..byte).filter(|&b| !printable(b)).count() as u32
}

fn utf8(codepoint: u32) -> Vec<u8> {
    let mut bytes = [0u8; 4];
    char::from_u32(codepoint).unwrap_or('\u{fffd}').encode_utf8(&mut bytes).as_bytes().to_vec()
}

/// A Hugging Face gpt-oss tokenizer: the vocabulary (IDs past its last token up to the model's vocabulary size filled
/// as "[PAD<id>]", unused), the special tokens by their first byte (longest first), the byte decoder and the merges.
pub struct Tokenizer {
    tokens: Vec<Vec<u8>>,
    types: Vec<i32>,
    ids: BTreeMap<Vec<u8>, u32>,
    special_by_byte: Vec<Vec<usize>>,
    byte_decoder: [Option<u8>; 512],
    bpe: Bpe,
}

impl Tokenizer {
    /// tokenizer.json's `text` (read from `path`), checked.
    pub fn new(path: &[u8], text: &[u8], vocab_size: usize) -> Result<Tokenizer, Error> {
        let json = json::parse_value(text, path)?;
        let model = json.at(b"model")?;
        let steps = json.at(b"pre_tokenizer")?.at(b"pretokenizers")?.items();
        let supported = model.at(b"type")?.string()? == b"BPE"
            && steps.len() == 2
            && steps[0].at(b"type")?.string()? == b"Split"
            && steps[0].at(b"pattern")?.at(b"Regex")?.string()? == GPT4O_PATTERN.as_bytes()
            && steps[0].at(b"behavior")?.string()? == b"Isolated"
            && steps[1].at(b"type")?.string()? == b"ByteLevel";
        if !supported {
            return Err(json::error(&[path, b": only the gpt-oss gpt-4o BPE tokenizer is supported"]));
        }
        let mut tokens: Vec<Vec<u8>> = vec![Vec::new(); vocab_size];
        let mut types = vec![0i32; vocab_size];
        let mut assign = |id: u64, token: &[u8], kind: i32| -> Result<(), Error> {
            if id >= vocab_size as u64 || types[id as usize] != 0 {
                let message = format!(": token ID out of range or repeated: {id}");
                return Err(json::error(&[path, message.as_bytes()]));
            }
            tokens[id as usize] = token.to_vec();
            types[id as usize] = kind;
            Ok(())
        };
        for (token, id) in model.at(b"vocab")?.members() {
            assign(id.integer()?, token, NORMAL)?;
        }
        for added in json.at(b"added_tokens")?.items() {
            if !matches!(added.at(b"special")?, Value::True) {
                return Err(json::error(&[path, b": only special added tokens are supported"]));
            }
            assign(added.at(b"id")?.integer()?, added.at(b"content")?.string()?, CONTROL)?;
        }
        for id in 0..vocab_size {
            if types[id] == 0 {
                tokens[id] = format!("[PAD{id}]").into_bytes();
                types[id] = UNUSED;
            }
        }
        let mut merges = Vec::new();
        for merge in model.at(b"merges")?.items() {
            match merge {
                Value::Array(pair) if pair.len() == 2 => {
                    merges.push([pair[0].string()?, b" ", pair[1].string()?].concat());
                }
                _ => merges.push(merge.string()?.to_vec()),
            }
        }

        let mut ids = BTreeMap::new();
        let mut special = Vec::new();
        for (id, token) in tokens.iter().enumerate() {
            ids.entry(token.clone()).or_insert(id as u32);
            if types[id] != NORMAL {
                special.push(id);
            }
        }
        special.sort_by(|&a, &b| tokens[b].len().cmp(&tokens[a].len()));
        let mut special_by_byte = vec![Vec::new(); 256];
        for &id in &special {
            if let Some(&first) = tokens[id].first() {
                special_by_byte[first as usize].push(id);
            }
        }

        let mut byte_decoder = [None; 512];
        let mut byte_tokens = [0u32; 256];
        for byte in 0..256 {
            let codepoint = byte_codepoint(byte);
            byte_decoder[codepoint as usize] = Some(byte as u8);
            match ids.get(&utf8(codepoint)) {
                Some(&id) => byte_tokens[byte as usize] = id,
                None => return Err("the vocabulary lacks a byte's token".to_string()),
            }
        }

        let mut bpe = Bpe::new(&byte_tokens);
        for merge in &merges {
            let space = merge.iter().position(|&c| c == b' ');
            let pair = space.and_then(|at| {
                let (left, right) = (&merge[..at], &merge[at + 1..]);
                if right.contains(&b' ') {
                    return None;
                }
                Some((ids.get(left)?, ids.get(right)?, ids.get(&[left, right].concat())?))
            });
            match pair {
                Some((&left, &right, &merged)) => bpe.add_merge(left, right, merged),
                None => return Err(json::error(&[b"BPE merge is not a pair of vocabulary tokens: ", &merge[..]])),
            }
        }
        Ok(Tokenizer { tokens, types, ids, special_by_byte, byte_decoder, bpe })
    }

    /// `text`'s tokens appended to `output`. With `specials`, a special token's text becomes the special token, the
    /// earliest first and the longest of those at one place.
    pub fn encode(&self, text: &[u8], specials: bool, output: &mut Vec<u32>) {
        output.reserve(text.len()); // at most a token a byte
        let mut offset = 0;
        while offset < text.len() {
            let (special_at, special) = if specials { self.next_special(text, offset) } else { (text.len(), None) };
            if special_at > offset {
                self.encode_ordinary(&text[offset..special_at], output);
            }
            match special {
                Some(id) => {
                    output.push(self.ids[&self.tokens[id]]);
                    offset = special_at + self.tokens[id].len();
                }
                None => break,
            }
        }
    }

    /// The earliest place at or after `offset` where a special token's text starts, and the longest one there; the
    /// text's end and none if there is none.
    fn next_special(&self, text: &[u8], offset: usize) -> (usize, Option<usize>) {
        for at in offset..text.len() {
            for &id in &self.special_by_byte[text[at] as usize] {
                if text[at..].starts_with(&self.tokens[id]) {
                    return (at, Some(id));
                }
            }
        }
        (text.len(), None)
    }

    fn encode_ordinary(&self, text: &[u8], output: &mut Vec<u32>) {
        let mut begin = 0;
        for end in split(text) {
            self.bpe.encode_word(&text[begin..end], output);
            begin = end;
        }
    }

    pub fn is_special(&self, token: u32) -> bool {
        self.types.get(token as usize).is_some_and(|&kind| kind != NORMAL)
    }

    /// The ID of a special token named by its text, as "<|end|>".
    pub fn special_token(&self, name: &[u8]) -> Result<u32, Error> {
        match self.ids.get(name) {
            Some(&id) if self.types[id as usize] != NORMAL => Ok(id),
            _ => Err(json::error(&[b"not a special token: ", name])),
        }
    }

    /// A token's bytes appended to `output`. A special token is its name.
    pub fn decode(&self, token: u32, output: &mut Vec<u8>) -> Result<(), Error> {
        let Some(encoded) = self.tokens.get(token as usize) else {
            return Err("token id is out of range".to_string());
        };
        if self.types[token as usize] != NORMAL {
            output.extend_from_slice(encoded);
            return Ok(());
        }
        let mut offset = 0;
        while offset < encoded.len() {
            let (codepoint, end) = next_utf8(encoded, offset);
            offset = end;
            match self.byte_decoder.get(codepoint as usize) {
                Some(&Some(byte)) => output.push(byte),
                _ => return Err("token contains an invalid byte encoding".to_string()),
            }
        }
        Ok(())
    }
}
