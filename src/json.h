// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// A parsed JSON document: enough for Hugging Face's config, tokenizer and safetensors files. Numbers are doubles, so
// integers are exact below 2^53; a number's text is kept too. Object members keep their order.
struct JsonValue {
    enum class Kind {
        null,
        boolean,
        number,
        string,
        array,
        object
    };

    Kind kind = Kind::null;
    bool boolean = false;
    double number = 0.0;
    std::string text; // A string's value, or a number as it was written.
    std::vector<JsonValue> items;
    std::vector<std::pair<std::string, JsonValue>> members;

    // The member named key, or null if this isn't an object or has no such member.
    const JsonValue *find(std::string_view key) const;
    // The same, but a missing member or a value of another kind is an error.
    const JsonValue &at(std::string_view key) const;
    const std::string &string() const;
    // A non-negative integer below 2^53.
    uint64_t integer() const;
};

JsonValue parse_json(std::string_view text, const std::string &where);

// text as a JSON string literal, appended to result: control characters escaped (\n, \t and the like where JSON has
// a short form), and bytes that aren't well-formed
// UTF-8 replaced by U+FFFD, one each, so the result is always valid JSON.
void append_json_string(std::string &result, std::string_view text);

// value as compact JSON, appended to result, as Rust's serde_json writes it: members in their order, integers as
// written, other numbers in the shortest form that reads back the same ("1.5", "3.0", "1e21", "1e-7").
void append_json(std::string &result, const JsonValue &value);

// codepoint as UTF-8, appended to result.
void append_utf8(std::string &result, uint32_t codepoint);
JsonValue read_json_file(const std::string &path);
