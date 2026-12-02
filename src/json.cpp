// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "json.h"

#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <stdexcept>

// codepoint as UTF-8, appended to result.
void append_utf8(std::string &result, uint32_t codepoint) {
    if (codepoint <= 0x7f) {
        result.push_back(char(codepoint));
    } else if (codepoint <= 0x7ff) {
        result.push_back(char(0xc0 | (codepoint >> 6)));
        result.push_back(char(0x80 | (codepoint & 0x3f)));
    } else if (codepoint <= 0xffff) {
        result.push_back(char(0xe0 | (codepoint >> 12)));
        result.push_back(char(0x80 | ((codepoint >> 6) & 0x3f)));
        result.push_back(char(0x80 | (codepoint & 0x3f)));
    } else {
        result.push_back(char(0xf0 | (codepoint >> 18)));
        result.push_back(char(0x80 | ((codepoint >> 12) & 0x3f)));
        result.push_back(char(0x80 | ((codepoint >> 6) & 0x3f)));
        result.push_back(char(0x80 | (codepoint & 0x3f)));
    }
}

namespace {

[[noreturn]] void fail(const std::string &message) {
    throw std::runtime_error(message);
}

class JsonParser {
  public:
    JsonParser(std::string_view text, const std::string &where) : text_(text), where_(where) {}

    JsonValue document() {
        JsonValue result = value(0);
        skip_space();
        if (offset_ != text_.size()) {
            error("trailing bytes after JSON");
        }
        return result;
    }

  private:
    [[noreturn]] void error(const char *message) const {
        fail(where_ + ": " + message + " at byte " + std::to_string(offset_));
    }

    void skip_space() {
        while (offset_ < text_.size() &&
               (text_[offset_] == ' ' || text_[offset_] == '\n' || text_[offset_] == '\r' || text_[offset_] == '\t')) {
            ++offset_;
        }
    }

    bool consume(char c) {
        skip_space();
        if (offset_ < text_.size() && text_[offset_] == c) {
            ++offset_;
            return true;
        }
        return false;
    }

    void expect(char c) {
        if (!consume(c)) {
            error("malformed JSON");
        }
    }

    bool literal(std::string_view word) {
        if (text_.substr(offset_, word.size()) != word) {
            return false;
        }
        offset_ += word.size();
        return true;
    }

    uint32_t hex4() {
        uint32_t result = 0;
        if (offset_ + 4 > text_.size() ||
            std::from_chars(text_.data() + offset_, text_.data() + offset_ + 4, result, 16).ptr !=
                text_.data() + offset_ + 4) {
            error("bad \\u escape");
        }
        offset_ += 4;
        return result;
    }

    std::string string() {
        expect('"');
        std::string result;
        while (true) {
            if (offset_ >= text_.size()) {
                error("unterminated string");
            }
            const char c = text_[offset_++];
            if (c == '"') {
                return result;
            }
            if (uint8_t(c) < 0x20) {
                error("control character in string");
            }
            if (c != '\\') {
                result.push_back(c);
                continue;
            }
            if (offset_ >= text_.size()) {
                error("unterminated string");
            }
            const char escape = text_[offset_++];
            // Pairs of an escape letter and the character it stands for.
            constexpr std::string_view escapes = "\"\"\\\\//b\bf\fn\nr\rt\t";
            size_t simple = 0;
            while (simple < escapes.size() && escapes[simple] != escape) {
                simple += 2;
            }
            if (simple < escapes.size()) {
                result.push_back(escapes[simple + 1]);
            } else if (escape == 'u') {
                uint32_t codepoint = hex4();
                if (codepoint >= 0xd800 && codepoint < 0xdc00) {
                    if (!literal("\\u")) {
                        error("unpaired surrogate");
                    }
                    const uint32_t low = hex4();
                    if (low < 0xdc00 || low >= 0xe000) {
                        error("unpaired surrogate");
                    }
                    codepoint = 0x10000 + ((codepoint - 0xd800) << 10) + (low - 0xdc00);
                } else if (codepoint >= 0xdc00 && codepoint < 0xe000) {
                    error("unpaired surrogate");
                }
                append_utf8(result, codepoint);
            } else {
                error("bad string escape");
            }
        }
    }

    JsonValue value(size_t depth) {
        if (depth > 64) {
            error("JSON nested too deeply");
        }
        JsonValue result;
        skip_space();
        if (offset_ >= text_.size()) {
            error("missing JSON value");
        }
        const char c = text_[offset_];
        if (c == '"') {
            result.kind = JsonValue::Kind::string;
            result.text = string();
        } else if (consume('{')) {
            result.kind = JsonValue::Kind::object;
            if (!consume('}')) {
                do {
                    std::string key = string();
                    expect(':');
                    result.members.emplace_back(std::move(key), value(depth + 1));
                } while (consume(','));
                expect('}');
            }
        } else if (consume('[')) {
            result.kind = JsonValue::Kind::array;
            if (!consume(']')) {
                do {
                    result.items.push_back(value(depth + 1));
                } while (consume(','));
                expect(']');
            }
        } else if (literal("true") || literal("false")) {
            result.kind = JsonValue::Kind::boolean;
            result.boolean = c == 't';
        } else if (literal("null")) {
            result.kind = JsonValue::Kind::null;
        } else {
            // JSON's number grammar: from_chars alone would also take "inf", "nan" and leading zeros.
            size_t digits = offset_ + (c == '-');
            if (digits >= text_.size() || text_[digits] < '0' || text_[digits] > '9' ||
                (text_[digits] == '0' && digits + 1 < text_.size() && text_[digits + 1] >= '0' &&
                 text_[digits + 1] <= '9')) {
                error("malformed JSON value");
            }
            const auto [end, status] =
                std::from_chars(text_.data() + offset_, text_.data() + text_.size(), result.number);
            if (status != std::errc() || end == text_.data() + offset_) {
                error("malformed JSON value");
            }
            result.text.assign(text_.data() + offset_, end);
            offset_ = size_t(end - text_.data());
            result.kind = JsonValue::Kind::number;
        }
        return result;
    }

    std::string_view text_;
    const std::string &where_;
    size_t offset_ = 0;
};

} // namespace

const JsonValue *JsonValue::find(std::string_view key) const {
    for (const auto &[name, member] : members) {
        if (name == key) {
            return &member;
        }
    }
    return nullptr;
}

const JsonValue &JsonValue::at(std::string_view key) const {
    const JsonValue *member = find(key);
    if (!member) {
        fail("JSON object has no member " + std::string(key));
    }
    return *member;
}

const std::string &JsonValue::string() const {
    if (kind != Kind::string) {
        fail("JSON value is not a string");
    }
    return text;
}

uint64_t JsonValue::integer() const {
    if (kind != Kind::number || !(number >= 0.0 && number < 0x1p53) || number != double(uint64_t(number))) {
        fail("JSON value is not a non-negative integer");
    }
    return uint64_t(number);
}

void append_json_string(std::string &result, std::string_view text) {
    result.push_back('"');
    for (size_t offset = 0; offset < text.size();) {
        const uint8_t c = uint8_t(text[offset]);
        if (c == '"' || c == '\\') {
            result.push_back('\\');
            result.push_back(char(c));
            ++offset;
        } else if (c < 0x20) {
            constexpr std::string_view short_forms = "\bb\ff\nn\rr\tt"; // A character and its escape letter.
            const size_t at = short_forms.find(char(c));
            if (at != std::string_view::npos) {
                result.push_back('\\');
                result.push_back(short_forms[at + 1]);
            } else {
                char escape[7];
                std::snprintf(escape, sizeof(escape), "\\u%04x", unsigned(c));
                result += escape;
            }
            ++offset;
        } else if (c < 0x80) {
            result.push_back(char(c));
            ++offset;
        } else {
            // A well-formed UTF-8 sequence as is; anything else, one byte at a time, as U+FFFD.
            const size_t length = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 0;
            uint32_t codepoint = length == 4 ? c & 0x07u : length == 3 ? c & 0x0fu : c & 0x1fu;
            bool valid = length != 0 && length <= 4 && offset + length <= text.size() && c < 0xf5;
            for (size_t k = 1; valid && k < length; ++k) {
                const uint8_t next = uint8_t(text[offset + k]);
                valid = (next & 0xc0) == 0x80;
                codepoint = (codepoint << 6) | (next & 0x3fu);
            }
            const uint32_t smallest = length == 2 ? 0x80 : length == 3 ? 0x800 : 0x10000;
            valid =
                valid && codepoint >= smallest && codepoint <= 0x10ffff && !(codepoint >= 0xd800 && codepoint < 0xe000);
            if (valid) {
                result.append(text.data() + offset, length);
                offset += length;
            } else {
                append_utf8(result, 0xfffd);
                ++offset;
            }
        }
    }
    result.push_back('"');
}

namespace {

// A number as serde_json writes it: an integer that fits 64 bits as written, anything else as the shortest digits
// that read back the same double, placed as Rust's ryu crate places them.
void append_json_number(std::string &result, const JsonValue &value) {
    const std::string_view text = value.text;
    if (text.find_first_of(".eE") == std::string_view::npos) {
        uint64_t magnitude = 0;
        const bool negative = text.front() == '-';
        const auto [end, status] = std::from_chars(text.data() + negative, text.data() + text.size(), magnitude);
        if (status == std::errc() && end == text.data() + text.size() &&
            (!negative || (magnitude != 0 && magnitude <= uint64_t(1) << 63))) { // "-0" is a double.
            if (negative) {
                result.push_back('-');
            }
            result += std::to_string(magnitude);
            return;
        }
    }
    char scientific[32]; // "-d.ddde-ddd"
    const auto [end, status] =
        std::to_chars(scientific, scientific + sizeof(scientific), value.number, std::chars_format::scientific);
    std::string_view form(scientific, size_t(end - scientific));
    if (form.front() == '-') {
        result.push_back('-');
        form.remove_prefix(1);
    }
    const size_t e = form.find('e');
    std::string digits(form.substr(0, e));
    if (digits.size() > 1) {
        digits.erase(1, 1); // the point
    }
    int exponent = 0;
    std::from_chars(form.data() + e + 1 + (form[e + 1] == '+'), form.data() + form.size(), exponent);
    const int length = int(digits.size());
    const int point = exponent + 1; // Where the decimal point falls after the digits' first.
    if (point >= length && point <= 16) {
        result += digits;
        result.append(size_t(point - length), '0');
        result += ".0";
    } else if (point > 0 && point <= 16) {
        result += digits.substr(0, size_t(point));
        result.push_back('.');
        result += digits.substr(size_t(point));
    } else if (point > -5 && point <= 0) {
        result += "0.";
        result.append(size_t(-point), '0');
        result += digits;
    } else {
        result.push_back(digits[0]);
        if (length > 1) {
            result.push_back('.');
            result += digits.substr(1);
        }
        result += "e" + std::to_string(exponent);
    }
}

} // namespace

void append_json(std::string &result, const JsonValue &value) {
    switch (value.kind) {
        case JsonValue::Kind::null:
            result += "null";
            break;
        case JsonValue::Kind::boolean:
            result += value.boolean ? "true" : "false";
            break;
        case JsonValue::Kind::number:
            append_json_number(result, value);
            break;
        case JsonValue::Kind::string:
            append_json_string(result, value.text);
            break;
        case JsonValue::Kind::array:
            result.push_back('[');
            for (size_t i = 0; i < value.items.size(); ++i) {
                if (i > 0) {
                    result.push_back(',');
                }
                append_json(result, value.items[i]);
            }
            result.push_back(']');
            break;
        case JsonValue::Kind::object:
            result.push_back('{');
            for (size_t i = 0; i < value.members.size(); ++i) {
                if (i > 0) {
                    result.push_back(',');
                }
                append_json_string(result, value.members[i].first);
                result.push_back(':');
                append_json(result, value.members[i].second);
            }
            result.push_back('}');
            break;
    }
}

JsonValue parse_json(std::string_view text, const std::string &where) {
    return JsonParser(text, where).document();
}

JsonValue read_json_file(const std::string &path) {
    std::FILE *file = std::fopen(path.c_str(), "rb");
    if (!file) {
        fail("cannot open " + path + ": " + std::strerror(errno));
    }
    std::string text;
    char buffer[65536];
    size_t count;
    while ((count = std::fread(buffer, 1, sizeof(buffer), file)) > 0) {
        text.append(buffer, count);
    }
    const bool error = std::ferror(file) != 0;
    std::fclose(file);
    if (error) {
        fail("cannot read " + path);
    }
    return parse_json(text, path);
}
