// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "harmony.h"

#include "json.h"
#include "tokenizer.h"

#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace {

// Builds the prompt as a run of special tokens and the text between them. Each run of text is encoded whole, as
// tokenizing the rendered string would encode it, so the tokens match the template's string tokenized wherever the
// message text holds no special token's text.
class Renderer {
  public:
    explicit Renderer(const Tokenizer *tokenizer) : tokenizer_(tokenizer) {}

    void special(std::string_view name) {
        flush();
        text_ += name;
        if (tokenizer_) {
            tokens_.push_back(tokenizer_->special_token(name));
        }
    }
    void text(std::string_view text) {
        text_ += text;
        pending_ += text;
    }

    std::string take_text() {
        flush();
        return std::move(text_);
    }
    // Where the next token goes.
    size_t position() {
        flush();
        return tokens_.size();
    }
    std::vector<int32_t> take_tokens() {
        flush();
        return std::move(tokens_);
    }

  private:
    void flush() {
        if (tokenizer_ && !pending_.empty()) {
            const std::vector<int32_t> encoded = tokenizer_->encode_text(pending_);
            tokens_.insert(tokens_.end(), encoded.begin(), encoded.end());
        }
        pending_.clear();
    }

    const Tokenizer *tokenizer_;
    std::string text_;
    std::string pending_;
    std::vector<int32_t> tokens_;
};

const std::string *string_member(const JsonValue &object, std::string_view key) {
    const JsonValue *member = object.find(key);
    return member && member->kind == JsonValue::Kind::string ? &member->text : nullptr;
}

const JsonValue *array_member(const JsonValue &object, std::string_view key) {
    const JsonValue *member = object.find(key);
    return member && member->kind == JsonValue::Kind::array ? member : nullptr;
}

// A JSON Schema as the TypeScript type openai-harmony writes for it, quirks and all: a description's newlines are
// not commented, a oneOf is a list of alternatives, enums are strings only, and anything else is "any". A property's
// own oneOf (property) differs from a nested one: its alternatives don't repeat its description, and their string
// defaults go unquoted where they have an enum.
std::string typescript(const JsonValue &schema, const std::string &indent, bool property = false);
std::string nullable_typescript(const JsonValue &schema, const std::string &indent);

// A default, after "// default: ": a string as is if enums count and the schema has one, else quoted.
std::string default_text(const JsonValue &schema, const JsonValue &value, bool enums_count = true) {
    const JsonValue *values = array_member(schema, "enum");
    if (value.kind == JsonValue::Kind::string) {
        return enums_count && values && !values->items.empty() ? value.text : "\"" + value.text + "\"";
    }
    std::string text;
    append_json(text, value);
    return text;
}

std::string object_typescript(const JsonValue &schema, const std::string &indent) {
    std::string out;
    if (const std::string *description = string_member(schema, "description")) {
        out += indent + "// " + *description + "\n";
    }
    out += "{\n";
    const JsonValue *properties = schema.find("properties");
    const JsonValue *required = array_member(schema, "required");
    static const JsonValue none;
    for (const auto &[name, property] : (properties ? *properties : none).members) {
        if (const std::string *title = string_member(property, "title")) {
            out += indent + "// " + *title + "\n" + indent + "//\n";
        }
        const std::string *description = string_member(property, "description");
        const JsonValue *alternatives = array_member(property, "oneOf");
        const std::string *first = alternatives && !alternatives->items.empty()
                                       ? string_member(alternatives->items[0], "description")
                                       : nullptr;
        // A oneOf's description follows the examples, and is left out if its first alternative repeats it.
        if (description && !alternatives) {
            out += indent + "// " + *description + "\n";
        }
        if (const JsonValue *examples = array_member(property, "examples"); examples && !examples->items.empty()) {
            out += indent + "// Examples:\n";
            for (const JsonValue &example : examples->items) {
                if (example.kind == JsonValue::Kind::string) {
                    out += indent + "// - \"" + example.text + "\"\n";
                }
            }
        }
        if (description && alternatives && !(first && *first == *description)) {
            out += indent + "// " + *description + "\n";
        }
        bool optional = true;
        for (const JsonValue &item : (required ? *required : none).items) {
            optional = optional && !(item.kind == JsonValue::Kind::string && item.text == name);
        }
        const std::string label = indent + name + (optional ? "?:" : ":");
        const JsonValue *value = property.find("default");
        if (alternatives) {
            if (value) {
                out += indent + "// default: " + default_text(property, *value) + "\n";
            }
            out += label + typescript(property, indent, true) + "\n" + indent + ",\n";
        } else {
            out += label + " " + nullable_typescript(property, indent + "    ") + ",";
            if (value) {
                out += " // default: " + default_text(property, *value);
            }
            out += "\n";
        }
    }
    return out + indent + "}";
}

std::string typescript(const JsonValue &schema, const std::string &indent, bool property) {
    if (schema.kind != JsonValue::Kind::object) {
        return "any";
    }
    if (const JsonValue *alternatives = array_member(schema, "oneOf")) {
        std::string out;
        const std::string *property_description = property ? string_member(schema, "description") : nullptr;
        for (size_t i = 0; i < alternatives->items.size(); ++i) {
            const JsonValue &alternative = alternatives->items[i];
            out += "\n" + indent + " | " + nullable_typescript(alternative, indent + "   ");
            const std::string *description = string_member(alternative, "description");
            if (description && property_description && (i == 0 || *description == *property_description)) {
                description = nullptr;
            }
            const JsonValue *value = alternative.find("default");
            if (description || value) {
                out += " // " + (description ? *description : "");
                if (value) {
                    out += (description ? " default: " : "default: ") + default_text(alternative, *value, property);
                }
            }
        }
        return out;
    }
    std::string out = "any";
    const JsonValue *type = schema.find("type");
    if (type && type->kind == JsonValue::Kind::array) {
        out.clear();
        for (const JsonValue &name : type->items) {
            if (name.kind == JsonValue::Kind::string) {
                out += (out.empty() ? "" : " | ") + (name.text == "integer" ? std::string("number") : name.text);
            }
        }
        if (out.empty()) {
            out = "any";
        }
    } else if (type && type->kind == JsonValue::Kind::string) {
        const std::string &name = type->text;
        if (name == "object") {
            out = object_typescript(schema, indent);
        } else if (name == "array") {
            const JsonValue *items = schema.find("items");
            out = items ? typescript(*items, indent) + "[]" : "Array<any>";
        } else if (name == "string") {
            out = "string";
            if (const JsonValue *values = array_member(schema, "enum")) {
                std::string strings;
                for (const JsonValue &value : values->items) {
                    if (value.kind == JsonValue::Kind::string) {
                        strings += (strings.empty() ? "\"" : " | \"") + value.text + "\"";
                    }
                }
                if (!strings.empty()) {
                    out = strings;
                }
            }
        } else if (name == "number" || name == "integer") {
            out = "number";
        } else if (name == "boolean") {
            out = "boolean";
        }
    }
    return out;
}

// A property's or oneOf alternative's type: with " | null" if the schema says nullable and the type doesn't
// mention null yet.
std::string nullable_typescript(const JsonValue &schema, const std::string &indent) {
    std::string out = typescript(schema, indent);
    const JsonValue *nullable = schema.find("nullable");
    if (nullable && nullable->kind == JsonValue::Kind::boolean && nullable->boolean &&
        out.find("null") == std::string::npos) {
        out += " | null";
    }
    return out;
}

void render(Renderer &out, const HarmonyConversation &c, std::vector<size_t> *message_starts = nullptr) {
    out.special("<|start|>");
    out.text("system");
    out.special("<|message|>");
    out.text(c.model_identity + "\nKnowledge cutoff: 2024-06\nCurrent date: " + c.date +
             "\n\nReasoning: " + c.reasoning_effort +
             "\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.");
    if (!c.tools.empty()) {
        out.text("\nCalls to these tools must go to the commentary channel: 'functions'.");
    }
    out.special("<|end|>");

    if (!c.instructions.empty() || !c.tools.empty()) {
        out.special("<|start|>");
        out.text("developer");
        out.special("<|message|>");
        if (!c.instructions.empty()) {
            out.text("# Instructions\n\n" + c.instructions + (c.tools.empty() ? "" : "\n\n"));
        }
        if (!c.tools.empty()) {
            std::string text = "# Tools\n\n## functions\n\nnamespace functions {\n\n";
            for (const HarmonyTool &tool : c.tools) {
                // Each line commented, as Rust's str::lines splits them: at \n or \r\n, no line after a last \n.
                for (size_t at = 0; at < tool.description.size();) {
                    const size_t end = std::min(tool.description.find('\n', at), tool.description.size());
                    const size_t cr = end > at && tool.description[end - 1] == '\r' && end < tool.description.size();
                    text += "// " + tool.description.substr(at, end - at - cr) + "\n";
                    at = end + 1;
                }
                text += "type " + tool.name + " = ";
                text += tool.parameters.kind == JsonValue::Kind::null
                            ? "() => any;\n\n"
                            : "(_: " + typescript(tool.parameters, "") + ") => any;\n\n";
            }
            out.text(text + "} // namespace functions");
        }
        out.special("<|end|>");
    }

    // Once the last assistant message is a final answer, analysis before the first final answer is dropped.
    size_t first_final = 0;
    bool last_is_final = false;
    for (size_t i = c.messages.size(); i-- > 0;) {
        if (c.messages[i].role == HarmonyMessage::Role::assistant) {
            last_is_final = c.messages[i].channel == "final";
            break;
        }
    }
    while (last_is_final && c.messages[first_final].channel != "final") {
        ++first_final;
    }
    for (size_t i = 0; i < c.messages.size(); ++i) {
        const HarmonyMessage &message = c.messages[i];
        const bool call = message.role == HarmonyMessage::Role::assistant && !message.tool.empty();
        if (message_starts) {
            message_starts->push_back(out.position());
        }
        if (message.role == HarmonyMessage::Role::assistant && message.channel == "analysis" && i < first_final) {
            continue;
        }
        out.special("<|start|>");
        if (message.role == HarmonyMessage::Role::user) {
            out.text("user");
        } else if (message.role == HarmonyMessage::Role::tool) {
            out.text(message.tool + " to=assistant");
            out.special("<|channel|>");
            out.text("commentary");
        } else {
            out.text(call ? "assistant to=" + message.tool : "assistant");
            out.special("<|channel|>");
            out.text(message.channel);
            if (call) {
                out.text(" ");
                out.special("<|constrain|>");
                out.text("json");
            }
        }
        out.special("<|message|>");
        out.text(message.content);
        out.special(call ? "<|call|>" : "<|end|>");
    }

    if (message_starts) {
        message_starts->push_back(out.position());
    }
    out.special("<|start|>");
    out.text("assistant");
}

[[noreturn]] void refuse(const std::string &message) {
    throw std::runtime_error(message);
}

// A message's content: a string, or an array of text parts joined.
std::string message_text(const JsonValue &content) {
    if (content.kind == JsonValue::Kind::string) {
        return content.text;
    }
    if (content.kind == JsonValue::Kind::null) {
        return {};
    }
    if (content.kind != JsonValue::Kind::array) {
        refuse("message content must be a string or an array of text parts");
    }
    std::string text;
    for (const JsonValue &part : content.items) {
        const std::string *type = string_member(part, "type");
        const std::string *value = string_member(part, "text");
        if (!type || *type != "text" || !value) {
            refuse("only text content parts are supported");
        }
        text += *value;
    }
    return text;
}

HarmonyTool tool_from_json(const JsonValue &name, const JsonValue *description, const JsonValue *parameters) {
    HarmonyTool tool;
    tool.name = name.string();
    if (tool.name.empty() || tool.name.find_first_of(" \n<") != std::string::npos) {
        refuse("bad tool name: " + tool.name);
    }
    if (description && description->kind != JsonValue::Kind::null) {
        tool.description = description->string();
    }
    if (parameters) {
        tool.parameters = *parameters;
    }
    return tool;
}

// The name of the function an earlier call with this ID called.
const std::string &called_function(const std::vector<std::pair<std::string, std::string>> &calls,
                                   const std::string &id) {
    for (const auto &[call_id, function] : calls) {
        if (call_id == id) {
            return function;
        }
    }
    refuse("a tool result's ID matches no earlier tool call: " + id);
}

} // namespace

std::string harmony_render_text(const HarmonyConversation &conversation) {
    Renderer out(nullptr);
    render(out, conversation);
    return out.take_text();
}

std::vector<int32_t> harmony_render_tokens(const Tokenizer &tokenizer, const HarmonyConversation &conversation,
                                           std::vector<size_t> *message_starts) {
    Renderer out(&tokenizer);
    render(out, conversation, message_starts);
    return out.take_tokens();
}

HarmonyConversation harmony_from_chat_request(const JsonValue &request) {
    HarmonyConversation conversation;
    if (request.kind != JsonValue::Kind::object) {
        refuse("the request body must be a JSON object");
    }
    for (const char *key : {"reasoning_effort", "reasoning"}) {
        if (const JsonValue *value = request.find(key)) {
            const JsonValue *effort = std::string_view(key) == "reasoning" ? value->find("effort") : value;
            if (!effort || effort->kind != JsonValue::Kind::string ||
                (effort->text != "low" && effort->text != "medium" && effort->text != "high")) {
                refuse("reasoning effort must be low, medium or high");
            }
            conversation.reasoning_effort = effort->text;
        }
    }
    const JsonValue *choice = request.find("tool_choice");
    if (choice && choice->kind != JsonValue::Kind::null &&
        !(choice->kind == JsonValue::Kind::string && (choice->text == "none" || choice->text == "auto"))) {
        refuse("tool_choice must be auto or none");
    }
    if (const JsonValue *tools = request.find("tools"); tools && tools->kind != JsonValue::Kind::null) {
        if (tools->kind != JsonValue::Kind::array) {
            refuse("tools must be an array");
        }
        for (const JsonValue &tool : tools->items) {
            const std::string *type = string_member(tool, "type");
            const JsonValue *function = tool.find("function");
            if (!type || *type != "function" || !function) {
                refuse("only function tools are supported");
            }
            conversation.tools.push_back(
                tool_from_json(function->at("name"), function->find("description"), function->find("parameters")));
        }
    }
    const JsonValue *messages = request.find("messages");
    if (!messages || messages->kind != JsonValue::Kind::array || messages->items.empty()) {
        refuse("messages must be a non-empty array");
    }
    std::vector<std::pair<std::string, std::string>> calls; // Each tool call's ID and function.
    for (size_t i = 0; i < messages->items.size(); ++i) {
        const JsonValue &message = messages->items[i];
        const std::string *role = string_member(message, "role");
        if (!role) {
            refuse("each message needs a role");
        }
        const JsonValue *content = message.find("content");
        const std::string text = content ? message_text(*content) : std::string();
        if (i == 0 && (*role == "system" || *role == "developer")) {
            conversation.instructions = text;
        } else if (*role == "user") {
            conversation.messages.push_back({HarmonyMessage::Role::user, "", "", text});
        } else if (*role == "assistant") {
            const JsonValue *tool_calls = message.find("tool_calls");
            const bool calling = tool_calls && tool_calls->kind == JsonValue::Kind::array && !tool_calls->items.empty();
            for (const char *key : {"reasoning_content", "reasoning"}) {
                const std::string *reasoning = string_member(message, key);
                if (reasoning && !reasoning->empty()) {
                    conversation.messages.push_back({HarmonyMessage::Role::assistant, "analysis", "", *reasoning});
                    break;
                }
            }
            if (!text.empty() || !calling) {
                conversation.messages.push_back(
                    {HarmonyMessage::Role::assistant, calling ? "commentary" : "final", "", text});
            }
            for (size_t k = 0; calling && k < tool_calls->items.size(); ++k) {
                const JsonValue &call = tool_calls->items[k];
                const JsonValue &function = call.at("function");
                const std::string &name = function.at("name").string();
                calls.emplace_back(call.at("id").string(), name);
                conversation.messages.push_back({HarmonyMessage::Role::assistant, "commentary", "functions." + name,
                                                 function.at("arguments").string()});
            }
        } else if (*role == "tool") {
            const std::string &function = called_function(calls, message.at("tool_call_id").string());
            conversation.messages.push_back({HarmonyMessage::Role::tool, "", "functions." + function, text});
        } else {
            refuse("a " + *role + " message is only supported first");
        }
    }
    if (choice && choice->kind == JsonValue::Kind::string && choice->text == "none") {
        conversation.tools.clear();
    }
    return conversation;
}

namespace {

// The text blocks of an Anthropic content value (a string, or blocks) joined by blank lines.
std::string anthropic_text(const JsonValue &content) {
    if (content.kind == JsonValue::Kind::string) {
        return content.text;
    }
    if (content.kind != JsonValue::Kind::array) {
        refuse("content must be a string or an array of content blocks");
    }
    std::string text;
    for (const JsonValue &block : content.items) {
        const std::string *type = string_member(block, "type");
        if (!type || *type != "text") {
            refuse((type ? *type : std::string("untyped")) + " content blocks are not supported here");
        }
        text += (text.empty() ? "" : "\n\n") + block.at("text").string();
    }
    return text;
}

} // namespace

HarmonyConversation harmony_from_messages_request(const JsonValue &request) {
    HarmonyConversation conversation;
    if (request.kind != JsonValue::Kind::object) {
        refuse("the request body must be a JSON object");
    }
    if (const JsonValue *system = request.find("system")) {
        conversation.instructions = anthropic_text(*system);
    }
    const JsonValue *choice = request.find("tool_choice");
    const std::string *choice_type = choice ? string_member(*choice, "type") : nullptr;
    if (choice && choice->kind != JsonValue::Kind::null &&
        (!choice_type || (*choice_type != "auto" && *choice_type != "none"))) {
        refuse("tool_choice must be auto or none");
    }
    if (const JsonValue *tools = request.find("tools"); tools && tools->kind != JsonValue::Kind::null) {
        if (tools->kind != JsonValue::Kind::array) {
            refuse("tools must be an array");
        }
        for (const JsonValue &tool : tools->items) {
            const std::string *type = string_member(tool, "type");
            if (type && *type != "custom") {
                refuse("only custom tools are supported: " + *type);
            }
            conversation.tools.push_back(
                tool_from_json(tool.at("name"), tool.find("description"), tool.find("input_schema")));
        }
    }
    const JsonValue *messages = request.find("messages");
    if (!messages || messages->kind != JsonValue::Kind::array || messages->items.empty()) {
        refuse("messages must be a non-empty array");
    }
    std::vector<std::pair<std::string, std::string>> calls; // Each tool_use's ID and function.
    for (const JsonValue &message : messages->items) {
        const std::string *role = string_member(message, "role");
        const JsonValue *content = message.find("content");
        if (!role || !content) {
            refuse("each message needs a role and content");
        }
        if (*role != "user" && *role != "assistant") {
            refuse("message role must be user or assistant");
        }
        const bool user = *role == "user";
        const HarmonyMessage::Role speaker = user ? HarmonyMessage::Role::user : HarmonyMessage::Role::assistant;
        if (content->kind != JsonValue::Kind::array) {
            conversation.messages.push_back({speaker, user ? "" : "final", "", anthropic_text(*content)});
            continue;
        }
        bool calling = false;
        for (const JsonValue &block : content->items) {
            const std::string *type = string_member(block, "type");
            calling = calling || (type && *type == "tool_use");
        }
        const char *text_channel = user ? "" : calling ? "commentary" : "final";
        std::string text; // Text blocks in a row, joined.
        bool in_text = false;
        const auto end_text = [&] {
            if (in_text) {
                conversation.messages.push_back({speaker, text_channel, "", text});
            }
            text.clear();
            in_text = false;
        };
        for (const JsonValue &block : content->items) {
            const std::string *type = string_member(block, "type");
            if (!type) {
                refuse("each content block needs a type");
            }
            if (*type == "text") {
                text += (in_text ? "\n\n" : "") + block.at("text").string();
                in_text = true;
                continue;
            }
            end_text();
            if (*type == "thinking" && !user) {
                conversation.messages.push_back(
                    {HarmonyMessage::Role::assistant, "analysis", "", block.at("thinking").string()});
            } else if (*type == "redacted_thinking" && !user) {
                // Not ours: nothing to render.
            } else if (*type == "tool_use" && !user) {
                const std::string &name = block.at("name").string();
                calls.emplace_back(block.at("id").string(), name);
                std::string arguments;
                append_json(arguments, block.at("input"));
                conversation.messages.push_back(
                    {HarmonyMessage::Role::assistant, "commentary", "functions." + name, arguments});
            } else if (*type == "tool_result" && user) {
                const std::string &function = called_function(calls, block.at("tool_use_id").string());
                const JsonValue *result = block.find("content");
                conversation.messages.push_back({HarmonyMessage::Role::tool, "", "functions." + function,
                                                 result ? anthropic_text(*result) : std::string()});
            } else {
                refuse(*type + " content blocks are not supported in " + *role + " messages");
            }
        }
        end_text();
    }
    if (choice_type && *choice_type == "none") {
        conversation.tools.clear();
    }
    return conversation;
}

namespace {

// The bytes of text that end with a whole UTF-8 character (or with bytes that can never start or continue one).
size_t whole_utf8_prefix(std::string_view text) {
    size_t i = text.size();
    size_t continuation = 0;
    while (i > 0 && continuation < 3 && (uint8_t(text[i - 1]) & 0xc0) == 0x80) {
        --i;
        ++continuation;
    }
    if (i == 0) {
        return continuation == text.size() ? text.size() : 0;
    }
    const uint8_t lead = uint8_t(text[i - 1]);
    const size_t length = lead >= 0xf0 ? 4 : lead >= 0xe0 ? 3 : lead >= 0xc0 ? 2 : 1;
    return length > continuation + 1 && lead >= 0xc0 && lead < 0xf8 ? i - 1 : text.size();
}

// The value of "to=" in a Harmony header, or empty: the header's text with \x01 for <|channel|> and a space for
// <|constrain|> ("\x01commentary to=functions.get_weather  json").
std::string header_recipient(std::string_view header) {
    const size_t at = header.find("to=");
    if (at == std::string_view::npos || (at > 0 && header[at - 1] != ' ' && header[at - 1] != '\x01')) {
        return {};
    }
    const size_t end = header.find_first_of(" \x01", at + 3);
    return std::string(header.substr(at + 3, end == std::string_view::npos ? std::string_view::npos : end - at - 3));
}

} // namespace

void HarmonyStream::emit(std::vector<Delta> &deltas, bool all) {
    const size_t length = all ? held_.size() : whole_utf8_prefix(held_);
    if (length == 0) {
        return;
    }
    if (!deltas.empty() && deltas.back().kind == kind_ && kind_ != Delta::Kind::tool_call) {
        deltas.back().text.append(held_, 0, length);
    } else {
        deltas.push_back({kind_, held_.substr(0, length)});
    }
    held_.erase(0, length);
}

void HarmonyStream::begin_content(std::vector<Delta> &deltas) {
    std::string recipient = header_recipient(role_);
    if (recipient.empty()) {
        recipient = header_recipient(header_);
    }
    const size_t channel_at = header_.find('\x01');
    const std::string_view channel =
        channel_at == std::string::npos
            ? std::string_view()
            : std::string_view(header_).substr(channel_at + 1, header_.find(' ', channel_at) - channel_at - 1);
    if (!recipient.empty()) {
        deltas.push_back({Delta::Kind::tool_call, recipient});
        kind_ = Delta::Kind::tool_arguments;
    } else if (channel == "analysis") {
        kind_ = Delta::Kind::reasoning;
    } else {
        kind_ = Delta::Kind::text;
    }
}

HarmonyStream::State HarmonyStream::push_special(std::string_view name, std::vector<Delta> &deltas) {
    if (state_ != State::open) {
        return state_ = State::invalid;
    }
    if (part_ == Part::between) {
        if (name != "<|start|>") {
            return state_ = State::invalid;
        }
        part_ = Part::role;
        role_.clear();
        header_.clear();
        return state_;
    }
    if (part_ == Part::role || part_ == Part::header) {
        if (part_ == Part::role && role_.substr(0, role_.find(' ')) != "assistant") {
            return state_ = State::invalid;
        }
        if (name == "<|channel|>" || name == "<|constrain|>") {
            header_ += name == "<|channel|>" ? '\x01' : ' '; // The channel's name follows \x01.
            part_ = Part::header;
        } else if (name == "<|message|>") {
            begin_content(deltas);
            part_ = Part::content;
        } else {
            return state_ = State::invalid;
        }
        return state_;
    }
    // Content.
    if (name != "<|end|>" && name != "<|return|>" && name != "<|call|>") {
        return state_ = State::invalid;
    }
    emit(deltas, true);
    const bool tool = kind_ == Delta::Kind::tool_arguments;
    if (name == "<|end|>") {
        part_ = Part::between;
    } else if (name == "<|return|>" && !tool) {
        state_ = State::done;
    } else if (name == "<|call|>" && tool) {
        state_ = State::call;
    } else {
        state_ = State::invalid;
    }
    return state_;
}

HarmonyStream::State HarmonyStream::push_text(std::string_view bytes, std::vector<Delta> &deltas) {
    if (state_ != State::open || part_ == Part::between) {
        return state_ = State::invalid;
    }
    if (part_ == Part::role) {
        role_ += bytes;
    } else if (part_ == Part::header) {
        header_ += bytes;
    } else {
        held_ += bytes;
        emit(deltas, false);
    }
    return state_;
}

void HarmonyStream::finish(std::vector<Delta> &deltas) {
    if (part_ == Part::content) {
        emit(deltas, true);
    }
}
