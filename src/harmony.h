// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "json.h"

#include <cstdint>
#include <string>
#include <vector>

class Tokenizer;

// A function the model may call, rendered in the developer message as a TypeScript type in `namespace functions`.
struct HarmonyTool {
    std::string name;
    std::string description;
    JsonValue parameters; // Its JSON Schema; null if none was given.
};

// A conversation for gpt-oss's Harmony prompt format: system and developer messages, then user turns, the
// assistant's earlier messages and tool results.
struct HarmonyMessage {
    enum class Role {
        user,
        assistant,
        tool, // A tool's result.
    };
    Role role;
    // An assistant message's channel: "analysis" (reasoning), "commentary" (a tool call, or text before one) or
    // "final" (the answer).
    std::string channel;
    // A tool call: the function called, as "functions.NAME", and its arguments as the content. A tool result: the
    // function whose result it is.
    std::string tool;
    std::string content;
};

struct HarmonyConversation {
    std::string model_identity = "You are ChatGPT, a large language model trained by OpenAI.";
    std::string date; // Current date, YYYY-MM-DD.
    std::string reasoning_effort = "medium";
    std::string instructions; // The developer message's instructions; none if empty.
    std::vector<HarmonyTool> tools;
    std::vector<HarmonyMessage> messages;
};

// The conversation as openai-harmony renders it for the assistant's next message, ending with "<|start|>assistant".
// Analysis before the first final answer is dropped once the last assistant message is a final answer. The text
// form shows special tokens by name; the tokens never make a special token from message text.
std::string harmony_render_text(const HarmonyConversation &conversation);
// With message_starts, also where each message's tokens begin (a dropped one's: where the next begins), then where the
// final "<|start|>assistant" does.
std::vector<int32_t> harmony_render_tokens(const Tokenizer &tokenizer, const HarmonyConversation &conversation,
                                           std::vector<size_t> *message_starts = nullptr);

// The conversation of an OpenAI Chat Completions request: "messages" (a first system or developer message, then
// user, assistant (with "reasoning_content" and "tool_calls") and tool messages), "tools", "tool_choice" and
// "reasoning_effort" or "reasoning". Its other fields are the caller's. What can't be rendered is an error.
HarmonyConversation harmony_from_chat_request(const JsonValue &request);
// The same for an Anthropic Messages request: "system", "messages" (text, thinking, tool_use and tool_result
// blocks), "tools" and "tool_choice".
HarmonyConversation harmony_from_messages_request(const JsonValue &request);

// Generated tokens after the prompt's "<|start|>assistant", parsed as they arrive into what a client is sent:
// reasoning (the analysis channel), text (final, and commentary to no one) and tool calls (a recipient, then its
// arguments). Text is passed on only up to the last whole UTF-8 character; the rest waits for the next token.
class HarmonyStream {
  public:
    struct Delta {
        enum class Kind {
            reasoning,
            text,
            tool_call,      // text: the recipient, as "functions.NAME"
            tool_arguments, // text: more of the call's arguments
        };
        Kind kind;
        std::string text;
    };
    enum class State {
        open,    // Expecting more tokens.
        done,    // <|return|>: the answer is complete.
        call,    // <|call|>: a tool call is complete.
        invalid, // A token Harmony doesn't allow here; generation should stop.
    };

    // Each generated token as either a special token's text ("<|end|>") or ordinary text's bytes.
    State push_special(std::string_view name, std::vector<Delta> &deltas);
    State push_text(std::string_view bytes, std::vector<Delta> &deltas);
    // Whatever text is held back at the end of generation (an incomplete character, written as is).
    void finish(std::vector<Delta> &deltas);

    State state() const {
        return state_;
    }

  private:
    enum class Part {
        role,    // After <|start|>: the role, which must be "assistant", and maybe " to=RECIPIENT".
        header,  // After <|channel|> or <|constrain|>: channel, recipient and content type, up to <|message|>.
        content, // After <|message|>: up to <|end|>, <|return|> or <|call|>.
        between, // After <|end|>: only <|start|> may follow.
    };
    void begin_content(std::vector<Delta> &deltas);
    void emit(std::vector<Delta> &deltas, bool all);

    Part part_ = Part::header; // The prompt ends with "<|start|>assistant".
    State state_ = State::open;
    std::string role_ = "assistant";
    std::string header_;
    Delta::Kind kind_ = Delta::Kind::text;
    std::string held_;
};
