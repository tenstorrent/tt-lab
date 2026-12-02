// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// tt-lab serve: a small HTTP/1.1 server on one thread around a poll() loop. Requests are read whole (bounded) before
// they are answered; responses are queued on their connection and written as the socket takes them.

#include "serve.h"

#include "harmony.h"
#include "json.h"
#include "sampling.h"
#include "tokenizer.h"

#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdexcept>
#include <string_view>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr size_t max_header_bytes = 16 * 1024;
constexpr size_t max_body_bytes = 8 * 1024 * 1024;
constexpr size_t max_connections = 64;
constexpr size_t max_queued_jobs = 8;

volatile std::sig_atomic_t stop_requested = 0;

void request_stop(int) {
    stop_requested = 1;
}

class FakeEngine : public ServeEngine {
  public:
    FakeEngine(const Tokenizer &tokenizer, size_t context)
        : tokenizer_(tokenizer), context_(context), vocabulary_(201088), logits_(vocabulary_, -1000.0f),
          answer_(tokenizer.encode("<|channel|>analysis<|message|>The user wants a reply.<|end|><|start|>assistant"
                                   "<|channel|>final<|message|>Hello from tt-lab's fake engine.<|return|>")),
          call_(tokenizer.encode("<|channel|>analysis<|message|>Check the weather.<|end|><|start|>assistant<|channel|>"
                                 "commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\": \"Paris "
                                 "\\\"Rive Gauche\\\"\"}<|call|>")) {}

    size_t context() const override {
        return context_;
    }
    size_t vocabulary() const override {
        return vocabulary_;
    }
    size_t prefill_tokens_per_call() const override {
        return 64;
    }
    size_t resume_point(size_t common, size_t held) const override {
        return common;
    }
    const float *prefill(const int32_t *tokens, size_t count, size_t position, bool logits) override {
        check(count, position);
        prompt_.resize(position);
        prompt_.insert(prompt_.end(), tokens, tokens + count);
        next_ = 0;
        if (logits) {
            // A prompt that offers get_weather and holds fewer than two tool calls gets a call to it, any other the
            // answer.
            std::string text;
            char piece[1024];
            for (const int32_t token : prompt_) {
                text.append(piece, tokenizer_.decode_to(token, piece, sizeof(piece)));
            }
            const size_t first_call = text.find("<|call|>");
            const bool two =
                first_call != std::string::npos && text.find("<|call|>", first_call + 1) != std::string::npos;
            reply_ = text.find("type get_weather =") != std::string::npos && !two ? &call_ : &answer_;
        }
        return logits ? logits_for_next() : nullptr;
    }
    const float *decode(int32_t token, size_t position) override {
        check(1, position);
        ++next_;
        return logits_for_next();
    }

  private:
    void check(size_t count, size_t position) const {
        if (count == 0 || position + count > context_) {
            throw std::runtime_error("fake engine: positions past the context");
        }
    }
    const float *logits_for_next() {
        std::fill(logits_.begin(), logits_.end(), -1000.0f);
        logits_[size_t((*reply_)[std::min(next_, reply_->size() - 1)])] = 0.0f;
        return logits_.data();
    }

    const Tokenizer &tokenizer_;
    size_t context_;
    size_t vocabulary_;
    std::vector<float> logits_;
    std::vector<int32_t> answer_;
    std::vector<int32_t> call_;
    const std::vector<int32_t> *reply_ = &answer_;
    std::vector<int32_t> prompt_; // The prompt so far, for choosing the reply.
    size_t next_ = 0;
};

struct Connection {
    uint64_t id = 0;
    int fd = -1;
    int out_fd = -1;   // Where responses go: fd, except for --stdio (stdout).
    bool busy = false; // Its generation request is running or queued; later requests wait behind it.
    std::string in;  // Received bytes not yet answered.
    std::string out; // Bytes waiting for the socket.
    bool close_after_write = false;
    bool input_ended = false; // The client shut down its side; what it sent is still answered.
    bool closed = false;
};

struct Request {
    std::string method;
    std::string target;
    std::string body;
    bool close = false;
    bool authorized = false;
};

const char *status_text(int status) {
    switch (status) {
        case 200:
            return "OK";
        case 400:
            return "Bad Request";
        case 401:
            return "Unauthorized";
        case 404:
            return "Not Found";
        case 405:
            return "Method Not Allowed";
        case 429:
            return "Too Many Requests";
        case 413:
            return "Content Too Large";
        case 431:
            return "Request Header Fields Too Large";
        case 501:
            return "Not Implemented";
        default:
            return "Internal Server Error";
    }
}

void respond(Connection &connection, int status, const std::string &body, bool close) {
    char head[256];
    std::snprintf(head, sizeof(head),
                  "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n%s\r\n", status,
                  status_text(status), body.size(), close ? "Connection: close\r\n" : "");
    connection.out += head;
    connection.out += body;
    connection.close_after_write = connection.close_after_write || close;
}

// An OpenAI-style error body.
std::string error_body(std::string_view message, std::string_view type) {
    std::string body = "{\"error\":{\"message\":";
    append_json_string(body, message);
    body += ",\"type\":";
    append_json_string(body, type);
    body += "}}";
    return body;
}

bool equal_ignoring_case(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const char x = a[i] >= 'A' && a[i] <= 'Z' ? char(a[i] + 32) : a[i];
        const char y = b[i] >= 'A' && b[i] <= 'Z' ? char(b[i] + 32) : b[i];
        if (x != y) {
            return false;
        }
    }
    return true;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) {
        s.remove_suffix(1);
    }
    return s;
}

// Equal in time whatever the bytes, for the API key.
bool same_secret(std::string_view a, std::string_view b) {
    unsigned char difference = a.size() == b.size() ? 0 : 1;
    for (size_t i = 0; i < a.size(); ++i) {
        difference |= (unsigned char)(a[i] ^ b[i % (b.empty() ? 1 : b.size())]);
    }
    return difference == 0 && !b.empty();
}

enum class Parse {
    incomplete,
    ready,
    failed, // An error response is queued and the connection will close.
};

// The first whole request in connection.in, removed from it.
Parse parse_request(Connection &connection, const ServeOptions &options, Request &request) {
    const size_t header_end = connection.in.find("\r\n\r\n");
    if (header_end == std::string::npos) {
        if (connection.in.size() > max_header_bytes) {
            respond(connection, 431, error_body("request header too large", "invalid_request_error"), true);
            return Parse::failed;
        }
        return Parse::incomplete;
    }
    if (header_end > max_header_bytes) {
        respond(connection, 431, error_body("request header too large", "invalid_request_error"), true);
        return Parse::failed;
    }
    const std::string_view header(connection.in.data(), header_end);
    const size_t line_end = header.find("\r\n");
    const std::string_view line = header.substr(0, line_end);
    const size_t space1 = line.find(' ');
    const size_t space2 = space1 == std::string_view::npos ? space1 : line.find(' ', space1 + 1);
    if (space2 == std::string_view::npos ||
        (line.substr(space2 + 1) != "HTTP/1.1" && line.substr(space2 + 1) != "HTTP/1.0")) {
        respond(connection, 400, error_body("malformed request line", "invalid_request_error"), true);
        return Parse::failed;
    }
    request = Request();
    request.method = std::string(line.substr(0, space1));
    request.target = std::string(line.substr(space1 + 1, space2 - space1 - 1));
    request.close = line.substr(space2 + 1) == "HTTP/1.0";
    request.authorized = options.api_key.empty();
    size_t content_length = 0;
    bool expect_continue = false;
    for (size_t at = line_end; at < header.size();) {
        const size_t next = std::min(header.find("\r\n", at + 2), header.size());
        const std::string_view field = header.substr(at + 2, next - at - 2);
        at = next;
        const size_t colon = field.find(':');
        if (colon == std::string_view::npos) {
            respond(connection, 400, error_body("malformed header", "invalid_request_error"), true);
            return Parse::failed;
        }
        const std::string_view name = field.substr(0, colon);
        const std::string_view value = trim(field.substr(colon + 1));
        if (equal_ignoring_case(name, "content-length")) {
            if (value.empty() || value.size() > 9 || value.find_first_not_of("0123456789") != std::string_view::npos) {
                respond(connection, 400, error_body("bad Content-Length", "invalid_request_error"), true);
                return Parse::failed;
            }
            content_length = std::stoul(std::string(value));
        } else if (equal_ignoring_case(name, "transfer-encoding")) {
            respond(connection, 501, error_body("chunked request bodies are not supported", "invalid_request_error"),
                    true);
            return Parse::failed;
        } else if (equal_ignoring_case(name, "connection")) {
            request.close = equal_ignoring_case(value, "close");
        } else if (equal_ignoring_case(name, "expect")) {
            expect_continue = equal_ignoring_case(value, "100-continue");
        } else if (equal_ignoring_case(name, "authorization") && !options.api_key.empty()) {
            request.authorized = value.size() > 7 && equal_ignoring_case(value.substr(0, 7), "bearer ") &&
                                 same_secret(trim(value.substr(7)), options.api_key);
        } else if (equal_ignoring_case(name, "x-api-key") && !options.api_key.empty()) {
            request.authorized = same_secret(value, options.api_key);
        }
    }
    if (content_length > max_body_bytes) {
        respond(connection, 413, error_body("request body too large", "invalid_request_error"), true);
        return Parse::failed;
    }
    const size_t body_begin = header_end + 4;
    if (connection.in.size() < body_begin + content_length) {
        if (expect_continue && connection.in.size() == body_begin) {
            connection.out += "HTTP/1.1 100 Continue\r\n\r\n";
        }
        return Parse::incomplete;
    }
    request.body = connection.in.substr(body_begin, content_length);
    connection.in.erase(0, body_begin + content_length);
    return Parse::ready;
}

// A reply that ended in a tool call, while the held context holds it: the model's own tokens for the reply, and
// what a client sends back for it.
struct HeldCall {
    size_t messages = 0;         // The conversation it answered had this many messages.
    std::vector<int32_t> tokens; // As generated, through <|call|>.
    std::string reasoning;
    std::string content;
    std::string name;
    std::string arguments;
};

// A request's generation, run one decode step per pass of the loop.
struct Job {
    uint64_t connection = 0;
    bool anthropic = false; // Anthropic Messages, else OpenAI Chat Completions.
    std::string id;
    std::string model = "gpt-oss"; // The request's, if it names one.
    bool stream = false;
    bool include_usage = false;
    std::vector<int32_t> prompt;
    size_t messages = 0;              // In the conversation (as the renderer counts them).
    std::vector<HeldCall> held_calls; // The held calls whose tokens the prompt holds.
    size_t max_tokens = 0;
    SamplingParams sampling;
    bool tools = false;  // The request offers tools, so a tool call is returned as one.
    std::string call_id; // The ID a tool call of this reply gets.
    // Running state.
    bool started = false;
    size_t resumed_at = 0; // Prompt positions taken from the held context (OpenAI's cached_tokens).
    size_t prefilled = 0;
    const float *logits = nullptr;
    size_t generated = 0;
    HarmonyStream harmony;
    std::string content;
    std::string reasoning;
    std::string call_name; // A tool call's function, once the model has named one.
    std::string call_arguments;
    std::string finish_reason; // OpenAI's: "stop", "length" or "tool_calls".
    int open_block = -1;       // Messages streams: the content block open (0 thinking, 1 text, 2 tool_use), or -1.
    int blocks = 0;            // Messages streams: content blocks started.
    std::chrono::steady_clock::time_point begin;
};

// Every refused request is a 400.
[[noreturn]] void bad_request(const std::string &message) {
    throw std::runtime_error(message);
}

double number_field(const JsonValue &value, const char *name) {
    if (value.kind != JsonValue::Kind::number) {
        bad_request(std::string(name) + " must be a number");
    }
    return value.number;
}

size_t count_field(const JsonValue &value, const char *name) {
    const double number = number_field(value, name);
    if (!(number >= 0 && number <= 1e9) || number != double(size_t(number))) {
        bad_request(std::string(name) + " must be a non-negative integer");
    }
    return size_t(number);
}

std::string utc_date() {
    const std::time_t now = std::time(nullptr);
    std::tm parts;
    gmtime_r(&now, &parts);
    char text[16];
    std::strftime(text, sizeof(text), "%Y-%m-%d", &parts);
    return text;
}

// An OpenAI Chat Completions request as a Harmony conversation and generation settings. Fields that would change the
// answer and that serve doesn't implement are refused by name rather than ignored.
void parse_chat_request(const JsonValue &body, HarmonyConversation &conversation, Job &job, uint64_t default_seed) {
    conversation = harmony_from_chat_request(body);
    job.tools = !conversation.tools.empty();
    conversation.date = utc_date();
    job.sampling.seed = default_seed;
    for (const auto &[key, value] : body.members) {
        if (key == "messages" || key == "user" || key == "metadata" || key == "store" || key == "service_tier" ||
            key == "parallel_tool_calls" || key == "tools" || key == "tool_choice" || key == "reasoning_effort" ||
            key == "reasoning") {
            continue;
        }
        if (key == "model") {
            job.model = value.string();
        } else if (key == "stream") {
            job.stream = value.kind == JsonValue::Kind::boolean && value.boolean;
        } else if (key == "stream_options") {
            const JsonValue *usage = value.find("include_usage");
            job.include_usage = usage && usage->kind == JsonValue::Kind::boolean && usage->boolean;
        } else if (key == "temperature") {
            job.sampling.temperature = number_field(value, "temperature");
        } else if (key == "top_p") {
            job.sampling.top_p = number_field(value, "top_p");
        } else if (key == "top_k") {
            job.sampling.top_k = count_field(value, "top_k");
        } else if (key == "seed") {
            job.sampling.seed = uint64_t(count_field(value, "seed"));
        } else if (key == "max_tokens" || key == "max_completion_tokens") {
            job.max_tokens = count_field(value, key.c_str());
        } else if (key == "n") {
            if (count_field(value, "n") != 1) {
                bad_request("n must be 1");
            }
        } else if (key == "frequency_penalty" || key == "presence_penalty") {
            if (number_field(value, key.c_str()) != 0.0) {
                bad_request(key + " is not supported");
            }
        } else if (key == "functions" || key == "function_call") {
            bad_request(key + " is not supported; use tools");
        } else if (key == "stop") {
            if (value.kind != JsonValue::Kind::null && !(value.kind == JsonValue::Kind::array && value.items.empty())) {
                bad_request("stop is not supported");
            }
        } else if (key == "logprobs") {
            if (value.kind == JsonValue::Kind::boolean && value.boolean) {
                bad_request("logprobs is not supported");
            }
        } else if (key == "response_format") {
            const JsonValue *type = value.find("type");
            if (!type || type->kind != JsonValue::Kind::string || type->text != "text") {
                bad_request("only the text response_format is supported");
            }
        } else {
            bad_request("unsupported field: " + key);
        }
    }
}

std::string completion_chunk(const Job &job, const std::string &delta, const char *finish_reason) {
    std::string chunk = "data: {\"id\":\"" + job.id +
                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(std::time(nullptr)) +
                        ",\"model\":";
    append_json_string(chunk, job.model);
    chunk += ",\"choices\":[{\"index\":0,\"delta\":" + delta + ",\"finish_reason\":";
    if (finish_reason) {
        append_json_string(chunk, finish_reason);
    } else {
        chunk += "null";
    }
    chunk += "}]}\n\n";
    return chunk;
}

std::string usage_json(const Job &job) {
    return "{\"prompt_tokens\":" + std::to_string(job.prompt.size()) +
           ",\"completion_tokens\":" + std::to_string(job.generated) +
           ",\"total_tokens\":" + std::to_string(job.prompt.size() + job.generated) +
           ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(job.resumed_at) + "}}";
}

// An Anthropic-style error body.
std::string anthropic_error_body(std::string_view message, std::string_view type) {
    std::string body = "{\"type\":\"error\",\"error\":{\"type\":";
    append_json_string(body, type);
    body += ",\"message\":";
    append_json_string(body, message);
    body += "}}";
    return body;
}

// An Anthropic Messages request as a Harmony conversation and generation settings, refusing by name what would change
// the answer and isn't implemented.
void parse_messages_request(const JsonValue &body, HarmonyConversation &conversation, Job &job, uint64_t default_seed) {
    conversation = harmony_from_messages_request(body);
    job.tools = !conversation.tools.empty();
    conversation.date = utc_date();
    job.sampling.seed = default_seed;
    bool max_tokens_given = false;
    for (const auto &[key, value] : body.members) {
        if (key == "messages" || key == "metadata" || key == "service_tier" || key == "thinking" || key == "system" ||
            key == "tools" || key == "tool_choice") {
            continue;
        }
        if (key == "model") {
            job.model = value.string();
        } else if (key == "max_tokens") {
            job.max_tokens = count_field(value, "max_tokens");
            max_tokens_given = job.max_tokens > 0;
        } else if (key == "stream") {
            job.stream = value.kind == JsonValue::Kind::boolean && value.boolean;
        } else if (key == "temperature") {
            job.sampling.temperature = number_field(value, "temperature");
        } else if (key == "top_p") {
            job.sampling.top_p = number_field(value, "top_p");
        } else if (key == "top_k") {
            job.sampling.top_k = count_field(value, "top_k");
        } else if (key == "stop_sequences") {
            if (value.kind != JsonValue::Kind::null && !(value.kind == JsonValue::Kind::array && value.items.empty())) {
                bad_request("stop_sequences is not supported");
            }
        } else {
            bad_request("unsupported field: " + key);
        }
    }
    if (!max_tokens_given) {
        bad_request("max_tokens is required");
    }
}

std::string anthropic_event(const char *name, const std::string &data) {
    return std::string("event: ") + name + "\ndata: " + data + "\n\n";
}

std::string anthropic_usage(const Job &job) {
    return "{\"input_tokens\":" + std::to_string(job.prompt.size() - job.resumed_at) +
           ",\"cache_read_input_tokens\":" + std::to_string(job.resumed_at) +
           ",\"cache_creation_input_tokens\":0,\"output_tokens\":" + std::to_string(job.generated) + "}";
}

class Server {
  public:
    Server(const ServeOptions &options, const Tokenizer &tokenizer, ServeEngine &engine)
        : options_(options), tokenizer_(tokenizer), engine_(engine), sampler_(engine.vocabulary()),
          seed_(uint64_t(std::time(nullptr))) {}

    int run() {
        if (options_.stdio) {
            // One connection, requests on stdin and responses on stdout (written blocking), until stdin ends and
            // everything is answered, or a response closes the connection (a stream).
            ::fcntl(0, F_SETFL, ::fcntl(0, F_GETFL) | O_NONBLOCK);
            Connection connection;
            connection.id = ++next_connection_id_;
            connection.fd = 0;
            connection.out_fd = 1;
            connections_.push_back(std::move(connection));
            std::fprintf(stderr, "serve: on stdin and stdout\n");
        } else if (!listen_socket()) {
            return 1;
        }
        while (!stop_requested && !(options_.stdio && connections_.empty() && jobs_.empty())) {
            poll_once();
        }
        std::fprintf(stderr, "serve: stopping\n");
        for (Connection &connection : connections_) {
            close_connection(connection);
        }
        if (listen_fd_ >= 0) {
            ::close(listen_fd_);
        }
        return 0;
    }

  private:
    bool listen_socket() {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        const int one = 1;
        sockaddr_in address = {};
        address.sin_family = AF_INET;
        address.sin_port = htons(options_.port);
        if (listen_fd_ < 0 || ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) != 0 ||
            ::inet_pton(AF_INET, options_.host.c_str(), &address.sin_addr) != 1 ||
            ::bind(listen_fd_, (const sockaddr *)&address, sizeof(address)) != 0 || ::listen(listen_fd_, 16) != 0) {
            std::fprintf(stderr, "serve: cannot listen on %s:%u: %s\n", options_.host.c_str(), unsigned(options_.port),
                         std::strerror(errno));
            return false;
        }
        socklen_t length = sizeof(address);
        ::getsockname(listen_fd_, (sockaddr *)&address, &length);
        std::printf("serve: listening on %s:%u\n", options_.host.c_str(), unsigned(ntohs(address.sin_port)));
        std::fflush(stdout);
        return true;
    }

    void poll_once() {
        std::vector<pollfd> fds;
        fds.push_back({listen_fd_, POLLIN, 0});
        for (const Connection &connection : connections_) {
            const bool wait_to_write = !connection.out.empty() && connection.out_fd < 0;
            fds.push_back(
                {connection.fd, short((connection.input_ended ? 0 : POLLIN) | (wait_to_write ? POLLOUT : 0)), 0});
        }
        if (::poll(fds.data(), fds.size(), jobs_.empty() ? 1000 : 0) < 0) {
            if (errno != EINTR) {
                std::fprintf(stderr, "serve: poll: %s\n", std::strerror(errno));
                stop_requested = 1;
            }
            return;
        }
        for (size_t i = 0; i < connections_.size(); ++i) {
            Connection &connection = connections_[i];
            const short events = fds[i + 1].revents;
            if (events & (POLLIN | POLLHUP | POLLERR)) {
                receive(connection);
            }
            answer_requests(connection);
            send_pending(connection);
        }
        if (fds[0].revents & POLLIN) {
            accept_connections();
        }
        step_job();
        std::erase_if(connections_, [](Connection &connection) {
            if (connection.closed) {
                close_connection(connection);
            }
            return connection.closed;
        });
    }

    static void close_connection(Connection &connection) {
        ::close(connection.fd);
        if (connection.out_fd >= 0) {
            ::close(connection.out_fd);
        }
    }

    void accept_connections() {
        while (true) {
            const int fd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
            if (fd < 0) {
                return;
            }
            if (connections_.size() >= max_connections) {
                ::close(fd);
                continue;
            }
            Connection connection;
            connection.id = ++next_connection_id_;
            connection.fd = fd;
            connections_.push_back(std::move(connection));
        }
    }

    void receive(Connection &connection) {
        char buffer[65536];
        while (true) {
            const ssize_t count = ::read(connection.fd, buffer, sizeof(buffer));
            if (count > 0) {
                connection.in.append(buffer, size_t(count));
                if (connection.in.size() > max_header_bytes + max_body_bytes + 4) {
                    connection.closed = true; // Past any request we would take; it can't be answered.
                    return;
                }
                continue;
            }
            if (count == 0) {
                connection.input_ended = true;
            } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                connection.closed = true;
            }
            return;
        }
    }

    void send_pending(Connection &connection) {
        while (!connection.out.empty() && !connection.closed) {
            const int fd = connection.out_fd >= 0 ? connection.out_fd : connection.fd;
            const ssize_t count = ::write(fd, connection.out.data(), connection.out.size()); // SIGPIPE is ignored.
            if (count > 0) {
                connection.out.erase(0, size_t(count));
            } else if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                return;
            } else {
                connection.closed = true;
            }
        }
        if (connection.out.empty() && connection.close_after_write && !connection.busy) {
            connection.closed = true;
        }
    }

    void answer_requests(Connection &connection) {
        Request request;
        while (!connection.closed && !connection.close_after_write && !connection.busy) {
            const Parse parse = parse_request(connection, options_, request);
            if (parse != Parse::ready) {
                break;
            }
            route(connection, request);
        }
        if (connection.input_ended && !connection.busy) {
            connection.close_after_write = true; // Nothing more will complete a partial request.
        }
    }

    void route(Connection &connection, const Request &request) {
        const std::string_view path = std::string_view(request.target).substr(0, request.target.find('?'));
        if (path == "/health") {
            respond(connection, 200, "{\"status\":\"ok\"}", request.close);
            return;
        }
        if (!request.authorized) {
            respond(connection, 401, error_body("missing or wrong API key", "authentication_error"), request.close);
            return;
        }
        if (path == "/v1/models") {
            if (request.method != "GET") {
                respond(connection, 405, error_body("use GET", "invalid_request_error"), request.close);
                return;
            }
            std::string body = "{\"object\":\"list\",\"data\":[{\"id\":";
            append_json_string(body, "gpt-oss");
            body += ",\"object\":\"model\",\"created\":0,\"owned_by\":\"tt-lab\",\"context_length\":" +
                    std::to_string(engine_.context()) + "}]}";
            respond(connection, 200, body, request.close);
            return;
        }
        if (path == "/v1/chat/completions" || path == "/v1/messages") {
            if (request.method != "POST") {
                respond(connection, 405, error_body("use POST", "invalid_request_error"), request.close);
                return;
            }
            start_job(connection, request, path == "/v1/messages");
            return;
        }
        if (path == "/v1/messages/count_tokens") {
            try {
                HarmonyConversation conversation;
                Job job;
                JsonValue body = parse_json(request.body, "request");
                if (!body.find("max_tokens")) { // count_tokens requests have none.
                    JsonValue one;
                    one.kind = JsonValue::Kind::number;
                    one.number = 1;
                    body.members.emplace_back("max_tokens", one);
                }
                parse_messages_request(body, conversation, job, 0);
                respond(connection, 200,
                        "{\"input_tokens\":" + std::to_string(harmony_render_tokens(tokenizer_, conversation).size()) +
                            "}",
                        request.close);
            } catch (const std::exception &error) {
                respond(connection, 400, anthropic_error_body(error.what(), "invalid_request_error"), request.close);
            }
            return;
        }
        respond(connection, 404, error_body("no such route", "invalid_request_error"), request.close);
    }

    void start_job(Connection &connection, const Request &request, bool anthropic) {
        Job job;
        job.anthropic = anthropic;
        const auto error_json = anthropic ? anthropic_error_body : error_body;
        try {
            const JsonValue body = parse_json(request.body, "request");
            HarmonyConversation conversation;
            if (anthropic) {
                parse_messages_request(body, conversation, job, seed_ + next_job_id_);
            } else {
                parse_chat_request(body, conversation, job, seed_ + next_job_id_);
            }
            std::vector<size_t> starts;
            job.prompt = harmony_render_tokens(tokenizer_, conversation, &starts);
            job.messages = conversation.messages.size();
            use_held_calls(conversation, starts, job.prompt, job.held_calls);
            if (job.prompt.size() >= engine_.context()) {
                bad_request("the prompt's " + std::to_string(job.prompt.size()) +
                            " tokens leave no room in the context of " + std::to_string(engine_.context()));
            }
            const size_t room = engine_.context() - job.prompt.size();
            if (job.max_tokens == 0) {
                job.max_tokens = room;
            } else if (job.max_tokens > room) {
                bad_request("the prompt's " + std::to_string(job.prompt.size()) + " tokens and " +
                            std::to_string(job.max_tokens) + " to generate exceed the context of " +
                            std::to_string(engine_.context()));
            }
            // Refused here, not at the first draw.
            const float probe[8] = {};
            Sampler(8).sample(probe, job.sampling, 0);
        } catch (const std::exception &error) {
            respond(connection, 400, error_json(error.what(), "invalid_request_error"), request.close);
            return;
        }
        if (jobs_.size() >= max_queued_jobs) {
            respond(connection, 429, error_json("the server is busy", "rate_limit_error"), request.close);
            return;
        }
        job.connection = connection.id;
        job.id = (anthropic ? "msg_" : "chatcmpl-") + std::to_string(++next_job_id_);
        // Unique across restarts too, as clients keep them in their history.
        job.call_id = (anthropic ? "toolu_" : "call_") + std::to_string(seed_) + "_" + std::to_string(next_job_id_);
        connection.busy = true;
        connection.close_after_write = connection.close_after_write || request.close || job.stream;
        jobs_.push_back(std::move(job));
    }

    static bool same_json(const std::string &a, const std::string &b) {
        try {
            std::string x;
            std::string y;
            append_json(x, parse_json(a, "a"));
            append_json(y, parse_json(b, "b"));
            return x == y;
        } catch (const std::exception &) {
            return false;
        }
    }

    // Where a held call's reply sits in a conversation, as the client sends it back: its messages are the assistant
    // messages from held.messages to the returned end, or 0 if they don't match the reply.
    static size_t held_call_end(const HeldCall &held, const std::vector<HarmonyMessage> &messages) {
        size_t end = held.messages;
        while (end < messages.size() && messages[end].role == HarmonyMessage::Role::assistant) {
            ++end;
        }
        std::string reasoning;
        std::string content;
        const HarmonyMessage *call = nullptr;
        for (size_t i = held.messages; i < end; ++i) {
            const HarmonyMessage &message = messages[i];
            if (call) {
                return 0; // Only the call ends a reply.
            }
            if (!message.tool.empty()) {
                call = &message;
            } else {
                (message.channel == "analysis" ? reasoning : content) += message.content;
            }
        }
        const bool same = call && end < messages.size() && call->tool == "functions." + held.name &&
                          content == held.content && (reasoning.empty() || reasoning == held.reasoning) &&
                          (call->content == held.arguments || same_json(call->content, held.arguments));
        return same ? end : 0;
    }

    // A conversation that goes on after tool calls holds each reply as the client sends it back, which differs from
    // the model's tokens for it (openai-harmony names the recipient in the role, the model after the channel; the
    // arguments' spacing; reasoning left out). Each held call's own tokens take its reply's place, so the model sees
    // what it wrote and the held context continues through every round. starts are the rendered messages' first
    // tokens (harmony_render_tokens); used gets the held calls that matched, in order.
    void use_held_calls(const HarmonyConversation &conversation, const std::vector<size_t> &starts,
                        std::vector<int32_t> &prompt, std::vector<HeldCall> &used) const {
        const std::vector<HarmonyMessage> &messages = conversation.messages;
        for (size_t i = messages.size(); i-- > 0;) {
            if (messages[i].role == HarmonyMessage::Role::assistant) {
                if (messages[i].channel == "final") {
                    return; // The rendering dropped earlier analysis: the held replies don't fit there.
                }
                break;
            }
        }
        std::vector<size_t> ends;
        for (const HeldCall &held : held_calls_) {
            const size_t end = held_call_end(held, messages);
            if (end == 0) {
                break;
            }
            used.push_back(held);
            ends.push_back(end);
        }
        const std::vector<int32_t> start_assistant(prompt.begin() + ptrdiff_t(starts.back()), prompt.end());
        for (size_t k = used.size(); k-- > 0;) { // The last first, so the earlier ones' offsets still hold.
            std::vector<int32_t> spliced = start_assistant;
            spliced.insert(spliced.end(), used[k].tokens.begin(), used[k].tokens.end());
            prompt.erase(prompt.begin() + ptrdiff_t(starts[used[k].messages]),
                         prompt.begin() + ptrdiff_t(starts[ends[k]]));
            prompt.insert(prompt.begin() + ptrdiff_t(starts[used[k].messages]), spliced.begin(), spliced.end());
        }
    }

    Connection *find_connection(uint64_t id) {
        for (Connection &connection : connections_) {
            if (connection.id == id && !connection.closed) {
                return &connection;
            }
        }
        return nullptr;
    }

    // One decode step of the job at the front of the queue (its prefill on its first step).
    void step_job() {
        if (jobs_.empty()) {
            return;
        }
        Job &job = jobs_.front();
        Connection *connection = find_connection(job.connection);
        if (!connection) {
            std::fprintf(stderr, "serve: %s: client went away after %zu tokens\n", job.id.c_str(), job.generated);
            jobs_.pop_front();
            return;
        }
        std::vector<HarmonyStream::Delta> deltas;
        try {
            if (!job.started) {
                job.started = true;
                held_calls_ = std::move(job.held_calls); // What the held context will hold.
                job.begin = std::chrono::steady_clock::now();
                // Continue the held context where the prompt still matches it; at least the last prompt token is
                // prefilled again, for its logits.
                size_t common = 0;
                while (common < held_.size() && common + 1 < job.prompt.size() && held_[common] == job.prompt[common]) {
                    ++common;
                }
                job.resumed_at = engine_.resume_point(common, held_.size());
                job.prefilled = job.resumed_at;
                held_.resize(job.resumed_at);
                if (job.stream) {
                    connection->out += "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: "
                                       "no-cache\r\nConnection: close\r\n\r\n";
                    if (job.anthropic) {
                        std::string start = "{\"type\":\"message_start\",\"message\":{\"id\":\"" + job.id +
                                            "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":";
                        append_json_string(start, job.model);
                        start += ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":" +
                                 anthropic_usage(job) + "}}";
                        connection->out += anthropic_event("message_start", start);
                    } else {
                        connection->out += completion_chunk(job, "{\"role\":\"assistant\",\"content\":\"\"}", nullptr);
                    }
                }
            }
            if (job.prefilled < job.prompt.size()) {
                // One prefill call a pass, so other connections are served and a stream gets a keepalive between.
                const size_t count = std::min(engine_.prefill_tokens_per_call(), job.prompt.size() - job.prefilled);
                const bool last = job.prefilled + count == job.prompt.size();
                held_.resize(job.prefilled); // Until the call returns, what it overwrites is unknown.
                job.logits = engine_.prefill(job.prompt.data() + job.prefilled, count, job.prefilled, last);
                held_.insert(held_.end(), job.prompt.begin() + ptrdiff_t(job.prefilled),
                             job.prompt.begin() + ptrdiff_t(job.prefilled + count));
                job.prefilled += count;
                if (!last) {
                    if (job.stream) {
                        connection->out +=
                            job.anthropic ? anthropic_event("ping", "{\"type\":\"ping\"}") : ": prefill\n\n";
                    }
                    return;
                }
            }
            const int32_t token = sampler_.sample(job.logits, job.sampling, job.generated);
            ++job.generated;
            std::array<char, 1024> text;
            const size_t length = tokenizer_.decode_to(token, text.data(), text.size());
            const std::string_view piece(text.data(), length);
            const HarmonyStream::State state = tokenizer_.is_special(token) ? job.harmony.push_special(piece, deltas)
                                                                            : job.harmony.push_text(piece, deltas);
            if (state != HarmonyStream::State::open) {
                if (state == HarmonyStream::State::invalid) {
                    std::fprintf(stderr, "serve: %s: generation left Harmony at token %d; stopped there\n",
                                 job.id.c_str(), int(token));
                }
                // A tool call ends the reply with its call; to a request without tools it's just the end.
                job.finish_reason =
                    state == HarmonyStream::State::call && !job.call_name.empty() ? "tool_calls" : "stop";

            } else if (job.generated == job.max_tokens) {
                job.harmony.finish(deltas);
                job.finish_reason = "length";
            } else {
                const size_t position = job.prompt.size() + job.generated - 1;
                held_.resize(position);
                job.logits = engine_.decode(token, position);
                held_.push_back(token);
            }
        } catch (const std::exception &error) {
            std::fprintf(stderr, "serve: %s: %s\n", job.id.c_str(), error.what());
            held_.clear(); // The device's context is in an unknown state.
            held_calls_.clear();
            if (job.stream && job.anthropic) {
                connection->out += anthropic_event("error", anthropic_error_body(error.what(), "api_error"));
            } else if (job.stream) {
                connection->out += "data: " + error_body(error.what(), "server_error") + "\n\n";
            } else {
                respond(*connection, 500,
                        job.anthropic ? anthropic_error_body(error.what(), "api_error")
                                      : error_body(error.what(), "server_error"),
                        true);
            }
            connection->close_after_write = true;
            connection->busy = false;
            jobs_.pop_front();
            return;
        }
        for (const HarmonyStream::Delta &delta : deltas) {
            if (delta.kind == HarmonyStream::Delta::Kind::tool_call && job.tools) {
                const std::string_view prefix = "functions.";
                job.call_name = delta.text.substr(delta.text.starts_with(prefix) ? prefix.size() : 0);
                if (job.stream && job.anthropic) {
                    anthropic_delta(*connection, job, 2, "");
                } else if (job.stream) {
                    std::string field = "{\"tool_calls\":[{\"index\":0,\"id\":\"" + job.call_id +
                                        "\",\"type\":\"function\",\"function\":{\"name\":";
                    append_json_string(field, job.call_name);
                    connection->out += completion_chunk(job, field + ",\"arguments\":\"\"}}]}", nullptr);
                }
            } else if (delta.kind == HarmonyStream::Delta::Kind::tool_arguments && !job.call_name.empty()) {
                job.call_arguments += delta.text;
                if (job.stream && job.anthropic) {
                    anthropic_delta(*connection, job, 2, delta.text);
                } else if (job.stream) {
                    std::string field = "{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":";
                    append_json_string(field, delta.text);
                    connection->out += completion_chunk(job, field + "}}]}", nullptr);
                }
            } else if (delta.kind == HarmonyStream::Delta::Kind::reasoning ||
                       delta.kind == HarmonyStream::Delta::Kind::text) {
                const bool reasoning = delta.kind == HarmonyStream::Delta::Kind::reasoning;
                (reasoning ? job.reasoning : job.content) += delta.text;
                if (job.stream && job.anthropic) {
                    anthropic_delta(*connection, job, reasoning ? 0 : 1, delta.text);
                } else if (job.stream) {
                    std::string field = reasoning ? "{\"reasoning_content\":" : "{\"content\":";
                    append_json_string(field, delta.text);
                    connection->out += completion_chunk(job, field + "}", nullptr);
                }
            }
        }
        if (!job.finish_reason.empty()) {
            finish(*connection, job);
            jobs_.pop_front();
        }
    }

    // Text for a Messages stream's content block of `kind` (0 thinking, 1 text, 2 a tool_use's input JSON), opening it
    // (and closing the one before) as needed.
    void anthropic_delta(Connection &connection, Job &job, int kind, const std::string &text) {
        if (job.open_block != kind) {
            close_anthropic_block(connection, job);
            std::string block = kind == 0   ? "{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}"
                                : kind == 1 ? "{\"type\":\"text\",\"text\":\"\"}"
                                            : "{\"type\":\"tool_use\",\"id\":\"" + job.call_id + "\",\"name\":";
            if (kind == 2) {
                append_json_string(block, job.call_name);
                block += ",\"input\":{}}";
            }
            connection.out += anthropic_event(
                "content_block_start", "{\"type\":\"content_block_start\",\"index\":" + std::to_string(job.blocks) +
                                           ",\"content_block\":" + block + "}");
            job.open_block = kind;
            ++job.blocks;
        }
        if (text.empty() && kind == 2) {
            return;
        }
        std::string delta = "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(job.blocks - 1) +
                            ",\"delta\":{\"type\":" +
                            (kind == 0   ? "\"thinking_delta\",\"thinking\":"
                             : kind == 1 ? "\"text_delta\",\"text\":"
                                         : "\"input_json_delta\",\"partial_json\":");
        append_json_string(delta, text);
        connection.out += anthropic_event("content_block_delta", delta + "}}");
    }

    void close_anthropic_block(Connection &connection, Job &job) {
        if (job.open_block < 0) {
            return;
        }
        const std::string index = std::to_string(job.blocks - 1);
        if (job.open_block == 0) {
            // Clients send thinking back with its signature; serve doesn't check it.
            connection.out += anthropic_event(
                "content_block_delta", "{\"type\":\"content_block_delta\",\"index\":" + index +
                                           ",\"delta\":{\"type\":\"signature_delta\",\"signature\":\"tt-lab\"}}");
        }
        connection.out +=
            anthropic_event("content_block_stop", "{\"type\":\"content_block_stop\",\"index\":" + index + "}");
        job.open_block = -1;
    }

    void finish_anthropic(Connection &connection, Job &job) {
        const char *stop_reason = job.finish_reason == "length"       ? "max_tokens"
                                  : job.finish_reason == "tool_calls" ? "tool_use"
                                                                      : "end_turn";
        if (job.stream) {
            if (job.blocks == 0) {
                anthropic_delta(connection, job, 1, ""); // A reply has at least one content block.
            }
            close_anthropic_block(connection, job);
            connection.out +=
                anthropic_event("message_delta",
                                std::string("{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"") + stop_reason +
                                    "\",\"stop_sequence\":null},\"usage\":" + anthropic_usage(job) + "}");
            connection.out += anthropic_event("message_stop", "{\"type\":\"message_stop\"}");
            return;
        }
        std::string body = "{\"id\":\"" + job.id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":";
        append_json_string(body, job.model);
        body += ",\"content\":[";
        if (!job.reasoning.empty()) {
            body += "{\"type\":\"thinking\",\"thinking\":";
            append_json_string(body, job.reasoning);
            body += ",\"signature\":\"tt-lab\"},";
        }
        if (!job.content.empty() || job.finish_reason != "tool_calls") {
            body += "{\"type\":\"text\",\"text\":";
            append_json_string(body, job.content);
            body += "},";
        }
        if (job.finish_reason == "tool_calls") {
            JsonValue input;
            try {
                input = parse_json(job.call_arguments, "the tool call's arguments");
            } catch (const std::exception &error) {
                respond(connection, 500, anthropic_error_body(error.what(), "api_error"), connection.close_after_write);
                return;
            }
            body += "{\"type\":\"tool_use\",\"id\":\"" + job.call_id + "\",\"name\":";
            append_json_string(body, job.call_name);
            body += ",\"input\":";
            append_json(body, input);
            body += "},";
        }
        body.pop_back();
        body += std::string("],\"stop_reason\":\"") + stop_reason +
                "\",\"stop_sequence\":null,\"usage\":" + anthropic_usage(job) + "}";
        respond(connection, 200, body, connection.close_after_write);
    }

    void finish(Connection &connection, Job &job) {
        // Every generated token but the last, <|call|>, is held.
        if (job.finish_reason == "tool_calls" && held_.size() == job.prompt.size() + job.generated - 1) {
            HeldCall &held = held_calls_.emplace_back();
            held.messages = job.messages;
            held.tokens.assign(held_.begin() + ptrdiff_t(job.prompt.size()), held_.end());
            held.tokens.push_back(tokenizer_.special_token("<|call|>"));
            held.reasoning = job.reasoning;
            held.content = job.content;
            held.name = job.call_name;
            held.arguments = job.call_arguments;
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - job.begin).count();
        std::fprintf(stderr,
                     "serve: %s: %zu prompt tokens (from %zu), %zu generated (%s), seed %llu, temperature %g, %.3f s\n",
                     job.id.c_str(), job.prompt.size(), job.resumed_at, job.generated, job.finish_reason.c_str(),
                     (unsigned long long)job.sampling.seed, job.sampling.temperature, seconds);
        if (job.anthropic) {
            finish_anthropic(connection, job);
        } else if (job.stream) {
            connection.out += completion_chunk(job, "{}", job.finish_reason.c_str());
            if (job.include_usage) {
                connection.out += "data: {\"id\":\"" + job.id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                  std::to_string(std::time(nullptr)) + ",\"model\":";
                append_json_string(connection.out, job.model);
                connection.out += ",\"choices\":[],\"usage\":" + usage_json(job) + "}\n\n";
            }
            connection.out += "data: [DONE]\n\n";
        } else {
            std::string body = "{\"id\":\"" + job.id +
                               "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(std::time(nullptr)) +
                               ",\"model\":";
            append_json_string(body, job.model);
            body += ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
            if (job.content.empty() && job.finish_reason == "tool_calls") {
                body += "null";
            } else {
                append_json_string(body, job.content);
            }
            if (job.finish_reason == "tool_calls") {
                body +=
                    ",\"tool_calls\":[{\"id\":\"" + job.call_id + "\",\"type\":\"function\",\"function\":{\"name\":";
                append_json_string(body, job.call_name);
                body += ",\"arguments\":";
                append_json_string(body, job.call_arguments);
                body += "}}]";
            }
            if (!job.reasoning.empty()) {
                body += ",\"reasoning_content\":";
                append_json_string(body, job.reasoning);
            }
            body += "},\"finish_reason\":";
            append_json_string(body, job.finish_reason);
            body += "}],\"usage\":" + usage_json(job) + "}";
            respond(connection, 200, body, connection.close_after_write);
        }
        connection.busy = false;
    }

    const ServeOptions &options_;
    const Tokenizer &tokenizer_;
    ServeEngine &engine_;
    Sampler sampler_;
    uint64_t seed_;
    uint64_t next_connection_id_ = 0;
    uint64_t next_job_id_ = 0;
    std::deque<Job> jobs_;
    std::vector<int32_t> held_; // The tokens of the positions the engine holds, from 0.
    std::vector<HeldCall> held_calls_; // The tool calls the held context holds, in order.
    int listen_fd_ = -1;
    std::vector<Connection> connections_;
};

} // namespace

std::unique_ptr<ServeEngine> make_fake_engine(const Tokenizer &tokenizer, size_t context) {
    return std::make_unique<FakeEngine>(tokenizer, context);
}

int run_serve(const ServeOptions &options, const Tokenizer &tokenizer, ServeEngine &engine) {
    std::signal(SIGPIPE, SIG_IGN);
    struct sigaction action = {};
    action.sa_handler = request_stop;
    ::sigaction(SIGINT, &action, nullptr);
    ::sigaction(SIGTERM, &action, nullptr);
    return Server(options, tokenizer, engine).run();
}
