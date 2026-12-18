#pragma once
#include <arpa/inet.h>
#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>
#include "dspark.hpp"
#include "engine.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"

namespace ergo {

// Control command sent from Rank 0 to Rank 1 over TCP side-channel (0% idle CPU on Rank 1!)
struct ClusterCommand {
    uint32_t op;          // 0 = shutdown, 1 = generate
    uint32_t prompt_len;
    uint32_t max_tokens;
    float temperature;
    float top_p;
    int32_t top_k;
    uint64_t seed;
};

namespace http_util {

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

inline bool send_all(int fd, const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

inline bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

inline void send_json_response(int fd, int status, const char* status_text, const std::string& body) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: application/json\r\n"
                     "Content-Length: %zu\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "Connection: close\r\n\r\n",
                     status, status_text, body.size());
    send_all(fd, hdr, (size_t)n);
    send_all(fd, body.data(), body.size());
}

inline void send_sse_headers(int fd) {
    const char* hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    send_all(fd, hdr, std::strlen(hdr));
}

struct ChatRequest {
    std::string model = "Ergo";
    std::vector<ChatMessage> messages;
    std::string tools_json_block;
    int max_tokens = 8192;
    float temperature = 1.0f;
    float top_p = 0.99f;
    int top_k = 0;
    bool stream = false;
    bool include_usage = false;
    bool has_non_text = false;
    std::string bad_modality;
    std::string raw_prompt; // for /v1/completions
    bool is_completions = false;
};

// Parse raw JSON slice of a value (preserving exact JSON text for tool schemas!)
inline std::string capture_raw_value(const std::string& s, size_t& i) {
    mini_json::skip_ws(s, i);
    size_t start = i;
    mini_json::skip_value(s, i);
    return s.substr(start, i - start);
}

inline bool parse_chat_request(const std::string& body, ChatRequest& req) {
    size_t i = 0;
    mini_json::skip_ws(body, i);
    if (i >= body.size() || body[i] != '{') return false;
    ++i;
    while (i < body.size()) {
        mini_json::skip_ws(body, i);
        if (i >= body.size() || body[i] == '}') break;
        std::string key = mini_json::parse_string(body, i);
        mini_json::skip_ws(body, i);
        if (i < body.size() && body[i] == ':') ++i;
        mini_json::skip_ws(body, i);

        if (key == "model") {
            req.model = mini_json::parse_string(body, i);
        } else if (key == "prompt") {
            req.raw_prompt = mini_json::parse_string(body, i);
            req.is_completions = true;
        } else if (key == "max_tokens" || key == "max_completion_tokens") {
            req.max_tokens = (int)mini_json::parse_int(body, i);
        } else if (key == "temperature") {
            req.temperature = (float)mini_json::parse_double(body, i);
        } else if (key == "top_p") {
            req.top_p = (float)mini_json::parse_double(body, i);
        } else if (key == "top_k") {
            req.top_k = (int)mini_json::parse_int(body, i);
        } else if (key == "stream") {
            if (body.compare(i, 4, "true") == 0) { req.stream = true; i += 4; }
            else { req.stream = false; mini_json::skip_value(body, i); }
        } else if (key == "stream_options") {
            std::string raw = capture_raw_value(body, i);
            if (raw.find("\"include_usage\"") != std::string::npos && raw.find("true") != std::string::npos) {
                req.include_usage = true;
            }
        } else if (key == "tools") {
            std::string raw = capture_raw_value(body, i);
            if (raw.size() > 2 && raw[0] == '[') {
                req.tools_json_block = "\nThe tool definition is:\n\n```json\n" + raw + "\n```";
            }
        } else if (key == "messages") {
            if (body[i] != '[') { mini_json::skip_value(body, i); continue; }
            ++i;
            while (i < body.size()) {
                mini_json::skip_ws(body, i);
                if (body[i] == ']') { ++i; break; }
                if (body[i] != '{') { mini_json::skip_value(body, i); continue; }
                ++i;
                ChatMessage msg;
                while (i < body.size()) {
                    mini_json::skip_ws(body, i);
                    if (body[i] == '}') { ++i; break; }
                    std::string mk = mini_json::parse_string(body, i);
                    mini_json::skip_ws(body, i);
                    if (body[i] == ':') ++i;
                    mini_json::skip_ws(body, i);
                    if (mk == "role") {
                        msg.role = mini_json::parse_string(body, i);
                    } else if (mk == "reasoning_content" || mk == "reasoning") {
                        if (body[i] == '"') msg.reasoning_content = mini_json::parse_string(body, i);
                        else mini_json::skip_value(body, i);
                    } else if (mk == "content") {
                        if (body[i] == '"') {
                            msg.content = mini_json::parse_string(body, i);
                        } else if (body[i] == '[') {
                            ++i;
                            while (i < body.size()) {
                                mini_json::skip_ws(body, i);
                                if (body[i] == ']') { ++i; break; }
                                if (body[i] == '"') {
                                    msg.content += mini_json::parse_string(body, i);
                                } else if (body[i] == '{') {
                                    ++i;
                                    std::string ptype, ptext;
                                    while (i < body.size()) {
                                        mini_json::skip_ws(body, i);
                                        if (body[i] == '}') { ++i; break; }
                                        std::string pk = mini_json::parse_string(body, i);
                                        mini_json::skip_ws(body, i);
                                        if (body[i] == ':') ++i;
                                        mini_json::skip_ws(body, i);
                                        if (pk == "type") ptype = mini_json::parse_string(body, i);
                                        else if (pk == "text") ptext = mini_json::parse_string(body, i);
                                        else mini_json::skip_value(body, i);
                                        mini_json::skip_ws(body, i);
                                        if (i < body.size() && body[i] == ',') ++i;
                                    }
                                    if (ptype == "text") msg.content += ptext;
                                    else { req.has_non_text = true; req.bad_modality = ptype; }
                                } else {
                                    mini_json::skip_value(body, i);
                                }
                                mini_json::skip_ws(body, i);
                                if (i < body.size() && body[i] == ',') ++i;
                            }
                        } else {
                            mini_json::skip_value(body, i);
                        }
                    } else if (mk == "tool_calls" && body[i] == '[') {
                        ++i;
                        while (i < body.size()) {
                            mini_json::skip_ws(body, i);
                            if (body[i] == ']') { ++i; break; }
                            std::string raw_tc = capture_raw_value(body, i);
                            // Extract inner "function" object if present
                            size_t fp = raw_tc.find("\"function\"");
                            if (fp != std::string::npos) {
                                size_t col = raw_tc.find(':', fp);
                                if (col != std::string::npos) {
                                    ++col;
                                    msg.tool_calls_json.push_back(capture_raw_value(raw_tc, col));
                                }
                            }
                            mini_json::skip_ws(body, i);
                            if (i < body.size() && body[i] == ',') ++i;
                        }
                    } else {
                        mini_json::skip_value(body, i);
                    }
                    mini_json::skip_ws(body, i);
                    if (i < body.size() && body[i] == ',') ++i;
                }
                req.messages.push_back(std::move(msg));
                mini_json::skip_ws(body, i);
                if (i < body.size() && body[i] == ',') ++i;
            }
        } else {
            mini_json::skip_value(body, i);
        }
        mini_json::skip_ws(body, i);
        if (i < body.size() && body[i] == ',') ++i;
    }
    return true;
}

// Parse tool call JSON {"name":"foo","arguments":{...}} -> (name, raw_arguments_json)
inline bool split_tool_call_json(const std::string& raw, std::string& name, std::string& args_str) {
    size_t i = 0;
    mini_json::skip_ws(raw, i);
    if (i >= raw.size() || raw[i] != '{') return false;
    ++i;
    args_str = "{}";
    while (i < raw.size()) {
        mini_json::skip_ws(raw, i);
        if (raw[i] == '}') break;
        std::string k = mini_json::parse_string(raw, i);
        mini_json::skip_ws(raw, i);
        if (raw[i] == ':') ++i;
        mini_json::skip_ws(raw, i);
        if (k == "name") name = mini_json::parse_string(raw, i);
        else if (k == "arguments") args_str = capture_raw_value(raw, i);
        else mini_json::skip_value(raw, i);
        mini_json::skip_ws(raw, i);
        if (i < raw.size() && raw[i] == ',') ++i;
    }
    return !name.empty();
}

} // namespace http_util

class ErgoHttpServer {
public:
    ErgoHttpServer(ErgoEngine& engine, const ErgoTokenizer& tok, const std::string& model_id,
                   DSparkDrafter* dspark = nullptr)
        : engine_(engine), tok_(tok), model_id_(model_id), dspark_(dspark) {}

    // Rank 1 blocking worker loop (0% idle CPU!)
    void run_worker_loop(std::atomic<bool>& stop_flag) {
        fprintf(stderr, "[server] rank 1 worker ready (waiting on TCP side-channel, dspark=%s)\n",
                dspark_ ? "on" : "off");
        while (!stop_flag.load()) {
            ClusterCommand cmd{};
            if (rdma_ctrl_broadcast(engine_.rdma(), &cmd, sizeof(cmd)) != 0) break;
            if (cmd.op == 0) break;

            std::vector<uint32_t> prompt(cmd.prompt_len);
            if (cmd.prompt_len > 0) {
                if (rdma_ctrl_broadcast(engine_.rdma(), prompt.data(), cmd.prompt_len * sizeof(uint32_t)) != 0) break;
            }
            SampleParams sp{cmd.temperature, cmd.top_p, cmd.top_k, cmd.seed};
            engine_.seed_rng(sp.seed);
            if (dspark_) dspark_->seed_rng(sp.seed);

            uint32_t tok = dspark_
                ? dspark_->prefill_and_sample(prompt, sp, nullptr)
                : engine_.prefill_and_sample(prompt, sp, nullptr);
            uint32_t gen = 1;
            if (!dspark_) {
                while (gen < cmd.max_tokens && !tok_.is_eos(tok)) {
                    tok = engine_.decode_step_and_sample(tok, sp);
                    ++gen;
                }
            } else {
                while (gen < cmd.max_tokens && !tok_.is_eos(tok)) {
                    int rem = (int)(cmd.max_tokens - gen);
                    auto batch = dspark_->spec_step(tok, sp, rem);
                    bool done = false;
                    for (uint32_t t : batch) {
                        tok = t;
                        ++gen;
                        if (tok_.is_eos(tok) || gen >= cmd.max_tokens) { done = true; break; }
                    }
                    if (done) break;
                }
            }
        }
        fprintf(stderr, "[server] rank 1 worker exiting cleanly\n");
    }

    // Rank 0 HTTP/1.1 server
    int run_http_server(const std::string& host, int port, std::atomic<bool>& stop_flag) {
        int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (sfd < 0) { perror("socket"); return 1; }
        int one = 1;
        setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

        if (::bind(sfd, (sockaddr*)&addr, sizeof(addr)) < 0) {
            perror("bind");
            ::close(sfd);
            return 1;
        }
        if (::listen(sfd, 64) < 0) {
            perror("listen");
            ::close(sfd);
            return 1;
        }

        // 500ms accept timeout so SIGTERM/SIGINT exits cleanly!
        timeval tv{0, 500000};
        setsockopt(sfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        fprintf(stderr, "[server] Listening on http://%s:%d/v1 (model: %s)\n",
                host.c_str(), port, model_id_.c_str());

        while (!stop_flag.load()) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            int cfd = ::accept(sfd, (sockaddr*)&cli, &clen);
            if (cfd < 0) continue;
            int nodelay = 1;
            setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
            handle_client(cfd);
            ::close(cfd);
        }

        ::close(sfd);
        if (engine_.world_size() > 1) {
            ClusterCommand bye{};
            bye.op = 0;
            rdma_ctrl_broadcast(engine_.rdma(), &bye, sizeof(bye));
        }
        return 0;
    }

private:
    void handle_client(int cfd) {
        std::string raw;
        raw.reserve(8192);
        char buf[4096];
        size_t hdr_end = std::string::npos;
        size_t content_len = 0;

        while (true) {
            ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, (size_t)n);
            if (hdr_end == std::string::npos) {
                hdr_end = raw.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    size_t cl = raw.find("Content-Length:");
                    if (cl == std::string::npos) cl = raw.find("content-length:");
                    if (cl != std::string::npos && cl < hdr_end) {
                        content_len = (size_t)std::strtoull(raw.c_str() + cl + 15, nullptr, 10);
                    }
                }
            }
            if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + content_len) break;
        }
        if (hdr_end == std::string::npos) return;

        std::string req_line = raw.substr(0, raw.find("\r\n"));
        std::string method, path;
        {
            size_t sp1 = req_line.find(' ');
            size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
            if (sp1 != std::string::npos && sp2 != std::string::npos) {
                method = req_line.substr(0, sp1);
                path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
            }
        }
        std::string body = raw.substr(hdr_end + 4, content_len);

        if (method == "OPTIONS") {
            const char* opt =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n\r\n";
            http_util::send_all(cfd, opt, std::strlen(opt));
            return;
        }

        if (path == "/health") {
            char hbuf[512];
            if (dspark_) {
                const auto& st = dspark_->stats();
                snprintf(hbuf, sizeof(hbuf),
                         "{\"status\":\"ok\",\"model\":\"%s\",\"world_size\":%d,\"ep_rep\":%d,"
                         "\"dspark\":{\"enabled\":true,\"spec_k\":%d,\"spec_conf\":%.2f,"
                         "\"spec_tree\":%d,\"tree_branch_wins\":%llu,"
                         "\"cycles\":%llu,\"mean_accept_len\":%.2f,\"accept_rate\":%.1f}}",
                         http_util::json_escape(model_id_).c_str(), engine_.world_size(),
                         engine_.weights().ep_rep,
                         dspark_->spec_k(), dspark_->conf_thresh(),
                         dspark_->spec_tree_budget(), (unsigned long long)st.tree_branch_wins,
                         (unsigned long long)st.cycles, st.mean_accept_len(), st.accept_rate());
            } else {
                snprintf(hbuf, sizeof(hbuf),
                         "{\"status\":\"ok\",\"model\":\"%s\",\"world_size\":%d,\"ep_rep\":%d,\"dspark\":{\"enabled\":false}}",
                         http_util::json_escape(model_id_).c_str(), engine_.world_size(),
                         engine_.weights().ep_rep);
            }
            http_util::send_json_response(cfd, 200, "OK", hbuf);
            return;
        }

        if (path == "/v1/models" || path == "/models") {
            long now = (long)std::time(nullptr);
            std::string resp = "{\"object\":\"list\",\"data\":[{\"id\":\"" + http_util::json_escape(model_id_) +
                               "\",\"object\":\"model\",\"created\":" + std::to_string(now) +
                               ",\"owned_by\":\"Amazon-FMR\"}]}";
            http_util::send_json_response(cfd, 200, "OK", resp);
            return;
        }

        if (method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions")) {
            http_util::ChatRequest req;
            if (!http_util::parse_chat_request(body, req)) {
                http_util::send_json_response(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON\"}}");
                return;
            }
            if (req.has_non_text) {
                std::string err = "{\"error\":{\"message\":\"Ergo supports text content only, got " +
                                  http_util::json_escape(req.bad_modality) + "\"}}";
                http_util::send_json_response(cfd, 400, "Bad Request", err);
                return;
            }
            std::vector<uint32_t> prompt_ids;
            if (path == "/v1/completions" || req.is_completions) {
                prompt_ids = tok_.encode_text(req.raw_prompt);
            } else {
                prompt_ids = tok_.apply_chat_template(req.messages, req.tools_json_block, true);
            }
            if (prompt_ids.empty()) {
                http_util::send_json_response(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Empty prompt\"}}");
                return;
            }

            // Broadcast command to Rank 1
            uint64_t seed = (uint64_t)std::time(nullptr) ^ (++req_counter_ * 0x9e3779b97f4a7c15ull);
            if (engine_.world_size() > 1) {
                ClusterCommand cmd{};
                cmd.op = 1;
                cmd.prompt_len = (uint32_t)prompt_ids.size();
                cmd.max_tokens = (uint32_t)std::max(1, req.max_tokens);
                cmd.temperature = req.temperature;
                cmd.top_p = req.top_p;
                cmd.top_k = req.top_k;
                cmd.seed = seed;
                rdma_ctrl_broadcast(engine_.rdma(), &cmd, sizeof(cmd));
                rdma_ctrl_broadcast(engine_.rdma(), prompt_ids.data(), prompt_ids.size() * sizeof(uint32_t));
            }

            SampleParams sp{req.temperature, req.top_p, req.top_k, seed};
            engine_.seed_rng(seed);
            if (dspark_) dspark_->seed_rng(seed);
            int cached_tok = 0;
            uint32_t first_tok = dspark_
                ? dspark_->prefill_and_sample(prompt_ids, sp, &cached_tok)
                : engine_.prefill_and_sample(prompt_ids, sp, &cached_tok);

            long created = (long)std::time(nullptr);
            std::string cid = "chatcmpl-ergo-" + std::to_string(req_counter_);
            ErgoStreamParser parser(tok_);

            if (req.stream) {
                http_util::send_sse_headers(cfd);
                int comp_tokens = 0;
                int tc_idx = 0;
                std::string finish_reason = "length";

                auto emit_sse_delta = [&](const ErgoStreamParser::Delta& d) {
                    if (!d.reasoning.empty()) {
                        std::string esc = http_util::json_escape(d.reasoning);
                        std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created) + ",\"model\":\"" + http_util::json_escape(model_id_) +
                            "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"" + esc +
                            "\",\"reasoning_content\":\"" + esc + "\"},\"finish_reason\":null}]}\n\n";
                        http_util::send_str(cfd, chunk);
                    }
                    if (!d.content.empty()) {
                        std::string esc = http_util::json_escape(d.content);
                        std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created) + ",\"model\":\"" + http_util::json_escape(model_id_) +
                            "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + esc +
                            "\"},\"finish_reason\":null}]}\n\n";
                        http_util::send_str(cfd, chunk);
                    }
                    if (!d.completed_tool_json.empty()) {
                        std::string fn_name, fn_args;
                        if (http_util::split_tool_call_json(d.completed_tool_json, fn_name, fn_args)) {
                            std::string tcid = "call_ergo_" + std::to_string(req_counter_) + "_" + std::to_string(tc_idx);
                            std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                std::to_string(created) + ",\"model\":\"" + http_util::json_escape(model_id_) +
                                "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" + std::to_string(tc_idx) +
                                ",\"id\":\"" + tcid + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                                http_util::json_escape(fn_name) + "\",\"arguments\":\"" +
                                http_util::json_escape(fn_args) + "\"}}]},\"finish_reason\":null}]}\n\n";
                            http_util::send_str(cfd, chunk);
                            ++tc_idx;
                        }
                    }
                };

                uint32_t tok = first_tok;
                while (true) {
                    ++comp_tokens;
                    if (tok_.is_eos(tok)) {
                        finish_reason = (tc_idx > 0) ? "tool_calls" : "stop";
                        break;
                    }
                    emit_sse_delta(parser.push_token(tok));
                    if (comp_tokens >= req.max_tokens) {
                        finish_reason = (tc_idx > 0) ? "tool_calls" : "length";
                        break;
                    }
                    if (!dspark_) {
                        tok = engine_.decode_step_and_sample(tok, sp);
                    } else {
                        auto batch = dspark_->spec_step(tok, sp, req.max_tokens - comp_tokens);
                        bool done = false;
                        for (size_t bi = 0; bi + 1 < batch.size(); ++bi) {
                            uint32_t t = batch[bi];
                            ++comp_tokens;
                            if (tok_.is_eos(t)) {
                                finish_reason = (tc_idx > 0) ? "tool_calls" : "stop";
                                done = true;
                                break;
                            }
                            emit_sse_delta(parser.push_token(t));
                            if (comp_tokens >= req.max_tokens) {
                                finish_reason = (tc_idx > 0) ? "tool_calls" : "length";
                                done = true;
                                break;
                            }
                        }
                        if (done) break;
                        tok = batch.back();
                    }
                }

                std::string end_chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + http_util::json_escape(model_id_) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason + "\"}]";
                if (req.include_usage) {
                    end_chunk += ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_ids.size()) +
                        ",\"completion_tokens\":" + std::to_string(comp_tokens) +
                        ",\"total_tokens\":" + std::to_string(prompt_ids.size() + (size_t)comp_tokens) +
                        ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_tok) + "}}";
                }
                end_chunk += "}\n\ndata: [DONE]\n\n";
                http_util::send_str(cfd, end_chunk);
            } else {
                std::string full_reasoning, full_content;
                std::vector<std::pair<std::string, std::string>> tool_calls;
                int comp_tokens = 0;
                std::string finish_reason = "length";

                uint32_t tok = first_tok;
                auto consume_tok = [&](uint32_t t) -> bool {
                    ++comp_tokens;
                    if (tok_.is_eos(t)) {
                        finish_reason = !tool_calls.empty() ? "tool_calls" : "stop";
                        return true;
                    }
                    auto d = parser.push_token(t);
                    full_reasoning += d.reasoning;
                    full_content += d.content;
                    if (!d.completed_tool_json.empty()) {
                        std::string fn_name, fn_args;
                        if (http_util::split_tool_call_json(d.completed_tool_json, fn_name, fn_args)) {
                            tool_calls.emplace_back(fn_name, fn_args);
                        }
                    }
                    if (comp_tokens >= req.max_tokens) {
                        finish_reason = !tool_calls.empty() ? "tool_calls" : "length";
                        return true;
                    }
                    return false;
                };
                while (true) {
                    if (consume_tok(tok)) break;
                    if (!dspark_) {
                        tok = engine_.decode_step_and_sample(tok, sp);
                    } else {
                        auto batch = dspark_->spec_step(tok, sp, req.max_tokens - comp_tokens);
                        bool done = false;
                        for (size_t bi = 0; bi + 1 < batch.size(); ++bi) {
                            if (consume_tok(batch[bi])) { done = true; break; }
                        }
                        if (done) break;
                        tok = batch.back();
                    }
                }

                std::string msg = "{\"role\":\"assistant\"";
                if (!full_content.empty()) msg += ",\"content\":\"" + http_util::json_escape(full_content) + "\"";
                else msg += ",\"content\":null";
                if (!full_reasoning.empty()) {
                    std::string er = http_util::json_escape(full_reasoning);
                    msg += ",\"reasoning\":\"" + er + "\",\"reasoning_content\":\"" + er + "\"";
                }
                if (!tool_calls.empty()) {
                    msg += ",\"tool_calls\":[";
                    for (size_t t = 0; t < tool_calls.size(); ++t) {
                        if (t > 0) msg += ",";
                        std::string tcid = "call_ergo_" + std::to_string(req_counter_) + "_" + std::to_string(t);
                        msg += "{\"id\":\"" + tcid + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                               http_util::json_escape(tool_calls[t].first) + "\",\"arguments\":\"" +
                               http_util::json_escape(tool_calls[t].second) + "\"}}";
                    }
                    msg += "]";
                }
                msg += "}";

                std::string resp = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + http_util::json_escape(model_id_) +
                    "\",\"choices\":[{\"index\":0,\"message\":" + msg + ",\"finish_reason\":\"" + finish_reason + "\"}]" +
                    ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_ids.size()) +
                    ",\"completion_tokens\":" + std::to_string(comp_tokens) +
                    ",\"total_tokens\":" + std::to_string(prompt_ids.size() + (size_t)comp_tokens) +
                    ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_tok) + "}}}";
                http_util::send_json_response(cfd, 200, "OK", resp);
            }
            return;
        }

        http_util::send_json_response(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
    }

    ErgoEngine& engine_;
    const ErgoTokenizer& tok_;
    std::string model_id_;
    DSparkDrafter* dspark_ = nullptr;
    uint64_t req_counter_ = 0;
};

} // namespace ergo
