#pragma once
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <random>
#include <string>
#include <strings.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "dspark.hpp"
#include "engine.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"

namespace ergo {

// Unified scheduler command sent from Rank 0 to Rank 1 over TCP side-channel (0% idle CPU on Rank 1!)
//   op = 0: shutdown
//   op = 1: PREFILL_SLOT   (evict_mask, slot_ids[0], prompt_len, sp[0] + prompt_ids[prompt_len])
//   op = 2: DECODE_BATCH   (evict_mask, count=B, slot_ids[0..B-1], tok_ids[0..B-1], sp[0..B-1])
//   op = 3: DSPARK_PREFILL (evict_mask, prompt_len, sp[0] + prompt_ids[prompt_len] on slot 0)
//   op = 4: DSPARK_STEP    (evict_mask, tok_ids[0]=anchor, max_tokens=rem, sp[0] on slot 0)
//   op = 5: PREFILL_BATCH  (evict_mask, count=N, slot_ids[0..N-1], prompt_lens[0..N-1], sp[0..N-1] + packed prompts)
struct ClusterCommand {
    uint32_t op;
    uint32_t count;
    uint32_t prompt_len;
    uint32_t max_tokens;
    uint32_t evict_mask;
    uint32_t _pad0;
    uint32_t slot_ids[16];
    uint32_t prompt_lens[16];
    uint32_t tok_ids[16];
    float temperature[16];
    float top_p[16];
    int32_t top_k[16];
    uint64_t seed[16];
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
    bool is_anthropic = false;
};

// Parse raw JSON slice of a value (preserving exact JSON text for tool schemas!)
inline std::string capture_raw_value(const std::string& s, size_t& i) {
    mini_json::skip_ws(s, i);
    size_t start = i;
    mini_json::skip_value(s, i);
    return s.substr(start, i - start);
}

inline bool parse_chat_request(const std::string& body, ChatRequest& req, bool is_anthropic = false) {
    req.is_anthropic = is_anthropic;
    size_t i = 0;
    mini_json::skip_ws(body, i);
    if (i >= body.size() || body[i] != '{') return false;
    ++i;
    std::string anthropic_sys;
    std::string anthropic_tools_raw;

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
        } else if (key == "system" && is_anthropic) {
            if (body[i] == '"') {
                anthropic_sys = mini_json::parse_string(body, i);
            } else if (body[i] == '[') {
                ++i;
                while (i < body.size()) {
                    mini_json::skip_ws(body, i);
                    if (body[i] == ']') { ++i; break; }
                    if (body[i] == '{') {
                        ++i;
                        std::string ptext;
                        while (i < body.size()) {
                            mini_json::skip_ws(body, i);
                            if (body[i] == '}') { ++i; break; }
                            std::string pk = mini_json::parse_string(body, i);
                            mini_json::skip_ws(body, i);
                            if (body[i] == ':') ++i;
                            mini_json::skip_ws(body, i);
                            if (pk == "text") ptext = mini_json::parse_string(body, i);
                            else mini_json::skip_value(body, i);
                            mini_json::skip_ws(body, i);
                            if (i < body.size() && body[i] == ',') ++i;
                        }
                        if (!anthropic_sys.empty() && !ptext.empty()) anthropic_sys += "\n";
                        anthropic_sys += ptext;
                    } else {
                        mini_json::skip_value(body, i);
                    }
                    mini_json::skip_ws(body, i);
                    if (i < body.size() && body[i] == ',') ++i;
                }
            } else {
                mini_json::skip_value(body, i);
            }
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
            if (!is_anthropic) {
                std::string raw = capture_raw_value(body, i);
                if (raw.size() > 2 && raw[0] == '[') {
                    req.tools_json_block = "\nThe tool definition is:\n\n```json\n" + raw + "\n```";
                }
            } else if (body[i] == '[') {
                // Convert Anthropic tools [{name, description, input_schema}] -> OpenAI function schema
                ++i;
                std::string arr = "[";
                bool first = true;
                while (i < body.size()) {
                    mini_json::skip_ws(body, i);
                    if (body[i] == ']') { ++i; break; }
                    if (body[i] == '{') {
                        ++i;
                        std::string tname, tdesc, tschema = "{}";
                        while (i < body.size()) {
                            mini_json::skip_ws(body, i);
                            if (body[i] == '}') { ++i; break; }
                            std::string tk = mini_json::parse_string(body, i);
                            mini_json::skip_ws(body, i);
                            if (body[i] == ':') ++i;
                            mini_json::skip_ws(body, i);
                            if (tk == "name") tname = mini_json::parse_string(body, i);
                            else if (tk == "description") tdesc = mini_json::parse_string(body, i);
                            else if (tk == "input_schema") tschema = capture_raw_value(body, i);
                            else mini_json::skip_value(body, i);
                            mini_json::skip_ws(body, i);
                            if (i < body.size() && body[i] == ',') ++i;
                        }
                        if (!tname.empty()) {
                            if (!first) arr += ",";
                            first = false;
                            arr += "{\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(tname) +
                                   "\",\"description\":\"" + json_escape(tdesc) + "\",\"parameters\":" + tschema + "}}";
                        }
                    } else {
                        mini_json::skip_value(body, i);
                    }
                    mini_json::skip_ws(body, i);
                    if (i < body.size() && body[i] == ',') ++i;
                }
                arr += "]";
                if (!first) anthropic_tools_raw = arr;
            } else {
                mini_json::skip_value(body, i);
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
                                    std::string ptype, ptext, pthink, tname, tinput, tres;
                                    while (i < body.size()) {
                                        mini_json::skip_ws(body, i);
                                        if (body[i] == '}') { ++i; break; }
                                        std::string pk = mini_json::parse_string(body, i);
                                        mini_json::skip_ws(body, i);
                                        if (body[i] == ':') ++i;
                                        mini_json::skip_ws(body, i);
                                        if (pk == "type") ptype = mini_json::parse_string(body, i);
                                        else if (pk == "text") ptext = mini_json::parse_string(body, i);
                                        else if (pk == "thinking") pthink = mini_json::parse_string(body, i);
                                        else if (pk == "name") tname = mini_json::parse_string(body, i);
                                        else if (pk == "input") tinput = capture_raw_value(body, i);
                                        else if (pk == "content" && body[i] == '"') tres = mini_json::parse_string(body, i);
                                        else mini_json::skip_value(body, i);
                                        mini_json::skip_ws(body, i);
                                        if (i < body.size() && body[i] == ',') ++i;
                                    }
                                    if (ptype == "text") msg.content += ptext;
                                    else if (ptype == "thinking") msg.reasoning_content += pthink;
                                    else if (ptype == "tool_use" && !tname.empty()) {
                                        msg.tool_calls_json.push_back("{\"name\":\"" + json_escape(tname) +
                                                                      "\",\"arguments\":" + (tinput.empty() ? "{}" : tinput) + "}");
                                    } else if (ptype == "tool_result") {
                                        msg.role = "tool";
                                        msg.content += tres;
                                    } else {
                                        req.has_non_text = true;
                                        req.bad_modality = ptype;
                                    }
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

    if (is_anthropic) {
        if (!anthropic_sys.empty()) {
            ChatMessage sm;
            sm.role = "system";
            sm.content = anthropic_sys;
            req.messages.insert(req.messages.begin(), std::move(sm));
        }
        if (!anthropic_tools_raw.empty()) {
            req.tools_json_block = "\nThe tool definition is:\n\n```json\n" + anthropic_tools_raw + "\n```";
        }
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

    // Rank 1 blocking worker loop (0% idle CPU! Driven by Rank 0's unified scheduler ClusterCommand)
    void run_worker_loop(std::atomic<bool>& stop_flag) {
        fprintf(stderr, "[server] rank 1 worker ready (waiting on TCP side-channel, slots=%d, dspark=%s)\n",
                engine_.num_slots(), dspark_ ? "on" : "off");
        std::vector<std::mt19937_64> slot_rngs((size_t)engine_.num_slots());

        while (!stop_flag.load()) {
            ClusterCommand cmd{};
            if (rdma_ctrl_broadcast(engine_.rdma(), &cmd, sizeof(cmd)) != 0) break;
            if (cmd.op == 0) break;

            // Keep lazy Global KV page pool 100% synchronized with Rank 0 evictions!
            if (cmd.evict_mask != 0u) {
                for (int s = 0; s < engine_.num_slots(); ++s) {
                    if (cmd.evict_mask & (1u << s)) {
                        engine_.release_slot_pages(s);
                        if (s == 0 && dspark_) dspark_->reset_cache();
                    }
                }
            }

            if (cmd.op == 1) {
                // PREFILL_SLOT
                std::vector<uint32_t> prompt(cmd.prompt_len);
                if (cmd.prompt_len > 0) {
                    if (rdma_ctrl_broadcast(engine_.rdma(), prompt.data(), cmd.prompt_len * sizeof(uint32_t)) != 0) break;
                }
                int sid = (int)cmd.slot_ids[0];
                if (sid == 0 && dspark_) dspark_->reset_cache();
                SampleParams sp{cmd.temperature[0], cmd.top_p[0], cmd.top_k[0], cmd.seed[0]};
                slot_rngs[sid].seed(sp.seed);
                (void)engine_.prefill_slot_and_sample(sid, prompt, sp, &slot_rngs[sid], nullptr);
            } else if (cmd.op == 2) {
                // DECODE_BATCH
                int B = (int)cmd.count;
                SampleParams params[16];
                std::mt19937_64* rngs[16];
                for (int i = 0; i < B; ++i) {
                    params[i] = SampleParams{cmd.temperature[i], cmd.top_p[i], cmd.top_k[i], cmd.seed[i]};
                    rngs[i] = &slot_rngs[cmd.slot_ids[i]];
                }
                (void)engine_.decode_batch_slots(cmd.slot_ids, cmd.tok_ids, B, params, rngs);
            } else if (cmd.op == 3) {
                // DSPARK_PREFILL (slot 0)
                std::vector<uint32_t> prompt(cmd.prompt_len);
                if (cmd.prompt_len > 0) {
                    if (rdma_ctrl_broadcast(engine_.rdma(), prompt.data(), cmd.prompt_len * sizeof(uint32_t)) != 0) break;
                }
                SampleParams sp{cmd.temperature[0], cmd.top_p[0], cmd.top_k[0], cmd.seed[0]};
                engine_.seed_rng(sp.seed);
                slot_rngs[0].seed(sp.seed);
                if (dspark_) {
                    dspark_->seed_rng(sp.seed);
                    (void)dspark_->prefill_and_sample(prompt, sp, nullptr);
                } else {
                    (void)engine_.prefill_slot_and_sample(0, prompt, sp, &slot_rngs[0], nullptr);
                }
            } else if (cmd.op == 4) {
                // DSPARK_STEP (slot 0)
                SampleParams sp{cmd.temperature[0], cmd.top_p[0], cmd.top_k[0], cmd.seed[0]};
                if (dspark_) {
                    (void)dspark_->spec_step(cmd.tok_ids[0], sp, (int)cmd.max_tokens);
                }
            } else if (cmd.op == 5) {
                // PREFILL_BATCH (N concurrent prompts packed into ONE 64L forward pass!)
                int N = (int)cmd.count;
                std::vector<uint32_t> packed(cmd.prompt_len);
                if (cmd.prompt_len > 0) {
                    if (rdma_ctrl_broadcast(engine_.rdma(), packed.data(), cmd.prompt_len * sizeof(uint32_t)) != 0) break;
                }
                std::vector<std::vector<uint32_t>> prompts((size_t)N);
                SampleParams params[16];
                std::mt19937_64* rngs[16];
                size_t off = 0;
                for (int i = 0; i < N; ++i) {
                    int sid = (int)cmd.slot_ids[i];
                    if (sid == 0 && dspark_) dspark_->reset_cache();
                    size_t len = (size_t)cmd.prompt_lens[i];
                    prompts[i].assign(packed.begin() + off, packed.begin() + off + len);
                    off += len;
                    params[i] = SampleParams{cmd.temperature[i], cmd.top_p[i], cmd.top_k[i], cmd.seed[i]};
                    slot_rngs[sid].seed(params[i].seed);
                    rngs[i] = &slot_rngs[sid];
                }
                (void)engine_.prefill_batch_slots(cmd.slot_ids, prompts, params, rngs, nullptr);
            }
        }
        fprintf(stderr, "[server] rank 1 worker exiting cleanly\n");
    }

    // Rank 0 Multi-Threaded HTTP/1.1 Server + Continuous Batching Scheduler (c1..c4!)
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
        if (::listen(sfd, 128) < 0) {
            perror("listen");
            ::close(sfd);
            return 1;
        }

        timeval tv{0, 200000};
        setsockopt(sfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        fprintf(stderr, "[server] Listening on http://%s:%d/v1 (model: %s, max_ctx: %d, slots: %d, kv_pages: %d/%d, dspark: %s)\n",
                host.c_str(), port, model_id_.c_str(), engine_.max_ctx(), engine_.num_slots(),
                engine_.allocated_pool_pages(), engine_.max_pool_pages(), dspark_ ? "on" : "off");

        // Launch HTTP accept thread; main thread runs the Metal 4 + RDMA continuous batching scheduler!
        std::thread accept_th([&]() {
            while (!stop_flag.load()) {
                sockaddr_in cli{};
                socklen_t clen = sizeof(cli);
                int cfd = ::accept(sfd, (sockaddr*)&cli, &clen);
                if (cfd < 0) continue;
                // Override inherited 200ms accept SO_RCVTIMEO so multi-MB 1M-token POST bodies never time out!
                timeval ctv{60, 0};
                setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &ctv, sizeof(ctv));
                int nodelay = 1;
                setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
                std::thread([this, cfd]() {
                    handle_client(cfd);
                    ::close(cfd);
                }).detach();
            }
            sched_cv_.notify_all();
        });

        run_scheduler_loop(stop_flag);

        accept_th.join();
        ::close(sfd);
        if (engine_.world_size() > 1) {
            ClusterCommand bye{};
            bye.op = 0;
            rdma_ctrl_broadcast(engine_.rdma(), &bye, sizeof(bye));
        }
        return 0;
    }

private:
    struct GenJob {
        uint64_t id = 0;
        std::vector<uint32_t> prompt_ids;
        SampleParams sp;
        int max_tokens = 256;

        // Assigned by scheduler
        int slot_id = -1;
        int reserved_pages = 1;
        bool dspark_active = false;
        uint32_t last_tok = 0;
        int generated = 0;
        int cached_tokens = 0;
        std::mt19937_64 rng;

        // Thread-safe token handoff to HTTP client handler
        std::mutex mu;
        std::condition_variable cv;
        std::deque<uint32_t> out_tokens;
        bool finished = false;
        std::atomic<bool> cancelled{false};

        void push_tokens(const uint32_t* toks, size_t n, bool done) {
            {
                std::lock_guard<std::mutex> lk(mu);
                for (size_t i = 0; i < n; ++i) out_tokens.push_back(toks[i]);
                if (done) finished = true;
            }
            cv.notify_one();
        }
    };

    void run_scheduler_loop(std::atomic<bool>& stop_flag) {
        const int num_slots = engine_.num_slots();
        const int max_pool_pages = std::max(1, engine_.max_pool_pages());
        std::vector<std::shared_ptr<GenJob>> slot_owner((size_t)num_slots, nullptr);
        std::vector<uint64_t> slot_last_used((size_t)num_slots, 0);
        uint32_t busy_mask = 0u;
        uint64_t tick = 0;

        auto release_slot = [&](int s) {
            if (s >= 0 && s < num_slots && slot_owner[s]) {
                busy_mask &= ~(1u << s);
                slot_last_used[s] = ++tick;
                slot_owner[s].reset();
            }
        };

        auto count_active = [&]() -> int {
            int c = 0;
            for (int s = 0; s < num_slots; ++s) if (slot_owner[s]) ++c;
            return c;
        };

        auto count_active_reserved_pages = [&]() -> int {
            int total = 0;
            for (int s = 0; s < num_slots; ++s) {
                if (slot_owner[s]) {
                    total += std::max(engine_.slot_page_count(s), slot_owner[s]->reserved_pages);
                }
            }
            return total;
        };

        auto calc_reserve_pages = [&](const GenJob& j) -> int {
            int p_prompt = engine_.pages_for_tokens((int)j.prompt_ids.size());
            int p_with_gen = engine_.pages_for_tokens(
                std::min(engine_.max_ctx(), (int)j.prompt_ids.size() + std::min(j.max_tokens, 4096)));
            return std::min(max_pool_pages, std::max(1, std::max(p_prompt, p_with_gen)));
        };

        auto pick_free_slot = [&](const std::vector<uint32_t>& prompt, bool prefer_slot0) -> int {
            if (prefer_slot0 && (busy_mask & 1u) == 0u) return 0;
            int best_slot = -1;
            int best_match = -1;
            uint64_t oldest = UINT64_MAX;
            for (int s = 0; s < num_slots; ++s) {
                if ((busy_mask & (1u << s)) != 0u) continue;
                int m = engine_.compute_prefix_match_slot(s, prompt);
                if (m > best_match || (m == best_match && slot_last_used[s] < oldest)) {
                    best_match = m;
                    oldest = slot_last_used[s];
                    best_slot = s;
                }
            }
            return best_slot;
        };

        // Evict LRU idle slots until free_pool_pages() >= need_extra_pages; returns mask for Rank 1 sync.
        auto evict_idle_for_pages = [&](int need_extra_pages, uint32_t protected_mask) -> uint32_t {
            uint32_t evict_mask = 0u;
            while (engine_.free_pool_pages() < need_extra_pages) {
                int victim = -1;
                uint64_t oldest = UINT64_MAX;
                for (int k = 0; k < num_slots; ++k) {
                    if ((busy_mask | protected_mask) & (1u << k)) continue;
                    if (engine_.slot_page_count(k) <= 0) continue;
                    if (slot_last_used[k] < oldest) {
                        oldest = slot_last_used[k];
                        victim = k;
                    }
                }
                if (victim < 0) break;
                engine_.release_slot_pages(victim);
                if (victim == 0 && dspark_) dspark_->reset_cache();
                evict_mask |= (1u << victim);
            }
            return evict_mask;
        };

        auto run_singleton_prefill = [&](const std::shared_ptr<GenJob>& job, bool allow_dspark) {
            if (job->cancelled.load(std::memory_order_acquire)) {
                release_slot(job->slot_id);
                job->push_tokens(nullptr, 0, true);
                return;
            }
            const int sid = job->slot_id;
            const int need_p = engine_.pages_for_tokens((int)job->prompt_ids.size());
            const int cur_p = engine_.slot_page_count(sid);
            const int deficit = std::max(0, need_p - cur_p);
            const uint32_t evict_mask = (deficit > 0) ? evict_idle_for_pages(deficit, busy_mask) : 0u;

            bool use_dspark = (allow_dspark && dspark_ != nullptr && sid == 0);
            int cached = 0;
            uint32_t first_tok = 0;

            if (use_dspark) {
                if (engine_.world_size() > 1) {
                    ClusterCommand cmd{};
                    cmd.op = 3;
                    cmd.count = 1;
                    cmd.evict_mask = evict_mask;
                    cmd.slot_ids[0] = 0;
                    cmd.prompt_len = (uint32_t)job->prompt_ids.size();
                    cmd.temperature[0] = job->sp.temperature;
                    cmd.top_p[0] = job->sp.top_p;
                    cmd.top_k[0] = job->sp.top_k;
                    cmd.seed[0] = job->sp.seed;
                    rdma_ctrl_broadcast(engine_.rdma(), &cmd, sizeof(cmd));
                    rdma_ctrl_broadcast(engine_.rdma(), job->prompt_ids.data(),
                                        job->prompt_ids.size() * sizeof(uint32_t));
                }
                engine_.seed_rng(job->sp.seed);
                dspark_->seed_rng(job->sp.seed);
                first_tok = dspark_->prefill_and_sample(job->prompt_ids, job->sp, &cached);
                job->dspark_active = true;
            } else {
                if (sid == 0 && dspark_) dspark_->reset_cache();
                if (engine_.world_size() > 1) {
                    ClusterCommand cmd{};
                    cmd.op = 1;
                    cmd.count = 1;
                    cmd.evict_mask = evict_mask;
                    cmd.slot_ids[0] = (uint32_t)sid;
                    cmd.prompt_len = (uint32_t)job->prompt_ids.size();
                    cmd.temperature[0] = job->sp.temperature;
                    cmd.top_p[0] = job->sp.top_p;
                    cmd.top_k[0] = job->sp.top_k;
                    cmd.seed[0] = job->sp.seed;
                    rdma_ctrl_broadcast(engine_.rdma(), &cmd, sizeof(cmd));
                    rdma_ctrl_broadcast(engine_.rdma(), job->prompt_ids.data(),
                                        job->prompt_ids.size() * sizeof(uint32_t));
                }
                first_tok = engine_.prefill_slot_and_sample(sid, job->prompt_ids, job->sp,
                                                            &job->rng, &cached);
                job->dspark_active = false;
            }

            job->cached_tokens = cached;
            job->last_tok = first_tok;
            job->generated = 1;
            bool done = tok_.is_eos(first_tok) || job->generated >= job->max_tokens;
            job->push_tokens(&first_tok, 1, done);
            if (done) release_slot(sid);
        };

        while (!stop_flag.load()) {
            // 1. Reclaim any cancelled jobs
            for (int s = 0; s < num_slots; ++s) {
                if (slot_owner[s] && slot_owner[s]->cancelled.load(std::memory_order_acquire)) {
                    slot_owner[s]->push_tokens(nullptr, 0, true);
                    release_slot(s);
                }
            }

            // 2. Pull pending jobs into free slots respecting global paged KV pool budget
            std::vector<std::shared_ptr<GenJob>> newly_admitted;
            {
                std::unique_lock<std::mutex> lk(sched_mu_);
                if (count_active() == 0 && pending_jobs_.empty()) {
                    sched_cv_.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                        return stop_flag.load() || !pending_jobs_.empty();
                    });
                    if (stop_flag.load()) break;
                    // Micro-coalesce concurrent burst arrivals (3 ms) so c4/c8/c16 enter PREFILL_BATCH together!
                    if (!pending_jobs_.empty()) {
                        sched_cv_.wait_for(lk, std::chrono::milliseconds(3), [&]() {
                            return stop_flag.load() || pending_jobs_.size() >= (size_t)num_slots;
                        });
                        if (stop_flag.load()) break;
                    }
                }
                while (!pending_jobs_.empty()) {
                    auto& front_job = pending_jobs_.front();
                    int res_p = calc_reserve_pages(*front_job);
                    if (count_active() > 0 && count_active_reserved_pages() + res_p > max_pool_pages) break;
                    bool prefer0 = (count_active() == 0 && pending_jobs_.size() == 1 && dspark_ != nullptr);
                    int s = pick_free_slot(front_job->prompt_ids, prefer0);
                    if (s < 0) break;
                    auto job = std::move(pending_jobs_.front());
                    pending_jobs_.pop_front();
                    if (job->cancelled.load(std::memory_order_acquire)) {
                        job->push_tokens(nullptr, 0, true);
                        continue;
                    }
                    job->slot_id = s;
                    job->reserved_pages = res_p;
                    job->rng.seed(job->sp.seed);
                    slot_owner[s] = job;
                    busy_mask |= (1u << s);
                    slot_last_used[s] = ++tick;
                    newly_admitted.push_back(job);
                }
            }

            int n_active = count_active();
            if (n_active == 0) continue;

            // 3. Prefill newly admitted jobs:
            //    Phase 3a: run any slot shrinking its stale pages first (guarantees freed pages before growth!)
            //    Phase 3b: Move 37 PREFILL_BATCH for >= 2 concurrent short prompts, then remaining singletons!
            std::vector<std::shared_ptr<GenJob>> shrink_first;
            std::vector<std::shared_ptr<GenJob>> batchable;
            std::vector<std::shared_ptr<GenJob>> singletons;
            int batch_rem_sum = 0;
            for (auto& job : newly_admitted) {
                if (job->cancelled.load(std::memory_order_acquire)) {
                    release_slot(job->slot_id);
                    job->push_tokens(nullptr, 0, true);
                    continue;
                }
                int cur_p = engine_.slot_page_count(job->slot_id);
                int need_p = engine_.pages_for_tokens((int)job->prompt_ids.size());
                if (cur_p > need_p) {
                    shrink_first.push_back(job);
                    continue;
                }
                int m = engine_.compute_prefix_match_slot(job->slot_id, job->prompt_ids);
                int rem = (int)job->prompt_ids.size() - m;
                if (n_active > 1 && newly_admitted.size() >= 2 &&
                    rem >= 1 && rem <= 256 && (batch_rem_sum + rem) <= 1024 && (int)batchable.size() < 16) {
                    batchable.push_back(job);
                    batch_rem_sum += rem;
                } else {
                    singletons.push_back(job);
                }
            }
            if (batchable.size() == 1) {
                singletons.push_back(batchable[0]);
                batchable.clear();
            }

            // Phase 3a: Shrinking slots release stale pages on both Rank 0 & Rank 1 first!
            for (auto& job : shrink_first) {
                run_singleton_prefill(job, n_active == 1);
            }

            // Phase 3b: Batched short-prompt prefill
            if (batchable.size() >= 2) {
                std::sort(batchable.begin(), batchable.end(), [](const auto& a, const auto& b) {
                    return a->slot_id < b->slot_id;
                });
                int N = (int)batchable.size();
                uint32_t sids[16];
                std::vector<std::vector<uint32_t>> prompts((size_t)N);
                SampleParams params[16];
                std::mt19937_64* rngs[16];
                int cached_arr[16] = {0};
                std::vector<uint32_t> packed_prompts;
                packed_prompts.reserve(1024);

                int net_deficit = 0;
                for (int i = 0; i < N; ++i) {
                    int need_p = engine_.pages_for_tokens((int)batchable[i]->prompt_ids.size());
                    int cur_p = engine_.slot_page_count(batchable[i]->slot_id);
                    net_deficit += (need_p - cur_p);
                }
                uint32_t evict_mask = (net_deficit > 0) ? evict_idle_for_pages(net_deficit, busy_mask) : 0u;

                ClusterCommand cmd{};
                cmd.op = 5;
                cmd.count = (uint32_t)N;
                cmd.evict_mask = evict_mask;
                for (int i = 0; i < N; ++i) {
                    auto& j = batchable[i];
                    if (j->slot_id == 0 && dspark_) dspark_->reset_cache();
                    sids[i] = (uint32_t)j->slot_id;
                    prompts[i] = j->prompt_ids;
                    params[i] = j->sp;
                    rngs[i] = &j->rng;
                    cmd.slot_ids[i] = (uint32_t)j->slot_id;
                    cmd.prompt_lens[i] = (uint32_t)j->prompt_ids.size();
                    cmd.temperature[i] = j->sp.temperature;
                    cmd.top_p[i] = j->sp.top_p;
                    cmd.top_k[i] = j->sp.top_k;
                    cmd.seed[i] = j->sp.seed;
                    packed_prompts.insert(packed_prompts.end(), j->prompt_ids.begin(), j->prompt_ids.end());
                }
                cmd.prompt_len = (uint32_t)packed_prompts.size();
                if (engine_.world_size() > 1) {
                    rdma_ctrl_broadcast(engine_.rdma(), &cmd, sizeof(cmd));
                    if (!packed_prompts.empty()) {
                        rdma_ctrl_broadcast(engine_.rdma(), packed_prompts.data(),
                                            packed_prompts.size() * sizeof(uint32_t));
                    }
                }
                auto first_toks = engine_.prefill_batch_slots(sids, prompts, params, rngs, cached_arr);
                for (int i = 0; i < N; ++i) {
                    auto& j = batchable[i];
                    j->dspark_active = false;
                    j->cached_tokens = cached_arr[i];
                    j->last_tok = first_toks[i];
                    j->generated = 1;
                    bool done = tok_.is_eos(first_toks[i]) || j->generated >= j->max_tokens;
                    j->push_tokens(&first_toks[i], 1, done);
                    if (done) release_slot(j->slot_id);
                }
            }

            for (auto& job : singletons) {
                run_singleton_prefill(job, n_active == 1);
            }

            // Re-check if any new requests arrived while prefilling before starting decode step!
            {
                std::lock_guard<std::mutex> lk(sched_mu_);
                if (!pending_jobs_.empty() && count_active() < num_slots) {
                    int next_res = calc_reserve_pages(*pending_jobs_.front());
                    if (count_active() == 0 || count_active_reserved_pages() + next_res <= max_pool_pages) {
                        continue;
                    }
                }
            }

            n_active = count_active();
            if (n_active == 0) continue;

            // 4. Decode step: c1 DSpark fast path OR multi-slot continuous batching!
            if (n_active == 1 && slot_owner[0] && slot_owner[0]->dspark_active && dspark_) {
                auto& job = slot_owner[0];
                int rem = job->max_tokens - job->generated;
                int cur_len = (int)engine_.cached_tokens(0).size();
                int max_end = std::min(engine_.max_ctx(), cur_len + 24);
                int need_p = engine_.pages_for_tokens(max_end);
                int extra = std::max(0, need_p - engine_.slot_page_count(0));
                uint32_t evict_mask = (extra > 0) ? evict_idle_for_pages(extra, busy_mask) : 0u;

                if (engine_.world_size() > 1) {
                    ClusterCommand cmd{};
                    cmd.op = 4;
                    cmd.count = 1;
                    cmd.evict_mask = evict_mask;
                    cmd.slot_ids[0] = 0;
                    cmd.tok_ids[0] = job->last_tok;
                    cmd.max_tokens = (uint32_t)rem;
                    cmd.temperature[0] = job->sp.temperature;
                    cmd.top_p[0] = job->sp.top_p;
                    cmd.top_k[0] = job->sp.top_k;
                    cmd.seed[0] = job->sp.seed;
                    rdma_ctrl_broadcast(engine_.rdma(), &cmd, sizeof(cmd));
                }
                auto batch = dspark_->spec_step(job->last_tok, job->sp, rem);
                std::vector<uint32_t> to_emit;
                to_emit.reserve(batch.size());
                bool done = false;
                for (uint32_t t : batch) {
                    to_emit.push_back(t);
                    job->last_tok = t;
                    job->generated++;
                    if (tok_.is_eos(t) || job->generated >= job->max_tokens) {
                        done = true;
                        break;
                    }
                }
                job->push_tokens(to_emit.data(), to_emit.size(), done);
                if (done) release_slot(0);
            } else {
                // Multi-slot lockstep continuous batching (c1 non-DSpark or c2..c16!)
                int extra_per_slot[16] = {0};
                int total_extra = 0;
                for (int s = 0; s < num_slots; ++s) {
                    if (!slot_owner[s]) continue;
                    int next_len = (int)engine_.cached_tokens(s).size() + 1;
                    int need_p = engine_.pages_for_tokens(next_len);
                    extra_per_slot[s] = std::max(0, need_p - engine_.slot_page_count(s));
                    total_extra += extra_per_slot[s];
                }
                uint32_t evict_mask = (total_extra > 0) ? evict_idle_for_pages(total_extra, busy_mask) : 0u;
                int free_avail = engine_.free_pool_pages();

                uint32_t sids[16];
                uint32_t tids[16];
                SampleParams params[16];
                std::mt19937_64* rngs[16];
                std::shared_ptr<GenJob> jobs[16];
                int B = 0;
                int extra_used = 0;
                // First include slots that need 0 extra pages, then growing slots that fit in free_avail
                for (int pass = 0; pass < 2; ++pass) {
                    for (int s = 0; s < num_slots && B < 16; ++s) {
                        if (!slot_owner[s]) continue;
                        if ((pass == 0 && extra_per_slot[s] > 0) || (pass == 1 && extra_per_slot[s] == 0)) continue;
                        if (extra_used + extra_per_slot[s] > free_avail) continue;
                        extra_used += extra_per_slot[s];
                        auto& j = slot_owner[s];
                        if (s == 0 && j->dspark_active) j->dspark_active = false;
                        sids[B] = (uint32_t)s;
                        tids[B] = j->last_tok;
                        params[B] = j->sp;
                        rngs[B] = &j->rng;
                        jobs[B] = j;
                        ++B;
                    }
                }
                if (B == 0) {
                    // All active slots simultaneously hit a page boundary with 0 free pages:
                    // finish one active slot gracefully so remaining slots reclaim its pages on next tick.
                    for (int s = num_slots - 1; s >= 0; --s) {
                        if (slot_owner[s]) {
                            fprintf(stderr, "[server] Global KV pool saturated during concurrent decode; ending slot %d cleanly\n", s);
                            slot_owner[s]->push_tokens(nullptr, 0, true);
                            release_slot(s);
                            break;
                        }
                    }
                    continue;
                }

                if (engine_.world_size() > 1) {
                    ClusterCommand cmd{};
                    cmd.op = 2;
                    cmd.count = (uint32_t)B;
                    cmd.evict_mask = evict_mask;
                    for (int i = 0; i < B; ++i) {
                        cmd.slot_ids[i] = sids[i];
                        cmd.tok_ids[i] = tids[i];
                        cmd.temperature[i] = params[i].temperature;
                        cmd.top_p[i] = params[i].top_p;
                        cmd.top_k[i] = params[i].top_k;
                        cmd.seed[i] = params[i].seed;
                    }
                    rdma_ctrl_broadcast(engine_.rdma(), &cmd, sizeof(cmd));
                }
                auto next_toks = engine_.decode_batch_slots(sids, tids, B, params, rngs);
                for (int i = 0; i < B; ++i) {
                    auto& j = jobs[i];
                    uint32_t t = next_toks[i];
                    j->last_tok = t;
                    j->generated++;
                    bool done = tok_.is_eos(t) || j->generated >= j->max_tokens;
                    j->push_tokens(&t, 1, done);
                    if (done) release_slot((int)sids[i]);
                }
            }
        }

        // Unblock any waiting clients on shutdown
        std::lock_guard<std::mutex> lk(sched_mu_);
        while (!pending_jobs_.empty()) {
            pending_jobs_.front()->push_tokens(nullptr, 0, true);
            pending_jobs_.pop_front();
        }
        for (int s = 0; s < num_slots; ++s) {
            if (slot_owner[s]) {
                slot_owner[s]->push_tokens(nullptr, 0, true);
                release_slot(s);
            }
        }
    }

    void handle_client(int cfd) {
        static constexpr size_t MAX_HTTP_BODY = 128ull * 1024ull * 1024ull; // 128 MiB cap (covers 1M+ token prompts!)
        std::string raw;
        raw.reserve(16384);
        std::vector<char> buf(65536);
        size_t hdr_end = std::string::npos;
        size_t content_len = 0;

        while (true) {
            ssize_t n = ::recv(cfd, buf.data(), buf.size(), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            raw.append(buf.data(), (size_t)n);
            if (hdr_end == std::string::npos) {
                hdr_end = raw.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    // Case-insensitive search for Content-Length within HTTP headers
                    size_t pos = 0;
                    while (pos < hdr_end) {
                        size_t eol = raw.find("\r\n", pos);
                        if (eol == std::string::npos || eol > hdr_end) eol = hdr_end;
                        if (eol - pos >= 15 && ::strncasecmp(raw.c_str() + pos, "Content-Length:", 15) == 0) {
                            content_len = (size_t)std::strtoull(raw.c_str() + pos + 15, nullptr, 10);
                            break;
                        }
                        pos = eol + 2;
                    }
                    if (content_len > MAX_HTTP_BODY) {
                        http_util::send_json_response(cfd, 413, "Payload Too Large",
                                                      "{\"error\":{\"message\":\"Request body exceeds 128 MiB limit\"}}");
                        return;
                    }
                    raw.reserve(hdr_end + 4 + content_len);
                } else if (raw.size() > 256u * 1024u) {
                    http_util::send_json_response(cfd, 431, "Request Header Fields Too Large",
                                                  "{\"error\":{\"message\":\"HTTP headers exceed 256 KiB\"}}");
                    return;
                }
            }
            if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + content_len) break;
        }
        if (hdr_end == std::string::npos || raw.size() < hdr_end + 4 + content_len) return;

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
        // Strip query string if present
        size_t qpos = path.find('?');
        if (qpos != std::string::npos) path = path.substr(0, qpos);
        std::string body = raw.substr(hdr_end + 4, content_len);

        if (method == "OPTIONS") {
            const char* opt =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n\r\n";
            http_util::send_all(cfd, opt, std::strlen(opt));
            return;
        }

        if (path == "/health") {
            char hbuf[1024];
            if (dspark_) {
                const auto& st = dspark_->stats();
                double cyc = std::max(1.0, (double)st.cycles);
                snprintf(hbuf, sizeof(hbuf),
                         "{\"status\":\"ok\",\"model\":\"%s\",\"world_size\":%d,\"slots\":%d,\"ep_rep\":%d,"
                         "\"max_ctx\":%d,\"kv_page_tokens\":%d,\"kv_pages_allocated\":%d,"
                         "\"kv_pages_used\":%d,\"kv_pages_max\":%d,"
                         "\"dspark\":{\"enabled\":true,\"spec_k\":%d,\"spec_conf\":%.2f,"
                         "\"spec_tree\":%d,\"tree_branch_wins\":%llu,"
                         "\"cycles\":%llu,\"mean_accept_len\":%.2f,\"accept_rate\":%.1f,"
                         "\"draft_ms\":%.2f,\"inject_ms\":%.2f,\"verify_ms\":%.2f}}",
                         http_util::json_escape(model_id_).c_str(), engine_.world_size(),
                         engine_.num_slots(), engine_.weights().ep_rep,
                         engine_.max_ctx(), engine_.global_page_tokens(),
                         engine_.allocated_pool_pages(), engine_.used_pool_pages(), engine_.max_pool_pages(),
                         dspark_->spec_k(), dspark_->conf_thresh(),
                         dspark_->spec_tree_budget(), (unsigned long long)st.tree_branch_wins,
                         (unsigned long long)st.cycles, st.mean_accept_len(), st.accept_rate(),
                         st.draft_ms / cyc, st.inject_ms / cyc, st.verify_ms / cyc);
            } else {
                snprintf(hbuf, sizeof(hbuf),
                         "{\"status\":\"ok\",\"model\":\"%s\",\"world_size\":%d,\"slots\":%d,\"ep_rep\":%d,"
                         "\"max_ctx\":%d,\"kv_page_tokens\":%d,\"kv_pages_allocated\":%d,"
                         "\"kv_pages_used\":%d,\"kv_pages_max\":%d,\"dspark\":{\"enabled\":false}}",
                         http_util::json_escape(model_id_).c_str(), engine_.world_size(),
                         engine_.num_slots(), engine_.weights().ep_rep,
                         engine_.max_ctx(), engine_.global_page_tokens(),
                         engine_.allocated_pool_pages(), engine_.used_pool_pages(), engine_.max_pool_pages());
            }
            http_util::send_json_response(cfd, 200, "OK", hbuf);
            return;
        }

        if (path == "/v1/models" || path == "/models") {
            long now = (long)std::time(nullptr);
            std::string resp = "{\"object\":\"list\",\"data\":[{\"id\":\"" + http_util::json_escape(model_id_) +
                               "\",\"object\":\"model\",\"created\":" + std::to_string(now) +
                               ",\"owned_by\":\"Amazon-FMR\",\"max_model_len\":" +
                               std::to_string(engine_.max_ctx()) + "}]}";
            http_util::send_json_response(cfd, 200, "OK", resp);
            return;
        }

        const bool is_anthropic = (path == "/v1/messages");
        const bool is_openai = (path == "/v1/chat/completions" || path == "/v1/completions");
        if (method == "POST" && (is_openai || is_anthropic)) {
            http_util::ChatRequest req;
            if (!http_util::parse_chat_request(body, req, is_anthropic)) {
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
            if (prompt_ids.size() >= (size_t)engine_.max_ctx()) {
                char ebuf[256];
                snprintf(ebuf, sizeof(ebuf),
                         "{\"error\":{\"message\":\"Prompt length (%zu tokens) exceeds max_ctx (%d tokens)\"}}",
                         prompt_ids.size(), engine_.max_ctx());
                http_util::send_json_response(cfd, 400, "Bad Request", ebuf);
                return;
            }
            int max_allowed_gen = std::max(1, engine_.max_ctx() - (int)prompt_ids.size());
            req.max_tokens = std::min(std::max(1, req.max_tokens), max_allowed_gen);

            uint64_t req_id = ++req_counter_;
            uint64_t seed = (uint64_t)std::time(nullptr) ^ (req_id * 0x9e3779b97f4a7c15ull);

            auto job = std::make_shared<GenJob>();
            job->id = req_id;
            job->prompt_ids = std::move(prompt_ids);
            job->sp = SampleParams{req.temperature, req.top_p, req.top_k, seed};
            job->max_tokens = req.max_tokens;

            size_t prompt_tok_cnt = job->prompt_ids.size();

            {
                std::lock_guard<std::mutex> lk(sched_mu_);
                pending_jobs_.push_back(job);
            }
            sched_cv_.notify_one();

            if (is_anthropic) {
                serve_anthropic_response(cfd, req, job, prompt_tok_cnt, req_id);
            } else {
                serve_openai_response(cfd, req, job, prompt_tok_cnt, req_id, path == "/v1/completions" || req.is_completions);
            }
            return;
        }

        http_util::send_json_response(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
    }

    // Pull next batch of generated tokens from scheduler into `dst`; returns false when finished & drained.
    static bool pop_tokens_blocking(const std::shared_ptr<GenJob>& job, std::vector<uint32_t>& dst) {
        dst.clear();
        std::unique_lock<std::mutex> lk(job->mu);
        job->cv.wait(lk, [&]() { return !job->out_tokens.empty() || job->finished; });
        while (!job->out_tokens.empty()) {
            dst.push_back(job->out_tokens.front());
            job->out_tokens.pop_front();
        }
        return !dst.empty();
    }

    // Timed variant for SSE streams: 1 = tokens popped, 0 = finished & drained, -1 = timeout (emit keepalive).
    static int pop_tokens_timed(const std::shared_ptr<GenJob>& job, std::vector<uint32_t>& dst, int timeout_ms) {
        dst.clear();
        std::unique_lock<std::mutex> lk(job->mu);
        bool ready = job->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
            return !job->out_tokens.empty() || job->finished;
        });
        if (!ready) return -1;
        while (!job->out_tokens.empty()) {
            dst.push_back(job->out_tokens.front());
            job->out_tokens.pop_front();
        }
        return dst.empty() ? 0 : 1;
    }

    void serve_openai_response(int cfd, const http_util::ChatRequest& req,
                               const std::shared_ptr<GenJob>& job,
                               size_t prompt_tok_cnt, uint64_t req_id, bool is_completions) {
        long created = (long)std::time(nullptr);
        std::string cid = (is_completions ? "cmpl-ergo-" : "chatcmpl-ergo-") + std::to_string(req_id);
        ErgoStreamParser parser(tok_);
        std::vector<uint32_t> raw_comp_ids;
        size_t raw_emitted = 0;

        if (req.stream) {
            http_util::send_sse_headers(cfd);
            int comp_tokens = 0;
            int tc_idx = 0;
            std::string finish_reason = "length";
            bool sock_ok = true;

            auto emit_chat_delta = [&](const ErgoStreamParser::Delta& d) {
                if (!sock_ok) return;
                if (!d.reasoning.empty()) {
                    std::string esc = http_util::json_escape(d.reasoning);
                    std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + http_util::json_escape(model_id_) +
                        "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"" + esc +
                        "\",\"reasoning_content\":\"" + esc + "\"},\"finish_reason\":null}]}\n\n";
                    if (!http_util::send_str(cfd, chunk)) sock_ok = false;
                }
                if (!d.content.empty()) {
                    std::string esc = http_util::json_escape(d.content);
                    std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + http_util::json_escape(model_id_) +
                        "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + esc +
                        "\"},\"finish_reason\":null}]}\n\n";
                    if (!http_util::send_str(cfd, chunk)) sock_ok = false;
                }
                if (!d.completed_tool_json.empty()) {
                    std::string fn_name, fn_args;
                    if (http_util::split_tool_call_json(d.completed_tool_json, fn_name, fn_args)) {
                        std::string tcid = "call_ergo_" + std::to_string(req_id) + "_" + std::to_string(tc_idx);
                        std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created) + ",\"model\":\"" + http_util::json_escape(model_id_) +
                            "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" + std::to_string(tc_idx) +
                            ",\"id\":\"" + tcid + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                            http_util::json_escape(fn_name) + "\",\"arguments\":\"" +
                            http_util::json_escape(fn_args) + "\"}}]},\"finish_reason\":null}]}\n\n";
                        if (!http_util::send_str(cfd, chunk)) sock_ok = false;
                        ++tc_idx;
                    }
                }
            };

            std::vector<uint32_t> batch;
            while (true) {
                int pop_rc = pop_tokens_timed(job, batch, 15000);
                if (pop_rc == 0) break;
                if (pop_rc < 0) {
                    if (!http_util::send_str(cfd, ": keepalive\n\n")) {
                        job->cancelled.store(true, std::memory_order_release);
                        return;
                    }
                    continue;
                }
                for (uint32_t t : batch) {
                    ++comp_tokens;
                    if (tok_.is_eos(t)) {
                        finish_reason = (tc_idx > 0) ? "tool_calls" : "stop";
                        break;
                    }
                    if (is_completions) {
                        raw_comp_ids.push_back(t);
                        std::string full = tok_.decode_ids(raw_comp_ids);
                        if (full.size() > raw_emitted) {
                            std::string piece = full.substr(raw_emitted);
                            raw_emitted = full.size();
                            std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                                std::to_string(created) + ",\"model\":\"" + http_util::json_escape(model_id_) +
                                "\",\"choices\":[{\"index\":0,\"text\":\"" + http_util::json_escape(piece) +
                                "\",\"finish_reason\":null}]}\n\n";
                            if (!http_util::send_str(cfd, chunk)) sock_ok = false;
                        }
                    } else {
                        emit_chat_delta(parser.push_token(t));
                    }
                    if (!sock_ok) {
                        job->cancelled.store(true, std::memory_order_release);
                        return;
                    }
                    if (comp_tokens >= req.max_tokens) {
                        finish_reason = (tc_idx > 0) ? "tool_calls" : "length";
                        break;
                    }
                }
            }

            std::string end_chunk;
            if (is_completions) {
                end_chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + http_util::json_escape(model_id_) +
                    "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + finish_reason + "\"}]";
            } else {
                end_chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + http_util::json_escape(model_id_) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason + "\"}]";
            }
            if (req.include_usage) {
                end_chunk += ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tok_cnt) +
                    ",\"completion_tokens\":" + std::to_string(comp_tokens) +
                    ",\"total_tokens\":" + std::to_string(prompt_tok_cnt + (size_t)comp_tokens) +
                    ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(job->cached_tokens) + "}}";
            }
            end_chunk += "}\n\ndata: [DONE]\n\n";
            http_util::send_str(cfd, end_chunk);
        } else {
            std::string full_reasoning, full_content;
            std::vector<std::pair<std::string, std::string>> tool_calls;
            int comp_tokens = 0;
            std::string finish_reason = "length";

            std::vector<uint32_t> batch;
            while (pop_tokens_blocking(job, batch)) {
                for (uint32_t t : batch) {
                    ++comp_tokens;
                    if (tok_.is_eos(t)) {
                        finish_reason = !tool_calls.empty() ? "tool_calls" : "stop";
                        break;
                    }
                    if (is_completions) {
                        raw_comp_ids.push_back(t);
                    } else {
                        auto d = parser.push_token(t);
                        full_reasoning += d.reasoning;
                        full_content += d.content;
                        if (!d.completed_tool_json.empty()) {
                            std::string fn_name, fn_args;
                            if (http_util::split_tool_call_json(d.completed_tool_json, fn_name, fn_args)) {
                                tool_calls.emplace_back(fn_name, fn_args);
                            }
                        }
                    }
                    if (comp_tokens >= req.max_tokens) {
                        finish_reason = !tool_calls.empty() ? "tool_calls" : "length";
                        break;
                    }
                }
            }

            if (is_completions) {
                std::string text = tok_.decode_ids(raw_comp_ids);
                std::string resp = "{\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + http_util::json_escape(model_id_) +
                    "\",\"choices\":[{\"index\":0,\"text\":\"" + http_util::json_escape(text) +
                    "\",\"finish_reason\":\"" + finish_reason + "\"}]" +
                    ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tok_cnt) +
                    ",\"completion_tokens\":" + std::to_string(comp_tokens) +
                    ",\"total_tokens\":" + std::to_string(prompt_tok_cnt + (size_t)comp_tokens) +
                    ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(job->cached_tokens) + "}}}";
                http_util::send_json_response(cfd, 200, "OK", resp);
                return;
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
                    std::string tcid = "call_ergo_" + std::to_string(req_id) + "_" + std::to_string(t);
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
                ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tok_cnt) +
                ",\"completion_tokens\":" + std::to_string(comp_tokens) +
                ",\"total_tokens\":" + std::to_string(prompt_tok_cnt + (size_t)comp_tokens) +
                ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(job->cached_tokens) + "}}}";
            http_util::send_json_response(cfd, 200, "OK", resp);
        }
    }

    void serve_anthropic_response(int cfd, const http_util::ChatRequest& req,
                                  const std::shared_ptr<GenJob>& job,
                                  size_t prompt_tok_cnt, uint64_t req_id) {
        std::string mid = "msg_ergo_" + std::to_string(req_id);
        ErgoStreamParser parser(tok_);

        if (req.stream) {
            http_util::send_sse_headers(cfd);
            std::string mstart = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" + mid +
                "\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"" +
                http_util::json_escape(model_id_) +
                "\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
                std::to_string(prompt_tok_cnt) + ",\"output_tokens\":0}}}\n\n";
            if (!http_util::send_str(cfd, mstart)) {
                job->cancelled.store(true, std::memory_order_release);
                return;
            }

            int comp_tokens = 0;
            int block_idx = 0;
            int open_block = -1; // -1=none, 0=thinking, 1=text
            int tc_idx = 0;
            std::string stop_reason = "max_tokens";
            bool sock_ok = true;

            auto close_block = [&]() {
                if (open_block >= 0) {
                    std::string s = "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" +
                        std::to_string(block_idx) + "}\n\n";
                    if (!http_util::send_str(cfd, s)) sock_ok = false;
                    ++block_idx;
                    open_block = -1;
                }
            };

            std::vector<uint32_t> batch;
            while (true) {
                int pop_rc = pop_tokens_timed(job, batch, 15000);
                if (pop_rc == 0) break;
                if (pop_rc < 0) {
                    if (!http_util::send_str(cfd, ": keepalive\n\n")) {
                        job->cancelled.store(true, std::memory_order_release);
                        return;
                    }
                    continue;
                }
                for (uint32_t t : batch) {
                    ++comp_tokens;
                    if (tok_.is_eos(t)) {
                        stop_reason = (tc_idx > 0) ? "tool_use" : "end_turn";
                        break;
                    }
                    auto d = parser.push_token(t);
                    if (!d.reasoning.empty()) {
                        if (open_block != 0) {
                            close_block();
                            open_block = 0;
                            std::string s = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" +
                                std::to_string(block_idx) + ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n";
                            if (!http_util::send_str(cfd, s)) sock_ok = false;
                        }
                        std::string s = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" +
                            std::to_string(block_idx) + ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" +
                            http_util::json_escape(d.reasoning) + "\"}}\n\n";
                        if (!http_util::send_str(cfd, s)) sock_ok = false;
                    }
                    if (!d.content.empty()) {
                        if (open_block != 1) {
                            close_block();
                            open_block = 1;
                            std::string s = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" +
                                std::to_string(block_idx) + ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
                            if (!http_util::send_str(cfd, s)) sock_ok = false;
                        }
                        std::string s = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" +
                            std::to_string(block_idx) + ",\"delta\":{\"type\":\"text_delta\",\"text\":\"" +
                            http_util::json_escape(d.content) + "\"}}\n\n";
                        if (!http_util::send_str(cfd, s)) sock_ok = false;
                    }
                    if (!d.completed_tool_json.empty()) {
                        std::string fn_name, fn_args;
                        if (http_util::split_tool_call_json(d.completed_tool_json, fn_name, fn_args)) {
                            close_block();
                            std::string tuid = "toolu_ergo_" + std::to_string(req_id) + "_" + std::to_string(tc_idx);
                            std::string s = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" +
                                std::to_string(block_idx) + ",\"content_block\":{\"type\":\"tool_use\",\"id\":\"" + tuid +
                                "\",\"name\":\"" + http_util::json_escape(fn_name) + "\",\"input\":{}}}\n\n";
                            s += "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" +
                                std::to_string(block_idx) + ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"" +
                                http_util::json_escape(fn_args) + "\"}}\n\n";
                            s += "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" +
                                std::to_string(block_idx) + "}\n\n";
                            if (!http_util::send_str(cfd, s)) sock_ok = false;
                            ++block_idx;
                            ++tc_idx;
                        }
                    }
                    if (!sock_ok) {
                        job->cancelled.store(true, std::memory_order_release);
                        return;
                    }
                    if (comp_tokens >= req.max_tokens) {
                        stop_reason = (tc_idx > 0) ? "tool_use" : "max_tokens";
                        break;
                    }
                }
            }
            close_block();
            std::string tail = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" +
                stop_reason + "\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":" +
                std::to_string(comp_tokens) + "}}\n\n" +
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
            http_util::send_str(cfd, tail);
        } else {
            std::string full_reasoning, full_content;
            std::vector<std::pair<std::string, std::string>> tool_calls;
            int comp_tokens = 0;
            std::string stop_reason = "max_tokens";

            std::vector<uint32_t> batch;
            while (pop_tokens_blocking(job, batch)) {
                for (uint32_t t : batch) {
                    ++comp_tokens;
                    if (tok_.is_eos(t)) {
                        stop_reason = !tool_calls.empty() ? "tool_use" : "end_turn";
                        break;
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
                        stop_reason = !tool_calls.empty() ? "tool_use" : "max_tokens";
                        break;
                    }
                }
            }

            std::string content_arr = "[";
            bool first = true;
            if (!full_reasoning.empty()) {
                content_arr += "{\"type\":\"thinking\",\"thinking\":\"" + http_util::json_escape(full_reasoning) + "\"}";
                first = false;
            }
            if (!full_content.empty() || (full_reasoning.empty() && tool_calls.empty())) {
                if (!first) content_arr += ",";
                content_arr += "{\"type\":\"text\",\"text\":\"" + http_util::json_escape(full_content) + "\"}";
                first = false;
            }
            for (size_t i = 0; i < tool_calls.size(); ++i) {
                if (!first) content_arr += ",";
                first = false;
                std::string tuid = "toolu_ergo_" + std::to_string(req_id) + "_" + std::to_string(i);
                content_arr += "{\"type\":\"tool_use\",\"id\":\"" + tuid + "\",\"name\":\"" +
                               http_util::json_escape(tool_calls[i].first) + "\",\"input\":" +
                               tool_calls[i].second + "}";
            }
            content_arr += "]";

            std::string resp = "{\"id\":\"" + mid + "\",\"type\":\"message\",\"role\":\"assistant\",\"content\":" +
                content_arr + ",\"model\":\"" + http_util::json_escape(model_id_) +
                "\",\"stop_reason\":\"" + stop_reason + "\",\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
                std::to_string(prompt_tok_cnt) + ",\"output_tokens\":" + std::to_string(comp_tokens) +
                ",\"cache_read_input_tokens\":" + std::to_string(job->cached_tokens) + "}}";
            http_util::send_json_response(cfd, 200, "OK", resp);
        }
    }

    ErgoEngine& engine_;
    const ErgoTokenizer& tok_;
    std::string model_id_;
    DSparkDrafter* dspark_ = nullptr;
    std::atomic<uint64_t> req_counter_{0};

    std::mutex sched_mu_;
    std::condition_variable sched_cv_;
    std::deque<std::shared_ptr<GenJob>> pending_jobs_;
};

} // namespace ergo
