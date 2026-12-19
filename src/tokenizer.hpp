#pragma once
#include <cstdint>
#include <cstdio>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <sentencepiece_processor.h>

namespace ergo {

// Ergo SentencePiece CONTROL token IDs (never encoded from plain text)
static constexpr uint32_t TOK_PAD     = 0;
static constexpr uint32_t TOK_EOS     = 1;
static constexpr uint32_t TOK_BOS     = 2;
static constexpr uint32_t TOK_UNK     = 3;
static constexpr uint32_t TOK_MASK    = 4;   // DSpark mask_token_id
static constexpr uint32_t TOK_CTRL0   = 7;   // <ctrl0>   interaction start
static constexpr uint32_t TOK_CTRL1   = 8;   // <ctrl1>   reasoning start
static constexpr uint32_t TOK_CTRL2   = 9;   // <ctrl2>   reasoning end
static constexpr uint32_t TOK_CTRL3   = 10;  // <ctrl3>   tool call start
static constexpr uint32_t TOK_CTRL4   = 11;  // <ctrl4>   tool call end
static constexpr uint32_t TOK_CTRL100 = 248; // <ctrl100> interaction end (EOS)

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    // Raw JSON tool calls for assistant history: each is {"name":..., "arguments":...}
    std::vector<std::string> tool_calls_json;
};

class ErgoTokenizer {
public:
    bool load(const std::string& model_file) {
        auto st = sp_.Load(model_file);
        if (!st.ok()) {
            fprintf(stderr, "[tokenizer] Failed to load %s: %s\n", model_file.c_str(), st.ToString().c_str());
            return false;
        }
        return true;
    }

    std::vector<uint32_t> encode_text(const std::string& text) const {
        static constexpr size_t LRU_CAP = 256;
        static constexpr size_t MAX_CACHE_BYTES = 262144;
        if (!text.empty() && text.size() <= MAX_CACHE_BYTES) {
            std::lock_guard<std::mutex> lk(lru_mu_);
            auto it = lru_map_.find(text);
            if (it != lru_map_.end()) {
                lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
                return it->second->second;
            }
        }
        std::vector<int> ids;
        auto st = sp_.Encode(text, &ids);
        (void)st;
        std::vector<uint32_t> out(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) out[i] = (uint32_t)ids[i];
        if (!text.empty() && text.size() <= MAX_CACHE_BYTES) {
            std::lock_guard<std::mutex> lk(lru_mu_);
            auto it = lru_map_.find(text);
            if (it == lru_map_.end()) {
                if (lru_list_.size() >= LRU_CAP) {
                    lru_map_.erase(lru_list_.back().first);
                    lru_list_.pop_back();
                }
                lru_list_.emplace_front(text, out);
                lru_map_[lru_list_.front().first] = lru_list_.begin();
            }
        }
        return out;
    }

    // Decode a sequence of non-control token IDs into UTF-8 text.
    std::string decode_ids(const std::vector<uint32_t>& ids) const {
        std::vector<int> tmp;
        tmp.reserve(ids.size());
        for (uint32_t id : ids) {
            if (!sp_.IsControl((int)id)) tmp.push_back((int)id);
        }
        std::string out;
        auto st = sp_.Decode(tmp, &out);
        (void)st;
        return out;
    }

    // Incremental UTF-8 safe decoding of a single token (handles SentencePiece ▁ and byte fallback).
    // For exact streaming without losing multi-byte UTF-8 or leading spaces, track accumulated token
    // IDs per segment and emit the delta of decode_ids(seg_ids).
    std::string piece(uint32_t id) const {
        return sp_.IdToPiece((int)id);
    }

    bool is_eos(uint32_t id) const {
        return id == TOK_EOS || id == TOK_CTRL100;
    }

    // Exact Ergo chat template (mirrors chat_template.jinja in Amazon-FMR/Ergo).
    // tools_json_block: optional pre-formatted "\nThe tool definition is:\n\n```json\n[...]\n```"
    std::vector<uint32_t> apply_chat_template(
        const std::vector<ChatMessage>& messages,
        const std::string& tools_json_block = "",
        bool add_generation_prompt = true
    ) const {
        static const std::string DEFAULT_SYS =
            "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. "
            "Do not present yourself as a real human being; act as a helpful assistant.";

        std::vector<uint32_t> out;
        auto append_text = [&](const std::string& s) {
            if (s.empty()) return;
            auto v = encode_text(s);
            out.insert(out.end(), v.begin(), v.end());
        };

        auto role_label = [](const std::string& r) -> std::string {
            if (r == "system" || r == "developer") return "System";
            if (r == "user") return "User";
            if (r == "assistant") return "Assistant";
            if (r == "tool" || r == "function") return "CodeExecutor";
            return "";
        };

        bool has_sys = (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer"));
        bool started = false;
        bool tools_pending = !tools_json_block.empty();

        auto emit_turn = [&](const ChatMessage& m) {
            std::string lbl = role_label(m.role);
            if (lbl.empty()) return;
            if (started) append_text("\n" + lbl);
            else append_text(lbl);
            started = true;
            out.push_back(TOK_CTRL0);

            if (m.role == "assistant") {
                out.push_back(TOK_CTRL1);
                append_text(m.reasoning_content);
                out.push_back(TOK_CTRL2);
                append_text(m.content);
                for (const auto& tc : m.tool_calls_json) {
                    out.push_back(TOK_CTRL3);
                    append_text(tc);
                    out.push_back(TOK_CTRL4);
                }
            } else {
                append_text(m.content);
                if (lbl == "System" && tools_pending) {
                    append_text(tools_json_block);
                    tools_pending = false;
                }
            }
            out.push_back(TOK_CTRL100);
        };

        if (!has_sys) {
            ChatMessage sys_msg;
            sys_msg.role = "system";
            sys_msg.content = DEFAULT_SYS;
            emit_turn(sys_msg);
        }
        for (const auto& m : messages) {
            emit_turn(m);
        }
        if (add_generation_prompt) {
            append_text(started ? "\nAssistant" : "Assistant");
            out.push_back(TOK_CTRL0);
            out.push_back(TOK_CTRL1);
        }
        return out;
    }

private:
    sentencepiece::SentencePieceProcessor sp_;
    mutable std::mutex lru_mu_;
    mutable std::list<std::pair<std::string, std::vector<uint32_t>>> lru_list_;
    mutable std::unordered_map<std::string, std::list<std::pair<std::string, std::vector<uint32_t>>>::iterator> lru_map_;
};

// Streaming state machine matching vLLM's ErgoParser (vllm/parser/ergo.py):
// Prompt ends with Assistant<ctrl0><ctrl1>, so initial state is REASONING.
//   <ctrl2> -> CONTENT
//   <ctrl1> in CONTENT -> REASONING
//   <ctrl3> in CONTENT -> TOOL_ARGS (accumulates JSON until <ctrl4> -> CONTENT)
class ErgoStreamParser {
public:
    enum class State { REASONING, CONTENT, TOOL_ARGS };

    struct Delta {
        std::string reasoning;
        std::string content;
        std::string completed_tool_json; // non-empty when <ctrl4> closes a tool call
    };

    explicit ErgoStreamParser(const ErgoTokenizer& tok) : tok_(tok) {}

    Delta push_token(uint32_t id) {
        Delta d;
        if (id == TOK_EOS || id == TOK_CTRL100 || id == TOK_CTRL0) return d;

        if (id == TOK_CTRL2) {
            if (state_ == State::REASONING) {
                state_ = State::CONTENT;
                seg_ids_.clear();
                emitted_len_ = 0;
            }
            return d;
        }
        if (id == TOK_CTRL1) {
            if (state_ == State::CONTENT) {
                state_ = State::REASONING;
                seg_ids_.clear();
                emitted_len_ = 0;
            }
            return d;
        }
        if (id == TOK_CTRL3) {
            if (state_ == State::CONTENT) {
                state_ = State::TOOL_ARGS;
                tool_ids_.clear();
            }
            return d;
        }
        if (id == TOK_CTRL4) {
            if (state_ == State::TOOL_ARGS) {
                d.completed_tool_json = tok_.decode_ids(tool_ids_);
                tool_ids_.clear();
                state_ = State::CONTENT;
                seg_ids_.clear();
                emitted_len_ = 0;
            }
            return d;
        }

        if (state_ == State::TOOL_ARGS) {
            tool_ids_.push_back(id);
            return d;
        }

        seg_ids_.push_back(id);
        std::string full = tok_.decode_ids(seg_ids_);
        // Hold back trailing incomplete UTF-8 sequences (or replacement char U+FFFD)
        size_t safe_len = full.size();
        if (safe_len >= 3 && (uint8_t)full[safe_len - 3] == 0xEF &&
            (uint8_t)full[safe_len - 2] == 0xBF && (uint8_t)full[safe_len - 1] == 0xBD) {
            safe_len -= 3;
        }
        if (safe_len > emitted_len_) {
            std::string piece = full.substr(emitted_len_, safe_len - emitted_len_);
            emitted_len_ = safe_len;
            if (state_ == State::REASONING) d.reasoning = std::move(piece);
            else d.content = std::move(piece);
        }
        return d;
    }

private:
    const ErgoTokenizer& tok_;
    State state_ = State::REASONING;
    std::vector<uint32_t> seg_ids_;
    size_t emitted_len_ = 0;
    std::vector<uint32_t> tool_ids_;
};

} // namespace ergo
