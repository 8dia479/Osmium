#pragma once
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdint>

namespace osmium {

class CharTokenizer {
public:
    CharTokenizer() = default;
    explicit CharTokenizer(const std::string& text);

    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& ids) const;
    int encode_char(char c) const;
    std::size_t vocab_size() const { return id_to_char_.size(); }

    int bos_id() const { return -1; }
    int eos_id() const { return -1; }

private:
    std::unordered_map<char, int> char_to_id_;
    std::vector<char> id_to_char_;
};

struct TextBatch {
    std::vector<int> input;  // flattened (B*T)
    std::vector<int> target; // flattened (B*T)
    std::size_t batch = 0;
    std::size_t seq_len = 0;
};

class TextDataLoader {
public:
    TextDataLoader(std::vector<int> tokens, std::size_t seq_len, std::size_t batch_size);
    bool has_next() const;
    TextBatch next();
    void reset();
    std::size_t num_batches() const;

private:
    std::vector<int> tokens_;
    std::size_t seq_len_;
    std::size_t batch_size_;
    std::size_t pos_ = 0;
};

// File-backed streaming loader (mmap). Does not materialize all tokens as a vector<int>.
// Reads chars from mapped file and encodes via CharTokenizer on the fly.
// Bounded heap usage: only current batch buffers (+ OS page cache for mmap).
class StreamingTextDataLoader {
public:
    StreamingTextDataLoader(const std::string& path,
                            const CharTokenizer& tok,
                            std::size_t seq_len,
                            std::size_t batch_size,
                            std::size_t start_offset = 0,
                            std::size_t end_offset = 0); // 0 means EOF
    ~StreamingTextDataLoader();
    StreamingTextDataLoader(const StreamingTextDataLoader&) = delete;
    StreamingTextDataLoader& operator=(const StreamingTextDataLoader&) = delete;

    bool has_next() const;
    TextBatch next();
    void reset();
    std::size_t num_batches() const;
    std::size_t tell() const { return pos_; }
    void seek(std::size_t pos);
    std::size_t total_tokens() const;
    std::size_t start_offset() const { return start_; }
    std::size_t end_offset() const { return end_; }

private:
    int encode_at(std::size_t i) const;
    const char* data_ptr() const;

    const CharTokenizer* tok_ = nullptr;
    std::string path_;
    std::size_t seq_len_ = 0;
    std::size_t batch_size_ = 0;
    std::size_t start_ = 0;
    std::size_t end_ = 0;
    std::size_t pos_ = 0; // cursor relative to start_
    // mmap handle is owned via pointer to avoid header dependency; impl uses MMapFile.
    struct MMapHolder;
    MMapHolder* mmap_ = nullptr;
};

} // namespace osmium
