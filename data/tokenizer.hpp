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

} // namespace osmium
