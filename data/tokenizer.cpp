#include "tokenizer.hpp"
#include <stdexcept>
#include <set>

namespace osmium {

CharTokenizer::CharTokenizer(const std::string& text) {
    std::set<char> chars(text.begin(), text.end());
    id_to_char_.assign(chars.begin(), chars.end());
    for (std::size_t i = 0; i < id_to_char_.size(); ++i) {
        char_to_id_[id_to_char_[i]] = static_cast<int>(i);
    }
}

std::vector<int> CharTokenizer::encode(const std::string& text) const {
    std::vector<int> out;
    out.reserve(text.size());
    for (char c : text) {
        auto it = char_to_id_.find(c);
        if (it == char_to_id_.end()) throw std::runtime_error("CharTokenizer: unknown char");
        out.push_back(it->second);
    }
    return out;
}

std::string CharTokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    out.reserve(ids.size());
    for (int id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= id_to_char_.size()) throw std::runtime_error("CharTokenizer: bad id");
        out.push_back(id_to_char_[static_cast<std::size_t>(id)]);
    }
    return out;
}

TextDataLoader::TextDataLoader(std::vector<int> tokens, std::size_t seq_len, std::size_t batch_size)
    : tokens_(std::move(tokens)), seq_len_(seq_len), batch_size_(batch_size) {
    if (seq_len_ == 0 || batch_size_ == 0) throw std::runtime_error("TextDataLoader: invalid args");
}

bool TextDataLoader::has_next() const {
    // need seq_len+1 tokens per sequence
    std::size_t need = batch_size_ * seq_len_ + 1;
    return pos_ + need <= tokens_.size();
}

TextBatch TextDataLoader::next() {
    if (!has_next()) throw std::runtime_error("TextDataLoader: no next batch");
    TextBatch b;
    b.batch = batch_size_;
    b.seq_len = seq_len_;
    b.input.resize(batch_size_ * seq_len_);
    b.target.resize(batch_size_ * seq_len_);
    for (std::size_t bi = 0; bi < batch_size_; ++bi) {
        for (std::size_t t = 0; t < seq_len_; ++t) {
            std::size_t src = pos_ + bi * seq_len_ + t;
            b.input[bi * seq_len_ + t] = tokens_[src];
            b.target[bi * seq_len_ + t] = tokens_[src + 1];
        }
    }
    pos_ += batch_size_ * seq_len_;
    return b;
}

void TextDataLoader::reset() { pos_ = 0; }

std::size_t TextDataLoader::num_batches() const {
    std::size_t need = batch_size_ * seq_len_ + 1;
    if (tokens_.size() < need) return 0;
    return (tokens_.size() - 1) / (batch_size_ * seq_len_);
}

} // namespace osmium
