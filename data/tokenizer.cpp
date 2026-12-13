#include "tokenizer.hpp"
#include "../memory/mmap.hpp"
#include <stdexcept>
#include <set>
#include <fstream>

namespace osmium {

CharTokenizer::CharTokenizer(const std::string& text) {
    std::set<char> chars(text.begin(), text.end());
    id_to_char_.assign(chars.begin(), chars.end());
    for (std::size_t i = 0; i < id_to_char_.size(); ++i) {
        char_to_id_[id_to_char_[i]] = static_cast<int>(i);
    }
}

int CharTokenizer::encode_char(char c) const {
    auto it = char_to_id_.find(c);
    if (it == char_to_id_.end()) throw std::runtime_error("CharTokenizer: unknown char");
    return it->second;
}

std::vector<int> CharTokenizer::encode(const std::string& text) const {
    std::vector<int> out;
    out.reserve(text.size());
    for (char c : text) {
        out.push_back(encode_char(c));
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

struct StreamingTextDataLoader::MMapHolder {
    MMapFile mmap;
    std::vector<char> fallback; // used only if mmap fails
    bool use_mmap = false;
};

StreamingTextDataLoader::~StreamingTextDataLoader() {
    delete mmap_;
    mmap_ = nullptr;
}

static std::vector<char> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("StreamingTextDataLoader: cannot open file: " + path);
    f.seekg(0, std::ios::end);
    std::streamoff n = f.tellg();
    if (n < 0) throw std::runtime_error("StreamingTextDataLoader: cannot stat file: " + path);
    f.seekg(0, std::ios::beg);
    std::vector<char> buf(static_cast<std::size_t>(n));
    if (n > 0) f.read(buf.data(), n);
    if (!f) throw std::runtime_error("StreamingTextDataLoader: cannot read file: " + path);
    return buf;
}

StreamingTextDataLoader::StreamingTextDataLoader(const std::string& path,
                                                 const CharTokenizer& tok,
                                                 std::size_t seq_len,
                                                 std::size_t batch_size,
                                                 std::size_t start_offset,
                                                 std::size_t end_offset)
    : tok_(&tok), path_(path), seq_len_(seq_len), batch_size_(batch_size), start_(start_offset), end_(end_offset), pos_(0) {
    if (seq_len_ == 0 || batch_size_ == 0) throw std::runtime_error("StreamingTextDataLoader: invalid args");
    mmap_ = new MMapHolder();
    if (mmap_->mmap.open_read(path)) {
        mmap_->use_mmap = true;
    } else {
        // fallback: read into memory (less ideal but functional)
        mmap_->fallback = read_file_bytes(path);
        mmap_->use_mmap = false;
    }
    std::size_t file_size = mmap_->use_mmap ? mmap_->mmap.size() : mmap_->fallback.size();
    if (start_ > file_size) throw std::runtime_error("StreamingTextDataLoader: start_offset past EOF");
    if (end_ == 0 || end_ > file_size) end_ = file_size;
    if (end_ < start_) throw std::runtime_error("StreamingTextDataLoader: end_offset < start_offset");
}

const char* StreamingTextDataLoader::data_ptr() const {
    if (!mmap_) return nullptr;
    if (mmap_->use_mmap) return reinterpret_cast<const char*>(mmap_->mmap.data());
    return mmap_->fallback.data();
}

std::size_t StreamingTextDataLoader::total_tokens() const {
    return end_ - start_;
}

int StreamingTextDataLoader::encode_at(std::size_t i) const {
    // i is relative to start_
    std::size_t abs_i = start_ + i;
    if (abs_i >= end_) throw std::runtime_error("StreamingTextDataLoader: encode_at out of range");
    char c = data_ptr()[abs_i];
    return tok_->encode_char(c);
}

bool StreamingTextDataLoader::has_next() const {
    std::size_t need = batch_size_ * seq_len_ + 1;
    std::size_t avail = (end_ > start_ + pos_) ? (end_ - (start_ + pos_)) : 0;
    return avail >= need;
}

TextBatch StreamingTextDataLoader::next() {
    if (!has_next()) throw std::runtime_error("StreamingTextDataLoader: no next batch");
    TextBatch b;
    b.batch = batch_size_;
    b.seq_len = seq_len_;
    b.input.resize(batch_size_ * seq_len_);
    b.target.resize(batch_size_ * seq_len_);
    for (std::size_t bi = 0; bi < batch_size_; ++bi) {
        for (std::size_t t = 0; t < seq_len_; ++t) {
            std::size_t src = pos_ + bi * seq_len_ + t;
            b.input[bi * seq_len_ + t] = encode_at(src);
            b.target[bi * seq_len_ + t] = encode_at(src + 1);
        }
    }
    pos_ += batch_size_ * seq_len_;
    return b;
}

void StreamingTextDataLoader::reset() { pos_ = 0; }

void StreamingTextDataLoader::seek(std::size_t pos) {
    if (start_ + pos > end_) throw std::runtime_error("StreamingTextDataLoader: seek out of range");
    pos_ = pos;
}

std::size_t StreamingTextDataLoader::num_batches() const {
    std::size_t tokens = total_tokens();
    std::size_t need = batch_size_ * seq_len_ + 1;
    if (tokens < need) return 0;
    return (tokens - 1) / (batch_size_ * seq_len_);
}

} // namespace osmium
