#include "test_common.hpp"
#include "../data/tokenizer.hpp"
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace osmium;

static std::string make_corpus_file(const std::string& path) {
    std::string text;
    for (int i=0;i<200;++i) text += "osmium streaming data loader test. ";
    std::ofstream f(path, std::ios::binary);
    f << text;
    return text;
}

OSMIUM_TEST(streaming_loader_matches_inmemory) {
    const std::string path = "/tmp/osmium_stream_corpus.txt";
    std::string text = make_corpus_file(path);
    CharTokenizer tok(text);
    auto ids = tok.encode(text);

    TextDataLoader mem(ids, 8, 2);
    StreamingTextDataLoader stream(path, tok, 8, 2);

    CHECK(stream.total_tokens() == text.size());
    CHECK(stream.num_batches() == mem.num_batches());

    int batches = 0;
    while (mem.has_next() && stream.has_next()) {
        auto a = mem.next();
        auto b = stream.next();
        CHECK(a.input.size() == b.input.size());
        CHECK(a.target.size() == b.target.size());
        for (size_t i=0;i<a.input.size();++i) CHECK(a.input[i] == b.input[i]);
        for (size_t i=0;i<a.target.size();++i) CHECK(a.target[i] == b.target[i]);
        batches++;
    }
    CHECK(!mem.has_next());
    CHECK(!stream.has_next());
    CHECK(batches > 0);
    std::cout << "  batches=" << batches << " total_tokens=" << stream.total_tokens() << "\n";
    std::remove(path.c_str());
}

OSMIUM_TEST(streaming_loader_train_val_split_and_seek) {
    const std::string path = "/tmp/osmium_stream_split.txt";
    std::string text = make_corpus_file(path);
    CharTokenizer tok(text);
    std::size_t split = text.size() * 8 / 10;

    StreamingTextDataLoader train(path, tok, 8, 1, 0, split);
    StreamingTextDataLoader val(path, tok, 8, 1, split, text.size());
    CHECK(train.end_offset() == split);
    CHECK(val.start_offset() == split);
    CHECK(train.total_tokens() + val.total_tokens() == text.size());
    CHECK(train.has_next());
    CHECK(val.has_next());

    // seek/reset works
    auto b1 = train.next();
    std::size_t pos = train.tell();
    CHECK(pos > 0);
    auto b2 = train.next();
    train.seek(pos);
    auto b2b = train.next();
    CHECK(b2.input == b2b.input);

    // validation is disjoint (starts at split)
    val.reset();
    auto vb = val.next();
    CHECK(vb.input.size() == 8);
    std::remove(path.c_str());
}

int main() { return osmium_test::run_all("test_streaming_loader"); }
