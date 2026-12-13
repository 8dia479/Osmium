#include "test_common.hpp"
#include "../data/tokenizer.hpp"
#include <iostream>

using namespace osmium;

OSMIUM_TEST(char_tokenizer_roundtrip) {
    CharTokenizer tok("hello world");
    auto ids = tok.encode("hello");
    auto s = tok.decode(ids);
    CHECK(s == "hello");
    CHECK(tok.vocab_size() > 0);
}

OSMIUM_TEST(dataloader_batches) {
    // tokens 0..9
    std::vector<int> tokens = {0,1,2,3,4,5,6,7,8,9};
    TextDataLoader dl(tokens, 4, 1);
    CHECK(dl.has_next());
    auto b = dl.next();
    CHECK(b.input.size() == 4);
    CHECK(b.target.size() == 4);
    CHECK(b.input[0] == 0);
    CHECK(b.target[0] == 1);
    CHECK(b.target[3] == 4);
}

int main(){ return osmium_test::run_all("test_data"); }
