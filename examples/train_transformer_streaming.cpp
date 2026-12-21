#include "../architecture/arch_compare.hpp"
#include "../core/ops.hpp"
#include "../training/checkpoint.hpp"
#include "../training/optimizer.hpp"
#include "../data/tokenizer.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace osmium;

static std::string read_text(const std::string& path) {
    std::ifstream in(path,std::ios::binary);
    return in?std::string((std::istreambuf_iterator<char>(in)),{}):std::string{};
}
static std::string fingerprint(const std::string& text) {
    uint64_t h=1469598103934665603ull;
    for(unsigned char c:text){h^=c;h*=1099511628211ull;}
    std::ostringstream out;out<<"fnv1a64:"<<std::hex<<std::setw(16)<<std::setfill('0')<<h;
    return out.str();
}
static std::string default_corpus() {
    std::string out;
    const char* lines[]={
        "the small transformer reads tokens from a file.\n",
        "causal attention looks only at previous positions.\n",
        "checkpoints preserve weights and optimizer state.\n",
        "memory measurements must include saved activations.\n",
        "this local text is a pipeline smoke test only.\n"};
    for(int i=0;i<300;++i)out+=lines[i%5];
    return out;
}
template<class Model>
static float validation_loss(Model& model,StreamingTextDataLoader& loader) {
    NoGradGuard no_grad;
    loader.reset();double total=0.0;std::size_t batches=0;
    while(loader.has_next()&&batches<32) {
        TextBatch b=loader.next();
        std::vector<int> input(b.input.begin(),b.input.begin()+b.seq_len);
        std::vector<int> target(b.target.begin(),b.target.begin()+b.seq_len);
        Tensor loss=ops::cross_entropy_indices(model.forward_tokens(input),target);
        total+=loss.data()[0];++batches;
    }
    return batches?static_cast<float>(total/batches):0.0f;
}

int main(int argc,char** argv) {
    std::string corpus_path="/tmp/osmium_transformer_corpus.txt";
    std::string checkpoint_path="/tmp/osmium_transformer_stream.ckpt";
    std::size_t steps=20,seq_len=32;
    bool resume=false;
    for(int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="--corpus"&&i+1<argc)corpus_path=argv[++i];
        else if(arg=="--checkpoint"&&i+1<argc)checkpoint_path=argv[++i];
        else if(arg=="--steps"&&i+1<argc)steps=static_cast<std::size_t>(std::stoull(argv[++i]));
        else if(arg=="--seq-len"&&i+1<argc)seq_len=static_cast<std::size_t>(std::stoull(argv[++i]));
        else if(arg=="--resume")resume=true;
        else {std::cerr<<"usage: "<<argv[0]<<" [--corpus PATH] [--checkpoint PATH] [--steps N] [--seq-len N] [--resume]\n";return 2;}
    }
    if(steps==0||seq_len==0){std::cerr<<"steps and seq-len must be positive\n";return 2;}
    if(read_text(corpus_path).empty()) {
        std::ofstream out(corpus_path,std::ios::binary);
        if(!out){std::cerr<<"cannot create corpus: "<<corpus_path<<"\n";return 2;}
        out<<default_corpus();
    }
    const std::string text=read_text(corpus_path);
    if(text.size()<seq_len*4){std::cerr<<"corpus too small for requested sequence length\n";return 2;}
    CharTokenizer tokenizer(text);
    const std::size_t split=text.size()*9/10;
    StreamingTextDataLoader train_loader(corpus_path,tokenizer,seq_len,1,0,split);
    StreamingTextDataLoader val_loader(corpus_path,tokenizer,seq_len,1,split,text.size());

    ArchConfig cfg;cfg.vocab_size=tokenizer.vocab_size();cfg.dim=64;cfg.hidden_dim=128;
    cfg.num_layers=2;cfg.seq_len=seq_len;cfg.num_heads=4;cfg.activation_checkpointing=true;
    TransformerLiteModel model(cfg,42);
    auto params=model.parameters();AdamWOptimizer optimizer(params,0.002f);
    TrainingResumeState state;
    state.dataset_identity=fingerprint(text);
    state.data_ordering="sequential-byte-stream-v1";
    state.training_config="TransformerLite-v1,dim=64,hidden=128,layers=2,heads=4,checkpointing=1,seq="+std::to_string(seq_len)+",batch=1,AdamW,lr=0.002,seed=42";
    const TrainingResumeRequirements requirements{state.dataset_identity,state.data_ordering,state.training_config};
    std::size_t start_step=0;
    if(resume) {
        CheckpointMeta meta;TrainingResumeState restored;
        if(!load_training_checkpoint_v3(checkpoint_path,params,optimizer,nullptr,restored,&meta,&requirements)) {
            std::cerr<<"resume failed: missing, invalid, or incompatible checkpoint\n";return 3;
        }
        if(restored.data_cursor>train_loader.total_tokens()) {std::cerr<<"resume failed: cursor beyond training split\n";return 3;}
        state=std::move(restored);start_step=state.global_step;train_loader.seek(state.data_cursor);
        std::cout<<"resumed_step="<<start_step<<" epoch="<<state.epoch<<" cursor="<<state.data_cursor<<"\n";
    }

    std::cout<<"TransformerLite streaming CPU run: vocab="<<cfg.vocab_size<<" params="<<transformer_lite_parameter_count(cfg)
             <<" seq_len="<<seq_len<<" layers="<<cfg.num_layers<<" heads="<<cfg.num_heads
             <<" activation_checkpointing=on train_tokens="<<train_loader.total_tokens()<<" val_tokens="<<val_loader.total_tokens()<<"\n";
    float train_loss=0.0f;
    for(std::size_t local=0;local<steps;++local) {
        if(!train_loader.has_next()){train_loader.reset();++state.epoch;}
        TextBatch batch=train_loader.next();
        std::vector<int> input(batch.input.begin(),batch.input.begin()+batch.seq_len);
        std::vector<int> target(batch.target.begin(),batch.target.begin()+batch.seq_len);
        optimizer.zero_grad();
        Tensor loss=ops::cross_entropy_indices(model.forward_tokens(input),target);
        train_loss=loss.data()[0];loss.backward();optimizer.step();
        state.global_step=start_step+local+1;
        state.data_cursor=train_loader.tell();
        if(state.global_step%10==0||local+1==steps) {
            const float val=validation_loss(model,val_loader);
            std::cout<<"step="<<state.global_step<<" train_ce="<<train_loss<<" val_ce="<<val
                     <<" cursor="<<state.data_cursor<<" epoch="<<state.epoch<<"\n";
            if(!save_training_checkpoint_v3(checkpoint_path,params,optimizer,nullptr,state,val)) {
                std::cerr<<"checkpoint save failed\n";return 4;
            }
        }
    }
    std::cout<<"saved_checkpoint="<<checkpoint_path<<" final_step="<<state.global_step
             <<" last_train_ce="<<train_loss<<"\n"
             <<"NOTE: repeated local corpus is a training/resume integration smoke, not language-quality or GPU evidence.\n";
    return 0;
}
