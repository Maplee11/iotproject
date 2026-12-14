// Minimal C ABI for Python. The driver owns one CPU context per process.
#define COURSE_LIBRARY
#include "main.cpp"
#include <memory>
static unique_ptr<Engine> eng;
static int max_threads;
static string error_msg;
template<class F> static int64_t safe(F fn) {
    try { return fn(); }
    catch (const exception &e) { error_msg=e.what(); return -1; }
    catch (...) { error_msg="unknown backend error"; return -1; }
}
extern "C" {
const char * cpu_error() { return error_msg.c_str(); }
int64_t cpu_start(const char *path, int threads) {
    return safe([&](){
        check(!eng && threads>0,"invalid initialization");
        llama_backend_init();
        eng=make_unique<Engine>(path,threads);
        max_threads=threads;
        eng->feed(eng->encode("Warmup",true),0);
        eng->greedy();
        eng->clear();
        return 0;
    });
}
void cpu_close() { eng.reset(); llama_backend_free(); }
int64_t cpu_encode(const char *text, int bos, int32_t *dst) {
    return safe([&](){
        auto ids=eng->encode(text,bos!=0);
        copy(ids.begin(),ids.end(),dst);
        return ids.size();
    });
}
int64_t cpu_feed(const int32_t *ids,int n,int pos) {
    return safe([&](){
        check(n>0 && pos>=0 && n<=4096-pos,"context");
        eng->feed(Tokens(ids,ids+n),pos);
        return eng->greedy();
    });
}
// For speculative decoding: process a candidate run and collect a prediction
// after each position. Restoring the accepted prefix is the caller's job.
int64_t cpu_predict_many(const int32_t *ids,int n,int pos,int32_t *dst) {
    return safe([&](){
        check(n>0 && n<=512 && pos>=0 && pos<=4096-n,"invalid candidate run");
        llama_batch_ext_clear(eng->batch);
        for (int i=0;i<n;i++) {
            check(ids[i]>=0 && ids[i]<llama_vocab_n_tokens(eng->vocab),"invalid token");
            int idx=llama_batch_ext_add_token(eng->batch,0,ids[i]);
            llama_pos p=pos+i;
            check(idx>=0 && llama_batch_ext_set_pos(eng->batch,idx,&p),"position");
            check(llama_batch_ext_set_output_logits(eng->batch,idx,true),"output");
        }
        check(llama_process(eng->ctx,LLAMA_PROCESS_TYPE_DECODE,eng->batch)==0,"decode");
        for (int i=0;i<n;i++) {
            float *a=llama_get_logits_ith(eng->ctx,i);
            check(a,"logits");
            dst[i]=max_element(a,a+llama_vocab_n_tokens(eng->vocab))-a;
        }
        return 0;
    });
}
int64_t cpu_eog(int32_t id) { return llama_vocab_is_eog(eng->vocab,id); }
int64_t cpu_size() { return llama_state_seq_get_size(eng->ctx,0); }
int64_t cpu_save(uint8_t *dst,size_t n) {
    return safe([&](){
        check(n>0 && llama_state_seq_get_data(eng->ctx,dst,n,0)==n,"save");
        return 0;
    });
}
int64_t cpu_restore(const uint8_t *src,size_t n,int pos) {
    return safe([&](){
        check(n>0 && llama_state_seq_set_data(eng->ctx,src,n,0)==n,"restore");
        check(llama_memory_seq_pos_max(llama_get_memory(eng->ctx),0)==pos-1,"position");
        return 0;
    });
}
int64_t cpu_clear() { eng->clear(); return 0; }
int64_t cpu_threads(int gen,int pre) {
    return safe([&](){
        check(gen>0 && gen<=max_threads && pre>0 && pre<=max_threads,"threads out of range");
        llama_set_n_threads(eng->ctx,gen,pre);
        return 0;
    });
}
}
