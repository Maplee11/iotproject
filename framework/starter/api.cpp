// Python 通过这些函数调用同一套 CPU 推理代码。每个进程只持有一个模型上下文。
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
        eng->warmup();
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
        eng->feed_tokens(ids,n,pos);
        return eng->greedy();
    });
}
// 验证候选串时，逐位置取出预测。请在调用后自行恢复到确认接受的前缀。
int64_t cpu_predict_many(const int32_t *ids,int n,int pos,int32_t *dst) {
    return safe([&](){
        check(n>0 && n<=Engine::chunk_size && pos>=0 && pos<=4096-n,"invalid candidate run");
        for (int i=0;i<n;i++)
            check(ids[i]>=0 && ids[i]<llama_vocab_n_tokens(eng->vocab),"invalid token");
        eng->process_chunk(ids,n,pos,true);
        for (int i=0;i<n;i++) dst[i]=eng->greedy_at(i);
        return 0;
    });
}
int64_t cpu_eog(int32_t id) { return llama_vocab_is_eog(eng->vocab,id); }
int64_t cpu_size() { return llama_state_seq_get_size(eng->ctx,0); }
int64_t cpu_save(uint8_t *dst,size_t n) {
    return safe([&](){
        save_snapshot(eng->ctx,dst,n);
        return 0;
    });
}
int64_t cpu_restore(const uint8_t *src,size_t n,int pos) {
    return safe([&](){
        restore_snapshot(eng->ctx,src,n,pos);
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
