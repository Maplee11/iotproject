// 我们用同一模型逐轮执行请求，按字节限制缓存。请在 solution/native.hpp 中实现 infer。
#include "llama.h"
#include <algorithm>
#include <iostream>
#include <functional>
#include <type_traits>
#include <list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Tokens = vector<llama_token>;
using EmitToken = function<void(llama_token)>;

void check(bool ok, const char *why) {
    if (!ok) throw runtime_error(why);
}
static void save_snapshot(llama_context *ctx, uint8_t *dst, size_t n) {
    check(n>0 && llama_state_seq_get_data(ctx,dst,n,0)==n,"save");
}
static void restore_snapshot(llama_context *ctx, const uint8_t *src, size_t n, int pos) {
    check(n>0 && llama_state_seq_set_data(ctx,src,n,0)==n,"restore");
    check(llama_memory_seq_pos_max(llama_get_memory(ctx),0)==pos-1,"position");
}
struct Request {
    int id, task, turn, limit;
    string prefix, suffix;
};
struct Snapshot {
    Tokens key;
    vector<uint8_t> data;
};
struct Cache {
    size_t cap, live=0, peak=0, largest=0;
    list<Snapshot> items;
    bool restore(llama_context *ctx, const Tokens &key) {
        for (auto i=items.begin(); i!=items.end(); ++i) {
            if (i->key!=key) continue;
            auto &b=i->data;
            restore_snapshot(ctx,b.data(),b.size(),key.size());
            items.splice(items.begin(),items,i);
            return true;
        }
        return false;
    }
    void reserve(size_t n) {
        check(live<=cap && n<=cap-live,"cache budget exceeded");
        live+=n;
        peak=max(peak,live);
    }
    void release(size_t n) {
        check(n<=live,"invalid cache release");
        live-=n;
    }
    void insert(llama_context *ctx, const Tokens &key) {
        const size_t n=llama_state_seq_get_size(ctx,0);
        check(n>0,"snapshot size");
        largest=max(largest,n);
        if (n>cap) return;
        while (live>cap-n) {
            if (items.empty()) return;
            release(items.back().data.size());
            items.pop_back();
        }
        reserve(n);
        items.push_front({key,vector<uint8_t>(n)});
        save_snapshot(ctx,items.front().data.data(),n);
    }
};
struct Engine {
    static constexpr int chunk_size=512;
    llama_model *model;
    const llama_vocab *vocab;
    llama_context *ctx;
    llama_batch_ext *batch;
    Engine(const char *path,int threads) {
        auto m=llama_model_default_params();
        m.n_gpu_layers=0;
        model=llama_model_load_from_file(path,m);
        check(model,"load");
        vocab=llama_model_get_vocab(model);
        auto c=llama_context_default_params();
        c.n_threads=c.n_threads_batch=threads;
        c.n_ctx=4096;
        // 每次只处理一条序列。chunk_size 限制同一条序列中每次前向计算的 token 数。
        c.n_seq_max=1;
        c.n_batch=c.n_ubatch=chunk_size;
        ctx=llama_init_from_model(model,c);
        check(ctx,"init");
        batch=llama_batch_ext_init(ctx);
        check(batch,"batch");
    }
    ~Engine(){
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
    }
    Tokens encode(const string &s,bool bos) {
        int n=-llama_tokenize(vocab,s.data(),s.size(),nullptr,0,bos,false);
        check(n>0 && n<4096,"length");
        Tokens ids(n);
        check(llama_tokenize(vocab,s.data(),s.size(),ids.data(),n,bos,false)==n,"tokenize");
        return ids;
    }
    void clear(){ llama_memory_clear(llama_get_memory(ctx),true); }
    void process_chunk(const llama_token *ids, int n, int pos, bool all_logits) {
        llama_batch_ext_clear(batch);
        for (int i=0;i<n;i++) {
            int idx=llama_batch_ext_add_token(batch,0,ids[i]);
            llama_pos p=pos+i;
            check(idx>=0 && llama_batch_ext_set_pos(batch,idx,&p),"batch position");
            if (all_logits || i==n-1)
                check(llama_batch_ext_set_output_logits(batch,idx,true),"logits flag");
        }
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"decode");
    }
    void feed_tokens(const llama_token *ids, int n, int pos) {
        for (int start=0; start<n; start+=chunk_size)
            process_chunk(ids+start,min(chunk_size,n-start),pos+start,false);
    }
    void feed(const Tokens &ids, int pos) {
        feed_tokens(ids.data(),ids.size(),pos);
    }
    llama_token greedy_at(int index) {
        float *a=llama_get_logits_ith(ctx,index);
        check(a,"logits");
        return max_element(a,a+llama_vocab_n_tokens(vocab))-a;
    }
    llama_token greedy() { return greedy_at(-1); }
    void warmup() {
        feed(encode("Warmup",true),0);
        greedy();
        clear();
    }
    // 命中时还原快照。未命中时，学生可以只替换这一段预填充与存档逻辑。
    using OnMiss = void (*)(Engine &, Cache &, const Request &, const Tokens &, const Tokens &, bool);
    static void default_miss(Engine &engine, Cache &cache, const Request &,
                             const Tokens &prefix, const Tokens &suffix, bool probe) {
        engine.feed(prefix,0);
        if (cache.cap || probe) cache.insert(engine.ctx,prefix);
        engine.feed(suffix,prefix.size());
    }
    size_t infer(const Request &r, Cache &cache, bool probe, const EmitToken &emit_token,
                 OnMiss on_miss=default_miss) {
        Tokens p=encode(r.prefix,true), s=encode(r.suffix,false);
        check(p.size()+s.size()+r.limit<=4096,"context");
        bool hit=cache.restore(ctx,p);
        if (hit) feed(s,p.size());
        else on_miss(*this,cache,r,p,s,probe);
        int next=p.size()+s.size();
        for (int k=0;k<r.limit;k++) {
            auto id=greedy();
            emit_token(id);
            if (llama_vocab_is_eog(vocab,id) || k+1==r.limit) break;
            feed_tokens(&id,1,next++);
        }
        clear();
        return hit ? p.size() : 0;
    }
};

#ifndef COURSE_LIBRARY
#ifdef COURSE_NATIVE
#include "../../solution/native.hpp"
using Entry = size_t (*)(Engine &, Cache &, const Request &, const EmitToken &);
static_assert(is_same_v<decltype(&infer), Entry>, "infer signature: see framework/starter/native.hpp");
#endif

static void run_turn(Engine &engine, Cache &cache, const Request &r, const string &mode) {
    int count=0;
    bool ended=false;
    const size_t previous=cache.peak;
    EmitToken emit_token=[&](llama_token id) {
        check(!ended && count<r.limit && id>=0 && id<llama_vocab_n_tokens(engine.vocab),"invalid token");
        ++count;
        cout<<"T "<<r.id<<' '<<id<<endl;
        ended=llama_vocab_is_eog(engine.vocab,id);
    };
#ifdef COURSE_NATIVE
    check(mode=="on","native extension is for on only");
    const size_t reused=infer(engine,cache,r,emit_token);
#else
    const size_t reused=engine.infer(r,cache,mode=="probe",emit_token);
#endif
    check((ended || count==r.limit) && reused<=4096,"incomplete output or invalid reuse count");
    check(cache.live<=cache.peak && previous<=cache.peak && cache.peak<=cache.cap,"cache accounting");
    cout<<"D "<<r.id<<' '<<reused<<endl;
    cout<<"END "<<cache.peak<<' '<<cache.largest<<endl;
}

int main(int argc,char **argv) try {
    check(argc==5,"runner model.gguf threads bytes mode");
    string mode=argv[4];
    check(mode=="off"||mode=="on"||mode=="probe","mode");
    Cache cache{mode=="probe"?0:stoull(argv[3])};
    llama_backend_init();
    {
        Engine engine(argv[1],stoi(argv[2]));
        engine.warmup();
        cout<<"READY"<<endl;
        string line;
        while (getline(cin,line)) {
            int n=stoi(line);
            check(n==1,"batch size must be 1");
            Request r;
            check(bool(getline(cin,line)),"missing input");
            istringstream row(line);
            check(bool(row>>r.id>>r.task>>r.turn>>r.limit) && row.get()=='\t',"fields");
            check(bool(getline(row,r.prefix,'\t')) && bool(getline(row,r.suffix)),"text");
            run_turn(engine,cache,r,mode);
        }
    }
    llama_backend_free();
} catch(const exception &e) {
    cerr<<e.what()<<endl;
    return 1;
}
#endif
