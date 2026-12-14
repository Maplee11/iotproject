// CPU starter. One model, sequential requests, optional byte-bounded LRU.
// See 实验说明.md for the protocol. Replace run_wave or Cache in your fork.
#include "llama.h"
#include <algorithm>
#include <iostream>
#include <list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Tokens = vector<llama_token>;

void check(bool ok, const char *why) {
    if (!ok) throw runtime_error(why);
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
            check(llama_state_seq_set_data(ctx,b.data(),b.size(),0)==b.size(),"restore");
            check(llama_memory_seq_pos_max(llama_get_memory(ctx),0)==(int)key.size()-1,"position");
            items.splice(items.begin(),items,i);
            return true;
        }
        return false;
    }
    void insert(llama_context *ctx, const Tokens &key) {
        const size_t n=llama_state_seq_get_size(ctx,0);
        check(n>0,"snapshot size");
        largest=max(largest,n);
        if (n>cap) return;
        while (live>cap-n) {
            live-=items.back().data.size();
            items.pop_back();
        }
        live+=n;
        peak=max(peak,live);
        items.push_front({key,vector<uint8_t>(n)});
        check(llama_state_seq_get_data(ctx,items.front().data.data(),n,0)==n,"save");
    }
};
struct Engine {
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
        // Token chunk capacity within one request, not a sequence count.
        c.n_seq_max=1;
        c.n_batch=c.n_ubatch=512;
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
    void feed(const Tokens &ids, int pos) {
        for (int start=0; start<(int)ids.size(); start+=512) {
            llama_batch_ext_clear(batch);
            int n=min(512,(int)ids.size()-start);
            for (int i=0;i<n;i++) {
                int idx=llama_batch_ext_add_token(batch,0,ids[start+i]);
                llama_pos p=pos+start+i;
                check(idx>=0 && llama_batch_ext_set_pos(batch,idx,&p),"batch position");
            }
            check(llama_batch_ext_set_output_logits(batch,n-1,true),"logits flag");
            check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"decode");
        }
    }
    llama_token greedy() {
        float *a=llama_get_logits_ith(ctx,-1);
        check(a,"logits");
        return max_element(a,a+llama_vocab_n_tokens(vocab))-a;
    }
    void serve(const Request &r,Cache &cache,bool probe) {
        Tokens p=encode(r.prefix,true), s=encode(r.suffix,false);
        check(p.size()+s.size()+r.limit<=4096,"context");
        bool hit=cache.restore(ctx,p);
        if (!hit) {
            feed(p,0);
            if (cache.cap || probe) cache.insert(ctx,p);
        }
        feed(s,p.size());
        int next=p.size()+s.size();
        for (int k=0;k<r.limit;k++) {
            auto id=greedy();
            cout<<"T "<<r.id<<' '<<id<<endl;
            if (llama_vocab_is_eog(vocab,id) || k+1==r.limit) break;
            feed({id},next++);
        }
        clear();
        cout<<"D "<<r.id<<' '<<(hit?p.size():0)<<endl;
    }
};

#ifndef COURSE_LIBRARY
void run_wave(Engine &engine,Cache &cache,vector<Request> &wave,const string &mode) {
    // TODO: implement your optimization for "on". "off" must disable it.
    for (const auto &r:wave) engine.serve(r,cache,mode=="probe");
}
int main(int argc,char **argv) try {
    check(argc==5,"runner model.gguf threads bytes mode");
    string mode=argv[4];
    check(mode=="off"||mode=="on"||mode=="probe","mode");
    Cache cache{mode=="probe"?0:stoull(argv[3])};
    llama_backend_init();
    {
        Engine engine(argv[1],stoi(argv[2]));
        engine.feed(engine.encode("Warmup",true),0);
        engine.greedy();
        engine.clear();
        cout<<"READY"<<endl;
        string line;
        while (getline(cin,line)) {
            int n=stoi(line);
            check(n==1,"batch size must be 1");
            vector<Request> wave(n);
            for (auto &r:wave) {
                check(bool(getline(cin,line)),"missing input");
                istringstream row(line);
                check(bool(row>>r.id>>r.task>>r.turn>>r.limit) && row.get()=='\t',"fields");
                check(bool(getline(row,r.prefix,'\t')) && bool(getline(row,r.suffix)),"text");
            }
            run_wave(engine,cache,wave,mode);
            cout<<"END "<<cache.peak<<' '<<cache.largest<<endl;
        }
    }
    llama_backend_free();
} catch(const exception &e) {
    cerr<<e.what()<<endl;
    return 1;
}
#endif
