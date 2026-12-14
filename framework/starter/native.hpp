// 复制到 solution/native.hpp。E05 只改下面的函数，K04 可以保留默认实现。
inline void on_miss(Engine &engine, Cache &cache, const Request &req,
                    const Tokens &prefix, const Tokens &suffix, bool probe) {
    Engine::default_miss(engine, cache, req, prefix, suffix, probe);
}

// 固定入口。框架负责处理命中、生成、输出和清理。
inline size_t infer(Engine &engine, Cache &cache, const Request &req, const EmitToken &emit_token) {
    return engine.infer(req, cache, false, emit_token, on_miss);
}
