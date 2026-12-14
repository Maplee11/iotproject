// C++ 组将本文件复制为 solution/native.hpp。模型和缓存由框架持有。
// 每个确定的 token 立即调用一次 emit_token(token_id)，返回实际复用的前缀长度。
inline size_t infer(Engine &engine, Cache &cache, const Request &req, const EmitToken &emit_token) {
    return engine.infer(req, cache, false, emit_token);
}
