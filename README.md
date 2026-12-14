# 《智能物联网》课程设计

同学们，这次课程设计研究**单台纯 CPU 服务器上的大模型推理优化**。全班使用同一份 Qwen4-35B-A3B 权重，在相同核数和缓存上限下比较结果。请选一个具体问题，先读论文，再用实验说明自己的改动在什么条件下有效。阅读、改进和写报告共一个月。两人一组，一题一组。

**不会 C++ 也可以完成。** 目录中 52 题标为 Python，44 题标为 C++。Python 路线直接调用我封装好的本机推理接口。两条路线均须运行真实模型，评分标准相同。设备工单只用作输入，不要求搭建物联网硬件。

**[下载完整任务书和 96 个选题](智能物联网课程设计.pdf)**

| 周次 | 这周要完成的事 |
|---|---|
| 第一周 | 阅读原始工作及后续论文，报首选题与备选题。每人最多选读和评述 10 篇文章，只讲重大创新，优先选 [CCF A 类期刊和会议论文](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml)。 |
| 第二周 | 跑通程序，搭建框架，测清准备改的那一步占多少时间。 |
| 第三周 | 实现所选方法，测过后再改一次。保留两版代码和数据。 |
| 第四周 | 完成实验和一份报告，将代码和报告推送到本组分支，再填课程组私有表单。 |

[两页任务书](任务书.pdf)　[选题目录](选题目录.pdf)　[可搜索的选题目录（下载后打开）](选题目录.html)　[起始代码](starter/)　[提交方法](#submit)

## 建立本组分支

我把课程材料放在 main 分支。每组只建一个分支，命名为 `group/组号`。以下用 G01 举例，请替换成你们登记的组号。由一名同学第一次建分支，另一名同学直接检出同一条远程分支。

```sh
git clone https://git.nju.edu.cn/menson/iotproject.git
cd iotproject
git switch -c group/G01 origin/main
git push -u origin group/G01
```

如果本组分支已经存在，拉取仓库后运行 `git switch group/G01` 即可。没有推送权限请联系我。请勿修改 main 或其他组的分支，无需向 main 提交合并请求，不要强制推送。

**仓库公开可读，各分支的内容对其他组可见。** 请独立完成作业，报告用组号和组员甲、乙署名。姓名与代号的对应关系只填在课程组私有表单中。请检查 Git 提交身份，不要提交学号、联系方式、凭据、真实设备数据或权重。

## 单服务器推理实验

先读《任务书》，从《选题目录》确定要做的改动。第一次调试先跑 quick.jsonl，里面有两条单独发送的工单和四条一起发送的工单。

## 1. 从哪里改

### Python 路线

从仓库根目录运行 `python3 demo.py` 就可以练习调度和缓存。这个例子不需要权重、编译器或第三方 Python 包，只检查程序逻辑。模拟容量按输入的字节数估算，不能拿来写正式性能结果。

第一次可以在 [policy.py](policy.py) 的 `Policy` 类中覆盖 `order` 方法，用下面几行试试，让紧急请求先执行。

```python
def order(self, batch):
    return sorted(batch, key=lambda req: -req.urgent)
```

再跑一次 `python3 demo.py`，看看第一组并发请求的完成次序有没有改变。这只是熟悉接口的练习。正式项目需要实现所选论文的关键方法，测量和改进第一版。

| 要改什么 | Python 入口 |
|---|---|
| 同批请求排序 | `Policy.order(batch)`，可以利用当前最多四条请求的长度、紧急标志和前缀。 |
| 缓存准入和淘汰 | `admit`、`victim`、`hit`。查看 sizes、used、budget。victim 每次返回一个要逐出的键。 |
| 基于历史耗时作决定 | `after(req, key, timings)` 提供是否命中、前缀计算或恢复、保存、其余处理时间，单位为纳秒。 |
| CPU 线程分配 | `thread_counts` 返回生成和批量预填充线程数。两项都不能超过统一分配的线程上限。 |
| 快照、预填充、解码流程 | [runtime.py](runtime.py) 中的 Session 可改。CPU.encode 分词，feed 执行前向计算，size、save、restore、clear 操作序列状态。 |

真实推理时，根目录的 build.sh 自动编译接口库，runner 启动 Python 并在同一个进程中调用本机 llama.cpp。接口只依赖 Python 标准库。一次运行只加载一份权重。默认 off 选 Baseline，on 选 Policy。尚未修改时两个版本行为相同。若改 Session 等共享代码，务必让 off 走原路径，并与教师原版独立比对。

做投机解码的同学可以用 `cpu.predict_many(ids, pos)` 一次送入 1 至 512 个候选 token。第 i 个返回值是输入第 i 个 token 后对下一个位置的预测。第一个候选需用前一步的预测验证。该调用会写入整段候选状态，拒绝时请先清空并恢复到有效位置，再重放已接受的部分。save 和 restore 操作真实状态，维护边界和缓存记账由实现者负责。

### C++ 路线

保留 starter/ 作为原版。选 C++ 题的同学可先执行 `cp starter/main.cpp starter/build.sh .`，在根目录副本中修改 run_wave、Cache、Engine 或后端。若要修改 llama.cpp，请只交补丁和构建脚本。不要提交上游源码树、模型和编译产物。

两条路线都要提供根目录的 build.sh，离线编译出 runner。off 和 on 使用相同模型、权重精度、请求、核数和缓存限额。只允许单机 CPU 推理，不能用多机、GPU 或远程模型。

## 2. 在单台服务器上跑通

本地练习可用小模型。正式实验和教师复测在纯 CPU 服务器上运行。环境使用 Linux、C++17、Python 3.9 以上版本和固定的 [llama.cpp 提交](https://github.com/ggml-org/llama.cpp/tree/b74d39007538b9785dba36efee303149a0acb4f6)。从课程仓库根目录执行以下命令。请把上游源码和本地编译结果放在仓库外。若有教师预编译环境，直接使用环境中的 LLAMA_SRC 和 LLAMA_LIB，跳过编译依赖这一步。

```sh
git clone https://github.com/ggml-org/llama.cpp.git ../llama
git -C ../llama checkout --detach b74d39007538b9785dba36efee303149a0acb4f6
cmake -S ../llama -B ../build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF -DGGML_SYCL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build ../build --target llama -j 4
export LLAMA_SRC="$PWD/../llama" LLAMA_LIB="$PWD/../build/bin"
```

MODEL 指向同一目录中三个 [Q4_K_M 文件](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main) 的第一片。以下 8 为线程数示例。若本机内存有限，可以先用小型 GGUF 调试接口，报告中的正式模型结果要用指定的 Qwen4-35B-A3B，在纯 CPU 上运行。小模型结果单列，不可混用。

```sh
export MODEL=/path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
(cd starter && sh build.sh)
python3 check.py quick.jsonl quick-ref.json "$MODEL" 8 0 off --runner starter/runner
python3 check.py dev.jsonl reference.json "$MODEL" 8 0 probe --runner starter/runner
S=$(python3 -c 'import json; print(json.load(open("reference.json"))["summary"]["largest"])')
```

probe 不保留快照，用来测量每条前缀快照的大小，largest 是全套输入的最大值。公共服务器用教师公布的 S，单位是字节。在本组分支的根目录执行下列命令。

```sh
export TEAM="$PWD"
(cd "$TEAM" && sh build.sh)
for k in 2 4; do
  for mode in off on; do
    python3 check.py dev.jsonl "$mode-$k.json" "$MODEL" 8 "$((k*S))" "$mode" \
      --runner "$TEAM/runner" --ref reference.json
  done
done
```

在同一台机器上记录原程序、第一版、改进版的首 token 时延、吞吐量和实际缓存峰值，分别分析预填充与生成两个阶段的耗时。保存原始 JSON 和提交号。若遇到 token mismatch，找到第一处不一致，检查切分位置、快照内容、浮点归约和并列处理。不要把不一致的结果计入加速比。

## 3. 评测接口

教师在仓库根目录执行 sh build.sh。构建全程离线，输出可执行文件 runner。服务器把模型和上游源码只读挂载，不提供管理员权限。编译器、CMake、Make、Git、patch、Python 标准库可用。后端题在可写目录复制一份上游源码，应用补丁，自行构建，确保 runner 能找到修改后的库。勿将构建目录或可执行文件提交到 Git。

启动形式为 ./runner MODEL THREADS B MODE。模型加载和一次固定预热结束后，清空所有请求状态，标准输出写 READY 并刷新。所有调试信息写标准错误。模型保持常驻，读到 EOF 后正常退出。不得在 READY 前计算正式输入。

教师程序先发一行十进制整数 n，再发 n 行请求。每行用制表符分隔 id、tenant、urgent、limit、prefix、suffix 六项。文本为 UTF-8，不含制表符和换行。tenant 是站点编号，urgent=1 表示紧急。每次收到 1 至 4 条请求，只允许在这一批内改变执行顺序。示例如下。

```text
2
0	0	0	8	设备17，温度上限60度。	读数70度，判定为
1	0	1	4	设备17，温度上限60度。	读数40度，判定为
```

| 标准输出，字段用空格分隔 | 何时发送 |
|---|---|
| T id token_id | 每产生一个已确认 token 就发送一行并刷新。 |
| D id reused | 一条请求结束。reused 是实际跳过预填充的前缀 token 数。 |
| END peak largest | 本批所有请求都结束后发送一行。peak 是进程启动以来的缓存峰值字节，largest 是见过的最大单条候选快照字节，未测时填 0。 |

参考路径将 prefix 和 suffix 分开分词再拼接。仅第一段允许自动加入起始符，两段都禁用特殊符解析，不套对话模板。上下文每条至多 4096 token。贪心选取最大 logit，并列取最小编号。输出到 limit 或首个 EOG 为止，EOG 本身也计入输出。不能替换权重、减少专家、截短输入、复用最终答案、预读下一批或调用外部算力。

## 4. 容量和时间怎么算

**缓存限制。** B 限制跨请求保存的可复用数据。包括前缀快照、供后续请求复用的分词结果或草稿检索内容、额外副本及仍可恢复的旧版本。按实际保留字节收费，共享块只算一次，固定页按整页计。只有用于查找的键和计数器单独列出，不能拿它们保存可复用的计算结果。权重、正在计算的序列、普通算子临时工作区不计入 B，受进程内存限制。已结束请求的状态若留给下一条用，就要计费。不能写到磁盘绕过限额。

先腾空间再写入，超大条目直接跳过。每次分配、释放和接管时更新峰值。报告附一段逐次增减记录，说明怎么核算。0 表示不复用。限额按 2S、4S 测试，S 在开课前用未修改的 starter 和 dev.jsonl 标定一次。对同一批内临时共用的计算结果，在所有相关在途请求结束前按活动序列处理，结束后保留就计入 B。

**时间。** 评测程序在发出本批第一行前启动计时，收到各请求第一条 T 时得到首 token 时延，含排队时间。收到 END 后停止本批计时，各批耗时之和为总时长。编译、模型加载和预热另计。首 token P95 取排序后第 ⌈0.95n⌉ 个值。吞吐为全部实际生成 token 数除以总秒数。

公开集 48 条。前 16 条逐条发送，中间 16 条切换热点，最后 16 条增加同批重复和原文复述。后两段每批 4 条。教师另用隐藏输入，每档限额交替运行 off、on 共三对。每对用 off 总时长除以 on 总时长，最后取中位数。代码还会与未改动的起始程序比较。优先看报告中预先说明的指标，例如紧急请求的首 token 时延。程序输出与教师无缓存对照逐条核验。

<a id="submit"></a>

## 5. 第四周提交作业

### 第一步　把代码和报告推送到本组分支

请在本组分支根目录保留 build.sh、源代码、README.md、report.pdf。在 README 里写明题号、两人的分工、两版实现的提交号、复现命令和本题专用测试。可以把本页替换成自己的说明。两版代码先推送，再提交含报告的最终版本。请从空目录重新拉取分支试跑一次。

下面以 G01 组的 Python 项目为例。C++ 组把 policy.py 和 runtime.py 换成 main.cpp 及自己的补丁。若新增了源码或补丁，请把对应文件也列入 git add。仓库展开后请控制在 64 MiB 以内，使用普通文件，不用子模块、符号链接和 Git LFS。

```sh
git branch --show-current
git add policy.py runtime.py build.sh README.md report.pdf
git diff --cached --stat
git commit -m "G01 提交课程设计"
git push origin HEAD:refs/heads/group/G01
git rev-parse HEAD
git ls-remote origin refs/heads/group/G01
```

请先确认当前分支为本组分支。最后两条命令显示的 40 位提交号应当一致。我按表单登记的提交号复测。如在截止前更新了版本，请同步更新表单。

### 第二步　在课程组私有表单中登记

每组由一位同学填写[南京大学协同表格](https://table.nju.edu.cn/)。此链接是平台首页，作业表单链接我会另行发布。

| 表单字段 | 填写内容 |
|---|---|
| 组号、组员及代号、题号 | 组号和题号按已确认的选题填写。注明哪位同学是组员甲、哪位是组员乙。 |
| 仓库地址 | `https://git.nju.edu.cn/menson/iotproject.git`，不要在地址里夹带凭据。 |
| 分支名 | 例如 `group/G01`。 |
| 提交 SHA | 已推送到本组分支的完整 40 位提交号。 |
| Access Token | 本项目对应的短期只读访问令牌，仅填在课程组私有表单的令牌栏。如平台要求专用用户名，请填在用户名栏。 |

请使用只允许读取本项目代码的复测令牌，有效期覆盖复测时段。没有项目令牌签发权限请联系我，由课程组安排。请勿提交个人通用令牌、账号密码或你们自己的推送凭据。令牌不能放在仓库、报告、提交记录、选题登记表或群聊里。复测完成后请按通知撤销令牌。

请核对私有表单地址以 https://table.nju.edu.cn/ 开头，若页面允许浏览其他组的提交，请先联系我。
