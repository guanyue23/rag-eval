# 061 本地手测对话页：旧入口、旧共享预算与验证（历史）

> **已被 notes/062、README §41、记忆 §4.30 覆盖：手测账本已有 ¥0.065646（21 次调用，22:35:02）；重跑后真实累计 ¥16.593618 已超过原 ¥10 预算 ¥6.593618。手测服务已停止，端口 8001 不监听；下方“可用余量 ¥1.360018”及“未提问、未花手测费用”都是旧状态，失效。**

> 2026-12-21 22:06 之后。最终验收批已结束，用户此前要求最后接输出口供自测。页面已启动；打开页面或读健康检查不调用模型。只有用户在页面提交问题才会调用计费接口。

## 1. 入口与当前状态

- 入口：**http://127.0.0.1:8001/** （/chat 是同一页面）。页面标题「三库问证台 · 本地手测」。
- 本会话的后台任务是 pwsh-6bf1c6a61ca843e0，命令：在项目根用 D:/anaconda/envs/minimind/python.exe -B -u tools/serve_chat_manual.py --host 127.0.0.1 --port 8001；日志 out/chat_manual_server.log（PowerShell 重定向使文件显示为 UTF-16 文本）。
- 只读 HTTP 验证（无模型调用）：GET / 与 GET /chat 均 200、text/html;charset=utf-8、页面 36,318 字符；GET /health 200，status=ok、runtime_loaded=true、checkpointer=langgraph-checkpoint-sqlite、max_rounds=3、gate_mode=semantic_router、direct_enabled=true、history_max_turns=3、history_max_chars=3000、max_cost_cny=0.20。启动约 30 秒就绪。
- 启动后没有 POST /api/chat，也没有发过手测问题。out/chat_manual_spend.json 尚不存在（已记录手测花费0、手测调用0）；out/chat_manual_checkpoints.sqlite3 已由服务初始化。打开页面、看历史和 GET /health 都是只读，不扣费。

## 2. 共享预算与会花钱的动作

- tools/serve_chat_manual.py --check-budget-only 已退出0读回：总预算 ¥10；已花开发批 ¥0.677548 + 最终批 ¥7.962434 = ¥8.639982；此前手测 ¥0；**手测可用余量 ¥1.360018**；手测已用 0 次调用。
- 每次页面提交完全走既有 Chat Gateway：先做多轮指代处理（有历史时），再进行三库检索循环，最多 max_rounds=3，top_k=5；服务端单轮进程内预算上限 ¥0.20（含 resolver 与 research 全部调用），超过共享总余量会拒绝。实际费用按输入/输出计费片段累计写入 out/chat_manual_spend.json（账本）；不把预算上限当作实际花费，也要看接口返回的 usage。
- 可能的手测轮数：实际单轮取决于触发澄清/检索轮数；不能保证固定几轮。最保守按每轮上限 ¥0.20 算¥1.360018最多约6个满额轮；多数简单轮低于此。第7个满额轮前会被拦。
- 历史与线程：同一线程的追问共享前面回答，历史窗口最多3轮、3000字符；想开新话题在页面新建线程（若没有新建操作可刷新后提问或告诉助手）。引用存在性仍是程序检查，不等于引用语义支持。手测不计入正式分数。

## 3. 页面和接口来源

- src/rag_service/static/chat_ui.html：纯内联 CSS/JS 的本地页面，无外部资源依赖；src/rag_service/chat_app.py 新增 GET / 和 GET /chat → FileResponse（no-store）。原有 POST /api/chat、GET /api/chat/{thread_id}、/health 没改。
- tools/serve_chat_manual.py：复用 app，按总预算10减开发/最终摘要再减手测账本，默认 model/gate/max_rounds/top_k 与最终 runner 相同；默认 127.0.0.1:8001、账本 out/chat_manual_spend.json、检查点 out/chat_manual_checkpoints.sqlite3。
- 先前验证均 PASS：tools/test_chat_ui_static.py、tools/test_chat_manual_budget.py、chat mock 11组；本轮新做的是真实服务 GET 验证。

## 4. 手动停止/重启

- 用完可让助手停掉该后台任务；杀掉 python 子进程后端口释放。不要同时起第二个占用 8001 的服务。
- 重启命令（项目根）：D:/anaconda/envs/minimind/python.exe -B tools/serve_chat_manual.py --host 127.0.0.1 --port 8001。用 --check-budget-only 可只读查看预算，不加载模型。
- 这是给用户手测的入口，不是正式验收成绩的一部分；任何新的批量调用仍须先获用户明确批准。
