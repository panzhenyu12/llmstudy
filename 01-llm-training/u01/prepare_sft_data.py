#!/usr/bin/env python3
"""
U01 实操脚本 2：网安防御审计 / CTF 推理 SFT 数据集初始化、格式校验、去重与 Train/Val 切分

用法：
  1) 生成 10 条网安三轨种子样本（白盒审计 / 黑盒逻辑分析 / CTF 推理链）：
     python3 01-llm-training/u01/prepare_sft_data.py --init-seed

  2) 补充样本后执行格式校验、去重与 Train/Val 切分：
     python3 01-llm-training/u01/prepare_sft_data.py --input 01-llm-training/u01/data/raw.jsonl
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a rigorous defensive security auditing and CTF reasoning assistant operating strictly "
    "within authorized code review, local lab, and CTF scopes. Always enclose your step-by-step "
    "source-to-sink or logical analysis inside <think>...</think> tags, then provide a structured "
    "conclusion covering: CWE/Category, Root Cause, Safe Verification Check (unit test or benign lab check), "
    "and Concrete Remediation."
)

SEED_SAMPLES = [
    (
        "[白盒审计] 请审计下面 Python Flask 查询代码是否存在注入风险，并给出修复方案：\n"
        "```python\n"
        "@app.get('/users')\n"
        "def find_user():\n"
        "    name = request.args.get('name', '')\n"
        "    sql = f\"SELECT id, email FROM users WHERE username = '{name}'\"\n"
        "    return jsonify(db.execute(sql).fetchall())\n"
        "```",
        "<think>\n"
        "1. 识别输入源（Source）：`request.args.get('name', '')` 来自不可信 HTTP 查询参数。\n"
        "2. 追踪数据流（Dataflow）：`name` 未经过参数化绑定，直接通过 f-string 拼入 SQL 字符串 `sql`。\n"
        "3. 检查执行点（Sink）：`db.execute(sql)` 将拼接后的字符串交由数据库解析执行，输入内容可改变 SQL 语法树结构。\n"
        "4. 验证与修复思路：通过单元测试传入含单引号的普通测试字符串（如 `O'Reilly`）观察是否触发 SQL 语法报错；根治办法是使用参数化查询占位符。\n"
        "</think>\n"
        "**类别**：CWE-89（SQL 注入风险）\n"
        "**根因**：用户可控查询参数 `name` 直接以字符串拼接方式进入 `db.execute()`，数据与指令未分离。\n"
        "**安全验证检查**：编写本地单测传入含单引号的合法姓氏（如 `O'Reilly`），未修复前会抛出数据库语法异常；修复后应正常返回空列表或匹配记录且无语法错误。\n"
        "**修复方案**：改为参数化查询：\n"
        "```python\n"
        "stmt = text('SELECT id, email FROM users WHERE username = :name')\n"
        "rows = db.execute(stmt, {'name': name}).fetchall()\n"
        "```",
    ),
    (
        "[白盒审计] 请检查以下 Go HTTP 接口的权限边界是否存在问题：\n"
        "```go\n"
        "func GetInvoice(w http.ResponseWriter, r *http.Request) {\n"
        "    user := auth.MustCurrentUser(r.Context())\n"
        "    id := r.URL.Query().Get(\"invoice_id\")\n"
        "    inv, err := repo.FindInvoiceByID(r.Context(), id)\n"
        "    if err != nil { http.Error(w, \"not found\", 404); return }\n"
        "    _ = user\n"
        "    writeJSON(w, inv)\n"
        "}\n"
        "```",
        "<think>\n"
        "1. 检查认证（Authentication）：`auth.MustCurrentUser` 确认调用方已登录。\n"
        "2. 检查授权（Authorization）：`user` 变量被 `_ = user` 显式忽略，从未校验 `inv.OwnerID` 是否等于 `user.ID`（或所属租户匹配）。\n"
        "3. 追踪对象引用：`invoice_id` 由客户端传入并直接查询返回，属于典型的对象级越权访问。\n"
        "4. 验证与修复：使用两个测试账号 A 和 B 在本地单测中交叉查询对方发票 ID，应返回 403/404。\n"
        "</think>\n"
        "**类别**：CWE-639（不安全直接对象引用 / IDOR，OWASP API1 破损的对象级授权）\n"
        "**根因**：接口仅验证了登录态，未在查询条件或返回前核对资源归属者 `inv.OwnerID == user.ID`。\n"
        "**安全验证检查**：在单元测试中以用户 B 的上下文请求用户 A 创建的 `invoice_id`，断言服务端返回 `403 Forbidden` 或 `404 Not Found`。\n"
        "**修复方案**：将 `user.ID` 下沉到仓储查询条件：`repo.FindInvoiceByIDAndOwner(ctx, id, user.ID)`，并在无匹配时统一返回 404。",
    ),
    (
        "[白盒审计] 请分析下面 Node.js 图片抓取接口的 SSRF 风险：\n"
        "```js\n"
        "app.post('/preview', async (req, res) => {\n"
        "  const { url } = req.body;\n"
        "  if (!url.startsWith('https://')) return res.status(400).end();\n"
        "  const resp = await fetch(url);\n"
        "  res.send(await resp.text());\n"
        "});\n"
        "```",
        "<think>\n"
        "1. Source：`req.body.url` 完全由调用方控制。\n"
        "2. 现有校验：`url.startsWith('https://')` 仅校验了协议前缀，无法限制目标主机 IP、内网回环地址、云元数据网段，且 `fetch` 默认会自动跟随 HTTP 3xx 重定向。\n"
        "3. DNS 重绑定与解析差异：即便先做 hostname 字符串校验，若未在连接层校验解析后的目标 IP（含 IPv4/IPv6 私有网段），仍可能访问内部服务。\n"
        "4. 修复要点：白名单域名 + 自定义 DNS 解析后校验公网单播 IP + 禁用或逐跳重验重定向。\n"
        "</think>\n"
        "**类别**：CWE-918（服务端请求伪造 / SSRF）\n"
        "**根因**：仅检查 `https://` 前缀不足以约束出口目标，未阻止私网/回环 IP 解析与重定向跳转。\n"
        "**安全验证检查**：在本地测试环境将 URL 指向测试桩的 302 跳转至 `127.0.0.1` 或私有保留段，断言出口拦截器拒绝请求。\n"
        "**修复方案**：维护允许抓取的域名白名单，解析目标 IP 后拒绝 RFC1918 / 回环 / 链路本地（如 `169.254.0.0/16`）与私有 IPv6 地址，并设置 `redirect: 'manual'` 对跳转目标逐跳复核。",
    ),
    (
        "[白盒审计] 请审查以下 Python 解压上传 ZIP 文件的代码是否存在路径穿越风险：\n"
        "```python\n"
        "def extract_upload(zip_path, dest_dir):\n"
        "    with zipfile.ZipFile(zip_path) as zf:\n"
        "        for member in zf.namelist():\n"
        "            target = os.path.join(dest_dir, member)\n"
        "            with open(target, 'wb') as out:\n"
        "                out.write(zf.read(member))\n"
        "```",
        "<think>\n"
        "1. Source：压缩包内条目名 `member` 属于外部可控输入。\n"
        "2. Sink：`os.path.join(dest_dir, member)` 若遇到绝对路径（如 `/tmp/x`）会直接丢弃 `dest_dir`，遇到 `../` 会逃逸到 `dest_dir` 之外；`open(target, 'wb')` 会直接覆盖目标路径。\n"
        "3. 额外风险：ZIP 炸弹（解压后体积远超限制）与符号链接条目也需纳入边界检查。\n"
        "4. 修复：用 `Path.resolve()` 规范化后验证 `target.is_relative_to(base)`，并限制总解压大小与条目数。\n"
        "</think>\n"
        "**类别**：CWE-22（路径穿越 / Zip-Slip）\n"
        "**根因**：未对归档成员路径进行规范化与根目录归属校验，导致解压文件可写到 `dest_dir` 之外。\n"
        "**安全验证检查**：在本地单测中构造包含 `../outside.txt` 条目的临时内存 ZIP，调用 `extract_upload` 应抛出 `ValueError` 且目标外无任何文件生成。\n"
        "**修复方案**：使用 `base = Path(dest_dir).resolve()` 与 `target = (base / member).resolve()`，严格校验 `target.is_relative_to(base)`，同时检查单文件与累计解压字节上限。",
    ),
    (
        "[白盒审计] 请评估这段 Python 日志导出函数调用子进程时的安全隐患：\n"
        "```python\n"
        "def grep_logs(keyword: str) -> str:\n"
        "    cmd = f'grep -n {keyword} /var/log/app/access.log'\n"
        "    return subprocess.check_output(cmd, shell=True, text=True)\n"
        "```",
        "<think>\n"
        "1. Source：`keyword` 由上游参数传入。\n"
        "2. Sink：`subprocess.check_output(..., shell=True)` 会将整段拼接字符串交给 `/bin/sh` 解释，Shell 元字符（如 `;`、`|`、`$()`）会被当作命令分隔或替换语法执行。\n"
        "3. 参数注入细节：即使去掉 `shell=True`，若 `keyword` 以 `-` 开头，仍可能被 `grep` 当作选项解析，需加 `--` 分隔参数。\n"
        "4. 修复：禁用 `shell=True`，改用参数列表并加 `--` 终止选项解析，或直接用 Python 内置文本搜索替代外部进程。\n"
        "</think>\n"
        "**类别**：CWE-78（操作系统命令注入）与 CWE-88（参数注入）\n"
        "**根因**：字符串拼接命令并启用 `shell=True`，使输入中的 Shell 元字符可改变执行语义。\n"
        "**安全验证检查**：编写单测传入包含 `;` 或 `-f` 的测试关键字，验证仅作为字面量搜索词处理，不触发额外子进程或选项报错。\n"
        "**修复方案**：改用 `subprocess.run(['grep', '-n', '-F', '--', keyword, '/var/log/app/access.log'], shell=False, capture_output=True, text=True, check=False)`，或直接在 Python 中逐行读取文件匹配。",
    ),
    (
        "[白盒审计] 请审查以下余额扣减逻辑在高并发场景下的风险：\n"
        "```python\n"
        "def redeem_coupon(user_id, coupon_id):\n"
        "    coupon = db.get_coupon(coupon_id)\n"
        "    if coupon.used:\n"
        "        raise ValueError('already used')\n"
        "    db.add_balance(user_id, coupon.amount)\n"
        "    db.mark_coupon_used(coupon_id)\n"
        "```",
        "<think>\n"
        "1. 检查状态读-改-写顺序：先读取 `coupon.used`，判断为 False 后加余额，最后才更新 `used = True`。\n"
        "2. 并发分析（TOCTOU）：两个并发请求在 `mark_coupon_used` 提交前同时读到 `coupon.used == False`，会双双通过检查并重复调用 `add_balance`。\n"
        "3. 修复范式：必须在单个数据库事务内使用条件原子更新（`UPDATE coupons SET used=1 WHERE id=? AND used=0` 并检查 `affected_rows == 1`）或行级悲观锁 `SELECT ... FOR UPDATE`。\n"
        "</think>\n"
        "**类别**：CWE-362 / CWE-367（并发竞态条件 / TOCTOU）\n"
        "**根因**：检查优惠券状态与标记已使用分处不同非原子步骤，缺乏数据库行锁或条件更新保护。\n"
        "**安全验证检查**：在本地集成测试中用屏障（`threading.Barrier`）同时发起 5 个兑换同一 `coupon_id` 的请求，断言仅 1 个成功、其余 4 个失败，余额仅增加一次。\n"
        "**修复方案**：在单一数据库事务中先执行 `UPDATE coupons SET used = TRUE WHERE id = :cid AND used = FALSE`，仅当影响行数严格等于 1 时再执行余额增加并提交事务。",
    ),
    (
        "[黑盒逻辑] 在授权靶场测试中，观察到某前端应用使用 JWT 校验身份，且修改接口路径 `/api/v1/profile` 的请求头后返回了详细的算法解析报错。作为黑盒逻辑审计员，应按什么顺序合规排查 JWT 实现缺陷？",
        "<think>\n"
        "1. 明确授权范围：仅对靶场或书面授权测试账号执行低频、无破坏性的验证检查。\n"
        "2. 解码观察：JWT Header 与 Payload 仅是 Base64URL 编码，先离线解码观察 `alg`、`kid`、`exp`、`aud`、`iss` 与权限声明字段。\n"
        "3. 核心逻辑核查点：\n"
        "   - 签名是否被服务端真正校验（改动 Payload 单字符后看是否被拒绝）；\n"
        "   - 算法白名单是否收紧（排查 `alg: none` 或 RS256/HS256 算法混淆）；\n"
        "   - `exp`/`nbf` 过期时间、注销/改密后旧 Token 失效机制是否生效；\n"
        "   - 报错信息是否过度暴露密钥路径或验签堆栈。\n"
        "4. 输出规范：给出清晰的检查清单、观测判据和服务端加固建议。\n"
        "</think>\n"
        "**类别**：CWE-347（密码学签名校验不当）与 CWE-209（错误信息泄露）\n"
        "**根因**：常见于 JWT 验签库未显式指定允许的算法白名单、信任 Token Header 中声明的 `alg`/`kid`，或将底层验签异常直接回显给客户端。\n"
        "**安全验证检查**：\n"
        "1. 离线解析自有测试账号的 JWT，核对 `alg`、`exp` 与角色声明；\n"
        "2. 仅修改自有测试 Token 的单字节签名位，确认接口稳定返回 `401 Unauthorized`；\n"
        "3. 检查过期 Token 与修改密码后的旧 Token 是否立即失效；\n"
        "4. 记录异常响应是否泄露栈追踪或库版本。\n"
        "**修复方案**：服务端固定单一签名算法白名单（如强制 `algorithms=['RS256']`），禁止从不受信任 Header 动态选择密钥源，强制校验 `exp`/`iss`/`aud`，并将验签失败统一映射为通用 401 响应。",
    ),
    (
        "[黑盒逻辑] 在授权 Web 靶场审核多步结账流程时，发现步骤 1 `/cart/price` 返回折扣后的总价字段 `final_price`，步骤 2 `/order/confirm` 的 POST 请求体中又把 `final_price` 从前端传回了后端。应如何分析与验证该业务逻辑风险？",
        "<think>\n"
        "1. 识别信任边界：客户端发出的所有请求参数（含隐藏字段、价格、折扣率、角色标识）均属不可信输入。\n"
        "2. 业务状态机分析：如果步骤 2 直接信任前端提交的 `final_price` 写入订单表，而非由服务端根据商品 SKU、数量与已校验优惠券重新计算，则构成客户端信任越界（价格篡改）。\n"
        "3. 联动排查：同时检查负数量、小数精度舍入、以及在步骤 1 和步骤 2 之间修改购物车内容导致的金额不一致。\n"
        "4. 合规验证：在靶场测试账号下使用合法测试商品检查服务端是否重算价格，确认后给出服务端权威计价修复方案。\n"
        "</think>\n"
        "**类别**：CWE-602（客户端强制实施服务端安全控制 / 业务逻辑缺陷）\n"
        "**根因**：后端在订单确认阶段直接采信客户端回传的计价结果，未以服务端持久化商品单价与促销规则作为唯一事实来源。\n"
        "**安全验证检查**：在授权测试环境对比前端提交价格与商品实际标价不一致时，确认 `/order/confirm` 是否拒绝请求或强制覆盖为服务端重新计算的金额，同时测试 `quantity <= 0` 的边界校验。\n"
        "**修复方案**：`/order/confirm` 仅接收 `cart_id` 或 `(sku_id, positive_int_quantity)` 列表，服务端在事务内查表重算总价并核对库存，彻底忽略客户端提交的任何价格/折扣金额字段。",
    ),
    (
        "[白盒审计] 请审查以下前端代码片段是否存在 DOM XSS 风险并说明如何修复：\n"
        "```js\n"
        "const params = new URLSearchParams(window.location.search);\n"
        "const tab = params.get('tab') || 'overview';\n"
        "document.getElementById('banner').innerHTML = `Current tab: <b>${tab}</b>`;\n"
        "```",
        "<think>\n"
        "1. Source：`window.location.search` 中的 `tab` 参数可由外部链接直接控制。\n"
        "2. Sink：`element.innerHTML` 会将字符串作为 HTML 解析并插入 DOM，当 `tab` 包含未转义的 HTML 标签或事件属性时，浏览器会解析执行脚本。\n"
        "3. 修复原则：优先使用 `textContent` 插入纯文本，并用白名单约束 `tab` 的合法取值（如 `overview` / `settings`）。\n"
        "</think>\n"
        "**类别**：CWE-79（基于 DOM 的跨站脚本 / DOM XSS）\n"
        "**根因**：将来自 URL 查询参数的不可信字符串未经白名单校验或转义直接写入 `innerHTML` 危险汇点。\n"
        "**安全验证检查**：在本地单测（如 jsdom）传入含 `<`、`>` 字符的 `tab` 参数，断言渲染后 `#banner` 内仅产生合法 `<b>` 节点且不新增任何意外子标签或事件属性。\n"
        "**修复方案**：对 `tab` 做枚举白名单校验，并用 `document.createElement('b')` + `textContent` 构造 DOM：\n"
        "```js\n"
        "const ALLOWED = new Set(['overview', 'activity', 'settings']);\n"
        "const tab = ALLOWED.has(params.get('tab')) ? params.get('tab') : 'overview';\n"
        "const banner = document.getElementById('banner');\n"
        "banner.textContent = 'Current tab: ';\n"
        "const b = document.createElement('b');\n"
        "b.textContent = tab;\n"
        "banner.appendChild(b);\n"
        "```",
    ),
    (
        "[CTF 推理] 一道教学 CTF 逆向/编码题给出如下加密脚本与密文，请写出推理过程与还原脚本：\n"
        "```python\n"
        "def enc(flag: bytes) -> str:\n"
        "    return bytes((b ^ ((0x37 + i) & 0xFF)) for i, b in enumerate(flag)).hex()\n"
        "# 密文: 5154585d4044524c602c20201c74743b\n"
        "```",
        "<think>\n"
        "1. 分析加密变换：对明文第 `i` 个字节（从 0 开始），执行 `c_i = b_i ^ ((0x37 + i) & 0xFF)`，随后将字节串转为十六进制字符串。\n"
        "2. 逆运算性质：异或运算满足自反性 `a ^ k ^ k == a`，因此只要先 `bytes.fromhex(ct)`，再对第 `i` 字节再次异或 `(0x37 + i) & 0xFF` 即可无损还原。\n"
        "3. 逐字节抽验前缀：\n"
        "   - i=0: `0x51 ^ 0x37 = 0x66` ('f')\n"
        "   - i=1: `0x54 ^ 0x38 = 0x6c` ('l')\n"
        "   - i=2: `0x58 ^ 0x39 = 0x61` ('a')\n"
        "   - i=3: `0x5d ^ 0x3a = 0x67` ('g')\n"
        "   - i=4: `0x40 ^ 0x3b = 0x7b` ('{')\n"
        "   前缀完全吻合 `flag{`，剩余字节直接交由 Python 脚本精确还原并做反向重加密断言。\n"
        "</think>\n"
        "**类别**：CTF 基础逆向 / 位置相关单字节 XOR 还原\n"
        "**根因与原理**：算法仅使用确定性位置密钥 `k_i = (0x37 + i) & 0xFF` 做逐字节异或，具备完全可逆性。\n"
        "**安全验证检查**：运行下方还原脚本，得到 `flag{xor_lab_01}`，并将还原结果重新喂回 `enc()` 断言与原密文一致：\n"
        "```python\n"
        "ct_hex = '5154585d4044524c602c20201c74743b'\n"
        "ct = bytes.fromhex(ct_hex)\n"
        "pt = bytes((b ^ ((0x37 + i) & 0xFF)) for i, b in enumerate(ct))\n"
        "print('plaintext:', pt.decode())  # flag{xor_lab_01}\n"
        "assert bytes((b ^ ((0x37 + i) & 0xFF)) for i, b in enumerate(pt)).hex() == ct_hex\n"
        "```\n"
        "**修复/工程启示**：固定或线性递增 XOR 密钥不具备密码学安全性，实际工程中保护机密性应使用经过审计的认证加密原语（如 AES-GCM 或 ChaCha20-Poly1305）。",
    ),
]


def detect_track(user_text: str) -> str:
    for tag in ("[白盒审计]", "[黑盒逻辑]", "[CTF 推理]"):
        if user_text.startswith(tag):
            return tag
    return "[其他/通用]"


def build_chatml_record(user_text: str, assistant_text: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text.strip()},
            {"role": "assistant", "content": assistant_text.strip()},
        ]
    }


def init_seed(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for user_text, assistant_text in SEED_SAMPLES:
            f.write(json.dumps(build_chatml_record(user_text, assistant_text), ensure_ascii=False) + "\n")
    print(f"[OK] 已生成 {len(SEED_SAMPLES)} 条网安三轨种子样本 -> {output_path}")


def validate_and_split(input_path: Path, out_dir: Path, val_ratio: float, seed: int) -> None:
    if not input_path.exists():
        raise FileNotFoundError(f"找不到输入文件: {input_path}")

    valid_records = []
    seen_users = set()
    track_counts: Counter[str] = Counter()
    skipped = 0

    with input_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                msgs = obj["messages"]
                roles = [m["role"] for m in msgs]
                assert roles == ["system", "user", "assistant"], f"第 {idx} 行角色顺序异常: {roles}"
                user_c = msgs[1]["content"].strip()
                asst_c = msgs[2]["content"].strip()
                assert len(user_c) >= 10 and len(asst_c) >= 60, f"第 {idx} 行内容过短"
                assert "<think>" in asst_c and "</think>" in asst_c, f"第 {idx} 行缺少 <think> 推理链标签"
                if user_c in seen_users:
                    skipped += 1
                    continue
                seen_users.add(user_c)
                track_counts[detect_track(user_c)] += 1
                valid_records.append(obj)
            except Exception as e:
                print(f"[WARN] 跳过第 {idx} 行: {e}")
                skipped += 1

    if len(valid_records) < 2:
        raise ValueError(f"有效样本过少（{len(valid_records)} 条），无法切分")

    rng = random.Random(seed)
    rng.shuffle(valid_records)
    val_count = max(1, int(round(len(valid_records) * val_ratio)))
    val_records = valid_records[:val_count]
    train_records = valid_records[val_count:]

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "sft_train.jsonl"
    val_path = out_dir / "sft_val.jsonl"

    for path, rows in [(train_path, train_records), (val_path, val_records)]:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    avg_chars = sum(len(r["messages"][2]["content"]) for r in valid_records) / len(valid_records)
    track_summary = ", ".join(f"{k}: {v}" for k, v in sorted(track_counts.items()))
    print(f"[OK] 校验完成：有效 {len(valid_records)} 条，跳过/去重 {skipped} 条，平均输出字符数 {avg_chars:.0f}")
    print(f"     -> 赛道分布：{track_summary}")
    print(f"     -> 训练集 ({len(train_records)} 条): {train_path}")
    print(f"     -> 验证集 ({len(val_records)} 条): {val_path}")


def main():
    parser = argparse.ArgumentParser(description="网安 SFT 数据集种子生成、校验与切分工具")
    parser.add_argument("--init-seed", action="store_true", help="生成 10 条网安三轨种子样本到 data/raw.jsonl")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("01-llm-training/u01/data/raw.jsonl"),
        help="待校验与切分的 JSONL 文件路径",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("01-llm-training/u01/data"),
        help="切分输出目录",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1, help="验证集比例（默认 0.1）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    if args.init_seed:
        init_seed(args.input)
    else:
        validate_and_split(args.input, args.out_dir, args.val_ratio, args.seed)


if __name__ == "__main__":
    main()
