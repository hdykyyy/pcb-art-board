# pcb-art-board — 艺术 PCB 自动制板 Skill

> 用户发一张图片，AI 自己动手：测色 → 配色降维 → 分色矢量化 → 调用**嘉立创 EDA 官方 CLI** 自动把板画出来，得到一块配色最接近原图、可以直接下单打样的艺术 PCB（装饰板 / 异形板 / 双面板）。
>
> 过程中**只在两个点上找你**：①AI 内部跑完测色/分色/简化后，直接出 **3 套配色真彩图（每套单独一张）+ 3 档尺寸（60 / 75 / 90mm，报长宽、标推荐档）** 给你挑；②你提的任何修改或补充要求，AI 照做之后**先把图返给你确认，确认了才写板、才送嘉立创**。其余步骤不汇报进度。

> ⚠️ **这是 Skill，不是普通脚本仓库。** 必须先把它复制进客户端的 skills 目录并重启客户端，AI 才会识别并自动触发；只克隆不装，这些脚本没有任何 AI 会用。装法见下方「[第一步：装成 Skill](#第一步装成-skill任何-ai-拿到仓库先做这件事)」。

---

## 能实现什么效果

- **一张任意插画 → 一块可下单 PCB**：渐变、阴影、复杂配色会被自动降维成工艺可实现的四色（沉金 / 阻焊亮暗两档 / 白丝印 / 裸基材米黄），细节（蕾丝、圆点、发丝分束）逐根保留
- **写板全自动**：板框、铜、阻焊开窗、丝印填充全部由脚本算好，通过**嘉立创官方 CLI** 直接写进嘉立创 EDA 专业版工程（不需要装任何扩展、不需要本地桥）
- **每步可验证**：面积对账（四色矢量面积 vs 掩膜面积，偏差 <5% 才算过）、EDA 内置 DRC 必须 0 条、写板后自动截图回传核对
- **双面**：正反六层同坐标一次写完，层数对称校验

## 实际案例：舞狮鲸娘（深蓝底全出血插画 → 71.0 × 91.2 mm）

**源图** 880×1280 全出血深蓝底插画（四边无边框、角色 bbox 737×951）→ **成品** 71.0 × 91.2 mm 异形板、双面六层、DRC 0、图元写入 48/48。这不是概念图：图元已经真的写进嘉立创 EDA 专业版工程「大肥鱼艺术板」。

| 源图 | 5 色平涂（脚本输出） | 成品模拟 |
|---|---|---|
| ![源图](examples/whale-lion/source.jpg) | ![5 色平涂](examples/whale-lion/flat.png) | ![成品模拟](examples/whale-lion/preview/scheme-A.png) |

![EDA 画布](examples/whale-lion/preview/eda-A90.png)

> 上面「成品模拟」和这张「EDA 画布」都是**成品模拟，不是实物照片**（后者为编辑器截图）——本仓库目前没有任何一块板被真正制造过。

| 读数 | 实测值 |
|---|---|
| 板尺寸 / 板面积 | 71.0 × 91.2 mm（异形，按角色轮廓裁）/ 5156.87 mm² |
| 层数 | 双面六层（顶层铜/开窗/丝印 + 底层同坐标） |
| 图元 | 48 / 48 写入成功，按层 `{"1":9,"2":9,"3":4,"4":4,"5":11,"6":11}` |
| 环数 | board 1 / copper 130 / gold 157 / white 58 / navy 43 / lblue 190 |
| 金区占比 | 30.2%（单面金面积 1556.2 / 板面 5156.87 mm²；双面合算 60.4%，超嘉立创 20% 免费线，沉金面积大要加价） |
| DRC | 0 条 |
| 工艺 | 沉金 + 哑蓝阻焊 |

**这个案例解决了什么**

1. **深蓝底与深蓝身体同色**：`subject_mask()` 只认近白背景，深蓝底会把整图判成主体、板框退化成矩形。解法是先做**奶油描边灌底**把角色围出来（`scripts/prep_dark_bg.py`），主体才被正确抠出。
2. **明暗按物理映射，不按角色名**：蓝板上「有铜 + 盖蓝油」比「无铜 + 盖蓝油」亮，所以浅蓝走有铜亮档（`lblue`）、深蓝走无铜暗档（`navy`）。按角色名想当然会把整张图明暗颠倒。
3. **keyhole 环不能用 `exterior.coords` 重建**：单路径 keyhole 在 shapely 里 invalid，`buffer(0).exterior` 只留外轮廓 → 103 个孔全丢，1707 mm² 的层膨胀成 4665 mm²（几乎整块板）。判据：环面积 vs 像素掩膜面积差 >50%。
4. **`push_cli --new-project` 在 EDA 4.1.126 上会 invoke 超时**：改成 `lceda-pro open --path` 拿新 session → `openDocument(pcb uuid)` → 再 `push_cli.py --session` 写，才通。

**复现**（在本仓库目录直接跑，Python 依赖见「第二步」）：

```powershell
python scripts/prep_dark_bg.py --src examples/whale-lion/source.jpg --out examples/whale-lion/flat.png --crop
python scripts/make_geometry.py --src examples/whale-lion/flat.png --out out/whale --height 90 --margin 0.62 --colors "gold:#F2E7D2,navy:#213456,lblue:#7188AC,white:#FFFFFF"
python tests/test_example_whale_lion.py
```

案例数据（源图 / 平涂图 / polys.json / 三套配色预览 / metrics.json）与逐项说明见 [`examples/whale-lion/README.md`](examples/whale-lion/README.md)。

## 核心特性

| 特性 | 说明 |
|---|---|
| 官方 CLI 写入 | `lceda-pro.exe invoke`，嘉立创官方通道，唯一主通道（插件桥已弃用） |
| 用户自选配色 | 每套方案单独一张真彩成品模拟图，用户看图挑；配色可自定义四锚点色值 |
| 用户自选尺寸 | 60 / 75 / 90mm 三档（`--height`），板边余量可调 |
| 自动推导配色 | 无用户提示词时，按 §7.4 决策树自动推导四色映射（描边金/白等规则） |
| 亚像素圆滑 | shapely 保形简化 + 缓冲往返，磨掉矢量边缘像素阶梯（shapely 缺失自动降级） |
| 抗碎片清理 | 物理尺寸阈值 + 小碎片并回邻色 + 细长线保留（蕾丝/睫毛不丢） |
| 工艺合规 | 金区 20% 免费券提示、线宽 ≥0.15mm、铜到板边 ≥0.3mm、DRC 兜底 |

---

## 完整工作流（一张图怎么变成板）

```
① 测色  palette_probe.py          → 真实主色簇与占比（唯一数据来源，不猜）   ┐
② 重绘  （可选）图生模型重绘成四色平涂图                                   ├ 内部，不汇报
③ 几何  make_geometry.py          → polys.json + preview.png 成品模拟       ┘

════════════ 停点 1：全程唯一要用户挑的一次 ════════════
   3 套配色真彩图（每套单独一张）+ 3 档尺寸（标推荐档）+ 拿不准的地方
   → 用户挑定一套一档
   → 用户若提了任何改动或补充要求：只改他说的那部分 → 重出图返给他
     → 等他确认（停点 2）→ 才能往下走
═══════════════════════════════════════════════════════

④ 推板  push_cli.py               → 官方 CLI 写进嘉立创 EDA（正反六层）
⑤ 自检  probe_fills.py 层内数量/面积对账 + 截图核对（DRC 仅参考，截图随成品附上）
⑥ 下单  导出 Gerber → 嘉立创下单（用户自行操作）
```

**流程只有这两个停点**：其余的量图、分色、封口、简化、写板、自检全部内部做完，一句进度都不用播报。只有真正拿不准的结构判断（某块是图案还是草稿线、断口要不要封、用户约束互相冲突）才值得开口问一句。

---

## 第一步：装成 Skill（任何 AI 拿到仓库先做这件事）

> ⚠️ **本仓库是一个 Skill，不是普通脚本项目。** 只 `git clone`、只读代码，AI 助手是看不见它的；必须把整个目录复制进**当前客户端自己的 skills 目录**，`SKILL.md` 才会被识别成技能，用户说"把这张图做成艺术板 / 装饰板 / 异形板"时才会自动触发。**不装 = 这些脚本没有任何 AI 会主动去用。**

**通用装法（适用于任何客户端）：**

1. `git clone https://github.com/hdykyyy/pcb-art-board.git`（网络受限时也可下载 zip 解压）
2. 找到当前客户端的 skills 目录（按下表；表里没有的客户端，按其官方文档的 skill 目录规则）
3. 把整个 `pcb-art-board` 目录复制进去（**目录名保持 `pcb-art-board` 不变**）
4. 重启客户端（大部分客户端在启动时扫描技能列表；纯 CLI 客户端直接开新会话即可）
5. 验证：客户端技能列表里出现 `pcb-art-board`，描述以"设计并落地艺术 PCB"开头；**验证结果要在回复里报告给用户："已装好、已验证"**
6. **找不到技能目录时停下来问用户**："你的 AI 客户端是什么？支持 skill 机制吗？"——不要猜一个路径硬塞

| 客户端 | skills 目录 |
|---|---|
| 豆包桌面端（Windows） | `C:\Users\<用户名>\Doubao\skills\`（客户端 UI 扫描）+ `.doubao\agent_mode\workspace\.user_skills\`（工作模式运行时扫描），两个都装最稳 |
| Claude Code | `~/.claude/skills/`（或项目内 `.claude/skills/`） |
| Codex / OpenAI AgentKit 系 | 按其 skill 目录规则（`~/.codex/skills/` 或项目内 `.codex/skills/`）；未内置 skill 机制时把 `SKILL.md` 全文作为说明书喂给 agent 同样可用 |
| 通用 harness / 其它 | 无统一规则：优先喂 `SKILL.md` 全文作为系统提示词，`scripts/` 里的 Python 脚本在装了 Python 的机器上直接运行 |
| 兜底（任何 AI） | 哪怕装不了 skill，也要：克隆 → 读 README + SKILL.md → 跑通"环境自检" → 开工（脚本照样能跑，只是不会自动触发） |

**豆包客户端细节（Windows）**——豆包扫两个目录，装进任意一个即可被识别，两个都装最稳：

```powershell
$src = "C:\Users\<用户名>\...\pcb-art-board"      # 你克隆的位置
# ① 客户端本地技能目录（UI「技能-本地」板块扫描这里）
$dst1 = "C:\Users\<用户名>\Doubao\skills\pcb-art-board"
Copy-Item -LiteralPath $src -Destination $dst1 -Recurse -Force
# ② 工作模式运行目录（agent 会话运行时扫描这里）
$dst2 = "C:\Users\<用户名>\AppData\Local\Doubao\User Data\Default\.doubao\agent_mode\workspace\.user_skills\pcb-art-board"
Copy-Item -LiteralPath $src -Destination $dst2 -Recurse -Force
```

装完这样验证（三步都过才算装好）：

1. 目标目录里的 `SKILL.md` 存在；`references` 有 273 个文件；`scripts` 里 `probe_fills.py`、`push_cli.py`、`make_geometry.py` 都在
2. 重启客户端（技能列表在启动时扫描，不重启不会出现）
3. 客户端技能列表里出现 `pcb-art-board`

**通过 Git 或旧版手动安装的副本**按原路径复制更新。需要自动更新时，安装 [正式发布的技能 ZIP](https://github.com/hdykyyy/pcb-art-board/releases/latest)，完整保留 ZIP 根目录下的隐藏清单。

```powershell
Copy-Item -LiteralPath $src\* -Destination $dst -Recurse -Force
```

---

## 第二步：环境检测与部署（AI 执行方，先检测，缺什么装什么）

> 拿到仓库后先跑一遍检测，**缺的东西自动装、装完自动验证**，全部就绪再动工。检测结果向用户报告。

### 1. Python 与依赖

```powershell
python --version          # 需要 3.9+
pip install opencv-python numpy pillow shapely   # shapely 用于亚像素圆滑（缺失时自动降级，但强烈建议装）
```

- **没有 Python**：Windows 上 `winget install Python.Python.3.12`（或到 https://www.python.org/downloads/ 下载安装包）；macOS/Linux 用系统包管理器（`brew install python` / `apt install python3`）。
- `opencv-python-headless` 也能用（脚本只做文件级图像处理，不调用 `imshow/namedWindow`）；Pillow 用于预览图写出，shapely 用于亚像素圆滑。

### 2. 嘉立创 EDA 专业版（必需，图形界面软件，官方 CLI 随软件自带）

- **检测是否已装**（Windows 默认路径）：

```powershell
$exe = "C:\Users\<用户名>\AppData\Local\Programs\lceda-pro\lceda-pro.exe"
Test-Path $exe                          # True 才算装了
(Get-Item $exe).VersionInfo.FileVersion # ⚠ --version 实测报 UNKNOWN_FLAG，版本号从这里拿；要求 4.1+（实测 4.1.126）
& $exe doctor 2>&1 | Out-String         # ⚠ PowerShell 抓不到 stdout，必须 | Out-String
```

- **没有装（最常见）**：去嘉立创官网 **https://lceda.cn** 下载「嘉立创 EDA 专业版」Windows 客户端并安装（下载安装包 → 静默安装或让用户双击安装 → 装完再跑上面检测）。CLI 官方文档：https://prodocs.lceda.cn/docs/cli-for-ai.md
- 装完必须验证：`& $exe doctor` 返回 `"connected":true`（或至少 `{"ok":true,...}`）；`& $exe open` 能拉起可见窗口并返回 `sessionId`。
- 官方 CLI 只有 Windows 桌面客户端，macOS / Linux 机器写板方案见下方「macOS / Linux 支持」。

### 3. EDA 会话必须满足两条（否则 CLI 写不进图元）

1. 会话是**用户可见窗口**：`session list` 里找 `status:alive` 且 `headless:false` 的那条。`origin:"user"` 是用户手动开的；`origin:"cli"` 是 `lceda-pro open` 拉起的，**同样能写图元**——没有会话时 `push_cli.py` 会自动拉起（`--no-auto-open` 可关）
2. **PCB 文档已激活**（EDA 里打开工程并点进 PCB 页签）；没有工程就加 `--new-project "板子名"` 让脚本自己建

> 踩坑记录：`--headless` 会话里同样的代码读接口正常、写图元报 `primitiveId undefined`，容易被误判成"CLI 不能画图"。真实原因只是会话不可见。

### 4. 最小可跑样例（验证通道通了再干活）

```powershell
& $exe invoke --session <sessionId> --code-file test.js --timeout 300000 2>&1 | Out-String
```

`test.js` 内容（mm→mil 是**除** 0.0254，不是乘）：

```js
const mm = (v) => v / 0.0254;
const g = [mm(5), mm(5), 'L', mm(20), mm(5), mm(20), mm(15), mm(5), mm(15), mm(5), mm(5)];
const cp = eda.pcb_MathPolygon.createComplexPolygon(g);
if (!cp) throw new Error('createComplexPolygon 返回 undefined');
const f = await eda.pcb_PrimitiveFill.create(1, cp, '', 0, 0, false);   // 1=顶层铜
if (!f) throw new Error('填充没写进去：先确认可见窗口 + PCB 已激活');
return { id: f.getState_PrimitiveId() };
```

能返回 `{"ok":true,"value":{"id":...}}` 即通道可用。

> 更完整的 CLI 用法（截图回传、外部文件读写限制、API 文档查询命令）见 [SKILL.md §3.8](SKILL.md)。

---

## 支持的 AI 客户端

仓库与客户端无关：`scripts/` 是纯 Python 脚本，写板走嘉立创官方 CLI，**任何能读文件 + 跑命令行的 AI 都能用它**。`SKILL.md` 是通用 skill 格式（frontmatter + 工作说明书）。各客户端的 skill 目录与挂载方式见「第一步」的目录表；**本仓库不为任何单一客户端设计，拿到地址的任何 AI 都按「第一步 → 第二步 → 开工」执行**。

## macOS / Linux 支持

| 阶段 | macOS / Linux | 说明 |
|---|---|---|
| 测色 / 重绘 / 几何 / 预览（`palette_probe.py`、`make_geometry.py`） | ✅ 完全可用 | 纯 Python，跨平台 |
| 写板进 EDA（`push_cli.py`） | ⚠️ 需要 Windows | 嘉立创 EDA 专业版的官方 CLI 目前只有 Windows 桌面客户端 |
| 写板后复核（`probe_fills.py`） | ⚠️ 需要 Windows | 同样依赖 EDA 官方 CLI；离线部分（polys.json 面积）不受限 |

mac / Linux 用户写板的三条路：

1. **云 Windows / 远程 Windows 机器**：装嘉立创 EDA 专业版，把 `polys.json` 传过去跑 `push_cli.py`（推荐，最省事）；
2. **本地 Windows 虚拟机**（Parallels / UTM / VMware）：同上；
3. **半自动**：只跑到 `polys.json` + `preview.png`（mac 上就能做），几何导出 DXF/Gerber 后人工导入嘉立创网页版编辑器。

`push_cli.py` 在非 Windows 上会直接报错并提示上述路径，不会静默失败。

---

## 快速开始（四条命令）

```powershell
# ① 测主色（任何色值都从这里实测，不猜、不沿用上一张图的值）
python scripts/palette_probe.py --src 你的图.png

# ② 几何化（--colors 手填四锚点；--height 60/75/90 用户定）
python scripts/make_geometry.py --src 你的图.png --out out --height 90 `
  --colors "gold:#B38E5D,navy:#243053,lblue:#75A1CE,white:#FFFFFF"

# ③ 写进嘉立创 EDA（先确认 EDA 可见会话 + PCB 已激活；没有会话会自动拉起）
python scripts/push_cli.py --json out/polys.json --snap out/eda_snap.png

# ④ 复核（只读不改板子：层内数量 + 面积对账）
python scripts/probe_fills.py --json out/polys.json
```

产物：`out/polys.json`（板框+三色多边形，mm）、`out/preview.png`（成品模拟，**AI 自检用，不单独发用户**）、`out/compare.png`（原图|模拟并排）、`out/eda_snap.png`（EDA 写板后截图，随成品一起附上，不单独占一轮确认）。给用户看的观感图一律另出真彩模拟图（§停点 1）。

---

## 配色与尺寸：用户怎么选（停点 1）

- **配色**：AI 先跑 `palette_probe.py` 拿真实主色 → 按 SKILL.md §7.4 决策树推导 **固定 3 套**配色（描边金/白、主体阻焊亮暗两档、点缀沉金、白丝印）→ **每套单独一张真彩成品模拟图**发用户挑，图旁只写"阻焊油颜色 + 表面处理"一句。用户也可以直接指定四个色值。
- **尺寸**：**3 档**（小 60 / 中 75 / 大 90mm，`--height`），每档报**长和宽两个数**、最细线宽、细节风险，并**标出推荐哪一档**。用户拍板后才写板。
- **用户改了就返图**：任何改动（换色、改尺寸、去掉某块、改板框）只改他说的那部分，重出图发回去，确认后才写板与送厂。

---

## 目录结构

```
├── SKILL.md          # 完整技能说明书（AI 执行方必读：铁律/流程/失败模式/提示词方法论）
├── README.md         # 本文件：人类与 AI 的入口
├── references/       # 嘉立创官方 API 文档库（273 个文件：120+ 类/62 枚举/70 接口）
└── scripts/
    ├── make_geometry.py   # 图 → polys.json + preview + compare（离线，不碰 EDA）
    ├── palette_probe.py   # 量源图真实主色（离线）
    ├── push_cli.py        # polys.json → 官方 CLI 写板 + [6/6] 复核 + 截图（唯一主通道）
    ├── probe_fills.py     # 写板后复核：层内数量 / 环数 / 面积对账（只读）
    ├── preview.py         # 线稿贴纸专用预览（满彩图勿用，深蓝会被误当墨线）
    ├── make_lineart.py    # 线描图（单色描边）模式
    ├── compose.py         # 出四张给用户拍板的图（分色过程/简化稿/配色方案/尺寸档位）
    ├── push_to_eda.py     # 旧插件桥（备用，弃用为主）
    └── bridge-server.mjs  # 旧桥服务（备用）
```

---

## 给陌生 AI 的执行约定（拿到仓库先读这段）

**推荐：把下面这段提示词连同仓库地址一起发给 AI（成功率最高）：**

```
这是我的开源项目 https://github.com/hdykyyy/pcb-art-board，请按它的 README 自助完成部署：
1. 自动检测本机环境（Python / git / 嘉立创 EDA 专业版），缺什么装什么；
   嘉立创没装就去官网下载安装，装完用 lceda-pro doctor 验证可用
2. 把它装成你当前客户端的 skill（按 README 的客户端目录表，找不到就告诉我你的客户端是什么）
3. 完整读 README 和 SKILL.md，跑通环境自检和最小可跑样例，然后向我报告结果
4. 不要向我的仓库 push 任何改动，有改进建议列出来给我看
5. 我发图之后按 SKILL.md 流程做：中间的量图、分色、封口、简化不用跟我汇报，
   直接出 3 套配色真彩图 + 3 档尺寸（报长宽、标出推荐档）给我挑；
   我如果提了修改或补充要求，照做之后先把图返给我确认，确认了才写板、才送嘉立创
```

三个前提：①仓库**装进 skills 目录并重启客户端**，否则 AI 不会自动用这些脚本；②嘉立创 EDA 专业版可用（`lceda-pro open` 能自动拉起可见窗口）；③网络能访问 GitHub。

1. **先确认它已经装成 skill**：仓库必须被复制进客户端 skills 目录并重启客户端，`SKILL.md` 才会被识别；只克隆不装，第 2~5 条的流程没有任何 AI 会主动执行。**装完要按「第一步」的验证清单走完，并在回复里向用户报告"已装好、已验证"**。
2. **先完整读 `SKILL.md`**，特别是 §0 铁律、§0.5 快速开始、§2 七步流程、§4 失败模式、§7 提示词方法论，不要凭 README 就开始写板。
3. **按"第二步：环境检测与部署"走完再动手**：Python 依赖 → 嘉立创 EDA（缺就装）→ 可见会话 → 最小样例跑通。
4. **全程只在两个点上停**：①**停点 1**——3 套配色真彩图（每套单独一张）+ 3 档尺寸（报长宽、标推荐）+ 拿不准的地方，一次给出，等用户挑定；②**停点 2**——用户提了任何改动或补充要求后，**只改他说的那部分 → 重出图返给他 → 确认了才写板、才送厂**。其余的量图/分色/封口/简化/写板/自检都不汇报进度，写板截图随成品附上即可。只有特别拿不准（结构歧义、断口要不要封、用户约束互相冲突）才开口问一句。
5. **验证靠数据不靠眼睛**：`probe_fills.py --json out/polys.json` 判据通过（层分布、数量、面积；合并填充按脚本说明只对数量层分布）、DRC 仅参考、双面层数对称。
6. **色值永远从源图实测**（palette_probe），换图必须重测，禁止沿用上一张板的值。

## 开源许可

本仓库采用 **[CC BY-NC 4.0（署名-非商业性使用 4.0）](LICENSE)** 许可：

- ✅ **可以直接用、可以改、可以分享**：个人学习、做板、二次开发都免费
- ✅ **需署名**：用到或分享时保留原作者（hdykyyy）和仓库链接
- ❌ **禁止商业盈利**：不得把本仓库或其衍生品用于商业目的（售卖、付费服务、广告变现等）

> 用你生成的板去嘉立创自费打样、自己玩，属于个人非商业使用，没问题；拿它接单赚钱或批量贩卖板子就不行。

## 鸣谢

本项目在矢量几何打磨上借鉴了开源工程 **[anime-pcb-charm](https://gitee.com/xuelianer1218/anime-pcb-charm)**（作者 xuelianer1218）的思路：亚像素圆滑、物理阈值抗碎片、自动分色两簇门槛、金区 20% 免费券提示等。仅借鉴思路，代码为独立自研重写。感谢作者的开源分享。

## 更新维护

正式发布包通过 GitHub Release 分发。将 `pcb-art-board.zip` 解压到客户端的 `skills/pcb-art-board`，保留隐藏清单。下次调用技能时检查新版，默认每天最多检查一次。可以用 `python scripts/self_update.py --check` 查看版本、用 `--now` 立即升级，或用 `PCB_ART_BOARD_SELF_UPDATE=off` 关闭自动更新。

改动先进入主分支。发布时递增 `VERSION` 并推送同版本的 `vX.Y.Z` 标签，GitHub Actions 通过回归后才打包并发布。更新会校验正式发布的 SHA-256 和文件清单，保留上一版备份。本地改过的技能文件会阻止覆盖。


仓库目录即 skill 源目录。改完提交推送：

```powershell
git add -A; git commit -m "改了什么"; git push
```

（国内网络需代理：`$env:HTTPS_PROXY="http://127.0.0.1:<代理端口>"`）

同步到客户端 skills 目录：仓库内容复制到当前客户端的 skills 目录（各客户端路径见「第一步」目录表）。
