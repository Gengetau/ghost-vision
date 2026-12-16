# Ghost Vision v0.2.1（三帧时序残影视觉插件）

让只能看静态图的视觉大模型（VLM），用**单张图的 Token 成本**读懂连续动作、视角转向与运动轨迹。

## 效果对比（VRChat 3D 视角实测）

| 普通单帧抽图（看不出是否在动） | Ghost Vision 三帧残影 |
| :---: | :---: |
| ![普通单帧](assets/demo_single_frame.png) | ![三帧时序残影](assets/demo_ghost_3frame.png) |
| 模型只知道「画面里有个角色站在大厅」，无法判断镜头有没有转、往哪边转。 | 虚化残影在右、清晰主体在左——模型单看这一张图就能读出「画面整体向左平移（视角正在向右转）」。 |

---

## v0.2.1 核心升级

1. **差分实色本体 + 忠实原色尾迹（`--mode diff`，默认）**：
   - 静止背景、UI 文字以及**最新帧运动本体保持 100% 实色锐利**，不再把主体压成半透明灰影；
   - 运动掩码基于**未模糊原帧**计算，高纹理草地/字幕背景绝不误判串色；
   - 尾迹保留物体原本色相、仅做逐层降饱和/减亮与底层虚化（避免强染色把黄球染成绿球/橙球），遇全屏转视角自动切强主体防糊混叠。（依然保留 `--mode blend` 经典 55/30/15 模式与可选 `--tint`。）
2. **三档自适应路由（默认开启，支持小目标检测）**：
   - **静止画面**（同时满足全图均值 `< 0.015` 且 3×3 局部峰值 `< 0.09`）→ 输出 100% 纯净原图，绝不误杀 40px 小球/鼠标/远处角色；
   - **连续运动** → 输出 Ghost Vision 残影图；
   - **硬切镜头 / 极速甩枪**（像素差 `>= 0.32`）→ 自动拼成 **1×3 横排三连格**，同样只花 1 张图 Token，却完整保住切镜前后的线索。
3. **2 毫秒数学方向锚点（`motion_hint`）**：
   - 内部基于 2D FFT 相位相关在 ~1–2ms 内算出平移方向、变化强度与静止象限，随 JSON 一并吐出（如 `整体画面向左移动（疑似视角右转），右上区域静止，变化强度 0.14`），彻底治好 VLM 偶尔左右说反的老毛病。
4. **MCP 1.x / 2.x 双兼容 + 一轮直接回图（`ImageContent`）**：
   - 同时兼容新版 `mcp 2.x`（`MCPServer`）与旧版 `mcp 1.x`（`FastMCP`）；
   - `ghost_capture_screen` 和 `ghost_from_images` 默认直接随结果返回 Base64 图片本体，AI **一次工具调用直接睁眼看屏**，省去二次 `read_file` 延迟。
5. **长视频可自定义抽帧策略（Fast-Seek / 区间切片 / 全量可选）**：
   - 支持 `--max-frames` 自由指定采样点数、`--seek-mode auto|fast|full` 自由切换跳点抽帧或全量连续解码，还支持 `--start-sec` / `--end-sec` 只切视频里的指定时间段精细查看，不再写死固定帧数，也不会把长视频狂写几千张 PNG 塞爆硬盘。

---

## 安装

```bash
# 基础安装（命令行 + Python 库，处理图片/视频）
pip install -e .

# 同时启用 MCP 插件服务 + 实时截屏模式
pip install -e ".[all]"
```

> 处理本地视频文件需要系统已安装 `ffmpeg`（或在参数中通过 `--ffmpeg-path` 指定路径）。

---

## 命令行用法（CLI）

### 1. 处理本地视频文件（可自由调采样点数、抽帧模式与时间区间）
```bash
# 按需指定采样点数（自动长视频跳点抽帧）
ghost-vision video demo.mp4 -o ./out_ghost --fps 8 --max-frames 24

# 只要 01:10 ~ 01:25 这 15 秒全量连续解码
ghost-vision video demo.mp4 -o ./out_ghost --seek-mode full --start-sec 70 --end-sec 85
```
想切回经典 `55% / 30% / 15%` 混叠模式：
```bash
ghost-vision video demo.mp4 -o ./out_ghost --mode blend --tint --fps 8 --max-frames 12
```

### 2. 手动合并 3 张顺序截图（旧 → 新）
```bash
ghost-vision images frame_1.png frame_2.png frame_3.png -o ghost.jpg
```

### 3. 实时抓取屏幕连拍（适合 VRChat / 游戏陪玩 / 桌面伴侣）
```bash
ghost-vision screen -o live_ghost.jpg --interval 0.25 --monitor 1
```

### 4. 获取配套 VLM 提示词
```bash
ghost-vision prompt --lang zh
```

---

## 作为 MCP 插件接入（Antigravity / Claude / Cursor / DSH 等）

安装 `pip install -e ".[all]"` 后，在你的 MCP 配置文件中加入：

```json
{
  "mcpServers": {
    "ghost-vision": {
      "command": "ghost-vision-mcp"
    }
  }
}
```

提供 4 个工具：
- `ghost_from_video`：视频抽帧并输出 Ghost Vision 2.0 序列与逐帧 `motion_hint`（长视频自动 Fast-Seek）
- `ghost_from_images`：合并多张顺序图并直接返回 `ImageContent` + `motion_hint`
- `ghost_capture_screen`：实时连拍屏幕 3 帧并一轮直接返回 `ImageContent` + `motion_hint`
- `get_ghost_vision_prompt`：返回教模型理解残影层的系统提示词

---

## Python 调用示例

```python
from PIL import Image
from ghost_vision import GhostConfig, compose_ghost_result

frames = [Image.open("t0.png"), Image.open("t1.png"), Image.open("t2.png")]
res = compose_ghost_result(frames, GhostConfig(mode="diff", adaptive=True))
res.image.save("ghost.jpg")
print(res.mode_used, res.motion.hint)
```

---

## 极简免安装脚本（Copy-Paste 版）

如果你只想把经典三帧残影逻辑直接抄进自己的项目、不想装包，看 [examples/minimal_3frame.py](examples/minimal_3frame.py)（40 行纯 Pillow + NumPy，直接跑目录里的 PNG 序列，支持 `--tint`）。

---

## 附赠：给视觉大模型的提示词

```text
你看到的图片经过了「Ghost Vision 时序残影」处理，用来在单张图里表达连续动作：
- 画面主体与静止背景（UI/文字）保持 100% 清晰实色，代表「当前最新帧」（新来的）；
- 运动物体的尾迹保留物体原本颜色，按时间由远到近呈现「淡且虚化的远残影（t-2）→ 半透明近残影（t-1）→ 清晰实色本体（现在 t0）」；
- 若遇到硬切镜头或剧烈跳变，画面会自动切换为「左→中→右 1×3 横排三连格」；
- 如附带 motion_hint 字段，请结合其中的数学位移方向一起判断，不要把残影误判成多个独立物体。
```
