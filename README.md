# Ghost Vision（三帧时序残影视觉插件）

让只能看静态图的视觉大模型（VLM），用**单张图的 Token 成本**读懂连续动作、视角转向与运动轨迹。

## 效果对比（VRChat 3D 视角实测）

| 普通单帧抽图（看不出是否在动） | Ghost Vision 三帧残影（55% / 30% / 15%） |
| :---: | :---: |
| ![普通单帧](assets/demo_single_frame.png) | ![三帧时序残影](assets/demo_ghost_3frame.png) |
| 模型只知道「画面里有个角色站在大厅」，无法判断镜头有没有转、往哪边转。 | 虚化残影在右、清晰主体在左——模型单看这一张图就能读出「画面整体向左平移（视角正在向右转）」。 |

## 核心原理

大多数 AI 看视频或看屏幕时，本质是低帧率抽单张图（或者抽帧 + 字幕），相邻两帧之间的动作轨迹会被直接丢掉；如果硬塞多张独立截图，视觉 Token 消耗又会翻倍。

**Ghost Vision** 采用经过实测验证的三层洋葱皮时序残影叠加：

- **最顶层（55%，清晰锐利）**：当前最新帧——「新来的」
- **中间层（30%，保持清晰）**：上一瞬间——「还在的」
- **最底层（15%，轻度虚化 / 可选冷色微偏）**：更早的位置——「走掉的」

把时间顺序压缩进单张图的透明度与清晰度梯度里，模型顺着「虚化残影 → 半透明 → 清晰实体」就能直接读出方向矢量（例如“视角往左转”、“球往下掉→碰地→弹起来”），同时内置**硬切镜头自动重置（Scene-Cut Reset）**，切换场景时不会把两个不相关的画面糊在一起。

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

### 1. 处理本地视频文件
按每秒 8 帧（0.125s/帧，3 帧覆盖 0.25s 紧凑动作窗，转视角不易整屏拖糊）抽取并生成三帧残影图：
```bash
ghost-vision video demo.mp4 -o ./out_ghost --fps 8 --max-frames 12
```

### 2. 手动合并 3 张顺序截图（旧 → 新）
```bash
ghost-vision images frame_1.png frame_2.png frame_3.png -o ghost.jpg
```

### 3. 实时抓取屏幕连拍（适合 VRChat / 游戏陪玩 / 桌面伴侣）
间隔 0.25 秒连抓 3 帧，瞬间合成一张带运动残影的图：
```bash
ghost-vision screen -o live_ghost.jpg --interval 0.25 --monitor 1
```
可选加上 `--tint` 给最底层旧帧增加微弱冷蓝偏色，方便在纯色或高重复纹理画面里区分来路与去路。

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
- `ghost_from_video`：视频抽帧并输出三帧残影序列
- `ghost_from_images`：将多张按时间顺序排列的图合成为单张残影图
- `ghost_capture_screen`：实时连拍屏幕 3 帧并输出单张残影图
- `get_ghost_vision_prompt`：返回教模型理解残影层的系统提示词

---

## Python 调用示例

```python
from PIL import Image
from ghost_vision import GhostConfig, GhostCompositor, compose_ghost_frame

# 方式一：单次合成（顺序：最旧 -> 最新）
frames = [Image.open("t0.png"), Image.open("t1.png"), Image.open("t2.png")]
ghost = compose_ghost_frame(frames)
ghost.save("ghost.jpg")

# 方式二：流式推帧（带自动硬切重置）
compositor = GhostCompositor(GhostConfig(weights=(0.55, 0.30, 0.15), enable_tint=False))
for frame in frames:
    img, is_scene_cut = compositor.push(frame)
```

---

## 极简免安装脚本（Copy-Paste 版）

如果你只想把核心逻辑直接抄进自己的项目、不想装包，看 [examples/minimal_3frame.py](examples/minimal_3frame.py)（40 行纯 Pillow + NumPy，直接跑目录里的 PNG 序列，支持 `--tint`）。

---

## 附赠：给视觉大模型的提示词

```text
你看到的图片经过了「三帧时序残影（Ghost Vision）」叠加处理，用来在单张图里表达连续动作：
- 最清晰、最实的主体（权重 55%）是「当前最新帧」（新来的）；
- 半透明的中层（权重 30%）是「上一瞬间」（还在的）；
- 最淡且带有虚化的底层残影（权重 15%）是「更早的位置」（走掉的）。
请顺着「虚化残影 -> 半透明 -> 清晰实体」的方向来判断物体移动轨迹、视角转向或动作变化，不要把残影误判成多个独立物体。
```
