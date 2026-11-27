# CauPano

局部 RGB 和水平视场角经 Qwen3-VL 可见实例识别与 WildDet3D 三维框估计，得到冻结的 `G_obs`。功能因果模块随后提取原图证据、推断空间归属与活动，求解核心和开放式对象组合，再做区域扩展和间距调整。最终的 `G_full` 为 Edit-2511 提供对象名称与相机坐标系中的 AABB，Control LoRA 在正向 CFG 分支按对象区域路由注意力。

## 安装与资源

在项目根目录安装。现有 CUDA 环境可用 `--no-deps` 安装项目包，或在各环境设置 `PYTHONPATH` 为本项目的 `src` 目录。Edit-2511 与 Qwen3-VL 使用不同的 Transformers 版本。

```bash
# Edit-2511、两阶段缓存与训练、图像生成
python -m pip install '.[edit,data]'
# 在单独的 Qwen3-VL 环境
python -m pip install '.[vl]'
# 在官方 WildDet3D 环境
python -m pip install .
# 如需从 Matterport3D 原始网格构建 GT
python -m pip install '.[gt]'
```

准备本地 Qwen3-VL-8B-Instruct 和 Qwen-Image-Edit-2511 快照。三维观测使用官方 WildDet3D 及其子模块、vis4d CUDA 扩展、`wilddet3d_alldata_all_prompt_v1.0.pt` 和本地缓存的 LingBot-Depth `model.pt`。服务器验证使用 WildDet3D 提交 `1b8aa52b6ff3f00d0ebfa07175efc0c0c440964a`。 [WildDet3D 安装说明](https://github.com/allenai/WildDet3D#installation)

## 从局部 RGB 生成全景

设置以下路径后，在有 BF16 CUDA GPU 的环境运行。三个 Python 路径分别指向 Edit-2511、Qwen3-VL 和 WildDet3D 环境。

```bash
export CAUPANO_PYTHON=/path/to/edit-env/bin/python
export CAUPANO_VL_PYTHON=/path/to/vl-env/bin/python
export CAUPANO_WILDDET_PYTHON=/path/to/wilddet-env/bin/python
export CAUPANO_VL_MODEL=/path/to/Qwen3-VL-8B-Instruct/snapshot
export CAUPANO_WILDDET_REPO=/path/to/WildDet3D
export CAUPANO_WILDDET_CHECKPOINT=/path/to/wilddet3d_alldata_all_prompt_v1.0.pt
export CAUPANO_EDIT_MODEL=/path/to/Qwen-Image-Edit-2511/snapshot
export CAUPANO_PANORAMA=/path/to/checkpoint-epoch015
export CAUPANO_CONTROL=/path/to/control/checkpoint-step008000

bash scripts/infer.sh local.jpg 90 runs/room
```

输出位于 `runs/room/render/panorama.png`。状态和布局位于 `runs/room/completion/world_01/`，其中 `G_full.json` 记录完整对象状态，`objects_aabb.json` 记录相机坐标系 AABB，`final_audit.json` 与 `scm_trace.json` 记录布局决策和模型回答。生成沿用 28 步、CFG 4、按场景 ID 派生随机种子。

`caupano --help` 列出各阶段。已有观测可传给 `prepare-scene --observed`，完整世界状态可传给 `generate --state`。使用同一张 RGB、视场角、种子和观测准备新场景后，`complete-world --scene NEW_SCENE --trace scm_trace.json` 可在 CPU 回放完整布局，包括区域扩展。

## 数据准备

原始数据步骤使用 Matterport3D Polished Arrow 缓存、配套 stitched 元数据和 Matterport3D 原始扫描。 `RAW` 指向含 `v1/scans` 的目录。已生成的配对清单或 GT 数据可直接作为输入。

```bash
caupano index-data --arrow-dir "$ARROW_DIR" --caption-root "$STITCHED_META" --output data/index.jsonl
caupano split-data --manifest data/index.jsonl --raw-root "$RAW" --output data/splits
caupano prepare-pairs --splits data/splits --output data/pairs

caupano prepare-gt --pairs data/pairs --raw-root "$RAW/v1/scans" --output data/gt-candidates
caupano build-gt --candidates data/gt-candidates --raw-root "$RAW/v1/scans" --output data/gt
```

配对阶段固定使用原始 face2，按建筑划分 train/val/test，并估计目标 ERP 的镜像与水平对齐。GT 编译在相机光心坐标系中保留有效对象的米制中心和完整边长，生成实例监督图。复现服务器的 7,390/923 数据及样本顺序时，使用对应的已定稿 GT pack 或已编译的 Control pack。服务器数据包含经核验的几何修复与样本筛选。

## Panorama LoRA

浏览 `prepare-pairs` 输出的 Local 与 ERP 正面预览，确认配准后开始训练。

```bash
caupano cache-panorama --manifest data/pairs/train.jsonl --model "$CAUPANO_EDIT_MODEL" \
  --local-files-only --output cache/panorama
caupano train-panorama --manifest data/pairs/train.jsonl --heldout-manifest data/pairs/heldout.jsonl \
  --condition-cache cache/panorama --model "$CAUPANO_EDIT_MODEL" --local-files-only \
  --alignment-reviewed --output runs/panorama
```

默认训练 15 轮。保留原 epoch015 的步级学习率调度，训练样本 7,521 条时，第 15 轮结束于第 28,215 个优化步。单卡 BF16、batch 1、梯度累积 4、rank/alpha 64、学习率 `5e-5`、warmup 2,350 步。输出为 2048×1024 ERP（宽×高）。Flow 用于全程训练，从第 3 轮起加入权重各为 0.5 的 Cube 和 Yaw。

## Control LoRA

```bash
caupano prepare-control --source data/gt --raw-root "$RAW/v1/scans" \
  --panorama runs/panorama/checkpoint-epoch015 --model "$CAUPANO_EDIT_MODEL" --output data/control
caupano cache-control --pack data/control
bash scripts/train-control.sh data/control runs/control
```

缓存阶段编码 Local、固定扩图指令和对象名称，并生成目标后验。用于 Control 训练的 Panorama 检查点须使用配套的 Edit-2511 快照和项目自带扩图指令。训练使用两张 BF16 GPU 和全局 batch 8，冻结 Edit-2511 与权重为 0.5 的 Panorama LoRA。Control rank/alpha 为 16，学习率为 `5e-5`，warmup 为 100 步。前 1,848 步使用 `Flow + 0.25 × Region`，第 1,849 步起加入 `0.5 × Cube + 0.5 × Yaw`，训练至 8,000 步。

从历史方案的第 1,800 步分支时，传入当时使用的 Control pack 和完整 Cube-only 检查点。优化器状态与全局采样序号会一同续接。新开训练目录即可保留两条独立的训练记录。

```bash
bash scripts/train-control.sh "$MATCHING_CONTROL_PACK" runs/control-yaw \
  --yaw-branch-from "$CUBE_CHECKPOINT_STEP_1800"
```

## 源码结构与测试

| 目录 | 内容 |
| --- | --- |
| `observation/`、`state/` | RGB 观测、功能因果推理、三维布局与状态导出 |
| `matterport/`、`panorama/` | Matterport3D 样本编译、配对缓存和 Panorama LoRA |
| `control/` | 全状态条件编译、训练、区域注意力和全景生成 |
| `backbone/`、`geometry/` | Edit-2511 全景适配、球面采样、投影与损失 |

```bash
python -m unittest discover -s tests -v
```

CPU 测试覆盖场景输入绑定、功能布局、球面接缝、区域权重和注意力、LoRA 梯度。球面监督代码来自 DiT360 提交 `3779fe7965473f6824994c663a0ae7a76bc7aafa`，配对方向校准沿用 PanFusion 中的 py360convert 投影。许可证位于 `licenses/`。
