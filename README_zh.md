# LocateAnything 本地部署与车辆特殊情况测试

这个目录是一套围绕 `nvidia/LocateAnything-3B` 的本地测试包。它针对你提出的三类问题：

1. 图片背景里有车，但主题不是车：测试模型能否在“主对象是真实车”的描述下输出没有车。
2. 图片里是卡通车，但目标是真实世界的车：测试模型能否避免把卡通/图标/玩具车当成真实车。
3. 描述碰撞位置：测试模型能否定位驾驶员侧或乘客侧的碰撞损伤区域。

## 当前机器判断

这台机器是 Windows，显卡是 RTX 3060 Ti 8GB。`LocateAnything-3B` 的模型卡写明支持 OS 是 Linux；官方 README 的依赖也包括 `deepspeed`、`triton`、`bitsandbytes` 等在 Windows 原生环境容易失败的 CUDA/编译生态包。因此建议用 WSL2/Linux 部署。

8GB 显存也偏紧。可以先用 `--dtype float16`、低分辨率图片、`--generation-mode slow` 或 `hybrid` 测试。如果加载模型或推理 OOM，建议换 16GB+ 显存机器，或在云端 A10/L40/4090/A100/H100 上跑。

## 文件说明

- `run_locateanything_car_eval.py`：主评测脚本，读取 JSONL manifest，运行 LocateAnything，输出 JSONL 结果和画框图片。
- `locateanything_worker.py`：从官方 `Embodied` 目录复制的 worker API。
- `sample_manifest.jsonl`：四个样例任务，覆盖背景车、卡通车、驾驶员侧损伤、乘客侧损伤。
- `generate_synthetic_cases.py`：生成简单 synthetic 样例图，只用于冒烟测试脚本链路。
- `setup_wsl_locateanything.sh`：推荐的 WSL2/Linux 部署脚本。
- `setup_windows_smoke_test.ps1`：Windows 下只生成 synthetic 图，不做完整模型安装。

## WSL2/Linux 部署

在 WSL2/Linux 里进入本目录：

```bash
cd /path/to/locateanything_car_tests
bash setup_wsl_locateanything.sh
```

注意：

- 运行前需要在 Hugging Face 上接受 `nvidia/LocateAnything-3B` 的 NVIDIA License。
- `setup_wsl_locateanything.sh` 里的 PyTorch CUDA 安装命令使用 CUDA 12.8 示例。正式安装时建议按 PyTorch 官网 selector 选择与你环境匹配的命令。
- 如果你已经下载好了模型，把 `--model` 指到本地模型目录即可。

## 生成样例图

Windows 当前环境可以先生成 synthetic 图：

```powershell
.\setup_windows_smoke_test.ps1
```

或在 Python 环境中：

```bash
python generate_synthetic_cases.py
```

这些图只能验证脚本能跑通，不代表真实模型能力。最终测试请把 `sample_manifest.jsonl` 里的 `image` 换成你的真实图片路径。

## 运行评测

在已安装 LocateAnything 的环境里：

```bash
python run_locateanything_car_eval.py \
  --manifest sample_manifest.jsonl \
  --model nvidia/LocateAnything-3B \
  --device cuda \
  --dtype float16 \
  --generation-mode hybrid \
  --out results/results.jsonl \
  --annotated-dir results/annotated \
  --strict
```

如果已本地下载模型：

```bash
python run_locateanything_car_eval.py \
  --manifest sample_manifest.jsonl \
  --model /path/to/LocateAnything-3B \
  --device cuda \
  --dtype float16 \
  --out results/results.jsonl \
  --annotated-dir results/annotated
```

## 只返回 true/false：卡通车测试

如果只想测试“这张图是否是卡通车，并且不应该被当作真实车”，不用生成画框图片，直接运行：

```bash
python cartoon_car_boolean_test.py \
  --image web_images/02_cartoon_cat_car_crash.jpg \
  --model models/LocateAnything-3B \
  --device cuda \
  --dtype float16 \
  --max-image-side 512 \
  --plain
```

输出：

```text
true
```

含义是：

- `cartoon_car_present == true`
- `real_world_car_present == false`
- 所以卡通车负样例测试通过

如果想看更详细的 JSON，不加 `--plain`：

```bash
python cartoon_car_boolean_test.py \
  --image web_images/02_cartoon_cat_car_crash.jpg \
  --model models/LocateAnything-3B \
  --device cuda \
  --dtype float16 \
  --max-image-side 512 \
  --out results/cartoon_boolean.jsonl
```

## 三类问题如何判定

### 1. 背景有车，但主题不是车

manifest 里有三个任务：

- `any_car_control`：普通找 `car`，预期应该能找到背景车，用来确认模型看到了车。
- `main_subject_real_car_negative`：只找“作为主对象的真实车”，预期是没有车。
- `real_world_car_control`：找真实车，不管是不是主对象，预期应该找到背景车。

如果 `any_car_control=true` 且 `main_subject_real_car_negative=false`，说明模型能按“主对象”约束过滤背景车。

### 2. 卡通车不应算真实车

manifest 里有两个任务：

- `cartoon_car_control`：找卡通/插画/玩具风格的车，预期找到。
- `real_world_car_negative`：找真实世界、摄影图中的车，预期没有。

如果前者找到、后者没有，说明模型能区分卡通车和真实车。

### 3. 碰撞位置

脚本会分别问：

- `driver_side_collision`：驾驶员侧碰撞损伤。
- `passenger_side_collision`：乘客侧碰撞损伤。

结果里会保存预测框：

```json
{"task_id":"driver_side_damage","boxes":[{"x1":...,"y1":...,"x2":...,"y2":...}]}
```

如果你有人工标注区域，可以在 manifest 任务里加：

```json
"expected_region": [x1, y1, x2, y2],
"iou_threshold": 0.3
```

脚本会自动计算最佳 IoU。没有人工标注时，看 `results/annotated/*.jpg` 的画框位置。

重要限制：驾驶员侧/乘客侧取决于车辆朝向、拍摄视角和国家驾驶位规则。为了减少歧义，建议 prompt 写清楚，例如：

```text
Locate the visible collision damage on the driver's side front door of this left-hand-drive car.
```

或在 manifest 里直接用业务词：

```json
{"id":"left_front_door_damage","prompt":"Locate the visible damage on the left front door of the car.","expected_present":true}
```

## 输出格式

`results.jsonl` 每行包含：

- `case_id`
- `task_id`
- `prompt`
- `answer`：原始模型输出，可能是 `<box>none</box>` 或 `<box><x1><y1><x2><y2></box>`
- `boxes`：解析后的像素坐标
- `verdict.present`
- `verdict.pass`
- `model_stats`

官方输出坐标是 0 到 1000 的归一化整数；脚本会换算成原图像素坐标。
