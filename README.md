# LocateAnything Car Tests

这个仓库是一个围绕 NVIDIA `LocateAnything-3B` 的车辆特殊场景测试项目。项目本身不包含模型权重，只包含部署脚本、测试脚本、manifest、样例图片和结果解析逻辑。

目标是验证模型在以下场景中的表现：

- 背景里有车，但图片主体不是车时，模型是否会误判。
- 图片里是卡通车/插画车/玩具车时，模型是否能避免把它当成真实世界车辆。
- 事故车辆中，模型是否能根据 prompt 定位驾驶员侧、乘客侧或可见碰撞损伤区域。
- 同一张图里同时包含卡通车和真实车时，模型能否分别识别两类目标。

## 模型说明

本项目使用的是：

- 模型：[`nvidia/LocateAnything-3B`](https://huggingface.co/nvidia/LocateAnything-3B)
- 官方代码：[`NVlabs/Eagle/Embodied`](https://github.com/NVlabs/Eagle/tree/main/Embodied)
- 模型类型：视觉语言定位 / grounding 模型
- 输出形式：`<box><x1><y1><x2><y2></box>` 或 `<box>None</box>`

LocateAnything 不是普通的图片分类模型。它的使用方式是：

```text
输入 = 图片 + prompt
输出 = 符合 prompt 的目标框，或者 None
```

因此本项目把模型输出进一步包装成业务更容易使用的：

```text
有目标框 = true
没有目标框 = false
```

## 重要限制

模型权重约 7.8GB，不适合直接上传到 GitHub。GitHub 普通仓库也不允许单个大文件超过 100MB，因此本仓库只保存代码和下载脚本，模型需要用户本地下载。

`LocateAnything-3B` 的 Hugging Face 页面说明模型使用 NVIDIA License，主要用于非商业研究和开发场景。使用前需要确认自己符合 license 要求，并在 Hugging Face 上接受模型许可。

本项目在 RTX 3060 Ti 8GB 上测试过。原图推理容易 CUDA OOM，因此脚本默认支持通过 `--max-image-side` 缩小输入图片。低分辨率可以降低显存压力，但也可能影响细节识别。

## 目录结构

```text
.
├── README.md
├── README_zh.md
├── WEB_IMAGE_SOURCES.md
├── locateanything_worker.py
├── run_locateanything_car_eval.py
├── cartoon_car_boolean_test.py
├── generate_synthetic_cases.py
├── setup_wsl_conda_locateanything.sh
├── setup_wsl_locateanything.sh
├── setup_windows_smoke_test.ps1
├── sample_manifest.jsonl
├── web_manifest.jsonl
├── sample_images/
└── web_images/
```

不应该提交到 GitHub 的目录：

```text
.venv/
external/
models/
results/
web_annotated_*/
```

这些已经写入 `.gitignore`。

## 推荐环境

推荐使用 WSL2 / Ubuntu 或 Linux 机器运行：

- Python 3.11
- CUDA GPU
- Conda / Miniforge
- PyTorch CUDA 版本
- Hugging Face CLI

Windows 原生环境不推荐直接部署，因为官方依赖里包含 `deepspeed`、`triton`、`bitsandbytes` 等 Linux/CUDA 生态包，Windows 下容易遇到安装问题。

## 1. 克隆仓库

```bash
git clone https://github.com/ZebangLI/LocateAnything-Car-Tests.git
cd LocateAnything-Car-Tests
```

如果是在 Windows + WSL 中使用，建议把项目放在 WSL 的 home 目录，而不是 `/mnt/c/...`。例如：

```bash
cd ~
git clone https://github.com/ZebangLI/LocateAnything-Car-Tests.git
cd LocateAnything-Car-Tests
```

不要在 Windows 桌面路径 `/mnt/c/Users/...` 下安装 Python 环境或克隆模型依赖，否则可能遇到权限、符号链接或 git lock 问题。

## 2. 一键部署环境和下载模型

推荐使用 conda 脚本：

```bash
bash setup_wsl_conda_locateanything.sh
```

这个脚本会做以下事情：

- 安装 Miniforge 到 `~/miniforge3`
- 创建 `locateanything-py311` 环境
- 安装 Python 3.11
- 安装 CUDA PyTorch
- 安装 `numpy==1.26.4`
- 克隆 NVIDIA Eagle 到 `external/eagle`
- 安装 `external/eagle/Embodied`
- 下载 `nvidia/LocateAnything-3B` 到 `models/LocateAnything-3B`

如果 Hugging Face 提示没有权限，先登录并接受模型 license：

```bash
hf auth login
```

然后打开模型页面接受条款：

```text
https://huggingface.co/nvidia/LocateAnything-3B
```

再手动下载：

```bash
hf download nvidia/LocateAnything-3B --local-dir models/LocateAnything-3B
```

## 3. 激活环境

以后每次运行前先激活环境：

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate locateanything-py311
```

## 4. 运行完整车辆测试

运行网上样例图测试：

```bash
python run_locateanything_car_eval.py \
  --manifest web_manifest.jsonl \
  --model models/LocateAnything-3B \
  --device cuda \
  --dtype float16 \
  --generation-mode slow \
  --max-new-tokens 512 \
  --max-image-side 512 \
  --out results/web_results_512.jsonl \
  --annotated-dir results/web_annotated_512
```

输出：

```text
results/web_results_512.jsonl
results/web_annotated_512/
```

`results/web_results_512.jsonl` 是机器可读结果；`results/web_annotated_512/` 是画框图片。

如果显存足够，可以把 `--max-image-side` 提高到 768：

```bash
python run_locateanything_car_eval.py \
  --manifest web_manifest.jsonl \
  --model models/LocateAnything-3B \
  --device cuda \
  --dtype float16 \
  --generation-mode slow \
  --max-new-tokens 512 \
  --max-image-side 768 \
  --out results/web_results_768.jsonl \
  --annotated-dir results/web_annotated_768
```

## 5. 只返回 true/false：卡通车测试

如果只想测试“卡通车是否会被误判成真实车”，运行：

```bash
python cartoon_car_boolean_test.py \
  --image web_images/02_cartoon_cat_car_crash.jpg \
  --model models/LocateAnything-3B \
  --device cuda \
  --dtype float16 \
  --max-image-side 512 \
  --expect cartoon_only \
  --plain
```

输出示例：

```text
true
```

含义：

- 模型找到了卡通车。
- 模型没有把卡通车当成真实世界车辆。
- 这个测试通过。

不加 `--plain` 可以看到详细 JSON：

```bash
python cartoon_car_boolean_test.py \
  --image web_images/02_cartoon_cat_car_crash.jpg \
  --model models/LocateAnything-3B \
  --device cuda \
  --dtype float16 \
  --max-image-side 512 \
  --expect cartoon_only
```

输出字段包括：

```json
{
  "cartoon_car_present": true,
  "real_world_car_present": false,
  "pass": true
}
```

## 6. 混合测试：同一张图里有卡通车和真实车

如果图片里同时包含卡通车和真实车，可以用：

```bash
python cartoon_car_boolean_test.py \
  --image web_images/06_mixed_real_and_cartoon_car.jpg \
  --model models/LocateAnything-3B \
  --device cuda \
  --dtype float16 \
  --max-image-side 768 \
  --expect mixed \
  --real-world-label vehicle
```

这里的 `--expect mixed` 表示期望：

```text
cartoon_car_present == true
real_world_car_present == true
```

`--real-world-label vehicle` 会把真实车 prompt 从较窄的 `car` 扩展为更宽的 `vehicle`，并包含 damaged/crashed vehicle，更适合事故车图片。

## 7. 使用自己的图片

把图片放进 `web_images/` 或新建一个自己的目录，例如：

```text
my_images/
```

然后新建或修改 manifest：

```json
{"id":"my_cartoon_test","image":"my_images/cartoon_car.jpg","tasks":[{"id":"cartoon_car_control","preset":"cartoon_car","expected_present":true},{"id":"real_world_car_negative","preset":"real_world_car","expected_present":false}]}
```

再运行：

```bash
python run_locateanything_car_eval.py \
  --manifest my_manifest.jsonl \
  --model models/LocateAnything-3B \
  --device cuda \
  --dtype float16 \
  --max-image-side 512 \
  --out results/my_results.jsonl \
  --annotated-dir results/my_annotated
```

## 8. Manifest 字段说明

每一行是一个 JSON object：

```json
{
  "id": "case_name",
  "image": "web_images/example.jpg",
  "notes": "optional notes",
  "tasks": [
    {
      "id": "task_name",
      "preset": "real_world_car",
      "expected_present": true
    }
  ]
}
```

支持的 preset：

```text
any_car
real_world_car
main_subject_real_world_car
cartoon_car
driver_side_collision
passenger_side_collision
```

也可以不用 preset，直接写 prompt：

```json
{"id":"damage","prompt":"Locate the visible damage on the left front door of the vehicle.","expected_present":true}
```

## 9. 当前初步测试结论

基于已有样例图，初步观察如下：

- 卡通车和真实车区分：表现较好。单独卡通车测试中，模型能识别卡通车，并且没有把它当作真实世界车辆。
- 背景有车但主体不是车：不稳定。模型能看到背景车辆，但不一定能严格遵守“只有车是主体才算”的约束。
- 碰撞损伤区域：能定位明显损伤，但驾驶员侧/乘客侧描述容易受拍摄角度、车辆朝向、国家左右舵规则影响。
- 严重事故车：用 `car` prompt 可能不稳定，建议改用更宽泛的 `vehicle` prompt，并明确包含 damaged/crashed vehicles。

建议把业务判断拆成两层：

```text
第一层：LocateAnything 根据 prompt 找框。
第二层：代码根据是否有框、框位置、框大小、人工标注 IoU 等规则判断 true/false。
```

## 10. 常见问题

### CUDA out of memory

降低输入尺寸：

```bash
--max-image-side 512
```

如果仍然 OOM，可以继续降低：

```bash
--max-image-side 384
```

### 推理很慢

第一次运行会加载模型和初始化 CUDA，可能很慢。RTX 3060 Ti 8GB 上使用 SDPA fallback 时速度会明显慢于官方高端 GPU 结果。

### WSL 中不要在 /mnt/c 跑安装

如果在 `/mnt/c/Users/...` 中运行，可能遇到 `.venv`、`git clone`、`chmod`、`config.lock` 等问题。建议放到：

```bash
~/LocateAnything-Car-Tests
```

### 找不到模型

确认模型目录存在：

```bash
ls models/LocateAnything-3B
```

如果不存在，重新下载：

```bash
hf download nvidia/LocateAnything-3B --local-dir models/LocateAnything-3B
```

## 参考链接

- [NVlabs/Eagle Embodied README](https://github.com/NVlabs/Eagle/tree/main/Embodied)
- [nvidia/LocateAnything-3B on Hugging Face](https://huggingface.co/nvidia/LocateAnything-3B)
- [PyTorch Get Started Locally](https://pytorch.org/get-started/locally/)
- [GitHub large file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
