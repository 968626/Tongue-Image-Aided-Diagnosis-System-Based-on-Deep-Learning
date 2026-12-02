# 基于深度学习的舌象辅助诊断系统
# 源码获取： https://m.tb.cn/h.jqZlwFn?tk=Z73w6RQzgnS 

**Tongue Image Analysis · EfficientNet-B0 · PyQt5 桌面端**

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1.7%2B-EE4C2C?logo=pytorch&logoColor=white)
![PyQt5](https://img.shields.io/badge/GUI-PyQt5-41CD52?logo=qt&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D4?logo=windows&logoColor=white)
![Tasks](https://img.shields.io/badge/Tasks-4%20Classification-1F4E79)

一个面向毕业设计的**中医舌象辅助诊断系统**：上传一张舌象照片，系统用 4 个独立的 EfficientNet-B0 分类模型分别判断**舌色、苔色、裂纹、齿痕**四项特征，输出每一项的置信度，再按特征组合给出中医证候描述，并支持导出 txt 诊断报告。全流程在本地运行，图片不会上传到任何服务器。

> 本项目仅用于学习、毕业设计与科研演示，**不能替代执业医师的临床诊断**。

---

## 目录

- [界面预览](#界面预览)
- [功能特性](#功能特性)
- [快速开始](#快速开始)
- [使用说明](#使用说明)
- [四个分类任务](#四个分类任务)
- [模型与算法](#模型与算法)
- [证候分析规则](#证候分析规则)
- [数据集准备](#数据集准备)
- [项目结构](#项目结构)
- [权重文件说明](#权重文件说明)
- [单独运行与调试](#单独运行与调试)
- [常见问题](#常见问题)
- [已知限制](#已知限制)
- [致谢](#致谢)

---

## 界面预览

| 首页 | 舌象诊断 | 模型训练 |
| --- | --- | --- |
| ![首页](截图/2.png) | ![诊断](截图/1.png) | ![训练](截图/3.png) |

## 功能特性

- **四任务联合推理**：舌色（3 类）、苔色（3 类）、裂纹（2 类）、齿痕（2 类），一图输出四项结论。
- **置信度可视化**：每一项结果都带横向条形图与百分比，置信度低于 60% 自动标为琥珀色，提示该结论可信度偏弱。
- **标注图对照**：在原图左上角叠加"特征：结论 置信度"，一眼核对模型判断与原图区域。
- **证候分析**：基于 3×3×2×2 共 36 种特征组合生成中医证候描述，未收录组合有兜底文案。
- **报告导出**：一键导出 `utf-8-sig` 编码的 txt 报告（特征、置信度、证候分析、免责声明），Windows 记事本打开中文不乱码。
- **GUI 内训练**：不写命令行也能重训任意任务，实时查看 loss / accuracy 曲线、进度条与日志，可随时停止并保存当前权重。
- **推理权重热替换**：训练完成后重启程序即自动优先加载 `weights/latest.pth`，无需改代码。
- **中文字体内置**：`msyhbd.ttc` 保证 matplotlib 图表与界面中文正常显示。

## 快速开始

### 1. 环境要求

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Windows 10 / 11（主开发环境） |
| Python | 3.8 及以上（仓库内含 3.6 / 3.11 的解释器缓存） |
| 深度学习框架 | PyTorch ≥ 1.7.1、torchvision ≥ 0.8.2 |
| GPU | 可选。有 CUDA 时训练与推理自动使用 `cuda:0`，否则回退 CPU |
| 依赖 | PyQt5、numpy、Pillow、matplotlib、opencv-python、scikit-learn、pandas、scipy、seaborn |

### 2. 安装依赖

```bash
# 方式一：使用仓库自带的虚拟环境（已安装好依赖）
tongue_env\Scripts\activate

# 方式二：新建虚拟环境
python -m venv tongue_env
tongue_env\Scripts\activate
pip install -r requirements.txt
```

> PyTorch 建议按 [官网](https://pytorch.org/get-started/locally/) 选择与本机 CUDA 匹配的版本安装，直接 `pip install torch` 得到的是 CPU 版。

### 3. 启动程序

```bash
python Tongue_diagnosis/UI/home.py
```

也可以先进入项目目录再启动：

```bash
cd Tongue_diagnosis
python UI/home.py
```

`home.py` 会把项目根目录写入 `sys.path`，因此**在任意工作目录启动都能正确导入模型模块**；相对路径的图片与字体也按文件位置解析，不依赖当前目录。

## 使用说明

### 诊断流程

1. 首页点击 **进入系统**。
2. 点击 **上传舌象**，选择 JPG / PNG / TIF 格式的舌象照片（建议自然光下、舌体完整露出的正面照）。
3. 点击 **开始鉴定**，四个模型依次推理（模型只加载一次，后续推理复用）。
4. 右侧查看：
   - **识别结果**：舌色 / 苔色 / 裂纹 / 齿痕 四项结论与置信度条；
   - **模型标注图**：原图叠加结论；
   - **证候分析**：按四项特征组合给出的中医描述。
5. 点击 **导出报告**，保存为 txt；点击 **返回** 回到首页。

### 训练流程

1. 首页点击 **模型训练**。
2. 选择训练任务，选择数据集根目录（每个类别一个子文件夹），点 **检查** 确认图片数量与类别数。
3. 设置训练轮数、批大小、学习率、验证集比例、训练设备，可选"冻结主干网络（只训练分类头）"。
4. 点击 **开始训练**，左侧实时输出日志，右侧实时绘制 loss 与验证准确率曲线。
5. 中途需要停止时点击 **停止训练**，当前权重会立即保存。
6. 训练完成后 **重启程序**，检测功能自动使用新生成的 `weights/latest.pth`。

## 四个分类任务

| 任务 | 中文名 | 类别数 | 类别（文件夹 / JSON 键） | 数据量 |
| --- | --- | --- | --- | --- |
| `color` | 舌色分析 | 3 | `crimson`(深红) / `red`(淡红) / `white`(淡白) | 5992 张（1594 / 2998 / 1400） |
| `coated` | 苔色分析 | 3 | `nocoated`(无苔) / `white`(白苔) / `yellow`(黄苔) | 需自行准备（仓库未附） |
| `crack` | 裂纹分析 | 2 | `crack`(有裂纹) / `normal`(无裂纹) | 5992 张（1975 / 4017） |
| `indent` | 齿痕分析 | 2 | `indentation`(有齿痕) / `normal`(无齿痕) | 5992 张（2599 / 3393） |

界面把模型输出的英文类别映射为中文结论：

- `color`：`red` → 淡红舌，`white` → 淡白舌，其余 → 深红舌
- `coated`：`white` → 白苔，`yellow` → 黄苔，其余 → 无苔
- `crack`：`crack` → 裂纹舌，其余 → 无裂纹
- `indent`：`normal` → 无齿痕，其余 → 齿痕舌

## 模型与算法

### 推理流水线

```mermaid
flowchart LR
    A[舌象图片] --> B[PIL 转 RGB]
    B --> C[Resize 224 + CenterCrop 224]
    C --> D1[EfficientNet-B0 舌色]
    C --> D2[EfficientNet-B0 苔色]
    C --> D3[EfficientNet-B0 裂纹]
    C --> D4[EfficientNet-B0 齿痕]
    D1 --> E1[Softmax 置信度]
    D2 --> E2[Softmax 置信度]
    D3 --> E3[Softmax 置信度]
    D4 --> E4[Softmax 置信度]
    E1 --> F[特征映射为中文结论]
    E2 --> F
    E3 --> F
    E4 --> F
    F --> G[36 组合规则 → 证候分析]
    G --> H[界面展示 / txt 报告]
```

### 预处理与数据增强

- 推理：`Resize(224)` → `CenterCrop(224)` → `ToTensor()`，**不做归一化**（与训练保持一致）。
- 训练：`RandomResizedCrop(224)` → `RandomHorizontalFlip()` → `ToTensor()`。
- 数据集读取时统一 `Image.convert("RGB")`，兼容灰度图与带透明通道的 PNG。
- 图片格式支持 `jpg / jpeg / png / tif / tiff / bmp`。

### 模型

- 主干：**EfficientNet-B0**（`effcient_Net/efficientNet/model.py` 中的 `efficientnet_b0`），输入 `224×224×3`。
- 输出层：每个任务独立的分类头（3 / 3 / 2 / 2 类）。
- 预训练：加载 ImageNet 权重 `efficientNet/efficientnetb0.pth`，只加载形状匹配的层，分类层按任务类别数重建。
- 四个任务**各自独立一套模型与权重**，互不共享参数。

### 训练策略（`effcient_Net/train_core.py`）

| 项目 | 取值 |
| --- | --- |
| 损失函数 | 交叉熵 `CrossEntropyLoss` |
| 优化器 | `SGD`，`momentum=0.9`，`weight_decay=1e-4` |
| 学习率调度 | 余弦退火 `LambdaLR`，`lrf=1e-4` |
| 默认轮数 | 30 |
| 默认批大小 | 10 |
| 默认学习率 | 1e-4 |
| 验证集比例 | 0.2，按类别内部随机划分（`seed=1`，可复现） |
| 冻结训练 | 勾选后仅训练 `features.top` 与 `classifier` |
| 权重保存 | 每轮覆盖 `weights/latest.pth`；验证准确率创新高时写 `weights/best.pth` |

> 划分时每个类别至少保留 1 张训练图，避免验证集把某个类别掏空；每个任务要求类别文件夹数量与任务定义的类别数**完全一致**，否则训练前即报错。

### 推理时的权重选择

```
weights/latest.pth    ← 存在则优先使用（GUI 训练产出）
weights/model-29.pth  ← 不存在 latest.pth 时回退到原始权重
```

四个推理模块（`color_predict.py` / `coated_predict.py` / `crack_predict.py` / `indent_predict.py`）结构完全一致：模块级缓存模型与类别映射，首次调用加载、后续复用；对外只暴露 `main(path) -> (类别名, 置信度)`。

## 证候分析规则

四项特征共 `3 × 3 × 2 × 2 = 36` 种组合，`UI/home.py` 用规则链逐一匹配，命中后输出"舌象描述 + 证候分析"；未收录的组合走兜底文案。部分典型规则：

| 舌色 | 苔色 | 裂纹 | 齿痕 | 系统给出的证候提示 |
| --- | --- | --- | --- | --- |
| 淡白舌 | 白苔 | 无 | 有 | 表证、寒证，主脾虚、血虚，水湿内盛证 |
| 淡白舌 | 白苔 | 有 | 有 | 燥热伤津，阴液亏损，脾虚湿侵，脾失健运 |
| 淡白舌 | 黄苔 | 无 | 无 | 血虚，主里证、热证 |
| 淡红舌 | 白苔 | 无 | 无 | 心气充足，胃气旺盛，气血调和，常见于正常人或病情轻浅阶段 |
| 淡红舌 | 无苔 | 有 | 无 | 虚热证，精血亏虚或阴津耗损，舌体失养 |
| 淡红舌 | 黄苔 | 无 | 有 | 气虚证或脾虚证，气血不足，风寒化热入里 |
| 深红舌 | 无苔 | 有 | 无 | 热症，热盛伤津，邪热内盛，阴液大伤，阴虚火旺 |
| 深红舌 | 黄苔 | 无 | 有 | 热症，温热病热入营血，或脏腑内热炽盛，水湿内盛证 |

> 规则只是把模型输出映射为可读文本，不参与任何模型判断，也不构成医学结论。

## 数据集准备

### TonguExpert → 四任务文件夹

`tools/prepare_tongue_dataset.py` 把 TonguExpert 数据库转换成训练窗口需要的"每类一个子文件夹"结构：

```bash
python Tongue_diagnosis/tools/prepare_tongue_dataset.py --data-root "数据目录/TonguExpertDatabase" --dry-run
python Tongue_diagnosis/tools/prepare_tongue_dataset.py --data-root "数据目录/TonguExpertDatabase"
```

- 默认读取 `Phenotypes/L2_Labels_Predict.txt`（5992 条全覆盖预测标签）；`--source manual` 使用人工标注（样本少且缺负类）。
- 标签列与类别映射：

| 任务 | 标签列 | 原始值 → 类别文件夹 |
| --- | --- | --- |
| 舌色 | `zhi` | `regular`→`red`，`dark`→`crimson`，`light`→`white` |
| 苔色 | `tai` | `white`→`white`，`yellow` / `light_yellow`→`yellow` |
| 裂纹 | `fissure` | `light` / `severe`→`crack`，`None`→`normal` |
| 齿痕 | `tooth_mk` | `light` / `severe`→`indentation`，`None`→`normal` |

- 图片默认用**硬链接**写入 `data/`，不额外占磁盘；跨盘时自动退化为复制。
- `--max-per-class` 可限制每类数量，`--tasks` 可只转换部分任务。

### TMC-Tongue → 苔色三分类

`tools/prepare_tmc_dataset.py` 从 COCO 标注中提取苔色类别，映射为 `white` / `yellow` / `nocoated`：

```bash
python Tongue_diagnosis/tools/prepare_tmc_dataset.py --data-root "数据目录/TMC-Tongue" --dry-run
python Tongue_diagnosis/tools/prepare_tmc_dataset.py --data-root "数据目录/TMC-Tongue"
```

同一张图同时存在两种以上苔色标注时视为标签冲突，直接跳过。

### 手工组织数据集

不跑脚本也可以，只要保证目录结构如下（子文件夹名需与 `class_indices.json` 的类别集合一致，顺序可不同）：

```
数据集根目录/
├── 类别A/
│   ├── 1.jpg
│   └── 2.png
└── 类别B/
    ├── 3.jpg
    └── 4.tif
```

## 项目结构

```text
Tongue_diagnosis-main/
├── Tongue_diagnosis/                     # 主项目
│   ├── UI/
│   │   ├── home.py                       # 程序入口：三窗口装配与诊断/导出逻辑
│   │   ├── home_page.py                  # 首页 UI（纯代码构建）
│   │   ├── home_page.ui                  # 首页 Qt Designer 源文件
│   │   ├── seg_tongue_work.py            # 诊断界面 UI + 置信度条组件
│   │   ├── seg_tongue_work.ui            # 诊断界面 Qt Designer 源文件
│   │   ├── train_window.py               # 训练窗口（QThread + matplotlib 曲线）
│   │   ├── tongue_predict.py             # 四模型联合推理的命令行演示
│   │   ├── imgShow.py                    # 图像显示小工具
│   │   └── img/                          # 界面配图（背景、示例）
│   ├── effcient_Net/
│   │   ├── efficientNet/                 # EfficientNet-B0 实现、ImageNet 预训练权重
│   │   │   ├── model.py                  # 网络定义
│   │   │   ├── train.py / predict.py     # 上游示例脚本
│   │   │   ├── my_dataset.py / utils.py  # 数据集与训练工具
│   │   │   ├── class_indices.json
│   │   │   └── efficientnetb0.pth        # ImageNet 预训练权重（约 20.4 MB）
│   │   ├── train_core.py                 # 统一训练核心（GUI 与脚本共用）
│   │   ├── tongue_predict.py             # 早期联合推理脚本
│   │   ├── tongue_color/                 # 舌色：推理 / 训练 / 验证 / 类别映射 / 权重
│   │   ├── tongue_coated/                # 苔色
│   │   ├── tongue_crack/                 # 裂纹
│   │   └── tongue_indentation/           # 齿痕
│   ├── tools/
│   │   ├── prepare_tongue_dataset.py     # TonguExpert 标签 → 文件夹
│   │   └── prepare_tmc_dataset.py        # TMC-Tongue COCO → 苔色三分类
│   ├── gan_test/                         # GAN 图像增强实验（未接入主流程）
│   ├── data/                             # 数据集（raw + 各任务文件夹）
│   ├── image_enhance.py                  # 缩放 / 旋转 / 翻转 / 亮度 / 平移 / 加噪
│   ├── pretreatment.py                   # 预处理与增强的可视化示例
│   ├── mean_variance.py                  # 数据集均值方差统计
│   ├── msyhbd.ttc                        # 中文字体（matplotlib / 界面）
│   └── user_load.jpg                     # 默认占位图
├── rednote-tongue-bishe/                 # 项目宣传页（HTML，可选，与主程序无关）
├── .screenshots/                         # README 截图
├── requirements.txt
├── 基于机器学习的舌苔检测.docx            # 论文正文
├── 毕业设计（论文）开题报告.docx
└── README.md
```

## 权重文件说明

| 文件 | 大小 | 说明 |
| --- | --- | --- |
| `efficientNet/efficientnetb0.pth` | ≈20.4 MB | ImageNet 预训练主干，训练时作为初始化 |
| `tongue_color/weights/model-29.pth` | ≈15.6 MB | 原始舌色权重（旧版训练产出） |
| `tongue_color/weights/latest.pth` / `best.pth` | ≈15.6 MB | GUI 重训产出，`latest` 优先生效 |
| `tongue_coated/weights/model-29.pth` | ≈15.6 MB | 苔色权重 |
| `tongue_crack/weights/model-29.pth` | ≈15.6 MB | 裂纹权重 |
| `tongue_indentation/weights/model-29.pth` | ≈15.6 MB | 齿痕权重 |

- 每个任务的权重目录还包含 `runs/` 下的 TensorBoard 事件文件（旧版训练脚本遗留），不影响推理。
- 权重文件较大，提交到 Git 时建议使用 [Git LFS](https://git-lfs.com/) 管理。

## 单独运行与调试

```bash
# 以下命令需先进入 Tongue_diagnosis 目录（包内使用 effcient_Net.xxx 绝对导入）
cd Tongue_diagnosis

# 单个模型对一张图片推理（返回 (类别, 置信度)）
python -m effcient_Net.tongue_color.color_predict "path/to/tongue.jpg"
```

`effcient_Net/tongue_predict.py` 与 `UI/tongue_predict.py` 是对四个模型联合推理的演示脚本，默认读取 `../data/test/xxx.png` 并用 matplotlib 展示结果——需要先把测试图片放到对应位置。

旧版单任务训练脚本（如 `tongue_color/color_train.py`、`color_val.py`）依赖 TensorBoard 与特定的 `data_path` / `weights` 参数，仅作参考。日常重训请使用 GUI 中的"模型训练"或直接调用 `train_core.train(config)`。

### 最小调用示例

在 `Tongue_diagnosis` 目录下运行：

```python
from effcient_Net import train_core

train_core.train({
    "task": "crack",              # color / coated / crack / indent
    "data_root": r"data\tongue_crack",
    "epochs": 30,
    "batch_size": 10,
    "lr": 1e-4,
    "val_rate": 0.2,
    "freeze_layers": False,
    "device": "cuda:0",           # 或 "cpu"
    "seed": 1,
}, log=print)
```

## 常见问题

**Q：启动报 `OMP: Error #15: Initializing libiomp5md.dll`？**
A：`UI/home.py` 已设置 `KMP_DUPLICATE_LIB_OK=TRUE`。若在别处复现，启动前设置同名环境变量即可。

**Q：界面中文显示为方块？**
A：确认 `Tongue_diagnosis/msyhbd.ttc` 存在；训练窗口会把它注册进 matplotlib 字体管理器。

**Q：点"开始训练"提示"类别数量不匹配"？**
A：数据集根目录下的类别子文件夹数必须等于任务定义值（舌色 3 / 苔色 3 / 裂纹 2 / 齿痕 2），多一个或少一个都会被拦下。

**Q：提示"训练集或验证集为空"？**
A：每个类别至少需要 2 张图片（1 张训练 + 1 张验证）。

**Q：训练好了但检测结果没变？**
A：新权重写入 `weights/latest.pth`，需**重启程序**才会重新加载；推理模块会缓存已加载的模型。

**Q："上传舌象"打开后目录不是 `data/test`？**
A：`data/test` 目录在仓库中不存在时会自动回退到项目根目录，放入测试图片即可。

**Q：没有 GPU 能跑吗？**
A：可以，推理与训练都会自动回退 CPU，只是训练速度明显更慢。

**Q：为什么四项置信度都偏低？**
A：四项是独立模型，各自 softmax 只在自己任务的类别间归一化；置信度低于 60% 时界面会标为琥珀色，建议更换更清晰的正面舌象照片。

## 已知限制

- **无统一评测脚本**：仓库未附带标准的测试集划分与指标计算流程，README 不提供准确率数字；如需评估，请自行按任务划分验证集，用 `train_core` 的验证逻辑或 `efficientNet/utils.py` 的 `evaluate` 计算。
- **苔色数据缺失**：`data/tongue_coated/` 未随仓库提供，苔色模型仅有已训练权重，重训需自行准备三类数据（可用 `prepare_tmc_dataset.py`）。
- **规则驱动证候分析**：36 种组合按字典式 if 链匹配，覆盖的表述有限，未命中时输出兜底提示；规则与医学共识的一致性未经专家评审。
- **单图单舌**：未做舌体分割与多舌检测，图片中含多张舌象或大量干扰背景时效果会下降。
- **GAN 模块未接入**：`gan_test/` 只是数据增强/生成实验代码，不属于诊断流水线。
- **仅 Windows 验证**：PyQt5 + 中文字体的路径处理以 Windows 为主，其他平台需自行调整字体与路径。


**免责声明**：本项目为毕业设计作品，所有输出均由模型与固定规则自动生成，仅用于技术演示与学习交流，不构成任何医疗建议、诊断或治疗方案。如有健康问题，请咨询执业医师。
