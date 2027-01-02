# HyFF

HyFF v1.5 是腾讯混元推出的一系列材料与分子神经网络力场。mliport 暴露其中四个材料模型：

| 模型 | 发布 | 说明 |
|---|---|---|
| `mat-flash` | `hyff-v0.2.0` | 快速材料模型（11.9 MB） |
| `mat-pro` | `hyff-v0.2.0` | 高精度材料模型（97.5 MB） |
| `mat-flash-omat` | `hyff-v0.2.0` | OMat24 预训练材料模型 |
| `mat-pro-omat` | `hyff-v0.2.0` | OMat24 预训练材料模型 |

分子模型（`mol-flash`、`mol-pro`、`presto`–`largo`）会被拒绝。模型族从检查点的
架构 JSON 判断，而不是文件名，因此由受支持材料模型微调得到的检查点仍会被接受。

## 安装

<!-- BEGIN GENERATED: environment -->
| 环境 | Python | 运行时 |
|---|---|---|
| `.venv-mace` | 3.11, 3.12, 3.13 | `hyff @ git+https://github.com/Tencent-Hunyuan/Hyra-results.git@30df54464935dd02e90e17560634560b58b04285#subdirectory=AI4Science/hyff` (torch 2.8.0) |

```bash
./scripts/install_mliport.sh --engines hyff --device auto
```
<!-- END GENERATED -->

HyFF 与 MACE 共用 `.venv-mace`（torch 2.8.0 固定版本一致；安装器会在导入时校验
共享环境的兼容性）。它的安装步骤是 Git 依赖，会经过安装器的 GitHub 检查。

## 下载权重与 MODEL_PATH

权重不随包分发。上游包可以同时获取 `.safetensors` 权重文件和同名的架构 `.json`：

```bash
.venv-mace/bin/hyff download mat-flash
.venv-mace/bin/hyff download mat-pro
.venv-mace/bin/hyff download mat-flash-omat
.venv-mace/bin/hyff download mat-pro-omat
```

然后把两个文件复制到仓库的 `models/hyff/` 目录，命名为
`models/hyff/<model>.safetensors` 和 `models/hyff/<model>.json`。请使用不同的文件名：
上游缓存中每个默认文件都叫 `weights.safetensors`，这些同名文件在 `models/` 查找中会冲突。

`MODEL_PATH` 必须是 `.safetensors` 文件，且同名的 `.json` 必须位于旁边。mliport 会对
两个文件分别计算哈希并记入模型身份，也绝不会因为模型关键词让 HyFF 下载权重。

## 固定的 profile

<!-- BEGIN GENERATED: profiles -->
| Profile | 标识 | dtype | task | head | 模型 SHA-256 |
|---|---|---|---|---|---|
<!-- END GENERATED -->

## 推理

- `HYFF_ENGINE = eager`（默认）：CPU 或 GPU 上的原生 PyTorch FP32。
- `HYFF_ENGINE = fast`：仅限 CUDA，始终以 `precision="fp32"` 运行；不暴露
  `fp16` 与 `tf32x3`。首次调用会在本次运行的结构上与 eager 模型做一致性门
  （|ΔE| ≤ 1e-6 eV/atom，max|ΔF| ≤ 1e-4 eV/Å），失败则拒绝运行。上游 fast 引擎
  在大幅晶胞变化后会静默回退到 eager，因此 NPT 与晶胞优化拒绝使用 `fast`。
  `batch` 总是使用 `eager`。
- HyFF 仅支持中性单重态：计算器以 `charge=0, multiplicity=1` 创建。电荷不为零或
  多重度/`spin` 不为 1 的结构会被拒绝；其他模型约定的 `spin` 值绝不会传给把
  `spin` 当作多重度的 HyFF。
- `--d3` 只允许搭配 `d3_xc=pbe`。
- 状态：上游说明其结果是在 NVIDIA H20 GPU 上记录的，且“其他 GPU 未测试”。mliport
  第二轮的实机验收已在 Tesla V100-SXM2-16GB 上通过四个材料模型（`eager` 与 `fast`，
  以及单点、10 步 NVE、五 image NEB、10 步 NPT 和 CPU/GPU 一致性）；H20 之外的其它 GPU
  仍视为未验证。

## 运行

```bash
.venv-mace/bin/mliport sp structure.cif \
  --model models/hyff/mat-flash.safetensors --model-type hyff --device cuda:0
```

```ini
MODEL_TYPE = HYFF
MODEL_PATH = models/hyff/mat-flash.safetensors
TASK = bulk
# HYFF_ENGINE = eager  # eager | fast (CUDA only)
```

## 许可证

- **上游代码：** `hyff` 采用 Apache-2.0（来自 `AI4Science/hyff/pyproject.toml` 与仓库许可证，读取于 2027-01-01）。
- **模型权重：** `hyff-v0.2.0` 发布资产遵循仓库许可证声明（Apache-2.0；读取于 2027-01-01）。

mliport 使用 MIT 许可证。上游软件和模型需要单独引用；见[引用](../citations.md)。
