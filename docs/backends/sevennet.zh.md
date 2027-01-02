# SevenNet

SevenNet 是一种在大型材料数据集上训练的神经网络原子间势。mliport 通过
`sevenn==0.13.0` 加载检查点，并记录实际使用的任务（modal）、精度和设备。

## 安装

<!-- BEGIN GENERATED: environment -->
| 环境 | Python | 运行时 |
|---|---|---|
| `.venv` | 3.11, 3.12, 3.13 | `sevenn==0.13.0` (torch 2.13.0) |

```bash
./scripts/install_mliport.sh --engines sevennet --device auto
```
<!-- END GENERATED -->

SevenNet 与 UMA 共用 `.venv`。安装其中任一引擎都会把 mliport 和自身依赖包安装到
同一环境；安装器的共享约束会保持各版本固定一致。

## 固定的 profile

<!-- BEGIN GENERATED: profiles -->
| Profile | 标识 | dtype | task | head | 模型 SHA-256 |
|---|---|---|---|---|---|
<!-- END GENERATED -->

## 可选的 cuEquivariance 加速

`ACCELERATOR = cueq`（`--accelerator cueq`）会为 SevenNet 设置
`enable_cueq=True`。cuEquivariance 默认不安装；缺少包时的报错会给出使用环境
`mliport-constraints.txt` 固定的确切 `uv pip install` 命令
（`cuequivariance==0.6.1`、`cuequivariance-torch==0.6.1`、
`cuequivariance-ops-torch-cu12==0.6.1`；Python 3.13 没有 ops wheel）。在 CUDA 上
ops 库必须能导入；mliport 会直接拒绝而不是使用慢速通用回退。

## 模型与任务

- 单任务检查点（例如 `checkpoint_7net_nano_5.5.pth`）不使用 `HEAD`。给单任务
  检查点传 `HEAD` 会报错，因为上游会静默忽略它。
- 多任务检查点（`checkpoint_sevennet_omni.pth`）必须显式指定 `HEAD`/`--head`，
  它映射到上游的 `modal` 参数。可用任务从检查点读取（`config["_modal_map"]`，
  使用 `torch.load(weights_only=True)`）：`mpa`、`omat24`、`matpes_pbe`、
  `matpes_r2scan`、`mp_r2scan`、`oc20`、`oc22`、`odac23`、`omol25_low`、
  `omol25_high`、`spice`、`qcml`、`pet_mad`。缺少 `HEAD` 时会列出这些任务。
- 不同任务的能量不可比较；应选择训练数据匹配计算的任务。上游建议 PBE 水平工作
  使用 `mpa`，r²SCAN 使用 `matpes_r2scan`。
- 检查点路径总会先解析为本地文件再加载；mliport 不会把 `7net-omni` 之类的模型
  关键词传给库，因此不会下载权重。

## 推理与色散

- 精度固定为 float32，并记录为生效精度。
- `TASK` 是 PBC 语义（`bulk` 或 `molecule`），不是上游任务族。
- 支持应力，因此允许 NPT 与晶胞优化。
- 多任务检查点使用 `--d3` 时，只有所选任务具有已验证的无色散参考泛函才允许：
  `mpa`/`omat24`/`matpes_pbe`/`oc22` 使用 `pbe`，`oc20` 使用 `rpbe`，
  `pet_mad` 使用 `pbesol`，`matpes_r2scan`/`mp_r2scan` 使用 `r2scan`。不同的
  `d3_xc` 会被拒绝。`odac23`、`omol25_low`、`omol25_high`、`spice` 和 `qcml`
  因已包含色散或未经验证而被拒绝。单任务检查点沿用现有 MACE 规则。

## 运行

```bash
.venv/bin/mliport sp structure.cif --model /path/to/checkpoint_sevennet_omni.pth \
  --model-type sevennet --head mpa --device cuda:0
```

```ini
MODEL_TYPE = SEVENNET
MODEL_PATH = /path/to/checkpoint_sevennet_omni.pth
TASK = bulk
# HEAD = mpa
```

## 许可证

- **上游代码：** `sevenn` 采用 MIT 许可证（仓库 `LICENSE`，读取于 2027-01-01）。
- **模型权重：** 由上游 SevenNet 发布；截至 2027-01-01，除仓库 MIT 许可证外未单独声明权重许可证。

mliport 使用 MIT 许可证。上游软件和模型需要单独引用；见[引用](../citations.md)。
