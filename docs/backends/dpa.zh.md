# DPA（DeepMD-kit）

DPA 模型通过 `deepmd-kit` 加载。很多 DPA 模型是多任务模型，带有多个分支（head）。用哪个分支
必须由你指定，不指定会直接报错。

## 模型是什么

- **结构。** DPA-3 是建立在"线图序列"上的消息传递网络：第一张图是原子和原子对，下一张
  是键角，依此类推，所以角度信息是显式构造进去的
  （[Zhang 等，2025](https://arxiv.org/abs/2506.01686)）。
- **示例检查点的训练数据。** `DPA-3.1-3M`（约 330 万参数）在 OpenLAM-v1 上预训练，这是 31
  个来自不同领域的数据集的集合，它们用的是*不同的* DFT 设置。模型用
  数据集编码把它们区分开，这个编码就是你选的 **head**：`Omat24` 复现 OMat24 的参考水平
  （PBE / PBE+U，体相无机，见 [MACE 页面](mace.md)）。
- **力**是原子能量之和的梯度（保守力）。
- **使用时要注意。** 选和你要对比的 DFT 计算设置一致的 head。不同 head 给出的绝对能量不能
  互相比较，因为每个数据集的能量零点不同，泛函也可能不同。用下面的
  `dp --pt show ... model-branch` 列出检查点的 head。

## 安装

<!-- BEGIN GENERATED: environment -->
| 环境 | Python | 运行时 |
|---|---|---|
| `.venv-dpa` | 3.10, 3.11, 3.12, 3.13 | `deepmd-kit==3.2.1` (torch 2.11.0) |

```bash
./scripts/install_mliport.sh --engines dpa --device auto
```
<!-- END GENERATED -->

安装器固定 PyPI 上的 `deepmd-kit==3.2.1` 与 PyTorch 2.11.0，不需要源码构建、Git
访问或 C++ 编译工具链。V100 使用带 `sm_70` 内核的 `2.11.0+cu126` wheel。运行时还需要
e3nn、vesin/vesin-torch 和 mpich。`.venv-dpa-legacy` 仍固定 deepmd-kit 3.0.0b3，
用于 DPA-2 检查点。

### DPA-4.5 与中性单重态输入

DPA-4.5 可在 deepmd-kit 3.2.1 下加载，提供 `Domains_Cluster`、`MPGen_OpenCSP`、
`ODAC23`、`Alex2D`、`Omat24`、`OC20M`、`OC22`、`OMol25` 和 `MatPES`（r²SCAN）
这些 head，权重许可为 CC-BY-NC-4.0。它的总能零点与 DPA4-Neo 不同：在 50 原子的
LGPS 晶胞上，DPA-4.5-Mini `Omat24` 的能量比 DPA4-Neo 高约 19.3 eV，五种几何构型
下偏移保持在 19.29–19.33 eV。不要在不同 DPA head 或不同代模型之间比较或混用
绝对能量。本轮 DPA-4.5 只支持中性单重态：`atoms.info["charge_spin"]` 不是
`[0, 1]` 的结构会被拒绝，非中性的 `--charge`/`--spin` 会被拒绝，运行记录
`charge_spin: [0, 1]`。对 `OMol25` 与 `ODAC23` 这两个训练参考本身已含色散修正的
head，`--d3` 会被拒绝。

## 固定的 profile

<!-- BEGIN GENERATED: profiles -->
| Profile | 标识 | dtype | task | head | 模型 SHA-256 |
|---|---|---|---|---|---|
| `dpa_omat` | DPA-3.1-3M, branch Omat24 | upstream/model-defined | bulk | Omat24 | `86dd3a804d78...` |
<!-- END GENERATED -->

## 运行

```bash
.venv-dpa/bin/mliport sp structure.cif \
  --model /path/to/DPA-3.1-3M.pt --model-type dpa --head Omat24
```

查看模型有哪些分支，用 DeePMD-kit 的命令，再把要用的分支传给 `--head`（INCAR 里写 `HEAD`）：

```bash
dp --pt show DPA-3.1-3M.pt model-branch
```

单任务的 DPA4-Neo、DPA4C-Nano、DPA4C-Mini 与 DPA-4.1C-Air 使用同一入口，
无需 `--head`，例如：

```bash
bin/mliport-dpa sp structure.cif --model-type dpa --task bulk --device cuda:0 \
  --model models/DPA4C-Nano-OMat24.pt
```

DeePMD 根据检查点参数的命名选择常规 PyTorch 或 PyTorch-exportable 求值器。
mliport 记录实际求值器、GPU 身份与参数精度，并对照选定分支核验 `.pt` 张量，
拒绝部分加载或训练张量发生变化。固定上游对 DPA4C 整数索引缓存的重建、
无桥接非自旋模型从 1.1 到 1.5（按 1.5 加载）的描述符版本迁移，以及推导得到的
`emask.type_mask` 缓冲区（仅当排除列表为空且全为 1 时忽略），单独记录在
`checkpoint_migrations` 中。

## 可信训练 checkpoint 的兼容转换

部分 DPA-SSE 训练检查点在优化器状态和模型训练信息中包含 NumPy 标量。
DeePMD 明确使用 `torch.load(weights_only=True)`，因此无法直接读取。
**只有明确确认来源可信**时，才使用以下离线转换，原始文件不会被修改：

```bash
.venv-dpa/bin/python scripts/convert_dpa_checkpoint.py \
  models/SSE-VASP-dpa2.pt models/SSE-VASP-dpa2-inference.pt \
  --i-trust-this-file
```

转换脚本仅在显式授权后才执行可能运行任意代码的 pickle 反序列化，
不要用它处理不可信的模型文件。脚本会去掉优化器状态，把模型元数据中的
NumPy 标量转换为 Python 标量，并通过 `weights_only=True` 重新读取，
验证所有张量的名称、精度、形状和数值都没有变化。独立的
`.conversion.json` 记录原文件路径、两份 SHA-256 与转换项目。
这只能证明**文件兼容**，不能证明能量和力的预测等价；正式科研使用前，
仍需用真实 DeePMD 推理与可信参考结果进行对照。

2024 年 7 月的 `SSE-VASP-dpa2.pt` 还与当前网络存在参数布局差异，例如
检查点的 `(800, 128)` 矩阵在当前网络中为 `(640, 128)`。转换 NumPy 元数据不能
解决此问题；在匹配的旧版实现通过验证前，该文件仍不受支持。mliport 不重排权重，
也不初始化缺失的训练参数来强行运行它。

## DPA-SSE 与 DPA-2 旧运行时

AIS Square 上的 `SSE-VASP-dpa2.pt`
（[模型页面](https://www.aissquare.com/models/detail?pageType=models&name=SSE-VASP-dpa2)）
是一个 DPA-2 检查点，用硫化物电解质数据训练：15 种元素、41 个体系，其中 26 个是硫属化合物，
标签来自 VASP PAW / **PBEsol**。它就是 DPA-SSE 论文的模型
（[arXiv 2406.18263](https://arxiv.org/abs/2406.18263)、
[npj Comput. Mater. 2025](https://doi.org/10.1038/s41524-025-01764-6)）。
权重许可证是 LGPL-3.0；背后的数据集
（[AIS Square 条目](https://www.aissquare.com/datasets/detail?pageType=datasets&name=Solid_State_Electrolyte&id=217)）
是 CC BY 4.0。

固定运行时无法还原这个检查点：deepmd-kit 3.0.0b4 改了 repformer 的布局，3.2.1 会把
`linear1.matrix` 建成 640x128、`proj_g1g2.matrix` 建成 32x128，而文件里是 800x128 和 128x32。
mliport 不会为了"让它能加载"去改形状、改名或重新初始化权重，所以 DPA 有第二个环境，必须显式选择：

```bash
./scripts/install_mliport.sh --engines dpa-legacy --device auto
DPA_RUNTIME=legacy ./bin/mliport-dpa-legacy sp structure.vasp \
  --model SSE-VASP-dpa2-inference.pt --model-type dpa --task bulk
```

- `.venv-dpa-legacy` 固定 `deepmd-kit==3.0.0b3`（上游预发布版，也是网络布局与该检查点匹配的
  最新版本），配 `torch==2.3.1`（GPU 机器上是 `+cu121`，仍然带 Volta 的 sm_70 内核）和
  Python 3.10 到 3.12。cu121 wheel 不包含 Blackwell 内核：在 Blackwell 上使用 `--device cuda`
  会被拒绝，`--device auto` 则改装 CPU 运行时。
- `DPA_RUNTIME` 默认是 `current`，两个方向都不会自动回退。旧环境会拒绝 DPA-3、DPA4 和 DPA4C
  检查点并告诉你该用哪个运行时；当前环境则会拒绝旧版 deepmd-kit。
- 安全加载：旧运行时只接受能用 `torch.load(weights_only=True)` 加载的检查点。发布出去的是
  **训练**检查点，里面带 NumPy 标量，所以要用现有的可信转换脚本处理一次：

```bash
.venv-dpa-legacy/bin/python scripts/convert_dpa_checkpoint.py \
  SSE-VASP-dpa2.pt SSE-VASP-dpa2-inference.pt --i-trust-this-file
```

  这个转换不改任何张量；旧运行时宁可拒绝原始文件，也不去反序列化任意对象。
- 溯源记录里会写 `dpa_runtime`、deepmd-kit 版本和 torch 版本，因为两个环境不能互换。

!!! warning "type_map 有 118 个元素不等于训练覆盖"
    DPA-2 会把整个周期表写进 `type_map`；DPA-SSE 只训练了硫化物电解质化学里的 15 种元素
    （Li、S、P、Ge、Sn、Si、Ga、Sb、As、Cl、Br、I 等）。其余元素——包括 C 和 H，也就是 LiDS
    这类有机吸附分子——都属于外推，任何科学使用之前都必须用你自己的参考数据检验。

## 需要知道的事

- **多任务模型必须写 head，否则报错。** 没有默认分支。
- 模型信息检查失败时不会缓存计算器，再次尝试会重新加载并重新检查。
- **精度**由模型决定，mliport 记录后端实际报告的精度。
- **无损的精度提升会记录，不会偷偷发生。** 固定的 deepmd-kit 3.2.1 会把 DPA-3.1 的三个统计量
  （`out_bias`、`out_std`、`bias_atom_e`）建成 float64，而发布的 checkpoint 里它们是 float32。
  这种加宽后的数值完全相同，因此允许加载，并把这次变化写进运行记录里的 checkpoint migrations。
  反过来降精度、改变形状或改变数值，仍然会中止加载。
- **应力**只有所选模型和分支支持时才会输出。
- **DPA 需要每个进程单独指定 GPU。** 没有设置 `CUDA_VISIBLE_DEVICES` 时，命令行会自动新开进程；
  用 Python API 时，请在导入框架之前设置这个变量。
- DPA 没有 `inference_mode`。严格模式下使用 UMA 专用的参数会报错。

- **冻结推理**（`DPA_INFERENCE = frozen` / `--dpa-inference frozen`）会先以
  eager 方式加载 `.pt` 并核验张量，再把检查点复制到缓存目录，用
  `DP(model=..., freeze=True)` 导出 `.pt2`，并缓存到
  `${XDG_CACHE_HOME:-~/.cache}/mliport/dpa-frozen/<key>/`。缓存键包含检查点哈希、
  head、deepmd-kit 与 torch 版本、设备/GPU 身份以及生效的 `DP_*_INFER` 值。导入
  DeePMD 前会设置 `DP_TF32_INFER=0` 与 `DP_AMP_INFER=0`，并拒绝
  `DP_TRITON_INFER=3`。首次导出会在本次运行的结构上执行一致性门（|ΔE| ≤ 1e-6
  eV/atom，max|ΔF| ≤ 1e-4 eV/Å），失败则拒绝运行。`frozen` 只支持 DPA4、DPA4C
  与 DPA-4.5 检查点（按描述符类型拒绝 DPA-3.1）；不接受用户直接提供 `.pt2` 作为
  `MODEL_PATH`。模型身份仍是源 `.pt` 哈希，归档哈希另行记录。
mliport 采用 MIT 许可证。上游软件和模型需要另外引用，见[引用](../citations.md)。
