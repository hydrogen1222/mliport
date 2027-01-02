# CLI 参考

mliport 是一个命令行工具。每次计算都以 `mliport <命令>` 开始，命令决定工作流类型。
本页列出所有命令及其主要选项。详细的物理背景和实例请参阅各工作流页面。

## 全局选项

写在命令名之前：

```bash
mliport [--version] [--settings PATH] <命令> ...
```

| 选项 | 含义 |
|---|---|
| `--version` | 显示版本并退出 |
| `--settings PATH` | 指定一个显式的 `settings.ini`（见[配置](configuration.md)） |

## 计算命令

### `mliport run`

从 INCAR 风格的输入文件运行计算。模型、结构、计算类型和所有选项都写在一个文件里。

```bash
mliport run --incar INCAR.mliport --output runs/my-calc
```

| 选项 | 必需 | 说明 |
|---|---|---|
| `--incar` | 是 | INCAR 参数文件路径 |
| `--output` | 是 | 输出目录 |
| `--overwrite` | — | 允许覆盖已有输出 |

### `mliport sp`

单点能量、力和应力。

```bash
mliport sp structure.vasp --model model.pt --model-type mace --task bulk \
  --output runs/sp-001
```

主要选项：

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--model` | — | 模型文件路径（必需） |
| `--model-type` | — | 后端：`uma`、`mace`、`dpa`、`grace`、`nep`（必需） |
| `--task` | — | 模型头：`omat`、`omol`、`oc20` 等 |
| `--head` | — | DPA 多任务头 |
| `--device` | `auto` | `auto`、`cuda`、`cpu`、`cuda:N` |
| `--output` | — | 输出目录（必需） |
| `--write-outcar` | `true` | 写 VASP 风格的 OUTCAR |
| `--write-xdatcar` | `true` | 写 VASP 风格的 XDATCAR |
| `--write-trajectory` | `true` | 保留 ASE `structure.traj` |

### `mliport opt`

几何优化（原子位置；可选晶胞）。

```bash
mliport opt structure.vasp --model model.pt --model-type mace --task bulk \
  --fmax 0.01 --output runs/opt-001
```

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--optimizer` | `FIRE` | 算法：`FIRE`、`BFGS`、`LBFGS` |
| `--fmax` | 0.05 | 力收敛标准，eV/Å |
| `--max-steps` | 500 | 最大优化步数 |
| `--cell-opt` | 关 | 同时优化晶胞形状/体积 |
| `--fix-symmetry` | 关 | 在弛豫过程中保持空间群对称性 |

### `mliport md`

分子动力学。

```bash
mliport md structure.vasp --model model.pt --model-type mace --task bulk \
  --ensemble NVT --temp 600 --steps 50000 --output runs/md-001
```

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--ensemble` | `NVT` | `NVT`、`NVE` 或 `NPT` |
| `--temp` | 300 | 温度，K |
| `--timestep` | 1.0 | 步长，fs |
| `--steps` | 1000 | MD 步数 |
| `--thermostat` | `LANGEVIN` | `LANGEVIN`、`BUSSI`、`NHC` |
| `--friction` | 0.001 | Langevin 摩擦系数，1/fs |
| `--bussi-tau` | 1000 | Bussi/CSVR 耦合时间，fs |
| `--nhc-tdamp` | 100 | NHC 恒温器阻尼时间，fs |
| `--save-interval` | 10 | 每 *n* 步保存一次 |
| `--raw-forces-storage` | `json` | `json` 或 `binary`：原始（未投影）力在 `raw/trajectory.traj` 中的存储方式（见[输出文件](outputs.md)） |
| `--equilibration-steps` | 0 | 生产阶段前的平衡步数 |
| `--pre-relax` | 自动 | MD 前快速弛豫位置 |

**NPT 专用选项**（需要 UMA、MACE、GRACE 或 DPA）：

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--pressure-gpa` | 0.0 | 目标压强，GPa |
| `--npt-tdamp` | 100 | MTK 恒温器阻尼，fs |
| `--npt-pdamp` | 1000 | MTK 恒压器阻尼，fs |

### `mliport neb`

微动弹性带法（NEB）过渡态搜索。

```bash
mliport neb --initial initial.vasp --final final.vasp \
  --model model.pt --model-type mace --task bulk --output runs/neb-001
```

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--images` | 7 | 中间镜像数（不含两端点） |
| `--climb` | 关 | 启用爬坡镜像 NEB |
| `--method` | `improvedtangent` | NEB 方法 |
| `--interpolation` | `linear` | `linear` 或 `idpp` |
| `--fmax` | 0.03 | 力收敛标准，eV/Å |
| `--max-steps` | 1000 | 最大 NEB 步数 |
| `--endpoint-policy` | `validate` | `validate`（要求端点已弛豫）或 `relax`（先弛豫端点） |

### `mliport confsearch`

构型搜索（吸附物放置 + 多周期退火 + 淬火）。

```bash
mliport confsearch run --slab slab.vasp --molecule adsorbate.xyz --n-starts 8 \
  --model model.pt --model-type mace --task bulk --output runs/cs-001
```

模式 A 把准备好的 slab+吸附物文件作为位置参数，并配合
`--adsorbate-indices`；详见[构型搜索](workflows/confsearch.md)。

子命令：`run`、`place`、`resume`、`extend`、`merge`、`export`。

### `mliport batch`

对多个结构进行批量单点或优化计算。

```bash
mliport batch structures/ --calc-type sp --pattern '*.cif' \
  --model model.pt --model-type mace --task bulk --output runs/batch-sp
```

位置参数是一个输入**目录**；`--calc-type` 选择计算类型（`sp` 或 `opt`），
`--pattern` 选择目录内的文件通配符。

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--calc-type` | `sp` | `sp` 或 `opt` |
| `--pattern` | 自动 | 输入目录内的文件通配符；省略时自动发现 CIF、XYZ、VASP 和 POSCAR 文件 |
| `--resume` | 关 | 跳过已计算的结构 |

## 分析

```bash
mliport analyze <运行目录或轨迹> <任务> [选项]
```

数据源（运行目录或轨迹文件）写在任务名**之前**。

| 任务 | 说明 | 主要必需选项 |
|---|---|---|
| `validate` | 轨迹元数据和任务兼容性 | — |
| `thermo` | 温度、能量漂移、压强 | — |
| `rdf` | 径向分布函数 | `--center`、`--neighbor` |
| `rmsd` | 周期性位移 RMSD/RMSF | — |
| `msd` | 均方位移 | `--mobile` |
| `transport` | 示踪扩散系数和 NE 电导率 | `--mobile`、`--charge`、`--fit-start-ps` |
| `density` | 三维数密度图 | `--mobile` |
| `arrhenius` | 从 D(T) 数据做 Arrhenius 拟合 | `--temperature` (×N)、`--diffusivity` (×N) |
| `electrolyte` | GEMDAT 位点分析 | `--mobile` |
| `vacf` | 速度自相关函数 | — |
| `spectrum` | 由 VACF 得到振动光谱 | — |

完整说明请参阅[分析](analysis/index.md)。

## 工具命令

### `mliport config`

管理配置。子命令：`show`、`paths`、`init`、`validate`、`explain`、`schema`。

### `mliport template`

为指定计算类型生成 INCAR 模板。

```bash
mliport template md > INCAR.mliport
```

### `mliport doctor`

检查安装和硬件。

```bash
mliport doctor --engine mace --device auto
```

| 选项 | 说明 |
|---|---|
| `--engine` | 探测特定后端 |
| `--device` | 探测特定设备 |
| `--json` | 机器可读 JSON 输出 |

### `mliport setup`

检测 NVIDIA 显卡并打印适配的 torch 版本与安装命令。它不安装任何东西；
后端环境由 `scripts/install_mliport.sh` 构建。

```bash
mliport setup          # 人类可读报告
mliport setup --json   # 机器可读
```

### `mliport queue`

后台队列管理。子命令：`submit`、`start`、`stop`、`status`、`pause`、`resume`。

### `mliport jobs`

列出后台作业。

### `mliport kill`

按 ID 终止运行中的后台作业。

### `mliport clean`

清除已完成运行的中间文件。

### `mliport convert-xdatcar`

在轨迹格式之间转换（XDATCAR ↔ ASE `.traj`）；见[输出文件](outputs.md)。

### `mliport convert-npz`

把差分编码的 LAMMPS `.npz` 轨迹转成 OVITO 和 VMD 能打开的 `.lammpstrj` 文件。

```bash
mliport convert-npz nvt.all.npz --data system.data
```

输出为 `nvt.all.lammpstrj`（可用 `-o` 改名）。`.npz` 中必须包含：

| 键 | 形状 | 内容 |
|---|---|---|
| `step` | `(T,)` | 每一帧的 MD 步数 |
| `box` | `(T, 3, 2)` | 正交盒子边界 `lo hi`，单位 Å |
| `x0` | `(N, 3)` | 首帧坐标，整数，单位 0.001 Å |
| `delta` | `(T-1, N, 3)` | 相对上一帧的变化量，整数，单位 0.001 Å |

`.npz` 不含元素信息。`--data` 从带 `Masses` 段的 LAMMPS data 文件读取元素，按原子 ID
对应；如果其中的坐标与首帧对不上，会打印警告。不给 `--data` 时所有原子都是类型 1。

坐标按未折叠（unwrapped）写出，盒子按三个方向都周期处理。需要把原子折回盒内时，在
OVITO 中用 *Wrap at periodic boundaries*，或在 VMD 的 Tk Console 中执行
`pbc wrap -all`。

### `mliport convert-hdf5`

同样的转换，用于 HDF5 轨迹。

```bash
mliport convert-hdf5 nvt.h5 --data system.data
```

程序按文件内容识别两种布局：

- **H5MD**，即 LAMMPS 用 `dump ... h5md` 写出的格式。建议至少保存
  `position image species`：
  `dump 1 all h5md 1000 nvt.h5 position image species`。
  还原未折叠坐标需要 `image`，没有它时坐标按原样写出。有 `species` 时保留原子类型，
  `--data` 也可用于只含部分原子的轨迹（例如只存 Li）。文件里有多个粒子组时，用 `--group`
  选一个。
- **`step`、`box`、`x0`、`delta`**，与 `convert-npz` 相同，放在根目录或同一个组里。

其他布局会被拒绝，并列出文件里有哪些数据集。文件没有注明单位时，长度按 Å 处理。H5MD 不记录
盒子的下边界，所以盒子从 0 开始，可能与原子整体错开一点；按上面的方法把原子折回盒内即可。

### `mliport structure`

显式重写结构的 PBC、晶胞或冻结原子集合。输入文件是位置参数，`--output` 必填；
见[结构输入](structure-inputs.md)。

### `mliport state`

查看或迁移状态目录。子命令：`path`、`migrate`。
