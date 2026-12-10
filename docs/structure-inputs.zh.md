# 结构输入

一个结构文件携带四类相互独立的信息：**几何**、**周期性**（PBC）、**冻结原子**，
以及分子的**电荷和自旋多重度**。mliport 用同一个读取器读取这四项，并保留文件
所写的内容：不会因文件后缀选择模型，也不会悄悄改变周期性。模型的 `task`
再决定它接受哪一类体系，不匹配时在任何计算开始前就停止。

下表的每一种组合都有测试覆盖（`test_structure_matrix_*`）：每种格式按其能表达的
周期性和冻结方式写出、读回，再用桩计算器跑单点、优化和 MD。

## 格式

| 格式 | 能表达的周期性 | 能表达的冻结 |
|---|---|---|
| `POSCAR`、`CONTCAR`、`*.vasp` | 仅三维 | Selective dynamics：整原子或分量，**分数坐标**轴 |
| `*.cif`、`*.mcif` | 仅三维 | 无 |
| `*.xyz`（普通） | 无（孤立） | 无 |
| `*.extxyz` | 任意，由头部决定（`pbc="T T F"`） | `move_mask`：整原子或分量，**笛卡尔**轴 |
| `*.traj` | 任意，原样保留 | 任何可序列化的 ASE 约束 |
| `*.pdb` | 三维（来自 `CRYST1`）或无 | 无 |
| Gaussian `*.gjf`、`*.com` | 三维、二维或无（`Tv` 行） | 仅整原子（冻结标记 `-1`） |
| CP2K `*.inp`、`*.restart` | 由 `&CELL` / `PERIODIC` 决定（盒子里的分子为 `PERIODIC NONE`） | `FIXED_ATOMS` 配 `COMPONENTS_TO_FIX`：整原子或分量，**分数坐标**轴 |
| ORCA `*.inp` | 无 | `{ X i C }`、`{ C i C }`：整原子或分量，笛卡尔轴 |
| `*.pdf` | 拒绝（文档，不是结构） | 拒绝 |

量化输入只接受明确、自包含的坐标（笛卡尔坐标，CP2K 另支持分数坐标），ORCA 的
`* xyz` 与 `*xyz` 写法都可以。读取器不运行也不复现其中的 DFT 参数。凡是需要猜测的
语法一律拒绝：CP2K 的 `@INCLUDE` 与外部坐标文件，ORCA 的 `xyzfile`、`int`、
`gzmt`、`%coords`，以及 Gaussian z-matrix。

!!! note "分数坐标轴与笛卡尔轴"
    POSCAR 与 CP2K 沿**晶胞矢量**冻结分量；extXYZ 与 ORCA 沿 **x、y、z** 冻结。
    晶胞与坐标轴对齐时两者一致，晶胞倾斜时不一致，mliport 保持各文件自己的含义。
    整原子冻结在所有格式中完全相同。

## 各 task 接受哪类体系

`task` 是周期性提示，运行前会与文件对照：

| Task | 要求 |
|---|---|
| UMA `omat`、`oc20`、`oc25`、`odac`、`omc`；其他后端的 `bulk` | 完全周期（`T T T`）且有有效晶胞 |
| UMA `omol`；其他后端的 `molecule` | 无周期性（`F F F`） |

所以用 POSCAR 或 CIF 写的 slab（三维晶胞加真空层）就是普通的周期体系，可以用
`oc20`、`omat` 或 `bulk` 运行。二维周期（`T T F`）的文件可以读取和保存，但所有
task 都会拒绝，因为尚无模型经过验证。放在 POSCAR 盒子里的分子，按文件定义是
周期的，因此 `omol` 与 `molecule` 会拒绝；这类分子请用 XYZ、`pbc="F F F"` 的
extXYZ、Gaussian、ORCA 或 `PERIODIC NONE` 的 CP2K 提供，或者用
`mliport structure --pbc none` 显式声明（见下）。

UMA 是一个模型加多个 task 头，所以同一个权重可以服务两类体系；但各 task 头不能互换，
不同 task 的能量也不可比。

## 各类计算接受哪些冻结

| 计算 | 冻结原子 |
|---|---|
| 单点 | 任意（力为原始力） |
| 只优化位置 | 任意 |
| 变胞优化（`--cell-opt`） | 无；仅周期 task |
| MD（`nve`、`langevin`、`bussi`） | 无、整原子，或单个笛卡尔分量掩码；混合或分数坐标掩码被拒绝 |
| NEB | 整原子 |
| 构象搜索 | 整原子 |
| 原生 GPUMD（NEP） | 无；仅完全周期 |

被拒绝的组合会给出原因，且不进行任何计算。

## 冻结 slab 的写法

在文件中冻结底层原子，用固定晶胞优化：

```bash
mliport opt POSCAR --model-type uma --model uma-s-1p2.pt --task oc20 --no-cell-opt
```

CP2K 的 `structure.inp`（`&FIXED_ATOMS`）和 extXYZ 的 `move_mask` 同样可用。POSCAR
中用 selective dynamics 把冻结原子标为 `F F F` 即可，不必再使用扩展 XYZ。

## 约束会被规范化

extXYZ 为每个原子保存一个约束。读取后，等价的约束会合并：完全冻结的原子合成一个
整原子约束，分量掩码相同的原子共用一个约束。合并是精确的（对任意位移的作用不变）
且幂等，这样 MD 能识别它支持的简单情形。

## 显式准备结构文件

当文件说不清你的意图时（POSCAR 盒子里的分子、想按“真空层三维周期”处理的 `T T F` slab、
没有冻结标记的 CIF），`mliport structure` 会写出一个新的 `.traj`，把改动变成显式的。
运行时不做任何猜测；改过的周期性或冻结都写在可以检查的文件里。

```bash
# POSCAR 盒子里的分子：声明为孤立体系，供 omol / molecule 使用
mliport structure mol.vasp --pbc none --output mol.traj

# CIF slab：冻结第 1-100 号原子（从 1 开始）后固定底层弛豫
mliport structure slab.cif --freeze-indices 1-100 --output slab.traj

# 放进 15 Å 盒子并按周期体系处理的 XYZ 分子
mliport structure molecule.xyz --cell 15 15 15 --pbc xyz --output periodic.traj
```

`--pbc` 取 `none` 或周期轴（`x`、`xy`、`xyz` 等）。`--cell` 接受 3 个长度、6 个晶胞参数
或 9 个按行排列的矢量；笛卡尔坐标不随晶胞缩放。`--freeze-indices` 追加整原子冻结，
并与已有冻结合并。命令拒绝覆盖输出文件、拒绝修改已带约束输入的晶胞、拒绝在没有三个
独立晶胞矢量时设为周期。把 slab 沿真空方向设为周期时，真空层必须足够宽，使 slab 不与
自身的镜像相互作用。

## 输出

`structure.traj` 始终保留周期性、电荷、自旋和所有可序列化的约束。`CONTCAR` 是
VASP 形式的兼容文件：不能表示孤立分子，也不能携带以笛卡尔轴写成的分量冻结。输入
的冻结无法忠实写出时，mliport 不写 CONTCAR，同时记录警告并发出 `UserWarning`，
请使用 `structure.traj`。

## 电荷与自旋

Gaussian 与 ORCA 文件声明的电荷和自旋多重度会被保留。UMA `omol` 同时使用两者
（多重度直接传给模型）。其他 task 不使用它们：文件声明了非零电荷或大于 1 的
多重度时，除非显式给出 `--charge` / `--spin`，否则拒绝运行，避免带电或开壳层体系
被当作中性体系计算。对通用后端，`--spin` 是未配对电子数。

## 相关页面

- [结构优化](workflows/optimization.md)：固定晶胞与冻结原子的弛豫
- [批量计算](workflows/batch.md)：目录中的结构发现
