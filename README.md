# Verasonics 心脏超声重建与结构先验域泛化

[目标](#项目目标与当前结论) · [阶段总览](#阶段总览) · [切面结果](#切面结果) · [公式模型](#公式与模型) · [复现](#复现命令) · [待办](#待办与边界)

## 项目目标与当前结论

本项目希望让实测 B-mode 图像中的心内膜边界更清楚、跨帧更容易追踪，为后续左心室分割提供输入。先从 Verasonics 的 `RcvData` 做完整 31 角复合，对比 DAS、CF、DCF、JCF。选定方法后，再用只在 CAMUS A2C/A4C 上训练和验证的单源域泛化模型增强 B-mode 结构边缘。实测数据仅用于测试。**当前已完成四法对照，尚未选定增强输入，未启动实测增强，尚未证明实测物理分辨率提升或分割收益。**

## 阶段总览

4 个切面各 3 份采集，每份 20 帧。共 240 个实测帧、960 组重建结果。当前在**看片选型**阶段。建议先打开 [A4C](#a4c) 和 [A2C](#a2c)，比较同一段弱回声边界在连续帧中能否看清。

| 阶段 | 内容 | 输入 | 产物与入口 | 状态 |
|---|---|---|---|---|
| 0 | RF 描述性统计 | 原始 MAT/HDF5 | [`docs/data/current_stage0_summary.csv`](docs/data/current_stage0_summary.csv) · [`docs/figures/current_*-*_rf.png`](docs/figures/current_A4C-01_rf.png) | 已完成 |
| 1 | 31 角四方法复合重建 | 阶段 0 有效 RF 与几何参数 | `stage2_raw/<方法>/frame_*.mat` · [`docs/data/current_angle_windows.csv`](docs/data/current_angle_windows.csv) | 已完成 |
| 2 | 保存复数图像、线性包络和权重 | 阶段 1 复合结果 | `stage2_raw/run.json` 与同一批原始复合 MAT · [字段与公式](#公式与模型) | 已完成 |
| 3 | k-Wave 极坐标转笛卡尔坐标 | 阶段 2 包络及有效支撑 | `stage3_scanconv/<方法>/frame_*.mat`，含坐标与有效支撑 · [转换说明](#扫描转换与显示) | 已完成 |
| 4 | 共同参考幅值的原生 B-mode | 阶段 3 结果 | `stage4_bmode/<方法>/frame_*.mat`、`frame_*.png`、`display.json` · [首帧示例](docs/figures/current_A4C-01_comparison.png) | 已完成 |
| DG 增强 | CAMUS 边缘残差模型 | CAMUS 训练，待选 B-mode 测试 | `source/candidate.pt` · [`docs/data/current_history.csv`](docs/data/current_history.csv) · [`docs/data/current_source_test.csv`](docs/data/current_source_test.csv) | 模型已训练，实测增强未启动 |
| 显示与评估 | 5 倍插值显示、同步视频与指标图 | 阶段 4 结果 | [`docs/figures/current_*`](docs/figures) · [`docs/videos/current_*`](docs/videos) · [`docs/data/current_*.csv`](docs/data) | 已完成，待看片选型 |

公开文件使用仓库相对路径。中间产物仅保存在本地，`stage*` 路径相对 `<输出目录>/<切面>/<采集编号>/`，`source/` 相对输出目录。阶段 1 和 2 在同一次运行中完成。模型训练和测试集划分独立于实测重建流程。

## 切面结果

[A2C](#a2c) · [A4C](#a4c) · [PLAX](#plax) · [PSAX](#psax) · [跨切面汇总](#跨切面汇总) · [指标定义](#指标与图表的解释)

**看视频**　上排依次为 DAS、CF，下排为 DCF、JCF。每格的深度向下，从探头侧到远场，标尺 20 mm。四法共享本序列 DAS 有效正幅值第 99.5 百分位参考和 −60 至 0 dB 窗口。同一帧某方法有效像素触底比例超过 50% 才显示角标，提示仅用于看片。按存储顺序以 5 fps 回放，实际采集频率和槽位时间顺序待核实。每个切面展示第 01 份的首帧和循环 GIF，点击对应 MP4 可下载逐帧查看。

**读指标**　表中为各份采集的 20 帧均值。图 a 汇总 3 份采集，图 b 对比锐度与波动，图 c 显示相对本序列均值的偏差。图 d–f 每列对应一份采集，上图为横向，下图为轴向。点是原始值，线和带仅概括邻近帧。连续帧相关，60 帧不能当作 60 个独立样本。锐度较高可能同时反映散斑或截断，需结合弱回声连续性判断。

### A2C

心尖两腔切面，3份采集，每份20帧。各份有效结构均为31次发射、64阵元、每角2304点，源数据 int16。

| 实际读取参数 | 数值与来源 |
|---|---:|
| 中心频率 | 2.8 MHz，Trans.frequency |
| 接收采样率 / 解调频率 | 11.363636 / 2.840909 MHz，Receive |
| 阵元间距 / 通道映射 | 0.254 mm / 33–96，Trans |
| 扫描扇区 / 发射范围 | 90° / ±30°，P 与 TX |
| 虚拟焦距 | −14.778182波长，TX.focus |
| 声速 | 1540 m/s，缺失字段的回退默认值 |

| 采集 | 四法同步视频 | RF 诊断图 | 逐帧与波动统计 |
|---|---|---|---|
| A2C-01 | [▶ A2C-01 · MP4](docs/videos/current_A2C-01_comparison.mp4) | [PNG](docs/figures/current_A2C-01_rf.png) · [PDF](docs/figures/current_A2C-01_rf.pdf) · [SVG](docs/figures/current_A2C-01_rf.svg) | [逐帧 CSV](docs/data/current_A2C-01_metrics.csv) · [波动 CSV](docs/data/current_A2C-01_stability.csv) |
| A2C-02 | [▶ A2C-02 · MP4](docs/videos/current_A2C-02_comparison.mp4) | [PNG](docs/figures/current_A2C-02_rf.png) · [PDF](docs/figures/current_A2C-02_rf.pdf) · [SVG](docs/figures/current_A2C-02_rf.svg) | [逐帧 CSV](docs/data/current_A2C-02_metrics.csv) · [波动 CSV](docs/data/current_A2C-02_stability.csv) |
| A2C-03 | [▶ A2C-03 · MP4](docs/videos/current_A2C-03_comparison.mp4) | [PNG](docs/figures/current_A2C-03_rf.png) · [PDF](docs/figures/current_A2C-03_rf.pdf) · [SVG](docs/figures/current_A2C-03_rf.svg) | [逐帧 CSV](docs/data/current_A2C-03_metrics.csv) · [波动 CSV](docs/data/current_A2C-03_stability.csv) |

**A2C-01 同步回放**　[打开首帧 PNG](docs/figures/current_A2C-01_comparison.png) · [打开循环 GIF](docs/videos/current_A2C-01_comparison.gif)

| 第 1 帧 | 20 帧循环预览 |
|:---:|:---:|
| ![A2C 首帧](docs/figures/current_A2C-01_comparison.png) | ![A2C 循环预览](docs/videos/current_A2C-01_comparison.gif) |

**横向 / 轴向锐度（1/mm）**　RF 一栏为有效样本的均值 ± 总体标准差。

| 采集 | RF 均值 ± 标准差 | DAS | CF | DCF | JCF |
|---|---:|---:|---:|---:|---:|
| [A2C-01](docs/figures/current_A2C-01_rf.png) | 0.090 ± 4624.8 | 0.0265 / 0.0417 | 0.0302 / 0.0439 | 0.0299 / 0.0440 | 0.0056 / 0.0085 |
| [A2C-02](docs/figures/current_A2C-02_rf.png) | -0.126 ± 4546.9 | 0.0273 / 0.0433 | 0.0356 / 0.0518 | 0.0351 / 0.0517 | 0.0074 / 0.0109 |
| [A2C-03](docs/figures/current_A2C-03_rf.png) | -0.247 ± 4512.6 | 0.0278 / 0.0437 | 0.0433 / 0.0639 | 0.0427 / 0.0638 | 0.0089 / 0.0131 |

**有效像素触底比例**

| 采集 | DAS | CF | DCF | JCF |
|---|---:|---:|---:|---:|
| A2C-01 | 0.54% | 53.53% | 53.21% | 92.76% |
| A2C-02 | 0.23% | 45.12% | 44.69% | 90.82% |
| A2C-03 | 0.04% | 33.91% | 33.43% | 89.13% |

从 01 到 03，CF 的触底比例从 53.53% 降到 33.91%。建议回看各段同一方法下较暗的心内膜，避免只凭局部亮边判断清晰度。 本切面 JCF 的平均触底比例为 89.13%–92.76%。

![A2C 四法对照与逐帧波动](docs/figures/current_A2C_comparison.png)

指标组合图　[PNG](docs/figures/current_A2C_comparison.png) · [PDF](docs/figures/current_A2C_comparison.pdf) · [SVG](docs/figures/current_A2C_comparison.svg)　·　[返回切面目录](#切面结果)

### A4C

心尖四腔切面，3份采集，每份20帧。各份有效结构均为31次发射、64阵元、每角2304点，源数据 int16。

| 实际读取参数 | 数值与来源 |
|---|---:|
| 中心频率 | 2.8 MHz，Trans.frequency |
| 接收采样率 / 解调频率 | 11.363636 / 2.840909 MHz，Receive |
| 阵元间距 / 通道映射 | 0.254 mm / 33–96，Trans |
| 扫描扇区 / 发射范围 | 90° / ±30°，P 与 TX |
| 虚拟焦距 | −14.778182波长，TX.focus |
| 声速 | 1540 m/s，缺失字段的回退默认值 |

| 采集 | 四法同步视频 | RF 诊断图 | 逐帧与波动统计 |
|---|---|---|---|
| A4C-01 | [▶ A4C-01 · MP4](docs/videos/current_A4C-01_comparison.mp4) | [PNG](docs/figures/current_A4C-01_rf.png) · [PDF](docs/figures/current_A4C-01_rf.pdf) · [SVG](docs/figures/current_A4C-01_rf.svg) | [逐帧 CSV](docs/data/current_A4C-01_metrics.csv) · [波动 CSV](docs/data/current_A4C-01_stability.csv) |
| A4C-02 | [▶ A4C-02 · MP4](docs/videos/current_A4C-02_comparison.mp4) | [PNG](docs/figures/current_A4C-02_rf.png) · [PDF](docs/figures/current_A4C-02_rf.pdf) · [SVG](docs/figures/current_A4C-02_rf.svg) | [逐帧 CSV](docs/data/current_A4C-02_metrics.csv) · [波动 CSV](docs/data/current_A4C-02_stability.csv) |
| A4C-03 | [▶ A4C-03 · MP4](docs/videos/current_A4C-03_comparison.mp4) | [PNG](docs/figures/current_A4C-03_rf.png) · [PDF](docs/figures/current_A4C-03_rf.pdf) · [SVG](docs/figures/current_A4C-03_rf.svg) | [逐帧 CSV](docs/data/current_A4C-03_metrics.csv) · [波动 CSV](docs/data/current_A4C-03_stability.csv) |

**A4C-01 同步回放**　[打开首帧 PNG](docs/figures/current_A4C-01_comparison.png) · [打开循环 GIF](docs/videos/current_A4C-01_comparison.gif)

| 第 1 帧 | 20 帧循环预览 |
|:---:|:---:|
| ![A4C 首帧](docs/figures/current_A4C-01_comparison.png) | ![A4C 循环预览](docs/videos/current_A4C-01_comparison.gif) |

**横向 / 轴向锐度（1/mm）**　RF 一栏为有效样本的均值 ± 总体标准差。

| 采集 | RF 均值 ± 标准差 | DAS | CF | DCF | JCF |
|---|---:|---:|---:|---:|---:|
| [A4C-01](docs/figures/current_A4C-01_rf.png) | -0.083 ± 3686.7 | 0.0278 / 0.0433 | 0.0318 / 0.0496 | 0.0314 / 0.0495 | 0.0072 / 0.0110 |
| [A4C-02](docs/figures/current_A4C-02_rf.png) | 0.011 ± 4140.8 | 0.0281 / 0.0438 | 0.0328 / 0.0503 | 0.0324 / 0.0503 | 0.0061 / 0.0106 |
| [A4C-03](docs/figures/current_A4C-03_rf.png) | -0.066 ± 3792.4 | 0.0285 / 0.0446 | 0.0366 / 0.0565 | 0.0363 / 0.0565 | 0.0088 / 0.0144 |

**有效像素触底比例**

| 采集 | DAS | CF | DCF | JCF |
|---|---:|---:|---:|---:|
| A4C-01 | 0.67% | 50.17% | 49.63% | 91.19% |
| A4C-02 | 0.44% | 49.89% | 49.42% | 92.37% |
| A4C-03 | 0.26% | 43.91% | 43.33% | 88.63% |

01 的 CF 与 DCF 平均触底比例分别为 50.17% 和 49.63%。角标依据单帧触发，可能随帧出现或消失。 本切面 JCF 的平均触底比例为 88.63%–92.37%。

![A4C 四法对照与逐帧波动](docs/figures/current_A4C_comparison.png)

指标组合图　[PNG](docs/figures/current_A4C_comparison.png) · [PDF](docs/figures/current_A4C_comparison.pdf) · [SVG](docs/figures/current_A4C_comparison.svg)　·　[返回切面目录](#切面结果)

### PLAX

胸骨旁长轴切面，3份采集，每份20帧。各份有效结构均为31次发射、64阵元、每角2304点，源数据 int16。

| 实际读取参数 | 数值与来源 |
|---|---:|
| 中心频率 | 2.8 MHz，Trans.frequency |
| 接收采样率 / 解调频率 | 11.363636 / 2.840909 MHz，Receive |
| 阵元间距 / 通道映射 | 0.254 mm / 33–96，Trans |
| 扫描扇区 / 发射范围 | 90° / ±30°，P 与 TX |
| 虚拟焦距 | −14.778182波长，TX.focus |
| 声速 | 1540 m/s，缺失字段的回退默认值 |

| 采集 | 四法同步视频 | RF 诊断图 | 逐帧与波动统计 |
|---|---|---|---|
| PLAX-01 | [▶ PLAX-01 · MP4](docs/videos/current_PLAX-01_comparison.mp4) | [PNG](docs/figures/current_PLAX-01_rf.png) · [PDF](docs/figures/current_PLAX-01_rf.pdf) · [SVG](docs/figures/current_PLAX-01_rf.svg) | [逐帧 CSV](docs/data/current_PLAX-01_metrics.csv) · [波动 CSV](docs/data/current_PLAX-01_stability.csv) |
| PLAX-02 | [▶ PLAX-02 · MP4](docs/videos/current_PLAX-02_comparison.mp4) | [PNG](docs/figures/current_PLAX-02_rf.png) · [PDF](docs/figures/current_PLAX-02_rf.pdf) · [SVG](docs/figures/current_PLAX-02_rf.svg) | [逐帧 CSV](docs/data/current_PLAX-02_metrics.csv) · [波动 CSV](docs/data/current_PLAX-02_stability.csv) |
| PLAX-03 | [▶ PLAX-03 · MP4](docs/videos/current_PLAX-03_comparison.mp4) | [PNG](docs/figures/current_PLAX-03_rf.png) · [PDF](docs/figures/current_PLAX-03_rf.pdf) · [SVG](docs/figures/current_PLAX-03_rf.svg) | [逐帧 CSV](docs/data/current_PLAX-03_metrics.csv) · [波动 CSV](docs/data/current_PLAX-03_stability.csv) |

**PLAX-01 同步回放**　[打开首帧 PNG](docs/figures/current_PLAX-01_comparison.png) · [打开循环 GIF](docs/videos/current_PLAX-01_comparison.gif)

| 第 1 帧 | 20 帧循环预览 |
|:---:|:---:|
| ![PLAX 首帧](docs/figures/current_PLAX-01_comparison.png) | ![PLAX 循环预览](docs/videos/current_PLAX-01_comparison.gif) |

**横向 / 轴向锐度（1/mm）**　RF 一栏为有效样本的均值 ± 总体标准差。

| 采集 | RF 均值 ± 标准差 | DAS | CF | DCF | JCF |
|---|---:|---:|---:|---:|---:|
| [PLAX-01](docs/figures/current_PLAX-01_rf.png) | 0.056 ± 3799.0 | 0.0278 / 0.0447 | 0.0366 / 0.0586 | 0.0362 / 0.0588 | 0.0050 / 0.0097 |
| [PLAX-02](docs/figures/current_PLAX-02_rf.png) | -0.050 ± 3645.9 | 0.0071 / 0.0097 | 0.0108 / 0.0140 | 0.0104 / 0.0140 | 0.0032 / 0.0053 |
| [PLAX-03](docs/figures/current_PLAX-03_rf.png) | -0.117 ± 3935.9 | 0.0278 / 0.0434 | 0.0357 / 0.0547 | 0.0353 / 0.0548 | 0.0062 / 0.0100 |

**有效像素触底比例**

| 采集 | DAS | CF | DCF | JCF |
|---|---:|---:|---:|---:|
| PLAX-01 | 0.06% | 41.66% | 41.12% | 92.57% |
| PLAX-02 | 74.91% | 81.98% | 81.95% | 93.16% |
| PLAX-03 | 0.21% | 44.06% | 43.59% | 92.11% |

02 的 DAS 也有 74.91% 触底。其低信号使曲线显得平坦，不能单凭小波动判定质量好。全部帧均保留。 本切面 JCF 的平均触底比例为 92.11%–93.16%。

![PLAX 四法对照与逐帧波动](docs/figures/current_PLAX_comparison.png)

指标组合图　[PNG](docs/figures/current_PLAX_comparison.png) · [PDF](docs/figures/current_PLAX_comparison.pdf) · [SVG](docs/figures/current_PLAX_comparison.svg)　·　[返回切面目录](#切面结果)

### PSAX

胸骨旁短轴切面，3份采集，每份20帧。各份有效结构均为31次发射、64阵元、每角2304点，源数据 int16。

| 实际读取参数 | 数值与来源 |
|---|---:|
| 中心频率 | 2.8 MHz，Trans.frequency |
| 接收采样率 / 解调频率 | 11.363636 / 2.840909 MHz，Receive |
| 阵元间距 / 通道映射 | 0.254 mm / 33–96，Trans |
| 扫描扇区 / 发射范围 | 90° / ±30°，P 与 TX |
| 虚拟焦距 | −14.778182波长，TX.focus |
| 声速 | 1540 m/s，缺失字段的回退默认值 |

| 采集 | 四法同步视频 | RF 诊断图 | 逐帧与波动统计 |
|---|---|---|---|
| PSAX-01 | [▶ PSAX-01 · MP4](docs/videos/current_PSAX-01_comparison.mp4) | [PNG](docs/figures/current_PSAX-01_rf.png) · [PDF](docs/figures/current_PSAX-01_rf.pdf) · [SVG](docs/figures/current_PSAX-01_rf.svg) | [逐帧 CSV](docs/data/current_PSAX-01_metrics.csv) · [波动 CSV](docs/data/current_PSAX-01_stability.csv) |
| PSAX-02 | [▶ PSAX-02 · MP4](docs/videos/current_PSAX-02_comparison.mp4) | [PNG](docs/figures/current_PSAX-02_rf.png) · [PDF](docs/figures/current_PSAX-02_rf.pdf) · [SVG](docs/figures/current_PSAX-02_rf.svg) | [逐帧 CSV](docs/data/current_PSAX-02_metrics.csv) · [波动 CSV](docs/data/current_PSAX-02_stability.csv) |
| PSAX-03 | [▶ PSAX-03 · MP4](docs/videos/current_PSAX-03_comparison.mp4) | [PNG](docs/figures/current_PSAX-03_rf.png) · [PDF](docs/figures/current_PSAX-03_rf.pdf) · [SVG](docs/figures/current_PSAX-03_rf.svg) | [逐帧 CSV](docs/data/current_PSAX-03_metrics.csv) · [波动 CSV](docs/data/current_PSAX-03_stability.csv) |

**PSAX-01 同步回放**　[打开首帧 PNG](docs/figures/current_PSAX-01_comparison.png) · [打开循环 GIF](docs/videos/current_PSAX-01_comparison.gif)

| 第 1 帧 | 20 帧循环预览 |
|:---:|:---:|
| ![PSAX 首帧](docs/figures/current_PSAX-01_comparison.png) | ![PSAX 循环预览](docs/videos/current_PSAX-01_comparison.gif) |

**横向 / 轴向锐度（1/mm）**　RF 一栏为有效样本的均值 ± 总体标准差。

| 采集 | RF 均值 ± 标准差 | DAS | CF | DCF | JCF |
|---|---:|---:|---:|---:|---:|
| [PSAX-01](docs/figures/current_PSAX-01_rf.png) | -0.045 ± 3675.2 | 0.0242 / 0.0412 | 0.0272 / 0.0452 | 0.0269 / 0.0453 | 0.0056 / 0.0105 |
| [PSAX-02](docs/figures/current_PSAX-02_rf.png) | -0.092 ± 3848.3 | 0.0264 / 0.0431 | 0.0279 / 0.0462 | 0.0277 / 0.0463 | 0.0054 / 0.0108 |
| [PSAX-03](docs/figures/current_PSAX-03_rf.png) | -0.158 ± 3612.5 | 0.0265 / 0.0425 | 0.0293 / 0.0475 | 0.0289 / 0.0474 | 0.0067 / 0.0116 |

**有效像素触底比例**

| 采集 | DAS | CF | DCF | JCF |
|---|---:|---:|---:|---:|
| PSAX-01 | 8.58% | 54.14% | 53.93% | 92.54% |
| PSAX-02 | 4.08% | 54.66% | 54.39% | 92.73% |
| PSAX-03 | 3.01% | 52.33% | 52.03% | 90.85% |

三份采集的 CF 和 DCF 平均触底比例均超过 50%。本切面未用于 CAMUS 训练，后续增强需要单独验证。 本切面 JCF 的平均触底比例为 90.85%–92.73%。

![PSAX 四法对照与逐帧波动](docs/figures/current_PSAX_comparison.png)

指标组合图　[PNG](docs/figures/current_PSAX_comparison.png) · [PDF](docs/figures/current_PSAX_comparison.pdf) · [SVG](docs/figures/current_PSAX_comparison.svg)　·　[返回切面目录](#切面结果)

### 跨切面汇总

建议先看 A4C-01 和 A2C-01。逐帧跟随同一段心内膜，观察弱回声边界能否连续追踪，再看腔内亮点是否减少、组织是否随帧闪烁。**整幅图的梯度变大，也可能源自散斑增强或黑白截断。** 黑色像素既可能来自腔内低回声，也可能是组织被压暗，无法据此推断丢失的组织比例。

以下每一列先在每份采集的 20 帧上计算，再取 12 份采集的中位数。横向 X 和轴向 Z 是图像坐标。CV 表示帧间相对波动，越小表示数值越平稳。触底表示有效像素到达 −60 dB 显示下限。各采集的数值见上方四个切面的结果表。

| 方法 | X 平均锐度 (1/mm) | Z 平均锐度 (1/mm) | X 的 CV | Z 的 CV | 触底比例 |
|---|---:|---:|---:|---:|---:|
| DAS | 0.02752 | 0.04332 | 1.06% | 1.23% | 0.49% |
| CF | 0.03230 | 0.04995 | 4.30% | 5.28% | 50.03% |
| DCF | 0.03189 | 0.04991 | 4.33% | 5.27% | 49.52% |
| JCF | 0.00617 | 0.01068 | 7.67% | 8.76% | 92.24% |

- **清晰度和波动要一起看。** CF、DCF 在 12 份采集的两个方向上平均梯度均高于 DAS，但各有 11 份采集的两向 CV 高于 DAS。心动和噪声都可能影响波动。JCF 在本窗口下有 88.63%–93.16% 的有效像素触底，两个方向的平均梯度均低于 DAS。
- **动态选角带来多大变化？** 逐采集比较 DCF 与 CF，横向平均梯度低 0.79%–3.58%，轴向相对差异在 −0.68% 到 +0.43% 之间。按 240 帧平均，DCF 每个有效像素用 26.88 个角估计权重，64.12% 的像素使用 29 或 31 角。全角时 DCF 与 CF 公式相同。当前数据没有显示动态选角带来一致的两向锐度优势。
- **特别查看 PLAX-02。** DAS 也有 74.91% 的有效像素触底。曲线平坦可能与大面积低信号有关，不能只凭小波动判定质量好。保留全部帧和全部序列。

[960 行逐帧指标](docs/data/current_metrics.csv) · [逐序列波动统计](docs/data/current_stability.csv) · [逐帧角窗分布和权重核查](docs/data/current_angle_windows.csv) · [CAMUS 留出评估](docs/data/current_source_test.csv)

## 公式与模型

### 采集几何与数据质量

- HDF5 中 RF 形状为 `20 × 128 × 126976`，对应 MATLAB `126976 × 128 × 20`。
- 实际有效数据为每帧31次发射、64个映射接收阵元、每次2304点。统计排除未使用的预分配空间和通道。
- 映射通道为33–96，每份文件有效样本数为91,422,720。
- 未发现全零发射或全零有效通道。
- 所有文件的观测幅值端点均为 ±16384，端点累计占比约0.92%–1.99%，存在限幅迹象。int16 满量程附近占比为零，不能据此排除采集饱和。ADC 有效输入范围仍需核对。
- 没有可信的采集时间戳。保存顺序的时间连续性未经确认，时序图使用帧号，不能计算真实帧率或心率。

[逐文件公开统计表](docs/data/current_stage0_summary.csv)保留每个切面的独立行。源 RF、源文件名和本地中间 MAT 均不发布。

扫描扇区为90°，相对虚拟顶点的扫描线范围为 ±45°。31次实际发射的偏转角为 ±30°，位于该扇区内。两者分别来自 P 与 TX，运行时分别解析。

发射顺序为

```text
-30 -26 -22 -18 -14 -10 -6 -2 2 6 10 14 18 22 26 30
 28  24  20  16  12   8  4  0 -4 -8 -12 -16 -20 -24 -28
```

0°为第24次发射。角度邻近关系按实际角度确定，原始发射时序保留。

阶段1已经包含复合运算。JCF 在发射与接收维度的复信号上逐项加权后求和，不能先丢弃接收维度再补权重。阶段2负责保存原始复合结果。本轮保留四种方法，增强阶段暂未启动。

k-Wave 将 481×181 极坐标网格转换为 481×722，横向 ±99.085 mm，深度 0.122 至 132.122 mm。2405×3610 的 5 倍插值图只用于显示。成像不使用 `ImgData` 或 `ImgDataP`。

### 发散波延时与 DAS

阵元位置为 $\mathbf e_n$，第 $m$ 次发射虚拟声源位置为 $\mathbf v_m$，传播路径为

$$
\tau_{m,n}(\mathbf r)=\frac{\|\mathbf r-\mathbf v_m\|-d_m+\|\mathbf r-\mathbf e_n\|+d_{\mathrm{peak}}}{c},
\qquad d_m=\min_n\|\mathbf e_n-\mathbf v_m\|.
$$

$d_{\mathrm{peak}}$ 来自 TW.peak，$c$ 为登记的声速。TX.focus、TX.Steer、TX.Origin 决定虚拟声源，模型计算的阵元发射延时必须与 TX.Delay 一致。当前所有文件的最大差约为 $7.1\times10^{-15}$ 波长。

RF 转解析信号后，在 Receive.demodFrequency 下解调，对复基带进行线性插值，再恢复传播相位，得到 $s_{m,n}(\mathbf r)$。使用所有31次发射和64个阵元。

$$
B_{\mathrm{DAS}}(\mathbf r)=\frac{1}{MN}\sum_{m=1}^{M}\sum_{n=1}^{N}s_{m,n}(\mathbf r).
$$

对于 RF 支撑范围之外的像素，记录无效标记，不进行外推补信号。当前仅验证采集文件中的均匀发射与接收切趾。遇到其他切趾或无法解释的采样布局会明确报错。

### CF 与 DCF 的冻结公式

依据 Wang、Zheng 与 Peng，[*Dynamic coherence factor based on the standard deviation for coherent plane-wave compounding*](https://doi.org/10.1016/j.compbiomed.2019.03.022)，2019，108，249–262，印刷页 250–252 的式（3）–（6）、（12）–（16）及图 1。CF 采用该文 §2.2 的 **Coherence Factor for CPWC**，在发射角之间衡量相干性。这样与 §2.5 的 **Dynamic Coherence Factor** 相比，改变的是计算权重的角窗。接收孔径 CF 不参与本轮对照。

对每个有效像素 $p$，按偏转角从小到大排列，令 $i=-15,\ldots,15$，对应 $2i$ 度。$y_i$ 为该次发射经延时对齐的 64 阵元复数平均，$\mu$ 为全部 31 角的 DAS。定义对称半窗 $r$ 内的相干权重 $C_r$，其分母系数为参与求权重的发射次数。

$$
y_i(p)=\frac{1}{64}\sum_{n=1}^{64}s_{i,n}(p),\qquad
\mu(p)=\frac{1}{31}\sum_{i=-15}^{15} y_i(p).
$$

$$
C_r(p)=\frac{\left|\sum_{i=-r}^{r}y_i(p)\right|^2}
{(2r+1)\sum_{i=-r}^{r}|y_i(p)|^2},\qquad
B_{\mathrm{CF}}(p)=C_{15}(p)\,\mu(p).
$$

**DCF 的动态选角。** 式（12）先对 31 角求总体标准差，正文要求将所有成像点的标准差矩阵归一化。原式写作实数平方，正文未指定归一化算子。以下两项为项目约定，分别使用复数模平方和逐帧有效像素集合 $V$ 内的最大值。全帧最大值为零时令 $\sigma'=0$。显著强反射可能改变全帧选角。

$$
\sigma(p)=\sqrt{\frac{1}{31}\sum_{i=-15}^{15}|y_i(p)-\mu(p)|^2},\qquad
\sigma'(p)=\frac{\sigma(p)}{\max_{q\in V}\sigma(q)}.
$$

$$
\delta(p)=(1-\sigma'(p))^2,\qquad
R(p)=\max\left(2,\left\lfloor\frac{31\delta(p)}{2}\right\rfloor\right),\qquad
B_{\mathrm{DCF}}(p)=C_{R(p)}(p)\,\mu(p).
$$

- 式（14）向下取整，式（15）从 $-R$ 累加到 $R$，故 $R$ 是半窗。最小窗用 −4°、−2°、0°、2°、4° 五次发射，最大窗用 31 次。仅求权重时缩窗，式（16）始终乘以全角复合值。未使用 ADCF 或 SN-ADCF。
- 零能量窗权重置零。权重在取包络前作用于复数信号。先保留各块的逐角阵元均值，再统一计算全帧标准差和权重，避免按计算块归一化。
- 原文实验使用 75 角 ±16° 平面波、动态接收孔径和 25% Tukey 窗。本项目以同一发散波几何、均匀接收和统一幅值尺度比较四法。阵元和除以 64 不改变相干比及归一化标准差。不能把论文的点靶结果直接套用于心脏实测。
- 两种方法的 MAT 均保存 `coherence_factor`，DCF 另存 `dcf_sigma`、`dcf_delta`、`dcf_R`。角窗统计以极坐标有效像素为分母，触底比例以扫描转换后的有效像素为分母。

### JCF

Khetan 与 Mertz 2025，*Plane wave compounding with adaptive joint coherence factor weighting*。[原文全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13007111/) · [DOI](https://doi.org/10.1016/j.ultras.2025.107573)。

逐项核对原文公式（3）和（4），采用其主要实验设置 $\alpha=2$。

$$
w_{m,n}=\frac{\left|\sum_{m'=1}^{M}\sum_{n'=1}^{N}s_{m',n}s_{m,n'}\right|^{\alpha}}
{(MN)^{\alpha-1}\sum_{m'=1}^{M}\sum_{n'=1}^{N}|s_{m',n}|^{\alpha}|s_{m,n'}|^{\alpha}},
\qquad
B_{\mathrm{JCF}}=\frac{1}{MN}\sum_m\sum_nw_{m,n}s_{m,n}.
$$

$m$ 表示发射，$n$ 表示接收阵元。权重在每个成像位置重新计算。零能量行或列取零权重。代码针对 $\alpha=2$ 使用严格等价的行列因式分解，单元测试与原始双重求和直接对照。

每帧 MAT 中的 `transmit_factor` 和 `receive_factor` 在同一像素做外积即可还原 JCF 权重。四种方法均使用每角 1/31 的复数平均系数和每阵元 1/64 的接收平均系数。

原论文验证对象为平面波复合。当前应用采用经 TX.Delay 验证的发散波传播路径，属于应用扩展，尚未证明其在心脏运动和大偏转条件下的有效性。

### 扫描转换与显示

极坐标网格以位于探头后方的虚拟顶点为原点。工程默认径向间距为半波长，扫描线角间距为实际最小发射角增量的四分之一，当前约0.5°。这是可复现的计算网格设置。

$$
x=r\sin\theta,\qquad z=r\cos\theta-R.
$$

$R$ 来自 P.radius。k-Wave 内部径向轴从第一个正采样间隔开始，包装函数先按真实径向起点重采样，再调用原始 scanConversion，最后将轴向坐标移回探头表面。插值采用双线性，保存有效支撑与转换前后坐标、尺寸。

$$
I_{\mathrm{dB}}=20\log_{10}\!\left(\frac{A}{A_{\mathrm{ref}}}\right),\qquad
I=\frac{\operatorname{clip}(I_{\mathrm{dB}},-60,0)+60}{60}.
$$

$A$ 为线性包络，$A_{\mathrm{ref}}$ 采用同一采集序列 DAS 有效正幅值的99.5百分位。各方法共享参考值。禁止各自独立拉伸灰度后进行定量比较。模型与指标使用原生笛卡尔网格，5倍双线性上采样仅用于最终显示，保存独立显示坐标。

### CAMUS 结构先验单源域泛化

已确认采用**边缘引导残差网络、源域随机退化与结构一致性约束**。当前模型从新权重初始化，不复用旧扩散或分割检查点。

- 源域包含 CAMUS A2C 与 A4C，同一患者的两个切面和所有帧保持在同一数据划分。
- 患者级训练、验证、测试约为80%、10%、10%，固定种子20261215，保存文件 SHA256 和划分清单。
- 训练与选择检查点仅使用 CAMUS。实测数据仅在模型冻结后测试，不参与模糊范围、增强幅度或阈值调节。
- 学习对象为平滑后多尺度结构边缘。没有灰度重建目标、风格匹配目标或散斑纹理生成目标。
- 训练扰动包含各向异性模糊和随机噪声。噪声作为需要降低敏感性的扰动，不作为迁移输出。
- 输入方向保持原样，源域训练加入 ±30°旋转，不通过 PCA 强制改变解剖朝向。

结构特征输入取平滑 B-mode 的方向导数，网络预测受限的边缘通量系数。设 $J=G_{1.5}*I$，则

$$
R_\theta(I)=-\nabla\!\cdot\!\left[a_\theta(\nabla J)\nabla J\right],\quad
\widetilde R=\frac{R_\theta}{\max(1,\|R_\theta\|_\infty/b)},\quad
\hat I=\operatorname{clip}(I+\widetilde R,0,1).
$$

$a_\theta$ 由带一层降采样和跳跃连接的卷积网络预测，使用 tanh 限制系数。通量的边界设为零，裁剪前残差均值为零。默认 $b=0.03$ 是待源域验证的工程上限，不能解释为安全性保证。初始输出严格为恒等映射。

同一 CAMUS 图像 $Y$ 形成两个独立退化输入 $D_i(Y)$、$D_j(Y)$，总损失为

$$
\mathcal L=\mathcal L_{\mathrm{edge}}+0.1\mathcal L_{\mathrm{inv}}
+0.1\mathcal L_{\mathrm{identity}}+0.01\mathcal L_{\mathrm{residual}}.
$$

- $\mathcal L_{\mathrm{edge}}$ 比较输出与源图在1.5和3像素高斯尺度下的方向导数，采用 L1 误差。
- $\mathcal L_{\mathrm{inv}}$ 比较两个退化输入的归一化深层特征，采用均方误差。
- $\mathcal L_{\mathrm{identity}}$ 约束清晰源图输入的输出改动。
- $\mathcal L_{\mathrm{residual}}$ 为残差能量约束。

这些初始权重尚未完成源域消融。CAMUS 自身并非高分辨率真值，梯度也无法完全分离结构与散斑。模型可能放大噪声或错误边缘，需保留增强前后同步视频及差异图独立检查。

A2C、A4C 是跨设备同切面测试。PLAX、PSAX 属于未见切面的探索性测试，结果分别报告。

#### CAMUS 留出测试

使用前94例，按患者分成75例训练、9例验证、10例测试。每个切面等距取至多4帧，保比例缩放并补边至192×192。Adam 学习率0.001，批量8，30轮，按固定退化的验证集边缘误差选中第30轮。测试退化随机种子20261217，每帧一次，先对每位患者求均值，再对患者等权平均。测试结果未用于选模型。

| 切面 | 患者 | 模拟退化后误差 | 增强后误差 | 相对下降 | 未退化输入经模型后的误差 |
|---|---:|---:|---:|---:|---:|
| A2C | 10 | 0.002123 | 0.001683 | 20.7% | 0.0000286 |
| A4C | 10 | 0.001990 | 0.001513 | 24.0% | 0.0000307 |

每个切面的10例均出现边缘误差下降。误差指上文多尺度导数 L1 损失，相对下降为两列均值差除以退化后误差。未退化输入也会被轻微修改。只在同源模拟退化上验证，不能外推到 Verasonics 或证明左室边界定位改善。

[训练记录](docs/data/current_history.csv) · [逐例误差](docs/data/current_source_test.csv)。本地检查点 SHA256 为 `8b0fab90b765bcd22898680c9f4e9e86db087a4f376b6739cf7d7bff9a147cc5`。

### 指标与图表的解释

| 指标 | 当前定义 | 解读限制 |
|---|---|---|
| 横向边缘锐度 | 原生物理网格上固定0.5 mm高斯导数的绝对均值 | 单位为归一化强度/mm，增大可能也来自噪声 |
| 轴向边缘锐度 | 同一条件下轴向导数的绝对均值 | 与横向分别比较，不换算真实分辨率 |
| 时间稳定性 | 逐帧锐度的标准差、变异系数及相邻变化 | 混合真实心脏运动和成像波动，不能单独证明更好 |
| CNR、gCNR | N/A，暂不计算 | 暂不输出数值，不纳入排序 |

各方法使用同一有效成像支撑，评价排除插值边界的导数影响。各采集文件分别统计，不将同一序列的20帧作为20位患者。

设 $I_t$ 为原生网格归一化图，$u$ 为横向 $x$ 或轴向 $z$，$h_u$ 为相应像素间距。对高斯导数的像素值按毫米换算，在共同有效支撑内去除卷积边界后求均值。

$$
S_u(t)=\operatorname{mean}\left(\left|\partial_u^{\mathrm{pixel}}(G_{0.5\,\mathrm{mm}} * I_t)\right|/h_u\right),\quad
CV_u=\frac{\operatorname{std}_{T}(S_u)}{|\operatorname{mean}_{T}(S_u)|},\quad
D_u=\frac{1}{T-1}\sum_{t=2}^T |S_u(t)-S_u(t-1)|.
$$

标准差分母为帧数 $T$，均值为零时 CV 留空。读图时先检查灰阶截断，再结合梯度和跨帧起伏判断。图中蓝色代表 DAS，橙色代表 CF，绿色代表 DCF，紫色代表 JCF。CF 和 DCF 曲线经常重叠。

- **a** 每格显示该切面三份采集对应统计量的中位数。各列单独做最小值到最大值的线性归一化，常数列取 0.5。锐度按高值着深色，CV 和触底比例反向着色。箭头只表示单列阅读方向，不合成总分。CNR、gCNR 为 N/A，不填色。
- **b** 横向与轴向各自除以本采集四法中该方向的最大均值。两个稳定性轴各自用 1 减去对应方向的 CV 小数。逐轴取三份采集的中位数，不以面积排名。CF 为空心方块实线，DCF 为三角虚线。
- **c** 箱线图显示每帧锐度相对本序列均值的偏差 $100(S_u(t)/\bar S_u-1)$，单位为百分比。每个箱体含 3 份采集各 20 帧。箱体为四分位距，中线为中位数，须线延伸到 1.5 倍四分位距内的最远点，外侧点保留。连续帧相关，这 60 帧不能视为 60 个独立样本。
- **d–f** 以帧号为中心，各取前后最多两帧，按方法和方向分别显示中位数与四分位区间。端点仅用已有帧，不补帧。色带描述局部波动，不代表置信区间。原始 20 点全部保留，滑动统计不回写指标表。
- RF 六面板基于阶段 0 的原始诊断数组。波形与接收阵元图取第一帧 0° 发射，角度按偏转角排列。RF 图仅作采集诊断。

### 逐文件作用

| 当前文件 | 作用及对应公式 |
|---|---|
| [`echo_pipeline/rf.py`](echo_pipeline/rf.py) | 按名单读取 RF 与参数，拆分样本维，验证发散波 TX.Delay，保存来源与回退值 |
| [`echo_pipeline/__init__.py`](echo_pipeline/__init__.py) | 统一切面编号与实验版本 |
| [`echo_pipeline/matlab/scanconvert_all.m`](echo_pipeline/matlab/scanconvert_all.m) | 核对帧号、数据摘要和方法名，逐序列调用坐标变换 |
| [`echo_pipeline/evaluate.py`](echo_pipeline/evaluate.py) | 验证各帧网格与来源，生成逐帧锐度、触底比例和波动表，批量导出 B-mode |
| [`echo_pipeline/video.py`](echo_pipeline/video.py) | 按相同物理比例、帧号和参考值导出同步四宫格首帧、MP4 和 GIF，回读核对尺寸、帧数及首帧误差 |
| [`echo_pipeline/plot_comparison.py`](echo_pipeline/plot_comparison.py) | 按上文指标生成热力图、雷达图、箱线图及逐帧曲线 |
| [`echo_pipeline/fetch_official.py`](echo_pipeline/fetch_official.py) | 从 CREATIS 下载双切面源序列，核对文件大小与 NIfTI 标记 |
| [`echo_pipeline/source_test.py`](echo_pipeline/source_test.py) | 核对训练清单和检查点，逐患者检验多尺度边缘损失 |
| [`echo_pipeline/describe.py`](echo_pipeline/describe.py) | 有效采集样本的精确直方图统计，均值、标准差、中位数、能量和端点占比 |
| [`echo_pipeline/coherence.py`](echo_pipeline/coherence.py) | DAS 均值、Wang 式（5）–（6）与（12）–（16）、JCF 式（3）–（4） |
| [`echo_pipeline/audit_angles.py`](echo_pipeline/audit_angles.py) | 核对复数结果与全角 DAS 乘权重的相对 L2 误差、逐帧标准差归一化、半窗及各窗像素占比 |
| [`echo_pipeline/beamforming.py`](echo_pipeline/beamforming.py) | 发散波传播延时、复基带插值、完整31角复合与原始 MAT 保存 |
| [`echo_pipeline/matlab/scanconvert_kwave.m`](echo_pipeline/matlab/scanconvert_kwave.m) | 调用 k-Wave scanConversion，处理虚拟顶点，保存物理坐标与有效支撑 |
| [`echo_pipeline/matlab/test_scanconvert_kwave.m`](echo_pipeline/matlab/test_scanconvert_kwave.m) | 已知位置模拟目标验证坐标方向与虚拟顶点平移 |
| [`echo_pipeline/display.py`](echo_pipeline/display.py) | 共用 DAS 高分位幅值、20log10 压缩、独立5倍显示网格 |
| [`echo_pipeline/metrics.py`](echo_pipeline/metrics.py) | 物理方向导数和跨帧标准差、变异系数、相邻变化 |
| [`echo_pipeline/dg.py`](echo_pipeline/dg.py) | CAMUS 文件清单、患者划分、边缘残差模型及四项训练损失 |
| [`echo_pipeline/dg_train.py`](echo_pipeline/dg_train.py) | 两个源切面训练、固定源域验证退化、按验证边缘损失保存检查点 |
| [`echo_pipeline/infer.py`](echo_pipeline/infer.py) | 冻结检查点在选定方法 B-mode 上推理，保存原生网格残差 |
| [`echo_pipeline/fetch_camus.ps1`](echo_pipeline/fetch_camus.ps1) | 从固定公开镜像版本补齐2CH和4CH源图像 |
| [`echo_pipeline/plot_stage0.py`](echo_pipeline/plot_stage0.py) | 精确 RF 诊断数组生成六面板概览图 |
| [`tests_current/test_protocol.py`](tests_current/test_protocol.py) | CF、DCF 逐式对照、选角顺序和分块一致性、JCF 双重求和对照、合成点、支撑有效性、统计、显示和网络测试 |

## 复现命令

按 [`requirements.txt`](requirements.txt) 准备依赖。核心重建和测试使用 Python 3.9、PyTorch 2.6 CUDA，图表和视频使用 Python 3.12，扫描转换使用 MATLAB R2023b 与 k-Wave。中文绘图推荐安装微软雅黑或 Noto Sans CJK SC。请将尖括号内的路径替换为实际目录。已有阶段 4 图像和指标表时，只需运行下方的绘图、视频命令。

### 阶段 0 至 2

```powershell
# 基线校验
python -m unittest discover -s tests_current -v
# 阶段 0 · 读取数据与描述性统计
python -m echo_pipeline.describe --input-dir <RF目录> --output-dir <输出目录>
# 阶段 0 · 六面板 RF 诊断图
python -m echo_pipeline.plot_stage0 --input-dir <输出目录> --output-dir <输出目录>/figures
# 阶段 1 和 2 · 每份 RF 分别运行，编号与阶段 0 按切面内文件名排序的结果一致
python -m echo_pipeline.beamforming --input <一份RF文件> --output-dir <输出目录>/<切面>/<采集编号>/stage2_raw --device cuda
# 阶段 2 · 全部序列完成后检查全角复合与动态角窗
python -m echo_pipeline.audit_angles <输出目录>
```

### 阶段 3 和 4

```matlab
% 阶段 3 · 添加扫描转换入口
addpath('echo_pipeline/matlab');
% 阶段 3 · 验证探头坐标、虚拟顶点与已知位置
test_scanconvert_kwave('k-Wave目录', '验证输出目录');
% 阶段 3 · 批量扫描转换
scanconvert_all('输出目录','k-Wave目录');
```

```powershell
# 阶段 4 · 导出原生 B-mode、5 倍显示图、逐帧与逐采集统计
python -m echo_pipeline.evaluate <输出目录> --workers 3
# 显示与评估 · 读取已有 metrics.csv 和 stability.csv 绘制四个切面的组合图
python -m echo_pipeline.plot_comparison <输出目录>
# 显示与评估 · 读取各采集原有指标及显示文件，导出首帧、MP4 与每切面一份 GIF
python -m echo_pipeline.video <输出目录>
```

绘图结果位于 `<输出目录>/figures/`，保留 450 dpi PNG、SVG 和嵌入字体的 PDF。两条绘图命令都可加 `--qa-directory <含 audit_panel_alignment.py 的目录>` 执行面板对齐检查。视频保存在 `<输出目录>/videos/`。发布时给文件名加 `current_` 前缀，首帧 PNG 与统计图放在 `docs/figures/`。逐采集的 CSV 直接取自 `stage1_beamform/metrics.csv` 和 `stage1_beamform/stability.csv`，文件名包含采集编号。

### DG 训练与源域评估

```powershell
# DG · 获取 CAMUS 双切面图像
python -m echo_pipeline.fetch_official <CAMUS目录> --count 94
# DG · 源域训练和验证
python -m echo_pipeline.dg_train --camus-root <CAMUS目录> --output-dir <输出目录>/source --device cuda
# DG · 留出患者测试
python -m echo_pipeline.source_test <CAMUS目录> <输出目录>/source --device cuda
```

**后续实测推理命令仅作接口说明。** 本轮未选型，未执行下列命令。

```powershell
# DG · 完成选型、源域消融和冻结后才运行
python -m echo_pipeline.infer --checkpoint <输出目录>/source/candidate.pt --input-dir <选定方法Bmode目录> --output-dir <增强目录> --view A4C --method <选定方法> --device cuda
```

94例为可调整的下载子集默认值，不能声称代表完整500例 CAMUS。训练清单中任何一位患者缺少2CH或4CH都会明确报错。下载与正式训练状态以实际清单和日志为准。

CAMUS 引用 S. Leclerc, E. Smistad, J. Pedrosa, A. Ostvik, et al. *Deep Learning for Segmentation using an Open Large-Scale Dataset in 2D Echocardiography*. IEEE Transactions on Medical Imaging 38(9), 2198–2210. [Leclerc et al. 2019](https://doi.org/10.1109/TMI.2019.2900516)。遵循 CC BY-NC-SA 4.0 及非商业科研使用条款。本次 A2C 来自 [CREATIS 官方库](https://humanheart-project.creatis.insa-lyon.fr/database/#collection/6373703d73e9f0047faa1bc8)，A4C 沿用本地94例并核对官方文件大小。备用 PowerShell 7 下载脚本的镜像版本固定为 `488258e999a75b6a8dc4bc7b24f3d271a6fd758b`。源数据、训练权重和私人采集不随代码发布。

## 待办与边界

1. 查看四宫格视频，对比心内膜连续性和弱回声的保留情况，确定增强输入。
2. 结合采集记录核实保存槽位的时间顺序。
3. 用 CAMUS 训练和验证子集开展消融，避免根据留出测试结果调参，冻结所有超参数和检查点。
4. 对四切面分别测试，重点检查增强前后同步视频、错误边缘、强反射限幅和跨帧闪烁。
5. 后续独立检验左心室分割收益。当前不报告实测分辨率数值或分割准确率改善。

本轮仅使用完整 31 角复合。单角度实验已取消。CNR、gCNR 保持 N/A。实测物理分辨率和左心室分割收益仍需独立验证。

[`docs/archive/`](docs/archive) 中的[历史版本](https://github.com/KNN334/CNN_heart_verasonic/blob/041a2e38f290cd8e1be0b45ebdebfcc252752b7d/README.md)仅供追溯，不作为当前方案证据。
