# Verasonics 心脏超声重建与结构先验域泛化

**当前方案于 2026-12-15 确认。成像与实测评价全部基于 RcvData，未使用 ImgData / ImgDataP。阵列与采集参数从原始 MAT 文件读取，缺失声速显式回退为 1540 m/s。**

项目目标是改善实测组织边界清晰度，为后续左心室分割提供更可靠的输入。当前采用完整31角相干复合，比较 DAS、CF、Dynamic Coherence Factor（DCF）和 Joint Coherence Factor（JCF）。波束合成方法选定后，在 B-mode 图像上应用 CAMUS 单源域泛化模型。训练、验证和模型选择均不接触自有实测数据。

**尚未证明实测物理分辨率提升，尚未完成四方法选优，也没有实测增强或分割收益结论。** 5倍插值增加显示像素密度。横向与轴向梯度统计反映边缘清晰度代理，不能换算成毫米级真实分辨率。

## 先看实测视频

| 切面 | 同步四宫格，上排 DAS、CF，下排 DCF、JCF | 指标图 |
|---|---|---|
| A2C | [A2C-01](docs/videos/current_A2C-01_comparison.mp4) · [A2C-02](docs/videos/current_A2C-02_comparison.mp4) · [A2C-03](docs/videos/current_A2C-03_comparison.mp4) | [查看](docs/figures/current_A2C_comparison.png) |
| A4C | [A4C-01](docs/videos/current_A4C-01_comparison.mp4) · [A4C-02](docs/videos/current_A4C-02_comparison.mp4) · [A4C-03](docs/videos/current_A4C-03_comparison.mp4) | [查看](docs/figures/current_A4C_comparison.png) |
| PLAX | [PLAX-01](docs/videos/current_PLAX-01_comparison.mp4) · [PLAX-02](docs/videos/current_PLAX-02_comparison.mp4) · [PLAX-03](docs/videos/current_PLAX-03_comparison.mp4) | [查看](docs/figures/current_PLAX_comparison.png) |
| PSAX | [PSAX-01](docs/videos/current_PSAX-01_comparison.mp4) · [PSAX-02](docs/videos/current_PSAX-02_comparison.mp4) · [PSAX-03](docs/videos/current_PSAX-03_comparison.mp4) | [查看](docs/figures/current_PSAX_comparison.png) |

每段20帧，按存储顺序以5 fps回放，标尺20 mm。下载 MP4 可逐帧查看。DAS 是从同一份 RF 重建的无自适应权重基准。视频采用共同参考和 −60 至 0 dB 窗口，显示第1帧的预览见各切面章节。

## 怎样判断左室边界是否更清楚

建议先看 A4C-01 和 A2C-01。逐帧跟随同一段心内膜，观察弱回声边界能否连续追踪，再看腔内亮点是否减少、组织是否随帧闪烁。**整幅图的梯度变大，也可能源自散斑增强或黑白截断。** 黑色像素既可能来自腔内低回声，也可能是组织被压暗，无法据此推断丢失的组织比例。

以下每一列先在每份采集的 20 帧上计算，再取 12 份采集的中位数。横向 X 和轴向 Z 是图像坐标。CV 表示帧间相对波动，越小表示数值越平稳。触底表示有效像素到达 −60 dB 显示下限。各切面单列数据见下方章节。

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

## 当前实现状态

| 环节 | 当前状态 |
|---|---|
| 原始 RF 描述性统计 | 已完成四切面、12份文件、每份20帧 |
| 发射模型 | 负焦距发散波，已逐项核对保存的 TX.Delay |
| 单角度实验 | 本轮取消 |
| 31角 DAS、CF、DCF、JCF | 240 帧 × 4 法，共 960 组复数矩阵、包络、扫描转换结果与显示图 |
| CF、DCF | 已核对 Wang 2019 原文，冻结角度域公式。全 240 帧复数加权结果与 DAS 乘权重的相对 L2 误差均小于 0.000001 |
| k-Wave 扫描转换 | 已调用原始 scanConversion，加入虚拟顶点坐标包装 |
| CNR、gCNR | 暂缓计算，不参与选优 |
| 模型 | CAMUS 双切面94例，完成30轮训练及10例留出评估，尚未用于实测增强 |
| 模型检验 | 已通过恒等初始化、残差上限和反向传播测试 |
| 四方法图表与同步视频 | 四个切面的四法对照图与 12 段同步视频，待看片后选型 |

历史顶层脚本及既有图表保留用于追溯，新入口位于 [echo_pipeline](echo_pipeline)，独立于历史实验。旧 CNN、扩散、风格迁移和设备缓存图像分析的结果不能作为当前方案证据。[历史版本说明](https://github.com/KNN334/CNN_heart_verasonic/blob/041a2e38f290cd8e1be0b45ebdebfcc252752b7d/README.md)可通过 Git 历史查看。

## 数据质量发现

- HDF5 中 RF 形状为 `20 × 128 × 126976`，对应 MATLAB `126976 × 128 × 20`。
- 实际有效数据为每帧31次发射、64个映射接收阵元、每次2304点。统计排除未使用的预分配空间和通道。
- 映射通道为33–96，每份文件有效样本数为91,422,720。
- 未发现全零发射或全零有效通道。
- 所有文件的观测幅值端点均为 ±16384，端点累计占比约0.92%–1.99%，存在限幅迹象。int16 满量程附近占比为零，不能据此排除采集饱和。ADC 有效输入范围仍需核对。
- 没有可信的采集时间戳。保存顺序的时间连续性未经确认，时序图使用帧号，不能计算真实帧率或心率。

[逐文件公开统计表](docs/data/current_stage0_summary.csv)保留每个切面的独立行。源 RF、源文件名和本地中间 MAT 均不发布。

## 采集几何与处理顺序

扫描扇区为90°，相对虚拟顶点的扫描线范围为 ±45°。31次实际发射的偏转角为 ±30°，位于该扇区内。两者分别来自 P 与 TX，运行时分别解析。

发射顺序为

```text
-30 -26 -22 -18 -14 -10 -6 -2 2 6 10 14 18 22 26 30
 28  24  20  16  12   8  4  0 -4 -8 -12 -16 -20 -24 -28
```

0°为第24次发射。角度邻近关系按实际角度确定，原始发射时序保留。

```text
阶段0 RF描述性分析
  → 阶段1 四种完整31角加权复合重建及对比
  → 阶段2 保存四种方法的复数图像与线性包络
  → 阶段3 k-Wave极坐标至笛卡尔扫描转换
  → 阶段4 固定参考幅值的原生网格B-mode
  → 冻结的CAMUS结构先验增强模型
  → 5倍插值显示与同步视频
```

阶段1已经包含复合运算。JCF 在发射与接收维度的复信号上逐项加权后求和，不能先丢弃接收维度再补权重。阶段2负责保存原始复合结果。本轮保留四种方法，增强阶段暂未启动。

## 方法与公式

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

## CAMUS 结构先验单源域泛化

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

### CAMUS 留出测试

使用前94例，按患者分成75例训练、9例验证、10例测试。每个切面等距取至多4帧，保比例缩放并补边至192×192。Adam 学习率0.001，批量8，30轮，按固定退化的验证集边缘误差选中第30轮。测试退化随机种子20261217，每帧一次，先对每位患者求均值，再对患者等权平均。测试结果未用于选模型。

| 切面 | 患者 | 模拟退化后误差 | 增强后误差 | 相对下降 | 未退化输入经模型后的误差 |
|---|---:|---:|---:|---:|---:|
| A2C | 10 | 0.002123 | 0.001683 | 20.7% | 0.0000286 |
| A4C | 10 | 0.001990 | 0.001513 | 24.0% | 0.0000307 |

每个切面的10例均出现边缘误差下降。误差指上文多尺度导数 L1 损失，相对下降为两列均值差除以退化后误差。未退化输入也会被轻微修改。只在同源模拟退化上验证，不能外推到 Verasonics 或证明左室边界定位改善。

[训练记录](docs/data/current_history.csv) · [逐例误差](docs/data/current_source_test.csv)。本地检查点 SHA256 为 `8b0fab90b765bcd22898680c9f4e9e86db087a4f376b6739cf7d7bff9a147cc5`。

## 指标与图表的解释

| 指标 | 当前定义 | 解读限制 |
|---|---|---|
| 横向边缘锐度 | 原生物理网格上固定0.5 mm高斯导数的绝对均值 | 单位为归一化强度/mm，增大可能也来自噪声 |
| 轴向边缘锐度 | 同一条件下轴向导数的绝对均值 | 与横向分别比较，不换算真实分辨率 |
| 时间稳定性 | 逐帧锐度的标准差、变异系数及相邻变化 | 混合真实心脏运动和成像波动，不能单独证明更好 |
| CNR、gCNR | 暂不计算 | 暂不输出数值，不纳入排序 |

各方法使用同一有效成像支撑，评价排除插值边界的导数影响。各采集文件分别统计，不将同一序列的20帧作为20位患者。

设 $I_t$ 为原生网格归一化图，$u$ 为横向 $x$ 或轴向 $z$，$h_u$ 为相应像素间距。对高斯导数的像素值按毫米换算，在共同有效支撑内去除卷积边界后求均值。

$$
S_u(t)=\operatorname{mean}\left(\left|\partial_u^{\mathrm{pixel}}(G_{0.5\,\mathrm{mm}} * I_t)\right|/h_u\right),\quad
CV_u=\frac{\operatorname{std}_{T}(S_u)}{|\operatorname{mean}_{T}(S_u)|},\quad
D_u=\frac{1}{T-1}\sum_{t=2}^T |S_u(t)-S_u(t-1)|.
$$

标准差分母为帧数 $T$，均值为零时 CV 留空。读图时先检查灰阶截断，再结合梯度和跨帧起伏判断。图中蓝色代表 DAS，橙色代表 CF，绿色代表 DCF，紫色代表 JCF。CF 和 DCF 曲线经常重叠。

- **a** 以全部有效像素为分母，热力图列出每帧归一化强度为零的比例在20帧上的均值。扇区外黑底不计入。
- **b** 雷达图的 X、Z 为同一序列各方向平均锐度除以该方向最高值，另两轴为 $1-CV$。逐轴取3份采集的中位数，内外圈为0.5和1，不以面积排名。
- **c** 箱线图显示每帧锐度相对本序列均值的偏差 $100(S_u(t)/\bar S_u-1)$，单位为百分比。每个箱体含 3 份采集各 20 帧。箱体为四分位距，中线为中位数，须线延伸到 1.5 倍四分位距内的最远点，外侧点保留。连续帧相关，这 60 帧不能视为 60 个独立样本。
- **d–f** 每份采集单独画20帧的二维曲线，实线为横向，虚线为轴向。保存顺序尚待核实。

已有的 RF 图仅用于描述性分析，不表示任何方法优劣。导出 PNG、PDF、SVG，并进行字体、面板对齐和碰撞检查。图像不得因个别方法独立调对比度而形成视觉优势。

## A2C

心尖两腔切面，3份采集，每份20帧。各份有效结构均为31次发射、64阵元、每角2304点，源数据 int16。

| 实际读取参数 | 数值与来源 |
|---|---|
| 中心频率 | 2.8 MHz，Trans.frequency |
| 接收采样率 / 解调频率 | 11.363636 / 2.840909 MHz，Receive |
| 阵元间距 / 通道映射 | 0.254 mm / 33–96，Trans |
| 扫描扇区 / 发射范围 | 90° / ±30°，P 与 TX |
| 虚拟焦距 | −14.778182波长，TX.focus |
| 声速 | 1540 m/s，缺失字段的回退默认值 |

各文件 HDF5 原始形状为 20 × 128 × 126976，样本范围 −16384 至 16384。下表按文件给出 RF 均值与总体标准差，以及四种方法的20帧平均锐度（横向 / 轴向，单位 1/mm）。点击采集编号查看 RF 概览。

| 采集 | RF 均值 ± 标准差 | DAS | CF | DCF | JCF |
|---|---:|---:|---:|---:|---:|
| [A2C-01](docs/figures/current_A2C-01_rf.png) | 0.090 ± 4624.8 | 0.0265 / 0.0417 | 0.0302 / 0.0439 | 0.0299 / 0.0440 | 0.0056 / 0.0085 |
| [A2C-02](docs/figures/current_A2C-02_rf.png) | -0.126 ± 4546.9 | 0.0273 / 0.0433 | 0.0356 / 0.0518 | 0.0351 / 0.0517 | 0.0074 / 0.0109 |
| [A2C-03](docs/figures/current_A2C-03_rf.png) | -0.247 ± 4512.6 | 0.0278 / 0.0437 | 0.0433 / 0.0639 | 0.0427 / 0.0638 | 0.0089 / 0.0131 |

A2C 的31角复数合成保存在 `A2C/A2C-NN/stage2_raw/方法/frame_XXXX.mat`。k-Wave 将 481×181 极坐标网格转换至 481×722，横向 ±99.085 mm，深度 0.122 至 132.122 mm。显示图为 2405×3610。

![A2C 第一份采集第一帧](docs/figures/current_A2C-01_comparison.png)

![A2C 同尺度指标与逐帧对照](docs/figures/current_A2C_comparison.png)

## A4C

心尖四腔切面，3份采集，每份20帧。各份有效结构均为31次发射、64阵元、每角2304点，源数据 int16。

| 实际读取参数 | 数值与来源 |
|---|---|
| 中心频率 | 2.8 MHz，Trans.frequency |
| 接收采样率 / 解调频率 | 11.363636 / 2.840909 MHz，Receive |
| 阵元间距 / 通道映射 | 0.254 mm / 33–96，Trans |
| 扫描扇区 / 发射范围 | 90° / ±30°，P 与 TX |
| 虚拟焦距 | −14.778182波长，TX.focus |
| 声速 | 1540 m/s，缺失字段的回退默认值 |

各文件 HDF5 原始形状为 20 × 128 × 126976，样本范围 −16384 至 16384。下表按文件给出 RF 均值与总体标准差，以及四种方法的20帧平均锐度（横向 / 轴向，单位 1/mm）。点击采集编号查看 RF 概览。

| 采集 | RF 均值 ± 标准差 | DAS | CF | DCF | JCF |
|---|---:|---:|---:|---:|---:|
| [A4C-01](docs/figures/current_A4C-01_rf.png) | -0.083 ± 3686.7 | 0.0278 / 0.0433 | 0.0318 / 0.0496 | 0.0314 / 0.0495 | 0.0072 / 0.0110 |
| [A4C-02](docs/figures/current_A4C-02_rf.png) | 0.011 ± 4140.8 | 0.0281 / 0.0438 | 0.0328 / 0.0503 | 0.0324 / 0.0503 | 0.0061 / 0.0106 |
| [A4C-03](docs/figures/current_A4C-03_rf.png) | -0.066 ± 3792.4 | 0.0285 / 0.0446 | 0.0366 / 0.0565 | 0.0363 / 0.0565 | 0.0088 / 0.0144 |

A4C 的31角复数合成保存在 `A4C/A4C-NN/stage2_raw/方法/frame_XXXX.mat`。k-Wave 将 481×181 极坐标网格转换至 481×722，横向 ±99.085 mm，深度 0.122 至 132.122 mm。显示图为 2405×3610。

![A4C 第一份采集第一帧](docs/figures/current_A4C-01_comparison.png)

![A4C 同尺度指标与逐帧对照](docs/figures/current_A4C_comparison.png)

## PLAX

胸骨旁长轴切面，3份采集，每份20帧。各份有效结构均为31次发射、64阵元、每角2304点，源数据 int16。

| 实际读取参数 | 数值与来源 |
|---|---|
| 中心频率 | 2.8 MHz，Trans.frequency |
| 接收采样率 / 解调频率 | 11.363636 / 2.840909 MHz，Receive |
| 阵元间距 / 通道映射 | 0.254 mm / 33–96，Trans |
| 扫描扇区 / 发射范围 | 90° / ±30°，P 与 TX |
| 虚拟焦距 | −14.778182波长，TX.focus |
| 声速 | 1540 m/s，缺失字段的回退默认值 |

各文件 HDF5 原始形状为 20 × 128 × 126976，样本范围 −16384 至 16384。下表按文件给出 RF 均值与总体标准差，以及四种方法的20帧平均锐度（横向 / 轴向，单位 1/mm）。点击采集编号查看 RF 概览。

| 采集 | RF 均值 ± 标准差 | DAS | CF | DCF | JCF |
|---|---:|---:|---:|---:|---:|
| [PLAX-01](docs/figures/current_PLAX-01_rf.png) | 0.056 ± 3799.0 | 0.0278 / 0.0447 | 0.0366 / 0.0586 | 0.0362 / 0.0588 | 0.0050 / 0.0097 |
| [PLAX-02](docs/figures/current_PLAX-02_rf.png) | -0.050 ± 3645.9 | 0.0071 / 0.0097 | 0.0108 / 0.0140 | 0.0104 / 0.0140 | 0.0032 / 0.0053 |
| [PLAX-03](docs/figures/current_PLAX-03_rf.png) | -0.117 ± 3935.9 | 0.0278 / 0.0434 | 0.0357 / 0.0547 | 0.0353 / 0.0548 | 0.0062 / 0.0100 |

PLAX 的31角复数合成保存在 `PLAX/PLAX-NN/stage2_raw/方法/frame_XXXX.mat`。k-Wave 将 481×181 极坐标网格转换至 481×722，横向 ±99.085 mm，深度 0.122 至 132.122 mm。显示图为 2405×3610。

![PLAX 第一份采集第一帧](docs/figures/current_PLAX-01_comparison.png)

![PLAX 同尺度指标与逐帧对照](docs/figures/current_PLAX_comparison.png)

## PSAX

胸骨旁短轴切面，3份采集，每份20帧。各份有效结构均为31次发射、64阵元、每角2304点，源数据 int16。

| 实际读取参数 | 数值与来源 |
|---|---|
| 中心频率 | 2.8 MHz，Trans.frequency |
| 接收采样率 / 解调频率 | 11.363636 / 2.840909 MHz，Receive |
| 阵元间距 / 通道映射 | 0.254 mm / 33–96，Trans |
| 扫描扇区 / 发射范围 | 90° / ±30°，P 与 TX |
| 虚拟焦距 | −14.778182波长，TX.focus |
| 声速 | 1540 m/s，缺失字段的回退默认值 |

各文件 HDF5 原始形状为 20 × 128 × 126976，样本范围 −16384 至 16384。下表按文件给出 RF 均值与总体标准差，以及四种方法的20帧平均锐度（横向 / 轴向，单位 1/mm）。点击采集编号查看 RF 概览。

| 采集 | RF 均值 ± 标准差 | DAS | CF | DCF | JCF |
|---|---:|---:|---:|---:|---:|
| [PSAX-01](docs/figures/current_PSAX-01_rf.png) | -0.045 ± 3675.2 | 0.0242 / 0.0412 | 0.0272 / 0.0452 | 0.0269 / 0.0453 | 0.0056 / 0.0105 |
| [PSAX-02](docs/figures/current_PSAX-02_rf.png) | -0.092 ± 3848.3 | 0.0264 / 0.0431 | 0.0279 / 0.0462 | 0.0277 / 0.0463 | 0.0054 / 0.0108 |
| [PSAX-03](docs/figures/current_PSAX-03_rf.png) | -0.158 ± 3612.5 | 0.0265 / 0.0425 | 0.0293 / 0.0475 | 0.0289 / 0.0474 | 0.0067 / 0.0116 |

PSAX 的31角复数合成保存在 `PSAX/PSAX-NN/stage2_raw/方法/frame_XXXX.mat`。k-Wave 将 481×181 极坐标网格转换至 481×722，横向 ±99.085 mm，深度 0.122 至 132.122 mm。显示图为 2405×3610。

![PSAX 第一份采集第一帧](docs/figures/current_PSAX-01_comparison.png)

![PSAX 同尺度指标与逐帧对照](docs/figures/current_PSAX_comparison.png)

## 逐文件作用

| 当前文件 | 作用及对应公式 |
|---|---|
| echo_pipeline/rf.py | 按名单读取 RF 与参数，拆分样本维，验证发散波 TX.Delay，保存来源与回退值 |
| echo_pipeline/__init__.py | 统一切面编号与实验版本 |
| echo_pipeline/matlab/scanconvert_all.m | 核对帧号、数据摘要和方法名，逐序列调用坐标变换 |
| echo_pipeline/evaluate.py | 验证各帧网格与来源，生成逐帧锐度、触底比例和波动表，批量导出 B-mode |
| echo_pipeline/video.py | 按相同物理比例、帧号和参考值并排导出视频，回读核对帧数 |
| echo_pipeline/plot_comparison.py | 按上文指标生成热力图、雷达图、箱线图及逐帧曲线 |
| echo_pipeline/fetch_official.py | 从 CREATIS 下载双切面源序列，核对文件大小与 NIfTI 标记 |
| echo_pipeline/source_test.py | 核对训练清单和检查点，逐患者检验多尺度边缘损失 |
| echo_pipeline/describe.py | 有效采集样本的精确直方图统计，均值、标准差、中位数、能量和端点占比 |
| echo_pipeline/coherence.py | DAS 均值、Wang 式（5）–（6）与（12）–（16）、JCF 式（3）–（4） |
| echo_pipeline/audit_angles.py | 核对复数结果与全角 DAS 乘权重的相对 L2 误差、逐帧标准差归一化、半窗及各窗像素占比 |
| echo_pipeline/beamforming.py | 发散波传播延时、复基带插值、完整31角复合与原始 MAT 保存 |
| echo_pipeline/matlab/scanconvert_kwave.m | 调用 k-Wave scanConversion，处理虚拟顶点，保存物理坐标与有效支撑 |
| echo_pipeline/matlab/test_scanconvert_kwave.m | 已知位置模拟目标验证坐标方向与虚拟顶点平移 |
| echo_pipeline/display.py | 共用 DAS 高分位幅值、20log10 压缩、独立5倍显示网格 |
| echo_pipeline/metrics.py | 物理方向导数和跨帧标准差、变异系数、相邻变化 |
| echo_pipeline/dg.py | CAMUS 文件清单、患者划分、边缘残差模型及四项训练损失 |
| echo_pipeline/dg_train.py | 两个源切面训练、固定源域验证退化、按验证边缘损失保存检查点 |
| echo_pipeline/infer.py | 冻结检查点在选定方法 B-mode 上推理，保存原生网格残差 |
| echo_pipeline/fetch_camus.ps1 | 从固定公开镜像版本补齐2CH和4CH源图像 |
| echo_pipeline/plot_stage0.py | 精确 RF 诊断数组生成六面板概览图 |
| tests_current/test_protocol.py | CF、DCF 逐式对照、选角顺序和分块一致性、JCF 双重求和对照、合成点、支撑有效性、统计、显示和网络测试 |

## 复现

核心 Python 依赖使用 [requirements.txt](requirements.txt)，已验证 Python 3.9、PyTorch 2.6 CUDA 环境。图表检查另使用 Python 3.12。扫描转换已在 MATLAB R2023b 与本地 k-Wave 上验证。无需调用历史 run_all.py。

```powershell
python -m unittest discover -s tests_current -v
python -m echo_pipeline.describe --input-dir <RF目录> --output-dir <输出目录>
python -m echo_pipeline.beamforming --input <一份RF文件> --output-dir <原始复数输出目录> --device cuda
```

每份文件的原始复数输出目录必须对应阶段0同一文件的 `输出目录/切面/采集编号/stage2_raw`，枚举规则为每个切面内按文件名排序。第一帧验证可显式增加 `--frames 1`，不增加时处理全部保存帧。默认按 DAS、CF、DCF、JCF 的顺序运行。

```matlab
addpath('echo_pipeline/matlab');
scanconvert_kwave('原始复数目录/DAS/frame_0001.mat', ...
    '扫描转换目录/frame_0001.mat', 'k-Wave目录');
test_scanconvert_kwave('k-Wave目录', '验证输出目录');
scanconvert_all('输出目录','k-Wave目录');
```

单帧命令仅供调试。批量按 scanconvert_all → evaluate → plot_comparison → video 执行，evaluate 自动完成显示图和统计。单独使用 display 时，使用 `echo_pipeline.display.sequence_reference` 在该序列的所有 DAS 转换结果上计算共同参考值，随后保持固定。

```powershell
python -m echo_pipeline.display --input-dir <扫描转换目录> --reference <共同参考幅值> --output-dir <Bmode目录>
python -m echo_pipeline.audit_angles <输出目录>
python -m echo_pipeline.evaluate <输出目录> --workers 3
python -m echo_pipeline.plot_comparison <输出目录>
python -m echo_pipeline.video <输出目录>
python -m echo_pipeline.fetch_official <CAMUS目录> --count 94
python -m echo_pipeline.dg_train --camus-root <CAMUS目录> --output-dir <源域训练输出目录> --device cuda
python -m echo_pipeline.source_test <CAMUS目录> <源域训练输出目录> --device cuda
# 以下实测推理在完成选型和冻结后才运行
python -m echo_pipeline.infer --checkpoint <candidate.pt> --input-dir <选定方法Bmode目录> --output-dir <增强目录> --view A4C --method <选定方法> --device cuda
python -m echo_pipeline.plot_stage0 --input-dir <阶段0输出目录> --output-dir <概览图目录>
```

94例为可调整的下载子集默认值，不能声称代表完整500例 CAMUS。训练清单中任何一位患者缺少2CH或4CH都会明确报错。下载与正式训练状态以实际清单和日志为准。

CAMUS 引用 S. Leclerc, E. Smistad, J. Pedrosa, A. Ostvik, et al. *Deep Learning for Segmentation using an Open Large-Scale Dataset in 2D Echocardiography*. IEEE Transactions on Medical Imaging 38(9), 2198–2210. [Leclerc et al. 2019](https://doi.org/10.1109/TMI.2019.2900516)。遵循 CC BY-NC-SA 4.0 及非商业科研使用条款。本次 A2C 来自 [CREATIS 官方库](https://humanheart-project.creatis.insa-lyon.fr/database/#collection/6373703d73e9f0047faa1bc8)，A4C 沿用本地94例并核对官方文件大小。备用 PowerShell 7 下载脚本的镜像版本固定为 `488258e999a75b6a8dc4bc7b24f3d271a6fd758b`。源数据、训练权重和私人采集不随代码发布。

## 尚待完成

1. 查看四宫格视频，对比心内膜连续性和弱回声的保留情况，确定增强输入。
2. 结合采集记录核实保存槽位的时间顺序。
3. 用 CAMUS 训练和验证子集开展消融，避免根据留出测试结果调参，冻结所有超参数和检查点。
4. 对四切面分别测试，重点检查增强前后同步视频、错误边缘、强反射限幅和跨帧闪烁。
5. 后续独立检验左心室分割收益。当前不报告实测分辨率数值或分割准确率改善。
