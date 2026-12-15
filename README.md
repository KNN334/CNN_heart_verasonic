# 从 Verasonics 实测 RF 提高心脏超声横向分辨能力

[扩散与分割](#扩散增强与左室分割) · [倾斜与 PCA](#倾斜和-pca) · [视频对比](#视频对比) · [CNN 实测清晰度与左室分割](#cnn-实测清晰度与左室分割) · [接收加权实验](#实测结果) · [点靶验证](#点靶验证) · [论文逐图复刻](#论文逐图复刻) · [复跑指南](#复跑指南) · [逐文件说明](#逐文件说明) · [方法与公式](#方法与公式) · [公开统计表](docs/data)

项目从 Verasonics 通道射频信号（RF）重建心脏超声图像，研究相邻结构能否分得更开，同时检查弱回声、旁瓣和散斑追踪。复刻依据为 Lu 等人的 [Ultrafast Cardiac Imaging Using Deep Learning for Speckle-Tracking Echocardiography](https://doi.org/10.1109/TUFFC.2023.3326377)。论文用三次发散波发射实现高速成像。本项目还利用实测每帧已有的 31 次发射，比较不同接收孔径权重，优先考察实测图像细节。

## 扩散增强与左室分割

**建议保留原方向的常规 31 角重建，作为这批 A4C 左室分割的基线。** CAMUS 条件扩散能还原一部分人为抹去的灰度细节。它在实测图像上略微收窄了两组局部过渡带，另一组变宽。模拟双点的可分离间距没有改善，也未观察到明确的分割收益。暂不把扩散输出当成解剖标注底图。

![A4C 同源 31 角输入、扩散增强、绝对灰度差和原论文三角度 CNN，含局部放大](docs/videos/A4C-01_diffusion_preview.gif)

[连续对照 MP4，前 8 帧](docs/videos/A4C-01_diffusion_preview.mp4?raw=true) · [设备原图、31 角、扩散与 CNN 的 3 组配对 MP4](docs/videos/A4C-01_paired.mp4?raw=true) · [逐帧清晰度](docs/data/diffusion_clarity_frames.csv) · [公式与训练参数](#条件扩散与主轴变换)

看左侧两栏和下排同一位置的放大图。第一栏是同一帧 RF 的常规 31 角重建，第二栏是以它为输入的扩散结果。第三栏把两者的绝对灰度差放大 8 倍，只标出修改位置。第四栏是 Lu 等人用三角度 IQ 重建的 CNN，发射次数不同。**设备原图另见配对视频**，左起为设备、31 角、扩散、CNN。设备使用自己的整段峰值，缺少时间戳，设备与 RF 只保留双向相关筛选通过的帧，不能据配对跳帧判断运动。

### 实测的 60 帧改变了什么

沿用[固定取样带](a4c_roi.json)比较 3 组 A4C，每组 20 帧。表中采用相同的 0.25 mm 笛卡尔显示网格、整段 31 角峰值和 60 dB 动态范围。先对每组的帧求均值，再对三组等权。下方原 CNN 章节使用极坐标包络，采样、截断和量化不同，数值只在各自表内比较。

| 实测显示方法 | 20%–80% 宽度 mm ↓ | 亮暗差 dB ↑ | gCNR ↑ | 50% 交点平均绝对位移 mm | 残差帧间变化，灰阶 |
|---|---:|---:|---:|---:|---:|
| 31 角输入 | 5.536 | 26.120 | 0.9697 | 0 | 0 |
| 普通锐化 | 5.519 | 26.062 | 0.9622 | 0.054 | 2.040 |
| 条件扩散 | 5.479 | 26.294 | 0.9572 | 0.106 | 3.669 |

![A4C 三组过渡宽度、对比、可分性、边界位置和时间变化](docs/figures/diffusion_clarity.png)

- **过渡宽度**描述固定条带从暗变亮的快慢。扩散后三组分别变化 −0.110、+0.047、−0.107 mm，平均 −0.057 mm，约缩小 1.0%。插值能给出亚像素交点，但这个平均变化比显示网格一步还小。取样带没有经过解剖标注，5.479 mm 不能解释为心内膜分辨率。
- **亮暗差与 gCNR**分别衡量灰度中心差和两组分布的分离程度。扩散后亮暗差增加约 0.17 dB，三组 gCNR 全部下降。局部对比略高的同时，暗区与亮区仍可能更难区分。
- **交点位移与帧间变化**用于检查模型有没有移动边缘、引入随帧变化的纹理。两列均相对于 31 角输入，基线按定义为零。57 对相邻帧未做运动补偿，变化同时受心脏运动影响，不能直接解释为闪烁或定位误差。扩散平均改动 3.16 个灰阶，约 3.93% 的扇区像素达到 12 灰阶的改动上限。

[各组汇总](docs/data/diffusion_clarity_summary.csv) · [限幅与采样差异](docs/data/diffusion_changes.csv) · [分割输出连通性](docs/data/diffusion_probe_qc.csv)

**分割迁移质检。** 将同一套冻结的 CAMUS 分割模型直接应用到实测图，预测的左室区域出现断裂和跳动。按八邻域统计，若有至少两块各占前景 5% 以上，则记为多块。31 角有 30/60 帧，扩散后为 32/60 帧。分组计数分别为 9/20、14/20、7/20 和 10/20、13/20、9/20。该规则只提示可能的失败，不能替代人工轮廓。实测至今没有独立标注，无法报告实测 Dice 或 HD95。推断掩膜不用于摆正，也不参与增强。

### 在有轮廓的 CAMUS 上看分割

从 [CAMUS 4CH 半周期数据](simulation.md)取前 94 例，按病例编号 1–56、57–75、76–94 分为训练、验证、测试集。用了 1,121 帧训练，413 帧所在的 19 例用于验证，测试只取最后 19 例的舒张末期（ED）和收缩末期（ES），共 38 帧。该划分也用于项目早期探索，不能替代外部独立验证。CAMUS 提供常规 B 模式图和标签，没有同一受试者与 Verasonics 配对的高分辨率真值。

| 测试条件 | PSNR dB ↑ | SSIM ↑ | 左室 Dice ↑ | HD95 mm ↓ |
|---|---:|---:|---:|---:|
| CAMUS 原图 | 自身参考 | 1.0000 | 0.9305 | 4.489 |
| 人为模糊、降采样和加噪 | 30.813 | 0.8408 | 0.9312 | 4.485 |
| 退化后普通锐化 | 30.621 | 0.8288 | 0.9314 | 4.501 |
| 退化后直接扩散 | **33.411** | **0.9117** | 0.9308 | 4.536 |
| 已知 ED 轮廓摆正后扩散 | 32.532 | 0.8918 | 0.9307 | 4.538 |

![左室分割与灰度恢复的病例配对变化，及 100 mm 深度模拟双点对照](docs/figures/diffusion_transfer.png)

**图 a–c** 每个圆代表一例的 ED 和 ES 平均变化，菱形为 19 例均值，短线为按病例有放回重采样 10,000 次所得 95% 百分位区间。PSNR、SSIM 衡量左室腔及心肌区域的灰度还原，越大越接近原始 CAMUS。分割模型独立训练、固定权重，所有方法都用相同 192×192 输入尺寸。Dice 越接近 1，预测与标签重叠越高。HD95 越小，较大边界偏差越少。

直接扩散相对退化输入在 19/19 例提高 PSNR，平均 +2.598 dB。Dice 仅 9/19 例提高，平均变化 −0.00044，95% 区间为 [−0.00095, +0.00005]。HD95 仅 5/19 例减小，平均增加 0.051 mm，区间为 [+0.010, +0.095] mm。**图像更像参考，分割没有随之改善。** 原图和退化图的分割表现本身很接近，模型缩小输入后对这种轻度模糊可能不敏感。以上只评价这一套模型和退化条件。

**图 d** 在 100 mm 深处模拟同深两点，先叠加 RF，再经 31 角重建、扫描转换、8 位显示和增强。横向间距从 3 到 9 mm，每次增加 0.25 mm。两峰中点相对较弱峰下降至少 6 dB 才算分开。单点峰值设为 −6 和 −18 dB 两档，扩散使用三组固定随机场。两档下 31 角和扩散的首次达标间距均为 **6.25 mm**，普通锐化为 6.00 mm。普通锐化也能改变谷深，不能据此推论真实组织细节恢复。该实验在笛卡尔显示域测量，与下文极坐标弧线测试的 6.582 mm 口径不同。

[逐例与分期结果](docs/data/diffusion_camus_test.csv) · [配对区间及改善例数](docs/data/diffusion_camus_summary.csv) · [模拟双点](docs/data/diffusion_points.csv)

### 倾斜和 PCA

**先区分图像内旋转与探头切面偏离。** 图像在平面内转动会改变心脏相对网络训练方向的位置。超声轴向、横向的模糊程度不同，组织边界相对声束的方向也会影响可见性。采集后旋转只改变像素坐标，无法补回被遮挡、离面或心尖缩短而缺失的结构。不要直接旋转通道 RF。

![全图灰度 PCA 与左室掩膜主轴、心动相位稳定性及实测方法间方向差](docs/figures/lv_axis.png)

1. 在 94 例、188 张 ED/ES 图像中，整图灰度加权 PCA 与左室腔掩膜主轴的中位夹角为 **61.77°**。掩膜主轴原本相对竖直的中位偏角为 11.59°。扇区外形、强回声和增益都可能主导全图 PCA。实测三组同帧仅切换重建方法，全图灰度轴最大差异就有 7.18°、5.68°、14.41°。这些数值反映方法间的差别，不能据此给实测心脏定角度。
2. 在 CAMUS 已知 ED 左室腔标签时，用同一角度旋转整段，ES 相对竖直的中位偏角从 8.70° 降至 5.96°。图像双线性往返的标注前景平均绝对误差为 1.48 灰阶。最近邻标签往返 Dice 为 0.99934，只检验插值误差。
3. 测试表末行额外使用了真实 ED 标签估计方向，只用于检查理想条件下摆正的作用。把退化图旋转、扩散、仅将增强残差转回原网格后，PSNR 比直接扩散低 0.879 dB，Dice 几乎不变。这个比较也包含插值、方向性模糊与采样差异。没有证据要求先把实测图旋正。

[角度与往返误差汇总](docs/data/lv_axis_summary.json) · [各相位测量](docs/data/lv_axis_camus.csv) · [实测方向敏感性](docs/data/lv_axis_measured.csv)

**下一步最有用的实测证据**是先核实能否完整看见心尖、两侧瓣环和内膜，再由标注者在原方向上勾画可判读的 ED、ES 及部分中间帧，标记不可见区段。保留同一病例的所有帧在同一集合，盲法比较 31 角、锐化、扩散与接收加权的 Dice、HD95 和轮廓连续性。物理分辨率另用已知间距的实物点靶或线靶测量。

## 视频对比

**CNN 在这批实测心脏数据上没有显示出稳定的分辨率优势。** 在 3 组心尖四腔心（A4C）的 60 帧中，与相同三个角度直接复合相比，作者 CNN 的横向纹理更宽、径向纹理更窄，选定暗区与亮带之间的对比度略低。理想双点仿真也没有测出更小的可分离间距。后续左心室分割建议先用**常规 31 角**作为基线，将 **Edge31** 和 **Edge + Soft** 作为候选，并保留三角度复合与 CNN 做同输入对照。

### 设备原图与 CNN 的直接比较

![设备原始检测图、常规复合、CNN、相位补偿与边缘加权的三组配对画面](docs/videos/A4C-01_device.gif)

[下载设备原图配对 MP4](docs/videos/A4C-01_device.mp4?raw=true) · [查看配对分数和设备槽号](docs/data/device_matches.csv)

**先看左上角和右上角。** 左上是 MAT 中的设备原始检测缓冲 `ImgData{1}`，重新做 60 dB 显示压缩，未叠加设备界面。右上是作者 CNN。中上和左下分别是常规 31 角与三角度重建。设备缓冲为 10 帧，RF 为 20 帧，缺少时间戳，不能按槽号对齐。这里展示 A4C-01 推断第 3、7、15 帧的三组高相关配对，**画面间有跳帧，不能用来判断运动速度**。设备原图使用自身整段峰值，不能据此判断设备与重建之间的绝对增益。

### 从相同 RF 连续重建的六路视频

![同一 RF 的六路同步重建，第一组心尖四腔心前八帧](docs/videos/A4C-01_rf.gif)

[下载六路同步 MP4](docs/videos/A4C-01_rf.mp4?raw=true) · [逐帧清晰度](docs/data/clarity_frames.csv) · [按切面汇总](docs/data/clarity_summary.csv)

上排依次为常规 31 角、常规三角度和作者 CNN。下排为 31 角相位补偿、边缘加权及边缘加温和相干权重。六栏来自同一 RF 槽位，统一毫米坐标、整段常规 31 角峰值和 60 dB 动态范围。**判断 CNN 本身的贡献时比较上排中、右两栏**，它们来自相同三次发射。比较 31 角路线时还要考虑发射次数与帧内运动的不同。

公开预览截取 A4C-01 前 8 帧。完整本机版提供每组 20 帧的逐帧查看和局部放大，4 帧/秒仅为慢放速度。GIF 经过缩放和颜色量化，清晰度指标均从视频编码前的包络计算。

## CNN 实测清晰度与左室分割

### 六种方法在 A4C 上的结果

表中采用 3 组、每组 20 帧，先按帧平均，再对序列等权。各路使用相同的极坐标采样位置。前两列是较大扇区的纹理尺度，后三列只评价下图标出的局部区域。

| 重建方法 | 横向纹理 mm | 径向纹理 mm | 亮暗差 dB ↑ | gCNR ↑ | 20%–80% 过渡宽度 mm ↓ |
|---|---:|---:|---:|---:|---:|
| 常规 31 角 | 4.449 | 0.750 | 26.10 | 0.965 | 5.47 |
| 常规三角度 | 4.049 | 0.697 | 21.04 | 0.938 | 5.30 |
| **作者 CNN** | **4.460** | **0.654** | **20.04** | **0.936** | **5.72** |
| 相位补偿 MoCo31 | 4.555 | 0.830 | 29.80 | 0.969 | 6.01 |
| Edge31 | 4.071 | 0.843 | 29.48 | 0.976 | 6.00 |
| Edge + Soft | 3.971 | 0.840 | 30.87 | 0.970 | 5.65 |

![三个 A4C 的候选暗区与亮带、逐组纹理宽度、明暗差和过渡宽度](docs/figures/a4c_clarity.png)

**如何读这张图。** 上排为各组常规 31 角的时间平均包络，青框取较暗区域，橙框取深部亮带。框的位置由观察常规 31 角均值图后手工选定，并固定用于所有方法和帧。下排灰线各代表一组，深蓝线是组均值，绿色点标出 CNN。所选亮带可能包含其他强反射界面，**未经人工解剖标注，不能认定为左室心内膜**。以常规 31 角选区也可能偏向该方法。

- **同输入比较。** CNN 相对常规三角度的横向纹理宽度增加约 10.1%，径向减少约 6.2%。三组的横向变化方向一致。局部过渡宽度在 A4C-01 由 9.11 缩至 7.84 mm，在另外两组却由 3.67 增至 4.77、3.12 增至 4.55 mm。单看一个较清晰的局部会高估普遍效果。
- **全部动态记录。** 在 11 组 220 帧中，常规三角度与 CNN 的横向均值为 4.311 和 4.880 mm，径向为 0.694 和 0.660 mm。逐组横向纹理宽度均有所增加。没有实测点靶，不能把 4.460 mm 等纹理数值当作 CNN 能分辨的最小解剖间距。
- **与设备原图配对。** 只在 9 个 A4C 高相关帧比较。设备原图、同帧常规 31 角与 CNN 的局部亮暗差依次为 29.22、26.72、19.79 dB，gCNR 为 0.971、0.959、0.928，过渡宽度为 6.18、5.57、6.29 mm。设备与 CNN 的过渡宽度接近，设备原图的局部亮暗分离更明显。样本少且配对依据与常规 31 角有关，不能外推至整段。

### 指标怎么读

| 要回答的问题 | 看什么 | 如何判断及常见误读 |
|---|---|---|
| 近邻结构能否分开 | 单点 −6 dB 主瓣宽度、双点凹陷、旁瓣 PSL | 主瓣和首次分离间距越小越好，旁瓣越负越好。更窄的主瓣也可能伴随明显假边缘。这里仅有合成目标 |
| 图像纹理变细了吗 | 横向与径向自相关宽度 | 横向沿扇区圆弧，径向沿声束。宽度小表示纹理变化更快，噪声也会使它变小 |
| 明暗区域能区分吗 | 亮暗差、CNR、gCNR | 亮暗差为两个区域的中位灰度差，单位 dB。CNR 同时考虑灰度波动。gCNR 从 0 到 1，越接近 1 代表两组灰度直方图重叠越少。区域选择和黑位截断都会影响结果 |
| 边界是否陡峭 | 20%–80% 过渡宽度 | 在同处从暗到亮跨越中间 60% 的距离，越短表示该处跃迁越陡。组织形态、运动和多重反射都会影响它，不能替代点靶 |
| 与参考图是否接近 | SSIM、PSNR | 越大表明相对指定参考更相似。实测 31 角与三角度共享 RF，SSIM 不能直接换算分辨率。PSNR 主要用于有冻结参考的仿真 |
| 运动是否一致 | NCC、MEPD、MEPE、RAVE | NCC 越大越易匹配。MEPD 越小表示两种位移更接近。MEPE 和 RAVE 越小表示相对已知轨迹或转速的误差越小，实测无该真值 |
| 最终能否分准左室 | Dice、HD95、平均对称表面距离与面积曲线 | 用独立人工轮廓评价，Dice 越接近 1 越好，边界距离以 mm 计越小越好。还要逐帧检查漏分、断边和面积突跳 |

**建议的分割对照。** 以常规 31 角留作基线。Edge31 的局部直方图分离度较高，但旁瓣可能形成假边缘。Edge + Soft 的亮暗差较大，也可能压掉弱回声。用同一批配准帧、同一标注协议和相同模型设置做配对验证，尤其检查心尖、二尖瓣环附近和侧壁。按受试者隔离训练与测试，不能将相邻帧或同一帧的多种重建分到不同集合。实测记录没有左室标注，故未报告实测 Dice 或 HD95，也不能确定哪种重建最终分割最好。

### CNN 的合成点靶对照

![作者网络与同网格常规复合的单点剖面、不同深度横向宽度和双点凹陷](docs/figures/cnn_point.png)

在与作者 CNN 输入相同的 308×160 极坐标网格上，静止单点半径 99.935 mm，常规三角度、作者 CNN 和常规 31 角的横向 −6 dB 全宽分别为 **3.825、3.905、3.783 mm**。CNN 与三角度的 0.080 mm 差异小于该处 0.823 mm 的横向采样间距，不宜解释成确定的分辨率下降。三法在双点间距 4.936 mm 时都未通过 −6 dB 凹陷判据，在 6.582 mm 时都通过。只能说此次测试没有检出 CNN 优势。

合成 RF 幅值取 100、1000、4000 三档任意单位。图中显示 1000 档，单点落在第 81 条角线上。双点在同半径两侧对称布置，间距步长为两条角线。这里保留网络原网格，后面的孔径实验使用更密的笛卡尔剖面和 0.2 mm 间距搜索，两组阈值不能直接排名。

[单点宽度](docs/data/cnn_point.csv) · [横向剖面](docs/data/cnn_profiles.csv) · [双点凹陷](docs/data/cnn_pairs.csv)

## 实测结果

**高密度接收孔径实验。** 本节单独考察 31 角相位补偿后改变孔径与相干权重的效果。使用 1217×320 网格，在 11 组动态记录中，Edge31 使横向纹理宽度平均缩小 12.84%。理想点靶提示旁瓣升高，实测追踪相关性也略降。核查边界时应同时查看等权图。

![实测 A4C 同帧等权、边缘加权与温和相干加权对照，含毫米坐标与局部放大](docs/figures/measured_detail.png)

**图 A · 同一帧、同一增益。** 取按名称排序的第一组心尖四腔心（A4C）的推断首帧。上排是完整扇区，下排是青框内横坐标 −44 至 4 mm、深度 80 至 120 mm 的同一位置。三列均以当前帧 Edge31 峰值为 0 dB，显示范围为 60 dB。放大查看时，注意亮带边缘是否变窄，以及弱回声是否消失或出现重复结构。

| 31 角相位补偿方案 | 横向纹理宽度 mm ↓ | 径向纹理宽度 mm ↓ | 弱回声变化 dB | 强回声变化 dB | 追踪 NCC ↑ | 与等权位移差 mm |
|---|---:|---:|---:|---:|---:|---:|
| MoCo31 · 等权接收 | 5.043 | 0.820 | 基线 | 基线 | 0.7650 | 基线 |
| Edge31 · 提高外侧阵元权重 | 4.396 | 0.808 | +1.47 | −0.68 | 0.7488 | 0.2443 |
| Edge + Soft · 再施加温和相干权重 | 4.204 | 0.795 | −3.35 | −3.30 | 0.7496 | 0.2459 |

**样本范围。** 共 12 组、240 帧，A4C、心尖两腔心（A2C）、胸骨旁长轴（PLAX）和短轴（PSAX）各 3 组。PLAX-02 接近静止，只保留图像分析。上表统计其余 11 组、220 帧，按序列等权。209 个相邻帧对中，三种方法共用 53,761 个有效测点，先在每个帧对内取 NCC 中位数、位移差均值。记录数不等于独立受试者数。

![11 组实测序列逐组纹理宽度与强弱回声变化](docs/figures/measured_metrics.png)

**图 B · 逐组配对。** 左、中两图每条线代表一组，绿色为 3 组 A4C，其横向均值为 4.548、3.952、3.866 mm。右图每点为一组相对等权接收的振幅变化，分组依据为基线包络的下、上四分位。弱回声增亮也可能来自旁瓣或噪声。温和相干权重使横向纹理宽度较基线缩小 16.64%，同时压暗弱回声。等权孔径上直接用完整相干权重会使弱回声下降约 18.97 dB，因此查看器保留未经相干加权的对照。

**如何使用这些数值。** 自相关反映局部纹理的尺度，也受组织、运动、噪声和非线性加权影响。例如等权三角度图的横向纹理宽度为 4.284 mm，比等权 31 角更小，单看它无法判断哪种重建更能分开两个结构。追踪或测量时应同时保留等权结果，避免将更亮、更暗或新增的边缘直接认作解剖结构。

[等权接收逐组表](docs/data/uniform.csv) · [边缘接收逐组表](docs/data/edge.csv) · [跨孔径同帧配对](docs/data/paired.csv)。两张逐组表的 `weak_db` 等列比较各自孔径内的 CF 与 MoCo31。上表跨孔径的亮度、NCC 和位移差来自 `paired.csv`，三法共用同一掩膜。

## 点靶验证

![点扩散剖面、不同深度的横向主瓣及旁瓣、100 mm 深度双点凹陷](docs/figures/point_targets.png)

**图 C · 独立于实测纹理的成像检验。** 用本项目探头几何合成静止点目标的通道 RF，复用实测延迟求和程序。a 显示 100 mm 深处的横向幅度剖面，b 显示 −6 dB 主瓣全宽，c 显示峰值旁瓣，d 显示两个同相等强点的中间凹陷。d 中越早越过 −6 dB 虚线，按本实验判据可分开的距离越小。

| 两点深度 mm | 40 | 70 | 100 | 120 |
|---|---:|---:|---:|---:|
| 等权接收首次分离间距 mm | 2.2 | 3.8 | 5.4 | 6.4 |
| 边缘接收首次分离间距 mm | 2.0 | 3.4 | 4.6 | 5.6 |

在 100 mm 深处，等权、边缘、边缘加温和权重的单点横向主瓣全宽分别为 3.736、3.273、3.196 mm，轴向约为 0.352 mm，最高横向旁瓣分别为 −42.01、−19.21、−22.11 dB。固定接收孔径后，温和及完整相干加权均未进一步降低四个深度的双点阈值（搜索步长 0.2 mm）。主要的双点分离改善来自接收阵元权重。

模型假设声速均匀、增益恒定、目标静止，忽略衰减、噪声、阵元指向性与有限发射孔径衍射。静止条件下直接用 `comp31`，无需估计运动相位。验证实际物理分辨率仍需同探头、同增益、不同深度的线靶或点靶采集，同时核验旁瓣和低对比目标。

[等权单点](docs/data/uniform_psf_metrics.csv) · [边缘单点](docs/data/edge_psf_metrics.csv) · [等权双点](docs/data/uniform_psf_two_points.csv) · [边缘双点](docs/data/edge_psf_two_points.csv)

## 论文逐图复刻

图 1–2 根据方法重画，图 3–8 由本项目数据计算。图 A–C 与接收加权属于项目扩展。下文区分三种参考条件，即已知轨迹的仿真、已知转速的数字体模、仅有方法间对照的实测。

### 图 1 与表 I · 复数网络

```mermaid
flowchart LR
    I["三个角度的复数 IQ"] --> A["复卷积与 AMU<br/>64 通道"]
    A --> B["复卷积与 AMU<br/>32 通道"]
    B --> C["复卷积与 AMU<br/>16 通道"]
    C --> D["四个并联尺度<br/>每支 2 通道"]
    D --> E["拼接为 8 通道"]
    E --> F["1×1 复卷积与 AMU<br/>一幅复数图"]
```

| 层 | 复卷积输出 → 幅度最大值单元 AMU 输出 | 论文表 I / 局部训练 | 作者发布模型 / 实测推理 |
|---|---|---|---|
| 1 | 256 → 64 | 3×3 | 5×3 |
| 2 | 128 → 32 | 5×5 | 7×5 |
| 3 | 64 → 16 | 9×9 | 9×7 |
| 4 | 每支 8 → 2 | 11×11、13×13、15×15、17×17 | 17×9、15×9、13×7、11×7 |
| 5 | 4 → 1 | 1×1 | 1×1 |

网络输入必须是三幅复数 IQ。卷积保留图像尺寸，输出一幅复数重建图。作者 ONNX 与表 I 的卷积核存在差异，分别实现为 `released` 和 `paper`，[训练说明](training.md)列出参数量及权重核对。

### 图 2 · 动态输入与冻结参考

```mermaid
flowchart TD
    A["CAMUS 四腔心灰度与分割"] --> B["生成散射体与心肌运动轨迹"]
    B --> C["三个发射时刻更新位置"]
    B --> D["同一时刻冻结位置"]
    C --> E["SIMUS 生成 RF · 解调与 DAS<br/>三个角度的复数输入"]
    D --> F["SIMUS 生成 RF · 解调与 DAS<br/>31 角相干平均作为标签"]
    E --> G["复数 CNN"]
    G --> H["复数均方误差"]
    F --> H
    B --> J["用已知轨迹评估位移误差"]
    G --> J
```

[仿真与划分](simulation.md)使用公开编号前 94 例的 1,932 帧半周期模板，按病例分为 56/19/19 例。每例前两帧各仿真一个 32×32 心肌图块，共 188 个配对样本。原文使用的 4,324 帧、入选名单与运动网格未完整取得。局部训练在第 624 轮早停，使用验证误差最低的第 604 轮。首轮试跑已查看同一测试集，以下统计用于探索。

### 图 3–4 与表 II · 图像质量和运动误差

![三个留出病例的三角度、局部 CNN、冻结 31 角重建](docs/figures/simulation_images.png)

**图 3a。** 三行分别是第 76–78 例首帧，三列为常规三角度复合、局部训练 CNN 和冻结 31 角。各图独立峰值归一化，动态范围 60 dB。小图块仅覆盖局部心肌。

![相同病例的 PSNR、SSIM 和 MEPE 配对比较](docs/figures/simulation_scores.png)

**图 3b 与图 4 的总体比较。** 每条灰线连接同一留出病例。前两图越高越好，右图的运动误差越低越好。下表用本项目的 19 例、38 帧汇总，不能直接与论文全扇区数据合并。

| 测试指标 | 常规三角度 | 局部 CNN | CNN 减常规的病例配对均值差与 95% 区间 |
|---|---:|---:|---|
| PSNR ↑ | 24.63 dB | 25.21 dB | +0.583 [0.063, 1.101] dB |
| SSIM ↑ | 0.803 | 0.830 | +0.026 [0.006, 0.048] |
| MEPE ↓ | 0.1039 mm | 0.0997 mm | −0.0043 [−0.0182, 0.0061] mm |

![第一对测试帧三个重建方法的局部运动端点误差分布](docs/figures/simulation_motion.png)

**图 4 的空间误差。** 第一对测试帧的 56 个共同测点按端点误差着色，色标限于 0–0.5 mm。全部 19 对合计 796 个共同点。冻结参考本身仍有 0.0853 mm 的追踪误差。CNN 仅 7/19 例的 MEPE 降低，差值区间跨零。两帧样本不能还原收缩末和舒张末的全周期比较。

[训练记录](docs/data/training.json) · [逐帧图像指标](docs/data/test_frames.csv) · [逐例运动误差](docs/data/test_motion.csv) · [重采样结果](docs/data/evaluation.json)

### 图 5–7 · 旋转圆盘

![3、6、9、12 rad/s 的数字圆盘位移场和端点误差](docs/figures/disk_motion.png)

**图 5a 与图 6 的数字实验。** 直径 100 mm 的散斑圆盘含四个无回声囊肿。上排显示示例散斑和稀疏绘制的位移箭头（×12），下排为端点误差，浅灰区域无有效估计。设定 0.25 mm 像素和 1/1500 s 帧间隔。

![数字盘对比度、分布分离度、位移误差和角速度相对误差随转速变化](docs/figures/disk_curves.png)

**图 5b–c 与图 7 的数字实验。** 每个角速度用五个散斑种子，曲线和阴影为均值与 ±1 个样本标准差。12 rad/s 时 MEPE 为 0.0140 mm，角速度相对误差 RAVE 为 1.03%。0 rad/s 的相对误差无定义。缺少原文实物旋转体模 RF，这里直接生成刚体旋转包络，仅验证追踪器和指标计算，无法比较三种成像方法的体模表现。

[数字盘参数](docs/data/settings.json) · [五次重复](docs/data/replicates.csv) · [曲线数据](docs/data/curves.csv)

### 图 8 · 实测心尖四腔心

![实测 A4C 上排重建下排位移，三列分别为三角度、作者 CNN 和 31 角相位补偿](docs/figures/a4c_motion.png)

**图 8a。** 第一组 A4C 推断首帧的 60 dB B 模式图和到下一帧的位移（箭头 ×4）。各图独立归一化。实测缺少心电触发、逐帧时间戳与心肌掩膜，箭头覆盖扇区内可追踪区域，不能指定为收缩末或舒张末。

![三组 A4C 随推断帧次的 SSIM 和 MEPD 曲线](docs/figures/a4c_curves.png)

**图 8b。** 实线为 3 组 A4C 均值，阴影为组间最小至最大值。横轴按推断帧号或帧对起始编号排列，未进行心动周期同步。实测四法共同有效测点合计 28,036 个（全部动态组），与图 B 的重建网格、方法集合和掩膜不同。

| 数据与参考 | 常规三角度 SSIM | 作者 CNN SSIM | 常规三角度 MEPD | 作者 CNN MEPD |
|---|---:|---:|---:|---:|
| 作者单帧仿真，冻结 31 角 | 0.303 | 0.515 | 无帧对 | 无帧对 |
| A4C 60 帧，相位补偿 31 角 | 0.343 | 0.222 | 0.395 mm | 0.459 mm |
| A4C 60 帧，常规 31 角 | 0.356 | 0.218 | 0.438 mm | 0.510 mm |
| 11 组动态实测，相位补偿 31 角 | 0.341 | 0.214 | 0.400 mm | 0.499 mm |

作者单帧的 PSNR 从 16.73 提高至 20.03 dB。原示例输入和参考各自实部与虚部相同，按原值复跑。实测保留真实正交分量。另在 A4C 各组首帧试过倒序、共轭及匹配幅度，未扭转实测 SSIM 趋势。实测 31 角参考与三角度输入共用 RF，无法提供独立真值，不能由 MEPD 判定真实运动误差。

[作者示例](docs/data/author_demo.json) · [实测逐组表](docs/data/summary.csv) · [组均值](docs/data/averages.json) · [输入敏感性](docs/data/sensitivity.csv) · [实测文件核验](docs/data/verification.json)

## 复跑指南

在仓库根目录使用 PowerShell 7。只复核本文的数字时，运行 `python verify_tables.py` 即可，Python 3.9 及以上，无需第三方依赖、原始数据或网络。该脚本从公开表格重新计算组均值、点靶阈值、仿真指标和数字圆盘曲线。要从 RF 重新计算实测指标，需要另备符合下述格式的记录。

### 1. 建立主环境并运行公开实验

```powershell
git clone https://github.com/KNN334/CNN_heart_verasonic.git
Set-Location CNN_heart_verasonic
py -3.9 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py fetch_assets.py --only author
& $py inference.py
& $py psf_benchmark.py
& $py psf_benchmark.py --edge
& $py phantom.py
& $py figures.py
& $py -m unittest -v test_train test_tracking test_beamform test_psf_benchmark test_resolution_metrics test_enhance
```

作者示例写入 `results/author_demo.json` 和 `.npz`。点靶与数字盘不需要作者权重或私有 RF，默认生成图 C 和两张圆盘图到 `results/figures/`，格式为 PNG、PDF、SVG。点靶默认使用 CPU，有兼容的 CUDA 版 PyTorch 时可在两条命令各加 `--device cuda`。本次实测重建在 RTX 4060 上运行，作者 ONNX 推理使用 CPU。不同设备、库版本或随机性可能造成数值差异。无本地 A4C 时跳过一项设备记录集成测试。

### 2. 有实测 RF 时优先运行分辨率实验

创建 `原始数据/`，放入可授权使用的 MATLAB v7.3 文件，如 `scan01_A4C.mat`。文件名末尾按 `_A4C`、`_A2C`、`_PLAX`、`_PSAX` 识别切面。输入必须含 `RcvData{1}`、`Trans`、`TX`、`TW`、`Receive` 和 `P.endDepth` 等元数据。原论文对照还要 `ImgData{1}` 做设备几何核对。脚本只读 MAT，不调用 VSX。

| 输入核对项 | 本批实测 | 对复刻的影响 |
|---|---|---|
| RF 缓冲区 | MATLAB 126976×128×20，通道 33–96，每次 2304 点 | 由 `Receive` 截取前 71424 行，得到 20×31×64×2304 |
| 几何与频率 | 64 阵元，阵距 0.254 mm，中心 2.8 MHz，采样约 11.364 MHz | 论文体内实验为 0.3 mm、3 MHz、12 MHz |
| 时序 | 31 次发射三角扫描 ±30°，按输入顺序取第 29、24、19 次 | 实际先发 +20°。按脚本间隔推算三次跨度 3 ms，论文用连续三次发射 |
| 对照 | 同一帧的 31 角，保留有、无相位补偿两种 | 论文独立采集 32 角，50% 重叠 |
| 缓冲区质量 | 约 0.92%–1.99% 的 RF 样本绝对值达到 16384 | 存在限幅风险，追踪排除 35 mm 内近场 |

本机采集配置 `a3_2vFlashAngles.m` 描述发射角、接收缓存、事件和时序。配置的 300 帧、64 接收通道、每角预分配 4096 行与保存文件不同，离线计算以 MAT 元数据为准。异步设备图仅用于几何校验。其他探头或时序需先重核虚拟源、通道映射和 `TX.Delay`，不要直接套用这些参数。

```powershell
& $py enhance.py --resume
& $py enhance.py --edge --resume
& $py resolution_metrics.py
& $py resolution_metrics.py --edge
& $py compare_receive.py
& $py view_dense.py
& $py view_dense.py --edge
& $py view_dense.py --verify
& $py view_dense.py --edge --verify
```

两套重建应使用相同输入文件。可先给两条 `enhance.py` 加 `--pattern '*_A4C.mat'`，显存不足时用 `--block-rows 32`。`--resume` 跳过已有 NPZ 和配置的记录，更改算法或替换输入后应重新计算。结果目录与采集文件分开，同名派生文件会更新。240 帧的两套复数密集网格约占 6 GB，另需查看器和分析文件空间。

| 本机入口 | 可查内容 |
|---|---|
| `results/aperture/index.html` | **优先查看**，四栏为等权、Edge31、Edge + Soft、Edge + CF，均以当帧 Edge31 峰值为基准 |
| `results/resolution/index.html` | 等权孔径下的三角度、MoCo31、Soft31、CF31，均以当帧 MoCo31 峰值为基准 |
| `results/{resolution,aperture}/<记录>/dense.npz` | `slot`、`radius_mm`、`theta_rad` 和 `standard/comp31/moco31/cf31` 四个复数数组，轴为帧、半径、角度。Soft31 按需计算 |
| `results/aperture/paired.csv` | 两种增强相对同一等权参考的帧级结果，首帧无前驱，位移列留空 |

用浏览器直接打开本机 HTML，可同步放大、移动取样位置、看毫米标尺及切换 60/80 dB。各帧参考峰值会变动，跨帧绝对增益不能从显示亮度读出。移动查看器时保留目录结构及 `sector_*.js`。这些本机文件包含图像或源记录名称。

### 3. 实测 CNN 对照及运动分析

完成第 1 步的作者资产下载并备好上述 MAT 后运行。生成中文概览图需要微软雅黑、黑体或 Noto Sans CJK。

```powershell
& $py run_all.py
& $py figures.py --measured
```

`run_all.py` 顺次运行示例、实测重建、运动评估、输入敏感性、报告与校验。`--measured` 还需要第 2 步的两套密集重建、配对表和至少一组动态 A4C。用 `results/index.html` 看四法对照和追踪箭头。每组输出 `iq.npz`、`metadata.json`、`frames.csv` 和 `reconstruction.mat`，动态组另有 `pairs.csv` 和 `motion.npz`。MATLAB 在项目根目录运行 `view_reconstruction`，也可用 `view_reconstruction('results/scan01_A4C',8)` 指定记录及帧号。

### 4. 重新训练局部 CNN

```powershell
py -3.12 -m venv .venv-sim
$sim = '.\.venv-sim\Scripts\python.exe'
& $sim -m pip install -r requirements-simulation.txt
& $sim fetch_assets.py --only simulator
& $sim -m unittest -v test_simulate test_camus_io
```

按 [simulation.md 的复跑步骤](simulation.md#复跑)下载 CAMUS、检查模板并仿真，用主环境运行训练和评估。`figures.py --camus` 单独重画局部图，绘图程序默认读取的训练输出目录为 `results/camus94_earlystop`，自定义输出时给绘图程序指定 `--camus-dir`。四部分数据都齐备后可用 `figures.py --full` 统一重画原有 10 张图。仅训练或生成数字体模不改写实测推理权重。

### 5. 同步视频、清晰度与分割输入

单独复跑 CNN 点靶实验仅需主环境与作者资产。其余命令需要本地 MAT、第 2 步的边缘加权重建和第 3 步的常规与 CNN 重建。视频程序使用 `imageio-ffmpeg` 编码 H.264，需要微软雅黑、Noto Sans CJK 或苹方字体。

```powershell
& $py cnn_point.py
& $py -m unittest -v test_cnn_point test_clarity
& $py device_match.py
& $py cine.py
& $py cine.py --excerpt
& $py cine.py --export-inputs
& $py clarity.py --roi-config a4c_roi.json
& $py clarity_plot.py --roi-config a4c_roi.json
```

- 打开 `results/videos/index.html`，切换记录、连续 RF、设备配对图集和 A4C 局部放大。支持暂停、左右键逐帧和倍速。移动时保留同目录 MP4。`--excerpt` 另外生成第一组 A4C 的短片和 GIF。
- `results/segmentation_inputs/<切面代号>/<方法>/01.png` 等是无文字、无标尺、无箭头的 8 位 B 模式图。A2C 和 A4C 共 6 组 × 20 帧 × 6 种方法，即 720 张，按同一帧号配对。各图 641×529 像素，左上原点为 (−80, 0) mm，横向向右、深度向下，步距 0.25 mm。`grid.json` 记录坐标、增益和轴顺序。`sector.png` 仅标识共同有效扇区，**不能当左室标签**。原始复数 IQ 仍然保留。
- [a4c_roi.json](a4c_roi.json) 按本批记录排序指定候选区域。新采集数据、删减记录或重命名后，需要先重新核对区域。仅运行 `& $py clarity.py` 可只算扇区纹理，不做手工区域分析。`clarity_plot.py` 的三列版式用于三组指定 A4C。
- 原始 IQ 与重建结果均保留在本机。直接从 GitHub 下载代码可复算已发布统计及合成点靶，无法在没有对应 RF 的情况下重新生成实测视频。

### 6. 复跑 PCA 和条件扩散

仅重画公开统计图可在主环境执行 `& $py diffusion_plot.py --published`。从头训练需先按 [CAMUS 下载和校验指南](simulation.md#复跑)准备前 94 例 4CH 数据，并按第 1 步准备作者的极坐标网格文件。无需先运行 SIMUS。两个训练脚本会更新本地同名权重，保留历史实验时请另存输出目录。以下使用第 1 步的主环境，训练优先使用 CUDA。

```powershell
& $py -m unittest -v test_lv_axis test_a4c_diffusion test_diffusion_clarity
& $py lv_axis.py --example
& $py a4c_diffusion.py
& $py lv_probe.py
& $py diffusion_eval.py
& $py diffusion_point.py
& $py diffusion_plot.py --local
```

`results/lv_axis/local_example.png` 展示第一例 ED/ES 的原始、固定角度摆正与标签逆变换。`results/diffusion/camus_overlay.png` 展示测试集首例的预测和原标签。训练日志、权重和评价表在 `results/diffusion/`。合成结果使用的种子见脚本，不同 PyTorch 版本和计算设备可能有差异。

本批实测还需要第 5 步导出的三组 A4C，每组 20 张同网格 PNG、视野掩膜和几何信息。下列命令保留原始 RF 和输入图，在 `results/diffusion/` 单独输出研究图、变化量、预测质检与视频。

```powershell
& $py lv_axis.py --measured --example
& $py diffusion_measured.py
& $py diffusion_clarity.py
& $py lv_transfer.py
& $py diffusion_video.py --paired --qc --preview
```

打开 `results/diffusion/videos/index.html` 可按记录、模式和帧号查看。`--paired` 需原始 MAT 和帧匹配信息，`--qc` 需先运行 `lv_transfer.py`。连续视频仅以 4 帧/秒慢放。公开预览仅保留 A4C-01 已展示的 8 帧与通过筛选的 3 组设备配对。换数据时需核对几何、帧数、取样带与上传范围。

## 逐文件说明

表中数字对应论文公式，其他名称对应下面的推导。无独立数学模型的文件列出其数据处理或校验规则。

| 文件 | 作用与输入输出 | 公式或依据 |
|---|---|---|
| [lv_axis.py](lv_axis.py) | 估计可信标签长轴，固定角度变换，检查往返损失 | 毫米坐标协方差、主特征向量与旋转矩阵 |
| [a4c_diffusion.py](a4c_diffusion.py) | CAMUS 退化、条件残差扩散训练、DDIM 与锐化 | 余弦加噪、残差均方误差、6 步采样与高通限幅 |
| [lv_probe.py](lv_probe.py) | 单独训练并冻结左室分割模型 | 二元交叉熵与软 Dice，预测阈值 0.5 |
| [diffusion_eval.py](diffusion_eval.py) | 评价 ED/ES 退化、锐化、扩散和已知标签的 PCA 对照 | 区域 PSNR、SSIM、全图 Dice、HD95 与病例配对重采样 |
| [diffusion_point.py](diffusion_point.py) | 生成 100 mm 处的同深双点并运行显示增强 | RF 叠加、扫描转换、谷深与 −6 dB 判据 |
| [diffusion_measured.py](diffusion_measured.py) | 实测 31 角图的研究性增强与采样差异图 | 固定随机场、扇区边缘渐变、12 灰阶限幅 |
| [diffusion_clarity.py](diffusion_clarity.py) | 在显示网格重算三组 A4C 并绘图 | 取样带统计、50% 交点偏移、相邻帧残差差值 |
| [lv_transfer.py](lv_transfer.py) | 对未标注的实测数据做分割迁移质检 | 八邻域连通分量占预测前景的比例 |
| [diffusion_video.py](diffusion_video.py) | 输出同帧视频、局部放大、设备配对与轮廓质检 | 对齐推断帧号，绝对灰度差乘 8 |
| [diffusion_plot.py](diffusion_plot.py) | 汇总配对变化、模拟双点曲线和本地标签叠图 | 逐病例差值均值、百分位区间、双点谷深 |
| [device_match.py](device_match.py) | 按槽位还原设备检测图，筛选可对齐帧 | 对数包络 Pearson 相关，双向最大值与次优差 |
| [cine.py](cine.py) | 生成六路视频、配对图集、GIF 及无叠字灰度 PNG | 扇区坐标变换、固定峰值 60 dB 压缩与量化 |
| [video_template.html](video_template.html) | 离线查看 MP4、慢放及按 RF 帧号切换 | 按视频帧索引和清单映射推断帧号 |
| [clarity.py](clarity.py) | 同网格评估 ACF、局部明暗差、gCNR、过渡宽度 | 纹理自相关、式 (6)、中位数、保序回归 |
| [clarity_plot.py](clarity_plot.py) | 绘制 A4C 取样位置和三组配对指标 | 时间平均包络、平行带坐标及组均值 |
| [cnn_point.py](cnn_point.py) | 同网格同输入比较常规方法与作者 ONNX 的合成点响应 | 弧长、−6 dB 宽度、双点凹陷 |
| [beamform.py](beamform.py) | 读取 RF、恢复时序、阵元延迟、基带插值、相位补偿、设备图核对 | 环形余弦相似度、虚拟声源、DAS、双扫向相关、接收权重 |
| [enhance.py](enhance.py) | 从 RF 分块计算密集极坐标 IQ，保留四路复数结果 | 加权 DAS、CF、Soft31 |
| [resolution_metrics.py](resolution_metrics.py) | 固定区域逐层计算纹理宽度、增益、运动一致性，按切面生成代号 | 归一化自相关、四分位增益、NCC、式 (10) |
| [compare_receive.py](compare_receive.py) | 逐帧核对槽位和坐标，比较等权、边缘、边缘加温和三法 | 同一基线增益、共同测点 NCC、式 (10) |
| [psf_benchmark.py](psf_benchmark.py) | 生成孤立点和两点 RF，输出剖面和分离阈值 | 高斯脉冲、−6 dB 宽度、旁瓣和中心凹陷 |
| [view_dense.py](view_dense.py) | 编码四路显示幅度，生成并逐帧核验本机查看器 | 共用峰值的 20 log₁₀ 幅度，量化步长 1/256 dB |
| [dense_template.html](dense_template.html) | 联动取样、标尺、缩放与动态范围 | 极坐标反变换与显示插值 |
| [fetch_assets.py](fetch_assets.py) | 获取作者模型、演示 H5、许可和 PyMUST wheel | 固定版本、Git 对象散列及 SHA-256 |
| [inference.py](inference.py) | 复数输入补边、ONNX 推理、裁剪、作者示例评估 | 复卷积与 AMU、B 模式、式 (3)–(4) |
| [reconstruct.py](reconstruct.py) | 实测逐帧形成三角度、CNN、常规及相位补偿 31 角 | DAS、相干平均、相位补偿 |
| [tracking.py](tracking.py) | 由线性包络得到两层窗口的位移、相关峰与有效性 | 归一化互相关与抛物线亚像素修正 |
| [evaluate.py](evaluate.py) | 扇区扫描转换、SSIM、位移差和 MATLAB 导出 | 双线性插值、式 (4) SSIM、式 (10) |
| [sensitivity.py](sensitivity.py) | 测试三角度顺序、复共轭与增益约定 | 取共轭、倒序、按示例与输入的平均模之比缩放再算 SSIM |
| [report.py](report.py) | 统计序列均值、生成概览和逐帧图 | 图像独立峰值归一化、按组平均 |
| [report_template.html](report_template.html) | 显示四法图像、曲线、槽号和位移 | 显示箭头 ×4，不更改位移数值 |
| [view_reconstruction.m](view_reconstruction.m) | 在 MATLAB 查看导出的复数 IQ 和共同有效向量 | 幅度对数压缩、扇区转换和位移显示 |
| [check_outputs.py](check_outputs.py) | 核验模型、原始记录清单、MAT 与 NPZ 一致性、PNG 完整性 | 重算 SSIM 与式 (10) |
| [run_all.py](run_all.py) | 调度作者示例和实测 CNN 管线 | 按依赖顺序运行，无独立公式 |
| [fetch_camus.ps1](fetch_camus.ps1) | 从固定镜像下载模板、标签、配置及许可 | 检查压缩流并写 SHA-256 清单 |
| [camus_io.py](camus_io.py) | 解码 NIfTI、图像间距、帧率、标签 | 像素索引乘像素间距得到毫米坐标 |
| [audit_camus.py](audit_camus.py) | 核验病例配对、分割、帧数与数据清单 | 散列与尺寸一致性、病例计数 |
| [simulate.py](simulate.py) | 从模板构造散射体、时变心肌和冻结参考 | 式 (2)、轮廓插值、SIMUS 与复合 |
| [train.py](train.py) | 病例隔离、两种复数网络、反向传播、保存最佳参数 | AMU、式 (1)、Adam 与早停 |
| [evaluate_simulation.py](evaluate_simulation.py) | 检查已知轨迹、留出集图像、位移及病例配对重采样 | 式 (1)、(3)–(4)、(7)–(8) |
| [phantom.py](phantom.py) | 合成旋转散斑、囊肿和噪声，评估已知刚体运动 | 式 (5)–(9)、旋转矩阵、角速度 |
| [figures.py](figures.py) | 将上述 NPZ 和 CSV 绘成原有 10 张图 | 统一或独立峰值、病例均值、范围、样本标准差 |
| [verify_tables.py](verify_tables.py) | 仅从公开表格复核正文主要结果 | 按序列等权、相对变化、双点阈值、重复均值 |

| 测试文件 | 覆盖的计算 |
|---|---|
| [test_lv_axis.py](test_lv_axis.py) | 非等距坐标、主轴周期、整段角度与不可信掩膜回退 |
| [test_a4c_diffusion.py](test_a4c_diffusion.py) | 数据分组、扩散更新、限幅、区域指标与标签几何、双点判据 |
| [test_diffusion_clarity.py](test_diffusion_clarity.py) | 匹配帧、已知斜坡、取样带、残差与分组平均 |
| [test_cnn_point.py](test_cnn_point.py) | 同输入顺序及增益、极坐标静止双点 RF 与凹陷 |
| [test_clarity.py](test_clarity.py) | 配对拒绝、坐标映射、60 dB 量化、已知斜坡和共用有效帧 |
| [test_beamform.py](test_beamform.py) | 分数延迟聚焦、双扫向相移、环形顺序与本机首条 A4C 的设备对照 |
| [test_enhance.py](test_enhance.py) | 分块及重叠、零能量 CF、孔径、圆盘角速度 |
| [test_psf_benchmark.py](test_psf_benchmark.py) | 探头几何、主瓣宽度与旁瓣、角度相干性及单点聚焦 |
| [test_resolution_metrics.py](test_resolution_metrics.py) | 高斯自相关的解析宽度、弱强分组、静止记录和共同测点 |
| [test_tracking.py](test_tracking.py) | FFT 与直接相关、已知平移、掩膜、非有限值和无信号 |
| [test_camus_io.py](test_camus_io.py) | NIfTI 顺序、间距、字节序、帧率和网格不一致 |
| [test_simulate.py](test_simulate.py) | SIMUS 单点定位、分块求和、动态与冻结时刻、病例划分 |
| [test_train.py](test_train.py) | 复数 AMU、网络梯度、病例隔离、检查点重载、学习率与早停 |

[主环境依赖](requirements.txt)用于实测处理、推理、训练、数字盘与绘图。[仿真环境依赖](requirements-simulation.txt)用于 PyMUST 和 CAMUS。测试按环境分组运行。

## 方法与公式

式号沿用 Lu 等人的[论文](https://doi.org/10.1109/TUFFC.2023.3326377)。下文另列出本项目的时序推断、波束形成、相位补偿及追踪计算，便于复核实现。**动态仿真提供已知运动轨迹，冻结发射提供图像参考，实测数据仅能比较不同重建方法的一致性。**

### 条件扩散与主轴变换

这是独立于 Lu 等人原论文的探索实验。参照 [DDPM](https://arxiv.org/abs/2006.11239) 的加噪学习和 [DDIM](https://arxiv.org/abs/2010.02502) 的确定性采样。训练中先旋转个体图块，再模拟方向相关的模糊，推理时保留实测原方向。

**毫米坐标 PCA。** `lv_axis.py` 在像素中心取 $p_i=(s_x x_i,s_z z_i)^T$，以可信 ED 左室腔二值掩膜为权重 $w_i$。取协方差最大特征值对应的单位特征向量 $v$。

```math
\mu=\frac{\sum_i w_i p_i}{\sum_i w_i},\qquad
C=\frac{\sum_i w_i(p_i-\mu)(p_i-\mu)^T}{\sum_i w_i},\qquad
Cv=\lambda_{\max}v.
```

从深度正方向计角 $\phi=\mathrm{atan2}(v_x,v_z)$，按 180° 周期选取绝对值不超过 90° 的角。PCA 无法区分心尖与基底，若需要规定解剖朝向，还需心尖和瓣环中点。设 $S=\mathrm{diag}(s_x,s_z)$，像素变换为 $S^{-1}R(\phi)S$ 并平移到可容纳整幅图的画布。固定整段角度，标签最近邻插值，灰度或概率双线性插值。无可信标签、掩膜触边、不连通、少于 64 像素或特征值比小于 1.5 时保持原图。几何检查本身不验证解剖。`sector.png` 仅表示扇区。

**训练样本与退化。** `a4c_diffusion.py` 每帧在心肌标签附近抽取 6 个 128×128 图块，共 6,726 个。随机旋转 ±45°，取中心 80×80。灰度除以 255，设原图为 $x$、退化观察为 $y$。

```math
y=\mathrm{clip}_{[0,1]}\left(U_2D_2(G_{\sigma_x,\sigma_z}*x)+\sigma_n\epsilon\right),
\qquad r_0=(x-y)/0.055 .
```

高斯标准差按像素计，横向取 1、1.65、2.3，纵向取 0.5、0.75、1。$D_2$ 将横向每两列平均，$U_2$ 双线性插值回原尺寸，噪声标准差在 0 至 0.022 间均匀抽样。验证和测试固定为 1.65、0.75、0.012，测试时奇数宽度先复制末列，处理后裁回。这个人为退化没有按实测声场标定。CAMUS 像素间距 0.308 mm，实测为 0.25 mm 的显示采样，实测保留原网格，纹理尺度、增益及设备处理均存在差异。

**残差预测与采样。** 取 $t$ 在 0 至 1 之间均匀分布，$a_t=\cos(\pi t/2)$，$b_t=\sin(\pi t/2)$。用独立标准高斯噪声 $\eta$ 构造

```math
r_t=a_t r_0+b_t\eta,\qquad
L=\mathbb{E}\left[\left\|f_\theta(r_t,y,t)-r_0\right\|_2^2\right].
```

U-Net 含 160,225 个参数，AdamW，批量 24，学习率由 0.0008 余弦下降到 0.00008，训练 3,000 步。在验证集固定的 104 个图块上按限幅输出的均方误差选权重，最佳第 3,000 步。[模型配置](docs/data/diffusion_config.json) · [验证记录](docs/data/diffusion_training.csv)

从 $r_1$ 的高斯随机场开始，做 6 步确定性更新。每步 $s=t-1/6$。

```math
\hat r_0=\mathrm{clip}_{[-4,4]}(f_\theta(r_t,y,t)),\qquad
\hat\eta=(r_t-a_t\hat r_0)/b_t,\qquad
r_s=a_s\hat r_0+b_s\hat\eta .
```

用两组独立初始场及其相反数得到 4 个结果，将最终残差平均后乘回 0.055，记作 $q$。`diffusion_measured.py` 整段固定初始场，降低随机变化。另存四次限幅前输出的逐像素标准差，表示对随机起点的敏感性，无法给出解剖正确概率。普通锐化使用 $q=0.6(y-G_{1.65,0.75}*y)$。两者均使用以下约束。

```math
h=\mathrm{clip}_{[-12/255,12/255]}(q-G_{3,3}*q),\qquad
\hat x=y+w\left(\mathrm{clip}_{[0,1]}(y+h)-y\right).
```

CAMUS 评价取 $w=1$。实测扇区外及内侧 8 像素内取 0，再用 12 像素线性过渡到 1。低频抑制和限幅只约束显示改动，无法保证结构真实。`diffusion_clarity.py` 在 8 位显示图上双线性采样并反算显示包络，复用下文的明暗带计算。若 $e_k$ 为第 $k$ 帧输出灰阶减输入灰阶，则残差帧间变化取扇区内 $|e_k-e_{k-1}|$ 均值。交点位移取同帧两条剖面 50% 交点距离的绝对值。`diffusion_point.py` 将 8 位图映回 dB 后使用本文末尾的双点判据。

**分割与评价。** `lv_probe.py` 训练另一套 U-Net，输入为未经人为退化的训练集 B 模式图，监督为左室腔标签。图像等比例补方、缩至 192×192，训练增强包括旋转、平移、缩放与亮度变化。损失为二元交叉熵加 1 减软 Dice。训练 1,800 步，每 100 步验证一次，按 38 张验证端帧在 192 网格的 Dice 选第 1,000 步，评价时将概率图映回原网格并以 0.5 二值化。[分割模型验证记录](docs/data/diffusion_probe_training.csv)

`diffusion_eval.py` 在左室腔与心肌标签并集上计算相对同一张未退化 CAMUS 图的均方误差和 $-10\log_{10}(\mathrm{MSE})$，SSIM 使用 7×7 窗并在该区域内平均，灰度范围为 1。Dice 和 HD95 在整张原网格评价，避免借助真实轮廓裁掉误检。主实验推理不输入测试标签。仅额外的 `pca_oracle` 组使用 ED 标签拟合变换 $T$，令 $F$ 为限幅扩散，求 $y+T^{-1}(F(Ty)-Ty)$ 并截断到 0 至 1。该组以直接扩散为差值基准，其他组以退化输入为基准。

### 设备配对及清晰度的计算

**配对。** `device_match.py` 用推断后的 RF 顺序重排 `display_corr`。在设备网格 35–120 mm 深度内，计算常规 31 角对数包络与设备图的 Pearson 相关。设相关矩阵为 $C$，同时满足下式才接受第 $i$ 个 RF 帧与第 $j$ 个设备槽。行列的最小领先量也排除了平局。

```math
C_{ij}\ge 0.90,\quad
C_{ij}-\max_{k\ne j}C_{ik}\ge 0.10,\quad
C_{ij}-\max_{k\ne i}C_{kj}\ge 0.10.
```

240 帧共接受 32 帧。未匹配的帧不插值、不重复设备画面。RF 视频各栏共用本组常规 31 角全序列峰值，设备栏以本组设备缓冲峰值定标。设参考峰值为 $A_0$，对线性包络先做空间插值，再取

```math
D(p)=20\log_{10}\left(\max\left(10^{-3},\min\left(1,\frac{A(p)}{A_0}\right)\right)\right),\qquad
I_8(p)=\mathrm{round}\left[255\left(1+\frac{D(p)}{60}\right)\right].
```

**统一采样。** `clarity.py` 在 CNN 的 160 条角线上分析，将边缘加权的密集包络双线性插值到同一网格。各路均去掉超出密集网格的最后一行，保留 307×160。采用后文相同的三层纹理自相关算法。原图 A–B 使用 1217×320 网格，其数值与新表会因采样、插值和分析组别而不同。设备图在自身笛卡尔网格取样，仅做局部强度比较。

**候选暗区和亮带。** 观察各组常规 31 角的时间平均包络后选定一条基准线。横坐标 $x$ 从 −22 到 −6 mm，步长 0.5 mm。用法向距离 $u$ 建立与基准线平行的取样带。三组 A4C 的 $(b,s)$ 依次为 (109, 0.36)、(108, 0.38)、(104, 0.55)，$b$ 以 mm 计。

```math
z=b+s(x+14)+u\sqrt{1+s^2},\qquad -22\le u\le 3\ \mathrm{mm}.
```

$u$ 按 0.25 mm 取样。暗区 $L$ 取 −22 至 −14 mm，亮带 $H$ 取 −3 至 +3 mm。基于量化前的 $D$ 计算亮暗差，gCNR 使用论文式 (6)，在 −60 至 0 dB 内统一分 32 箱。黑位或高亮截断可能影响直方图，gCNR 不保证边界位置正确。

```math
d_L=\mathrm{median}_{L}D,\qquad d_H=\mathrm{median}_{H}D,\qquad \Delta D=d_H-d_L.
```

对每个 $u$ 取横向中位数，通过保序回归拟合从暗到亮的单调剖面 $f$。线性插值寻找首次达到 20%、50% 和 80% 的位置。亮暗差低于 6 dB 或无法包围阈值时不报告过渡宽度。各方法比较限于共同有效帧，60 帧 A4C 在六路均满足条件。

```math
f=\arg\min_{g\,\mathrm{nondecreasing}}\sum_u
\left[g(u)-\mathrm{median}_x D(x,z(x,u))\right]^2
```

```math
u_q=\inf\{u:f(u)\ge d_L+q\Delta D\},\qquad W_{20-80}=u_{0.8}-u_{0.2}.
```

这里的过渡宽度受多层反射、取样位置和单调拟合影响，不能与点目标的 −6 dB 主瓣宽度互换。

**左室分割评价。** 以 $P$ 表示预测掩膜，$G$ 表示参考标签。Dice 衡量面积重叠。CAMUS 实验把两个方向的最近边界距离合并，保留所有重复值，取第 95 百分位。像素先换算为 mm。若预测为空，Dice 计 0，HD95 取图像对角线长度，本次测试无空预测。

```math
\mathrm{Dice}=\frac{2|P\cap G|}{|P|+|G|},\qquad
d(a,B)=\min_{b\in B}\lVert a-b\rVert_2.
```

```math
\mathrm{HD95}=Q_{0.95}\left(
[d(p,\partial G)]_{p\in\partial P}\,\Vert\,
[d(g,\partial P)]_{g\in\partial G}
\right).
```

上式中间的双竖线表示拼接两个距离列表。

### 从接收缓冲区恢复 RF 序列

[beamform.py](beamform.py) 的 `metadata` 和 `read_rf` 按 `Trans.Connector` 选择 64 个阵元，按 `Receive.startSample` 和 `endSample` 分割每个发射事件。一次发射占 2304 点，31 次共 71424 点。每个文件读出 20 个槽位，数组依次为槽位、发射、阵元、采样点。

`order_rf` 每隔一次发射、每八个阵元抽取第 301–1950 个采样点，展平为槽位向量 $u_t$。令 $T$ 为槽位数，按零起点计算

```math
c_t=\frac{\langle u_t,u_{(t+1)\bmod T}\rangle}
{\lVert u_t\rVert_2\lVert u_{(t+1)\bmod T}\rVert_2},
\qquad
t_0=(1+\arg\min_t c_t)\bmod T .
```

从 $t_0$ 起按环形顺序读取，最弱连接两侧的帧不做相邻帧追踪。原始文件缺少时间戳，首帧顺序属推断。若 $\min_t c_t>0.999$，该序列只评估图像。设备图像缓冲区异步更新，`check_display` 比较不同原始槽位的对数幅度相关性，仅用于排查时延和几何偏差。

### 虚拟声源与延迟求和

[beamform.py](beamform.py) 的 `metadata` 和 `DAS` 使用 mm、μs、MHz。声速 $c=1.54$ mm/μs，中心频率 $f_c=2.8$ MHz，波长 $\lambda=c/f_c$。第 $k$ 次发射的负焦距 $F_k$ 以波长计，偏转角为 $\alpha_k$。设阵元位置 $e_m=(x_m,0)$，像素 $p=(r\sin\theta,r\cos\theta)$。虚拟源 $s_k$ 和发射延迟基准 $d_k$ 为

```math
s_k=\lambda F_k(\sin\alpha_k,\cos\alpha_k),
\qquad d_k=\min_m\lVert e_m-s_k\rVert_2 .
```

用 $(\lVert e_m-s_k\rVert_2-d_k)/\lambda$ 核对 `TX.Delay`。加入 `TW.peak` 对应的路程 $d_{\mathrm{pk}}=1.25048$ mm 后，零起点分数采样索引为

```math
\nu_{km}(p)=\frac{f_s}{c}
\left(\lVert p-s_k\rVert_2-d_k+\lVert p-e_m\rVert_2+d_{\mathrm{pk}}\right).
```

采样频率 $f_s\approx11.364$ MHz，解调频率 $f_d\approx2.841$ MHz。对通道 RF 信号 $a_{km}[n]$ 用 FFT 构造解析信号，$\mathcal H$ 表示希尔伯特变换，$\omega_d=2\pi f_d/f_s$。在基带 $b_{km}$ 上做线性插值，恢复传播相位后对阵元等权平均，得到每次发射的复数图 $Q_k$。

```math
b_{km}[n]=(a_{km}[n]+\mathrm{i}\mathcal H\{a_{km}\}[n])e^{-\mathrm{i}\omega_d n}
```

```math
Q_k(p)=\frac{1}{64}\sum_{m=1}^{64}
\mathrm{interp}_{\mathrm{lin}}(b_{km},\nu_{km}(p))\,e^{\mathrm{i}\omega_d\nu_{km}(p)} .
```

[reconstruct.py](reconstruct.py) 的 `process` 按 $-20^\circ,0^\circ,+20^\circ$ 取第 29、24、19 次发射组成输入 $X$。按脚本时序推算，这三次发射跨度为 3 ms。常规三角度与常规 31 角复合均在取模前相干平均。

```math
Q_{\mathrm{std}}=\frac{Q_{29}+Q_{24}+Q_{19}}{3},
\qquad Q_{31}=\frac{1}{31}\sum_{k=1}^{31}Q_k .
```

### 实测 31 角相位补偿对照

`beamform.doppler_compound` 对上扫第 1–16 次和下扫第 17–31 次分别计算相邻发射相关，避开转向点。$\langle\cdot\rangle_s$ 表示扫向 $s$ 内相邻对的均值，星号为复共轭。$G$ 为高斯平滑，径向和角向标准差分别为 1.5、1.0 个像素。分母下限为 $10^{-12}$。

```math
R_s=\frac{G(\langle Q_{k+1}Q_k^*\rangle_s)}
{\sqrt{G(\langle |Q_k|^2\rangle_s)\,G(\langle |Q_{k+1}|^2\rangle_s)}} .
```

两个扫向的角度增量相反，其相关乘积可部分抵消转向相位。以第 24 次零度发射为时间基准，低相干处保留原相位。

```math
\Delta\phi=
\begin{cases}
\frac{1}{2}\arg(R_{\uparrow}R_{\downarrow}), & \sqrt{|R_{\uparrow}R_{\downarrow}|}\ge 0.3,\\
0, & \mathrm{otherwise}.
\end{cases}
\qquad
Q_{\mathrm{mc}}=\frac{1}{31}\sum_{k=1}^{31} Q_k e^{-\mathrm{i}(k-24)\Delta\phi}.
```

该方法假设局部相位近似匀速变化。单次相移绝对值达到 $\pi/2$ 时可能混叠，且未校正包络平移。两种 31 角对照都与输入共享 RF，区别于论文独立采集的 32 角、50% 重叠运动补偿序列。

### 动态输入与冻结参考

[simulate.py](simulate.py) 的 `make_scene` 在 CAMUS 模板指定的局部扇区内按面积均匀布点，密度为每平方波长 10 个散射体。按论文式 (2)，散射体 $m$ 的反射系数由模板灰度 $I_m\in[0,255]$ 和独立标准正态变量 $\xi_m$ 决定。本项目取 $\gamma=0.5$。

```math
\mathrm{RC}_m=(I_m/255)^{1/\gamma}\xi_m,\qquad \xi_m\sim\mathcal N(0,1).
```

`contours` 和 `displacement` 以左室腔中心 $o_t$ 为原点，在 360 个方向估计心肌内、外半径 $a_t,b_t$。首帧径向距离为 $\rho$ 的散射体沿同一单位方向 $v$ 运动。壁内相对深度 $w$ 限于 $[0,1]$，位移按 mm 计。

```math
w=\mathrm{clip}\left(\frac{\rho-a_0}{\max(b_0-a_0,10^{-6})},0,1\right),
\qquad
\Delta p_t=o_t-o_0+v\left[(1-w)(a_t-a_0)+w(b_t-b_0)\right].
```

`positions` 在轮廓帧间线性插值，端点外推一个发射间隔。心肌反射系数固定，心肌外散射体位置固定、幅值随模板更新。`image_dw` 用 PyMUST SIMUS 生成 RF，再解调和波束形成。记其在角度 $\alpha$、散射体位置对应时刻 $t$ 的复数图为 $D_\alpha(t)$。`render_pair` 令 $\tau=1/3850$ s，以零度发射为时间中心，冻结参考的 31 次发射共用同一散射体分布。

```math
X_t=\left[D_{-20^\circ}(t-\tau),D_{0^\circ}(t),D_{+20^\circ}(t+\tau)\right],
\qquad Y_t=\frac{1}{31}\sum_{j=0}^{30}D_{(-20+40j/30)^\circ}(t).
```

发射间隔 $\tau$ 决定同一输入内的运动，模板帧率决定相邻输出间的运动。每例取前两帧、每帧一个 32×32 图块。94 例按病例划分为训练 56、验证 19、测试 19 例。完整设置见 [simulation.md](simulation.md)。

### 复数卷积与训练目标

[train.py](train.py) 的 `ComplexBlock` 将实部 $A$、虚部 $B$ 分别送入两套带偏置的实卷积 $C_R,C_I$。`amu` 在每组四个通道内逐像素选择模最大的完整复数值，实部和虚部共用索引。

```math
Z=C_R(A)-C_I(B)+\mathrm{i}\,[C_R(B)+C_I(A)],
\qquad
\mathrm{AMU}(Z_1,\ldots,Z_4)=Z_{\arg\max_j |Z_j|^2}.
```

`CardiacCNN` 含五层复卷积，第四层拼接四个尺度，第五层以 $1\times1$ 卷积和 AMU 输出一幅复数图。按论文式 (1)，对每批 $B_s$ 个高 $H$、宽 $W$ 的样本，`epoch_loss` 计算逐像素复误差模平方的均值。

```math
\mathcal L(\vartheta)=\frac{1}{B_sHW}
\sum_{b=1}^{B_s}\sum_p\left|f_\vartheta(X_b)(p)-Y_b(p)\right|^2,
\qquad \widehat\vartheta=\arg\min_\vartheta\mathcal L(\vartheta).
```

`fit` 使用 Xavier 初始化、Adam、批量 16 和初始学习率 $10^{-4}$。验证误差连续 10 轮未下降则学习率减半，连续 20 轮未下降则停止，并恢复最佳验证权重。局部仿真训练采用表 I 的卷积核。实测推理由 [inference.py](inference.py) 的 `Reconstructor.predict` 调用作者发布的 ONNX 权重，沿深度末端和角度两侧对称扩展至 480×192，推理后裁回。两种模型的卷积核差异见 [training.md](training.md)。

### 包络追踪与亚像素位移

[evaluate.py](evaluate.py) 的 `Cartesian` 对线性包络 $|Q|$ 双线性插值，实测方格间距为 0.4 mm，仅追踪半径至少 35 mm 的扇区。局部仿真用 0.10 mm 方格，追踪后旋回探头坐标。对相邻帧模板窗 $A$ 和偏移 $d$ 的目标窗 $B_d$，[tracking.py](tracking.py) 的 `_ncc` 用 FFT 计算分子，以积分图计算局部方差。

```math
S(d)=\frac{\sum_p(A_p-\bar A)(B_{d,p}-\bar B_d)}
{\sqrt{\sum_p(A_p-\bar A)^2\sum_p(B_{d,p}-\bar B_d)^2}} .
```

`track` 先用 33×33 窗、步长 16、搜索半径 8，再用 17×17 窗、步长 8、残差搜索半径 3，单位均为像素。细层以有效粗层位移的双线性插值取整为预测，缺失时从零开始。`_peak` 在整数峰两侧沿每个轴取 $S_-,S_0,S_+$，估计亚像素修正量

```math
\delta=\frac{S_+-S_-}{2(2S_0-S_--S_+)}.
```

峰值接近 1 时修正量设为零。排除峰值低于 0.5、搜索边界峰、零方差窗和掩膜外窗口。将预测、整数残差和亚像素修正相加，再乘方格间距，得到右向和深向为正的帧间位移，单位 mm。

### 图像与运动指标

**图像质量，论文式 (3) PSNR 与式 (4) SSIM。** `inference.bmode` 对每幅图独立归一化。动态范围为 60 dB，压缩后截断成 8 位灰度。全零图直接返回零。

```math
B(Q)=\left\lfloor255\,\mathrm{clip}
\left(1+\frac{20}{60}\log_{10}\frac{|Q|}{\max_p|Q(p)|},0,1\right)\right\rfloor .
```

设 $U,V$ 为待评图和对照图，$N$ 为极坐标图像像素数，灰度峰值 $L=255$，除以 255 后等价取 $L=1$。PSNR 单位为 dB。`evaluate.compare` 对 $7\times7$ 窗的 SSIM 取均值，$\mu$ 为窗内均值，$\sigma^2$ 和 $\sigma_{UV}$ 为样本方差和协方差，$C_1=(0.01L)^2$，$C_2=(0.03L)^2$。

```math
\mathrm{PSNR}=20\log_{10}\frac{L}{\sqrt{N^{-1}\sum_p(U_p-V_p)^2}}
```

```math
\mathrm{SSIM}_{\mathrm{window}}=
\frac{(2\mu_U\mu_V+C_1)(2\sigma_{UV}+C_2)}
{(\mu_U^2+\mu_V^2+C_1)(\sigma_U^2+\sigma_V^2+C_2)} .
```

仿真图像指标以冻结参考为对照。实测比较 SSIM 与位移差。独立峰值归一化削弱了绝对增益的影响，图像分数改善不保证复数 IQ 误差下降。

**仿真运动误差，论文式 (7) EPE 与式 (8) MEPE。** [evaluate_simulation.py](evaluate_simulation.py) 的 `movement` 取测点 $i$ 周围最近 12 个心肌散射体的平均帧间位移 $m_i$，要求最远邻居在 0.55 mm 内。$P$ 是三角度常规复合、局部 CNN 和冻结参考均追踪成功且有已知轨迹的测点集合，$\hat m_i$ 为估计位移。

```math
\mathrm{EPE}_i=\lVert\hat m_i-m_i\rVert_2,
\qquad
\mathrm{MEPE}=\frac{1}{|P|}\sum_{i\in P}\mathrm{EPE}_i .
```

**实测位移差，论文式 (10)。** [evaluate.py](evaluate.py) 的 `evaluate` 对四种方法共同有效的测点集合 $P$ 计算平均端点差。$A$ 为三角度常规复合或作者 CNN，$R$ 为 31 角相位补偿或常规 31 角复合。

```math
\mathrm{MEPD}(A,R)=\frac{1}{|P|}\sum_{i\in P}
\lVert\hat m_i^{A}-\hat m_i^{R}\rVert_2 .
```

MEPE 和 MEPD 均以 mm 计，先在单帧对内平均，再对有效帧对等权平均。实测按序列等权汇总。低相关点被剔除会使结果偏向易追踪区域。仿真方法差值由 `paired_difference` 在病例内先平均 CNN 减常规复合的差，再按病例有放回抽样 20,000 次，以第 2.5 和 97.5 百分位给出探索性区间。

**数字体模，论文式 (5) CNR、式 (6) gCNR 与式 (9) RAVE。** 设 $c,b$ 分别表示无回声囊肿与背景，$p_c,p_b$ 为同一灰度分箱下归一化的概率质量，$\omega>0$ 为设定的旋转角速度，$\hat\omega$ 为圆盘内估计角速度的均值，两者单位均为 rad/s。

```math
\mathrm{CNR}=20\log_{10}\frac{|\mu_c-\mu_b|}{\sqrt{\sigma_c^2+\sigma_b^2}},
\qquad \mathrm{gCNR}=1-\sum_j\min\{p_c(j),p_b(j)\}
```

```math
\mathrm{RAVE}=\frac{|\hat\omega-\omega|}{\omega}.
```

CNR 单位为 dB，gCNR 和 RAVE 无量纲。本项目在已知转速的数字圆盘上计算这三项指标，具体掩膜和单位见下节。

### 数字体模的已知运动

[phantom.py](phantom.py) 将复高斯散斑经标准差 0.35 mm 的高斯核平滑，按旋转前的坐标逆向取样，再为两帧加入独立噪声。令 $p=(x,z)$ 为相对于盘心的位置，深度向下，$\Delta t=1/1500$ 秒，正转在屏幕上为顺时针。刚体真值为

```math
R(\psi)=\begin{pmatrix}\cos\psi&-\sin\psi\\\sin\psi&\cos\psi\end{pmatrix},
\qquad m(p)=R(\omega\Delta t)p-p .
```

以 $d_i=(d_{x,i},d_{z,i})$ 表示追踪所得位移。排除距盘心小于 5 mm、囊肿内部和无效点，在剩余测点 $P$ 上计算

```math
\hat\omega=\frac{1}{|P|\Delta t}\sum_{i\in P}
\mathrm{atan2}\left(x_i d_{z,i}-z_i d_{x,i},
x_i(x_i+d_{x,i})+z_i(z_i+d_{z,i})\right).
```

每个囊肿取中心 3 mm 圆内为前景，距其中心 6–9 mm 的环为背景，以 8 位灰度的 256 个整数级分箱。表中 `rave_pct` 为 RAVE 乘 100，零转速留空。估计速度较小时，固定的亚像素偏差也会形成较大的相对误差。

### 实测增强的孔径和角度相干权重

以下为项目扩展。[enhance.py](enhance.py) 直接在半径 10–131.6 mm、间隔 0.1 mm、角度 ±37.5° 的 320 条线上从 RF 求和，获得 1217×320 的复数图。原 CNN 分支使用 308×160 网格。密集采样减少对显示插值的依赖，采样间距不能解释为点分辨率。每次计算 96 行，上下保留高斯滤波所需的重叠行，按物理间距换算平滑标准差。

令 $q_{km}$ 为单通道插值并恢复传播相位后的信号。将阵元坐标除以最大绝对值，在 [beamform.py](beamform.py) 中改变接收权重，保持其均值为 1。

```math
u_m=\frac{x_m}{\max_j |x_j|},\qquad
g_m=1-\eta\cos(\pi u_m),\qquad
w_m=\frac{g_m}{64^{-1}\sum_j g_j},\qquad
Q_k=\frac{1}{64}\sum_m w_m q_{km}.
```

$\eta=0$ 为等权，`--edge` 使用 $\eta=0.5$。这会增加外侧阵元对横向聚焦的贡献，也会改变旁瓣结构。对每套接收权重分别估计 $Q_{\mathrm{mc}}$。令 $P_Q$ 为 31 个角度的平均功率，构造角度相干因子

```math
P_Q=\frac{1}{31}\sum_k|Q_k|^2,\qquad
\mathrm{CF}=\mathrm{clip}\left(\frac{|Q_{\mathrm{mc}}|^2}{P_Q},0,1\right).
```

```math
Q_{\mathrm{cf}}=Q_{\mathrm{mc}}\sqrt{\mathrm{CF}},\qquad
Q_{\mathrm{soft}}=\frac{Q_{\mathrm{mc}}+Q_{\mathrm{cf}}}{2}.
```

零功率处 CF 取零。Soft 相对同一接收孔径未加权的非零幅度最多衰减 $20\log_{10}2\approx6.02$ dB。这个界限不适用于跨孔径比较。显示时由 $r=\sqrt{x^2+z^2}$、$\theta=\mathrm{atan2}(x,z)$ 找到极坐标取样位置。

### 纹理自相关宽度和回声变化

[resolution_metrics.py](resolution_metrics.py) 对线性包络 $A=|Q|$ 先在完整扇区减去高斯背景（径向标准差 3 mm，角向标准差 $3/r$ 弧度）。再分别裁取 ±25° 内的半径区间 [45,65)、[65,90)、[90,115) mm。令 $H=A-G(A)$，在每个区域内令 $h=H-\overline H$。以 $\ell$ 表示毫米位移，$\Omega_\ell$ 为平移后重合的样本对集合。

```math
\rho(\ell)=\frac{\sum_{(i,j)\in\Omega_\ell} h_i h_j}
{\sqrt{\sum_{(i,j)\in\Omega_\ell}h_i^2\sum_{(i,j)\in\Omega_\ell}h_j^2}},\qquad
W=2\inf\{\ell>0:\rho(\ell)\le0.5\}.
```

径向步距为 $\Delta r$，横向按每行的弧长步距 $r\Delta\theta$ 换算。补零 FFT 得线性自相关，横向将各行点积和重叠能量分别插值到相同物理位移再汇总，首次跨越 0.5 时线性插值。三个深度层、各帧、各记录逐级等权。相对缩小率用组平均宽度计算。

```math
D=100\left(1-\frac{\overline W_{\mathrm{variant}}}{\overline W_{\mathrm{base}}}\right)\%,\qquad
G_S=\mathrm{median}_{p\in S}
\left[20\log_{10}\frac{A_{\mathrm{variant}}(p)}{A_{\mathrm{base}}(p)}\right].
```

$S$ 为基线非零包络最低或最高四分位的像素。各层各帧先取中位数，再逐级等权平均。[compare_receive.py](compare_receive.py) 固定等权 MoCo31 为基线，对齐两种接收孔径的坐标和原始槽号，所有方法都追踪成功才纳入该帧对的位移比较。

### 单点响应和双点分离

[psf_benchmark.py](psf_benchmark.py) 使用与实测相同的阵元几何和发射方向，设 $t_0$ 为目标按 DAS 路径到达接收阵元的时刻。用标称 1.82–3.78 MHz 频带构造高斯调制脉冲，$B_f=1.96$ MHz 为 −6 dB 全带宽。

```math
a(t)=\cos(2\pi f_c(t-t_0))\exp\left[-\frac{(t-t_0)^2}{2\sigma_t^2}\right],
\qquad \sigma_t=\frac{\sqrt{-2\ln(10^{-6/20})}}{\pi B_f}.
```

单点包络 $A$ 除以剖面峰值得 $a_n$。以峰两侧最近的幅度 $10^{-6/20}$ 交叉点之差为主瓣全宽，交叉点用线性插值。主峰两侧最近的局部极小值之外，取最高局部峰相对主峰的分贝值。数值极值要求突出度至少为峰值的 0.0001。没有可辨旁瓣时留空。令 $\mathcal S$ 表示候选旁瓣峰位置。

```math
W_{-6}=x_R-x_L,\qquad
\mathrm{PSL}=20\log_{10}\left(\max_{x\in\mathcal S}a_n(x)\right).
```

双点实验在波束形成前直接相加两路 RF。以同深度、间距 $d$ 的两个目标为中心，在各自左右 $d/4$ 的窗口内取峰值 $P_-,P_+$。令 $A_d(0)$ 为中点包络，测试间距依次为 1.0、1.2、…、10.0 mm。

```math
V(d)=20\log_{10}\frac{A_d(0)}{\min(P_-,P_+)},\qquad
d_{\mathrm{first}}=\min\{d:V(d)\le-6\ \mathrm{dB}\}.
```

报告的是首次通过判据的离散测试间距。非线性加权的响应随场景而变，孤立点主瓣变窄不保证相邻回声始终可分。

## 来源、使用范围与隐私

- **原文与模型**　Lu 等，[IEEE TUFFC 论文](https://doi.org/10.1109/TUFFC.2023.3326377)。[作者发布仓库的固定版本](https://github.com/Jingfeng-LU/Deep-Ultrafast-Echocardiography/tree/57e5ef4ba302fcf144c024d9c693f4817d6d1c08)采用 [MIT 许可](https://github.com/Jingfeng-LU/Deep-Ultrafast-Echocardiography/blob/57e5ef4ba302fcf144c024d9c693f4817d6d1c08/LICENSE)。作者资产由下载脚本另取并校验，本文未转载论文图版。
- **CAMUS**　S. Leclerc, E. Smistad, J. Pedrosa, A. Østvik et al., [Deep Learning for Segmentation Using an Open Large-Scale Dataset in 2D Echocardiography](https://doi.org/10.1109/TMI.2019.2900516), IEEE Transactions on Medical Imaging 38(9), 2198–2210 (2019)。[数据使用条款](https://huggingface.co/datasets/miyuki17/CAMUS_public/blob/488258e999a75b6a8dc4bc7b24f3d271a6fd758b/LICENSE_TERMS.md)限非商业科学研究。本项目从灰度和分割生成局部散射体、仿真图和统计图，相关 CAMUS 衍生图表按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 共享。
- **物理仿真**　[PyMUST 0.1.9](https://pypi.org/project/pymust/0.1.9/) 提供 SIMUS、RF 解调和 DAS，软件许可随原始 wheel 获取。
- **实测发布范围**　仅提供去除源记录名的分析图、短片和指标，不提供原始 MAT、完整序列、设备采集脚本、论文 PDF、CAMUS 原始文件、下载缓存和训练权重。本机运行产生的报告可能含源文件名和实测图像，分享前需逐项核查。本项目供离线科研分析，不用于临床诊断。
