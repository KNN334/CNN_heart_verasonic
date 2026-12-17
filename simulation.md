# CAMUS 四腔心仿真与留出测试

本项目以论文 II-B、III-A1 和 III-B 节为依据，从公开 B 模式模板生成复数 I/Q 配对数据。实测数据使用作者发布的模型，以下训练结果单独保存。

## 数据来源与范围

原始数据文献为 S. Leclerc, E. Smistad, J. Pedrosa, A. Østvik et al., [Deep Learning for Segmentation Using an Open Large-Scale Dataset in 2D Echocardiography](https://doi.org/10.1109/TMI.2019.2900516), IEEE Transactions on Medical Imaging 38(9), 2198–2210 (2019)。下载自 [CAMUS_public 镜像的固定版本](https://huggingface.co/datasets/miyuki17/CAMUS_public/tree/488258e999a75b6a8dc4bc7b24f3d271a6fd758b)，[条款](https://huggingface.co/datasets/miyuki17/CAMUS_public/blob/488258e999a75b6a8dc4bc7b24f3d271a6fd758b/LICENSE_TERMS.md)为 CC BY-NC-SA 4.0，仅供非商业科学研究，使用时需引用原文。

论文没有给出 94 例的入选名单和原始划分。本次取公开编号 0001–0094 的 4CH 半周期文件。每例有图像、分割和配置文件各一个。下载清单 `datasets/camus/manifest_94.csv` 保存来源和本地 SHA-256。完整性核对 `datasets/camus/audit.json` 确认 282 份文件与下载时一致，未核对发布方签名。逐例清单 `datasets/camus/cases.csv` 列出时序、帧率、像素间距和标签数量。所有帧均有三类非空前景标签，无法确认各帧标注的生成方式和准确度。

| 组别 | 病例编号 | 病例数 | 下载的模板帧 | 本次局部仿真帧 |
|---|---|---:|---:|---:|
| 训练 | 0001–0056 | 56 | 1,121 | 112 |
| 验证 | 0057–0075 | 19 | 413 | 38 |
| 测试 | 0076–0094 | 19 | 398 | 38 |

原始文件中 80 例从舒张末期到收缩末期，14 例方向相反。保留原顺序。每例用前两帧、每帧一个 32×32 极坐标心肌图块做仿真和训练，共 188 个配对样本。选择局部范围是为了控制逐阵元声场仿真的计算量。论文使用 4,324 帧，当前 1,932 个公开模板不足以还原作者训练集。小图块缺少远场、全扇区背景和完整心动周期，不能与原文表 II 直接比较。

## 本次训练与测试结果

首轮设了 200 轮上限，验证误差仍在下降。首轮记录和测试结果保存在本机。随后按原种子重新从头运行，将上限放宽至 2,500 轮，前 200 轮训练和验证误差均与首轮逐项一致。第 604 轮验证误差最低，20 轮未改善后于第 624 轮停止。权重 `results/camus94_earlystop/best.pt` 只按验证误差选择。首轮已查看同一测试集的结果，以下为探索性复刻，独立外部验证仍有待开展。

![前三例测试图块](docs/archive/figures/simulation_images.png)

![病例配对的图像与位移指标](docs/archive/figures/simulation_scores.png)

| 相对冻结参考图或仿真轨迹 | 常规三角度复合 | 局部 CNN | CNN 减常规的病例配对均值差与 95% 区间 |
|---|---:|---:|---:|
| PSNR，dB | 24.63 | 25.21 | +0.583 [0.063, 1.101] |
| SSIM | 0.803 | 0.830 | +0.026 [0.006, 0.048] |
| 复数 IQ 均方误差 | 1,154,171 | 1,207,071 | +52,900 [−123,727, 331,581] |
| 心肌位移 MEPE，mm | 0.1039 | 0.0997 | −0.0043 [−0.0182, 0.0061] |

19 对相邻帧共得到 796 个共同有效向量。冻结 31 角图本身的追踪 MEPE 为 0.0853 mm。局部 CNN 的 B 模式图像指标平均改善，复数误差均值略高。位移误差在 7/19 例下降，不能认定存在稳定的追踪优势。置信区间以病例为单位，对同一病例的两帧先取平均，再按病例配对有放回重采样 20,000 次，随机种子 42，取第 2.5 和 97.5 百分位。区间未作多重比较调整。

[训练记录](docs/archive/data/training.json) · [逐帧图像指标](docs/archive/data/test_frames.csv) · [逐例位移指标](docs/archive/data/test_motion.csv) · [汇总与核对](docs/archive/data/evaluation.json)

## 物理模型与复刻选择

1. 按图像头的毫米像素间距读取模板，扇区顶点取图像上边中点。首帧内取径向距离大于 19 mm、角度在 ±28° 内的心肌像素，用距其径向第 8 百分位最近的像素为中心。图块采样间隔约 0.396 mm 和 0.472°。在图块外再扩展 2 mm 和 4 个角度采样间隔生成散射体。未纳入这片区域之外组织产生的回波。
2. 采用 1540 m/s 声速、3 MHz 中心频率，以每平方波长 10 个散射体对面积均匀布点。随机种子为 42 加病例编号。灰度双线性插值，反射系数取 `(I/255)^(1/gamma) × N(0,1)`，文中没有指定的 gamma 取 0.5。首帧标签 2 内的反射系数跨帧保持不变。心肌以外的散射体位置固定，按当前帧灰度更新幅度。
3. 以每帧左室腔中心为原点，取 360 条射线与心肌壁的内外缘交点。对缺口做周期插值和高斯平滑，按相同角度和壁内相对深度映射每个心肌散射体。时间方向在相邻轮廓间线性插值。这里的轨迹真值只指仿真中实际施加的位移，不能当作临床心肌运动标注。
4. 采用 [PyMUST 0.1.9](https://pypi.org/project/pymust/0.1.9/) 中的二维 SIMUS、RF 解调和复数 DAS，使用 64 阵元、0.3 mm 阵距、0.05 mm 间隙、2–4 MHz 带宽和 12 MHz 采样率。发散波开角设为 90°，接收使用全孔径。运行 `fetch_assets.py --only simulator` 将带许可的 wheel 下载至 `vendor/`，加载前检查 SHA-256。分块求和时在同一远距离加入零反射点以统一频率网格。
5. 参考图由冻结散射体的 31 次发射相干平均，角度均匀覆盖 ±20°。三角输入取 −20°、0°、+20°，以中间一次为参考时刻。相邻发射间隔 1/3850 秒，模板帧间隔按各例配置的 32.6–67.5 帧/秒计算。首帧的前一次发射按最初两帧运动线性外推。中间发射与参考中的零度发射共用同一计算，因此每个样本实际计算 33 次声场。
6. 每帧 NPZ 保存 x、y、径向和角度坐标、心肌反射系数、参考时刻心肌位置、前后一次发射的相对位移、到下一模板帧的位移。位置和位移按横向 x、深度 z 排列，单位 mm。每例 settings.json 保存仿真配置。脚本复核了跨帧位置和反射系数的一致性。

## 评估口径

图像比较采用测试帧各自峰值归一化的 60 dB、8 位图及 7×7 SSIM。位移追踪用线性包络，在局部坐标系插值至 0.10 mm 方格后按 33→17 像素窗口做两级互相关，再把向量转回探头坐标。插值不会增加原始图像的物理分辨率。在训练集的冻结图上，0.18 mm 网格仅 5/56 例有粗层有效峰，改为 0.10 mm 后 56 例均有。此选择为使两级窗口能落在局部图块内，未按测试集误差选参。

测点周围最近的 12 个心肌散射体均在 0.55 mm 内时，用它们的平均帧间位移作真值。只保留常规复合、局部 CNN 和冻结参考共同接受的测点。先求每帧对的端点误差均值，再对有有效点的帧对等权平均。低相关或位移较大的测点容易被排除，需结合各例有效点数解释。无有效点的记录留空。

## 复跑

先按 [README](https://github.com/KNN334/CNN_heart_verasonic/blob/041a2e38f290cd8e1be0b45ebdebfcc252752b7d/README.md#复跑指南) 建好两个环境。下载使用 PowerShell 7。仿真使用 Python 3.12，训练使用 Python 3.9 与 PyTorch。已核对过完整模板时可跳过 `fetch_camus.ps1`。模拟器会复用同参数的已有结果，改变参数或保留独立实验时请另选输出目录。

```powershell
$sim = '.\.venv-sim\Scripts\python.exe'
& $sim -B fetch_assets.py --only simulator
.\fetch_camus.ps1 -Count 94 -Parallel 8
& $sim -B audit_camus.py
& $sim -B -m unittest -v test_camus_io test_simulate
& $sim -B simulate.py --total 94 --frames 2 --workers 6 --out .\camus94_iq
$python = '.\.venv\Scripts\python.exe'
& $python -B train.py .\camus94_iq --architecture paper --epochs 2500 --cache --microbatch 16 --out .\results\camus94_earlystop
& $python -B evaluate_simulation.py .\camus94_iq .\results\camus94_earlystop
& $sim -B figures.py --camus
```

仿真环境用 NumPy 1.26.4、SciPy 1.13.1、threadpoolctl 2.2.0 和 PyMUST 所需的 Matplotlib 等依赖。训练采用 Xavier 初始化与 Adam，详见 [training.md](training.md)。另在本机执行过 5 例程序核验，未发布预试验文件。该试验的 5 例均归入 94 例实验的训练集。

可选的 `--frames 0` 会处理所有下载帧，`--mode sector` 会按 480×160 固定网格计算更大扇区，深度超出模板的区域没有对应散射体。选择这两个选项会显著增加计算与存储需求，本次未运行全扇区训练。完整时序的评估需同时设置 `--frames-per-case 0`。该局部模型不能替代实测推理所用的作者权重。
