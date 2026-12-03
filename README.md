# 湖岸多时相软对齐算子

用于比较同一段湖岸在不同时期采得的样带。采样位置不必等距，观测可缺少部分波段或部分样点。对齐会在允许的物理距离内综合反射、偏振、纹理等连续特征，同时给出路径占用概率与供学习器使用的梯度。包含 NumPy CPU 实现、一个合成湖岸观测生成器和离线核对入口。

## 开始使用

在 Python 3.11 和 `requirements.txt` 所列版本就绪后，从目录根运行：

```sh
python -m lakewarp sample ./example
python -m lakewarp align ./example/pair.json ./example/aligned.npz
python -m lakewarp multi ./example/multi.json ./example/multi.npz
python -m lakewarp inspect ./example/aligned.npz --cell 0 0 --replay
python -m lakewarp evaluate ./example/aligned.npz ./example/reference.json
python -m lakewarp project ./example/aligned.npz ./example/signal.json ./example/projected.json --boundary 0
python -m lakewarp batch ./example/batch.json ./example/batch-out --workers 2
python -m lakewarp train ./example/training.json ./example/fitted.json
python -m lakewarp train ./example/training.json ./example/fitted.json --resume ./example/fitted.json
```

`python -m lakewarp --help` 列出其他入口。各子命令都有帮助。 `audit` 用于区分几何廊道、缺少共同可用波段与路径中断，加入 `--direction` 可核查特征梯度。 `crossing` 接受区间列表，每项含 `label, start_row, stop_row, low, high`，行号为从零起算的半开区间，距离为闭区间。报告为路径至少一次穿过范围的概率。 `sensitivity` 对固定网格和缺测掩码的连续参数做方向差分。

## 互斥偏移假设

船载定位短暂失锁时，可能存在若干互斥的离散距离偏移解释，先验来自该航次的定位记录。`multi` 入口一次接收多个偏移假设（`hypotheses`，每项含 `label, shift, prior`，先验总量固定为一）。每个假设按自己的物理候选（半径与位移）和共同波段门槛形成**独立**廊道与路径族，假设之间不允许切换偏移，因此重叠格点是来自互斥假设的质量加总，而不是一条允许中途换偏移的路径。

每个可达假设额外计算一个零发射参考配分函数 `Z0`：在同一张合法格点图上把发射能量置零，步子代价与合法掩码保持固定。校正后权重为

```
w_k ∝ prior_k · exp((log Z_k − log Z0_k))
```

特征完全无区分力时 `log Z − log Z0` 与廊道几何无关，后验收敛到先验；几何半径更宽或端部缺测带来的更多合法路线不会被当成该位移更常见的证据。没有合法路径的假设仍保留标签、位移与原因（`physical-corridor`、`missing-route` 或 `missing-endpoint`），校正后权重为零，且不向联合占用或梯度贡献任何质量。

算子返回每个假设的校正后权重、各自廊道与配分函数，以及共享原始坐标上的联合占用概率和对两侧特征的梯度。联合梯度是全局自由能

```
E = −T · [ log Σ_k exp(log prior_k + log Z_k − log Z0_k) + log Σ_k exp(log Z0_k) ]
```

对原特征的导数，权重随特征变化的项由包络定理相消，可通过有限差分核对。联合占用经 `Transport.from_multi_alignment` 接入同一套投影与转置算子：投影收到的仍是同一段后期信号，同一格点在加总后的共同质量上参与可用质量检验，而不是把每个假设的行分别归一再平均。

假设逐条流式处理，每条独立选择 full、checkpoint 或 rolling 工作方式；预算不足以同时放下全部表时，检查点重算给出同一全局后验与梯度，不会为通过预算删除任何较低权重的有效假设。唯一额外常驻的是并集坐标上的联合输出表，该表本身超出预算时在任何计算开始前抛出 `WorkspaceLimit`。多假设制品（schema 2）固定原始观测、标定、规程、全部假设、联合数组与各假设数组，`inspect --replay` 用同一组观测及假设重算并按指纹复核。

## 数据与数值口径

一份样带含 `station`、唯一波段名称数组 `channels`、按米递增的 `metres`，以及行对样点、列对波段的 `features`。缺测写 `null`，也可提供同形布尔数组 `valid`。连续量为有限数。适用波段的中心、尺度和非负权重可通过 `lakewarp.calibration.fit` 由另一批样带估计。比较同一对观测使用同一份标定。零权波段和未达到最小共同权重的格点均不提供特征证据。

允许匹配的右侧范围由前一期位置、输入平移量与半径决定。每个允许格的发射代价包含共同有效波段上按权重归一的伪 Huber 残差，以及缺测与位置代价。路径从左上角到右下角，前进允许同行、同列或对角，前两种步子各有代价。没有完整可行路径时返回 `unreachable` 和原因，无概率或梯度，命令行返回 2。正常结果给出整个路径族的自由能，定义为 `-temperature * log(sum(exp(-path_cost / temperature)))`，可小于零。开启 `viterbi` 可另外取得最小代价路径。同一个样点可参与多个配对，因此路径占用概率的行和可以大于一。投影及人工定位评价按各行总量归一，投影还会单独检查目标值的有效质量，支持不足的行列为空。

`gradient` 返回自由能对两侧原特征坐标的梯度。掩码和允许候选集合在求导时固定。标定尺度参与链式求导，失效波段的梯度为零。 `Transport.adjoint` 的作用域为固定路径概率时由投影输出回传给后期信号，它不回传路径概率随特征变化的导数。模板拟合对可达样本的自由能按样本权重与长度合并，在固定坐标和原缺测掩码下优化特征值。

## 内存及制品

默认优先用完整前向表，预算不足时保存若干压缩行并按块从后向前重算。只求能量可用滚动行。预算估算覆盖主要 NumPy 工作数组、检查点与结果，输入已持有内存、Python 运行时和制品写入不计入预算。批处理还为前序波次返回的结果预留空间。所有批制品写好后才更新 `batch-result.json`，旧结果文件可继续通过原清单核查。

对齐制品固定原观测、标定、参数、压缩坐标和输出数组，清单指纹用于完整性检查。 `inspect --replay` 重新运行核对内容。由于不同机器的浮点向量计算可能有细小差异，数值数组按固定容差复核，整数坐标与路径精确比较。内容指纹验证不替代可信来源认证。续拟合记录同一训练合同及各轮步长、损失与模板指纹，输入或规程不同须另开拟合。

```sh
python -m unittest discover -s tests -v
python -m compileall -q lakewarp
python -m lakewarp.acceptance
```
