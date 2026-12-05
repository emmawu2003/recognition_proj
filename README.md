# When Are Five Components Enough?

**Confidence-gated smartphone activity recognition for unseen participants**  
Di Wu · Biostat 625 final project

## 研究问题

在参与者分组验证中，如果允许 macro-F1 最多比始终运行的 50-PC 专家低 0.5 个百分点，有多少传感器窗口可以用 5 个主成分直接分类？用验证数据选出的规则在 9 名未见参与者上表现如何？

0.5 个百分点是事先给定的工程容忍度，在 0–1 F1 尺度上等于 0.005。最终报告写出实际测试差值和区间。这个约束用于选模型，测试表现由独立数据检验。

## 运行

需要 R 4.3 或更新版本。在 R 或 RStudio 控制台安装依赖：

```r
install.packages("glmnet")
```

在项目目录打开终端：

```bash
Rscript run.R --download
```

也可以使用已经下载的官方 ZIP 或解压后的数据目录：

```bash
Rscript run.R --data "path/to/UCI HAR Dataset" --out results
```

如需在 macOS/Linux 给基准计时固定常见数学库的线程设置，可以从同一个终端启动：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 Rscript run.R --download
```

数据来自 [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)。程序核对官方划分：21 人的 7,352 个训练窗口和另外 9 人的 2,947 个测试窗口。每个窗口提供 561 个预计算特征。

## 每一部分为什么这样写

| 文件 | 做什么 | 为什么 |
| --- | --- | --- |
| `data.R` | 从 ZIP 或目录中读取特征、类别、participant ID，检查官方划分和 ID 交集。 | 同一参与者的窗口相关，直接随机切分窗口会降低对新用户泛化的验证可信度。 |
| `models.R` | 让每个人只属于一个验证折，并平衡各折的窗口数。每一折独立拟合均值、标准差、`prcomp()` 和三种模型。 | PCA 的方向也来自数据。把 PCA 放在每折训练内部，验证参与者的特征才不会参与估计。 |
| `models.R` | 用 `glmnet(alpha = 0)` 拟合岭逻辑回归。三个模型各自选 `lambda`，六个二分类专家共用一个 `lambda`。按训练集的折外预测选择惩罚强度。 | 岭惩罚限制系数大小。三种模型可分别调参，共享专家的惩罚强度能保持搜索规模可控。 |
| `evaluate.R` | 比较最大类别概率和前两名概率差。从折外置信度的分位数搜索阈值，并包含全退出和全转交。满足 F1 目标的候选里选提前退出率最高的。 | 最大概率衡量模型对第一名的置信度，前两名的差衡量第一名领先多少。两种规则在同一预算下比较。 |
| `run.R` | 在全部训练参与者上重拟合模型，用冻结的规则和阈值生成测试预测、诊断和计时。 | 测试参与者独立回答已选定的系统是否能泛化。 |

### 专家与分阶段计算

5-PC 筛选器和 50-PC 专家使用同一套 PCA 载荷。每个窗口先做 5 个投影。只有置信度低于阈值的窗口才计算另外 45 个投影，并由六个 one-vs-rest 岭逻辑回归模型共同打分。每个专家使用所有训练窗口，二分类目标是“是否属于该活动”。最终选得分最高的活动。

提前退出率为 (e) 时，每个窗口平均计算 (5+45(1-e)) 个主成分分数和 (6(1-e)) 次专家打分。代码在训练时提取最终回归系数，计时使用矩阵运算完成预测。这样量到的是已拟合模型的推理路径。计时覆盖标准化、PCA、路由和预测，从现成的 561 个特征开始。批大小 1 采用相同的 384 个均匀抽取的测试窗口，批大小 256 采用完整测试集。

### 对照和误差分析

| 对照 | 它回答的问题 |
| --- | --- |
| 5-PC 多项逻辑回归 | 加入专家以后，哪些类别的识别改善了？ |
| 50-PC 多项逻辑回归 | 一个更简单的高维分类器是否已足够？ |
| 始终运行 50-PC 的六个专家 | 跳过专家后，实际损失多少 macro-F1，省多少计算？ |
| 同等转交数的随机路由 | 置信度挑出的窗口是否比随机挑的窗口更值得交给专家？ |

随机路由重复 100 次，每次转交的窗口数量与置信度路由一致。逐类别统计转交率、召回率和专家纠正或引入的错误。使用参与者为单位的配对 bootstrap 估计测试集上 cascade 与始终运行专家之间的 macro-F1 差值区间。测试集只有 9 名参与者，区间用于展示不确定性，结论限定在该基准上。

## 结果文件

| 文件 | 用途 |
| --- | --- |
| `cv_routing.png`、`cv_routing.csv` | 检查提前退出率与 macro-F1 的关系和最终选择。 |
| `cv_participants.csv`、`cv_regularization.csv` | 核对参与者分组和岭惩罚的选择。 |
| `test_metrics.csv` | 查看 macro-F1、accuracy、提前退出率、平均 PC 数和平均专家调用数。 |
| `test_per_activity.csv`、`confusion_*.csv` | 检查逐活动召回以及被修复或新引入的错误。 |
| `test_predictions.csv`、`test_random_routing.csv` | 查看逐窗口预测、路由分数和同预算的随机结果。 |
| `test_timing.csv`、`summary.txt` | 查看批大小为 1 和 256 时的计时、选中的规则、bootstrap 区间以及 R 环境。 |

主实验固定 5/50 PC。若要研究专家维度，把 10/50/100 PC 作为预先定好的消融实验，在训练集参与者分组验证中对比。若 cascade 省了专家调用但没有更快，可以写调用量减少并如实报告时间。若 50-PC 多项模型更快且更准，可以把它作为部署结论。

## Résumé

运行前可以写：

> Implemented an R pipeline for confidence-gated smartphone activity recognition using PCA and ridge logistic regression, with participant-grouped validation and a held-out evaluation protocol for nine unseen users.

拿到测试结果后再填写：

> Built a confidence-gated activity recognition pipeline in R that skipped specialist inference on **X%** of sensor windows and achieved **Y macro-F1** on nine held-out participants, **Z percentage points** versus always-on specialists.
