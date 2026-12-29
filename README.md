# 知识追踪：预测学生下一题答对概率

基于 DBE-KT22（澳大利亚国立大学数据库课程作答记录）的期末项目。

给定一名学生的答题历史，以及目标题的题目 ID 与知识点 ID，输出该生答对目标题的概率。

## 环境

- Python 3.14（3.10 以上应可运行）
- 依赖版本见 `requirements.txt`：pandas 3.1.2 / openpyxl 3.1.5 / scikit-learn 1.9.1 / pytest 9.2.0
- `models/kt.pkl` 由上述版本训练而成。若运行环境版本差异导致加载失败，执行 `make train` 重新训练即可

## 数据

数据路径按以下顺序解析：

1. 环境变量 `KT_DATA` 指向的文件
2. 仓库内 `data/KT_学生用_训练与验证.xlsx`

```bash
# 数据不在默认位置时
export KT_DATA=/path/to/KT_学生用_训练与验证.xlsx
```

```powershell
$env:KT_DATA = "D:\path\to\KT_学生用_训练与验证.xlsx"
```

工作簿需包含 sheet：`训练集`、`验证集`。教师测试集不随仓库提交。

## 复现命令

```bash
make setup   # 安装依赖
make train   # 训练并保存模型到 models/kt.pkl
make eval    # 在验证集上评测，生成 reports/metrics.json
make test    # 运行测试
```

Windows 下若无 `make`，等价命令：

```powershell
python -m pip install -r requirements.txt
python -m src.train
python -m src.evaluate
python -m pytest -q
```

## 交付说明

1. 解压仓库，把 `KT_学生用_训练与验证.xlsx` 放入 `data/`，或设置 `KT_DATA` 指向该文件
2. 执行 `make setup && make eval`，正常在 3 分钟内生成 `reports/metrics.json`
3. 评测推理：`from predict import predict`，按下方“接口”一节调用

预期结果（验证集，23,670 条样本）：

| 指标 | 基线 | 模型 |
| --- | ---: | ---: |
| AUC | 0.7843 | 0.8106 |
| ACC | 0.7955 | 0.8035 |

数值允许 ±0.5% 波动。

## 常见问题

| 现象 | 处理 |
| --- | --- |
| `make: command not found` | Windows 执行 `winget install ezwinports.make`，或改用上面的等价命令 |
| `python: command not found`（仅装有 python3） | `make eval PY=python3` |
| `ModuleNotFoundError` | 确认已执行 `make setup`，且使用本项目的虚拟环境 |
| 加载 `models/kt.pkl` 提示版本不兼容 | 执行 `make train` 用本机环境重新训练 |
| 提示“找不到数据文件” | 按“数据”一节放置文件，或设置 `KT_DATA` |

## 接口

```python
from predict import predict

history = [
    {"item_id": 12, "kc_ids": [3, 5], "correct": 1},
    {"item_id": 13, "kc_ids": [3], "correct": 0},
]
target = {"item_id": 18, "kc_ids": [6]}

p = predict(history, target)   # 0 ~ 1
```

- `history`：按 `step` 升序的历史作答，每条含 `item_id`、`kc_ids`、`correct`
- `target`：目标题的 `item_id` 与 `kc_ids`，不含 `correct`
- 推理过程不联网、不读取测试文件、不使用目标题的真实标签

## 验证集结果

评测口径：课程验证集 165 名学生，每名学生从第 2 条记录起逐条预测，共 23,670 条样本；基线与模型使用同一批样本、同一份真实标签和同一判定阈值 0.5。

| 方法 | AUC | ACC |
| --- | ---: | ---: |
| 全猜“答对”（参考） | 0.5000 | 0.7731 |
| 基线：题目历史正确率 | 0.7843 | 0.7955 |
| 本文模型（8 特征 + 提升树） | **0.8106** | **0.8035** |
| 相对基线 | **+0.0263** | **+0.0080** |

- **基线定义**：对目标题取该题在训练集中的历史正确率；训练集未出现过的题回退到训练集整体正确率 0.7594。基线不使用任何学生历史。
- 验证集整体正确率为 0.7731，所以全部判“答对”也能得到 ACC 0.7731（AUC 0.5000）。因此 ACC 只作辅助指标，主要比较 AUC。
- 相对基线，模型 AUC 提升 0.0263（相对提升约 3.35%），ACC 提升 0.0080。

### 基线对照与消融

只用“题目历史正确率”一个特征训练提升树得到 AUC 0.7844，与手写基线 0.7843 基本一致，说明基线等价于模型只保留这一个特征时的特例。逐步增加特征的完整对照见 `reports/ablation.md`。

## 方法

### 1. 数据与样本构造

- 沿用课程划分：训练集 772 人 / 112,679 条，验证集 165 人 / 23,835 条，测试集 166 人 / 24,603 条（教师持有）。同一学生不跨集合，未重新切分。
- 每个学生的记录按 `step` 升序排列；从第 2 条记录开始，以其之前全部记录为历史、当前记录为目标构造样本。训练样本 111,907 条（112,679 − 772），验证样本 23,670 条（23,835 − 165）。
- 特征只使用历史记录和训练集统计量；构造特征时不使用目标题的 `correct`。

### 2. 特征（8 个）

| 编号 | 特征 | 定义 |
| ---: | --- | --- |
| 0 | 学生正确率 | 历史中答对数 / 历史条数 |
| 1 | 做题数 | 历史记录条数 |
| 2 | 题目历史正确率 | 目标题在训练集中的正确率；未见过的题用训练集整体正确率 |
| 3 | 知识点平均正确率 | 目标题所有知识点在训练集中的正确率平均值 |
| 4 | 同题次数 | 历史中与目标题 `item_id` 相同的记录数 |
| 5 | 自身知识点正确率 | 历史中与目标题有知识点交集的记录中，答对的比例；无交集时用特征 3 |
| 6 | 自身知识点次数 | 上述有知识点交集的记录数 |
| 7 | 最近 3 题正确率 | 历史最后 3 条记录的正确率 |

### 3. 多知识点处理

- 统计知识点正确率时，把 `kc_ids` 按 `|` 拆开，每条记录拆成多行分别计入对应知识点。
- 历史题与目标题只要有任意一个知识点交集，就算考察同一个知识点（用于特征 5、6）。
- 目标题有多个知识点时，取各知识点正确率的平均值（特征 3）。

### 4. 模型与训练

- 先标准化：`StandardScaler` 只在训练集上 fit，验证集只 transform。
- 分类器：`HistGradientBoostingClassifier`（sklearn 梯度提升树，默认参数，`random_state=0`）。
- 判定阈值 0.5；预测时加载 `models/kt.pkl`（含模型、标准化器和训练集统计量）。

### 5. 未见过题目/知识点的回退

- 题目未出现：用训练集整体正确率 0.7594；
- 知识点未出现：同样回退到训练集整体正确率；
- 空历史：直接返回训练集整体正确率。

### 6. 评测指标

- **AUC**：ROC 曲线下面积，主要指标；
- **ACC**：概率 ≥ 0.5 判为答对后的准确率，辅助指标。

## 目录结构

```
├── predict.py              # 统一预测接口
├── requirements.txt
├── Makefile
├── src/
│   ├── data.py             # 读取、序列构造
│   ├── features.py         # 统计量与特征
│   ├── train.py            # 训练并保存模型
│   └── evaluate.py         # 评测并生成 metrics.json
├── baseline/
│   └── item_mean.py        # 基线：题目历史正确率
├── models/
│   └── kt.pkl              # 训练产物（模型 + 标准化器 + 统计量）
├── tests/
│   └── test_basic.py
├── reports/
│   ├── metrics.json
│   ├── ablation.md
│   └── final_report.pdf
└── data/                   # 数据，不提交 Git
```

## 实验记录

详见 `reports/ablation.md`。
