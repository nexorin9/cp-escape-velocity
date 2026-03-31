# 临床路径逃逸速度预警器

用生存分析方法建模每个科室/病种的临床路径偏离存活曲线，计算动态逃逸速度阈值，超过即触发分级告警（黄/橙/红），输出路径风险热力图和 Kaplan-Meier 存活曲线 HTML 可视化报告。

## 功能列表

- **Kaplan-Meier 存活曲线分析**：按科室/病种节点计算偏离存活曲线，找到中位存活时间
- **Cox 比例风险回归**：分析影响逃逸速度的风险因素（科室、节点类型、偏差类型）
- **动态逃逸速度计算**：计算单位时间内偏离累积速率，与动态阈值比较
- **三级告警机制**：黄/橙/红分级告警，支持按科室/节点聚合
- **HTML 可视化报告**：Kaplan-Meier 存活曲线、告警热力图、风险比森林图
- **CSV 数据导出**：告警事件、逃逸速度、存活曲线数据均可导出

## 安装

```bash
pip install -r requirements.txt
```

或使用 pyproject.toml 安装：

```bash
pip install -e .
```

## 使用方法

### CLI 基本用法

```bash
# ========== 基础分析 ==========
# 分析临床路径偏差数据（生成 HTML + CSV）
cp-escape-velocity --input data/deviation_records.csv --output-dir output/

# 仅生成 HTML 报告
cp-escape-velocity --input data/deviation_records.csv --format html --output-dir output/

# 仅导出 CSV 数据
cp-escape-velocity --input data/deviation_records.csv --format csv --output-dir output/

# ========== 阈值与参数调整 ==========
# 指定告警阈值（逃逸速度阈值覆盖）
cp-escape-velocity --input data/deviation_records.csv --alert-threshold 0.7 --output-dir output/

# 指定危险速率（用于计算动态阈值）
cp-escape-velocity --input data/deviation_records.csv --danger-rate 1.2 --output-dir output/

# 同时指定多个阈值参数
cp-escape-velocity --input data/deviation_records.csv \
  --alert-threshold 0.6 \
  --danger-rate 1.1 \
  --analysis-window 45 \
  --output-dir output/

# ========== 分组策略 ==========
# 按节点+科室分组分析（默认）
cp-escape-velocity --input data/deviation_records.csv --group-by both --output-dir output/

# 仅按节点分组（不区分科室）
cp-escape-velocity --input data/deviation_records.csv --group-by node --output-dir output/

# 仅按科室分组（不区分节点）
cp-escape-velocity --input data/deviation_records.csv --group-by dept --output-dir output/

# 全局分析（不分组，整体计算）
cp-escape-velocity --input data/deviation_records.csv --group-by global --output-dir output/

# ========== 配置文件 ==========
# 使用自定义配置文件
cp-escape-velocity --input data/deviation_records.csv --config config.yaml --output-dir output/

# 配置文件 + CLI 参数覆盖（CLI 参数优先级更高）
cp-escape-velocity --input data/deviation_records.csv \
  --config config.yaml \
  --alert-threshold 0.8 \
  --output-dir output/

# ========== 输出与调试 ==========
# 详细输出模式（显示更多信息）
cp-escape-velocity --input data/deviation_records.csv --verbose --output-dir output/

# 查看帮助信息
cp-escape-velocity --help

# 查看版本信息
cp-escape-velocity --version
```

### Python API 用法

```python
from src.data_loader import DeviationDataLoader
from src.survival_analysis import KaplanMeierAnalyzer
from src.escape_velocity import EscapeVelocityEngine
from src.alert_generator import AlertGenerator
from src.reports.html_report import HTMLReportGenerator

# 加载数据
loader = DeviationDataLoader()
records = loader.load_csv("data/deviation_records.csv")

# 存活曲线分析
km_analyzer = KaplanMeierAnalyzer()
km_result = km_analyzer.fit(records)

# 计算逃逸速度
engine = EscapeVelocityEngine()
velocity_result = engine.compute_velocity(records)

# 生成告警
alert_gen = AlertGenerator()
alerts = alert_gen.generate(velocity_result)

# 生成 HTML 报告
report_gen = HTMLReportGenerator()
report_gen.generate(alerts, velocity_result, km_result, output_dir="output/")
```

## 输入数据格式

### 临床路径偏差记录 CSV

| 字段 | 类型 | 说明 |
|------|------|------|
| patient_id | string | 患者ID |
| path_id | string | 临床路径ID |
| node_id | string | 路径节点ID |
| department | string | 科室名称 |
| doctor_id | string | 医生ID |
| event_time | datetime | 偏差发生时间 |
| deviation_type | string | 偏差类型（如：遗漏、增加、替换、顺序错误）|

### 路径节点元数据 CSV

| 字段 | 类型 | 说明 |
|------|------|------|
| path_id | string | 临床路径ID |
| node_id | string | 节点ID |
| node_name | string | 节点名称 |
| expected_duration | int | 预期持续时间（天） |

## 输出报告说明

### HTML 告警报告

报告包含以下章节：

1. **封面与摘要**：项目名称、数据时间范围、总体告警统计
2. **存活分析**：Kaplan-Meier 存活曲线图，按科室/节点分组展示
3. **逃逸速度告警**：动态阈值计算结果、分级告警清单、高危科室排名
4. **风险因素分析**：Cox 回归风险比森林图，显示显著风险因素

### CSV 导出文件

- `alerts.csv`：告警事件列表（告警ID、时间、科室、节点、速率、级别）
- `velocity.csv`：各节点逃逸速度详情
- `survival.csv`：Kaplan-Meier 存活曲线数据点

## 技术架构

```
cp-escape-velocity/
├── src/
│   ├── __init__.py
│   ├── cli.py              # CLI 入口
│   ├── models.py           # 数据模型
│   ├── config.py           # 配置管理
│   ├── data_loader.py      # 数据加载
│   ├── survival_analysis.py # Kaplan-Meier 分析
│   ├── cox_regression.py   # Cox 回归分析
│   ├── escape_velocity.py   # 逃逸速度计算
│   ├── alert_generator.py   # 告警生成
│   ├── visualizers/        # 可视化模块
│   │   ├── survival_curves.py
│   │   ├── heatmap.py
│   │   └── hazard_ratios.py
│   └── reports/            # 报告生成
│       ├── html_report.py
│       └── csv_exporter.py
├── data/                   # 样本数据目录
├── scripts/                # 工具脚本
│   └── generate_sample_data.py
├── tests/                  # 测试目录
└── output/                 # 输出目录
```

## 核心算法

### Kaplan-Meier 存活曲线

使用 lifelines 库的 KaplanMeierFitter 对每个科室/病种节点计算存活曲线：
- X 轴：时间（天）
- Y 轴：未发生偏离的概率
- 中位存活时间：50% 节点发生偏离的时间点

### Cox 比例风险回归

使用 lifelines 库的 CoxPHFitter 分析风险因素：
- 事件：偏离发生
- 协变量：科室、节点类型、偏差类型
- 输出：风险比（HR）、95% 置信区间、p 值

### 逃逸速度计算

```
velocity = 偏离事件数 / 时间窗口
threshold = 中位存活时间 / 警戒系数
is_escaped = velocity > threshold
```

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8qaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
