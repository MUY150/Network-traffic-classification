# 网络流量分类 - 深度学习模型对比

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 项目简介

本项目对比了三种深度学习模型（CNN、Transformer、Logistic Regression）在网络流量分类任务上的性能表现，同时比较了不同 PCA 特征维度（13维、46维、86维全量）的效果。

## 🎯 任务描述

- **任务类型**: 多分类（10类网络流量）
- **数据集**: Dataset-Unicauca-Version2-87Atts.csv (网络流量原始数据)
- **评估指标**: Accuracy、Recall、F1-Score

## 📊 实验结果

### 当前进度

| 实验阶段 | 配置 | 验证准确率 | 测试准确率 | 状态 |
|---------|------|-----------|-----------|------|
| 特征选择 | CNN + PCA_13 | 58.66% | 61.90% | ✅ 完成 |
| 特征选择 | CNN + PCA_46 | 87.42% | 89.95% | ✅ 完成 |
| 特征选择 | CNN + PCA_full | **90.40%** | **91.86%** | ✅ 完成 |
| 模型对比 | Transformer (PCA_46) | 82.49% | 80.61% | ✅ 完成 |
| 模型对比 | LogisticRegression (Pearson) | 84.43% | 92.26%* | ✅ 完成 |

*注：LogisticRegression 使用Pearson特征选择（46维），92.26%为5折交叉验证平均值

### 最佳结果
- **当前最佳**: CNN + PCA_full = **91.86%** 测试准确率

---

## 🔬 完整实验流程

### 第一阶段：数据预处理

#### 步骤1：数据选取（10类应用）
```bash
python datachoose.py
```
- **输入**: `Dataset-Unicauca-Version2-87Atts.csv` (原始87维数据)
- **输出**: `NewDataset2.csv` (筛选后的10类应用数据)
- **说明**: 从原始数据中按频率选取样本量最多的10个应用

#### 步骤2：生成Pearson相关性热力图
```bash
python PearsonHeatMap.py
```
- **输出**: `pearson_heatmap_high_res.png`
- **说明**: 分析特征间的相关性，辅助特征选择

#### 步骤3：生成PCA数据
```bash
python generate_pca_data.py
```
生成三种PCA配置：
| 配置 | 维度 | 保留方差 | 说明 |
|------|------|---------|------|
| PCA_full | 86维 | 100% | 全量特征 |
| PCA_46 | 46维 | ~99% | 保留99%方差 |
| PCA_13 | 13维 | ~80% | 保留80%方差 |

### 第二阶段：特征选择对比（确定最佳PCA维度）

#### 步骤4：训练CNN并对比不同PCA配置
```bash
# 训练所有PCA配置
python tune_cnn.py

# 或单独训练某个配置
python tune_cnn.py PCA_13
python tune_cnn.py PCA_46
python tune_cnn.py PCA_full
```

结果文件：
- `results/cnn_PCA_13_results.json`
- `results/cnn_PCA_46_results.json`
- `results/cnn_PCA_full_results.json`

### 第三阶段：模型对比（固定最佳PCA维度）

#### 步骤5：训练Transformer
```bash
python Transformer.py
```

#### 步骤6：训练Logistic Regression
```bash
python logistic_re .py
```

### 第四阶段：可视化对比

#### 步骤7：生成对比图表
```bash
python visualize_results.py
```

---

## 📁 项目结构

```
.
├── 数据预处理
│   ├── Dataset-Unicauca-Version2-87Atts.csv  # 原始数据集 (87维)
│   ├── datachoose.py                         # 数据选取脚本
│   ├── PearsonHeatMap.py                     # Pearson相关性热力图
│   ├── NewDataset2.csv                        # 选取后的数据 (10类)
│   │
│   └── PCA数据生成
│       ├── generate_pca_data.py              # PCA数据生成 (13/46/86维)
│       └── data/                             # PCA处理后的数据集
│           ├── PCA_13_train/valid/test.csv   # 13维PCA
│           ├── PCA_46_train/valid/test.csv   # 46维PCA
│           └── PCA_full_train/valid/test.csv # 86维PCA
│
├── 模型定义
│   ├── CNN.py                                # CNN模型
│   ├── Transformer.py                        # Transformer模型
│   └── logistic_re .py                       # Logistic Regression模型
│
├── 训练脚本
│   ├── tune_cnn.py                           # CNN训练 (支持多PCA配置)
│   ├── Transformer.py                        # Transformer训练
│   └── logistic_re .py                       # Logistic Regression训练
│
├── 可视化与分析
│   ├── visualize_results.py                  # 结果可视化
│   ├── PearsonHeatMap.py                     # 相关性热力图
│   └── pearson_heatmap_high_res.png          # Pearson热力图
│
├── 实验结果
│   ├── results/
│   │   ├── figures/                         # 可视化图表
│   │   ├── logs/                            # 训练日志
│   │   ├── CNN_best_PCA_*.pth              # CNN模型权重
│   │   ├── Transformer_model.pth           # Transformer权重
│   │   ├── logistic_model.pth               # LR权重
│   │   └── *_results.json                   # 实验结果
│   │
│   └── data/                                # 特征选择数据
│       ├── PCA_featrue_selection.py         # PCA特征选择脚本
│       ├── pearson_feature selection.py     # Pearson特征选择脚本
│       ├── train.csv, valid.csv, test.csv # 标准化后的原始数据
│       └── PCA_*.csv                        # PCA降维数据
│
└── README.md                                # 项目说明
```

---

## 🛠️ 环境配置

### 环境要求
- Python 3.8+
- PyTorch (with CUDA for GPU acceleration)
- scikit-learn
- matplotlib
- numpy
- pandas

### 安装依赖
```bash
pip install -r requirements.txt
```

### 完整实验命令（按顺序执行）
```bash
# 阶段1：数据预处理
python datachoose.py                          # 选取10类应用
python PearsonHeatMap.py                      # 生成Pearson热力图
python generate_pca_data.py                   # 生成PCA数据

# 阶段2：特征选择对比
python tune_cnn.py                            # 训练CNN对比三种PCA配置

# 阶段3：模型对比（使用最佳PCA配置）
python Transformer.py                         # 训练Transformer
python logistic_re .py                        # 训练Logistic Regression

# 阶段4：可视化
python visualize_results.py                   # 生成对比图表
```

---

## 📈 超参数配置

### CNN
| 参数 | 值 |
|------|-----|
| 学习率 | 0.001 |
| 优化器 | AdamW |
| weight_decay | 0.01 |
| 学习率调度 | CosineAnnealing (T_max=60) |
| 最大Epochs | 200 |
| 早停Patience | 20 |
| Batch Size | 64 |
| Dropout | 0.3 |

### Transformer
| 参数 | 值 |
|------|-----|
| d_model | 64 |
| nhead | 4 |
| num_layers | 2 |
| dropout | 0.1 |
| 学习率 | 0.001 |

### Logistic Regression
| 参数 | 值 |
|------|-----|
| 学习率 | 0.15 |
| 最大迭代次数 | 1000 |

---

## 🔍 特征选择方法说明

### PCA（主成分分析）
| 配置 | 维度 | 保留方差 | 适用场景 |
|------|------|---------|---------|
| PCA_13 | 13 | ~80% | 实时/边缘计算 |
| PCA_46 | 46 | ~99% | 平衡性能与效率 |
| PCA_full | 86 | 100% | 追求最高精度 |

### Pearson相关系数
- 通过 `PearsonHeatMap.py` 分析特征间相关性
- 筛选高相关特征对，避免信息冗余
- 热力图：`pearson_heatmap_high_res.png`

---

## 📝 注意事项

1. **数据路径**: 各脚本中的文件路径需根据实际情况修改
2. **GPU加速**: 代码自动检测CUDA，如需指定设备修改 `device`
3. **继续训练**: `tune_cnn.py` 支持断点续训（检测已存在的模型文件）
4. **结果覆盖**: 不同配置的模型和结果保存为独立文件，不会相互覆盖
5. **Pearson热力图**: 需先运行 `PearsonHeatMap.py` 生成相关性分析图

---

## 📌 已完成任务

- [x] 训练 PCA_full 配置 ✅
- [x] 训练 Transformer (PCA_46) ✅
- [x] 训练 Logistic Regression (Pearson) ✅
- [x] 生成完整对比可视化 ✅

---

## 📊 实验图表

### PCA配置对比
![PCA Comparison](results/figures/pca_comparison.png)

### 模型对比
![Model Comparison](results/figures/model_comparison.png)

### 综合对比
![Comprehensive Comparison](results/figures/comprehensive_comparison.png)

### 训练曲线

| CNN + PCA_13 | CNN + PCA_46 | CNN + PCA_full |
|-------------|---------------|----------------|
| ![CNN PCA_13](results/figures/cnn_pca_13_curves.png) | ![CNN PCA_46](results/figures/cnn_pca_46_curves.png) | ![CNN PCA_full](results/figures/cnn_pca_full_curves.png) |

### Pearson相关性热力图
![Pearson Heatmap](pearson_heatmap_high_res.png)

---

## 🙏 致谢

- 原始数据集: [Dataset-Unicauca-Version2-87Atts](Dataset-Unicauca-Version2-87Atts.csv)
- 框架: PyTorch