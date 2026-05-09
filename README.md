# 基于图谱融合的古代书画颜料识别方法研究

## 项目概述

本项目实现了论文《基于图谱融合的古代书画颜料识别方法研究》中的全部算法和系统，包括：

1. **数据预处理模块**：PCA 降维、S-G 滤波、反射率矫正
2. **深度学习模型**：融合空间 - 光谱注意力机制的 ViT 模型
3. **光谱匹配算法**：SAD、SID 以及融合匹配算法 CSI
4. **PyQt5 分析系统**：完整的图形化界面系统

## 系统架构

```
ancient-pigment-recognition/
├── data_preprocessing.py    # 数据预处理模块
├── models/
│   ├── vit_model.py        # ViT 模型实现
│   └── attention.py        # 空间 - 光谱注意力机制
├── spectral_matching.py    # 光谱匹配算法
├── gui_system.py           # PyQt5 界面系统
├── requirements.txt        # 依赖包
└── README.md              # 项目说明
```

## 依赖环境

```
python==3.9
numpy==1.21.0
pandas==1.3.0
tensorflow==2.8.0
scikit-learn==1.0.2
pyqt5==5.15.6
matplotlib==3.4.3
```

## 使用说明

### 数据预处理

```python
from data_preprocessing import preprocess_data

# 加载高光谱数据
data = np.load('hyperspectral_data.npy')

# 预处理（PCA + S-G 滤波）
processed_data = preprocess_data(data)
```

### 模型训练

```python
from models.vit_model import VitModel

# 初始化模型
model = VitModel(input_shape=(13, 13, 250), num_classes=7)

# 训练模型
model.train(X_train, y_train, epochs=200)
```

### 光谱匹配

```python
from spectral_matching import spectral_matching

# 光谱匹配
result = spectral_matching(unknown_spectrum, database_spectra, method='CSI', alpha=0.4)
```

### GUI 系统

```python
python gui_system.py
```

## 论文引用

罗希玲。基于图谱融合的古代书画颜料识别方法研究 [D]. 重庆理工大学，2025.

## 联系方式

如有问题，请联系：yqjcg00001@github.com


























































