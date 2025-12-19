## 项目整体结构

```
学号_姓名_Assignment/
├── Code/
│   ├── main.py                 # 主程序文件
│   ├── data_loader.py         # 数据加载和预处理
│   ├── linear_classifier.py   # 线性分类器实现
│   ├── fully_connected.py     # 全连接网络实现
│   ├── cnn_model.py           # 卷积神经网络实现
│   ├── train_evaluate.py      # 训练和评估函数
│   ├── utils.py               # 工具函数
│   └── requirements.txt       # 依赖包列表
└── Report.docx                # 课程设计报告
```

## 详细实现方案

### 1. 环境准备 (requirements.txt)
```
torch>=1.9.0
torchvision>=0.10.0
numpy>=1.21.0
matplotlib>=3.4.0
scikit-learn>=0.24.0
pandas>=1.3.0
```

### 2. 数据加载模块 (data_loader.py)

**功能**：下载和预处理CIFAR-10数据集
**主要组件**：
- `get_cifar10_data()` - 下载CIFAR-10数据集
- `preprocess_data()` - 数据预处理（归一化等）
- `create_dataloaders()` - 创建数据加载器

**关键代码结构**：
```python
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

def get_cifar10_data():
    # 数据变换：转换为张量并归一化
    # 训练集和测试集的数据加载
    # 返回训练集和测试集

def flatten_data_for_linear():
    # 将32x32x3的图像展平为3072维向量
    # 用于线性分类器和全连接网络
```

### 3. 线性分类器 (linear_classifier.py)

**原理**：最简单的分类器，将输入图像直接与权重矩阵相乘
**数学公式**：y = Wx + b
**主要组件**：
- `LinearClassifier` 类
- `forward()` 方法 - 前向传播
- `train_model()` 方法 - 训练过程

**关键代码结构**：
```python
import torch.nn as nn

class LinearClassifier(nn.Module):
    def __init__(self, input_size=3072, num_classes=10):
        # 输入大小：32*32*3 = 3072
        # 输出大小：10个类别
        # 定义线性层：nn.Linear(3072, 10)
      
    def forward(self, x):
        # 将输入展平并通过线性层
        # 返回分类结果
```

### 4. 全连接网络 (fully_connected.py)

**原理**：多层感知机，包含多个全连接层和激活函数
**网络结构**：输入层 → 隐藏层1 → 激活函数 → 隐藏层2 → 激活函数 → 输出层
**主要组件**：
- `FullyConnectedNet` 类
- 多个 `nn.Linear` 层
- 激活函数（ReLU）
- Dropout层（防止过拟合）

**关键代码结构**：
```python
class FullyConnectedNet(nn.Module):
    def __init__(self, input_size=3072, hidden_sizes=[512, 256], num_classes=10):
        # 第一层：3072 → 512
        # 第二层：512 → 256
        # 输出层：256 → 10
        # 添加ReLU激活函数和Dropout
      
    def forward(self, x):
        # 逐层前向传播
        # 应用激活函数和dropout
```

### 5. 卷积神经网络 (cnn_model.py)

**原理**：使用卷积层提取图像特征，然后用全连接层分类
**网络结构**：
- 卷积层1 → 激活 → 池化
- 卷积层2 → 激活 → 池化
- 展平 → 全连接层 → 输出

**主要组件**：
- `ConvNet` 类
- `nn.Conv2d` - 卷积层
- `nn.MaxPool2d` - 最大池化层
- `nn.ReLU` - 激活函数
- `nn.Linear` - 全连接层

**关键代码结构**：
```python
class ConvNet(nn.Module):
    def __init__(self, num_classes=10):
        # 卷积层1：3通道输入，32通道输出，3x3卷积核
        # 卷积层2：32通道输入，64通道输出，3x3卷积核
        # 池化层：2x2窗口
        # 全连接层：计算展平后的尺寸
      
    def forward(self, x):
        # 卷积 → 激活 → 池化
        # 展平特征图
        # 全连接分类
```

### 6. 训练和评估模块 (train_evaluate.py)

**功能**：统一的训练和评估流程
**主要组件**：
- `train_model()` - 训练函数
- `evaluate_model()` - 评估函数
- `plot_results()` - 绘制结果图表

**关键代码结构**：
```python
def train_model(model, train_loader, criterion, optimizer, num_epochs):
    # 训练循环
    # 计算损失和梯度
    # 记录训练过程
  
def evaluate_model(model, test_loader):
    # 计算测试准确率
    # 生成分类报告
    # 计算混淆矩阵
```

### 7. 主程序 (main.py)

**功能**：协调所有模块，运行完整的实验
**流程**：
1. 加载数据
2. 创建三种模型
3. 训练每个模型
4. 评估和比较结果
5. 保存结果和图表

### 8. 工具函数 (utils.py)

**功能**：辅助函数
**主要组件**：
- `save_model()` - 保存模型
- `load_model()` - 加载模型
- `visualize_samples()` - 可视化样本
- `plot_training_curves()` - 绘制训练曲线

## 报告结构 (Report.docx)

### 1. 引言
- CIFAR-10数据集介绍
- 项目目标和意义

### 2. 理论基础
**2.1 线性分类器**
- 原理：y = Wx + b
- 特点：简单但表达能力有限
- 适用场景：线性可分问题

**2.2 全连接神经网络**
- 原理：多层感知机
- 特点：非线性映射能力
- 激活函数的作用

**2.3 卷积神经网络**
- 卷积层：特征提取
- 池化层：降维和不变性
- 适合图像处理的原因

### 3. 实验设计
- 数据预处理方法
- 网络结构设计
- 训练参数设置

### 4. 实验结果
- 三种模型的准确率比较
- 训练时间对比
- 损失曲线分析

### 5. 结果分析
**5.1 模型性能比较**
- CNN > 全连接网络 > 线性分类器（预期结果）
- 原因分析

**5.2 模型特点总结**
- 计算复杂度
- 参数数量
- 泛化能力

### 6. 结论

## 实施步骤

1. **环境搭建**：安装PyTorch等依赖包
2. **数据模块**：实现数据加载和预处理
3. **模型实现**：按顺序实现三种模型
4. **训练流程**：实现统一的训练和评估框架
5. **主程序**：整合所有模块
6. **结果分析**：生成图表和分析报告
7. **撰写报告**：按照结构撰写详细报告

## 关键技术概念解释

- **CIFAR-10**：包含10类物体的32×32彩色图像数据集
- **卷积**：用滤波器扫描图像提取特征
- **池化**：降低特征图尺寸，增加不变性
- **反向传播**：计算梯度更新权重的算法
- **损失函数**：衡量预测与真实标签差距
- **优化器**：更新网络参数的算法（如Adam）

这个方案提供了完整的实现路径，你可以按照这个结构让AI帮你逐步实现每个模块。