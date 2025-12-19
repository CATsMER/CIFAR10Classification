# CIFAR-10 图像分类项目

一个完整的深度学习项目，实现三种不同的神经网络模型对CIFAR-10数据集进行分类：
1. **线性分类器** - 最简单的分类模型
2. **全连接神经网络** - 多层感知机
3. **卷积神经网络（CNN）** - 专门用于图像处理的深度学习模型

## 📋 项目概述

CIFAR-10数据集包含60,000张32×32像素的彩色图像，分为10个类别：
- 飞机（airplane）
- 汽车（automobile）
- 鸟（bird）
- 猫（cat）
- 鹿（deer）
- 狗（dog）
- 青蛙（frog）
- 马（horse）
- 船（ship）
- 卡车（truck）

### 项目目标
1. 实现三种不同复杂度的分类模型
2. 比较各模型的性能和特点
3. 提供完整的训练、评估和可视化流程
4. 创建易于使用的代码框架

## 🚀 快速开始

### 环境要求
- Python 3.8+
- PyTorch 1.9+
- 其他依赖见 `requirements.txt`

### 安装步骤

1. **克隆项目**
```bash
git clone <项目地址>
cd CIFAR10_Classification
```

2. **创建虚拟环境（推荐）**
```bash
# 使用conda
conda create -n cifar10 python=3.8
conda activate cifar10

# 或使用venv
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. **安装依赖**
```bash
cd Code
pip install -r requirements.txt
```

### 快速运行

运行所有三种模型的完整实验：
```bash
python main.py --run_all --visualize
```

只运行CNN实验：
```bash
python main.py --run_cnn --num_epochs 30 --batch_size 128
```

使用GPU加速：
```bash
python main.py --run_all --use_gpu
```

## 📁 项目结构

```
CIFAR10_Classification/
├── Code/                          # 源代码目录
│   ├── main.py                   # 主程序入口
│   ├── data_loader.py            # 数据加载和预处理
│   ├── linear_classifier.py      # 线性分类器实现
│   ├── fully_connected.py        # 全连接网络实现
│   ├── cnn_model.py              # 卷积神经网络实现
│   ├── train_evaluate.py         # 训练和评估框架
│   ├── utils.py                  # 工具函数
│   └── requirements.txt          # 依赖包列表
├── results/                      # 实验结果（运行后生成）
│   ├── models/                   # 保存的模型
│   ├── plots/                    # 训练曲线和可视化图表
│   ├── logs/                     # 训练日志
│   └── results/                  # 评估结果（JSON格式）
└── README.md                     # 项目说明文档
```

## 🧠 模型架构

### 1. 线性分类器
- **原理**: y = Wx + b
- **输入**: 3072维向量（32×32×3展平）
- **输出**: 10个类别的概率
- **参数数量**: ~30,730
- **预期准确率**: 35-45%

### 2. 全连接神经网络
- **结构**: 输入层 → 隐藏层1(512) → ReLU → Dropout → 隐藏层2(256) → ReLU → Dropout → 输出层(10)
- **输入**: 3072维向量
- **参数数量**: ~1.8M
- **预期准确率**: 50-65%

### 3. 卷积神经网络
- **结构**:
  - 卷积层1: 3→32通道，3×3卷积，批归一化，ReLU，最大池化，Dropout
  - 卷积层2: 32→64通道，3×3卷积，批归一化，ReLU，最大池化，Dropout
  - 卷积层3: 64→128通道，3×3卷积，批归一化，ReLU，最大池化，Dropout
  - 全连接层1: 2048→512，ReLU，Dropout
  - 全连接层2: 512→256，ReLU，Dropout
  - 输出层: 256→10
- **参数数量**: ~1.2M
- **预期准确率**: 75-85%

## 📊 使用方法

### 命令行参数

```bash
python main.py [选项]
```

常用选项：
- `--experiment_name`: 实验名称（默认：CIFAR10_Classification）
- `--run_linear/--run_fc/--run_cnn`: 运行特定模型
- `--run_all`: 运行所有模型
- `--batch_size`: 批量大小（默认：64）
- `--num_epochs`: 训练轮数（默认：20）
- `--learning_rate`: 学习率（默认：0.001）
- `--use_gpu`: 使用GPU加速
- `--visualize`: 生成可视化图表
- `--results_dir`: 结果保存目录（默认：./results）
- `--verbose`: 详细输出模式

### 示例命令

1. **完整实验（推荐）**
```bash
python main.py --run_all --visualize --use_gpu --num_epochs 30
```

2. **快速测试**
```bash
python main.py --run_cnn --batch_size 32 --num_epochs 10
```

3. **自定义实验**
```bash
python main.py --run_linear --run_fc --learning_rate 0.0005 --results_dir ./my_results
```

### 代码使用示例

```python
# 导入模块
from data_loader import get_cifar10_data
from linear_classifier import LinearClassifier
from train_evaluate import train_model

# 加载数据
train_loader, val_loader, test_loader = get_cifar10_data(batch_size=64)

# 创建模型
model = LinearClassifier()

# 训练模型
history = train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    num_epochs=20,
    device='cuda'
)

# 评估模型
from train_evaluate import evaluate_model
test_loss, test_acc = evaluate_model(model, test_loader)
print(f"测试准确率: {test_acc:.2f}%")
```

## 📈 预期结果

### 性能比较
| 模型 | 参数数量 | 训练时间 | 测试准确率 | 特点 |
|------|----------|----------|------------|------|
| 线性分类器 | ~30K | 快 | 35-45% | 简单、快速、可解释性强 |
| 全连接网络 | ~1.8M | 中等 | 50-65% | 非线性、容易过拟合 |
| 卷积神经网络 | ~1.2M | 慢 | 75-85% | 特征提取能力强、适合图像 |

### 可视化输出
项目将生成以下图表：
1. **训练历史曲线** - 损失和准确率随训练轮次的变化
2. **混淆矩阵** - 模型在各个类别上的预测情况
3. **类别准确率** - 每个类别的单独准确率
4. **模型比较** - 不同模型的准确率和参数数量对比
5. **样本预测** - 随机样本的预测结果可视化

## 🔧 高级功能

### 1. 数据增强
```python
# 在data_loader.py中启用数据增强
train_loader, val_loader, test_loader = get_cifar10_data(
    augment=True,  # 启用数据增强
    batch_size=64
)
```

### 2. 早停机制
模型会自动监测验证损失，如果连续多轮上升则提前停止训练。

### 3. 学习率调度
使用ReduceLROnPlateau调度器，当验证损失不再下降时自动降低学习率。

### 4. 模型保存
- 自动保存最佳模型（基于验证准确率）
- 保存完整的训练历史
- 保存评估结果（JSON格式）

### 5. 可重复性
```python
from utils import set_random_seed
set_random_seed(42)  # 设置随机种子确保结果可重复
```

## 🐛 故障排除

### 常见问题

1. **内存不足**
   - 减小`batch_size`（如改为32或16）
   - 使用`--use_gpu`参数利用GPU内存

2. **训练速度慢**
   - 启用GPU加速：`--use_gpu`
   - 减小模型复杂度
   - 减少训练轮数

3. **准确率低**
   - 增加训练轮数：`--num_epochs 50`
   - 调整学习率：`--learning_rate 0.0001`
   - 启用数据增强：在代码中设置`augment=True`

4. **依赖安装失败**
   - 确保Python版本≥3.8
   - 使用conda安装PyTorch：`conda install pytorch torchvision -c pytorch`

### 调试模式
```bash
# 启用详细输出
python main.py --run_linear --verbose

# 只下载数据不训练
python -c "from data_loader import get_cifar10_data; get_cifar10_data(download=True)"
```

## 📚 学习资源

### 理论基础
1. **线性分类器**
   - [斯坦福CS231n笔记：线性分类](http://cs231n.github.io/linear-classify/)

2. **全连接神经网络**
   - [神经网络基础](http://cs231n.github.io/neural-networks-1/)

3. **卷积神经网络**
   - [CNN详解](http://cs231n.github.io/convolutional-networks/)

### 扩展学习
1. **改进模型**
   - 尝试不同的网络架构（ResNet, VGG, etc.）
   - 使用更先进的正则化技术
   - 实现迁移学习

2. **高级功能**
   - 添加TensorBoard日志
   - 实现模型集成
   - 添加超参数调优

## 🤝 贡献指南

欢迎贡献代码！请遵循以下步骤：

1. Fork本仓库
2. 创建功能分支：`git checkout -b feature/新功能`
3. 提交更改：`git commit -m '添加新功能'`
4. 推送到分支：`git push origin feature/新功能`
5. 提交Pull Request

### 代码规范
- 使用Python PEP8规范
- 添加适当的注释和文档字符串
- 编写单元测试（如果可能）

## 📄 许可证

本项目采用MIT许可证。详见LICENSE文件。

## 🙏 致谢

- CIFAR-10数据集由Alex Krizhevsky, Vinod Nair, Geoffrey Hinton收集
- 项目灵感来自斯坦福CS231n课程
- 感谢所有开源贡献者

## 📞 联系方式

如有问题或建议，请通过以下方式联系：
- 提交GitHub Issue
- 发送邮件至：[your-email@example.com]

---

**开始你的CIFAR-10分类之旅吧！** 🚀

```bash
# 最简单的开始方式
cd CIFAR10_Classification/Code
python main.py --run_all --visualize
```

祝您实验愉快！