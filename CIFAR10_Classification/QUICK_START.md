# CIFAR-10 图像分类项目 - 快速开始指南

## 🚀 5分钟快速体验

### 步骤1：安装依赖
```bash
# 进入项目目录
cd CIFAR10_Classification/Code

# 安装依赖（如果已安装PyTorch可跳过）
pip install -r requirements.txt
```

### 步骤2：快速测试线性分类器
```bash
# 运行5个epoch的线性分类器测试
python main.py --run_linear --num_epochs 5 --batch_size 32
```

### 步骤3：查看结果
运行后会在项目根目录生成 `results` 文件夹，包含：
- `models/` - 保存的最佳模型
- `plots/` - 训练曲线图
- `results/` - 评估结果（JSON格式）

## 📊 完整实验流程

### 1. 运行所有三种模型
```bash
python main.py --run_all --num_epochs 20 --visualize
```

### 2. 使用GPU加速（如果可用）
```bash
python main.py --run_all --use_gpu --batch_size 128
```

### 3. 自定义实验
```bash
# 只运行CNN，使用数据增强，保存到自定义目录
python main.py --run_cnn --augment --results_dir ./my_experiment
```

## 🔧 常用命令示例

### 数据相关
```bash
# 只下载数据不训练
python -c "from data_loader import get_cifar10_data; get_cifar10_data(download=True)"
```

### 模型测试
```bash
# 测试线性分类器（快速）
python main.py --run_linear --num_epochs 10 --batch_size 64

# 测试全连接网络
python main.py --run_fc --num_epochs 15 --learning_rate 0.0005

# 测试卷积神经网络
python main.py --run_cnn --num_epochs 30 --use_gpu
```

### 结果分析
```bash
# 生成所有可视化图表
python main.py --run_all --visualize

# 详细输出模式
python main.py --run_linear --verbose
```

## 🐛 故障排除

### 问题1：内存不足
```bash
# 减小批量大小
python main.py --run_cnn --batch_size 32

# 只运行一个模型
python main.py --run_linear
```

### 问题2：训练速度慢
```bash
# 启用GPU
python main.py --run_all --use_gpu

# 减少训练轮数
python main.py --run_all --num_epochs 10
```

### 问题3：依赖安装失败
```bash
# 使用conda安装PyTorch
conda install pytorch torchvision -c pytorch

# 然后安装其他依赖
pip install -r requirements.txt
```

## 📈 预期输出

成功运行后，您将看到：

1. **控制台输出**
   - 训练进度条
   - 每个epoch的损失和准确率
   - 最终测试结果

2. **生成的文件**
   ```
   results/
   ├── models/
   │   ├── linear_classifier_best.pth
   │   ├── fully_connected_best.pth
   │   └── cnn_best.pth
   ├── plots/
   │   ├── training_history_*.png
   │   ├── confusion_matrix_*.png
   │   └── model_comparison.png
   └── results/
       ├── *.json (评估结果)
       └── experiment_config.json
   ```

3. **典型结果**
   - 线性分类器：35-45% 准确率
   - 全连接网络：50-65% 准确率
   - 卷积神经网络：75-85% 准确率

## 🎯 下一步

### 学习模式
1. **修改网络结构**：编辑 `cnn_model.py` 或 `fully_connected.py`
2. **调整超参数**：修改学习率、批量大小等
3. **添加新功能**：实现数据增强、正则化等

### 研究模式
1. **比较不同优化器**：修改 `train_evaluate.py`
2. **实现迁移学习**：使用预训练模型
3. **添加TensorBoard支持**：记录训练过程

### 生产模式
1. **模型部署**：导出为ONNX格式
2. **API服务**：创建Flask/FastAPI服务
3. **移动端部署**：转换为TensorFlow Lite

## 💡 小贴士

1. **首次运行**：建议先运行线性分类器测试环境
2. **完整实验**：留出足够时间（CNN可能需要30-60分钟）
3. **可视化**：使用 `--visualize` 参数生成图表
4. **可重复性**：使用 `--seed 42` 确保结果可重复

## 📞 获取帮助

如果遇到问题：
1. 查看 `README.md` 中的详细说明
2. 检查控制台错误信息
3. 确保所有依赖已正确安装
4. 尝试减小批量大小或训练轮数

---

**现在就开始吧！运行以下命令开始您的CIFAR-10分类之旅：**

```bash
cd CIFAR10_Classification/Code
python main.py --run_linear --num_epochs 5
```

祝您实验愉快！ 🎉