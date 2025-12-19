#!/usr/bin/env python3
"""
CIFAR-10项目使用示例
展示如何使用项目中的各个模块
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import matplotlib.pyplot as plt

# 导入项目模块
from data_loader import get_cifar10_data, get_class_names, visualize_samples
from linear_classifier import LinearClassifier, print_model_summary as print_linear_summary
from fully_connected import FullyConnectedNet, print_model_summary as print_fc_summary
from cnn_model import ConvNet, print_model_summary as print_cnn_summary
from utils import set_random_seed, get_device, count_parameters
from train_evaluate import evaluate_model


def example_1_data_loading():
    """示例1：数据加载和可视化"""
    print("=" * 60)
    print("示例1：数据加载和可视化")
    print("=" * 60)
    
    # 加载数据（小批量用于演示）
    train_loader, val_loader, test_loader = get_cifar10_data(
        batch_size=32,
        data_dir='./data',
        download=True,
        augment=False  # 演示时不使用数据增强
    )
    
    # 获取类别名称
    class_names = get_class_names()
    print(f"类别名称: {class_names}")
    
    # 可视化样本
    print("\n正在显示样本图像...")
    visualize_samples(train_loader, num_samples=10)
    
    return train_loader, val_loader, test_loader, class_names


def example_2_model_creation():
    """示例2：创建和检查模型"""
    print("\n" + "=" * 60)
    print("示例2：创建和检查模型")
    print("=" * 60)
    
    # 设置随机种子
    set_random_seed(42)
    
    # 获取设备
    device = get_device(use_gpu=False)
    print(f"使用设备: {device}")
    
    # 1. 创建线性分类器
    print("\n1. 线性分类器:")
    linear_model = LinearClassifier()
    print_linear_summary(linear_model)
    
    # 2. 创建全连接网络
    print("\n2. 全连接神经网络:")
    fc_model = FullyConnectedNet(
        hidden_sizes=[512, 256],
        dropout_rate=0.3,
        use_batch_norm=True
    )
    print_fc_summary(fc_model)
    
    # 3. 创建卷积神经网络
    print("\n3. 卷积神经网络:")
    cnn_model = ConvNet(
        dropout_rate=0.3,
        use_batch_norm=True
    )
    print_cnn_summary(cnn_model)
    
    # 比较参数数量
    print("\n模型参数数量比较:")
    print(f"  线性分类器: {count_parameters(linear_model):,}")
    print(f"  全连接网络: {count_parameters(fc_model):,}")
    print(f"  卷积神经网络: {count_parameters(cnn_model):,}")
    
    return linear_model, fc_model, cnn_model, device


def example_3_model_inference():
    """示例3：模型推理"""
    print("\n" + "=" * 60)
    print("示例3：模型推理演示")
    print("=" * 60)
    
    # 创建模型
    model = LinearClassifier()
    
    # 创建测试输入
    batch_size = 4
    test_input = torch.randn(batch_size, 3, 32, 32)
    print(f"测试输入形状: {test_input.shape}")
    
    # 前向传播
    with torch.no_grad():
        output = model(test_input)
        print(f"模型输出形状: {output.shape}")
        
        # 获取预测结果
        probabilities = torch.softmax(output, dim=1)
        predictions = torch.argmax(output, dim=1)
        
        print(f"\n预测结果:")
        for i in range(batch_size):
            prob = probabilities[i][predictions[i]].item() * 100
            print(f"  样本{i}: 预测类别={predictions[i].item()}, 置信度={prob:.1f}%")


def example_4_custom_training():
    """示例4：自定义训练流程"""
    print("\n" + "=" * 60)
    print("示例4：自定义训练流程（简化版）")
    print("=" * 60)
    
    import torch.nn as nn
    import torch.optim as optim
    from tqdm import tqdm
    
    # 加载数据
    train_loader, val_loader, _, _ = get_cifar10_data(
        batch_size=64,
        download=False  # 假设数据已下载
    )
    
    # 创建模型
    model = LinearClassifier()
    device = get_device(use_gpu=False)
    model = model.to(device)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 简化的训练循环（只训练1个epoch用于演示）
    print("开始训练（演示用1个epoch）...")
    model.train()
    
    for batch_idx, (inputs, targets) in enumerate(tqdm(train_loader, desc="训练")):
        if batch_idx >= 3:  # 只训练3个batch用于演示
            break
            
        inputs, targets = inputs.to(device), targets.to(device)
        
        # 展平输入
        inputs = inputs.view(inputs.size(0), -1)
        
        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if batch_idx % 1 == 0:
            print(f"  Batch {batch_idx}: 损失 = {loss.item():.4f}")
    
    print("训练演示完成！")


def example_5_model_evaluation():
    """示例5：模型评估"""
    print("\n" + "=" * 60)
    print("示例5：模型评估")
    print("=" * 60)
    
    # 加载数据
    _, _, test_loader, class_names = get_cifar10_data(
        batch_size=64,
        download=False
    )
    
    # 创建并"训练"一个简单模型（实际中应该使用训练好的模型）
    model = LinearClassifier()
    device = get_device(use_gpu=False)
    model = model.to(device)
    
    # 评估模型
    print("评估模型性能...")
    test_loss, test_acc = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
        model_type='linear'
    )
    
    print(f"测试结果:")
    print(f"  损失: {test_loss:.4f}")
    print(f"  准确率: {test_acc:.2f}%")
    
    # 注意：由于模型是随机初始化的，准确率应该接近10%（随机猜测）


def main():
    """运行所有示例"""
    print("CIFAR-10项目使用示例")
    print("=" * 60)
    
    try:
        # 示例1：数据加载
        train_loader, val_loader, test_loader, class_names = example_1_data_loading()
        
        # 示例2：模型创建
        linear_model, fc_model, cnn_model, device = example_2_model_creation()
        
        # 示例3：模型推理
        example_3_model_inference()
        
        # 示例4：自定义训练
        example_4_custom_training()
        
        # 示例5：模型评估
        example_5_model_evaluation()
        
        print("\n" + "=" * 60)
        print("所有示例运行完成！")
        print("=" * 60)
        print("\n下一步建议:")
        print("1. 运行完整训练: python main.py --run_linear --num_epochs 20")
        print("2. 比较所有模型: python main.py --run_all --visualize")
        print("3. 查看项目文档: 阅读 README.md 和 QUICK_START.md")
        
    except Exception as e:
        print(f"\n运行示例时出错: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    # 注意：这些示例需要已安装PyTorch和其他依赖
    # 如果未安装，部分示例可能会失败
    sys.exit(main())