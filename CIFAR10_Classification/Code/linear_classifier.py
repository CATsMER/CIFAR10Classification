"""
线性分类器实现
最简单的分类器：y = Wx + b
用于CIFAR-10图像分类
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Tuple, Dict, List, Optional
import numpy as np
from tqdm import tqdm


class LinearClassifier(nn.Module):
    """
    线性分类器模型
    
    输入：3072维向量（32×32×3展平）
    输出：10个类别的概率分布
    """
    
    def __init__(self, input_size: int = 3072, num_classes: int = 10):
        """
        初始化线性分类器
        
        Args:
            input_size: 输入特征维度（默认3072 = 32×32×3）
            num_classes: 输出类别数（CIFAR-10为10）
        """
        super(LinearClassifier, self).__init__()
        
        self.input_size = input_size
        self.num_classes = num_classes
        
        # 单层线性分类器
        self.linear = nn.Linear(input_size, num_classes)
        
        # 初始化权重
        self._initialize_weights()
        
    def _initialize_weights(self):
        """
        初始化模型权重
        """
        # 使用Xavier初始化
        nn.init.xavier_uniform_(self.linear.weight)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch_size, 3072) 或 (batch_size, 3, 32, 32)
        
        Returns:
            输出张量，形状为 (batch_size, 10)
        """
        # 如果输入是图像格式 (batch_size, 3, 32, 32)，则展平
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        
        # 线性变换
        x = self.linear(x)
        
        return x
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        预测类别
        
        Args:
            x: 输入张量
        
        Returns:
            预测的类别索引
        """
        with torch.no_grad():
            logits = self.forward(x)
            predictions = torch.argmax(logits, dim=1)
        return predictions
    
    def get_accuracy(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """
        计算准确率
        
        Args:
            x: 输入特征
            y: 真实标签
        
        Returns:
            准确率（0-1之间）
        """
        predictions = self.predict(x)
        correct = (predictions == y).sum().item()
        accuracy = correct / x.size(0)
        return accuracy
    
    def get_parameters_count(self) -> int:
        """
        计算模型参数数量
        
        Returns:
            参数总数
        """
        return sum(p.numel() for p in self.parameters())


def train_linear_classifier(
    model: LinearClassifier,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module = nn.CrossEntropyLoss(),
    optimizer: Optional[torch.optim.Optimizer] = None,
    learning_rate: float = 0.001,
    num_epochs: int = 20,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    verbose: bool = True
) -> Dict[str, List[float]]:
    """
    训练线性分类器
    
    Args:
        model: 线性分类器模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        criterion: 损失函数
        optimizer: 优化器（如果为None则使用Adam）
        learning_rate: 学习率
        num_epochs: 训练轮数
        device: 训练设备
        verbose: 是否打印训练信息
    
    Returns:
        训练历史记录
    """
    # 将模型移动到设备
    model = model.to(device)
    
    # 默认使用Adam优化器
    if optimizer is None:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 记录训练历史
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    # 训练循环
    for epoch in range(num_epochs):
        # 训练模式
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        # 使用进度条
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', disable=not verbose)
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            # 将数据移动到设备
            inputs, targets = inputs.to(device), targets.to(device)
            
            # 展平输入（如果尚未展平）
            if inputs.dim() == 4:
                inputs = inputs.view(inputs.size(0), -1)
            
            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 统计
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += targets.size(0)
            train_correct += predicted.eq(targets).sum().item()
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*train_correct/train_total:.2f}%'
            })
        
        # 计算训练集平均损失和准确率
        avg_train_loss = train_loss / len(train_loader)
        avg_train_acc = 100. * train_correct / train_total
        
        # 验证
        avg_val_loss, avg_val_acc = evaluate_model(
            model, val_loader, criterion, device
        )
        
        # 记录历史
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(avg_val_acc)
        
        if verbose:
            print(f'Epoch {epoch+1}/{num_epochs}: '
                  f'Train Loss: {avg_train_loss:.4f}, '
                  f'Train Acc: {avg_train_acc:.2f}%, '
                  f'Val Loss: {avg_val_loss:.4f}, '
                  f'Val Acc: {avg_val_acc:.2f}%')
    
    return history


def evaluate_model(
    model: LinearClassifier,
    test_loader: torch.utils.data.DataLoader,
    criterion: nn.Module = nn.CrossEntropyLoss(),
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> Tuple[float, float]:
    """
    评估模型性能
    
    Args:
        model: 要评估的模型
        test_loader: 测试数据加载器
        criterion: 损失函数
        device: 设备
    
    Returns:
        (平均损失, 准确率百分比)
    """
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            # 展平输入
            if inputs.dim() == 4:
                inputs = inputs.view(inputs.size(0), -1)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    avg_loss = test_loss / len(test_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def create_linear_classifier(
    input_size: int = 3072,
    num_classes: int = 10,
    learning_rate: float = 0.001
) -> Tuple[LinearClassifier, nn.Module, optim.Optimizer]:
    """
    创建线性分类器及其优化器
    
    Args:
        input_size: 输入维度
        num_classes: 输出类别数
        learning_rate: 学习率
    
    Returns:
        (模型, 损失函数, 优化器)
    """
    model = LinearClassifier(input_size, num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    return model, criterion, optimizer


def save_model(model: LinearClassifier, path: str):
    """
    保存模型
    
    Args:
        model: 要保存的模型
        path: 保存路径
    """
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_size': model.input_size,
        'num_classes': model.num_classes
    }, path)
    print(f"模型已保存到: {path}")


def load_model(path: str, device: str = 'cpu') -> LinearClassifier:
    """
    加载模型
    
    Args:
        path: 模型文件路径
        device: 加载设备
    
    Returns:
        加载的模型
    """
    checkpoint = torch.load(path, map_location=device)
    model = LinearClassifier(
        input_size=checkpoint['input_size'],
        num_classes=checkpoint['num_classes']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print(f"模型已从 {path} 加载")
    return model


def print_model_summary(model: LinearClassifier):
    """
    打印模型摘要
    
    Args:
        model: 线性分类器模型
    """
    print("=" * 60)
    print("线性分类器模型摘要")
    print("=" * 60)
    print(f"输入维度: {model.input_size}")
    print(f"输出类别: {model.num_classes}")
    print(f"参数数量: {model.get_parameters_count():,}")
    print("\n层结构:")
    print("  Linear: {} → {}".format(model.input_size, model.num_classes))
    print("=" * 60)


if __name__ == "__main__":
    # 测试线性分类器
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # 创建模型
    model = LinearClassifier()
    print_model_summary(model)
    
    # 测试前向传播
    batch_size = 4
    test_input = torch.randn(batch_size, 3, 32, 32)
    test_output = model(test_input)
    print(f"\n测试输入形状: {test_input.shape}")
    print(f"测试输出形状: {test_output.shape}")
    
    # 测试预测
    predictions = model.predict(test_input)
    print(f"预测结果: {predictions}")
    
    # 测试准确率计算
    test_labels = torch.randint(0, 10, (batch_size,))
    accuracy = model.get_accuracy(test_input, test_labels)
    print(f"测试准确率: {accuracy:.2%}")
    
    print("\n线性分类器实现测试完成！")