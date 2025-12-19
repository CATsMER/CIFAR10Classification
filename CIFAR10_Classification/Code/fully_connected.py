"""
全连接神经网络（多层感知机）实现
用于CIFAR-10图像分类
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import List, Tuple, Dict, Optional
import numpy as np
from tqdm import tqdm


class FullyConnectedNet(nn.Module):
    """
    全连接神经网络（多层感知机）
    
    网络结构：输入层 → 隐藏层1 → ReLU → Dropout → 隐藏层2 → ReLU → Dropout → 输出层
    """
    
    def __init__(
        self,
        input_size: int = 3072,
        hidden_sizes: List[int] = [512, 256],
        num_classes: int = 10,
        dropout_rate: float = 0.3,
        use_batch_norm: bool = False
    ):
        """
        初始化全连接网络
        
        Args:
            input_size: 输入特征维度（默认3072 = 32×32×3）
            hidden_sizes: 隐藏层大小列表
            num_classes: 输出类别数
            dropout_rate: Dropout概率
            use_batch_norm: 是否使用批归一化
        """
        super(FullyConnectedNet, self).__init__()
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        
        # 创建网络层
        layers = []
        
        # 输入层到第一个隐藏层
        prev_size = input_size
        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev_size, hidden_size))
            
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_size))
            
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size
        
        # 输出层
        layers.append(nn.Linear(prev_size, num_classes))
        
        # 组合所有层
        self.network = nn.Sequential(*layers)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        初始化模型权重
        """
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                # 使用He初始化（适合ReLU）
                nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
    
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
        
        # 通过网络
        x = self.network(x)
        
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
    
    def get_layer_info(self) -> List[Dict]:
        """
        获取网络层信息
        
        Returns:
            每层的信息列表
        """
        layer_info = []
        total_params = 0
        
        for name, param in self.named_parameters():
            layer_info.append({
                'name': name,
                'shape': tuple(param.shape),
                'params': param.numel()
            })
            total_params += param.numel()
        
        return layer_info, total_params


def train_fully_connected_net(
    model: FullyConnectedNet,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module = nn.CrossEntropyLoss(),
    optimizer: Optional[torch.optim.Optimizer] = None,
    learning_rate: float = 0.001,
    num_epochs: int = 30,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    verbose: bool = True,
    scheduler_patience: int = 5
) -> Dict[str, List[float]]:
    """
    训练全连接网络
    
    Args:
        model: 全连接网络模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        criterion: 损失函数
        optimizer: 优化器（如果为None则使用Adam）
        learning_rate: 学习率
        num_epochs: 训练轮数
        device: 训练设备
        verbose: 是否打印训练信息
        scheduler_patience: 学习率调度器耐心值
    
    Returns:
        训练历史记录
    """
    # 将模型移动到设备
    model = model.to(device)
    
    # 默认使用Adam优化器
    if optimizer is None:
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=scheduler_patience, verbose=verbose
    )
    
    # 记录训练历史
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'learning_rate': []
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
            
            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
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
        avg_val_loss, avg_val_acc = evaluate_fc_model(
            model, val_loader, criterion, device
        )
        
        # 更新学习率
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # 记录历史
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(avg_val_acc)
        history['learning_rate'].append(current_lr)
        
        if verbose:
            print(f'Epoch {epoch+1}/{num_epochs}: '
                  f'Train Loss: {avg_train_loss:.4f}, '
                  f'Train Acc: {avg_train_acc:.2f}%, '
                  f'Val Loss: {avg_val_loss:.4f}, '
                  f'Val Acc: {avg_val_acc:.2f}%, '
                  f'LR: {current_lr:.6f}')
        
        # 早停检查（如果验证损失连续上升）
        if epoch > 10 and avg_val_loss > max(history['val_loss'][-5:-1]):
            if verbose:
                print(f"验证损失连续上升，提前停止训练")
            break
    
    return history


def evaluate_fc_model(
    model: FullyConnectedNet,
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


def create_fully_connected_net(
    input_size: int = 3072,
    hidden_sizes: List[int] = [512, 256],
    num_classes: int = 10,
    dropout_rate: float = 0.3,
    use_batch_norm: bool = False,
    learning_rate: float = 0.001
) -> Tuple[FullyConnectedNet, nn.Module, optim.Optimizer]:
    """
    创建全连接网络及其优化器
    
    Args:
        input_size: 输入维度
        hidden_sizes: 隐藏层大小
        num_classes: 输出类别数
        dropout_rate: Dropout概率
        use_batch_norm: 是否使用批归一化
        learning_rate: 学习率
    
    Returns:
        (模型, 损失函数, 优化器)
    """
    model = FullyConnectedNet(
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        use_batch_norm=use_batch_norm
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    return model, criterion, optimizer


def save_fc_model(model: FullyConnectedNet, path: str):
    """
    保存模型
    
    Args:
        model: 要保存的模型
        path: 保存路径
    """
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_size': model.input_size,
        'hidden_sizes': model.hidden_sizes,
        'num_classes': model.num_classes,
        'dropout_rate': model.dropout_rate,
        'use_batch_norm': model.use_batch_norm
    }, path)
    print(f"模型已保存到: {path}")


def load_fc_model(path: str, device: str = 'cpu') -> FullyConnectedNet:
    """
    加载模型
    
    Args:
        path: 模型文件路径
        device: 加载设备
    
    Returns:
        加载的模型
    """
    checkpoint = torch.load(path, map_location=device)
    model = FullyConnectedNet(
        input_size=checkpoint['input_size'],
        hidden_sizes=checkpoint['hidden_sizes'],
        num_classes=checkpoint['num_classes'],
        dropout_rate=checkpoint['dropout_rate'],
        use_batch_norm=checkpoint['use_batch_norm']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print(f"模型已从 {path} 加载")
    return model


def print_model_summary(model: FullyConnectedNet):
    """
    打印模型摘要
    
    Args:
        model: 全连接网络模型
    """
    layer_info, total_params = model.get_layer_info()
    
    print("=" * 60)
    print("全连接神经网络模型摘要")
    print("=" * 60)
    print(f"输入维度: {model.input_size}")
    print(f"隐藏层大小: {model.hidden_sizes}")
    print(f"输出类别: {model.num_classes}")
    print(f"Dropout率: {model.dropout_rate}")
    print(f"使用批归一化: {model.use_batch_norm}")
    print(f"参数数量: {total_params:,}")
    
    print("\n层结构:")
    print(f"  输入层: {model.input_size} 维")
    
    prev_size = model.input_size
    for i, hidden_size in enumerate(model.hidden_sizes):
        print(f"  隐藏层{i+1}: {prev_size} → {hidden_size} (ReLU, Dropout={model.dropout_rate})")
        prev_size = hidden_size
    
    print(f"  输出层: {prev_size} → {model.num_classes}")
    print("=" * 60)


if __name__ == "__main__":
    # 测试全连接网络
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # 创建模型
    model = FullyConnectedNet(
        hidden_sizes=[512, 256],
        dropout_rate=0.3,
        use_batch_norm=True
    )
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
    
    # 测试参数计数
    params = model.get_parameters_count()
    print(f"模型参数总数: {params:,}")
    
    print("\n全连接网络实现测试完成！")