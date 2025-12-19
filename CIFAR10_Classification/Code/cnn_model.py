"""
卷积神经网络（CNN）实现
用于CIFAR-10图像分类
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Tuple, Dict, List, Optional
import numpy as np
from tqdm import tqdm


class ConvNet(nn.Module):
    """
    卷积神经网络
    
    网络结构：
    卷积层1 → 批归一化 → ReLU → 最大池化 → Dropout
    卷积层2 → 批归一化 → ReLU → 最大池化 → Dropout
    展平 → 全连接层1 → ReLU → Dropout → 全连接层2 → 输出
    """
    
    def __init__(
        self,
        num_classes: int = 10,
        dropout_rate: float = 0.3,
        use_batch_norm: bool = True
    ):
        """
        初始化卷积神经网络
        
        Args:
            num_classes: 输出类别数
            dropout_rate: Dropout概率
            use_batch_norm: 是否使用批归一化
        """
        super(ConvNet, self).__init__()
        
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        
        # 卷积层1: 3通道输入，32通道输出
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=32,
            kernel_size=3,
            padding=1
        )
        
        # 卷积层2: 32通道输入，64通道输出
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )
        
        # 卷积层3: 64通道输入，128通道输出
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            padding=1
        )
        
        # 批归一化层
        if use_batch_norm:
            self.bn1 = nn.BatchNorm2d(32)
            self.bn2 = nn.BatchNorm2d(64)
            self.bn3 = nn.BatchNorm2d(128)
        
        # 池化层
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Dropout层
        self.dropout = nn.Dropout2d(dropout_rate)
        
        # 计算展平后的尺寸
        # 输入: 32x32x3
        # 经过conv1 -> 32x32x32
        # 经过pool -> 16x16x32
        # 经过conv2 -> 16x16x64
        # 经过pool -> 8x8x64
        # 经过conv3 -> 8x8x128
        # 经过pool -> 4x4x128
        # 展平: 4*4*128 = 2048
        self.fc1_input_size = 4 * 4 * 128
        
        # 全连接层
        self.fc1 = nn.Linear(self.fc1_input_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        
        # 全连接层的Dropout
        self.fc_dropout = nn.Dropout(dropout_rate)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        初始化模型权重
        """
        # 卷积层使用He初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch_size, 3, 32, 32)
        
        Returns:
            输出张量，形状为 (batch_size, num_classes)
        """
        # 卷积块1
        x = self.conv1(x)
        if self.use_batch_norm:
            x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        # 卷积块2
        x = self.conv2(x)
        if self.use_batch_norm:
            x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        # 卷积块3
        x = self.conv3(x)
        if self.use_batch_norm:
            x = self.bn3(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        # 展平
        x = x.view(-1, self.fc1_input_size)
        
        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.fc_dropout(x)
        
        x = F.relu(self.fc2(x))
        x = self.fc_dropout(x)
        
        x = self.fc3(x)
        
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
    
    def get_feature_maps(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        获取中间特征图
        
        Args:
            x: 输入张量
        
        Returns:
            各层的特征图字典
        """
        feature_maps = {}
        
        # 保存输入
        feature_maps['input'] = x
        
        # 卷积块1
        x1 = self.conv1(x)
        if self.use_batch_norm:
            x1 = self.bn1(x1)
        x1 = F.relu(x1)
        feature_maps['conv1_out'] = x1
        
        x1_pool = self.pool(x1)
        feature_maps['pool1_out'] = x1_pool
        
        # 卷积块2
        x2 = self.conv2(x1_pool)
        if self.use_batch_norm:
            x2 = self.bn2(x2)
        x2 = F.relu(x2)
        feature_maps['conv2_out'] = x2
        
        x2_pool = self.pool(x2)
        feature_maps['pool2_out'] = x2_pool
        
        # 卷积块3
        x3 = self.conv3(x2_pool)
        if self.use_batch_norm:
            x3 = self.bn3(x3)
        x3 = F.relu(x3)
        feature_maps['conv3_out'] = x3
        
        x3_pool = self.pool(x3)
        feature_maps['pool3_out'] = x3_pool
        
        return feature_maps


def train_cnn_model(
    model: ConvNet,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module = nn.CrossEntropyLoss(),
    optimizer: Optional[torch.optim.Optimizer] = None,
    learning_rate: float = 0.001,
    num_epochs: int = 50,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    verbose: bool = True,
    scheduler_patience: int = 7
) -> Dict[str, List[float]]:
    """
    训练卷积神经网络
    
    Args:
        model: CNN模型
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
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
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
            
            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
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
        avg_val_loss, avg_val_acc = evaluate_cnn_model(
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
        
        # 早停检查
        if epoch > 15 and avg_val_loss > max(history['val_loss'][-5:-1]):
            if verbose:
                print(f"验证损失连续上升，提前停止训练")
            break
    
    return history


def evaluate_cnn_model(
    model: ConvNet,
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
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    avg_loss = test_loss / len(test_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def create_cnn_model(
    num_classes: int = 10,
    dropout_rate: float = 0.3,
    use_batch_norm: bool = True,
    learning_rate: float = 0.001
) -> Tuple[ConvNet, nn.Module, optim.Optimizer]:
    """
    创建CNN模型及其优化器
    
    Args:
        num_classes: 输出类别数
        dropout_rate: Dropout概率
        use_batch_norm: 是否使用批归一化
        learning_rate: 学习率
    
    Returns:
        (模型, 损失函数, 优化器)
    """
    model = ConvNet(
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        use_batch_norm=use_batch_norm
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    return model, criterion, optimizer


def save_cnn_model(model: ConvNet, path: str):
    """
    保存模型
    
    Args:
        model: 要保存的模型
        path: 保存路径
    """
    torch.save({
        'model_state_dict': model.state_dict(),
        'num_classes': model.num_classes,
        'dropout_rate': model.dropout_rate,
        'use_batch_norm': model.use_batch_norm
    }, path)
    print(f"模型已保存到: {path}")


def load_cnn_model(path: str, device: str = 'cpu') -> ConvNet:
    """
    加载模型
    
    Args:
        path: 模型文件路径
        device: 加载设备
    
    Returns:
        加载的模型
    """
    checkpoint = torch.load(path, map_location=device)
    model = ConvNet(
        num_classes=checkpoint['num_classes'],
        dropout_rate=checkpoint['dropout_rate'],
        use_batch_norm=checkpoint['use_batch_norm']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print(f"模型已从 {path} 加载")
    return model


def print_model_summary(model: ConvNet):
    """
    打印模型摘要
    
    Args:
        model: CNN模型
    """
    total_params = model.get_parameters_count()
    
    print("=" * 60)
    print("卷积神经网络模型摘要")
    print("=" * 60)
    print(f"输入形状: (batch_size, 3, 32, 32)")
    print(f"输出类别: {model.num_classes}")
    print(f"Dropout率: {model.dropout_rate}")
    print(f"使用批归一化: {model.use_batch_norm}")
    print(f"参数数量: {total_params:,}")
    
    print("\n层结构:")
    print("  卷积层1: 3 → 32, 3x3卷积, padding=1")
    print("  批归一化1: 32通道" if model.use_batch_norm else "  无批归一化1")
    print("  ReLU激活")
    print("  最大池化: 2x2, stride=2")
    print("  Dropout2d")
    
    print("  卷积层2: 32 → 64, 3x3卷积, padding=1")
    print("  批归一化2: 64通道" if model.use_batch_norm else "  无批归一化2")
    print("  ReLU激活")
    print("  最大池化: 2x2, stride=2")
    print("  Dropout2d")
    
    print("  卷积层3: 64 → 128, 3x3卷积, padding=1")
    print("  批归一化3: 128通道" if model.use_batch_norm else "  无批归一化3")
    print("  ReLU激活")
    print("  最大池化: 2x2, stride=2")
    print("  Dropout2d")
    
    print(f"  展平: {model.fc1_input_size} 维")
    print(f"  全连接层1: {model.fc1_input_size} → 512")
    print("  ReLU激活")
    print("  Dropout")
    print(f"  全连接层2: 512 → 256")
    print("  ReLU激活")
    print("  Dropout")
    print(f"  输出层: 256 → {model.num_classes}")
    print("=" * 60)


if __name__ == "__main__":
    # 测试卷积神经网络
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # 创建模型
    model = ConvNet(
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
    
    # 测试特征图提取
    feature_maps = model.get_feature_maps(test_input)
    print(f"\n特征图层级:")
    for name, tensor in feature_maps.items():
        print(f"  {name}: {tensor.shape}")
    
    print("\n卷积神经网络实现测试完成！")