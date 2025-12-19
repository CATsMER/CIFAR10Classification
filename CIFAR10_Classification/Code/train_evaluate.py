"""
统一的训练和评估模块
提供通用的训练、评估和结果可视化功能
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm
import time
import json
import os


def train_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module = nn.CrossEntropyLoss(),
    optimizer: Optional[torch.optim.Optimizer] = None,
    learning_rate: float = 0.001,
    num_epochs: int = 20,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    verbose: bool = True,
    model_type: str = 'linear',
    save_best: bool = True,
    save_path: str = './models/best_model.pth'
) -> Dict[str, List[float]]:
    """
    通用训练函数
    
    Args:
        model: 要训练的模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        criterion: 损失函数
        optimizer: 优化器（如果为None则使用Adam）
        learning_rate: 学习率
        num_epochs: 训练轮数
        device: 训练设备
        verbose: 是否打印训练信息
        model_type: 模型类型 ('linear', 'fc', 'cnn')
        save_best: 是否保存最佳模型
        save_path: 模型保存路径
    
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
        optimizer, mode='min', factor=0.5, patience=5, verbose=verbose
    )
    
    # 记录训练历史
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'learning_rate': [],
        'epoch_times': []
    }
    
    # 最佳验证准确率
    best_val_acc = 0.0
    
    # 训练循环
    for epoch in range(num_epochs):
        start_time = time.time()
        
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
            
            # 根据模型类型处理输入
            if model_type == 'linear' or model_type == 'fc':
                # 线性分类器和全连接网络需要展平输入
                if inputs.dim() == 4:
                    inputs = inputs.view(inputs.size(0), -1)
            
            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪（防止梯度爆炸）
            if model_type == 'cnn' or model_type == 'fc':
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
        avg_val_loss, avg_val_acc = evaluate_model(
            model, val_loader, criterion, device, model_type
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
        history['epoch_times'].append(time.time() - start_time)
        
        # 保存最佳模型
        if save_best and avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': avg_val_acc,
                'val_loss': avg_val_loss,
                'model_type': model_type
            }, save_path)
            if verbose:
                print(f"最佳模型已保存到: {save_path} (验证准确率: {avg_val_acc:.2f}%)")
        
        if verbose:
            print(f'Epoch {epoch+1}/{num_epochs}: '
                  f'Train Loss: {avg_train_loss:.4f}, '
                  f'Train Acc: {avg_train_acc:.2f}%, '
                  f'Val Loss: {avg_val_loss:.4f}, '
                  f'Val Acc: {avg_val_acc:.2f}%, '
                  f'LR: {current_lr:.6f}, '
                  f'Time: {history["epoch_times"][-1]:.2f}s')
        
        # 早停检查
        if epoch > 10 and avg_val_loss > max(history['val_loss'][-5:-1]):
            if verbose:
                print(f"验证损失连续上升，提前停止训练")
            break
    
    return history


def evaluate_model(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    criterion: nn.Module = nn.CrossEntropyLoss(),
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    model_type: str = 'linear'
) -> Tuple[float, float]:
    """
    评估模型性能
    
    Args:
        model: 要评估的模型
        test_loader: 测试数据加载器
        criterion: 损失函数
        device: 设备
        model_type: 模型类型
    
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
            
            # 根据模型类型处理输入
            if model_type == 'linear' or model_type == 'fc':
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


def get_detailed_evaluation(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    class_names: List[str],
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    model_type: str = 'linear'
) -> Dict[str, Any]:
    """
    获取详细的评估结果
    
    Args:
        model: 要评估的模型
        test_loader: 测试数据加载器
        class_names: 类别名称列表
        device: 设备
        model_type: 模型类型
    
    Returns:
        包含详细评估结果的字典
    """
    model.eval()
    all_predictions = []
    all_targets = []
    all_probabilities = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            # 根据模型类型处理输入
            if model_type == 'linear' or model_type == 'fc':
                if inputs.dim() == 4:
                    inputs = inputs.view(inputs.size(0), -1)
            
            outputs = model(inputs)
            probabilities = torch.softmax(outputs, dim=1)
            
            _, predicted = outputs.max(1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    # 转换为numpy数组
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_probabilities = np.array(all_probabilities)
    
    # 计算混淆矩阵
    cm = confusion_matrix(all_targets, all_predictions)
    
    # 计算分类报告
    report = classification_report(
        all_targets, all_predictions, 
        target_names=class_names, 
        output_dict=True
    )
    
    # 计算总体准确率
    accuracy = 100. * np.sum(all_predictions == all_targets) / len(all_targets)
    
    # 计算每个类别的准确率
    class_accuracies = {}
    for i, class_name in enumerate(class_names):
        class_mask = all_targets == i
        if np.sum(class_mask) > 0:
            class_acc = 100. * np.sum(all_predictions[class_mask] == i) / np.sum(class_mask)
            class_accuracies[class_name] = class_acc
    
    results = {
        'accuracy': accuracy,
        'predictions': all_predictions,
        'targets': all_targets,
        'probabilities': all_probabilities,
        'confusion_matrix': cm,
        'classification_report': report,
        'class_accuracies': class_accuracies,
        'num_samples': len(all_targets)
    }
    
    return results


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    title: str = '训练历史'
) -> None:
    """
    绘制训练历史图表
    
    Args:
        history: 训练历史记录
        save_path: 保存图像的路径（可选）
        title: 图表标题
    """
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 损失曲线
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='训练损失')
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='验证损失')
    axes[0, 0].set_xlabel('轮次')
    axes[0, 0].set_ylabel('损失')
    axes[0, 0].set_title('训练和验证损失')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 准确率曲线
    axes[0, 1].plot(epochs, history['train_acc'], 'b-', label='训练准确率')
    axes[0, 1].plot(epochs, history['val_acc'], 'r-', label='验证准确率')
    axes[0, 1].set_xlabel('轮次')
    axes[0, 1].set_ylabel('准确率 (%)')
    axes[0, 1].set_title('训练和验证准确率')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 学习率曲线
    axes[1, 0].plot(epochs, history['learning_rate'], 'g-')
    axes[1, 0].set_xlabel('轮次')
    axes[1, 0].set_ylabel('学习率')
    axes[1, 0].set_title('学习率变化')
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 训练时间
    axes[1, 1].plot(epochs, history['epoch_times'], 'purple-')
    axes[1, 1].set_xlabel('轮次')
    axes[1, 1].set_ylabel('时间 (秒)')
    axes[1, 1].set_title('每轮训练时间')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"训练历史图表已保存到: {save_path}")
    
    plt.show()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    title: str = '混淆矩阵'
) -> None:
    """
    绘制混淆矩阵
    
    Args:
        cm: 混淆矩阵
        class_names: 类别名称列表
        save_path: 保存图像的路径（可选）
        title: 图表标题
    """
    plt.figure(figsize=(10, 8))
    
    # 使用seaborn绘制热图
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': '样本数量'}
    )
    
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title(title)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"混淆矩阵已保存到: {save_path}")
    
    plt.show()


def plot_class_accuracies(
    class_accuracies: Dict[str, float],
    save_path: Optional[str] = None,
    title: str = '类别准确率'
) -> None:
    """
    绘制每个类别的准确率
    
    Args:
        class_accuracies: 类别准确率字典
        save_path: 保存图像的路径（可选）
        title: 图表标题
    """
    classes = list(class_accuracies.keys())
    accuracies = list(class_accuracies.values())
    
    # 按准确率排序
    sorted_indices = np.argsort(accuracies)
    classes = [classes[i] for i in sorted_indices]
    accuracies = [accuracies[i] for i in sorted_indices]
    
    plt.figure(figsize=(12, 6))
    bars = plt.barh(classes, accuracies, color='skyblue')
    
    # 添加数值标签
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{acc:.1f}%', va='center')
    
    plt.xlabel('准确率 (%)')
    plt.title(title)
    plt.xlim(0, 100)
    plt.grid(True, alpha=0.3, axis='x')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"类别准确率图表已保存到: {save_path}")
    
    plt.show()


def save_results(
    results: Dict[str, Any],
    file_path: str
) -> None:
    """
    保存评估结果到JSON文件
    
    Args:
        results: 评估结果字典
        file_path: 保存路径
    """
    # 转换numpy数组为列表
    results_to_save = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            results_to_save[key] = value.tolist()
        elif isinstance(value, dict):
            # 递归处理嵌套字典
            results_to_save[key] = {}
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, np.ndarray):
                    results_to_save[key][sub_key] = sub_value.tolist()
                else:
                    results_to_save[key][sub_key] = sub_value
        else:
            results_to_save[key] = value
    
    # 确保目录存在
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # 保存到JSON文件
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(results_to_save, f, indent=2, ensure_ascii=False)
    
    print(f"评估结果已保存到: {file_path}")


def compare_models(
    model_results: Dict[str, Dict[str, Any]],
    save_path: Optional[str] = None,
    title: str = '模型比较'
) -> None:
    """
    比较多个模型的性能
    
    Args:
        model_results: 模型结果字典 {模型名称: 结果字典}
        save_path: 保存图像的路径（可选）
        title: 图表标题
    """
    model_names = list(model_results.keys())
    accuracies = [results['accuracy'] for results in model_results.values()]
    num_params = [results.get('num_params', 0) for results in model_results.values()]
    
    # 创建图表
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 准确率比较
    bars1 = axes[0].bar(model_names, accuracies, color=['skyblue', 'lightgreen', 'salmon'])
    axes[0].set_xlabel('模型')
    axes[0].set_ylabel('准确率 (%)')
    axes[0].set_title('模型准确率比较')
    axes[0].set_ylim(0, 100)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # 添加准确率数值标签
    for bar, acc in zip(bars1, accuracies):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{acc:.1f}%', ha='center', va='bottom')
    
    # 参数数量比较
    bars2 = axes[1].bar(model_names, num_params, color=['skyblue', 'lightgreen', 'salmon'])
    axes[1].set_xlabel('模型')
    axes[1].set_ylabel('参数数量')
    axes[1].set_title('模型参数数量比较')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # 添加参数数量标签（以千或百万为单位）
    for bar, params in zip(bars2, num_params):
        if params >= 1_000_000:
            label = f'{params/1_000_000:.1f}M'
        elif params >= 1_000:
            label = f'{params/1_000:.1f}K'
        else:
            label = f'{params}'
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + params*0.01,
                    label, ha='center', va='bottom')
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"模型比较图表已保存到: {save_path}")
    
    plt.show()


def print_evaluation_summary(results: Dict[str, Any]) -> None:
    """
    打印评估结果摘要
    
    Args:
        results: 评估结果字典
    """
    print("=" * 60)
    print("评估结果摘要")
    print("=" * 60)
    print(f"总体准确率: {results['accuracy']:.2f}%")
    print(f"样本数量: {results['num_samples']}")
    
    print("\n类别准确率:")
    for class_name, acc in results['class_accuracies'].items():
        print(f"  {class_name}: {acc:.1f}%")
    
    print("\n分类报告:")
    report = results['classification_report']
    print(f"  精确率 (Precision): {report['weighted avg']['precision']:.3f}")
    print(f"  召回率 (Recall): {report['weighted avg']['recall']:.3f}")
    print(f"  F1分数: {report['weighted avg']['f1-score']:.3f}")
    print("=" * 60)


if __name__ == "__main__":
    # 测试训练评估模块
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    print("训练评估模块测试")
    print("=" * 60)
    
    # 创建示例历史数据
    example_history = {
        'train_loss': [2.5, 1.8, 1.2, 0.9, 0.7],
        'train_acc': [35.2, 48.6, 62.3, 71.8, 78.5],
        'val_loss': [2.6, 1.9, 1.3, 1.0, 0.8],
        'val_acc': [33.8, 46.2, 60.1, 69.5, 76.3],
        'learning_rate': [0.001, 0.001, 0.001, 0.0005, 0.0005],
        'epoch_times': [45.2, 44.8, 45.1, 44.9, 45.0]
    }
    
    print("示例训练历史:")
    for epoch in range(len(example_history['train_loss'])):
        print(f"  轮次 {epoch+1}: "
              f"训练损失={example_history['train_loss'][epoch]:.3f}, "
              f"训练准确率={example_history['train_acc'][epoch]:.1f}%")
    
    # 测试模型比较
    example_model_results = {
        '线性分类器': {'accuracy': 42.5, 'num_params': 30730},
        '全连接网络': {'accuracy': 68.3, 'num_params': 1858560},
        '卷积神经网络': {'accuracy': 82.7, 'num_params': 1234567}
    }
    
    print("\n示例模型比较:")
    for model_name, results in example_model_results.items():
        print(f"  {model_name}: 准确率={results['accuracy']:.1f}%, "
              f"参数数量={results['num_params']:,}")
    
    print("\n训练评估模块测试完成！")