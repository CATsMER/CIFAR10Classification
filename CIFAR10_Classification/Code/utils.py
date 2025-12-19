"""
工具函数模块
提供各种辅助功能，包括模型保存/加载、可视化、配置管理等
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any, Union
import json
import os
import time
import random
from datetime import datetime
import warnings


def set_random_seed(seed: int = 42):
    """
    设置随机种子以确保可重复性
    
    Args:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"随机种子已设置为: {seed}")


def get_device(use_gpu: bool = True) -> torch.device:
    """
    获取可用的设备（GPU或CPU）
    
    Args:
        use_gpu: 是否尝试使用GPU
    
    Returns:
        设备对象
    """
    if use_gpu and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = torch.device('cpu')
        print("使用CPU")
    
    return device


def count_parameters(model: nn.Module) -> int:
    """
    计算模型参数数量
    
    Args:
        model: PyTorch模型
    
    Returns:
        参数总数
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model: nn.Module, input_shape: Tuple[int, ...] = (1, 3, 32, 32)):
    """
    打印模型摘要
    
    Args:
        model: PyTorch模型
        input_shape: 输入形状（用于计算各层输出形状）
    """
    try:
        from torchsummary import summary
        summary(model, input_shape)
    except ImportError:
        print("torchsummary未安装，使用简单摘要")
        print(f"模型类型: {model.__class__.__name__}")
        print(f"参数数量: {count_parameters(model):,}")
        
        # 打印各层信息
        print("\n层结构:")
        for name, module in model.named_children():
            num_params = sum(p.numel() for p in module.parameters())
            print(f"  {name}: {module.__class__.__name__}, 参数: {num_params:,}")


def save_model(
    model: nn.Module,
    path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    val_acc: Optional[float] = None,
    additional_info: Optional[Dict] = None
):
    """
    保存模型检查点
    
    Args:
        model: 要保存的模型
        path: 保存路径
        optimizer: 优化器状态（可选）
        epoch: 当前训练轮次（可选）
        val_acc: 验证准确率（可选）
        additional_info: 额外信息（可选）
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_class': model.__class__.__name__,
        'timestamp': datetime.now().isoformat()
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    if epoch is not None:
        checkpoint['epoch'] = epoch
    
    if val_acc is not None:
        checkpoint['val_acc'] = val_acc
    
    if additional_info is not None:
        checkpoint.update(additional_info)
    
    torch.save(checkpoint, path)
    print(f"模型已保存到: {path}")
    
    # 同时保存JSON格式的元数据
    metadata_path = path.replace('.pth', '_metadata.json').replace('.pt', '_metadata.json')
    metadata = {k: v for k, v in checkpoint.items() if k != 'model_state_dict' and k != 'optimizer_state_dict'}
    
    # 转换不可JSON序列化的对象
    for key, value in metadata.items():
        if isinstance(value, datetime):
            metadata[key] = value.isoformat()
    
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    print(f"模型元数据已保存到: {metadata_path}")


def load_model(
    path: str,
    model_class: Optional[nn.Module] = None,
    device: str = 'cpu'
) -> Tuple[nn.Module, Dict]:
    """
    加载模型检查点
    
    Args:
        path: 模型文件路径
        model_class: 模型类（如果为None，则从检查点获取类名）
        device: 加载设备
    
    Returns:
        (加载的模型, 检查点信息)
    """
    checkpoint = torch.load(path, map_location=device)
    
    if model_class is None:
        # 这里需要根据实际情况实现模型类的动态加载
        # 简化版本：返回检查点，让调用者处理模型创建
        warnings.warn("未提供model_class，返回检查点字典")
        return None, checkpoint
    
    # 创建模型实例
    model = model_class()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"模型已从 {path} 加载")
    if 'val_acc' in checkpoint:
        print(f"验证准确率: {checkpoint['val_acc']:.2f}%")
    if 'epoch' in checkpoint:
        print(f"训练轮次: {checkpoint['epoch']}")
    
    return model, checkpoint


def visualize_predictions(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    class_names: List[str],
    num_samples: int = 12,
    device: str = 'cpu',
    model_type: str = 'linear'
) -> None:
    """
    可视化模型预测结果
    
    Args:
        model: 训练好的模型
        data_loader: 数据加载器
        class_names: 类别名称列表
        num_samples: 要可视化的样本数量
        device: 设备
        model_type: 模型类型
    """
    model.eval()
    
    # 获取一批数据
    images, labels = next(iter(data_loader))
    images = images[:num_samples]
    labels = labels[:num_samples]
    
    # 将数据移动到设备
    images = images.to(device)
    
    # 根据模型类型处理输入
    if model_type == 'linear' or model_type == 'fc':
        if images.dim() == 4:
            inputs = images.view(images.size(0), -1)
        else:
            inputs = images
    else:
        inputs = images
    
    # 预测
    with torch.no_grad():
        outputs = model(inputs)
        probabilities = torch.softmax(outputs, dim=1)
        _, predictions = outputs.max(1)
    
    # 反归一化图像（假设使用CIFAR-10的均值和标准差）
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
    
    # 创建子图
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    axes = axes.ravel()
    
    for i in range(min(num_samples, len(images))):
        # 反归一化
        img = images[i].cpu() * std + mean
        img = img.numpy().transpose(1, 2, 0)
        img = np.clip(img, 0, 1)
        
        # 显示图像
        axes[i].imshow(img)
        
        # 获取预测信息
        true_label = class_names[labels[i]]
        pred_label = class_names[predictions[i]]
        confidence = probabilities[i][predictions[i]].item() * 100
        
        # 设置标题颜色（正确为绿色，错误为红色）
        color = 'green' if predictions[i] == labels[i] else 'red'
        
        axes[i].set_title(f'真实: {true_label}\n预测: {pred_label}\n置信度: {confidence:.1f}%', 
                         color=color, fontsize=10)
        axes[i].axis('off')
    
    plt.suptitle('模型预测结果可视化', fontsize=16)
    plt.tight_layout()
    plt.show()


def plot_feature_maps(
    feature_maps: Dict[str, torch.Tensor],
    layer_name: str = 'conv1_out',
    num_maps: int = 16,
    save_path: Optional[str] = None
) -> None:
    """
    可视化特征图
    
    Args:
        feature_maps: 特征图字典
        layer_name: 要可视化的层名称
        num_maps: 要显示的特征图数量
        save_path: 保存图像的路径（可选）
    """
    if layer_name not in feature_maps:
        print(f"错误: 未找到层 '{layer_name}'")
        available_layers = list(feature_maps.keys())
        print(f"可用层: {available_layers}")
        return
    
    maps = feature_maps[layer_name]
    
    # 获取特征图数量
    num_channels = maps.size(1)
    num_maps = min(num_maps, num_channels)
    
    # 创建子图
    fig, axes = plt.subplots(4, 4, figsize=(12, 10))
    axes = axes.ravel()
    
    for i in range(num_maps):
        # 获取第i个特征图
        feature_map = maps[0, i].cpu().numpy()
        
        # 归一化到0-1范围
        feature_map = (feature_map - feature_map.min()) / (feature_map.max() - feature_map.min() + 1e-8)
        
        # 显示特征图
        axes[i].imshow(feature_map, cmap='viridis')
        axes[i].set_title(f'通道 {i}')
        axes[i].axis('off')
    
    # 隐藏多余的子图
    for i in range(num_maps, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(f'特征图可视化: {layer_name}', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"特征图已保存到: {save_path}")
    
    plt.show()


def create_results_directory(base_dir: str = './results') -> Dict[str, str]:
    """
    创建结果目录结构
    
    Args:
        base_dir: 基础目录
    
    Returns:
        目录路径字典
    """
    directories = {
        'base': base_dir,
        'models': os.path.join(base_dir, 'models'),
        'plots': os.path.join(base_dir, 'plots'),
        'logs': os.path.join(base_dir, 'logs'),
        'results': os.path.join(base_dir, 'results'),
        'checkpoints': os.path.join(base_dir, 'checkpoints')
    }
    
    # 创建所有目录
    for dir_path in directories.values():
        os.makedirs(dir_path, exist_ok=True)
    
    print(f"结果目录结构已创建在: {base_dir}")
    
    return directories


def save_experiment_config(
    config: Dict[str, Any],
    file_path: str
) -> None:
    """
    保存实验配置
    
    Args:
        config: 配置字典
        file_path: 保存路径
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # 添加时间戳
    config['timestamp'] = datetime.now().isoformat()
    
    # 保存到JSON文件
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print(f"实验配置已保存到: {file_path}")


def load_experiment_config(file_path: str) -> Dict[str, Any]:
    """
    加载实验配置
    
    Args:
        file_path: 配置文件路径
    
    Returns:
        配置字典
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    print(f"实验配置已从 {file_path} 加载")
    return config


def calculate_inference_time(
    model: nn.Module,
    input_shape: Tuple[int, ...] = (1, 3, 32, 32),
    num_iterations: int = 100,
    device: str = 'cpu',
    model_type: str = 'linear'
) -> Dict[str, float]:
    """
    计算模型推理时间
    
    Args:
        model: 要测试的模型
        input_shape: 输入形状
        num_iterations: 迭代次数
        device: 设备
        model_type: 模型类型
    
    Returns:
        时间统计字典
    """
    model.eval()
    model.to(device)
    
    # 创建测试输入
    if model_type == 'linear' or model_type == 'fc':
        test_input = torch.randn(input_shape[0], 3*32*32).to(device)
    else:
        test_input = torch.randn(*input_shape).to(device)
    
    # 预热
    with torch.no_grad():
        for _ in range(10):
            _ = model(test_input)
    
    # 测量推理时间
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = model(test_input)
    
    # 同步GPU（如果使用）
    if device == 'cuda':
        torch.cuda.synchronize()
    
    total_time = time.time() - start_time
    avg_time = total_time / num_iterations
    
    results = {
        'total_time': total_time,
        'avg_time': avg_time,
        'fps': 1.0 / avg_time,
        'num_iterations': num_iterations,
        'device': device
    }
    
    print(f"推理时间统计:")
    print(f"  总时间: {total_time:.4f} 秒")
    print(f"  平均时间: {avg_time*1000:.2f} 毫秒")
    print(f"  FPS: {results['fps']:.2f}")
    
    return results


def print_experiment_header(experiment_name: str):
    """
    打印实验标题
    
    Args:
        experiment_name: 实验名称
    """
    print("=" * 70)
    print(f"实验: {experiment_name}")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)


def print_experiment_footer(experiment_name: str, total_time: float):
    """
    打印实验页脚
    
    Args:
        experiment_name: 实验名称
        total_time: 总耗时（秒）
    """
    print("=" * 70)
    print(f"实验完成: {experiment_name}")
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总耗时: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
    print("=" * 70)


if __name__ == "__main__":
    # 测试工具函数
    print("工具函数模块测试")
    print("=" * 60)
    
    # 测试随机种子设置
    set_random_seed(42)
    
    # 测试设备获取
    device = get_device(use_gpu=False)
    print(f"设备: {device}")
    
    # 测试目录创建
    dirs = create_results_directory('./test_results')
    print(f"创建的目录: {list(dirs.values())}")
    
    # 测试配置保存/加载
    test_config = {
        'experiment_name': '测试实验',
        'batch_size': 64,
        'learning_rate': 0.001,
        'num_epochs': 20
    }
    
    save_experiment_config(test_config, './test_results/config.json')
    loaded_config = load_experiment_config('./test_results/config.json')
    print(f"加载的配置: {loaded_config['experiment_name']}")
    
    # 测试时间测量
    print("\n工具函数模块测试完成！")