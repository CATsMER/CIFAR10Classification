"""
CIFAR-10 数据加载和预处理模块
提供数据下载、预处理和数据加载器创建功能
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional


def get_cifar10_data(
    batch_size: int = 64,
    data_dir: str = './data',
    download: bool = True,
    augment: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    下载并加载CIFAR-10数据集
    
    Args:
        batch_size: 批量大小
        data_dir: 数据保存目录
        download: 是否下载数据
        augment: 是否使用数据增强（仅对训练集）
    
    Returns:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        test_loader: 测试数据加载器
    """
    
    # 定义数据预处理
    # CIFAR-10数据集的均值和标准差
    mean = [0.4914, 0.4822, 0.4465]
    std = [0.2470, 0.2435, 0.2616]
    
    # 基础变换：转换为张量并归一化
    transform_base = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    # 训练集数据增强
    if augment:
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    else:
        transform_train = transform_base
    
    # 测试集变换（无数据增强）
    transform_test = transform_base
    
    # 下载训练集
    train_val_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=download,
        transform=transform_train
    )
    
    # 分割训练集和验证集（80%训练，20%验证）
    train_size = int(0.8 * len(train_val_dataset))
    val_size = len(train_val_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_val_dataset, [train_size, val_size]
    )
    
    # 下载测试集
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=download,
        transform=transform_test
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    
    return train_loader, val_loader, test_loader


def flatten_data_for_linear(data_loader: DataLoader) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    将图像数据展平为向量，用于线性分类器和全连接网络
    
    Args:
        data_loader: 数据加载器
    
    Returns:
        flattened_data: 展平后的数据 (n_samples, 3072)
        labels: 对应的标签 (n_samples,)
    """
    all_data = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            # 展平图像: (batch_size, 3, 32, 32) -> (batch_size, 3072)
            flattened = images.view(images.size(0), -1)
            all_data.append(flattened)
            all_labels.append(labels)
    
    # 合并所有批次
    flattened_data = torch.cat(all_data, dim=0)
    labels = torch.cat(all_labels, dim=0)
    
    return flattened_data, labels


def get_class_names() -> list:
    """
    获取CIFAR-10类别名称
    
    Returns:
        10个类别的名称列表
    """
    return ['airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck']


def visualize_samples(
    data_loader: DataLoader,
    num_samples: int = 10,
    save_path: Optional[str] = None
) -> None:
    """
    可视化数据样本
    
    Args:
        data_loader: 数据加载器
        num_samples: 要显示的样本数量
        save_path: 保存图像的路径（可选）
    """
    # 获取一批数据
    images, labels = next(iter(data_loader))
    
    # 获取类别名称
    class_names = get_class_names()
    
    # 反归一化以显示原始图像
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
    
    # 创建子图
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.ravel()
    
    for i in range(min(num_samples, len(images))):
        # 反归一化
        img = images[i] * std + mean
        img = img.numpy().transpose(1, 2, 0)
        img = np.clip(img, 0, 1)
        
        # 显示图像
        axes[i].imshow(img)
        axes[i].set_title(f'{class_names[labels[i]]}')
        axes[i].axis('off')
    
    plt.suptitle('CIFAR-10 样本图像', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"图像已保存到: {save_path}")
    
    plt.show()


def get_data_statistics(data_loader: DataLoader) -> dict:
    """
    计算数据集的统计信息
    
    Args:
        data_loader: 数据加载器
    
    Returns:
        包含统计信息的字典
    """
    all_images = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            all_images.append(images)
            all_labels.append(labels)
    
    all_images = torch.cat(all_images, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    # 计算统计信息
    stats = {
        'num_samples': len(all_images),
        'image_shape': all_images[0].shape,
        'mean': all_images.mean(dim=[0, 2, 3]).tolist(),
        'std': all_images.std(dim=[0, 2, 3]).tolist(),
        'class_distribution': torch.bincount(all_labels).tolist()
    }
    
    return stats


def print_data_info(train_loader: DataLoader, val_loader: DataLoader, test_loader: DataLoader) -> None:
    """
    打印数据集信息
    
    Args:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        test_loader: 测试数据加载器
    """
    print("=" * 60)
    print("CIFAR-10 数据集信息")
    print("=" * 60)
    
    # 训练集信息
    train_stats = get_data_statistics(train_loader)
    print(f"\n训练集:")
    print(f"  样本数量: {train_stats['num_samples']}")
    print(f"  图像形状: {train_stats['image_shape']}")
    print(f"  均值: {[f'{x:.4f}' for x in train_stats['mean']]}")
    print(f"  标准差: {[f'{x:.4f}' for x in train_stats['std']]}")
    print(f"  类别分布: {train_stats['class_distribution']}")
    
    # 验证集信息
    val_stats = get_data_statistics(val_loader)
    print(f"\n验证集:")
    print(f"  样本数量: {val_stats['num_samples']}")
    
    # 测试集信息
    test_stats = get_data_statistics(test_loader)
    print(f"\n测试集:")
    print(f"  样本数量: {test_stats['num_samples']}")
    
    # 类别名称
    class_names = get_class_names()
    print(f"\n类别名称: {class_names}")
    print("=" * 60)


if __name__ == "__main__":
    # 测试数据加载器
    train_loader, val_loader, test_loader = get_cifar10_data(
        batch_size=32,
        data_dir='./data',
        download=True,
        augment=True
    )
    
    # 打印数据集信息
    print_data_info(train_loader, val_loader, test_loader)
    
    # 可视化样本
    visualize_samples(train_loader, num_samples=10, save_path='./cifar10_samples.png')
    
    # 测试展平功能
    flattened_train, train_labels = flatten_data_for_linear(train_loader)
    print(f"\n展平后的训练数据形状: {flattened_train.shape}")
    print(f"训练标签形状: {train_labels.shape}")