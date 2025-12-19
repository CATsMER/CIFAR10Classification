#!/usr/bin/env python3
"""
CIFAR-10图像分类主程序
实现三种不同的分类模型并进行比较：
1. 线性分类器
2. 全连接神经网络
3. 卷积神经网络（CNN）
"""

import argparse
import sys
import os
import time
from datetime import datetime

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.optim as optim

# 导入项目模块
from data_loader import get_cifar10_data, get_class_names, visualize_samples
from linear_classifier import LinearClassifier, create_linear_classifier
from fully_connected import FullyConnectedNet, create_fully_connected_net
from cnn_model import ConvNet, create_cnn_model
from train_evaluate import (
    train_model, evaluate_model, get_detailed_evaluation,
    plot_training_history, plot_confusion_matrix, plot_class_accuracies,
    compare_models, save_results, print_evaluation_summary
)
from utils import (
    set_random_seed, get_device, count_parameters,
    create_results_directory, save_experiment_config,
    print_experiment_header, print_experiment_footer,
    visualize_predictions
)


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='CIFAR-10图像分类实验')
    
    # 实验设置
    parser.add_argument('--experiment_name', type=str, default='CIFAR10_Classification',
                       help='实验名称')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    parser.add_argument('--use_gpu', action='store_true',
                       help='使用GPU（如果可用）')
    
    # 数据设置
    parser.add_argument('--batch_size', type=int, default=64,
                       help='批量大小')
    parser.add_argument('--data_dir', type=str, default='./data',
                       help='数据保存目录')
    parser.add_argument('--augment', action='store_true',
                       help='使用数据增强')
    
    # 训练设置
    parser.add_argument('--num_epochs', type=int, default=20,
                       help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='学习率')
    
    # 模型选择
    parser.add_argument('--run_linear', action='store_true',
                       help='运行线性分类器实验')
    parser.add_argument('--run_fc', action='store_true',
                       help='运行全连接网络实验')
    parser.add_argument('--run_cnn', action='store_true',
                       help='运行卷积神经网络实验')
    parser.add_argument('--run_all', action='store_true',
                       help='运行所有模型实验')
    
    # 输出设置
    parser.add_argument('--results_dir', type=str, default='./results',
                       help='结果保存目录')
    parser.add_argument('--verbose', action='store_true',
                       help='详细输出模式')
    parser.add_argument('--visualize', action='store_true',
                       help='可视化结果')
    
    return parser.parse_args()


def run_linear_classifier_experiment(args, train_loader, val_loader, test_loader, device, results_dir):
    """运行线性分类器实验"""
    print("\n" + "="*60)
    print("线性分类器实验")
    print("="*60)
    
    # 创建模型
    model, criterion, optimizer = create_linear_classifier(
        learning_rate=args.learning_rate
    )
    
    print(f"模型参数数量: {count_parameters(model):,}")
    
    # 训练模型
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        device=device,
        verbose=args.verbose,
        model_type='linear',
        save_best=True,
        save_path=os.path.join(results_dir['models'], 'linear_classifier_best.pth')
    )
    
    # 评估模型
    test_loss, test_acc = evaluate_model(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        device=device,
        model_type='linear'
    )
    
    print(f"\n测试结果:")
    print(f"  测试损失: {test_loss:.4f}")
    print(f"  测试准确率: {test_acc:.2f}%")
    
    # 获取详细评估结果
    class_names = get_class_names()
    detailed_results = get_detailed_evaluation(
        model=model,
        test_loader=test_loader,
        class_names=class_names,
        device=device,
        model_type='linear'
    )
    
    # 保存结果
    results_path = os.path.join(results_dir['results'], 'linear_classifier_results.json')
    save_results(detailed_results, results_path)
    
    # 可视化
    if args.visualize:
        # 训练历史
        plot_training_history(
            history,
            save_path=os.path.join(results_dir['plots'], 'linear_training_history.png'),
            title='线性分类器训练历史'
        )
        
        # 混淆矩阵
        plot_confusion_matrix(
            detailed_results['confusion_matrix'],
            class_names,
            save_path=os.path.join(results_dir['plots'], 'linear_confusion_matrix.png'),
            title='线性分类器混淆矩阵'
        )
        
        # 类别准确率
        plot_class_accuracies(
            detailed_results['class_accuracies'],
            save_path=os.path.join(results_dir['plots'], 'linear_class_accuracies.png'),
            title='线性分类器类别准确率'
        )
        
        # 预测可视化
        visualize_predictions(
            model=model,
            data_loader=test_loader,
            class_names=class_names,
            num_samples=12,
            device=device,
            model_type='linear'
        )
    
    return {
        'model': '线性分类器',
        'accuracy': test_acc,
        'num_params': count_parameters(model),
        'history': history,
        'detailed_results': detailed_results
    }


def run_fully_connected_experiment(args, train_loader, val_loader, test_loader, device, results_dir):
    """运行全连接网络实验"""
    print("\n" + "="*60)
    print("全连接神经网络实验")
    print("="*60)
    
    # 创建模型
    model, criterion, optimizer = create_fully_connected_net(
        hidden_sizes=[512, 256],
        dropout_rate=0.3,
        use_batch_norm=True,
        learning_rate=args.learning_rate
    )
    
    print(f"模型参数数量: {count_parameters(model):,}")
    
    # 训练模型
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        device=device,
        verbose=args.verbose,
        model_type='fc',
        save_best=True,
        save_path=os.path.join(results_dir['models'], 'fully_connected_best.pth')
    )
    
    # 评估模型
    test_loss, test_acc = evaluate_model(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        device=device,
        model_type='fc'
    )
    
    print(f"\n测试结果:")
    print(f"  测试损失: {test_loss:.4f}")
    print(f"  测试准确率: {test_acc:.2f}%")
    
    # 获取详细评估结果
    class_names = get_class_names()
    detailed_results = get_detailed_evaluation(
        model=model,
        test_loader=test_loader,
        class_names=class_names,
        device=device,
        model_type='fc'
    )
    
    # 保存结果
    results_path = os.path.join(results_dir['results'], 'fully_connected_results.json')
    save_results(detailed_results, results_path)
    
    # 可视化
    if args.visualize:
        # 训练历史
        plot_training_history(
            history,
            save_path=os.path.join(results_dir['plots'], 'fc_training_history.png'),
            title='全连接网络训练历史'
        )
        
        # 混淆矩阵
        plot_confusion_matrix(
            detailed_results['confusion_matrix'],
            class_names,
            save_path=os.path.join(results_dir['plots'], 'fc_confusion_matrix.png'),
            title='全连接网络混淆矩阵'
        )
        
        # 类别准确率
        plot_class_accuracies(
            detailed_results['class_accuracies'],
            save_path=os.path.join(results_dir['plots'], 'fc_class_accuracies.png'),
            title='全连接网络类别准确率'
        )
        
        # 预测可视化
        visualize_predictions(
            model=model,
            data_loader=test_loader,
            class_names=class_names,
            num_samples=12,
            device=device,
            model_type='fc'
        )
    
    return {
        'model': '全连接网络',
        'accuracy': test_acc,
        'num_params': count_parameters(model),
        'history': history,
        'detailed_results': detailed_results
    }


def run_cnn_experiment(args, train_loader, val_loader, test_loader, device, results_dir):
    """运行卷积神经网络实验"""
    print("\n" + "="*60)
    print("卷积神经网络实验")
    print("="*60)
    
    # 创建模型
    model, criterion, optimizer = create_cnn_model(
        dropout_rate=0.3,
        use_batch_norm=True,
        learning_rate=args.learning_rate
    )
    
    print(f"模型参数数量: {count_parameters(model):,}")
    
    # 训练模型（CNN需要更多轮次）
    cnn_epochs = max(args.num_epochs, 30)  # 至少30轮
    
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        learning_rate=args.learning_rate,
        num_epochs=cnn_epochs,
        device=device,
        verbose=args.verbose,
        model_type='cnn',
        save_best=True,
        save_path=os.path.join(results_dir['models'], 'cnn_best.pth')
    )
    
    # 评估模型
    test_loss, test_acc = evaluate_model(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        device=device,
        model_type='cnn'
    )
    
    print(f"\n测试结果:")
    print(f"  测试损失: {test_loss:.4f}")
    print(f"  测试准确率: {test_acc:.2f}%")
    
    # 获取详细评估结果
    class_names = get_class_names()
    detailed_results = get_detailed_evaluation(
        model=model,
        test_loader=test_loader,
        class_names=class_names,
        device=device,
        model_type='cnn'
    )
    
    # 保存结果
    results_path = os.path.join(results_dir['results'], 'cnn_results.json')
    save_results(detailed_results, results_path)
    
    # 可视化
    if args.visualize:
        # 训练历史
        plot_training_history(
            history,
            save_path=os.path.join(results_dir['plots'], 'cnn_training_history.png'),
            title='卷积神经网络训练历史'
        )
        
        # 混淆矩阵
        plot_confusion_matrix(
            detailed_results['confusion_matrix'],
            class_names,
            save_path=os.path.join(results_dir['plots'], 'cnn_confusion_matrix.png'),
            title='卷积神经网络混淆矩阵'
        )
        
        # 类别准确率
        plot_class_accuracies(
            detailed_results['class_accuracies'],
            save_path=os.path.join(results_dir['plots'], 'cnn_class_accuracies.png'),
            title='卷积神经网络类别准确率'
        )
        
        # 预测可视化
        visualize_predictions(
            model=model,
            data_loader=test_loader,
            class_names=class_names,
            num_samples=12,
            device=device,
            model_type='cnn'
        )
    
    return {
        'model': '卷积神经网络',
        'accuracy': test_acc,
        'num_params': count_parameters(model),
        'history': history,
        'detailed_results': detailed_results
    }


def compare_all_models(model_results, results_dir):
    """比较所有模型的结果"""
    print("\n" + "="*60)
    print("模型比较")
    print("="*60)
    
    # 准备比较数据
    comparison_data = {}
    for result in model_results:
        model_name = result['model']
        comparison_data[model_name] = {
            'accuracy': result['accuracy'],
            'num_params': result['num_params']
        }
    
    # 打印比较结果
    print("\n模型性能比较:")
    print("-" * 40)
    print(f"{'模型':<20} {'准确率':<10} {'参数数量':<15}")
    print("-" * 40)
    
    for model_name, data in comparison_data.items():
        print(f"{model_name:<20} {data['accuracy']:<10.2f}% {data['num_params']:<15,}")
    
    print("-" * 40)
    
    # 可视化比较
    compare_models(
        comparison_data,
        save_path=os.path.join(results_dir['plots'], 'model_comparison.png'),
        title='CIFAR-10分类模型比较'
    )
    
    # 保存比较结果
    comparison_path = os.path.join(results_dir['results'], 'model_comparison.json')
    with open(comparison_path, 'w', encoding='utf-8') as f:
        import json
        json.dump(comparison_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n模型比较结果已保存到: {comparison_path}")


def main():
    """主函数"""
    # 解析参数
    args = parse_arguments()
    
    # 设置随机种子
    set_random_seed(args.seed)
    
    # 获取设备
    device = get_device(args.use_gpu)
    
    # 创建结果目录
    results_dir = create_results_directory(args.results_dir)
    
    # 保存实验配置
    config = vars(args)
    config['device'] = str(device)
    config['start_time'] = datetime.now().isoformat()
    
    config_path = os.path.join(results_dir['results'], 'experiment_config.json')
    save_experiment_config(config, config_path)
    
    # 打印实验标题
    print_experiment_header(args.experiment_name)
    
    start_time = time.time()
    
    try:
        # 加载数据
        print("\n加载CIFAR-10数据集...")
        train_loader, val_loader, test_loader = get_cifar10_data(
            batch_size=args.batch_size,
            data_dir=args.data_dir,
            download=True,
            augment=args.augment
        )
        
        # 可视化样本（可选）
        if args.visualize:
            visualize_samples(
                train_loader,
                num_samples=10,
                save_path=os.path.join(results_dir['plots'], 'cifar10_samples.png')
            )
        
        # 确定要运行的实验
        run_experiments = []
        if args.run_all:
            run_experiments = ['linear', 'fc', 'cnn']
        else:
            if args.run_linear:
                run_experiments.append('linear')
            if args.run_fc:
                run_experiments.append('fc')
            if args.run_cnn:
                run_experiments.append('cnn')
        
        # 如果没有指定任何实验，运行所有
        if not run_experiments:
            run_experiments = ['linear', 'fc', 'cnn']
            print("未指定具体模型，将运行所有三种模型实验")
        
        # 运行实验
        all_results = []
        
        if 'linear' in run_experiments:
            linear_result = run_linear_classifier_experiment(
                args, train_loader, val_loader, test_loader, device, results_dir
            )
            all_results.append(linear_result)
        
        if 'fc' in run_experiments:
            fc_result = run_fully_connected_experiment(
                args, train_loader, val_loader, test_loader, device, results_dir
            )
            all_results.append(fc_result)
        
        if 'cnn' in run_experiments:
            cnn_result = run_cnn_experiment(
                args, train_loader, val_loader, test_loader, device, results_dir
            )
            all_results.append(cnn_result)
        
        # 比较所有模型
        if len(all_results) > 1:
            compare_all_models(all_results, results_dir)
        
        # 打印每个模型的详细摘要
        print("\n" + "="*60)
        print("各模型详细结果摘要")
        print("="*60)
        
        for result in all_results:
            print(f"\n{result['model']}:")
            print_evaluation_summary(result['detailed_results'])
        
        # 实验成功完成
        total_time = time.time() - start_time
        print_experiment_footer(args.experiment_name, total_time)
        
        print(f"\n所有实验已完成!")
        print(f"结果保存在: {args.results_dir}")
        print(f"模型保存在: {results_dir['models']}")
        print(f"图表保存在: {results_dir['plots']}")
        print(f"详细结果保存在: {results_dir['results']}")
        
    except Exception as e:
        print(f"\n实验出错: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    # 运行主程序
    exit_code = main()
    sys.exit(exit_code)