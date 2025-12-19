#!/usr/bin/env python3
"""
测试项目代码语法
"""

import ast
import os
import sys

def check_python_syntax(file_path):
    """检查Python文件语法"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        ast.parse(content)
        return True, "语法正确"
    except SyntaxError as e:
        return False, f"语法错误: {e}"
    except Exception as e:
        return False, f"读取错误: {e}"

def main():
    """主测试函数"""
    code_dir = "CIFAR10_Classification/Code"
    
    # 要检查的文件列表
    files_to_check = [
        "data_loader.py",
        "linear_classifier.py", 
        "fully_connected.py",
        "cnn_model.py",
        "train_evaluate.py",
        "utils.py",
        "main.py"
    ]
    
    print("=" * 60)
    print("CIFAR-10项目代码语法检查")
    print("=" * 60)
    
    all_passed = True
    
    for filename in files_to_check:
        filepath = os.path.join(code_dir, filename)
        if os.path.exists(filepath):
            passed, message = check_python_syntax(filepath)
            status = "PASS" if passed else "FAIL"
            print(f"{status:6} {filename:25} {message}")
            if not passed:
                all_passed = False
        else:
            print(f"FAIL   {filename:25} 文件不存在")
            all_passed = False
    
    print("=" * 60)
    
    # 检查项目结构
    print("\n项目结构检查:")
    print("-" * 40)
    
    required_dirs = ["CIFAR10_Classification", "CIFAR10_Classification/Code"]
    required_files = [
        "CIFAR10_Classification/README.md",
        "CIFAR10_Classification/Code/requirements.txt",
        "CIFAR10_Classification/Code/__init__.py"
    ]
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"[OK] 目录存在: {dir_path}")
        else:
            print(f"[FAIL] 目录缺失: {dir_path}")
            all_passed = False
    
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"[OK] 文件存在: {file_path}")
        else:
            print(f"[FAIL] 文件缺失: {file_path}")
            all_passed = False
    
    print("-" * 40)
    
    # 检查README内容
    readme_path = "CIFAR10_Classification/README.md"
    if os.path.exists(readme_path):
        with open(readme_path, 'r', encoding='utf-8') as f:
            content = f.read()
        if len(content) > 1000:  # README应该有一定长度
            print("[OK] README.md 内容完整")
        else:
            print("[FAIL] README.md 内容可能过短")
            all_passed = False
    else:
        print("[FAIL] README.md 文件缺失")
        all_passed = False
    
    print("\n" + "=" * 60)
    
    if all_passed:
        print("[SUCCESS] 所有检查通过！项目结构完整。")
        print("\n下一步:")
        print("1. 安装依赖: cd CIFAR10_Classification/Code && pip install -r requirements.txt")
        print("2. 运行测试: python main.py --run_linear --num_epochs 5")
        print("3. 查看结果: 查看生成的results目录")
    else:
        print("[FAILURE] 检查未通过，请修复上述问题。")
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())