"""
项目整理脚本 - 整理文件结构，为GitHub上传做准备
"""
import os
import shutil
from pathlib import Path


def create_directory_structure():
    """创建项目目录结构"""
    dirs = [
        'data',
        'models',
        'feature_selection',
        'experiments',
        'results/figures',
        'docs'
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"创建目录: {dir_path}")


def move_files():
    """移动文件到对应目录"""
    
    # 数据文件
    data_files = [
        'train.csv', 'valid.csv', 'test.csv',
        'PCA_train.csv', 'PCA_valid.csv', 'PCA_test.csv',
        'PCA_train2.csv', 'PCA_valid2.csv', 'PCA_test2.csv',
        'NewDataset.csv', 'NewDataset2.csv',
        'Dataset-Unicauca-Version2-87Atts.csv',
        'pearsonMatrix.csv'
    ]
    
    for file in data_files:
        if os.path.exists(file):
            shutil.move(file, f'data/{file}')
            print(f"移动: {file} -> data/")
    
    # 模型文件
    model_files = [
        'CNN.py',
        'Transformer.py',
        'logistic_re .py'
    ]
    
    for file in model_files:
        if os.path.exists(file):
            # 修复文件名中的空格
            new_name = file.replace(' ', '')
            shutil.move(file, f'models/{new_name}')
            print(f"移动: {file} -> models/{new_name}")
    
    # 特征选择文件
    feature_files = [
        'PCA_featrue_selection.py',
        'pearson_feature selection.py',
        'PearsonHeatMap.py',
        'Pearson_data_classification .py',
        'datachoose.py'
    ]
    
    for file in feature_files:
        if os.path.exists(file):
            new_name = file.replace(' ', '')
            shutil.move(file, f'feature_selection/{new_name}')
            print(f"移动: {file} -> feature_selection/{new_name}")
    
    # 实验脚本
    experiment_files = [
        'experiment_runner.py',
        'visualize_results.py'
    ]
    
    for file in experiment_files:
        if os.path.exists(file):
            shutil.move(file, f'experiments/{file}')
            print(f"移动: {file} -> experiments/")
    
    # 模型权重文件
    model_weights = [
        'CNN_model.pth',
        'Transformer_model.pth',
        'logistic_model.pth'
    ]
    
    for file in model_weights:
        if os.path.exists(file):
            shutil.move(file, f'results/{file}')
            print(f"移动: {file} -> results/")


def create_gitignore():
    """创建.gitignore文件"""
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# PyTorch
*.pth

# Jupyter Notebook
.ipynb_checkpoints

# Environment
.env
.venv
env/
venv/
ENV/

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Results (可选，如果不想上传大图)
# results/figures/*.png
"""
    
    with open('.gitignore', 'w', encoding='utf-8') as f:
        f.write(gitignore_content)
    print("创建: .gitignore")


def create_license():
    """创建LICENSE文件"""
    license_content = """MIT License

Copyright (c) 2024 [Your Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
    
    with open('LICENSE', 'w', encoding='utf-8') as f:
        f.write(license_content)
    print("创建: LICENSE")


def update_imports_in_files():
    """更新文件中的导入路径"""
    
    # 更新实验脚本中的导入
    files_to_update = [
        'experiments/experiment_runner.py',
        'models/CNN.py',
        'models/Transformer.py',
        'models/logistic_re.py'
    ]
    
    for file_path in files_to_update:
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 更新数据路径
            content = content.replace("'train.csv'", "'data/train.csv'")
            content = content.replace("'valid.csv'", "'data/valid.csv'")
            content = content.replace("'test.csv'", "'data/test.csv'")
            content = content.replace("'PCA_train.csv'", "'data/PCA_train.csv'")
            content = content.replace("'PCA_valid.csv'", "'data/PCA_valid.csv'")
            content = content.replace("'PCA_test.csv'", "'data/PCA_test.csv'")
            
            # 更新模型保存路径
            content = content.replace("'CNN_model.pth'", "'results/CNN_model.pth'")
            content = content.replace("'Transformer_model.pth'", "'results/Transformer_model.pth'")
            content = content.replace("'logistic_model.pth'", "'results/logistic_model.pth'")
            
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            print(f"更新导入路径: {file_path}")


def create_main_script():
    """创建主运行脚本"""
    main_content = """#!/usr/bin/env python
\"\"\"
主运行脚本 - 一键运行所有实验
\"\"\"
import subprocess
import sys


def run_command(cmd, description):
    \"\"\"运行命令\"\"\"
    print(f"\\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"错误: {description} 失败")
        return False
    return True


def main():
    \"\"\"主函数\"\"\"
    print("\\n" + "="*60)
    print("网络流量分类 - 完整实验流程")
    print("="*60)
    
    # 1. 运行所有实验
    if not run_command('python experiments/experiment_runner.py', '步骤1: 运行所有实验'):
        sys.exit(1)
    
    # 2. 生成可视化
    if not run_command('python experiments/visualize_results.py', '步骤2: 生成可视化图表'):
        sys.exit(1)
    
    print("\\n" + "="*60)
    print("所有步骤完成！")
    print("结果保存在: results/")
    print("图表保存在: results/figures/")
    print("="*60)


if __name__ == '__main__':
    main()
"""
    
    with open('run_all.py', 'w', encoding='utf-8') as f:
        f.write(main_content)
    print("创建: run_all.py")


def print_final_structure():
    """打印最终项目结构"""
    print("\n" + "="*60)
    print("项目整理完成！最终结构:")
    print("="*60)
    
    for root, dirs, files in os.walk('.'):
        # 跳过隐藏目录和__pycache__
        dirs[:] = [d for d in dirs if not d.startswith('.') and d != '__pycache__']
        
        level = root.replace('.', '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        
        subindent = ' ' * 2 * (level + 1)
        for file in files:
            if not file.startswith('.'):
                print(f'{subindent}{file}')


def main():
    """主函数"""
    print("开始整理项目结构...\n")
    
    # 创建目录
    create_directory_structure()
    
    # 移动文件
    move_files()
    
    # 创建配置文件
    create_gitignore()
    create_license()
    
    # 更新导入路径
    update_imports_in_files()
    
    # 创建主脚本
    create_main_script()
    
    # 打印最终结构
    print_final_structure()
    
    print("\n" + "="*60)
    print("项目整理完成！")
    print("="*60)
    print("\n下一步:")
    print("1. 等Transformer训练完成后，运行: python run_all.py")
    print("2. 检查 results/figures/ 中的图表")
    print("3. 更新 README.md 中的占位符")
    print("4. 提交到GitHub!")


if __name__ == '__main__':
    main()
