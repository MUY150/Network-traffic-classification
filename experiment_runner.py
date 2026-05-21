"""
实验运行器 - 运行所有模型×特征组合的实验并收集结果
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import csv
import numpy as np
import json
import time
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, recall_score, f1_score, classification_report
from CNN import CNN1D, load_data
from Transformer import TransformerClassifier

# 实验配置
EXPERIMENTS = [
    # (模型名称, 模型类, 特征方法, 训练轮数, 学习率)
    ('CNN', 'CNN1D', 'PCA', 20, 0.01),
    ('CNN', 'CNN1D', 'pearson', 20, 0.01),
    ('CNN', 'CNN1D', 'all', 20, 0.01),
    ('Transformer', 'TransformerClassifier', 'PCA', 20, 0.001),
    ('Transformer', 'TransformerClassifier', 'pearson', 20, 0.001),
    ('Transformer', 'TransformerClassifier', 'all', 20, 0.001),
    ('LogisticRegression', 'LogisticRegression', 'pearson', 1000, 0.15),
    ('LogisticRegression', 'LogisticRegression', 'PCA', 1000, 0.15),
    ('LogisticRegression', 'LogisticRegression', 'all', 1000, 0.15),
]

# 特征选择配置
FEATURE_CONFIG = {
    'pearson': {
        'train': 'train.csv',
        'valid': 'valid.csv',
        'test': 'test.csv',
        'features': [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 30, 31, 32, 33, 35, 36, 40, 41, 43, 44, 46, 52, 54, 57, 58, 72, 73, 74, 75, 77, 85]
    },
    'PCA': {
        'train': 'PCA_train.csv',
        'valid': 'PCA_valid.csv',
        'test': 'PCA_test.csv',
        'features': list(range(46))
    },
    'all': {
        'train': 'train.csv',
        'valid': 'valid.csv',
        'test': 'test.csv',
        'features': list(range(86))
    }
}


class LogisticRegression(nn.Module):
    """逻辑回归模型"""
    def __init__(self, input_size, num_classes):
        super(LogisticRegression, self).__init__()
        self.linear = nn.Linear(input_size, num_classes)
        self.input_size = input_size
    
    def forward(self, x):
        x = x.view(-1, self.input_size)
        x = self.linear(x)
        return F.log_softmax(x, dim=1)


def train_model(model, device, train_loader, optimizer, criterion, num_epochs, isprint=False):
    """训练模型"""
    model.train()
    losses = []
    for epoch in range(num_epochs):
        epoch_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        if isprint and (epoch + 1) % 5 == 0:
            print(f'  Epoch {epoch + 1}/{num_epochs}, Loss: {avg_loss:.4f}')
    return losses


def evaluate_model(model, device, test_loader):
    """评估模型"""
    model.eval()
    y_pred = []
    y_true = []
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            y_pred.extend(predicted.cpu().numpy())
            y_true.extend(target.cpu().numpy())
    
    accuracy = accuracy_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    return accuracy, recall, f1


def run_single_experiment(model_name, model_class, feature_method, num_epochs, lr, device):
    """运行单个实验"""
    print(f"\n{'='*60}")
    print(f"实验: {model_name} + {feature_method}")
    print(f"{'='*60}")
    
    config = FEATURE_CONFIG[feature_method]
    feature_list = config['features']
    input_size = len(feature_list)
    num_classes = 10
    
    # 加载数据
    train_features, train_labels = load_data(config['train'], feature_list)
    valid_features, valid_labels = load_data(config['valid'], feature_list)
    test_features, test_labels = load_data(config['test'], feature_list)
    
    # 创建数据加载器
    train_dataset = torch.utils.data.TensorDataset(train_features, train_labels)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    valid_dataset = torch.utils.data.TensorDataset(valid_features, valid_labels)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=64, shuffle=False)
    
    test_dataset = torch.utils.data.TensorDataset(test_features, test_labels)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # 创建模型
    if model_class == 'CNN1D':
        model = CNN1D(input_size, num_classes).to(device)
    elif model_class == 'TransformerClassifier':
        model = TransformerClassifier(input_size, num_classes, d_model=64, nhead=4, num_layers=2).to(device)
    else:  # LogisticRegression
        model = LogisticRegression(input_size, num_classes).to(device)
    
    criterion = nn.NLLLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练
    print(f"训练 {num_epochs} epochs...")
    start_time = time.time()
    losses = train_model(model, device, train_loader, optimizer, criterion, num_epochs, isprint=True)
    train_time = time.time() - start_time
    
    # 验证
    valid_acc, valid_recall, valid_f1 = evaluate_model(model, device, valid_loader)
    print(f"验证集 - Accuracy: {valid_acc:.4f}, Recall: {valid_recall:.4f}, F1: {valid_f1:.4f}")
    
    # 测试
    test_acc, test_recall, test_f1 = evaluate_model(model, device, test_loader)
    print(f"测试集 - Accuracy: {test_acc:.4f}, Recall: {test_recall:.4f}, F1: {test_f1:.4f}")
    
    result = {
        'model': model_name,
        'feature_method': feature_method,
        'input_size': input_size,
        'num_epochs': num_epochs,
        'learning_rate': lr,
        'train_time': train_time,
        'losses': losses,
        'valid_accuracy': valid_acc,
        'valid_recall': valid_recall,
        'valid_f1': valid_f1,
        'test_accuracy': test_acc,
        'test_recall': test_recall,
        'test_f1': test_f1
    }
    
    return result


def run_all_experiments():
    """运行所有实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    results = []
    
    for exp in EXPERIMENTS:
        model_name, model_class, feature_method, num_epochs, lr = exp
        try:
            result = run_single_experiment(model_name, model_class, feature_method, num_epochs, lr, device)
            results.append(result)
        except Exception as e:
            print(f"实验失败: {model_name} + {feature_method}")
            print(f"错误: {str(e)}")
    
    # 保存结果
    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("所有实验完成！结果已保存到 results/experiment_results.json")
    print(f"{'='*60}")
    
    return results


if __name__ == '__main__':
    import os
    os.makedirs('results', exist_ok=True)
    run_all_experiments()
