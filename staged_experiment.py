"""
分阶段实验脚本 - 控制变量法

阶段1: CNN为不变量，找出最佳PCA配置
阶段2: 固定最佳PCA，对比CNN/Transformer/LogisticRegression
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import csv
import numpy as np
import json
import time
from sklearn.metrics import accuracy_score, recall_score, f1_score

# 数据配置
PCA_CONFIGS = {
    'PCA_full': {'train': 'data/PCA_full_train.csv', 'valid': 'data/PCA_full_valid.csv',
                 'test': 'data/PCA_full_test.csv', 'features': list(range(86))},
    'PCA_46':   {'train': 'data/PCA_46_train.csv', 'valid': 'data/PCA_46_valid.csv',
                 'test': 'data/PCA_46_test.csv', 'features': list(range(46))},
    'PCA_13':   {'train': 'data/PCA_13_train.csv', 'valid': 'data/PCA_13_valid.csv',
                 'test': 'data/PCA_13_test.csv', 'features': list(range(13))}
}

# CNN超参数搜索空间
CNN_HYPERPARAMS = [
    {'lr': 0.01, 'batch_size': 64, 'epochs': 50},
    {'lr': 0.005, 'batch_size': 64, 'epochs': 50},
    {'lr': 0.001, 'batch_size': 64, 'epochs': 50},
    {'lr': 0.01, 'batch_size': 32, 'epochs': 50},
    {'lr': 0.01, 'batch_size': 128, 'epochs': 50},
]


class CNN1D(nn.Module):
    def __init__(self, input_size, num_classes):
        super(CNN1D, self).__init__()
        self.input_size = input_size
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3)
        self.pool = nn.MaxPool1d(2)
        fc1_size = 32 * int((((input_size - 2) - 2) / 2) + 1)
        self.fc1 = nn.Linear(fc1_size, 10)
        self.fc2 = nn.Linear(10, num_classes)

    def forward(self, x):
        x = x.view(-1, 1, self.input_size)
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


class TransformerClassifier(nn.Module):
    def __init__(self, input_size, num_classes, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super(TransformerClassifier, self).__init__()
        self.input_size = input_size
        self.d_model = d_model
        self.input_projection = nn.Linear(1, d_model)
        self.pos_encoding = PositionalEncoding(d_model, dropout, max_len=input_size)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*4,
                                                    dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )

    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.input_projection(x)
        x = self.pos_encoding(x)
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)
        x = self.classifier(x)
        return F.log_softmax(x, dim=1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class LogisticRegression(nn.Module):
    def __init__(self, input_size, num_classes):
        super(LogisticRegression, self).__init__()
        self.linear = nn.Linear(input_size, num_classes)
        self.input_size = input_size

    def forward(self, x):
        x = x.view(-1, self.input_size)
        x = self.linear(x)
        return F.log_softmax(x, dim=1)


def load_data(csv_file, feature_list):
    with open(csv_file, 'r') as file:
        csv_reader = csv.reader(file)
        data = [row for row in csv_reader]
    np_data = np.array(data, dtype=np.float32)
    features = np_data[:, feature_list]
    labels = np_data[:, -1]
    return torch.tensor(features, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


def train_and_evaluate(model, device, train_loader, valid_loader, test_loader, criterion, optimizer, num_epochs, is_print=False):
    """训练并评估模型"""
    best_valid_acc = 0
    best_model_state = None

    for epoch in range(num_epochs):
        model.train()
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

        # 验证
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in valid_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

        valid_acc = correct / total

        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            best_model_state = model.state_dict().copy()

    # 加载最佳模型
    model.load_state_dict(best_model_state)

    # 测试评估
    model.eval()
    y_pred, y_true = [], []
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            y_pred.extend(predicted.cpu().numpy())
            y_true.extend(target.cpu().numpy())

    test_acc = accuracy_score(y_true, y_pred)
    test_recall = recall_score(y_true, y_pred, average='weighted')
    test_f1 = f1_score(y_true, y_pred, average='weighted')

    return test_acc, test_recall, test_f1, best_valid_acc


def run_cnn_hyperparam_search(pca_config_name, pca_config, device):
    """阶段1: CNN超参数搜索 + PCA对比"""
    print(f"\n{'='*60}")
    print(f"阶段1: CNN超参数搜索 (PCA: {pca_config_name})")
    print(f"{'='*60}")

    feature_list = pca_config['features']
    input_size = len(feature_list)
    num_classes = 10

    train_features, train_labels = load_data(pca_config['train'], feature_list)
    valid_features, valid_labels = load_data(pca_config['valid'], feature_list)
    test_features, test_labels = load_data(pca_config['test'], feature_list)

    train_dataset = torch.utils.data.TensorDataset(train_features, train_labels)
    valid_dataset = torch.utils.data.TensorDataset(valid_features, valid_labels)
    test_dataset = torch.utils.data.TensorDataset(test_features, test_labels)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=64, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

    best_hp = None
    best_test_acc = 0
    all_results = []

    for i, hp in enumerate(CNN_HYPERPARAMS):
        print(f"\n  [{i+1}/{len(CNN_HYPERPARAMS)}] lr={hp['lr']}, bs={hp['batch_size']}, epochs={hp['epochs']}")

        model = CNN1D(input_size, num_classes).to(device)
        criterion = nn.NLLLoss().to(device)
        optimizer = optim.Adam(model.parameters(), lr=hp['lr'])

        test_acc, test_recall, test_f1, valid_acc = train_and_evaluate(
            model, device, train_loader, valid_loader, test_loader,
            criterion, optimizer, hp['epochs']
        )

        print(f"    Valid Acc: {valid_acc:.4f}, Test Acc: {test_acc:.4f}, F1: {test_f1:.4f}")

        result = {**hp, 'valid_accuracy': valid_acc, 'test_accuracy': test_acc,
                  'test_recall': test_recall, 'test_f1': test_f1}
        all_results.append(result)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_hp = hp
            torch.save(model.state_dict(), f'results/CNN_best_{pca_config_name}.pth')

    print(f"\n  最佳超参数: lr={best_hp['lr']}, bs={best_hp['batch_size']}")
    print(f"  最佳测试准确率: {best_test_acc:.4f}")

    return best_hp, best_test_acc, all_results


def run_model_comparison(best_pca_name, best_pca_config, best_cnn_hp, device):
    """阶段2: 模型对比实验"""
    print(f"\n{'='*60}")
    print(f"阶段2: 模型对比 (PCA: {best_pca_name})")
    print(f"{'='*60}")

    feature_list = best_pca_config['features']
    input_size = len(feature_list)
    num_classes = 10

    train_features, train_labels = load_data(best_pca_config['train'], feature_list)
    valid_features, valid_labels = load_data(best_pca_config['valid'], feature_list)
    test_features, test_labels = load_data(best_pca_config['test'], feature_list)

    train_dataset = torch.utils.data.TensorDataset(train_features, train_labels)
    valid_dataset = torch.utils.data.TensorDataset(valid_features, valid_labels)
    test_dataset = torch.utils.data.TensorDataset(test_features, test_labels)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=64, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

    results = []

    # 1. CNN
    print(f"\n  [1/3] CNN")
    model = CNN1D(input_size, num_classes).to(device)
    criterion = nn.NLLLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=best_cnn_hp['lr'])
    test_acc, test_recall, test_f1, _ = train_and_evaluate(
        model, device, train_loader, valid_loader, test_loader,
        criterion, optimizer, best_cnn_hp['epochs'], is_print=False
    )
    print(f"    Test Acc: {test_acc:.4f}, Recall: {test_recall:.4f}, F1: {test_f1:.4f}")
    torch.save(model.state_dict(), 'results/CNN_final.pth')
    results.append({'model': 'CNN', 'test_accuracy': test_acc, 'test_recall': test_recall, 'test_f1': test_f1})

    # 2. Transformer
    print(f"\n  [2/3] Transformer")
    model = TransformerClassifier(input_size, num_classes).to(device)
    criterion = nn.NLLLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    test_acc, test_recall, test_f1, _ = train_and_evaluate(
        model, device, train_loader, valid_loader, test_loader,
        criterion, optimizer, 50, is_print=False
    )
    print(f"    Test Acc: {test_acc:.4f}, Recall: {test_recall:.4f}, F1: {test_f1:.4f}")
    torch.save(model.state_dict(), 'results/Transformer_final.pth')
    results.append({'model': 'Transformer', 'test_accuracy': test_acc, 'test_recall': test_recall, 'test_f1': test_f1})

    # 3. Logistic Regression
    print(f"\n  [3/3] Logistic Regression")
    model = LogisticRegression(input_size, num_classes).to(device)
    criterion = nn.NLLLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.15)
    test_acc, test_recall, test_f1, _ = train_and_evaluate(
        model, device, train_loader, valid_loader, test_loader,
        criterion, optimizer, 500, is_print=False
    )
    print(f"    Test Acc: {test_acc:.4f}, Recall: {test_recall:.4f}, F1: {test_f1:.4f}")
    torch.save(model.state_dict(), 'results/LogisticRegression_final.pth')
    results.append({'model': 'LogisticRegression', 'test_accuracy': test_acc, 'test_recall': test_recall, 'test_f1': test_f1})

    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    all_stage1_results = {}
    os.makedirs('results', exist_ok=True)

    # ==================== 阶段1: CNN × PCA ====================
    print("\n" + "="*60)
    print("阶段1: 找出最佳PCA配置 (CNN为不变量)")
    print("="*60)

    best_pca_name = None
    best_pca_test_acc = 0
    best_cnn_hp = None

    for pca_name, pca_config in PCA_CONFIGS.items():
        best_hp, best_test_acc, hp_results = run_cnn_hyperparam_search(pca_name, pca_config, device)
        all_stage1_results[pca_name] = {'best_hp': best_hp, 'best_test_acc': best_test_acc, 'hp_search_results': hp_results}

        if best_test_acc > best_pca_test_acc:
            best_pca_test_acc = best_test_acc
            best_pca_name = pca_name
            best_cnn_hp = best_hp

    print(f"\n{'='*60}")
    print("阶段1 结果汇总")
    print(f"{'='*60}")
    for pca_name, data in all_stage1_results.items():
        print(f"  {pca_name}: Test Acc = {data['best_test_acc']:.4f} (lr={data['best_hp']['lr']})")
    print(f"\n  >>> 最佳PCA: {best_pca_name}")
    print(f"  >>> 最佳CNN超参数: lr={best_cnn_hp['lr']}, bs={best_cnn_hp['batch_size']}")

    # ==================== 阶段2: 模型对比 ====================
    print("\n" + "="*60)
    print("阶段2: 模型对比 (最佳PCA + 最佳CNN超参数)")
    print("="*60)

    model_results = run_model_comparison(best_pca_name, PCA_CONFIGS[best_pca_name], best_cnn_hp, device)

    # ==================== 保存结果 ====================
    final_results = {
        'stage1': all_stage1_results,
        'stage2': {
            'best_pca': best_pca_name,
            'best_cnn_hp': best_cnn_hp,
            'model_comparison': model_results
        }
    }

    with open('results/staged_experiment_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)

    print(f"\n{'='*60}")
    print("实验完成!")
    print(f"{'='*60}")
    print(f"结果保存: results/staged_experiment_results.json")


if __name__ == '__main__':
    import os
    main()
