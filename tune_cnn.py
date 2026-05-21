"""
CNN训练脚本 - AdamW优化器 + 余弦退火学习率
支持多种PCA配置: PCA_13, PCA_46, PCA_full
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import csv
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, recall_score, f1_score
import os
import sys

os.makedirs('results/figures', exist_ok=True)
os.makedirs('results/logs', exist_ok=True)

PCA_CONFIGS = {
    'PCA_13': {
        'train': 'data/PCA_13_train.csv',
        'valid': 'data/PCA_13_valid.csv',
        'test': 'data/PCA_13_test.csv',
        'features': list(range(13))
    },
    'PCA_46': {
        'train': 'data/PCA_46_train.csv',
        'valid': 'data/PCA_46_valid.csv',
        'test': 'data/PCA_46_test.csv',
        'features': list(range(46))
    },
    'PCA_full': {
        'train': 'data/PCA_full_train.csv',
        'valid': 'data/PCA_full_valid.csv',
        'test': 'data/PCA_full_test.csv',
        'features': list(range(86))
    }
}

MAX_EPOCHS = 200
PATIENCE = 20
INITIAL_LR = 0.001
T_MAX = 60


class CNN1D(nn.Module):
    def __init__(self, input_size, num_classes):
        super(CNN1D, self).__init__()
        self.input_size = input_size
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3)
        self.pool = nn.MaxPool1d(2)
        fc1_size = 32 * int((((input_size - 2) - 2) / 2) + 1)
        self.fc1 = nn.Linear(fc1_size, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = x.view(-1, 1, self.input_size)
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


def load_data(csv_file, feature_list):
    with open(csv_file, 'r') as file:
        csv_reader = csv.reader(file)
        data = [row for row in csv_reader]
    np_data = np.array(data, dtype=np.float32)
    features = np_data[:, feature_list]
    labels = np_data[:, -1]
    return torch.tensor(features, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


def evaluate(model, device, data_loader):
    model.eval()
    y_pred, y_true = [], []
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            y_pred.extend(predicted.cpu().numpy())
            y_true.extend(target.cpu().numpy())
    accuracy = accuracy_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    return accuracy, recall, f1


def train_with_adam(model, device, train_loader, valid_loader, test_loader, max_epochs, patience, scheduler):
    history = {
        'epoch': [],
        'train_loss': [],
        'current_lr': [],
        'valid_acc': [],
        'valid_recall': [],
        'valid_f1': [],
        'test_acc': [],
        'test_recall': [],
        'test_f1': []
    }

    criterion = nn.NLLLoss()
    best_valid_acc = 0
    best_epoch = 0
    best_model_state = None
    epochs_no_improve = 0

    for epoch in range(max_epochs):
        model.train()
        total_loss = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        current_lr = scheduler.get_last_lr()[0]

        valid_acc, valid_recall, valid_f1 = evaluate(model, device, valid_loader)
        test_acc, test_recall, test_f1 = evaluate(model, device, test_loader)

        history['epoch'].append(epoch + 1)
        history['train_loss'].append(avg_loss)
        history['current_lr'].append(current_lr)
        history['valid_acc'].append(valid_acc)
        history['valid_recall'].append(valid_recall)
        history['valid_f1'].append(valid_f1)
        history['test_acc'].append(test_acc)
        history['test_recall'].append(test_recall)
        history['test_f1'].append(test_f1)

        if (epoch + 1) % 10 == 0:
            print(f'    Epoch {epoch+1}: Loss={avg_loss:.4f}, LR={current_lr:.6f}, Valid_Acc={valid_acc:.4f}')

        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            best_epoch = epoch + 1
            best_model_state = model.state_dict().copy()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f'    早停于 Epoch {epoch+1}, 最佳Epoch={best_epoch}')
            break

    return history, best_epoch, best_valid_acc, best_model_state


def plot_training_history(history, save_dir, pca_name):
    epochs = history['epoch']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax1 = axes[0, 0]
    ax1.plot(epochs, history['train_loss'], 'b-o', linewidth=2, markersize=4)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training Loss')
    ax1.set_title('Training Loss Over Time')
    ax1.grid(True, alpha=0.3)

    ax2 = axes[0, 1]
    ax2.plot(epochs, history['valid_acc'], 'r-s', label='Valid Acc', linewidth=2, markersize=4)
    ax2.plot(epochs, history['test_acc'], 'g-^', label='Test Acc', linewidth=2, markersize=4)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Accuracy Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    ax3 = axes[1, 0]
    ax3.plot(epochs, history['valid_f1'], 'r-s', label='Valid F1', linewidth=2, markersize=4)
    ax3.plot(epochs, history['test_f1'], 'g-^', label='Test F1', linewidth=2, markersize=4)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('F1 Score')
    ax3.set_title('F1 Score Over Time')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    ax4.plot(epochs, history['current_lr'], 'm-o', linewidth=2, markersize=4)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Learning Rate')
    ax4.set_title('Learning Rate Schedule')
    ax4.grid(True, alpha=0.3)

    plt.suptitle(f'CNN + {pca_name} (Best Epoch={max(history["epoch"])}, Acc={max(history["valid_acc"]):.4f})', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_dir, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  训练历史图已保存: {save_dir}')


def train_pca_config(pca_name, pca_config, device, continue_training=False):
    print(f'\n{"="*50}')
    print(f'训练配置: {pca_name}')
    print(f'{"="*50}')

    feature_list = pca_config['features']
    input_size = len(feature_list)
    num_classes = 10

    train_features, train_labels = load_data(pca_config['train'], feature_list)
    valid_features, valid_labels = load_data(pca_config['valid'], feature_list)
    test_features, test_labels = load_data(pca_config['test'], feature_list)

    train_dataset = torch.utils.data.TensorDataset(train_features, train_labels)
    valid_dataset = torch.utils.data.TensorDataset(valid_features, valid_labels)
    test_dataset = torch.utils.data.TensorDataset(test_features, test_labels)

    batch_size = 64
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = CNN1D(input_size, num_classes).to(device)

    global optimizer
    optimizer = optim.AdamW(model.parameters(), lr=INITIAL_LR, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_MAX, eta_min=1e-6)

    model_path = f'results/CNN_best_{pca_name}.pth'
    if continue_training and os.path.exists(model_path):
        checkpoint = torch.load(model_path)
        model.load_state_dict(checkpoint)
        print(f'  已加载现有模型，继续训练...')

    print(f'  数据维度: {input_size}')
    print(f'  最大Epochs: {MAX_EPOCHS}')
    print(f'  早停Patience: {PATIENCE}')

    history, best_epoch, best_valid_acc, best_model_state = train_with_adam(
        model, device, train_loader, valid_loader, test_loader,
        MAX_EPOCHS, PATIENCE, scheduler
    )

    torch.save(best_model_state, model_path)

    print(f'\n  训练完成!')
    print(f'    最佳Epoch: {best_epoch}')
    print(f'    最佳验证集准确率: {best_valid_acc:.4f}')
    print(f'    最终测试集准确率: {history["test_acc"][-1]:.4f}')

    fig_path = f'results/figures/cnn_{pca_name}_training_history.png'
    plot_training_history(history, fig_path, pca_name)

    json_path = f'results/cnn_{pca_name}_results.json'
    with open(json_path, 'w') as f:
        json.dump({
            'pca_config': pca_name,
            'best_epoch': best_epoch,
            'best_valid_acc': best_valid_acc,
            'final_test_acc': history['test_acc'][-1],
            'final_test_f1': history['test_f1'][-1],
            'total_epochs': len(history['epoch']),
            'history': history
        }, f, indent=2)
    print(f'  结果已保存: {json_path}')

    return {
        'pca_config': pca_name,
        'best_epoch': best_epoch,
        'best_valid_acc': best_valid_acc,
        'final_test_acc': history['test_acc'][-1],
        'total_epochs': len(history['epoch'])
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'使用设备: {device}')
    print(f'最大Epochs: {MAX_EPOCHS}, 早停Patience: {PATIENCE}, 初始学习率: {INITIAL_LR}')

    if len(sys.argv) > 1:
        target_pca = sys.argv[1]
        if target_pca in PCA_CONFIGS:
            results = train_pca_config(target_pca, PCA_CONFIGS[target_pca], device)
        else:
            print(f'未知配置: {target_pca}')
            print(f'可用配置: {list(PCA_CONFIGS.keys())}')
            return
    else:
        print('\n运行所有PCA配置:')
        results_list = []
        for pca_name, pca_config in PCA_CONFIGS.items():
            result = train_pca_config(pca_name, pca_config, device)
            results_list.append(result)

        print(f'\n{"="*60}')
        print('所有配置训练完成! 结果汇总:')
        print(f'{"="*60}')
        print(f'{"配置":<12} {"最佳Epoch":<10} {"验证准确率":<12} {"测试准确率":<12}')
        print('-'*60)
        for r in results_list:
            print(f'{r["pca_config"]:<12} {r["best_epoch"]:<10} {r["best_valid_acc"]:<12.4f} {r["final_test_acc"]:<12.4f}')

        summary_path = 'results/pca_comparison_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(results_list, f, indent=2)
        print(f'\n汇总已保存: {summary_path}')


if __name__ == '__main__':
    main()