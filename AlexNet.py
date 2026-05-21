import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import csv
import numpy as np
import json
import matplotlib.pyplot as plt
import os
from sklearn.metrics import accuracy_score, recall_score, f1_score

os.makedirs('results/figures', exist_ok=True)
os.makedirs('results/logs', exist_ok=True)

PCA_CONFIG = {
    'train': 'data/PCA_46_train.csv',
    'valid': 'data/PCA_46_valid.csv',
    'test': 'data/PCA_46_test.csv',
    'features': list(range(46))
}

class AlexNet1D(nn.Module):
    def __init__(self, input_size, num_classes):
        super(AlexNet1D, self).__init__()
        self.input_size = input_size

        self.conv1 = nn.Conv1d(1, 64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(64, 192, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv1d(192, 384, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv1d(384, 256, kernel_size=3, stride=1, padding=1)
        self.conv5 = nn.Conv1d(256, 128, kernel_size=3, stride=1, padding=1)

        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        self.pool_output_size = self._calc_pool_output_size(input_size)

        self.fc1 = nn.Linear(128 * self.pool_output_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)

        self.dropout = nn.Dropout(0.5)

    def _calc_pool_output_size(self, input_size):
        size = input_size
        for _ in range(5):
            size = (size - 2) // 2 + 1
        return max(1, size)

    def forward(self, x):
        x = x.view(-1, 1, self.input_size)

        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.pool(F.relu(self.conv4(x)))
        x = self.pool(F.relu(self.conv5(x)))

        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)

        return F.log_softmax(x, dim=1)

def plot_training_history(history, save_dir, model_name):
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

    plt.suptitle(f'{model_name} (Best Epoch={max(history["epoch"])}, Acc={max(history["valid_acc"]):.4f})', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_dir, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  训练历史图已保存: {save_dir}')

def load_data(csv_file, feature_list):
    with open(csv_file, 'r') as file:
        csv_reader = csv.reader(file)
        data = []
        for row in csv_reader:
            data.append([float(x) for x in row])
    np_data = np.array(data, dtype=np.float32)
    features = np_data[:, feature_list]
    labels = np_data[:, -1]
    return torch.tensor(features, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)

def evaluate_model(model, device, test_loader):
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

MAX_EPOCHS = 200
PATIENCE = 15
INITIAL_LR = 0.001

def train(feature_list, input_size, num_classes, device):
    model = AlexNet1D(input_size, num_classes).to(device)
    print(f'  AlexNet模型结构:\n{model}')
    print(f'  输入特征数: {input_size}, 类别数: {num_classes}')

    criterion = nn.NLLLoss().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=INITIAL_LR, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-6)

    train_features, train_labels = load_data(PCA_CONFIG['train'], feature_list)
    valid_features, valid_labels = load_data(PCA_CONFIG['valid'], feature_list)
    test_features, test_labels = load_data(PCA_CONFIG['test'], feature_list)

    train_dataset = torch.utils.data.TensorDataset(train_features, train_labels)
    valid_dataset = torch.utils.data.TensorDataset(valid_features, valid_labels)
    test_dataset = torch.utils.data.TensorDataset(test_features, test_labels)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=64, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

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

    best_valid_acc = 0
    best_epoch = 0
    best_model_state = None
    epochs_no_improve = 0

    for epoch in range(MAX_EPOCHS):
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

        valid_acc, valid_recall, valid_f1 = evaluate_model(model, device, valid_loader)
        test_acc, test_recall, test_f1 = evaluate_model(model, device, test_loader)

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

        if epochs_no_improve >= PATIENCE:
            print(f'    早停于 Epoch {epoch+1}, 最佳Epoch={best_epoch}')
            break

    torch.save(best_model_state, 'AlexNet_model.pth')

    fig_path = f'results/figures/alexnet_training_history.png'
    plot_training_history(history, fig_path, 'AlexNet')

    json_path = 'results/alexnet_training_results.json'
    with open(json_path, 'w') as f:
        json.dump({
            'best_epoch': best_epoch,
            'best_valid_acc': best_valid_acc,
            'final_test_acc': history['test_acc'][-1],
            'final_test_f1': history['test_f1'][-1],
            'total_epochs': len(history['epoch']),
            'history': history
        }, f, indent=2)
    print(f'  结果已保存: {json_path}')

    print(f'\n  训练完成!')
    print(f'    最佳Epoch: {best_epoch}')
    print(f'    最佳验证集准确率: {best_valid_acc:.4f}')
    print(f'    最终测试集准确率: {history["test_acc"][-1]:.4f}')

    return history

def validate(feature_list, input_size, num_classes, device):
    model = AlexNet1D(input_size, num_classes).to(device)
    model.load_state_dict(torch.load('AlexNet_model.pth', map_location=device))
    model.eval()

    valid_features, valid_labels = load_data(PCA_CONFIG['valid'], feature_list)
    valid_dataset = torch.utils.data.TensorDataset(valid_features, valid_labels)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=64, shuffle=False)

    accuracy, recall, f1 = evaluate_model(model, device, valid_loader)
    print(f'Validation - Accuracy: {accuracy:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}')
    return accuracy, recall, f1

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'使用设备: {device}')

    feature_list = PCA_CONFIG['features']
    input_size = len(feature_list)
    num_classes = 10
    print(f'AlexNet训练配置: PCA_46, 特征数={input_size}, 类别数={num_classes}')
    print('-' * 50)

    train(feature_list, input_size, num_classes, device)
    validate(feature_list, input_size, num_classes, device)

if __name__ == '__main__':
    main()
