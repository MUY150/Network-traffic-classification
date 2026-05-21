import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import csv
import numpy as np
import json
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, recall_score, f1_score, classification_report

os.makedirs('results/figures', exist_ok=True)
os.makedirs('results/logs', exist_ok=True)

trainfilepath=''
validfilepath=''
testfilepath=''


#method='pearson'
method='PCA'
#method='all'

PCA_CONFIG = {
    'train': 'data/PCA_46_train.csv',
    'valid': 'data/PCA_46_valid.csv',
    'test': 'data/PCA_46_test.csv',
    'features': list(range(46))
}

# 定义一维卷积神经网络模型
class CNN1D(nn.Module):
    def __init__(self, input_size, num_classes):
        super(CNN1D, self).__init__()
        self.input_size = input_size  # 将 input_size 保存为实例属性
        # 定义一维卷积层
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3)  
        # 定义池化层
        self.pool = nn.MaxPool1d(kernel_size=2)
        # 定义全连接层
        self.fc1 = nn.Linear(fc1size(input_size), 10)  # 根据池化后的特征尺寸调整
        # 定义输出层
        self.fc2 = nn.Linear(10, num_classes)
    
    def forward(self, x):
        # 将输入数据转换为批大小为1的三维张量(batch, channels, features)
        x = x.view(-1, 1, self.input_size)
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)  # 展平层
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)
def fc1size(input_size):
    return 32 *int(((((input_size - 2)-2)/2)+1))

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

def train_model(model, device, train_loader, optimizer, criterion, epoch,isprint=True):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        if(isprint):
            if (batch_idx+1) % 10 == 0:
                print(f'Epoch {epoch}, Batch {batch_idx+1}, Loss: {loss.item()}')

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

def featureSelect(method):
    global trainfilepath, validfilepath, testfilepath
    if method == 'pearson':
        trainfilepath = 'train.csv'
        validfilepath = 'valid.csv'
        testfilepath = 'test.csv'
        return [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 30, 31, 32, 33, 35, 36, 40, 41, 43, 44, 46, 52, 54, 57, 58, 72, 73, 74, 75, 77, 85]
    if method == 'PCA':
        trainfilepath = PCA_CONFIG['train']
        validfilepath = PCA_CONFIG['valid']
        testfilepath = PCA_CONFIG['test']
        return PCA_CONFIG['features']
    if method == 'all':
        trainfilepath = 'train.csv'
        validfilepath = 'valid.csv'
        testfilepath = 'test.csv'
        return list(range(86))

def train(feature_list, input_size, num_classes, device):
    model = CNN1D(input_size, num_classes).to(device)

    criterion = nn.NLLLoss().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=INITIAL_LR, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-6)

    train_features, train_labels = load_data(trainfilepath, feature_list)
    valid_features, valid_labels = load_data(validfilepath, feature_list)
    test_features, test_labels = load_data(testfilepath, feature_list)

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

    torch.save(best_model_state, 'CNN_model.pth')

    fig_path = f'results/figures/cnn_training_history.png'
    plot_training_history(history, fig_path, 'CNN')

    json_path = 'results/cnn_training_results.json'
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


   

def valid(feature_list, input_size, num_classes, device):
    model = CNN1D(input_size, num_classes).to(device)
    model.load_state_dict(torch.load('CNN_model.pth', map_location=device))
    model.eval()

    valid_features, valid_labels = load_data(validfilepath, feature_list)
    valid_dataset = torch.utils.data.TensorDataset(valid_features, valid_labels)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=64, shuffle=False)

    accuracy, recall, f1 = evaluate_model(model, device, valid_loader)
    print(f'Validation - Accuracy: {accuracy:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}')
    return accuracy, recall, f1

# 定义交叉验证评估函数
def cross_validate(feature_list,input_size,num_classes,device,k=5):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    accuracies = []
    recalls = []
    f1_scores = []
    #数据导入
    features, labels   = load_data(testfilepath, feature_list)
    #模型实例化

    model = CNN1D(input_size, num_classes).to(device)  # 将模型移至GPU
    for train_index, test_index in kf.split(features):
        # 分割数据
        train_features = features[train_index].clone().detach().to(device)
        train_labels = labels[train_index].clone().detach().to(device)
        test_features = features[test_index].clone().detach().to(device)
        test_labels = labels[test_index].clone().detach().to(device)
        
        # 创建数据加载器
        train_loader = torch.utils.data.TensorDataset(train_features, train_labels)   
        train_loader = torch.utils.data.DataLoader(train_loader, batch_size=64, shuffle=True)
         # 创建数据加载器
        test_loader = torch.utils.data.TensorDataset(test_features, test_labels)
        test_loader = torch.utils.data.DataLoader(test_loader, batch_size=64, shuffle=False)

        
        # 定义损失函数和优化器
        criterion = nn.NLLLoss().to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        
        # 训练模型
        num_epochs = 100
        for epoch in range(num_epochs):
            train_model(model, device, train_loader, optimizer, criterion, epoch,isprint=False)
        
        # 评估模型
        model.eval()     
        accuracy,recall,f1 = evaluate_model(model, device, test_loader)
               
        accuracies.append(accuracy)
        recalls.append(recall)
        f1_scores.append(f1)
        
        print(f"Accuracy: {accuracy}, Recall: {recall}, F1 Score: {f1}")
    
    # 计算所有折的平均指标
    avg_accuracy = sum(accuracies) / k
    avg_recall = sum(recalls) / k
    avg_f1 = sum(f1_scores) / k
    
    print(f"Average Accuracy: {avg_accuracy}, Average Recall: {avg_recall}, Average F1 Score: {avg_f1}\n")
    return avg_accuracy, avg_recall, avg_f1

# 主函数
def main():
    # 确定是否有可用的GPU，否则使用CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    feature_list = featureSelect(method)
    input_size = len(feature_list)
    num_classes = 10
    train(feature_list,input_size,num_classes,device)
    valid(feature_list,input_size,num_classes,device)
    cross_validate(feature_list,input_size,num_classes,device,k=5)


    
if __name__ == '__main__':
    main()
