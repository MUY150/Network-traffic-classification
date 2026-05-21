import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import csv
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, recall_score, f1_score, classification_report


trainfilepath=''
validfilepath=''
testfilepath=''


method='pearson'
#method='PCA'
#method='all'

# 定义多分类逻辑回归模型
class MulticlassLogisticRegression(nn.Module):
    # 初始化
    def __init__(self, input_size, num_classes):
        super(MulticlassLogisticRegression, self).__init__()
        self.linear = nn.Linear(input_size, num_classes)
        self.input_size=input_size
    
    def forward(self, x):
        x = x.view(-1, self.input_size)  # 确保输入是二维的(batch, features)
        x = self.linear(x)
        return F.log_softmax(x, dim=1)  # 使用log_softmax
# 选择特征的函数
def featureSelect(method):
    global trainfilepath,validfilepath,testfilepath
    if (method=='pearson'):      
        trainfilepath='train.csv'
        validfilepath='valid.csv'
        testfilepath='test.csv'
        return [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 30, 31, 32, 33, 35, 36, 40, 41, 43, 44, 46, 52, 54, 57, 58, 72, 73, 74, 75, 77, 85]
    if(method=='PCA'):
        trainfilepath='PCA_train2.csv'
        validfilepath='PCA_valid2.csv'
        testfilepath='PCA_test2.csv'
        return list(range(26))
    if(method=='all'):
        trainfilepath='train.csv'
        validfilepath='valid.csv'
        testfilepath='test.csv'
        return list(range(86))


# 数据集加载函数
def load_dataset(csv_file, feature_list,device):
    with open(csv_file, 'r') as file:
        csv_reader = csv.reader(file)
        data = []
        for row in csv_reader:
            data.append(row)
    np_data = np.array(data, dtype=np.float32)
    features = np_data[:, feature_list]
    labels = np_data[:, -1]
    return torch.tensor(features, dtype=torch.float32).to(device), torch.tensor(labels, dtype=torch.long).to(device)

# 模型训练函数
def train_model(model, optimizer, criterion, train_features, train_labels, num_epochs,device):
    model.to(device)
    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        outputs = model(train_features)
        loss = criterion(outputs, train_labels)
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item()}')
    torch.save(model, 'logistic_model.pth')

# 模型验证函数
def evaluate_model(model, valid_features, valid_lables,device):
    model = torch.load('logistic_model.pth')
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(len(valid_lables)):
            output = model(valid_features[i].to(device).view(1, -1))
            _, predicted = torch.max(output, 1)
            total += 1
            if predicted.item() == valid_lables[i].item():
                correct += 1
    accuracy = correct / total
    return accuracy


def train(feature_list,input_size,num_classes,device):   
    model = MulticlassLogisticRegression(input_size, num_classes).to(device)

    criterion = nn.NLLLoss().to(device) 
    optimizer = optim.Adam(model.parameters(), lr=0.15)
    
    train_features, train_labels = load_dataset(trainfilepath, feature_list,device=device)

    train_model(model, optimizer, criterion, train_features, train_labels, num_epochs=1000,device=device)

def valid(feature_list,input_size,num_classes,device):
    model = MulticlassLogisticRegression(input_size, num_classes).to(device)  
    
    valid_features, valid_labels = load_dataset(validfilepath, feature_list,device=device)

    accuracy = evaluate_model(model, valid_features, valid_labels,device=device)
    print(f'Accuracy of the model on the validation set: {accuracy * 100:.2f}%')


# 定义交叉验证评估函数
def cross_validate(feature_list,input_size,num_classes,device,k=5):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    accuracies = []
    recalls = []
    f1_scores = []
    #数据导入
    features, labels   = load_dataset(testfilepath, feature_list,device=device)
    #模型实例化

    model = MulticlassLogisticRegression(input_size, num_classes).to(device) 
    for train_index, test_index in kf.split(features):
        # 分割数据
        train_features = features[train_index].clone().detach().to(device)
        train_labels = labels[train_index].clone().detach().to(device)
        test_features = features[test_index].clone().detach().to(device)
        test_labels = labels[test_index].clone().detach().to(device)
        
        # 实例化模型
        model.to(device)
        
        # 定义损失函数和优化器
        criterion = nn.NLLLoss().to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.15)
        
        # 训练模型
        model.train()
        for epoch in range(1000):  
            optimizer.zero_grad()
            outputs = model(train_features)
            loss = criterion(outputs, train_labels)
            loss.backward()
            optimizer.step()
        
        # 评估模型
        model.eval()
        y_pred = []
        y_true = []
        with torch.no_grad():
            for i in range(len(test_labels)):
                output = model(test_features[i].view(1, -1))
                _, predicted = torch.max(output, 1)
                y_pred.append(predicted.item())
                y_true.append(test_labels[i].item())
        
        # 计算指标
        accuracy = accuracy_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')
        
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






