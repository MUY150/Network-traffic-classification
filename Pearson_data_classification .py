import torch
import csv
import time
import numpy as np
from sklearn.preprocessing import StandardScaler


Dataset='NewDataset2.csv'
labels={#应用名与标签
    'MSN':0,
    'CLOUDFLARE':1,
    'TWITTER':2,
    'YAHOO':3,
    'DROPBOX':4,
    'FACEBOOK':5,
    'SKYPE':6,
    'WINDOWS_UPDATE':7,
    'GMAIL':8,
    'MICROSOFT':9
}

def standardize_data(x):
    # 计算均值和标准差
    mean = x.mean()
    std = x.std()
    
    # 标准化数据
    return (x - mean) / std
start=time.time()
with open(Dataset) as csvfile:
    csv_reader = csv.reader(csvfile)  # 使用csv.reader读取csvfile中的文件
    header = next(csv_reader)        # 读取第一行每一列的标题  
    data=[] 
    for row in csv_reader:
        data_row=[]
        for entry in row:
            data_row.append(sum([ord(character) for character in entry])) #将string转为各个字符的ascll码值之和
        data_row[-1]=labels[row[-1]]
        data.append(data_row)    
Data_Arr=np.array(data,dtype='float32')


featureData=Data_Arr[:,0:-1]
# 初始化尺度器
scaler = StandardScaler()

# 拟合尺度器并转换数据
featureData_standardized = scaler.fit_transform(featureData)
labelsData=(Data_Arr[:,-1])

standardize_feature_data=np.c_[standardize_data(featureData_standardized),labelsData]



traindata=standardize_feature_data[0:int(data.__len__()*0.6)]
validationdata=standardize_feature_data[int(data.__len__()*0.6):int(data.__len__()*0.8)]
testdata=standardize_feature_data[int(data.__len__()*0.8):]
with open('train.csv','w',newline='') as file:
    csv_writer = csv.writer(file)
    csv_writer.writerows(traindata)
with open('valid.csv','w',newline='') as file:
    csv_writer = csv.writer(file)
    csv_writer.writerows(validationdata)
with open('test.csv','w',newline='') as file:
    csv_writer = csv.writer(file)
    csv_writer.writerows(testdata)

    


  

