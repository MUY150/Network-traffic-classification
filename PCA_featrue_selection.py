import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import csv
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
X=Data_Arr[:,0:-1]
y=Data_Arr[:,-1]

# 在应用PCA之前，通常需要对数据进行标准化处理
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 创建PCA对象
pca = PCA(n_components=46)#保留的主成分数量

# 对数据进行拟合和转换
X_pca = pca.fit_transform(X_scaled)

standardize_feature_data=np.c_[X_pca,y]

traindata=standardize_feature_data[0:int(data.__len__()*0.6)]
validationdata=standardize_feature_data[int(data.__len__()*0.6):int(data.__len__()*0.8)]
testdata=standardize_feature_data[int(data.__len__()*0.8):]
with open('PCA_train.csv','w',newline='') as file:
    csv_writer = csv.writer(file)
    csv_writer.writerows(traindata)
with open('PCA_valid.csv','w',newline='') as file:
    csv_writer = csv.writer(file)
    csv_writer.writerows(validationdata)
with open('PCA_test.csv','w',newline='') as file:
    csv_writer = csv.writer(file)
    csv_writer.writerows(testdata)
