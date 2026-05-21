import torch
import csv
import time
import numpy as np
import math
import matplotlib.pyplot as plt
import seaborn as sns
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
#pearson系数计算
def Pearson(X,Y):

    XY = X*Y
    EX = X.mean()
    EY = Y.mean()
    EX2 = (X**2).mean()
    EY2 = (Y**2).mean()
    EXY = XY.mean()
    numerator = EXY - EX*EY                                 # 分子
    denominator = math.sqrt(EX2-EX**2)*math.sqrt(EY2-EY**2) # 分母
    
    if denominator == 0:
        return 'NaN'
    rhoXY = round(numerator/denominator,2)
    return rhoXY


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

PearsonMatrix=np.zeros(shape=(header.__len__(),header.__len__()))

for col_a in range(Data_Arr.shape[1]): 
    A=Data_Arr[:, col_a]
    for col_b in range(Data_Arr.shape[1]): 
        B=Data_Arr[:, col_b]
        PearsonMatrix[col_a][col_b]=Pearson(A,B)

with open("pearsonMatrix.csv",'w',newline='') as file:
    csv_writer = csv.writer(file)  # 使用csv.reader读取csvfile中的文件
    for row in PearsonMatrix:
        csv_writer.writerow(row)

plt.figure(figsize=(30, 30), dpi=100)  # 可以根据需要调整
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

sns.heatmap(PearsonMatrix, linewidths=0.1, vmax=1.0, square=True, linecolor='white', annot=True,
            xticklabels=header, yticklabels=header, annot_kws={"size": 6})
plt.title('皮尔逊热力图')
plt.savefig('pearson_heatmap_high_res.png', dpi=100, bbox_inches='tight')
print('热力图以保存')
  

