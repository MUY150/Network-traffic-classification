"""
PCA数据生成脚本 - 规范命名
生成三种PCA配置: 全量(86维)、46维、13维
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import csv
import os

Dataset = 'NewDataset2.csv'

labels = {
    'MSN': 0,
    'CLOUDFLARE': 1,
    'TWITTER': 2,
    'YAHOO': 3,
    'DROPBOX': 4,
    'FACEBOOK': 5,
    'SKYPE': 6,
    'WINDOWS_UPDATE': 7,
    'GMAIL': 8,
    'MICROSOFT': 9
}

print("加载数据...")
with open(Dataset) as csvfile:
    csv_reader = csv.reader(csvfile)
    header = next(csv_reader)
    data = []
    for row in csv_reader:
        data_row = []
        for entry in row:
            data_row.append(sum([ord(character) for character in entry]))
        data_row[-1] = labels[row[-1]]
        data.append(data_row)

Data_Arr = np.array(data, dtype='float32')
X = Data_Arr[:, 0:-1]
y = Data_Arr[:, -1]

print(f"原始数据维度: {X.shape}")
print(f"类别数: {len(np.unique(y))}")

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

def generate_pca_data(n_components, output_prefix):
    """生成PCA数据并保存"""
    print(f"\n{'='*50}")
    print(f"生成PCA: {n_components}维")
    print(f"{'='*50}")

    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    print(f"PCA降维后维度: {X_pca.shape}")
    print(f"保留方差比例: {sum(pca.explained_variance_ratio_):.4f}")

    data_with_labels = np.c_[X_pca, y]

    # 分割数据 6:2:2
    traindata = data_with_labels[0:int(len(data) * 0.6)]
    validationdata = data_with_labels[int(len(data) * 0.6):int(len(data) * 0.8)]
    testdata = data_with_labels[int(len(data) * 0.8):]

    # 保存
    train_file = f'data/{output_prefix}_train.csv'
    valid_file = f'data/{output_prefix}_valid.csv'
    test_file = f'data/{output_prefix}_test.csv'

    for file_path, data_chunk in [(train_file, traindata), (valid_file, validationdata), (test_file, testdata)]:
        with open(file_path, 'w', newline='') as file:
            csv_writer = csv.writer(file)
            csv_writer.writerows(data_chunk)
        print(f"保存: {file_path}")

    return pca

# 创建data目录
os.makedirs('data', exist_ok=True)

# 生成三种PCA配置
# 1. 全量 (86维)
generate_pca_data(86, 'PCA_full')

# 2. 46维
generate_pca_data(46, 'PCA_46')

# 3. 13维
generate_pca_data(13, 'PCA_13')

print("\n" + "="*50)
print("所有PCA数据生成完成!")
print("="*50)
print("\n生成的文件:")
print("  data/PCA_full_train.csv  (86维)")
print("  data/PCA_full_valid.csv")
print("  data/PCA_full_test.csv")
print("  data/PCA_46_train.csv   (46维)")
print("  data/PCA_46_valid.csv")
print("  data/PCA_46_test.csv")
print("  data/PCA_13_train.csv   (13维)")
print("  data/PCA_13_valid.csv")
print("  data/PCA_13_test.csv")
