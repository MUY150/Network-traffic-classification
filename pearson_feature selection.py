import csv  # 导入csv模块，用于读取和写入CSV文件

# 打开原始数据集文件并读取
with open("NewDataset2.csv", 'r') as file:
    reader = csv.reader(file)  # 创建一个reader对象
    header = next(reader)  # 读取CSV文件的头部信息

# 创建一个字典，将特征索引映射到特征名称
nums = list(range(87))  # 特征数量为87
header_dirt = dict(zip(nums, header))

# 初始化变量，用于存储特征对和相关系数
sum = 0
header_queue = []
key_queue = []
rsv_header_queue = []
rsv_key_queue = []

# 打开存储相关系数矩阵的CSV文件并读取
with open("pearsonMatrix.csv", 'r') as file:
    reader = csv.reader(file)
    i = 0
    for row in reader:  # 遍历相关系数矩阵的每一行
        data = row
        for j in range(data.__len__()):  # 遍历每一行中的每个元素
            # 如果相关系数的绝对值大于0.9且不是自身（即i!=j）
            if (abs(float(data[j])) > 0.9 and j != i):
                # 如果该特征对不在header_queue中，则添加
                if ((header_dirt[i], header_dirt[j]) not in header_queue):
                    header_queue.append((header_dirt[i], header_dirt[j]))
                    key_queue.append((i, j))
        i += 1

# 遍历相关系数矩阵的数据，找出绝对值大于0.01的特征
for i in range(data.__len__()):
    if (abs(float(data[i])) > 0.01):
        rsv_header_queue.append(header_dirt[i])
        rsv_key_queue.append(i)

# 定义一个函数，用于合并连续的特征对
def merge_continuous_tuples(lst):
    merged = []  # 初始化合并后的特征对列表
    for pair in lst:  # 对于列表中的每个特征对
        found = False  # 初始化找到标志
        for tup in merged:  # 遍历已合并的特征对
            if pair[0] in tup:  # 如果pair的第一个元素在tup中
                tup.add(pair[1])  # 添加pair的第二个元素到tup
                found = True  # 设置找到标志
                break
            elif pair[1] in tup:  # 类似的，如果pair的第二个元素在tup中
                tup.add(pair[0])
                found = True
                break
        if not found:  # 如果没有找到匹配的特征对，则添加新的
            merged.append(set(pair))
    
    # 将集合转换回元组，并排序
    result = [tuple(sorted(tup)) for tup in merged]
    return result

# 使用上面定义的函数合并特征对
key_output_list = merge_continuous_tuples(key_queue)
header_output_list = merge_continuous_tuples(header_queue)

# 打印候选特征名称和数量
print('候选特征有：')
print(rsv_header_queue[0:-1])
print('候选特征数：')
print(rsv_header_queue.__len__() - 1)

# 打印相关特征对
print('相关特征有：')
print(header_output_list)

# 初始化用于存储选择后的特征索引和名称的列表
fst_key = []
fst_header = []
choosedkey = []
choosedheader = []

# 将key_output_list展平成一维列表
flattened_list = [item for sublist in key_output_list for item in sublist]

# 选择特征
for en in key_output_list:
    fst_key.append(en[0])

for entry in fst_key:
    if (entry in rsv_key_queue):
        choosedkey.append(entry)

for en in rsv_key_queue:
    if (en not in flattened_list):
        choosedkey.append(en)

# 对选择的特征索引进行排序，并添加到choosedheader列表
choosedkey.sort()
for i in choosedkey:
    choosedheader.append(header_dirt[i])

# 打印选择的特征名称和数量以及特征索引
print('选择的特征有：')
print(choosedheader[0:-1])
print('选择的特征数：')
print(choosedheader.__len__() - 1)
print(choosedkey[0:-1])
