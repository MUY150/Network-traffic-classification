import csv
ProtocolNameDir={} 
filename='Dataset-Unicauca-Version2-87Atts.csv'#文件路径
new_filename='NewDataset2.csv'
with open(filename) as csvfile:
    csv_reader = csv.reader(csvfile)  # 使用csv.reader读取csvfile中的文件
    header = next(csv_reader)        # 读取第一行每一列的标题   
    for row in csv_reader:         #计数           
        if(row[-1] not in ProtocolNameDir):
            ProtocolNameDir[row[-1]]=0
        ProtocolNameDir[row[-1]]+=1
#频率由高到低选取10个应用
keys=list(ProtocolNameDir.keys())
for key in range(ProtocolNameDir.__len__()):
    if(ProtocolNameDir[keys[key]]<10000):
        del ProtocolNameDir[keys[key]]
order_d=sorted(ProtocolNameDir.items(),key=lambda x:x[1],reverse=False)
new_Dir=dict(order_d[0:10])

#得到新的数据集
with open(filename) as csvfile:
    csv_reader = csv.reader(csvfile)  # 使用csv.reader读取csvfile中的文件
    with open(new_filename,'w',newline='') as newcsvfile:
        header = next(csv_reader)        # 读取第一行每一列的标题  
        csv_writer = csv.writer(newcsvfile) # 使用csv.writer写文件
        csv_writer.writerow(header)#写入第一行每一列的标题  
        for row in csv_reader:  
            if(row[-1] in new_Dir):#写入10个应用的数据
                csv_writer.writerow(row)
print('10个应用的应用名称和样本量：')
print('应用名称\t对于样本量')
sum=0  
for key in new_Dir:
    print(key,'\t',new_Dir[key])
    sum+=new_Dir[key]
print('总样本量：',sum)
          