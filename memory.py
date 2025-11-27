
# 导入必要的库
import torch
import torch.nn as nn
import torch.nn.functional as F
import faiss
from collections import defaultdict
import numpy as np



# 邻居检索与更新函数
# 作用：为每个样本在特征空间中找到最近邻，并将邻居信息写入数据集对象
def load_neighbor(args, memory, loader1, loader2, durations):
    memory.dict_mean()  # 对记忆库特征归一化
    k = 1 # 1 + int(durations * 5)  # 这里k=1，表示只找一个最近邻

    distance, neighbor_index = memory.search(k)  # 用faiss检索最近邻
    # print('using block=1')

    # 将邻居信息写入数据集对象，供后续训练使用
    loader1.dataset.update_neighbor(distance, neighbor_index)
    loader2.dataset.update_neighbor(distance, neighbor_index)



# 记忆库类
# 作用：存储所有样本的特征和伪标签，并支持最近邻检索
class MemoryBank(nn.Module):
    def __init__(self, N, c, cls_num, size=3):
        super(MemoryBank, self).__init__()
        self.memory = torch.FloatTensor(N, c)  # 存储所有样本的特征向量
        self.preds_mem = torch.LongTensor(N, )  # 存储所有样本的伪标签（记忆库标签）

        self.num_classes = cls_num  # 类别数
        self.size = size  # 记忆库大小（可选参数，未用）
        self.memory_mean = torch.FloatTensor(N, c)  # 归一化后的特征

    # 更新记忆库中指定索引的特征和标签
    def update(self, index, features, pred):
        self.memory[index] = features  # 更新特征
        self.preds_mem[index] = pred.long()  # 更新伪标签

    # 对所有特征做归一化，便于相似度检索
    def dict_mean(self):
        # TODO: normalization
        self.memory_mean = self.memory
        self.memory_mean = F.normalize(self.memory_mean, dim=1)

    # 最近邻检索，返回每个样本的最近邻距离和索引
    def search(self, topk=3):
        memory = self.memory_mean.cpu().numpy()  # 转为numpy，faiss要求
        n, dim = memory.shape[0], memory.shape[1]
        index = faiss.IndexFlatIP(dim)  # 余弦相似度（点积）索引
        # index = faiss.index_cpu_to_gpu(index)
        gpu_faiss = True
        if gpu_faiss:
            print('use gpu faiss')
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, device=0, index=index)
        else:
            print('use cpu faiss')
        index.add(memory)  # 建立索引
        distances, nei_indices = index.search(memory, topk+1) # 检索最近邻（包含自己）
        randk = np.random.randint(1, topk+1, size=(n,))  # 随机选一个邻居，避免总是同一个

        nei_indices = nei_indices[np.arange(n), randk]

        return  distances[np.arange(n), randk],\
                nei_indices
        # return nei_indices[:, 1]



# 测试用例：简单演示记忆库的用法
if __name__ == '__main__':
    m = MemoryBank(N=100, c=512, cls_num=10)
    idx, feats = torch.arange(100), torch.ones(100, 512)
    m.update(idx, feats, torch.zeros(100))
    m.update(idx, feats, torch.zeros(100))
    m.dict_mean()
    m.search(2)
