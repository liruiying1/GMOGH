import torch
import numpy as np
import pandas as pd
from scipy.io import loadmat
import torch.nn.functional as F


#load data
#data = loadmat("/home/home_node6_1/lry/Toward_Convergence/GMOGH1218/Urban_F210.mat")
data = loadmat('/home/home_node6_1/lry/Toward_Convergence/real data/jasperRidge2_F224_2.mat')
data1 = loadmat('/home/home_node6_1/lry/Toward_Convergence/GMOGH/data_example.mat')

library= data1["A"] #224*498
observation= data['Y']/1.0 

library = torch.from_numpy(library).float()
observation = torch.from_numpy(observation).float()

pinverse =  torch.pinverse(library)
parameter = torch.mm(pinverse,observation)

def binary(data, beta=0.7):
    """
    将连续值二值化为0或1
    data: 输入数据
    beta: 阈值
    """
    # 深拷贝以避免原地修改
    binary_data = data.clone()
    
    # 应用阈值
    binary_data[data < beta] = 0
    binary_data[data >= beta] = 1
    
    return binary_data


def calculate_abundance_ls(E, y, iters=10):
    """
    使用投影梯度法求解非负最小二乘 (NNLS)
    E: (L, p), y: (L, N) -> X: (p, N)
    """
    E_pinv = torch.linalg.pinv(E)
    X = torch.matmul(E_pinv, y)
    X = torch.clamp(X, min=0.0) # 初始非负
    
    EtE = torch.matmul(E.t(), E) # (p, p)
    Ety = torch.matmul(E.t(), y) # (p, N)
    
    lr_x = 1.0 / (torch.norm(EtE, p=2) + 1e-10)
    for _ in range(iters):
        grad = torch.matmul(EtE, X) - Ety
        X = torch.clamp(X - lr_x * grad, min=0.0)
    
    X = X / (X.sum(dim=0, keepdim=True) + 1e-12)
    return X

def loss_function(tau,usehard, x, y, A, p=4, use_binary=True, beta=0.7):
    """
    完全可微的损失函数
    x: (batch_size, M) - 端元选择参数
    y: (L, N) - 高光谱图像
    A: (L, M) - 光谱库
    """
    M = A.shape[1]  # 498
    L, N = y.shape  # 224, 10000
    batch_size = x.shape[0]

    recon_losses = []
    sparse_losses = []
    all_X_list = []
    all_E_list = []
    index_list = []
    
    for i in range(batch_size):
        a_i_logits = x[i,:,:]
        # tau 是温度参数，越小越接近 one-hot；hard=True 使输出为 one-hot 但梯度可导
        a_i = F.gumbel_softmax(a_i_logits, tau=tau, hard=usehard, dim=0) # (M, p)
        
        E_i = torch.matmul(A, a_i)  # (L, p)

        with torch.no_grad():
            scale = y.mean() / (E_i.mean() + 1e-10)

        E_i = E_i * scale
        # 计算丰度
        X_i = calculate_abundance_ls(E_i, y)  # (p, N)
        
        # 重构
        Y_recon = torch.matmul(E_i, X_i)  # (L, N)
        
        # 计算重构误差
        rmse = torch.sqrt(torch.mean((y - Y_recon) ** 2))
        recon_losses.append(rmse)

        #sparse = torch.mean(torch.abs(X_i))

        nonzero_count = torch.sum(1 - torch.exp(-a_i.abs() / 0.01))
        sparse = torch.norm((nonzero_count-p), 1)
        sparse_losses.append(sparse)

        indices = torch.where(a_i > 0.9)
        row_indices = indices[0]
        
        all_X_list.append(X_i)
        all_E_list.append(E_i)
        index_list.append(row_indices)

    recon_loss = torch.stack(recon_losses)
    sparse_loss = torch.stack(sparse_losses)  # (batch_size,)
    
    
    return recon_loss, sparse_loss, index_list, Y_recon, all_X_list, all_E_list


def get_ref_point(problem='unmixing'):
    """
    获取参考点（用于超体积计算）
    对于解混问题，我们期望两个损失都尽可能小
    """
    if problem == 'unmixing':
        # 这些值可以根据实际情况调整
        return np.array([0.3, 1.0])


