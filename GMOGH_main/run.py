import numpy as np
import torch
from torch.optim import Adam
from functions import *
from pymoo.factory import get_problem
from pymoo.indicators.hv import HV
from obj_function import *
import time
from scipy.io import loadmat
import matplotlib.pyplot as plt
import scipy.io as scio

#load data
#data = loadmat("/home/home_node6_1/lry/Toward_Convergence/GMOGH1218/Urban_F210.mat")
data = loadmat('/home/home_node6_1/lry/Toward_Convergence/real data/jasperRidge2_F224_2.mat')
data1 = loadmat('/home/home_node6_1/lry/Toward_Convergence/GMOGH1218/data_example.mat')
#data2 = loadmat('/home/home_node6_1/lry/Toward_Convergence/GMOGH1218/end6_groundTruth.mat')
cur_problem = 'zdt1'
run_num = 0

def setup_device():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        
        # 设置CUDA优化
        torch.backends.cudnn.benchmark = True  # 加速卷积运算
        torch.backends.cudnn.deterministic = False  # 允许非确定性算法以获得更好性能
    else:
        device = torch.device('cpu')
    
    return device


if __name__ == "__main__":

    # 在main函数开始时调用
    device = setup_device()

    # 参数设置
    L = 224  # 波段数
    M = 498   # 光谱库大小
    N = 10000  # 像素数
    p = 4    # 期望选择的端元数
    batch_size = 10  # 粒子数
    alpha = 100
    beta = 0.01
    
    Y = data['Y']
    A = data1["A"]
    print(f"数据形状: Y={Y.shape}, A={A.shape}")

    A_max = A.max()
    A = A / (A_max + 1e-10)

    # 2. 对观测数据 y 进行归一化
    # 通常建议按像素归一化，或者全局归一化
    Y_max = Y.max()
    Y = Y / (Y_max + 1e-10)

    y_tensor = torch.tensor(Y.astype('float32'), requires_grad=True)
    A_tensor = torch.tensor(A.astype('float32'), requires_grad=True)
    
    # 创建索引矩阵
    x = torch.nn.Parameter(torch.randn(batch_size, M, p) * 10.0)
        
    x.requires_grad_(True)
    
    optimizer = Adam([x], lr=2e-3, weight_decay=1e-5)
    
    # 获取参考点（用于超体积计算）
    ref_point = get_ref_point('unmixing')
    hv_indicator = HV(ref_point=ref_point)
    
    # 优化过程
    iters = 50
    start_time = time.time()
    hv_results = []
    best_solutions = []
    sre_history = []
    
    for i in range(iters):
        # 计算两个目标函数
        tau = max(0.01, 1.0 * (0.98 ** i))
        usehard = True if i > 150 else False
        loss_recon, loss_sparse, binary_index, Y_recon, X_l , E_l= loss_function(
            tau,usehard, x, y_tensor, A_tensor, p=p, use_binary=True, beta=0.7
        )

        #print(f"loss_recon shape: {loss_recon.shape}")
        #print(f"loss_sparse shape: {loss_sparse.shape}")
        
        # 保存损失用于分析
        pfront = torch.cat([loss_recon.unsqueeze(1), loss_sparse.unsqueeze(1)], dim=1)
        pfront = pfront.detach().cpu().numpy()
        
        # 计算超体积（HV）
        #hvi = hv.calc(losses_np)
        hvi = hv_indicator(pfront)
        hv_results.append(hvi)
        
        # 每5次迭代显示一次进度
        if i % 5 == 0:
            avg_recon = loss_recon.mean().item()
            avg_sparse = loss_sparse.mean().item()
            print(f"Iteration {i}: Recon Loss={avg_recon:.4f}, "
                  f"Sparse Loss={avg_sparse:.2f}, HV={hvi:.4f}")
            
            # 保存最佳解
            best_idx = torch.argmin(loss_recon + loss_sparse)
            best_solutions.append(x[best_idx].detach().clone())

            #Y_recon = Y_recon
            Y_recon_max = Y_recon.max()
            Y_recon1 = Y_recon / (Y_recon_max + 1e-10)
                

        # 计算第一个目标的梯度
        loss_recon.sum().backward(retain_graph=True)
        grad_1 = x.grad.detach().clone()
        x.grad.zero_()
        
        # 计算第二个目标的梯度
        loss_sparse.sum().backward(retain_graph=True)
        grad_2 = x.grad.detach().clone()
        x.grad.zero_()
        
        # 梯度归一化（可选）
        grad_1 = torch.nn.functional.normalize(grad_1, dim=0)
        grad_2 = torch.nn.functional.normalize(grad_2, dim=0)

        #print(f"grad_1 shape: {grad_1.shape}")
        #print(f"grad_2 shape: {grad_2.shape}")
        
        # 使用MOO-SVGD计算组合梯度
        optimizer.zero_grad()
        losses = torch.cat([loss_recon.unsqueeze(1), loss_sparse.unsqueeze(1)], dim=1)
        x.grad = get_gradient(alpha*grad_1, beta*grad_2, x, losses)
        #x.grad = grad_1
        optimizer.step()
    
    # 输出最终结果
    print(f"\n优化完成！")
    print(f"总时间: {time.time()-start_time:.2f}秒")
    print(f"最终HV值: {hv_results[-1]:.4f}")
    
    # 分析最佳解
    best_x = best_solutions[-1].unsqueeze(0)  # 添加batch维度
    loss_recon_best, loss_sparse_best, binary_index, Y_recon, X_l, E_l  = loss_function(0.1,True, best_x, y_tensor, A_tensor, p=p)
    
    print(f"\n最佳解:")
    print(f"重构误差: {loss_recon_best.item():.6f}")
    print(f"稀疏误差: {loss_sparse_best.item():.2f}")
    
    # 显示选择的端元
    # index_prob = torch.sigmoid(best_x[0, :M])
    # selected_indices = torch.topk(index_prob, p).indices
    index = binary_index[0]
    print(f"\n选择的端元索引: {index}")
    print(index.shape)

    print(Y_recon.shape)
    print(best_x.shape)
    print(X_l[0].shape)
    print(E_l[0].shape)
    print(f"E_i mean: {E_l[0].mean().item():.4f}, y mean: {Y_recon.mean().item():.4f}")

    abundance = X_l[0].reshape(p,100,100)
    endmember = E_l[0]

    for i in range(p):
        plt.imshow(abundance[i,:,:].detach().numpy())
        plt.show()
        plt.savefig('/home/home_node6_1/lry/Toward_Convergence/GMOGH1218/result/1219jaspernum10' +str(iters)+str(i)+"thabundance.jpg")  

    matpath = '/home/home_node6_1/lry/Toward_Convergence/GMOGH1218/result/1219jaspernum10'+str(iters)+'result.mat'
    scio.savemat(matpath, \
                 {'Abundance' : abundance.cpu().detach().numpy(),
                  'endmember' : endmember.cpu().detach().numpy(), 
                  'Y_hat' : Y_recon.cpu().detach().numpy()})


    


