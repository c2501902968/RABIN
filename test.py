import torch

# 1. 查看 PyTorch 版本（确认是否安装）
print(f"PyTorch 版本: {torch.__version__}")

# 2. 检查 CUDA 是否可用（核心：True 表示能用 GPU，False 是仅 CPU）
print(f"CUDA 是否可用: {torch.cuda.is_available()}")

# 3. 查看 CUDA 版本（PyTorch 内置的 CUDA 版本）
if torch.cuda.is_available():
    print(f"PyTorch 绑定的 CUDA 版本: {torch.version.cuda}")
    print(f"可用 GPU 数量: {torch.cuda.device_count()}")
    print(f"当前使用的 GPU: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️  未检测到可用的 CUDA，仅能使用 CPU 运行")

import torch_scatter
print(f"torch_scatter 版本: {torch_scatter.__version__}")
# 简单测试功能，无报错即正常
x = torch.randn(4, 8).cuda()  # 用 GPU 张量测试
index = torch.tensor([0, 1, 0, 1]).cuda()
out = torch_scatter.scatter(x, index, dim=0, reduce='sum')
print("torch_scatter 功能测试正常，输出形状:", out.shape)