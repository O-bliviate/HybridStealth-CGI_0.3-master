"""
PMM (Parsable Malicious Module) 预训练脚本
使用元学习训练 PMM 模块，使其能够从梯度中解析特征
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets, transforms
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
from loguru import logger

from pmm_modules import ParsableLinear


def train_pmm(root_path='./data', device='cuda', num_targets=50):
    """
    训练 PMM 模块
    使用 Non-IID 数据分布进行元学习训练
    """
    logger.info("开始训练 PMM 模块...")
    
    # 创建保存目录
    weights_dir = os.path.join(root_path, 'model_weights')
    os.makedirs(weights_dir, exist_ok=True)
    
    # 加载 CIFAR-100 数据集
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5071, 0.4867, 0.4408], [0.2673, 0.2564, 0.2762])
    ])
    
    train_dataset = datasets.CIFAR100(
        root=os.path.join(root_path, 'data'),
        train=True,
        download=True,
        transform=transform
    )
    
    # 使用 ResNet18 特征提取器
    base_model = torchvision.models.resnet18(pretrained=False)
    base_model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    base_model.maxpool = nn.Identity()
    base_model.fc = nn.Identity()
    base_model = base_model.to(device)
    base_model.eval()
    
    # 提取特征
    logger.info("提取特征...")
    features_list = []
    labels_list = []
    
    dataloader = DataLoader(train_dataset, batch_size=256, shuffle=False, num_workers=4)
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            feat = base_model.conv1(images)
            feat = base_model.bn1(feat)
            feat = base_model.relu(feat)
            feat = base_model.layer1(feat)
            feat = base_model.layer2(feat)
            feat = base_model.layer3(feat)
            feat = base_model.layer4(feat)
            feat = base_model.avgpool(feat)
            feat = torch.flatten(feat, 1)
            features_list.append(feat.cpu())
            labels_list.append(labels)
    
    all_features = torch.cat(features_list, dim=0).numpy()
    all_labels = torch.cat([torch.tensor(l) for l in labels_list], dim=0).numpy()
    
    # 标准化特征
    scaler = StandardScaler()
    all_features_scaled = scaler.fit_transform(all_features)

    # 保存 scaler
    scaler_path = os.path.join(weights_dir, 'scaler.gz')
    joblib.dump(scaler, scaler_path)
    logger.info(f"保存 Scaler 到 {scaler_path}")
    
    # 创建 PMM 模块
    input_dim = 512
    output_dim = 512
    pmm = ParsableLinear(input_dim, output_dim, device=device, root_path=root_path)
    pmm = pmm.to(device)
    
    # 生成目标矩阵（每个客户端一个目标）
    # 使用随机正交矩阵确保目标之间相互独立
    targets = []
    for i in range(num_targets):
        # 生成随机目标向量
        target = torch.randn(output_dim).to(device)
        target = target / torch.norm(target)  # 归一化
        targets.append(target)
    
    all_targets = torch.stack(targets, dim=0)
    
    # 训练 PMM
    optimizer = optim.Adam(pmm.parameters(), lr=0.001)

    criterion = nn.MSELoss()
    
    # 使用部分数据进行训练（模拟 Non-IID）
    num_train_samples = min(10000, len(all_features_scaled))
    train_indices = np.random.choice(len(all_features_scaled), num_train_samples, replace=False)
    train_features = torch.from_numpy(all_features_scaled[train_indices]).float().to(device)
    
    logger.info("开始训练 PMM...")
    num_epochs = 50
    batch_size = 256
    
    for epoch in range(num_epochs):
        pmm.train()
        total_loss = 0
        
        # 随机打乱数据
        indices = torch.randperm(len(train_features))
        
        for i in range(0, len(train_features), batch_size):
            batch_indices = indices[i:i+batch_size]
            batch_features = train_features[batch_indices]
            
            # 随机选择一个目标
            target_idx = torch.randint(0, num_targets, (1,)).item()
            target = all_targets[target_idx]
            
            optimizer.zero_grad()
            
            # 前向传播
            output = pmm(batch_features)
            
            # 计算损失（目标是让输出接近 target）
            target_expanded = target.unsqueeze(0).expand_as(output)
            loss = criterion(output, target_expanded)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / (len(train_features) // batch_size)
            logger.info(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.6f}")
    
    # 保存权重、偏置和目标矩阵
    weights_path = os.path.join(weights_dir, 'pmm_weights.pth')
    bias_path = os.path.join(weights_dir, 'pmm_bias.pth')
    target_path = os.path.join(weights_dir, 'target_matrix.pth')
    
    torch.save(pmm.linear.weight.data, weights_path)
    torch.save(pmm.linear.bias.data, bias_path)
    torch.save(all_targets, target_path)
    
    logger.info(f"✅ PMM 训练完成！")
    logger.info(f"   权重保存到: {weights_path}")
    logger.info(f"   目标矩阵保存到: {target_path}")
    logger.info(f"   Scaler 保存到: {scaler_path}")


if __name__ == '__main__':
    # 配置 logger
    logger.add("pretrain_pmm.log", rotation="10 MB")
    
    # 训练 PMM
    train_pmm(root_path='./data', device='cuda' if torch.cuda.is_available() else 'cpu')
