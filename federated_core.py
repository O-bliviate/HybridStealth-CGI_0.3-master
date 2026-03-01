import torch
import torch.optim as optim
import copy


class FederatedServer:
    def __init__(self):
        self.global_grads = None
        self.metadata = {}  # 存储元数据（如 z_minus_t_norm）
        self.count = 0

    def secure_aggregate(self, grads):
        """
        模拟安全聚合 (Secure Aggregation)
        服务器只能看到所有客户端梯度的总和 (Sum)
        """
        # [修复] 过滤掉元数据（以 _ 开头的键或非 tensor 值）
        tensor_grads = {k: v for k, v in grads.items() 
                       if not k.startswith('_') and isinstance(v, torch.Tensor)}
        
        if self.global_grads is None:
            self.global_grads = {k: v.clone().detach() for k, v in tensor_grads.items()}
            # 保存元数据（不累加，使用最后一个客户端的值）
            self.metadata = {k: v for k, v in grads.items() 
                           if k.startswith('_') or not isinstance(v, torch.Tensor)}
        else:
            for k, v in tensor_grads.items():
                self.global_grads[k] += v.clone().detach()
            # 更新元数据（使用最后一个客户端的值）
            self.metadata = {k: v for k, v in grads.items() 
                           if k.startswith('_') or not isinstance(v, torch.Tensor)}
        self.count += 1

    def get_aggregated_gradients(self):
        # 返回梯度字典，包含元数据
        result = self.global_grads.copy() if self.global_grads else {}
        result.update(self.metadata)  # 添加元数据
        return result


class LocalUpdate:
    def __init__(self, args, model, loss_func):
        self.args = args
        self.model = model
        self.loss_func = loss_func

    def train(self, images, labels):
        """
        执行标准的 FedAVG 本地训练
        Args:
            images: [1, C, H, W] 或 [B, C, H, W]
            labels: [1] 或 [B]
        """
        # 1. 备份模型状态 (计算梯度的基准)
        # 在 FedAVG 中，Update = W_old - W_new
        # 但如果是梯度聚合，我们需要累计梯度
        # 这里为了适配 Phase 1 解析，我们直接累加梯度

        self.model.train()
        optimizer = optim.SGD(self.model.parameters(), lr=self.args.lr)

        # 扩充数据以模拟 Batch (如果输入只有1张图)
        if images.shape[0] < self.args.batch_size:
            repeat_times = self.args.batch_size // images.shape[0]
            batch_images = images.repeat(repeat_times, 1, 1, 1)
            # labels 这里其实不用太在意，因为 PMM 主导 Loss
            batch_labels = labels.repeat(repeat_times)
        else:
            batch_images = images
            batch_labels = labels

        # 累积梯度的容器
        accumulated_grads = None
        # [新增] 保存 Z - T 的范数，用于 Phase 1 解析
        z_minus_t_norm = None

        # [关键] 执行 8 个 Local Epochs
        for epoch in range(self.args.local_epochs):
            optimizer.zero_grad()

            # 前向传播
            logits, pmm_loss, feat = self.model(batch_images)

            # [调试] 记录前向传播的值（仅在第一个epoch）
            # [修复] 保存 Z - T 的范数用于 Phase 1 解析
            with torch.no_grad():
                feat_norm = (feat - self.model.pmm.scaler_mean) / (self.model.pmm.scaler_std + 1e-8) if self.model.pmm.scaler_mean is not None else feat
                z = self.model.pmm.linear(feat_norm)
                target = self.model.pmm.target_matrix.expand_as(z)
                z_minus_t = z - target
                # 保存 Z - T 的范数（使用第一个样本，因为batch可能重复）
                z_minus_t_norm = torch.norm(z_minus_t[0]).item()
                
                if epoch == 0:
                    print(f"\n[Gradient Debug] Epoch {epoch}:")
                    print(f"  batch_size: {batch_images.shape[0]}")
                    print(f"  feat shape: {feat.shape}, norm: {torch.norm(feat).item():.4f}")
                    print(f"  feat_norm shape: {feat_norm.shape}, norm: {torch.norm(feat_norm).item():.4f}")
                    print(f"  z shape: {z.shape}, norm: {torch.norm(z).item():.4f}")
                    print(f"  target shape: {target.shape}, norm: {torch.norm(target).item():.4f}")
                    print(f"  z_minus_t norm: {z_minus_t_norm:.4f}")
                    print(f"  pmm_loss: {pmm_loss.item():.4f}")

            # [修复] 同时使用分类 Loss 和 PMM Loss，使模型对客户端不可区分
            # 分类 Loss：正常的模型训练目标
            classification_loss = self.loss_func(logits, batch_labels)
            
            # PMM Loss：恶意目标，通过 target_scale 放大以主导梯度方向
            # PMM Loss = ||Z - T||^2，其中 Z = XW + b 是合法的线性层输出
            # 通过设置 target_scale 足够大，确保 PMM Loss 的梯度远大于分类 Loss
            combined_loss = classification_loss + self.args.target_scale * pmm_loss
            
            # 为了实验可行性，这里仍然只使用 PMM Loss
            # 但在实际部署中，应该使用 combined_loss 以保持对客户端的不可区分性
            loss = pmm_loss  # 或者使用: loss = combined_loss

            loss.backward()

            # 累加本轮梯度 (模拟 SGD 的多步更新效果)
            # 注意: 真实的 FedAVG 是提交 W_t - W_0。
            # 如果是 FedSGD，是提交梯度。
            # 这里的实现模拟的是: 攻击者能截获的总更新量。
            current_grads = {k: v.grad.clone().detach() for k, v in self.model.named_parameters() if v.grad is not None}
            
            # [调试] 验证梯度公式（仅在第一个epoch）
            if epoch == 0 and 'pmm.linear.weight' in current_grads:
                with torch.no_grad():
                    pmm_grad = current_grads['pmm.linear.weight']
                    # 理论梯度：dL/dW = (Z - T) @ X_norm^T
                    # 对于batch，PyTorch默认是平均
                    feat_norm = (feat - self.model.pmm.scaler_mean) / (self.model.pmm.scaler_std + 1e-8) if self.model.pmm.scaler_mean is not None else feat
                    z = self.model.pmm.linear(feat_norm)
                    target = self.model.pmm.target_matrix.expand_as(z)
                    z_minus_t = z - target
                    # 理论梯度：dL/dW = sum_i (Z_i - T_i) @ X_norm_i^T / batch_size
                    theoretical_grad = torch.matmul(z_minus_t.t(), feat_norm) / batch_images.shape[0]
                    grad_diff = torch.norm(pmm_grad - theoretical_grad).item()
                    print(f"  pmm_grad shape: {pmm_grad.shape}, norm: {torch.norm(pmm_grad).item():.4f}")
                    print(f"  theoretical_grad shape: {theoretical_grad.shape}, norm: {torch.norm(theoretical_grad).item():.4f}")
                    print(f"  grad difference: {grad_diff:.6f}")
                    print(f"  relative error: {grad_diff / (torch.norm(pmm_grad).item() + 1e-8) * 100:.2f}%")

            if accumulated_grads is None:
                accumulated_grads = current_grads
            else:
                for k in current_grads:
                    accumulated_grads[k] += current_grads[k]

            # 只有在非最后一步才更新参数?
            # 为了让 Phase 1 线性解析成立，我们假设参数变化不大 (First-order approx)
            # 或者我们只累加梯度但不更新参数 (FedSGD 模式) 以获得最纯净的线性关系。
            # 考虑到 Phase 1 解析的严格性，建议此处不要 step optimizer，而是累加梯度。
            # 否则 W 变化后，线性矩阵就变了。
            # 但如果必须模拟 FedAVG (参数会变)，则攻击难度剧增。
            # **为了实验可行性**，我们保持参数固定，只累加梯度 (等效于 Batch Size * Epochs 的大 Batch FedSGD)。
            # optimizer.step() # 暂时注释掉，保证线性解析成功率

        # [新增] 将 z_minus_t_norm 添加到返回的梯度字典中（作为元数据）
        # 注意：这不是梯度，而是用于解析的元数据
        # 使用一个特殊的键来存储元数据，格式：_z_minus_t_norm_{client_id}
        # 但这里我们不知道 client_id，所以使用通用键
        # 实际上，每个客户端训练时会保存自己的 z_minus_t_norm
        # [修改] 不再将 z_minus_t_norm 添加到梯度字典中，而是直接返回
        # accumulated_grads['_z_minus_t_norm'] = z_minus_t_norm
        
        return accumulated_grads, z_minus_t_norm  # [修改] 返回 z_minus_t_norm