# -*- coding: utf-8 -*-
import pytorch_lightning as pl
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np


from .modules.brep_encoder import BrepEncoder
from .modules.attention_fusion import AttentionFusion


from .modules.utils.macro import *


class NonLinearClassifier(nn.Module):
    # --- 该辅助类未做修改，保持原样 ---
    def __init__(self, input_dim, num_classes, dropout=0.3):
        super().__init__()

        self.linear1 = nn.Linear(input_dim, 512, bias=False)
        self.bn1 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(512, 512, bias=False)
        self.bn2 = nn.BatchNorm1d(512)
        self.dp2 = nn.Dropout(p=dropout)
        self.linear3 = nn.Linear(512, 256, bias=False)
        self.bn3 = nn.BatchNorm1d(256)
        self.dp3 = nn.Dropout(p=dropout)
        self.linear4 = nn.Linear(256, num_classes)

        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.kaiming_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, inp):
        x = F.relu(self.bn1(self.linear1(inp)))
        x = self.dp1(x)
        x = F.relu(self.bn2(self.linear2(x)))
        x = self.dp2(x)
        x = F.relu(self.bn3(self.linear3(x)))
        x = self.dp3(x)
        x = self.linear4(x)
        # Softmax将在损失函数(CrossEntropyLoss)中隐式计算，这里返回logits
        return x





class Attention(nn.Module):
    # --- 该辅助类未做修改，保持原样 ---
    def __init__(self, in_channels):
        super().__init__()
        self.dense_weight = nn.Linear(in_channels, 1)
        self.dropout = nn.Dropout(0.1)

    def forward(self, inputs):
        stacked = torch.stack(inputs, dim=1)
        weights = self.dense_weight(stacked)
        weights = F.softmax(weights, dim=1)
        outputs = torch.sum(stacked * weights, dim=1)
        return outputs


# --- 修改开始 ---
# 将原有的 BrepSeg 类重构为 MultiTaskBrepNet
class MultiTaskBrepNet(pl.LightningModule):
    def __init__(self, args):
        super().__init__()
        self.save_hyperparameters()

        # 从args中获取任务相关参数
        self.num_semantic_classes = args.num_classes
        # 假设实例分割任务的类别数也通过args传入，如果未提供则默认与语义类别数相同
        self.num_instance_classes = getattr(args, 'num_instance_classes', args.num_classes)
        # 【新增】定义正交正则化损失的权重
        self.ortho_loss_weight = 0.1  # 这是一个可调节的超参数
        # 1. 实例化修改后的“共享+任务特定”编码器
        self.brep_encoder = BrepEncoder(
            num_degree=512,
            num_spatial=64,
            num_edge_dis=64,
            edge_type="multi_hop",
            multi_hop_max_dist=16,
            # 传入新的层数参数
            num_shared_layers=getattr(args, 'num_shared_layers', 4),
            num_task_specific_layers=getattr(args, 'num_task_specific_layers', 4),
            embedding_dim=args.dim_node,
            ffn_embedding_dim=args.d_model,
            num_attention_heads=args.n_heads,
            dropout=args.dropout,
            attention_dropout=args.attention_dropout,
            activation_dropout=args.act_dropout,
            layerdrop=0.1,
            encoder_normalize_before=True,
            pre_layernorm=True,
            apply_params_init=True,
            activation_fn="gelu",
        )

        # 2. 实例化注意力融合网络
        self.attention_fusion = AttentionFusion(embedding_dim=args.dim_node)

        # 3. 为每个任务实例化独立的 Attention 模块和分类头
        self.semantic_attention = Attention(args.dim_node)
        self.semantic_classifier = NonLinearClassifier(args.dim_node, self.num_semantic_classes, args.dropout)

        self.instance_attention = Attention(args.dim_node)
        self.instance_classifier = NonLinearClassifier(args.dim_node, self.num_instance_classes, args.dropout)
        self.criterion = nn.CrossEntropyLoss()
        # 用于存储验证和测试时的预测与标签
        self.semantic_preds = []
        self.semantic_labels = []
        self.instance_preds = []
        self.instance_labels = []

        # 标志位，确保验证信息只打印一次，避免刷屏
        self.validation_printed = False




    def forward(self, batch):
        """定义模型的核心前向传播逻辑"""

        # 1. 特征编码
        shared_features, semantic_features, instance_features, graph_rep = self.brep_encoder(batch)

        # 2. 特征融合
        # 提取节点特征 (去除全局图标记)
        shared_nodes = shared_features[:, 1:, :]
        semantic_nodes = semantic_features[:, 1:, :]
        instance_nodes = instance_features[:, 1:, :]

        fused_semantic_nodes, fused_instance_nodes = self.attention_fusion(shared_nodes, semantic_nodes, instance_nodes)

        # 3. 准备用于 Attention 的特征
        padding_mask = batch["padding_mask"]
        padding_mask_ = ~padding_mask
        num_nodes_per_graph = torch.sum(padding_mask_.long(), dim=-1)

        # 提取有效的节点特征（去除padding部分）
        node_pos = torch.where(padding_mask == False)

        # 检查 node_pos 是否为空，如果为空则提前返回，避免后续索引空张量
        if node_pos[0].numel() == 0:
            # 返回空的logits，让损失函数处理空批次的情况
            return torch.empty(0, self.num_semantic_classes, device=batch["node_data"].device), torch.empty(0,
                                                                                                            self.num_instance_classes,
                                                                                                            device=
                                                                                                            batch[
                                                                                                                "node_data"].device)

        # 语义任务
        semantic_z_nodes = fused_semantic_nodes[node_pos]
        semantic_graph_rep = graph_rep.repeat_interleave(num_nodes_per_graph, dim=0)
        semantic_z = self.semantic_attention([semantic_z_nodes, semantic_graph_rep])
        semantic_logits = self.semantic_classifier(semantic_z)

        # 实例任务
        instance_z_nodes = fused_instance_nodes[node_pos]
        instance_graph_rep = graph_rep.repeat_interleave(num_nodes_per_graph, dim=0)
        instance_z = self.instance_attention([instance_z_nodes, instance_graph_rep])
        instance_logits = self.instance_classifier(instance_z)

        return semantic_logits, instance_logits, semantic_nodes, instance_nodes

    def training_step(self, batch, batch_idx):
        self.train()  # 确保所有模块都处于训练模式
        torch.cuda.empty_cache()

        # 【修改】接收新增的原始特征张量
        semantic_logits, instance_logits, semantic_nodes, instance_nodes = self.forward(batch)

        # 如果logits为空（因为空批次），则返回None让Lightning跳过该步骤
        if semantic_logits.numel() == 0:
            return None

        semantic_labels = batch["label_feature"].long()
        instance_labels = batch["instance_label"].long()

        # 直接使用原始的 logits 和整数标签
        loss_semantic = self.criterion(semantic_logits, semantic_labels)
        loss_instance = self.criterion(instance_logits, instance_labels)

        # 【新增】计算正交性正则化损失
        loss_ortho = 0.0
        # 提取padding_mask以仅对有效节点计算损失
        padding_mask = batch["padding_mask"]
        valid_nodes_mask = ~padding_mask

        # 确保批次中存在有效节点
        if valid_nodes_mask.any():
            semantic_features_valid = semantic_nodes[valid_nodes_mask]
            instance_features_valid = instance_nodes[valid_nodes_mask]

            # 1. L2标准化特征向量
            semantic_features_norm = F.normalize(semantic_features_valid, p=2, dim=1)
            instance_features_norm = F.normalize(instance_features_valid, p=2, dim=1)

            # 2. 计算余弦相似度（即标准化后向量的点积）的平方的均值
            # 目标是让余弦相似度趋近于0
            cos_sim = (semantic_features_norm * instance_features_norm).sum(dim=1)
            loss_ortho = torch.mean(cos_sim ** 2)

        # 【修改】应用几何平均损失并加入正交正则化项
        main_loss = torch.sqrt(loss_semantic * loss_instance + 1e-6)
        total_loss = main_loss + self.ortho_loss_weight * loss_ortho

        # 日志记录
        self.log("train_loss", total_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_loss_semantic", loss_semantic, on_step=False, on_epoch=True)
        self.log("train_loss_instance", loss_instance, on_step=False, on_epoch=True)
        self.log("train_loss_ortho", loss_ortho, on_step=False, on_epoch=True)

        return total_loss

    def validation_step(self, batch, batch_idx):
        self.eval()  # 确保所有模块都处于评估模式
        torch.cuda.empty_cache()

        semantic_logits, instance_logits, _, _ = self.forward(batch)

        if semantic_logits.numel() == 0:
            return None

        semantic_labels = batch["label_feature"].long()
        instance_labels = batch["instance_label"].long()
        loss_semantic = self.criterion(semantic_logits, semantic_labels)
        loss_instance = self.criterion(instance_logits, instance_labels)

        total_loss = torch.sqrt(loss_semantic * loss_instance + 1e-6)

        self.log("eval_loss", total_loss, on_step=False, on_epoch=True, prog_bar=True)

        # 存储预测和标签用于 epoch_end 计算指标
        semantic_preds = torch.argmax(semantic_logits, dim=-1)
        self.semantic_preds.append(semantic_preds.cpu())
        self.semantic_labels.append(semantic_labels.cpu())

        instance_preds = torch.argmax(instance_logits, dim=-1)
        self.instance_preds.append(instance_preds.cpu())
        self.instance_labels.append(instance_labels.cpu())

        return total_loss

    def validation_epoch_end(self, val_step_outputs):
        # 如果没有有效的step输出，则直接返回
        if not self.semantic_preds:
            return

        # 语义分割指标
        preds_np = torch.cat(self.semantic_preds).numpy()
        labels_np = torch.cat(self.semantic_labels).numpy()
        self.semantic_preds.clear()
        self.semantic_labels.clear()
        semantic_acc = np.mean((preds_np == labels_np).astype(int))
        self.log("semantic_accuracy", semantic_acc)

        # 实例分割指标
        preds_np = torch.cat(self.instance_preds).numpy()
        labels_np = torch.cat(self.instance_labels).numpy()
        self.instance_preds.clear()
        self.instance_labels.clear()
        instance_acc = np.mean((preds_np == labels_np).astype(int))
        self.log("instance_accuracy", instance_acc)

    # test_step 和 test_epoch_end 可以仿照 validation_step 和 validation_epoch_end 来实现
    def test_step(self, batch, batch_idx):
        # 与 validation_step 逻辑类似
        self.eval()
        semantic_logits, instance_logits, _, _ = self.forward(batch)

        if semantic_logits.numel() == 0:
            return

        semantic_labels = batch["label_feature"].long()
        instance_labels = batch["instance_label"].long()

        # 存储预测和标签
        semantic_preds = torch.argmax(semantic_logits, dim=-1)
        self.semantic_preds.append(semantic_preds.cpu())
        self.semantic_labels.append(semantic_labels.cpu())

        instance_preds = torch.argmax(instance_logits, dim=-1)
        self.instance_preds.append(instance_preds.cpu())
        self.instance_labels.append(instance_labels.cpu())

    def test_epoch_end(self, outputs):
        if not self.semantic_preds:
            print("--- Test Results: No data processed ---")
            return

        print("--- Test Results ---")
        # 语义分割指标
        preds_np = torch.cat(self.semantic_preds).numpy()
        labels_np = torch.cat(self.semantic_labels).numpy()
        self.semantic_preds.clear()
        self.semantic_labels.clear()
        semantic_acc = np.mean((preds_np == labels_np).astype(int))
        self.log("test_semantic_accuracy", semantic_acc)
        print(f"Semantic Segmentation Accuracy: {semantic_acc:.4f}")

        # 实例分割指标
        preds_np = torch.cat(self.instance_preds).numpy()
        labels_np = torch.cat(self.instance_labels).numpy()
        self.instance_preds.clear()
        self.instance_labels.clear()
        instance_acc = np.mean((preds_np == labels_np).astype(int))
        self.log("test_instance_accuracy", instance_acc)
        print(f"Instance Segmentation Accuracy: {instance_acc:.4f}")

    def configure_optimizers(self):
        # --- 优化器和学习率调度器未做修改，保持原样 ---
        optimizer = torch.optim.AdamW(self.parameters(), lr=0.002, betas=(0.99, 0.999))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5,
                                                               threshold=0.0001, threshold_mode='rel',
                                                               min_lr=0.000001, cooldown=2, verbose=False)

        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1, "monitor": "eval_loss"}
                }

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_idx, optimizer_closure, on_tpu, using_native_amp,
                       using_lbfgs):
        # --- 学习率 warm up 策略未做修改，保持原样 ---
        optimizer.step(closure=optimizer_closure)
        if self.trainer.global_step < 5000:
            lr_scale = min(1.0, float(self.trainer.global_step + 1) / 5000.0)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_scale * 0.002
# --- 修改结束 ---