# -*- coding: utf-8 -*-
import torch
from torch import nn


class GatingNetwork(nn.Module):
    """
    门控网络模块，用于动态融合共享特征和任务特定特征。

    该网络为每个任务学习一个权重（gate_weight），该权重在 [0, 1] 之间。
    最终的输出特征是共享特征和任务特定特征的加权和。

    融合公式:
    fused_feature = gate_weight * task_specific_feature + (1 - gate_weight) * shared_feature
    """

    def __init__(self, embedding_dim: int):
        """
        初始化门控网络。

        Args:
            embedding_dim (int): 输入特征的维度。
                               共享特征和任务特定特征都应具有此维度。
        """
        super().__init__()

        # 门控单元的输入是拼接后的共享特征和任务特定特征，因此维度是 embedding_dim * 2
        gate_input_dim = embedding_dim * 2

        # 为“语义分割”任务定义的门控单元
        self.semantic_gate = nn.Sequential(
            nn.Linear(gate_input_dim, 1),
            nn.Sigmoid()
        )

        # 为“实例分割”任务定义的门控单元
        self.instance_gate = nn.Sequential(
            nn.Linear(gate_input_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, shared_features: torch.Tensor,
                semantic_features: torch.Tensor,
                instance_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        执行前向传播，融合特征。

        Args:
            shared_features (torch.Tensor): 来自共享编码器的特征张量。
                                            Shape: (..., embedding_dim)
            semantic_features (torch.Tensor): 来自语义分割特定编码器的特征张量。
                                              Shape: (..., embedding_dim)
            instance_features (torch.Tensor): 来自实例分割特定编码器的特征张量。
                                              Shape: (..., embedding_dim)

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - fused_semantic_features (torch.Tensor): 融合后的语义特征。
                - fused_instance_features (torch.Tensor): 融合后的实例特征。
        """

        # --- 语义任务特征融合 ---
        # 1. 拼接共享特征和语义特定特征
        semantic_concat_features = torch.cat((shared_features, semantic_features), dim=-1)

        # 2. 计算语义任务的门控权重
        semantic_gate_weight = self.semantic_gate(semantic_concat_features)

        # 3. 根据权重进行加权融合
        fused_semantic_features = (semantic_gate_weight * semantic_features +
                                   (1 - semantic_gate_weight) * shared_features)

        # --- 实例任务特征融合 ---
        # 1. 拼接共享特征和实例特定特征
        instance_concat_features = torch.cat((shared_features, instance_features), dim=-1)

        # 2. 计算实例任务的门控权重
        instance_gate_weight = self.instance_gate(instance_concat_features)

        # 3. 根据权重进行加权融合
        fused_instance_features = (instance_gate_weight * instance_features +
                                   (1 - instance_gate_weight) * shared_features)

        return fused_semantic_features, fused_instance_features