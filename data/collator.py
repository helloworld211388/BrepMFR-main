# -*- coding: utf-8 -*-
import torch
import dgl
import sys

sys.path.append('..')
from models.modules.utils.macro import *


# --- 填充函数未做修改，保持原样 ---
def pad_mask_unsqueeze(x, padlen):
    xlen = x.size(0)
    if xlen < padlen:
        new_x = x.new_ones([padlen], dtype=x.dtype)
        new_x[:xlen] = x
        x = new_x
    return x.unsqueeze(0)


def pad_1d_unsqueeze(x, padlen):
    x = x + 1
    xlen = x.size(0)
    if xlen < padlen:
        new_x = x.new_zeros([padlen], dtype=x.dtype)
        new_x[:xlen] = x
        x = new_x
    return x.unsqueeze(0)


def pad_2d_float_unsqueeze(x, padlen):
    xlen = x.size(0)
    if xlen < padlen:
        new_x = x.new_zeros([padlen, padlen], dtype=x.dtype)
        new_x[:xlen, :xlen] = x
        x = new_x
    return x.unsqueeze(0)


def pad_face_unsqueeze(x, padlen):
    xlen = x.size(0)
    if xlen < padlen:
        new_x = x.new_zeros([padlen], dtype=x.dtype)
        new_x[:xlen] = x
        x = new_x
    return x.unsqueeze(0)


def pad_attn_bias_unsqueeze(x, padlen):
    xlen = x.size(0)
    if xlen < padlen:
        new_x = x.new_zeros([padlen, padlen], dtype=x.dtype).fill_(float("-inf"))
        new_x[:xlen, :xlen] = x
        new_x[xlen:, :xlen] = 0
        x = new_x
    return x.unsqueeze(0)


def pad_spatial_pos_unsqueeze(x, padlen):
    x = x + 1
    xlen = x.size(0)
    if xlen < padlen:
        new_x = x.new_zeros([padlen, padlen], dtype=x.dtype)
        new_x[:xlen, :xlen] = x
        x = new_x
    return x.unsqueeze(0)


def pad_d2_pos_unsqueeze(x, padlen):
    xlen = x.size(0)
    if xlen < padlen:
        new_x = x.new_zeros([padlen, padlen, 64], dtype=x.dtype)
        new_x[:xlen, :xlen, :] = x
        x = new_x
    return x.unsqueeze(0)


def pad_ang_pos_unsqueeze(x, padlen):
    xlen = x.size(0)
    if xlen < padlen:
        new_x = x.new_zeros([padlen, padlen, 64], dtype=x.dtype)
        new_x[:xlen, :xlen, :] = x
        x = new_x
    return x.unsqueeze(0)


def pad_3d_unsqueeze(x, padlen1, padlen2, padlen3):
    xlen1, xlen2, xlen3 = x.size()
    if xlen1 < padlen1 or xlen2 < padlen2 or xlen3 < padlen3:
        new_x = -1 * x.new_ones([padlen1, padlen2, padlen3], dtype=x.dtype)
        new_x[:xlen1, :xlen2, :xlen3] = x
        x = new_x
    return x.unsqueeze(0)


def collator(items, multi_hop_max_dist, spatial_pos_max):
    items = [
        (
            item.graph,
            item.node_data,
            item.face_area,
            item.face_type,
            item.face_loop,
            item.face_adj,
            item.centroid,
            item.curvature,
            item.inner_loops,
            item.adj_stats,
            item.edge_data,
            item.edge_type,
            item.edge_len,
            item.edge_ang,
            item.edge_conv,
            item.node_degree,
            item.attn_bias,
            item.spatial_pos,
            item.d2_distance,
            item.angle_distance,
            item.centroid_distance,
            item.edge_path[:, :, :multi_hop_max_dist],
            item.label_feature,
            # --- 修改开始 ---
            item.instance_label,  # 1. 从每个图对象中提取 instance_label
            # --- 修改结束 ---
            item.data_id
        )
        for item in items
    ]

    (
        graphs,
        node_datas,
        face_areas,
        face_types,
        face_loops,
        face_adjs,
        centroids,
        curvatures,
        inner_loops_list,
        adj_stats_list,
        edge_datas,
        edge_types,
        edge_lens,
        edge_angs,
        edge_convs,
        node_degrees,
        attn_biases,
        spatial_poses,
        d2_distances,
        angle_distances,
        centroid_distances,
        edge_paths,
        label_features,
        # --- 修改开始 ---
        instance_labels,  # 2. 解包 instance_labels 列表
        # --- 修改结束 ---
        data_ids
    ) = zip(*items)

    for idx, _ in enumerate(attn_biases):
        attn_biases[idx][1:, 1:][spatial_poses[idx] >= spatial_pos_max] = float("-inf")

    max_node_num = max(i.size(0) for i in node_datas)
    max_edge_num = max(i.size(0) for i in edge_datas)
    max_dist = max(i.size(-1) for i in edge_paths)
    max_dist = max(max_dist, multi_hop_max_dist)

    padding_mask_list = [torch.zeros([i.size(0)], dtype=torch.bool) for i in node_datas]
    padding_mask = torch.cat([pad_mask_unsqueeze(i, max_node_num) for i in padding_mask_list])

    edge_padding_mask_list = [torch.zeros([i.size(0)], dtype=torch.bool) for i in edge_datas]
    edge_padding_mask = torch.cat([pad_mask_unsqueeze(i, max_edge_num) for i in edge_padding_mask_list])

    node_data = torch.cat([i for i in node_datas])
    face_area = torch.cat([i for i in face_areas])
    face_type = torch.cat([i for i in face_types])
    face_loop = torch.cat([i for i in face_loops])
    face_adj = torch.cat([i for i in face_adjs])
    centroid = torch.cat([i for i in centroids])
    curvature = torch.cat([i for i in curvatures])
    inner_loops = torch.cat([i for i in inner_loops_list])
    adj_stats = torch.cat([i for i in adj_stats_list])
    edge_data = torch.cat([i for i in edge_datas])
    edge_type = torch.cat([i for i in edge_types])
    edge_len = torch.cat([i for i in edge_lens])
    edge_ang = torch.cat([i for i in edge_angs])
    edge_conv = torch.cat([i for i in edge_convs])

    edge_path = torch.cat(
        [pad_3d_unsqueeze(i, max_node_num, max_node_num, max_dist) for i in edge_paths]
    ).long()

    attn_bias = torch.cat(
        [pad_attn_bias_unsqueeze(i, max_node_num + 1) for i in attn_biases]
    )

    spatial_pos = torch.cat(
        [pad_spatial_pos_unsqueeze(i, max_node_num) for i in spatial_poses]
    )
    d2_distance = torch.cat(
        [pad_d2_pos_unsqueeze(i, max_node_num) for i in d2_distances]
    )
    angle_distance = torch.cat(
        [pad_ang_pos_unsqueeze(i, max_node_num) for i in angle_distances]
    )
    centroid_distance = torch.cat(
        [pad_2d_float_unsqueeze(i, max_node_num) for i in centroid_distances]
    )

    in_degree = torch.cat([i for i in node_degrees])
    centroid = torch.cat([i for i in centroids])
    curvature = torch.cat([i for i in curvatures])
    inner_loops = torch.cat([i for i in inner_loops_list])
    adj_stats = torch.cat([i for i in adj_stats_list])

    batched_graph = dgl.batch([i for i in graphs])

    batched_label_feature = torch.cat([i for i in label_features])

    # --- 修改开始 ---
    # 3. 对 instance_labels 进行批处理，方式与 label_feature 相同
    batched_instance_label = torch.cat([i for i in instance_labels])
    # --- 修改结束 ---

    data_ids = torch.tensor([i for i in data_ids])

    batch_data = dict(
        padding_mask=padding_mask,
        edge_padding_mask=edge_padding_mask,
        graph=batched_graph,
        node_data=node_data,
        face_area=face_area,
        face_type=face_type,
        face_loop=face_loop,
        face_adj=face_adj,
        centroid=centroid,
        curvature=curvature,
        inner_loops=inner_loops,
        adj_stats=adj_stats,
        edge_data=edge_data,
        edge_type=edge_type,
        edge_len=edge_len,
        edge_ang=edge_ang,
        edge_conv=edge_conv,
        in_degree=in_degree,
        out_degree=in_degree,
        attn_bias=attn_bias,
        spatial_pos=spatial_pos,
        d2_distance=d2_distance,
        angle_distance=angle_distance,
        centroid_distance=centroid_distance,
        edge_path=edge_path,
        label_feature=batched_label_feature,
        # --- 修改开始 ---
        # 4. 将批处理后的 instance_label 添加到最终的 batch 字典中
        instance_label=batched_instance_label,
        # --- 修改结束 ---
        id=data_ids
    )
    return batch_data


# --- collator_st 函数的修改与 collator 类似 ---
def collator_st(items, multi_hop_max_dist, spatial_pos_max):
    # source_CAD
    items_source = [
        (
            item["source_data"].graph,
            item["source_data"].node_data,
            item["source_data"].face_area,
            item["source_data"].face_type,
            item["source_data"].face_loop,
            item["source_data"].face_adj,
            item["source_data"].centroid,
            item["source_data"].curvature,
            item["source_data"].inner_loops,
            item["source_data"].adj_stats,
            item["source_data"].edge_data,
            item["source_data"].edge_type,
            item["source_data"].edge_len,
            item["source_data"].edge_ang,
            item["source_data"].edge_conv,
            item["source_data"].in_degree,
            item["source_data"].attn_bias,
            item["source_data"].spatial_pos,
            item["source_data"].d2_distance,
            item["source_data"].angle_distance,
            item["source_data"].centroid_distance,
            item["source_data"].edge_path[:, :, :multi_hop_max_dist],
            item["source_data"].label_feature,
            # --- 修改开始 ---
            item["source_data"].instance_label,
            # --- 修改结束 ---
            item["source_data"].data_id
        )
        for item in items
    ]
    # target_CAD
    items_target = [
        (
            item["target_data"].graph,
            item["target_data"].node_data,
            item["target_data"].face_area,
            item["target_data"].face_type,
            item["target_data"].face_loop,
            item["target_data"].face_adj,
            item["target_data"].centroid,
            item["target_data"].curvature,
            item["target_data"].inner_loops,
            item["target_data"].adj_stats,
            item["target_data"].edge_data,
            item["target_data"].edge_type,
            item["target_data"].edge_len,
            item["target_data"].edge_ang,
            item["target_data"].edge_conv,
            item["target_data"].in_degree,
            item["target_data"].attn_bias,
            item["target_data"].spatial_pos,
            item["target_data"].d2_distance,
            item["target_data"].angle_distance,
            item["target_data"].centroid_distance,
            item["target_data"].edge_path[:, :, :multi_hop_max_dist],
            item["target_data"].label_feature,
            # --- 修改开始 ---
            item["target_data"].instance_label,
            # --- 修改结束 ---
            item["target_data"].data_id
        )
        for item in items
    ]
    items = items_source + items_target

    (
        graphs,
        node_datas,
        face_areas,
        face_types,
        face_loops,
        face_adjs,
        centroids,
        curvatures,
        inner_loops_list,
        adj_stats_list,
        edge_datas,
        edge_types,
        edge_lens,
        edge_angs,
        edge_convs,
        in_degrees,
        attn_biases,
        spatial_poses,
        d2_distancees,
        angle_distancees,
        centroid_distances,
        edge_paths,
        label_features,
        # --- 修改开始 ---
        instance_labels,
        # --- 修改结束 ---
        data_ids
    ) = zip(*items)

    for idx, _ in enumerate(attn_biases):
        attn_biases[idx][1:, 1:][spatial_poses[idx] >= spatial_pos_max] = float("-inf")

    batched_graph = dgl.batch([i for i in graphs])

    max_node_num = max(i.size(0) for i in node_datas)
    max_edge_num = max(i.size(0) for i in edge_datas)
    max_dist = max(i.size(-1) for i in edge_paths)
    max_dist = max(max_dist, multi_hop_max_dist)

    padding_mask_list = [torch.zeros([i.size(0)], dtype=torch.bool) for i in node_datas]
    padding_mask = torch.cat([pad_mask_unsqueeze(i, max_node_num) for i in padding_mask_list])

    edge_padding_mask_list = [torch.zeros([i.size(0)], dtype=torch.bool) for i in edge_datas]
    edge_padding_mask = torch.cat([pad_mask_unsqueeze(i, max_edge_num) for i in edge_padding_mask_list])

    node_data = torch.cat([i for i in node_datas])
    face_area = torch.cat([i for i in face_areas])
    face_type = torch.cat([i for i in face_types])
    face_loop = torch.cat([i for i in face_loops])
    face_adj = torch.cat([i for i in face_adjs])
    centroid = torch.cat([i for i in centroids])
    curvature = torch.cat([i for i in curvatures])
    inner_loops = torch.cat([i for i in inner_loops_list])
    adj_stats = torch.cat([i for i in adj_stats_list])
    edge_data = torch.cat([i for i in edge_datas])
    edge_type = torch.cat([i for i in edge_types])
    edge_len = torch.cat([i for i in edge_lens])
    edge_ang = torch.cat([i for i in edge_angs])
    edge_conv = torch.cat([i for i in edge_convs])

    edge_path = torch.cat(
        [pad_3d_unsqueeze(i, max_node_num, max_node_num, max_dist) for i in edge_paths]
    ).long()

    attn_bias = torch.cat(
        [pad_attn_bias_unsqueeze(i, max_node_num + 1) for i in attn_biases]
    )

    spatial_pos = torch.cat(
        [pad_spatial_pos_unsqueeze(i, max_node_num) for i in spatial_poses]
    )
    d2_distance = torch.cat(
        [pad_d2_pos_unsqueeze(i, max_node_num) for i in d2_distancees]
    )
    angle_distance = torch.cat(
        [pad_ang_pos_unsqueeze(i, max_node_num) for i in angle_distancees]
    )

    centroid_distance = torch.cat(
        [pad_2d_float_unsqueeze(i, max_node_num) for i in centroid_distances]
    )

    in_degree = torch.cat([i for i in in_degrees])
    batched_label_feature = torch.cat([i for i in label_features])

    # --- 修改开始 ---
    batched_instance_label = torch.cat([i for i in instance_labels])
    # --- 修改结束 ---

    data_ids = torch.tensor([i for i in data_ids])

    batch_data = dict(
        padding_mask=padding_mask,
        edge_padding_mask=edge_padding_mask,
        graph=batched_graph,
        node_data=node_data,
        face_area=face_area,
        face_type=face_type,
        face_loop=face_loop,
        face_adj=face_adj,
        centroid=centroid,
        curvature=curvature,
        inner_loops=inner_loops,
        adj_stats=adj_stats,
        edge_data=edge_data,
        edge_type=edge_type,
        edge_len=edge_len,
        edge_ang=edge_ang,
        edge_conv=edge_conv,
        in_degree=in_degree,
        out_degree=in_degree,
        attn_bias=attn_bias,
        spatial_pos=spatial_pos,
        d2_distance=d2_distance,
        angle_distance=angle_distance,
        centroid_distance=centroid_distance,
        edge_path=edge_path,
        label_feature=batched_label_feature,
        # --- 修改开始 ---
        instance_label=batched_instance_label,
        # --- 修改结束 ---
        id=data_ids
    )
    return batch_data