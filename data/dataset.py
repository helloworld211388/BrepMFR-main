# -*- coding: utf-8 -*-
import os
import pathlib
from tqdm import tqdm
import random
import torch
from torch import FloatTensor
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data as PYGGraph
from dgl.data.utils import load_graphs
from prefetch_generator import BackgroundGenerator

from .collator import collator, collator_st
from .utils import get_random_rotation, rotate_uvgrid


class DataLoaderX(DataLoader):
    def __iter__(self):
        # --- 代码来源，未做修改 ---
        return BackgroundGenerator(super().__iter__())


class CADSynth(Dataset):
    def __init__(
            self,
            root_dir,
            split="train",
            random_rotate=False,
            num_class=25,
    ):
        assert split in ("train", "val", "test")
        path = pathlib.Path(root_dir)
        self.split = split
        self.num_class = num_class
        self.random_rotate = random_rotate
        self.file_paths = []
        self._get_filenames(path, filelist=split + ".txt")

    def _get_filenames(self, root_dir, filelist):
        # --- 代码来源，未做修改 ---
        print(f"Loading data...")
        with open(str(root_dir / f"{filelist}"), "r") as f:
            file_list = [x.strip() for x in f.readlines()]
        bin_dir = root_dir / "bin"
        for x in tqdm(bin_dir.glob(f"*[0-9].bin")):
            if x.stem in file_list:
                self.file_paths.append(x)
        print("Done loading {} files".format(len(self.file_paths)))

    def load_one_graph(self, file_path):
        graphfile = load_graphs(str(file_path))
        graph = graphfile[0][0]
        pyg_graph = PYGGraph()
        pyg_graph.graph = graph
        if (self.random_rotate):
            rotation = get_random_rotation()
            graph.ndata["x"] = rotate_uvgrid(graph.ndata["x"], rotation)
            graph.edata["x"] = rotate_uvgrid(graph.edata["x"], rotation)
        pyg_graph.node_data = graph.ndata["x"].type(FloatTensor)
        pyg_graph.edge_data = graph.edata["x"].type(FloatTensor)

        pyg_graph.face_type = graph.ndata["z"].type(torch.int)
        pyg_graph.face_area = graph.ndata["y"].type(torch.float)
        pyg_graph.face_loop = graph.ndata["l"].type(torch.int)
        pyg_graph.face_adj = graph.ndata["a"].type(torch.int)
        pyg_graph.label_feature = graph.ndata["f"].type(torch.int)

        # --- 修改开始 ---
        # 假设实例标签存储在 graph.ndata 的 "i" 键中
        # 如果您的数据预处理脚本使用了不同的键，请在此处修改
        if "i" in graph.ndata:
            pyg_graph.instance_label = graph.ndata["i"].type(torch.int)
        else:
            # 如果找不到实例标签，则用一个占位符（例如全0）填充，并打印警告
            print(f"Warning: Instance label key 'i' not found in {file_path}. Using zeros as placeholder.")
            num_nodes = graph.num_nodes()
            pyg_graph.instance_label = torch.zeros(num_nodes, dtype=torch.int)
        # --- 修改结束 ---

        pyg_graph.edge_type = graph.edata["t"].type(torch.int)
        pyg_graph.edge_len = graph.edata["l"].type(torch.float)
        pyg_graph.edge_ang = graph.edata["a"].type(torch.float)
        pyg_graph.edge_conv = graph.edata["c"].type(torch.int)

        dense_adj = graph.adj().to_dense().type(torch.int)
        n_nodes = graph.num_nodes()
        pyg_graph.node_degree = dense_adj.long().sum(dim=1).view(-1)
        pyg_graph.attn_bias = torch.zeros([n_nodes + 1, n_nodes + 1], dtype=torch.float)

        pyg_graph.edge_path = graphfile[1]["edges_path"]
        pyg_graph.spatial_pos = graphfile[1]["spatial_pos"]
        pyg_graph.d2_distance = graphfile[1]["d2_distance"]
        pyg_graph.angle_distance = graphfile[1]["angle_distance"]
        try:
            pyg_graph.centroid = graph.ndata["centroid"].type(torch.float)
        except KeyError:
            print(f"\nError: 'centroid' key not found in ndata for file: {file_path}")
            pyg_graph.centroid = None
        pyg_graph.curvature = graph.ndata["curvature"].type(torch.int)
        pyg_graph.inner_loops = graph.ndata["inner_loops"].type(torch.float)
        pyg_graph.adj_stats = graph.ndata["adj_stats"].type(torch.float)
        pyg_graph.centroid_distance = graphfile[1]["centroid_distance"]

        _, file_extension = os.path.splitext(file_path)
        basename = os.path.basename(file_path).replace(file_extension, "")
        pyg_graph.data_id = int(basename.split("_")[-1])

        if (torch.max(pyg_graph.label_feature) > 24 or torch.max(pyg_graph.label_feature) < 0):
            print(pyg_graph.data_id)

        return pyg_graph

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # --- 代码来源，未做修改 ---
        fn = self.file_paths[idx]
        sample = self.load_one_graph(fn)
        return sample

    def _collate(self, batch):
        return collator(
            batch,
            multi_hop_max_dist=16,
            spatial_pos_max=32,
        )

    def get_dataloader(self, batch_size, shuffle=True, num_workers=0):
        # --- 代码来源，未做修改 ---
        return DataLoaderX(
            dataset=self,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self._collate,
            num_workers=num_workers,
            drop_last=True,
            pin_memory=True,
            prefetch_factor=2,
            persistent_workers=False
        )


class TransferDataset(Dataset):
    def __init__(
            self,
            root_dir_source,
            root_dir_target,
            split="train",
            random_rotate=False,
            num_class=25,
            open_set=0
    ):
        # --- 代码来源，未做修改 ---
        assert split in ("train", "val", "test")
        source_path = pathlib.Path(root_dir_source)
        target_path = pathlib.Path(root_dir_target)
        self.split = split
        self.random_rotate = random_rotate
        self.num_class = num_class
        self.open_set = bool(open_set)

        self.source_file_paths = []
        self.target_file_paths = []
        self._get_filenames(source_path, target_path)

    def _get_filenames(self, source_dir, target_dir):
        # --- 此方法逻辑未做修改，保持原样 ---
        if self.split == "train":
            filelist_s = "s_train.txt"
            filelist_t = "t_train.txt"
        elif self.split == "val":
            filelist_s = "s_val.txt"
            filelist_t = "t_val.txt"
        elif self.split == "test":
            filelist_s = "s_test.txt"
            filelist_t = "t_test.txt"

        print(f"Loading source data...")
        with open(str(source_dir / f"{filelist_s}"), "r") as f:
            s_file_list = [x.strip() for x in f.readlines()]
        for x in tqdm(source_dir.rglob(f"*[0-9].bin")):
            if x.stem in s_file_list:
                if (self.open_set):
                    bin_file = load_graphs(str(x))
                    face_labels = bin_file[0][0].ndata["f"].type(torch.int)
                    if (torch.max(face_labels) > self.num_class):
                        continue
                self.source_file_paths.append(x)
        print("Done loading {} files".format(len(self.source_file_paths)))

        print(f"Loading target data...")
        with open(str(target_dir / f"{filelist_t}"), "r") as f:
            t_file_list = [x.strip() for x in f.readlines()]
        for x in tqdm(target_dir.rglob(f"*[0-9].bin")):
            if x.stem in t_file_list:
                if (self.open_set):
                    bin_file = load_graphs(str(x))
                    face_labels = bin_file[0][0].ndata["f"].type(torch.int)
                    if (torch.max(face_labels) > self.num_class):
                        continue
                self.target_file_paths.append(x)
        print("Done loading {} files".format(len(self.target_file_paths)))

        if self.split != "test":
            random.shuffle(self.source_file_paths)
            random.shuffle(self.target_file_paths)

    def load_one_graph(self, file_path):
        graphfile = load_graphs(str(file_path))
        graph = graphfile[0][0]
        pyg_graph = PYGGraph()
        pyg_graph.graph = graph
        if (self.random_rotate):
            rotation = get_random_rotation()
            graph.ndata["x"] = rotate_uvgrid(graph.ndata["x"], rotation)
            graph.edata["x"] = rotate_uvgrid(graph.edata["x"], rotation)
        pyg_graph.node_data = graph.ndata["x"].type(FloatTensor)
        pyg_graph.edge_data = graph.edata["x"].type(FloatTensor)

        pyg_graph.face_type = graph.ndata["z"].type(torch.int)
        pyg_graph.face_area = graph.ndata["y"].type(torch.float)
        pyg_graph.face_loop = graph.ndata["l"].type(torch.int)
        pyg_graph.face_adj = graph.ndata["a"].type(torch.int)
        pyg_graph.label_feature = graph.ndata["f"].type(torch.int)

        # --- 修改开始 ---
        # 同样为 TransferDataset 添加实例标签的加载逻辑
        if "i" in graph.ndata:
            pyg_graph.instance_label = graph.ndata["i"].type(torch.int)
        else:
            print(f"Warning: Instance label key 'i' not found in {file_path}. Using zeros as placeholder.")
            num_nodes = graph.num_nodes()
            pyg_graph.instance_label = torch.zeros(num_nodes, dtype=torch.int)
        # --- 修改结束 ---

        pyg_graph.edge_type = graph.edata["t"].type(torch.int)
        pyg_graph.edge_len = graph.edata["l"].type(torch.float)
        pyg_graph.edge_ang = graph.edata["a"].type(torch.float)
        pyg_graph.edge_conv = graph.edata["c"].type(torch.int)

        dense_adj = graph.adj().to_dense().type(torch.int)
        n_nodes = graph.num_nodes()
        pyg_graph.in_degree = dense_adj.long().sum(dim=1).view(-1)
        pyg_graph.attn_bias = torch.zeros([n_nodes + 1, n_nodes + 1], dtype=torch.float)

        pyg_graph.edge_path = graphfile[1]["edges_path"]
        pyg_graph.spatial_pos = graphfile[1]["spatial_pos"]
        pyg_graph.d2_distance = graphfile[1]["d2_distance"]
        pyg_graph.angle_distance = graphfile[1]["angle_distance"]
        try:
            pyg_graph.centroid = graph.ndata["centroid"].type(torch.float)
        except KeyError:
            print(f"\nError: 'centroid' key not found in ndata for file: {file_path}")
            pyg_graph.centroid = None
        pyg_graph.curvature = graph.ndata["curvature"].type(torch.int)
        pyg_graph.inner_loops = graph.ndata["inner_loops"].type(torch.float)
        pyg_graph.adj_stats = graph.ndata["adj_stats"].type(torch.float)
        pyg_graph.centroid_distance = graphfile[1]["centroid_distance"]

        _, file_extension = os.path.splitext(file_path)
        basename = os.path.basename(file_path).replace(file_extension, "")
        pyg_graph.data_id = int(basename.split("_")[-1])

        return pyg_graph

    def __len__(self):
        # --- 代码来源，未做修改 ---
        if self.split == "train":
            return max(len(self.source_file_paths), len(self.target_file_paths))
        else:
            return len(self.target_file_paths)

    def __getitem__(self, idx):
        # --- 代码来源，未做修改 ---
        idx_s = idx
        idx_t = idx
        if idx_s >= len(self.source_file_paths):
            idx_s = random.randint(0, len(self.source_file_paths) - 1)
        if idx_t >= len(self.target_file_paths):
            idx_t = random.randint(0, len(self.target_file_paths) - 1)

        fn_s = self.source_file_paths[idx_s]
        fn_t = self.target_file_paths[idx_t]

        sample_s = self.load_one_graph(fn_s)
        sample_t = self.load_one_graph(fn_t)
        sample = {"source_data": sample_s, "target_data": sample_t}
        return sample

    def _collate(self, batch):
        # --- 代码来源，未做修改 ---
        return collator_st(
            batch,
            multi_hop_max_dist=16,
            spatial_pos_max=32,
        )

    def get_dataloader(self, batch_size, shuffle=True, num_workers=0):
        # --- 代码来源，未做修改 ---
        return DataLoaderX(
            dataset=self,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self._collate,
            num_workers=num_workers,
            drop_last=True,
            pin_memory=True,
            prefetch_factor=2,
            persistent_workers=False
        )