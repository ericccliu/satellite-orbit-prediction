# """
# 第二阶段（绝对模式）训练入口
# - 从 distill_generate.py 生成的 Parquet/CSV 加载绝对轨道预测数据
# - 构建 Dataset/DataLoader（绝对模式，直接归一化到 LEO 尺度）
# - 训练与评估流程与 `train_model.py` 类似，但不依赖 SGP4 残差

# # 用法（PowerShell）:
# #     python .\train_absolute.py --distill-file data\distilled.parquet
# #     # 可选：--format csv --batch-size 8 --max-epochs 120
# # """

import argparse
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

from config import config, logger
from graph_construction import SatelliteGraphBuilder
from model_architecture import SatelliteSTGNN
from training import SatelliteTrainer
import time

class AbsoluteDistillDataset(Dataset):
    """基于蒸馏数据（绝对轨道）的简易数据集。
    期望输入表包含列：satellite_id, timestamp, x,y,z,vx,vy,vz
    """
    def __init__(self, df: pd.DataFrame, seq_len: int = None, pred_len: int = None):
        if df is None or df.empty:
            raise ValueError("蒸馏数据为空")
        self.seq_len = seq_len or config.SEQ_LEN
        self.pred_len = pred_len or config.PRED_LEN
        self.scale = config.SCALE
        # 构造 (N_sat, T, 6) 张量
        df = df.sort_values(["satellite_id", "timestamp"])  # 确保时间顺序
        self.sat_ids = df['satellite_id'].unique().tolist()
        series = []
        timestamps = []
        for sid in self.sat_ids:
            sdf = df[df['satellite_id'] == sid]
            arr = sdf[['x','y','z','vx','vy','vz']].to_numpy(dtype=np.float32)
            series.append(arr)
            timestamps.append(sdf['timestamp'].tolist())
        self.states = series  # list of [T,6]
        self.timestamps = timestamps
        # 归一化：使用绝对尺度（LEO 均值）
        if self.scale.NORMALIZE_STATE:
            pos_scale = self.scale.POS_LEO_MEAN
            vel_scale = self.scale.VEL_LEO_MEAN
            for i in range(len(self.states)):
                st = self.states[i]
                st[:, :3] = st[:, :3] / pos_scale
                st[:, 3:] = st[:, 3:] / vel_scale
        self.total_steps = min(len(s) for s in self.states)
        if self.total_steps < self.seq_len + self.pred_len:
            raise ValueError(f"时间步不足：需要 {self.seq_len + self.pred_len} 得到至少一个样本")

    def __len__(self):
        return self.total_steps - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        # 简化处理：多卫星合并到同一个 batch 的 N 维
        # 对齐为相同时间段的切片，忽略不同卫星时间轴差异
        x_list, y_list = [], []
        for st in self.states:
            x = st[idx:idx+self.seq_len]
            y = st[idx+self.seq_len:idx+self.seq_len+self.pred_len]
            x_list.append(x)
            y_list.append(y)
        x = np.stack(x_list, axis=1)  # [L, N, 6]
        y = np.stack(y_list, axis=1)  # [T, N, 6]
        return {
            'input_features': torch.tensor(x, dtype=torch.float32),
            'target_features': torch.tensor(y, dtype=torch.float32),
            # 在绝对模式蒸馏数据中，图结构可选：这里用 orbital_plane 的近似静态边
        }


def collate_abs(batch):
    # 统一拼接，假设所有样本具有相同 N
    xs = torch.stack([b['input_features'] for b in batch])  # [B,L,N,6]
    ys = torch.stack([b['target_features'] for b in batch])  # [B,T,N,6]
    
    # ✅ 修复：生成与 dataset.collate_fn 一致的格式
    # edge_index_seq 应为 list of tuples，每个 tuple 包含 batch_size 个空图
    batch_size = xs.size(0)
    seq_len = xs.size(1)
    
    # 每个时间步：tuple of (batch个空图)
    edge_index_seq = [tuple(torch.empty(2, 0, dtype=torch.long) for _ in range(batch_size)) 
                      for _ in range(seq_len)]
    edge_attr_seq = [tuple(torch.empty(0, 1, dtype=torch.float) for _ in range(batch_size)) 
                     for _ in range(seq_len)]
    node_mask = torch.ones(batch_size, xs.size(2), dtype=torch.bool)
    
    return {
        'input_features': xs,
        'target_features': ys,
        'edge_index_seq': edge_index_seq,
        'edge_attr_seq': edge_attr_seq,
        'node_mask': node_mask,
    }


def create_model(num_nodes: int):
    arch = getattr(config, 'MODEL_ARCHITECTURE', 'stgnn').lower()
    if arch == 'orbital_transformer':
        from model_architecture import OrbitalTransformer
        model = OrbitalTransformer(
            input_dim=6,
            hidden_dim=config.HIDDEN_DIM,
            output_dim=6,
            num_nodes=num_nodes,
            seq_len=config.SEQ_LEN,
            pred_len=config.PRED_LEN,
            num_layers=config.NUM_LAYERS,
            conv_type=getattr(config, 'MODEL_CONV_TYPE', 'GAT'),
            heads=config.HEADS,
            attn_heads=getattr(config, 'OT_ATTN_HEADS', 8),
            edge_attr_dim=config.EDGE_ATTR_DIM,
            dropout=config.DROPOUT,
            decoder_layers=getattr(config, 'OT_DECODER_LAYERS', 2),
            ff_mult=getattr(config, 'OT_FF_MULT', 2.0),
        )
    else:
        model = SatelliteSTGNN(
            input_dim=6,
            hidden_dim=config.HIDDEN_DIM,
            output_dim=6,
            num_nodes=num_nodes,
            seq_len=config.SEQ_LEN,
            pred_len=config.PRED_LEN,
            num_layers=config.NUM_LAYERS,
            use_transformer=getattr(config, 'USE_TRANSFORMER', True),
            conv_type=getattr(config, 'MODEL_CONV_TYPE', 'GAT'),
            decoder_output_steps=getattr(config, 'DECODER_OUTPUT_STEPS', 1),
            use_gru=getattr(config, 'USE_GRU_IN_BLOCK', False),
            transformer_layers=getattr(config, 'TRANSFORMER_LAYERS', 2),
            transformer_heads=getattr(config, 'TRANSFORMER_HEADS', 8),
            use_flash_attention=getattr(config, 'USE_FLASH_ATTENTION', True)
        )
    return model


def main():
    parser = argparse.ArgumentParser(description="绝对模式模型训练（蒸馏二阶段）")
    parser.add_argument('--distill-file', type=str, required=True, help='由 distill_generate.py 生成的 Parquet/CSV')
    parser.add_argument('--format', type=str, default='parquet', choices=['parquet','csv'])
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--max-epochs', type=int, default=None)
    # 性能相关（可覆盖全局配置）
    parser.add_argument('--grad-acc-steps', type=int, default=None, help='梯度累积步数，默认沿用 config.GRAD_ACC_STEPS')
    parser.add_argument('--amp', dest='amp', action='store_true', help='启用混合精度（覆盖 config.USE_MIXED_PRECISION）')
    parser.add_argument('--no-amp', dest='amp', action='store_false', help='禁用混合精度（覆盖 config.USE_MIXED_PRECISION）')
    parser.set_defaults(amp=None)
    args = parser.parse_args()

    # ⚠️ 强制设置为绝对模式（避免与残差模型路径冲突）
    original_residual = config.RESIDUAL_LEARNING
    config.RESIDUAL_LEARNING = False
    logger.info(f"强制设置 RESIDUAL_LEARNING=False (原值: {original_residual})")

    # 载入蒸馏数据
    ext = (args.format or os.path.splitext(args.distill_file)[1].lstrip('.')).lower()
    if ext == 'parquet':
        df = pd.read_parquet(args.distill_file)
    else:
        df = pd.read_csv(args.distill_file)

    dataset = AbsoluteDistillDataset(df, seq_len=config.SEQ_LEN, pred_len=config.PRED_LEN)
    # ⚠️ 修复：当数据很少时，使用更小的验证集比例
    total = len(dataset)
    
    # 动态调整验证集比例
    if total < 10:
        val_ratio = 0.1  # 数据极少时，验证集只占 10%
        logger.warning(f"数据集样本极少({total})，降低验证集比例到 10%")
    elif total < 50:
        val_ratio = 0.15  # 数据较少时，验证集占 15%
        logger.warning(f"数据集样本较少({total})，降低验证集比例到 15%")
    else:
        val_ratio = 0.2  # 正常情况，20% 验证集
    
    cut = max(1, int((1 - val_ratio) * total))
    idxs = list(range(total))
    train_idxs, val_idxs = idxs[:cut], idxs[cut:]
    
    logger.info(f"数据集划分: 总样本={total}, 训练={len(train_idxs)}, 验证={len(val_idxs)}")
    
    # ⚠️ 保护：确保验证集不为空
    if len(val_idxs) == 0:
        logger.error(f"❌ 验证集为空！total={total}, cut={cut}")
        raise ValueError("验证集为空，无法训练。请检查蒸馏数据量是否足够。")

    class _Subset(torch.utils.data.Dataset):
        def __init__(self, base, idxs):
            self.base, self.idxs = base, idxs
        def __len__(self): return len(self.idxs)
        def __getitem__(self, i): return self.base[self.idxs[i]]

    train_ds = _Subset(dataset, train_idxs)
    val_ds = _Subset(dataset, val_idxs)

    bs = args.batch_size or config.BATCH_SIZE
    
    # ⚠️ 修复：如果验证集太小，降低 batch_size 确保至少有 1 个 batch
    val_bs = min(bs, max(1, len(val_idxs)))
    if val_bs < bs:
        logger.warning(f"验证集较小({len(val_idxs)}样本)，降低验证 batch_size: {bs} -> {val_bs}")
    
    # ✅ 修复：Windows 下 num_workers > 0 会导致本地类无法 pickle，设置为 0
    # 按平台设置 DataLoader 工作线程与预取
    is_windows = os.name == 'nt'
    num_workers = 0 if is_windows else 4
    pin_memory = torch.cuda.is_available() and not is_windows
    loader_kwargs_train = dict(
        batch_size=bs,
        shuffle=True,
        collate_fn=collate_abs,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
    loader_kwargs_val = dict(
        batch_size=val_bs,
        shuffle=False,
        collate_fn=collate_abs,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
    # prefetch_factor 仅在 num_workers>0 时有效
    if num_workers > 0:
        loader_kwargs_train['prefetch_factor'] = 2
        loader_kwargs_val['prefetch_factor'] = 2

    train_loader = DataLoader(train_ds, **loader_kwargs_train)
    val_loader = DataLoader(val_ds, **loader_kwargs_val)
    
    logger.info(f"DataLoader 创建完成: train={len(train_loader)} batches, val={len(val_loader)} batches")
    
    # ⚠️ 最终保护：如果验证 loader 仍为空，报错
    if len(val_loader) == 0:
        logger.error(f"❌ 验证 DataLoader 为空！val_samples={len(val_idxs)}, val_batch_size={val_bs}")
        raise ValueError("验证 DataLoader 为空，无法训练")

    num_nodes = len(dataset.sat_ids)
    model = create_model(num_nodes)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 覆盖性能相关配置（若命令行指定）
    if args.grad_acc_steps is not None and args.grad_acc_steps > 0:
        logger.info(f"覆盖梯度累积步数: config.GRAD_ACC_STEPS {getattr(config, 'GRAD_ACC_STEPS', 1)} -> {args.grad_acc_steps}")
        config.GRAD_ACC_STEPS = int(args.grad_acc_steps)
    if args.amp is not None:
        logger.info(f"覆盖混合精度: config.USE_MIXED_PRECISION -> {bool(args.amp)}")
        config.USE_MIXED_PRECISION = bool(args.amp)

    trainer = SatelliteTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        max_epochs=args.max_epochs or config.MAX_EPOCHS,
        patience=config.PATIENCE
    )

    logger.info("开始训练（绝对模式）...")
    trainer.train()
    logger.info("训练完成！")

    # 训练后生成简易评估报告（基于训练日志与验证RMSE）
    try:
        ts = time.strftime('%Y%m%d_%H%M%S')
        report = [
            f"# 绝对模式评估报告 ({ts})",
            "",
            f"- 设备: {device}",
            f"- 最佳验证 RMSE (km): {getattr(trainer, 'best_rmse', None)}",
            f"- 总参数量: {sum(p.numel() for p in model.parameters())}",
            f"- 混合精度: {getattr(config, 'USE_MIXED_PRECISION', False)}",
            f"- 梯度累积步数: {getattr(config, 'GRAD_ACC_STEPS', 1)}",
            f"- DataLoader: num_workers={num_workers}, pin_memory={pin_memory}",
        ]
        out_path = f"evaluation_report_absolute_{ts}.md"
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(report))
        logger.info(f"已输出评估报告: {out_path}")
    except Exception as e:
        logger.warning(f"生成绝对模式评估报告失败：{e}")

if __name__ == '__main__':
    main()
