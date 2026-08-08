if __name__ != "__main__":
    import pytest

    pytest.skip("manual shell-training smoke script", allow_module_level=True)

import os, sys, torch
import pandas as pd, numpy as np
sys.path.append(os.path.abspath('.'))
from config import config
from data_preprocessing import DataPreprocessor
from graph_construction import SatelliteGraphBuilder
from train_model import create_datasets

# 构造模拟多壳层数据（两个高度簇 + 不同倾角）
num_sats = 30
timestamps = list(range(50))
rows = []
for i in range(num_sats):
    # 前半低壳层，后半高壳层
    if i < num_sats//2:
        base_alt = 6378.137 + 550  # 半径 (地球+高度)
        incl = 53 + np.random.randn()*0.3
    else:
        base_alt = 6378.137 + 720
        incl = 70 + np.random.randn()*0.3
    # 构造圆轨道位置（简单近似）
    theta = np.linspace(0, 2*np.pi, len(timestamps), endpoint=False)
    positions = np.stack([
        base_alt*np.cos(theta),
        base_alt*np.sin(theta),
        np.zeros_like(theta)
    ], axis=1)
    velocities = np.gradient(positions, axis=0) * 0.01
    rows.append({
        'sat_id': f'SAT-{i}',
        'timestamps': timestamps,
        'inclination': incl,
        'raan': np.random.uniform(0,360),
        'eccentricity': 0.0001,
        'semi_major_axis_km': base_alt,
        'positions': positions,
        'velocities': velocities,
    })

df = pd.DataFrame(rows).set_index('sat_id')
config.ENABLE_SHELL_IDENTIFICATION = True
config.RESIDUAL_LEARNING = False
config.SPLIT_MODE = 'stratified_shell'
config.SHELL_BALANCE_SAMPLING = True
config.ADAPTIVE_PHYSICS_CONSTRAINTS = True

# 识别壳层
df['shell_id'] = DataPreprocessor.identify_orbit_shells(df)
print('Shell distribution:', df['shell_id'].value_counts().to_dict())

# 创建数据集
builder = SatelliteGraphBuilder(strategy='distance_based', max_distance=10000)
train_loader, val_loader = create_datasets(df, builder, force_absolute=True)
print('Train batches:', len(train_loader), 'Val batches:', len(val_loader))
first_batch = next(iter(train_loader))
print('First train batch keys:', first_batch.keys())
dynamic_input_dim = first_batch['input_features'].shape[-1]
print('Detected input feature dim:', dynamic_input_dim)

# 模拟训练器自适应物理开关高度计算
from training import SatelliteTrainer
from model_architecture import SatelliteSTGNN
model = SatelliteSTGNN(input_dim=dynamic_input_dim, hidden_dim=24, output_dim=6, num_nodes=len(df), seq_len=config.SEQ_LEN, pred_len=config.PRED_LEN, num_layers=2, use_transformer=False)
trainer = SatelliteTrainer(model=model, train_loader=train_loader, val_loader=val_loader, device=torch.device('cpu'), max_epochs=1, patience=1)
# 运行单 epoch 以触发 adaptive physics 日志（升 epoch 到热身后）
trainer.epoch = config.PHYSICS_LOSS_WARMUP_EPOCHS
loss = trainer.train_epoch(trainer.epoch)
print('Train loss after adaptive physics epoch:', loss)
