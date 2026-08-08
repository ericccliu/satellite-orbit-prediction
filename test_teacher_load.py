if __name__ != "__main__":
    import pytest

    pytest.skip("manual checkpoint smoke script; covered by offline contract tests", allow_module_level=True)

import torch, numpy as np, pandas as pd
from pathlib import Path
from prediction_service import SatellitePredictionService
from graph_construction import SatelliteGraphBuilder
from config import config, logger

# Build dummy satellites dataframe
rows = []
for i in range(3):
    T = 30
    theta = np.linspace(0, 2*np.pi, T, endpoint=False)
    r = 6378.137 + 550 + i
    positions = np.stack([
        r*np.cos(theta),
        r*np.sin(theta),
        np.zeros_like(theta)
    ], axis=1)
    velocities = np.gradient(positions, axis=0) * 0.01
    rows.append({
        'sat_id': f'DUMMY-{i}',
        'timestamps': list(range(T)),
        'positions': positions,
        'velocities': velocities,
        'sgp4_positions': positions.copy(),
        'sgp4_velocities': velocities.copy(),
        'inclination': 53.0,
        'raan': 0.0,
        'eccentricity': 0.0001,
        'semi_major_axis_km': r
    })

df = pd.DataFrame(rows).set_index('sat_id')

builder = SatelliteGraphBuilder(strategy='distance_based', max_distance=10000)
candidate_paths = [
    Path("models/best_model_absolute.pth"),
    Path("models/best_model_residual.pth"),
    Path("models/best_model_absolute_simplified.pth"),
    Path("models/best_model_residual_simplified.pth"),
]
model_paths = [str(p) for p in candidate_paths if p.exists()]
if not model_paths:
    raise FileNotFoundError("未找到可用模型文件，请先训练或放置 checkpoint 到 models/ 目录")

service = SatellitePredictionService(
    model_paths=model_paths,
    graph_builder=builder,
    device='cpu',
    force_absolute=False
)

service.satellite_db = df
print('Teacher model loaded OK. State dict keys:', len(service._model.state_dict()))

# Run a small prediction using the checkpoint's declared fixed horizon.
horizon = int(service._model.pred_len)
res = service.predict_orbits(df.index.tolist(), prediction_horizon=horizon)
for k,v in res.items():
    print(k, 'traj len:', len(v['mean_trajectory']))
    assert len(v['mean_trajectory']) == horizon
