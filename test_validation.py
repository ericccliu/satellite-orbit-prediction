if __name__ != "__main__":
    import pytest

    pytest.skip("manual accelerator/training smoke script", allow_module_level=True)

import os, sys, torch, numpy as np
sys.path.append(os.path.abspath('.'))
from config import config
from model_architecture import SatelliteSTGNN
from graph_construction import KNNStrategy, _FAISS_AVAILABLE

print('--- Small Model Forward Pass Test ---')
config.USE_SMALL_MODEL = True
config.SMALL_MODEL_DIM = 32
model = SatelliteSTGNN(input_dim=6, hidden_dim=24, output_dim=6, num_nodes=5, seq_len=4, pred_len=8, num_layers=2, use_transformer=False)
print('Effective hidden_dim:', model.hidden_dim)
B,L,N,D = 2,4,5,6
x = torch.randn(B,L,N,D)
edge_index_seq = [torch.empty(2,0,dtype=torch.long) for _ in range(L)]
edge_attr_seq = [torch.empty(0, config.EDGE_ATTR_DIM, dtype=torch.float) for _ in range(L)]
node_mask = torch.ones(B,N,dtype=torch.bool)
with torch.no_grad():
    out = model(x, edge_index_seq, edge_attr_seq, node_mask)
print('Output shape:', out.shape)
print('NaN count:', torch.isnan(out).sum().item())

print('\n--- AMP & GradScaler Init Test ---')
config.USE_MIXED_PRECISION = True
from training import SatelliteTrainer
# Minimal trainer requires loaders; create dummy tensors packaged similarly to collate_fn output.
class DummyLoader:
    def __init__(self):
        self.batches = []
        for _ in range(2):
            batch = {
                'input_features': torch.randn(B,L,N,D),
                'target_features': torch.randn(B,model.pred_len,N,6),
                'edge_index_seq': edge_index_seq,
                'edge_attr_seq': edge_attr_seq,
                'node_mask': node_mask,
            }
            self.batches.append(batch)
    def __iter__(self):
        return iter(self.batches)
    def __len__(self):
        return len(self.batches)
train_loader = DummyLoader()
val_loader = DummyLoader()
trainer = SatelliteTrainer(model=model, train_loader=train_loader, val_loader=val_loader, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'), max_epochs=1, patience=1)
print('AMP enabled in trainer:', trainer._amp_enabled)
print('Grad acc steps:', trainer.grad_acc_steps)
print('Starting one train epoch...')
loss = trainer.train_epoch(0)
print('Train epoch loss:', loss)

print('\n--- FAISS Fallback Test ---')
config.USE_FAISS_ANN = True
config.FAISS_THRESHOLD = 10  # set low so logic triggers
strategy = KNNStrategy(k=3)
positions = np.random.randn(12,3).astype('float32')
edges = strategy.build_edges(None, positions, 0, {})
print('FAISS available flag:', _FAISS_AVAILABLE)
print('Edges shape:', edges.shape)

print('\n--- Student Model AMP Path Smoke Test ---')
from student_model import LightweightStudentSTGNN
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
student = LightweightStudentSTGNN(input_dim=6, seq_len=4, pred_len=8, hidden_dim=32).to(device)

class DummyBatch:
    def __init__(self):
        # mimic Distilled graph batch minimal fields
        self.x_history = torch.randn(20,4,6)  # [N,L,F]
        self.edge_index = torch.empty(2,0,dtype=torch.long)
        self.edge_attr = torch.empty(0, config.EDGE_ATTR_DIM)
        self.y_teacher_labels = torch.randn(20,8,6)
    def to(self, device):
        self.x_history = self.x_history.to(device)
        self.edge_index = self.edge_index.to(device)
        self.edge_attr = self.edge_attr.to(device)
        self.y_teacher_labels = self.y_teacher_labels.to(device)
        return self

batch = DummyBatch().to(device)
with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
    pred = student(batch)
print('Student pred shape:', pred.shape)
print('All tests completed.')
