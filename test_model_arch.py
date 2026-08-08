"""Quick smoke test for OrbitalTransformer forward pass."""
import torch
from config import config
from model_architecture import (
    OptimizedTemporalTransformer,
    OrbitalTransformer,
    RotaryPositionEncoding,
    SatelliteSTGNN,
)

def test_orbital_transformer():
    old_arch = config.MODEL_ARCHITECTURE
    try:
        config.MODEL_ARCHITECTURE = 'orbital_transformer'
        ot = OrbitalTransformer(
            input_dim=6, hidden_dim=64, output_dim=6, num_nodes=10,
            seq_len=6, pred_len=12, num_layers=2, conv_type='GAT',
            heads=4, attn_heads=8, edge_attr_dim=7, dropout=0.1,
            decoder_layers=2,
        )
        B, T, N = 2, 6, 10
        x = torch.randn(B, T, N, 6)
        ei = [torch.randint(0, N, (2, 20)) for _ in range(T)]
        ea = [torch.randn(20, 7) for _ in range(T)]
        out = ot(x, ei, ea)
        assert out.shape == (B, 12, N, 6), f"Expected (2,12,10,6), got {out.shape}"
        print(f"OrbitalTransformer OK: {out.shape}, params={sum(p.numel() for p in ot.parameters()):,}")
    finally:
        config.MODEL_ARCHITECTURE = old_arch

def test_stgnn():
    old_arch = config.MODEL_ARCHITECTURE
    try:
        config.MODEL_ARCHITECTURE = 'stgnn'
        edge_dim = config.EDGE_ATTR_DIM  # matches what SatelliteSTGNN reads from config
        stgnn = SatelliteSTGNN(
            input_dim=6, hidden_dim=64, output_dim=6, num_nodes=10,
            seq_len=6, pred_len=12, num_layers=2, use_transformer=True,
        )
        B, T, N = 2, 6, 10
        x = torch.randn(B, T, N, 6)
        ei = [torch.randint(0, N, (2, 20)) for _ in range(T)]
        ea = [torch.randn(20, edge_dim) for _ in range(T)]
        out = stgnn(x, ei, ea)
        assert out.shape == (B, 12, N, 6), f"Expected (2,12,10,6), got {out.shape}"
        print(f"SatelliteSTGNN OK: {out.shape}, params={sum(p.numel() for p in stgnn.parameters()):,}")
    finally:
        config.MODEL_ARCHITECTURE = old_arch

def test_pred_len_override():
    """Test that pred_len can be changed at runtime."""
    old_arch = config.MODEL_ARCHITECTURE
    try:
        config.MODEL_ARCHITECTURE = 'orbital_transformer'
        ot = OrbitalTransformer(
            input_dim=6, hidden_dim=64, output_dim=6, num_nodes=10,
            seq_len=6, pred_len=24, num_layers=2, conv_type='GAT',
            heads=4, attn_heads=8, edge_attr_dim=7, dropout=0.1,
            decoder_layers=2,
        )
        # Override pred_len (curriculum learning)
        ot.pred_len = 6
        B, T, N = 1, 6, 10
        x = torch.randn(B, T, N, 6)
        ei = [torch.randint(0, N, (2, 20)) for _ in range(T)]
        ea = [torch.randn(20, 7) for _ in range(T)]
        out = ot(x, ei, ea)
        assert out.shape == (B, 6, N, 6), f"Expected (1,6,10,6), got {out.shape}"
        print(f"Curriculum pred_len=6 OK: {out.shape}")
    finally:
        config.MODEL_ARCHITECTURE = old_arch

def test_create_model():
    """Test create_model factory function from train_model.py."""
    from train_model import create_model
    old_arch = config.MODEL_ARCHITECTURE
    old_hidden = config.HIDDEN_DIM
    try:
        config.MODEL_ARCHITECTURE = 'orbital_transformer'
        config.HIDDEN_DIM = 64
        model = create_model(num_nodes=10)
        assert hasattr(model, 'encoder_blocks'), "Expected OrbitalTransformer with encoder_blocks"
        print(f"create_model(orbital_transformer) OK: {type(model).__name__}")

        config.MODEL_ARCHITECTURE = 'stgnn'
        model = create_model(num_nodes=10)
        assert hasattr(model, 'st_blocks'), "Expected SatelliteSTGNN with st_blocks"
        print(f"create_model(stgnn) OK: {type(model).__name__}")
    finally:
        config.MODEL_ARCHITECTURE = old_arch
        config.HIDDEN_DIM = old_hidden


def test_position_encoding_caches_follow_dtype():
    rope = RotaryPositionEncoding(8)
    assert rope(torch.randn(2, 4, 8)).dtype == torch.float32
    assert rope(torch.randn(2, 4, 8, dtype=torch.bfloat16)).dtype == torch.bfloat16

    temporal = OptimizedTemporalTransformer(8, num_layers=1, num_heads=2)
    assert temporal._get_pos_encoding(4, torch.device('cpu'), torch.float32).dtype == torch.float32
    assert temporal._get_pos_encoding(4, torch.device('cpu'), torch.bfloat16).dtype == torch.bfloat16


def _small_stgnn(monkeypatch, *, use_gru=False, hierarchical=False, pred_len=4):
    monkeypatch.setattr(config, 'DROPOUT', 0.0)
    monkeypatch.setattr(config, 'HEADS', 2)
    monkeypatch.setattr(config, 'MODEL_CONV_TYPE', 'GAT')
    monkeypatch.setattr(config, 'USE_GRU_IN_BLOCK', use_gru)
    monkeypatch.setattr(config, 'USE_HIERARCHICAL_DECODER', hierarchical)
    monkeypatch.setattr(config, 'DECODER_COARSE_FACTOR', 4)
    return SatelliteSTGNN(
        input_dim=6,
        hidden_dim=8,
        output_dim=6,
        num_nodes=3,
        seq_len=3,
        pred_len=pred_len,
        num_layers=1,
        use_transformer=False,
        edge_attr_dim=7,
    )


def test_shared_graph_is_replicated_for_every_batch_item(monkeypatch):
    model = _small_stgnn(monkeypatch).eval()
    one = torch.randn(1, 3, 3, 6)
    x = one.repeat(2, 1, 1, 1)
    edge = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    attrs = torch.randn(edge.shape[1], 7)
    shared_edges = [edge for _ in range(3)]
    shared_attrs = [attrs for _ in range(3)]
    batched_edges = [(edge, edge) for _ in range(3)]
    batched_attrs = [(attrs, attrs) for _ in range(3)]

    with torch.no_grad():
        shared = model(x, shared_edges, shared_attrs)
        explicit = model(x, batched_edges, batched_attrs)

    torch.testing.assert_close(shared, explicit)
    torch.testing.assert_close(shared[0], shared[1])


def test_gru_path_is_executed_and_receives_gradients(monkeypatch):
    model = _small_stgnn(monkeypatch, use_gru=True)
    x = torch.randn(1, 3, 3, 6)
    edge = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    attrs = torch.randn(edge.shape[1], 7)

    model(x, [edge] * 3, [attrs] * 3).sum().backward()

    assert model.st_blocks[0].gru_cell.weight_ih.grad is not None


def test_hierarchical_decoder_supports_partial_coarse_windows(monkeypatch):
    model = _small_stgnn(monkeypatch, hierarchical=True, pred_len=10).eval()
    x = torch.randn(1, 3, 3, 6)
    edge = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    attrs = torch.randn(edge.shape[1], 7)

    for horizon in (1, 6, 10):
        model.pred_len = horizon
        with torch.no_grad():
            output = model(x, [edge] * 3, [attrs] * 3)
        assert output.shape == (1, horizon, 3, 6)

if __name__ == "__main__":
    test_orbital_transformer()
    test_stgnn()
    test_pred_len_override()
    test_create_model()
    print("\n✅ All tests passed!")
