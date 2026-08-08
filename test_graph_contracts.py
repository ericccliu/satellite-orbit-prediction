"""Regression tests for graph cache, feature-unit, and failure contracts."""

import numpy as np
import pandas as pd
import pytest
import torch

from config import config
from graph_construction import (
    GraphBuilderStrategy,
    GraphConstructionError,
    SatelliteGraphBuilder,
)


def _satellite_frame(positions, plane_ids=None, velocities=None):
    count = len(positions)
    data = {
        "positions": [np.asarray([position], dtype=np.float64) for position in positions],
    }
    if plane_ids is not None:
        data["plane_id"] = plane_ids
    if velocities is not None:
        data["velocities"] = [
            np.asarray([velocity], dtype=np.float64) for velocity in velocities
        ]
    return pd.DataFrame(data, index=[f"SAT-{index}" for index in range(count)])


def _edge_pairs(edge_index):
    return {tuple(edge) for edge in edge_index.t().tolist()}


def test_inplace_state_mutation_invalidates_state_and_lru_caches(monkeypatch):
    monkeypatch.setattr(config, "GRAPH_CACHE", True)
    monkeypatch.setattr(config, "EDGE_FEATURE_SET", "r")
    monkeypatch.setattr(config, "INCLUDE_RANGE_RATE", False)
    satellites = _satellite_frame(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
    )
    builder = SatelliteGraphBuilder(
        strategy="distance_based", max_distance=2.0, enable_cache=True
    )

    first_edges, _ = builder.build_graph_edges(satellites, timestep=0)
    assert _edge_pairs(first_edges) == {(0, 1), (1, 0)}

    # Mutate the ndarray objects in-place while keeping the DataFrame identity.
    satellites.at["SAT-1", "positions"][0] = [30.0, 0.0, 0.0]
    satellites.at["SAT-2", "positions"][0] = [31.0, 0.0, 0.0]

    second_edges, _ = builder.build_graph_edges(satellites, timestep=0)
    assert _edge_pairs(second_edges) == {(1, 2), (2, 1)}
    stats = builder.get_cache_stats()
    assert stats["cache_misses"] == 2
    assert stats["cache_hits"] == 0

    builder.invalidate_cache()
    assert builder.get_cache_stats()["cache_size"] == 0
    assert not builder.all_positions_cache


def test_inplace_node_permutation_refreshes_the_index_map(monkeypatch):
    monkeypatch.setattr(config, "GRAPH_CACHE", True)
    monkeypatch.setattr(config, "EDGE_FEATURE_SET", "r")
    monkeypatch.setattr(config, "INCLUDE_RANGE_RATE", False)
    satellites = _satellite_frame(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [20.0, 0.0, 0.0], [21.0, 0.0, 0.0]],
        plane_ids=[0, 0, 1, 1],
    )
    # Disable the output cache to exercise the separately cached idx_map.
    builder = SatelliteGraphBuilder(
        strategy="orbital_plane", enable_cache=False
    )

    first_edges, _ = builder.build_graph_edges(satellites, timestep=0)
    assert _edge_pairs(first_edges) == {(0, 1), (1, 0), (2, 3), (3, 2)}

    # This is an in-place permutation of node identities: row state remains
    # where it is, but each row now names a different satellite.
    satellites.index = pd.Index(["SAT-2", "SAT-0", "SAT-3", "SAT-1"])
    second_edges, _ = builder.build_graph_edges(satellites, timestep=0)

    assert _edge_pairs(second_edges) == {(0, 1), (1, 0), (2, 3), (3, 2)}


def test_inplace_topology_mutation_invalidates_the_lru_cache(monkeypatch):
    monkeypatch.setattr(config, "GRAPH_CACHE", True)
    monkeypatch.setattr(config, "EDGE_FEATURE_SET", "r")
    monkeypatch.setattr(config, "INCLUDE_RANGE_RATE", False)
    satellites = _satellite_frame(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [20.0, 0.0, 0.0], [21.0, 0.0, 0.0]],
        plane_ids=[0, 0, 1, 1],
    )
    builder = SatelliteGraphBuilder(strategy="orbital_plane", enable_cache=True)

    first_edges, _ = builder.build_graph_edges(satellites, timestep=0)
    assert _edge_pairs(first_edges) == {(0, 1), (1, 0), (2, 3), (3, 2)}

    satellites.at["SAT-1", "plane_id"] = 1
    second_edges, _ = builder.build_graph_edges(satellites, timestep=0)
    assert _edge_pairs(second_edges) == {
        (1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2)
    }
    assert builder.get_cache_stats()["cache_misses"] == 2


def test_range_rate_is_km_per_second_for_both_calculation_paths(monkeypatch):
    monkeypatch.setattr(config, "EDGE_FEATURE_SET", "r")
    monkeypatch.setattr(config, "INCLUDE_RANGE_RATE", True)
    builder = SatelliteGraphBuilder(strategy="distance_based", enable_cache=False)
    edge_index = torch.tensor([[0], [1]], dtype=torch.long)
    previous_positions = torch.tensor([[0.0, 0.0, 0.0], [6.4, 0.0, 0.0]])
    positions = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])

    from_positions = builder._compute_edge_attributes(
        positions,
        edge_index,
        prev_positions=previous_positions,
        dt=1.0,  # one hour; 3.6 km / 3600 s = 0.001 km/s
    )
    np.testing.assert_allclose(from_positions[:, -1].numpy(), [0.001], atol=1e-8)

    monkeypatch.setattr(config, "EDGE_FEATURE_SET", "rv")
    velocities = torch.tensor([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0]])
    from_velocities = builder._compute_edge_attributes(
        positions, edge_index, velocities=velocities
    )
    np.testing.assert_allclose(from_velocities[:, -1].numpy(), [0.001], atol=1e-8)


def test_public_r_feature_path_uses_velocity_for_requested_range_rate(monkeypatch):
    monkeypatch.setattr(config, "EDGE_FEATURE_SET", "r")
    monkeypatch.setattr(config, "INCLUDE_RANGE_RATE", True)
    satellites = _satellite_frame(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        velocities=[[0.0, 0.0, 0.0], [0.001, 0.0, 0.0]],
    )
    builder = SatelliteGraphBuilder(
        strategy="distance_based", max_distance=20.0, enable_cache=False
    )

    edge_index, edge_attr = builder.build_graph_edges(satellites, timestep=0)

    assert edge_attr.shape == (2, 8)
    np.testing.assert_allclose(edge_attr[:, -1].numpy(), [0.001, 0.001], atol=1e-8)
    direct_attr = builder.compute_edge_attributes(satellites, edge_index, timestep=0)
    np.testing.assert_allclose(direct_attr[:, -1].numpy(), [0.001, 0.001], atol=1e-8)


class _FailingStrategy(GraphBuilderStrategy):
    def build_edges(self, satellites_df, positions, time_idx, idx_map):
        raise RuntimeError("synthetic graph construction failure")


class _MalformedEmptyStrategy(GraphBuilderStrategy):
    def build_edges(self, satellites_df, positions, time_idx, idx_map):
        return np.empty(0, dtype=np.int64)


def test_valid_empty_graph_is_preserved_but_errors_fail_fast(monkeypatch):
    monkeypatch.setattr(config, "GRAPH_CACHE", True)
    monkeypatch.setattr(config, "EDGE_FEATURE_SET", "r")
    monkeypatch.setattr(config, "INCLUDE_RANGE_RATE", False)
    satellites = _satellite_frame([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])

    valid_empty = SatelliteGraphBuilder(
        strategy="distance_based", max_distance=1.0, fail_fast=True
    )
    empty_edges, empty_attrs = valid_empty.build_graph_edges(satellites, timestep=0)
    assert empty_edges.shape == (2, 0)
    assert empty_attrs.shape[0] == 0

    failing = SatelliteGraphBuilder(strategy="distance_based", fail_fast=True)
    failing.strategy = _FailingStrategy()
    with pytest.raises(GraphConstructionError, match="build_graph_edges failed") as error:
        failing.build_graph_edges(satellites, timestep=0)
    assert isinstance(error.value.__cause__, RuntimeError)

    malformed = SatelliteGraphBuilder(strategy="distance_based", fail_fast=True)
    malformed.strategy = _MalformedEmptyStrategy()
    with pytest.raises(GraphConstructionError, match=r"expected \[E, 2\]"):
        malformed.build_graph_edges(satellites, timestep=0)

    opt_out = SatelliteGraphBuilder(strategy="distance_based", fail_fast=False)
    opt_out.strategy = _FailingStrategy()
    fallback_edges, fallback_attrs = opt_out.build_graph_edges(satellites, timestep=0)
    assert fallback_edges.shape == (2, 0)
    assert fallback_attrs.shape[0] == 0
