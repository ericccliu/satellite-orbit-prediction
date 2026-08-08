from typing import Tuple, List, Dict, Optional
from collections import OrderedDict
import hashlib
import itertools
import numpy as np
import torch
import pandas as pd
from abc import ABC, abstractmethod
from scipy.spatial import cKDTree
from functools import lru_cache
try:
    import faiss  # faiss-cpu
    _FAISS_AVAILABLE = True
except Exception:
    faiss = None
    _FAISS_AVAILABLE = False
from config import config, logger

# 动态计算边属性维度
def get_edge_attr_dim() -> int:
    """根据 EDGE_FEATURE_SET 计算边特征维度"""
    feature_set = getattr(config, 'EDGE_FEATURE_SET', 'r')
    include_range_rate = getattr(config, 'INCLUDE_RANGE_RATE', False)
    dim_map = {
        'r': 7,       # [‖Δr‖, Δr̂(3), Δr(3)]
        'rv': 14,     # r(7) + v(7): [‖Δv‖, Δv̂(3), Δv(3)]
        'rv_rtn': 20, # rv(14) + RTN投影(6)
        'rv_rtn_dyn': 21  # rv_rtn(20) + range_rate(1)
    }
    base_dim = dim_map.get(feature_set, 7)
    if include_range_rate and feature_set != 'rv_rtn_dyn':
        return base_dim + 1
    return base_dim

_EMPTY_EDGE_INDEX = torch.zeros((2, 0), dtype=torch.long)


class GraphConstructionError(RuntimeError):
    """Raised when graph construction cannot produce a valid graph."""


def _update_fingerprint_with_value(hasher, value) -> None:
    """Add a numeric array or scalar's content, rather than its identity, to a hash."""
    if isinstance(value, np.ndarray):
        array = np.asarray(value)
        hasher.update(str(array.shape).encode("utf-8"))
        hasher.update(array.dtype.str.encode("utf-8"))
        if array.dtype.hasobject:
            for item in array.flat:
                _update_fingerprint_with_value(hasher, item)
        else:
            hasher.update(np.ascontiguousarray(array).tobytes())
        return

    hasher.update(type(value).__qualname__.encode("utf-8"))
    hasher.update(repr(value).encode("utf-8", errors="backslashreplace"))


def _array_fingerprint(array: np.ndarray) -> bytes:
    """Return a content fingerprint suitable for cache invalidation."""
    hasher = hashlib.blake2b(digest_size=16)
    _update_fingerprint_with_value(hasher, np.asarray(array))
    return hasher.digest()


def _empty_edge_attr() -> torch.Tensor:
    """Create an empty edge attribute tensor that matches the current config."""
    dim = getattr(config, 'EDGE_ATTR_DIM', get_edge_attr_dim())
    return torch.zeros((0, dim), dtype=torch.float)

class GraphBuilderStrategy(ABC):
    @abstractmethod
    def build_edges(self, satellites_df: pd.DataFrame, positions: np.ndarray, time_idx: int, idx_map: Dict) -> np.ndarray:
        raise NotImplementedError()

class OrbitalPlaneStrategy(GraphBuilderStrategy):
    """Connect satellites within each orbital plane using a ring topology."""

    def build_edges(
        self,
        satellites_df: pd.DataFrame,
        positions: np.ndarray,
        time_idx: int,
        idx_map: Dict,
    ) -> np.ndarray:
        if positions.shape[0] < 2:
            return np.empty((0, 2), dtype=np.int64)

        edges: List[np.ndarray] = []
        for _, group in satellites_df.groupby("plane_id"):
            node_ids = [idx_map.get(sat_id) for sat_id in group.index]
            node_ids = [nid for nid in node_ids if nid is not None]
            if len(node_ids) < 2:
                continue

            plane_positions = positions[node_ids]
            angles = np.arctan2(plane_positions[:, 1], plane_positions[:, 0])
            order = np.argsort(angles)
            sorted_nodes = np.asarray(node_ids, dtype=np.int64)[order]

            forward = np.stack(
                [sorted_nodes, np.roll(sorted_nodes, -1)], axis=1
            )
            edges.append(forward)

        if not edges:
            return np.empty((0, 2), dtype=np.int64)

        forward_edges = np.concatenate(edges, axis=0)
        backward_edges = forward_edges[:, [1, 0]]
        return np.concatenate([forward_edges, backward_edges], axis=0)


class DistanceBasedStrategy(GraphBuilderStrategy):
    """Connect satellites that fall within a fixed Euclidean distance."""

    def __init__(self, max_distance: float) -> None:
        self.max_distance = float(max_distance)

    def build_edges(
        self,
        satellites_df: pd.DataFrame,
        positions: np.ndarray,
        time_idx: int,
        idx_map: Dict,
    ) -> np.ndarray:
        if positions.shape[0] < 2:
            return np.empty((0, 2), dtype=np.int64)

        tree = cKDTree(positions)
        pairs = tree.query_pairs(self.max_distance, output_type="ndarray")
        if pairs.size == 0:
            return np.empty((0, 2), dtype=np.int64)

        reverse = pairs[:, [1, 0]]
        return np.vstack([pairs, reverse])


class KNNStrategy(GraphBuilderStrategy):
    """Connect each satellite to its ``k`` nearest neighbours."""

    def __init__(self, k: int = 5) -> None:
        self.k = max(1, int(k))

    def build_edges(
        self,
        satellites_df: pd.DataFrame,
        positions: np.ndarray,
        time_idx: int,
        idx_map: Dict,
    ) -> np.ndarray:
        n = positions.shape[0]
        if n < 2:
            return np.empty((0, 2), dtype=np.int64)

        use_faiss = (
            _FAISS_AVAILABLE
            and getattr(config, 'USE_FAISS_ANN', False)
            and n >= getattr(config, 'FAISS_THRESHOLD', 1000)
        )

        k_query = min(self.k + 1, n)

        if use_faiss:
            try:
                data = positions.astype('float32')
                index = faiss.IndexFlatL2(data.shape[1])
                index.add(data)
                _, indices = index.search(data, k_query)
                logger.info(f"FAISS ANN 已用于 KNN 图构建 (n={n}, k={k_query})")
            except Exception as e:
                logger.warning(f"FAISS 图构建失败，回退到 cKDTree: {e}")
                use_faiss = False

        if not use_faiss:
            tree = cKDTree(positions)
            _, indices = tree.query(positions, k=k_query)

        neighbors = indices[:, None] if indices.ndim == 1 else indices[:, 1:]
        rows = np.repeat(np.arange(n, dtype=np.int64), neighbors.shape[1])
        cols = neighbors.reshape(-1).astype(np.int64)
        mask = rows != cols
        edges = np.column_stack((rows[mask], cols[mask]))
        if edges.size == 0:
            return np.empty((0, 2), dtype=np.int64)

        reverse = edges[:, [1, 0]]
        combined = np.vstack([edges, reverse])
        return np.unique(combined, axis=0)


class MultiScaleStrategy(GraphBuilderStrategy):
    """Combine intra-plane rings with sparse inter-plane connections."""

    def __init__(self, k_inter_plane: int = 1, center_cache_cap: int = 256) -> None:
        self.k_inter_plane = max(1, int(k_inter_plane))
        self.orbital_strategy = OrbitalPlaneStrategy()
        self._plane_center_cache: OrderedDict = OrderedDict()
        self._center_cache_cap = center_cache_cap

    def build_edges(
        self,
        satellites_df: pd.DataFrame,
        positions: np.ndarray,
        time_idx: int,
        idx_map: Dict,
    ) -> np.ndarray:
        intra_edges = self.orbital_strategy.build_edges(
            satellites_df, positions, time_idx, idx_map
        )

        plane_groups: List[np.ndarray] = []
        centers: List[np.ndarray] = []
        plane_labels: List = []

        for plane_id, group in satellites_df.groupby("plane_id"):
            node_ids = [idx_map.get(sat_id) for sat_id in group.index]
            node_ids = [nid for nid in node_ids if nid is not None]
            if not node_ids:
                continue
            plane_groups.append(np.asarray(node_ids, dtype=np.int64))
            centers.append(positions[node_ids].mean(axis=0))
            plane_labels.append(plane_id)

        if len(plane_groups) <= 1:
            return intra_edges

        # Plane centres depend on the current positions.  Including a content
        # fingerprint prevents an in-place DataFrame mutation from reusing
        # centres computed for an earlier state at the same time index.
        plane_membership = tuple(
            tuple(node_ids.tolist()) for node_ids in plane_groups
        )
        cache_key = (
            time_idx,
            tuple(plane_labels),
            plane_membership,
            _array_fingerprint(positions),
        )
        centers_array = self._plane_center_cache.get(cache_key)
        if centers_array is None:
            centers_array = np.stack(centers, axis=0)
            # 有界 LRU 淘汰
            while len(self._plane_center_cache) >= self._center_cache_cap:
                self._plane_center_cache.popitem(last=False)
            self._plane_center_cache[cache_key] = centers_array
        else:
            self._plane_center_cache.move_to_end(cache_key)

        tree = cKDTree(centers_array)
        k_query = min(self.k_inter_plane + 1, centers_array.shape[0])
        _, neighbours = tree.query(centers_array, k=k_query)
        if neighbours.ndim == 1:
            neighbours = neighbours[:, None]

        inter_edges: List[List[int]] = []
        for i, neighbour_list in enumerate(neighbours):
            source_nodes = plane_groups[i]
            if source_nodes.size == 0:
                continue

            for neighbour_idx in neighbour_list:
                if neighbour_idx == i:
                    continue

                target_nodes = plane_groups[int(neighbour_idx)]
                if target_nodes.size == 0:
                    continue

                src_tree = cKDTree(positions[source_nodes])
                distances, idxs = src_tree.query(positions[target_nodes], k=1)
                if distances.ndim == 0:
                    distances = np.asarray([distances])
                    idxs = np.asarray([idxs])

                best_target = int(np.argmin(distances))
                src_node = int(source_nodes[idxs[best_target]])
                tgt_node = int(target_nodes[best_target])
                inter_edges.append([src_node, tgt_node])
                inter_edges.append([tgt_node, src_node])

        if not inter_edges:
            return intra_edges

        inter_edges_array = np.asarray(inter_edges, dtype=np.int64)
        if intra_edges.size == 0:
            return np.unique(inter_edges_array, axis=0)

        combined = np.vstack([intra_edges, inter_edges_array])
        return np.unique(combined, axis=0)


class OrbitalPhaseAwareStrategy(GraphBuilderStrategy):
    """
    [OPTIMIZATION] 基于轨道相位差异构建边，连接即将交会的卫星。
    利用轨道力学先验知识，优先连接轨道高度相近且相位接近的卫星对。
    
    使用 cKDTree 在高度分桶后做相位近邻查询，避免 O(N²) 全量矩阵。
    对于 1000+ 节点场景，相比原始全矩阵方案可节省数量级的内存和时间。
    """
    
    def __init__(self, phase_threshold_deg: float = 30.0, altitude_threshold_km: float = 100.0) -> None:
        self.phase_threshold = np.radians(phase_threshold_deg)
        self.alt_threshold = altitude_threshold_km
        self.earth_radius = 6371.0  # km
        # N² 全矩阵仅在节点数低于此阈值时使用（小规模更快）
        self._vectorized_threshold = 500
    
    def build_edges(
        self,
        satellites_df: pd.DataFrame,
        positions: np.ndarray,
        time_idx: int,
        idx_map: Dict,
    ) -> np.ndarray:
        n = positions.shape[0]
        if n < 2:
            return np.empty((0, 2), dtype=np.int64)
        
        # 计算轨道参数
        radii = np.linalg.norm(positions, axis=1)
        altitudes = radii - self.earth_radius
        phases = np.arctan2(positions[:, 1], positions[:, 0])  # [-π, π]
        
        # 小规模场景：保留原始向量化方案（O(N²) 但常数小）
        if n <= self._vectorized_threshold:
            alt_diff = np.abs(altitudes[:, None] - altitudes[None, :])
            phase_diff = np.abs(phases[:, None] - phases[None, :])
            phase_diff = np.minimum(phase_diff, 2 * np.pi - phase_diff)
            mask = (alt_diff < self.alt_threshold) & (phase_diff < self.phase_threshold)
            np.fill_diagonal(mask, False)
            edges = np.column_stack(np.where(mask))
            if edges.size == 0:
                return np.empty((0, 2), dtype=np.int64)
            return edges.astype(np.int64)
        
        # 大规模场景：高度分桶 + 桶内 cKDTree 相位查询
        # 将卫星按高度分桶，桶宽 = alt_threshold
        alt_min = altitudes.min()
        bucket_ids = ((altitudes - alt_min) / self.alt_threshold).astype(np.int32)
        
        # 为每个桶及其相邻桶构建边
        from collections import defaultdict
        buckets: Dict[int, List[int]] = defaultdict(list)
        for i, bid in enumerate(bucket_ids):
            buckets[bid].append(i)
        
        edge_pairs: List[np.ndarray] = []
        processed_bucket_pairs = set()
        
        for bid, members in buckets.items():
            # 检查当前桶和相邻桶（bid-1, bid, bid+1）
            for neighbor_bid in (bid - 1, bid, bid + 1):
                if neighbor_bid not in buckets:
                    continue
                pair_key = (min(bid, neighbor_bid), max(bid, neighbor_bid))
                if pair_key in processed_bucket_pairs and bid != neighbor_bid:
                    continue
                processed_bucket_pairs.add(pair_key)
                
                if bid == neighbor_bid:
                    # 桶内自连接
                    indices = np.array(members, dtype=np.int64)
                    if len(indices) < 2:
                        continue
                    bucket_phases = phases[indices]
                    # 用 (cos, sin) 二维坐标做 KDTree 查询来近似相位距离
                    phase_xy = np.column_stack([np.cos(bucket_phases), np.sin(bucket_phases)])
                    # 相位阈值对应的欧氏距离: 2*sin(θ/2)
                    eucl_thresh = 2.0 * np.sin(self.phase_threshold / 2.0)
                    tree = cKDTree(phase_xy)
                    pairs = tree.query_pairs(eucl_thresh, output_type='ndarray')
                    if pairs.size > 0:
                        mapped = np.column_stack([indices[pairs[:, 0]], indices[pairs[:, 1]]])
                        edge_pairs.append(mapped)
                        edge_pairs.append(mapped[:, [1, 0]])
                else:
                    # 跨桶连接
                    src_indices = np.array(members, dtype=np.int64)
                    dst_indices = np.array(buckets[neighbor_bid], dtype=np.int64)
                    if len(src_indices) == 0 or len(dst_indices) == 0:
                        continue
                    
                    src_phases = phases[src_indices]
                    dst_phases = phases[dst_indices]
                    
                    dst_xy = np.column_stack([np.cos(dst_phases), np.sin(dst_phases)])
                    src_xy = np.column_stack([np.cos(src_phases), np.sin(src_phases)])
                    
                    eucl_thresh = 2.0 * np.sin(self.phase_threshold / 2.0)
                    dst_tree = cKDTree(dst_xy)
                    
                    for si, sxy in enumerate(src_xy):
                        neighbors = dst_tree.query_ball_point(sxy, eucl_thresh)
                        for ni in neighbors:
                            src_global = src_indices[si]
                            dst_global = dst_indices[ni]
                            edge_pairs.append(np.array([[src_global, dst_global], [dst_global, src_global]], dtype=np.int64))
        
        if not edge_pairs:
            return np.empty((0, 2), dtype=np.int64)
        
        edges = np.concatenate(edge_pairs, axis=0)
        return np.unique(edges, axis=0)


class IncrementalGraphStrategy(GraphBuilderStrategy):
    """
    [OPTIMIZATION] 增量图更新策略。
    只有当卫星位置变化超过阈值时才重新计算边，否则复用上一时间步的边。
    可显著减少大规模星座的图构建开销。
    """
    
    def __init__(self, base_strategy: GraphBuilderStrategy, 
                 position_threshold: float = 50.0,
                 update_ratio_threshold: float = 0.15) -> None:
        """
        Args:
            base_strategy: 基础图构建策略
            position_threshold: 位置变化阈值（km），超过才触发局部更新
            update_ratio_threshold: 变化节点比例阈值，超过则完全重建
        """
        self.base = base_strategy
        self.threshold = position_threshold
        self.ratio_threshold = update_ratio_threshold
        self.prev_positions: Optional[np.ndarray] = None
        self.prev_edges: Optional[np.ndarray] = None
        self.prev_time_idx: int = -1
        self.prev_node_order: Optional[Tuple] = None
        self.prev_topology: Optional[Tuple] = None

    @staticmethod
    def _topology_state(satellites_df: pd.DataFrame) -> Tuple:
        plane_ids = (
            tuple(satellites_df["plane_id"].to_list())
            if "plane_id" in satellites_df.columns
            else ()
        )
        return tuple(satellites_df.index), plane_ids

    def _rebuild_all(
        self,
        satellites_df: pd.DataFrame,
        positions: np.ndarray,
        time_idx: int,
        idx_map: Dict,
    ) -> np.ndarray:
        self.prev_edges = self.base.build_edges(satellites_df, positions, time_idx, idx_map)
        self.prev_positions = positions.copy()
        self.prev_time_idx = time_idx
        self.prev_node_order = tuple(satellites_df.index)
        self.prev_topology = self._topology_state(satellites_df)
        return self.prev_edges

    def _local_update_distance_edges(self, positions: np.ndarray, changed_nodes: np.ndarray) -> np.ndarray:
        """仅更新变化节点相关的边（仅 DistanceBasedStrategy 生效）。"""
        if self.prev_edges is None or positions.shape[0] < 2:
            return np.empty((0, 2), dtype=np.int64)

        changed_nodes = np.asarray(changed_nodes, dtype=np.int64)
        if changed_nodes.size == 0:
            return self.prev_edges

        max_distance = float(getattr(self.base, "max_distance"))
        tree = cKDTree(positions)

        changed_mask = np.zeros(positions.shape[0], dtype=bool)
        changed_mask[changed_nodes] = True
        prev_edges = self.prev_edges
        keep_mask = (~changed_mask[prev_edges[:, 0]]) & (~changed_mask[prev_edges[:, 1]])
        kept_edges = prev_edges[keep_mask]

        local_edges: List[List[int]] = []
        for src in changed_nodes:
            neighbors = tree.query_ball_point(positions[src], r=max_distance)
            for dst in neighbors:
                if dst == src:
                    continue
                local_edges.append([int(src), int(dst)])
                local_edges.append([int(dst), int(src)])

        local_edges_arr = (
            np.asarray(local_edges, dtype=np.int64)
            if local_edges
            else np.empty((0, 2), dtype=np.int64)
        )

        if kept_edges.size == 0:
            return np.unique(local_edges_arr, axis=0) if local_edges_arr.size > 0 else local_edges_arr
        if local_edges_arr.size == 0:
            return kept_edges
        return np.unique(np.vstack([kept_edges, local_edges_arr]), axis=0)
    
    def build_edges(
        self,
        satellites_df: pd.DataFrame,
        positions: np.ndarray,
        time_idx: int,
        idx_map: Dict,
    ) -> np.ndarray:
        # 首次调用、时间步不连续、节点顺序或拓扑元数据变化时，完全重建。
        node_order = tuple(satellites_df.index)
        topology = self._topology_state(satellites_df)
        if (
            self.prev_positions is None
            or time_idx != self.prev_time_idx + 1
            or node_order != self.prev_node_order
            or topology != self.prev_topology
        ):
            return self._rebuild_all(satellites_df, positions, time_idx, idx_map)
        
        # 检测位置变化
        if positions.shape != self.prev_positions.shape:
            # 节点数量变化，完全重建
            return self._rebuild_all(satellites_df, positions, time_idx, idx_map)
        
        deltas = np.linalg.norm(positions - self.prev_positions, axis=1)
        changed_mask = deltas > self.threshold
        changed_ratio = changed_mask.sum() / len(positions)
        
        if changed_ratio > self.ratio_threshold:
            # 大量变化，完全重建
            self.prev_edges = self.base.build_edges(satellites_df, positions, time_idx, idx_map)
        elif changed_ratio > 0:
            changed_nodes = np.flatnonzero(changed_mask)
            if isinstance(self.base, DistanceBasedStrategy):
                self.prev_edges = self._local_update_distance_edges(positions, changed_nodes)
            else:
                self.prev_edges = self.base.build_edges(satellites_df, positions, time_idx, idx_map)
        # else: 无显著变化，复用上一时间步的边
        
        self.prev_positions = positions.copy()
        self.prev_time_idx = time_idx
        self.prev_node_order = node_order
        self.prev_topology = topology
        return self.prev_edges
    
    def reset(self):
        """重置状态，下次调用将完全重建"""
        self.prev_positions = None
        self.prev_edges = None
        self.prev_time_idx = -1
        self.prev_node_order = None
        self.prev_topology = None


class HybridStrategy(GraphBuilderStrategy):
    """Combine orbital plane rings with adaptive distance-based edges."""

    def __init__(self, max_distance: float, adaptive_percentile: int = 75) -> None:
        self.max_distance = float(max_distance)
        self.adaptive_percentile = int(adaptive_percentile)
        self.orbital = OrbitalPlaneStrategy()

    def build_edges(
        self,
        satellites_df: pd.DataFrame,
        positions: np.ndarray,
        time_idx: int,
        idx_map: Dict,
    ) -> np.ndarray:
        if positions.shape[0] < 2:
            return np.empty((0, 2), dtype=np.int64)

        orbital_edges = self.orbital.build_edges(
            satellites_df, positions, time_idx, idx_map
        )

        try:
            # 复用同一棵 KDTree，避免重复构建。
            tree = cKDTree(positions)
            if positions.shape[0] > 1:
                distances, _ = tree.query(positions, k=2)
                nn_distances = distances[:, 1]
                adaptive = float(
                    min(
                        self.max_distance,
                        np.percentile(nn_distances, self.adaptive_percentile),
                    )
                )
            else:
                adaptive = self.max_distance

            pairs = tree.query_pairs(adaptive, output_type="ndarray")
            if pairs.size == 0:
                dist_edges = np.empty((0, 2), dtype=np.int64)
            else:
                reverse = pairs[:, [1, 0]]
                dist_edges = np.vstack([pairs, reverse]).astype(np.int64, copy=False)
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("HybridStrategy adaptive failure: %s", exc)
            raise GraphConstructionError("HybridStrategy failed to construct distance edges") from exc

        if orbital_edges.size == 0:
            return dist_edges
        if dist_edges.size == 0:
            return orbital_edges

        combined = np.vstack([orbital_edges, dist_edges])
        return np.unique(combined, axis=0)


class SatelliteGraphBuilder:
    """Main entry point for constructing satellite graphs."""

    def __init__(
        self,
        strategy: str = "hybrid",
        max_distance: Optional[float] = None,
        enable_cache: bool = True,
        fail_fast: Optional[bool] = None,
    ) -> None:
        md = max_distance if max_distance is not None else getattr(config, "MAX_DISTANCE", 5000)
        self.max_distance = float(md)
        self.knn_k = int(getattr(config, "KNN_K", 5))
        self.incremental_graph_update = bool(
            getattr(config, "INCREMENTAL_GRAPH_UPDATE", False)
        )

        # 基础策略映射
        base_strategies = {
            "orbital_plane": OrbitalPlaneStrategy(),
            "distance_based": DistanceBasedStrategy(md),
            "knn": KNNStrategy(getattr(config, "KNN_K", 5)),
            "hybrid": HybridStrategy(md, getattr(config, "ADAPTIVE_PERCENTILE", 75)),
            "multiscale": MultiScaleStrategy(k_inter_plane=2),
            "orbital_phase": OrbitalPhaseAwareStrategy(
                getattr(config, "PHASE_THRESHOLD_DEG", 30.0),
                getattr(config, "ALTITUDE_THRESHOLD_KM", 100.0)
            ),
        }

        if strategy not in base_strategies:
            raise ValueError(f"Unknown graph strategy: {strategy}")

        self.strategy_name = strategy
        base_strategy = base_strategies[strategy]
        
        # [OPTIMIZATION] 可选包装增量更新策略
        if self.incremental_graph_update:
            self.strategy = IncrementalGraphStrategy(
                base_strategy,
                getattr(config, "POSITION_CHANGE_THRESHOLD_KM", 50.0),
                getattr(config, "INCREMENTAL_UPDATE_RATIO", 0.15)
            )
            logger.info(f"📊 启用增量图更新策略 (基础策略: {strategy})")
        else:
            self.strategy = base_strategy
        
        # [PERFORMANCE] 真正的 LRU 缓存（OrderedDict：访问时移到末尾，淘汰首部）
        self.enable_cache = enable_cache and getattr(config, "GRAPH_CACHE", True)
        self.fail_fast = (
            bool(getattr(config, "GRAPH_FAIL_FAST", True))
            if fail_fast is None
            else bool(fail_fast)
        )
        self._lru_edges: OrderedDict = OrderedDict()  # key -> (edge_index, edge_attr)
        self._lru_capacity = 1000
        self._cache_hits = 0
        self._cache_misses = 0

        # Cache one content-validated [N, 3] snapshot per state kind.
        self.all_positions_cache: Dict[Tuple[int, bytes], np.ndarray] = {}
        self.all_velocities_cache: Dict[Tuple[int, bytes], np.ndarray] = {}
        # 缓存 idx_map 以避免每次 cache-miss 重建
        self._idx_map_cache: Tuple[Optional[Tuple[int, bytes]], Dict] = (None, {})

    @staticmethod
    def _index_fingerprint(satellites_df: pd.DataFrame) -> bytes:
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(b"satellite-index")
        for sat_id in satellites_df.index:
            _update_fingerprint_with_value(hasher, sat_id)
        return hasher.digest()

    @staticmethod
    def _state_fingerprint(
        satellites_df: pd.DataFrame,
        state_key: str,
        index_fingerprint: bytes,
        timestep: int,
    ) -> bytes:
        """Fingerprint only the state slice used to build the requested graph."""
        if state_key not in satellites_df.columns:
            raise KeyError(f"Missing required state column: {state_key}")

        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(b"satellite-state")
        hasher.update(index_fingerprint)
        hasher.update(state_key.encode("utf-8"))
        hasher.update(str(timestep).encode("ascii"))
        for state_sequence in satellites_df[state_key].to_list():
            state_array = np.asarray(state_sequence)
            if state_array.ndim != 2 or state_array.shape[1] != 3:
                raise GraphConstructionError(
                    f"{state_key!r} states must have shape [T, 3], got {state_array.shape}"
                )
            if timestep < 0 or timestep >= state_array.shape[0]:
                raise IndexError(
                    f"time_idx={timestep} is outside {state_key!r} sequence length "
                    f"{state_array.shape[0]}"
                )
            _update_fingerprint_with_value(hasher, state_array[timestep])
        return hasher.digest()

    @staticmethod
    def _topology_fingerprint(
        satellites_df: pd.DataFrame, index_fingerprint: bytes
    ) -> bytes:
        """Fingerprint metadata consumed by graph topology strategies."""
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(b"satellite-topology")
        hasher.update(index_fingerprint)
        if "plane_id" in satellites_df.columns:
            for plane_id in satellites_df["plane_id"].to_list():
                _update_fingerprint_with_value(hasher, plane_id)
        return hasher.digest()

    @staticmethod
    def _positions_hash(positions: np.ndarray) -> bytes:
        """Return a full content fingerprint; sampling is unsafe for cache keys."""
        return _array_fingerprint(positions)

    def clear_cache(self) -> None:
        """Explicitly discard graph, state, and node-index caches."""
        self._lru_edges.clear()
        self.all_positions_cache.clear()
        self.all_velocities_cache.clear()
        self._idx_map_cache = (None, {})

        if isinstance(self.strategy, IncrementalGraphStrategy):
            self.strategy.reset()
            strategy = self.strategy.base
        else:
            strategy = self.strategy
        if isinstance(strategy, MultiScaleStrategy):
            strategy._plane_center_cache.clear()

    def invalidate_cache(self) -> None:
        """Compatibility-friendly explicit cache invalidation entry point."""
        self.clear_cache()

    def build_graph_edges(
        self,
        satellites_df: pd.DataFrame,
        timestep: int,
        positions_key: str = "positions",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Fewer than two nodes or a valid no-neighbour result are legitimate
        # empty graphs. All other construction failures are explicit by default.
        if len(satellites_df) < 2:
            return self._empty_edge_tensors()

        try:
            feature_set = getattr(config, "EDGE_FEATURE_SET", "r")
            include_range_rate = bool(getattr(config, "INCLUDE_RANGE_RATE", False))
            needs_velocity = (
                feature_set in ["rv", "rv_rtn", "rv_rtn_dyn"]
                or include_range_rate
            )
            if needs_velocity and "velocities" not in satellites_df.columns:
                raise GraphConstructionError(
                    f"EDGE_FEATURE_SET={feature_set!r} requires a velocities column"
                )
            index_fingerprint = self._index_fingerprint(satellites_df)

            position_fingerprint = None
            velocity_fingerprint = None
            topology_fingerprint = None
            if self.enable_cache:
                position_fingerprint = self._state_fingerprint(
                    satellites_df, positions_key, index_fingerprint, timestep
                )
                if needs_velocity:
                    velocity_fingerprint = self._state_fingerprint(
                        satellites_df, "velocities", index_fingerprint, timestep
                    )
                topology_fingerprint = self._topology_fingerprint(
                    satellites_df, index_fingerprint
                )
                cache_key = (
                    id(satellites_df),
                    self.strategy_name,
                    timestep,
                    positions_key,
                    feature_set,
                    include_range_rate,
                    topology_fingerprint,
                    position_fingerprint,
                    velocity_fingerprint,
                )
                if cache_key in self._lru_edges:
                    self._cache_hits += 1
                    self._lru_edges.move_to_end(cache_key)
                    cached_ei, cached_ea = self._lru_edges[cache_key]
                    return (
                        torch.from_numpy(cached_ei.copy()).to(torch.long),
                        torch.from_numpy(cached_ea.copy()).to(torch.float32),
                    )
                self._cache_misses += 1

            positions = self._extract_positions(
                satellites_df,
                timestep,
                positions_key,
                state_fingerprint=position_fingerprint,
            )
            if positions.shape[0] < 2:
                return self._empty_edge_tensors()

            idx_map_key = (id(satellites_df), index_fingerprint)
            if self._idx_map_cache[0] != idx_map_key:
                self._idx_map_cache = (
                    idx_map_key,
                    {sat_id: i for i, sat_id in enumerate(satellites_df.index)},
                )
            idx_map = self._idx_map_cache[1]
            edges = np.asarray(
                self.strategy.build_edges(satellites_df, positions, timestep, idx_map),
                dtype=np.int64,
            )
            if edges.ndim != 2 or edges.shape[1] != 2:
                raise GraphConstructionError(
                    f"Strategy returned edges with shape {edges.shape}; expected [E, 2]"
                )
            if edges.size == 0:
                return self._empty_edge_tensors()
            if np.any(edges < 0) or np.any(edges >= positions.shape[0]):
                raise GraphConstructionError("Strategy returned an edge outside the node range")

            edge_index = torch.from_numpy(edges.T).to(torch.long)
            positions_tensor = torch.from_numpy(positions).to(torch.float32)

            velocities_tensor = None
            if needs_velocity:
                velocities = self._extract_positions(
                    satellites_df,
                    timestep,
                    "velocities",
                    state_fingerprint=velocity_fingerprint,
                )
                if velocities.shape != positions.shape:
                    raise GraphConstructionError(
                        "Velocity states must have the same [N, 3] shape as positions"
                    )
                velocities_tensor = torch.from_numpy(velocities).to(torch.float32)

            edge_attr = self._compute_edge_attributes(
                positions_tensor, edge_index, velocities_tensor
            )

            if self.enable_cache:
                while len(self._lru_edges) >= self._lru_capacity:
                    self._lru_edges.popitem(last=False)
                self._lru_edges[cache_key] = (
                    edge_index.cpu().numpy().copy(),
                    edge_attr.cpu().numpy().copy(),
                )

            return edge_index, edge_attr
        except Exception as exc:  # pragma: no cover - exercised via contract tests
            logger.error("build_graph_edges failed: %s", exc)
            if self.fail_fast:
                if isinstance(exc, GraphConstructionError):
                    raise
                raise GraphConstructionError("build_graph_edges failed") from exc
            logger.warning(
                "Returning an empty graph because fail_fast=False was explicitly selected."
            )
            return self._empty_edge_tensors()

    def get_cache_stats(self) -> dict:
        """获取缓存统计信息"""
        total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total if total > 0 else 0.0
        return {
            "cache_enabled": self.enable_cache,
            "fail_fast": self.fail_fast,
            "cache_size": len(self._lru_edges),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "hit_rate": hit_rate
        }

    def compute_edge_attributes(
        self,
        satellites_df: pd.DataFrame,
        edge_index,
        timestep: int,
        positions_key: str = "positions",
        velocities_key: str = "velocities",
    ) -> torch.Tensor:
        if isinstance(edge_index, (list, tuple)) and len(edge_index) == 2:
            maybe_attr = edge_index[1]
            if isinstance(maybe_attr, torch.Tensor):
                return maybe_attr
            edge_index = edge_index[0]

        if edge_index is None:
            return _empty_edge_attr()
        if not isinstance(edge_index, torch.Tensor):
            edge_index = torch.as_tensor(edge_index, dtype=torch.long)

        try:
            if edge_index.ndim != 2 or edge_index.shape[0] != 2:
                raise GraphConstructionError(
                    f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}"
                )
            if edge_index.numel() == 0:
                return _empty_edge_attr()
            if len(satellites_df) < 2:
                raise GraphConstructionError("Non-empty edges require at least two nodes")

            feature_set = getattr(config, "EDGE_FEATURE_SET", "r")
            needs_velocity = (
                feature_set in ["rv", "rv_rtn", "rv_rtn_dyn"]
                or bool(getattr(config, "INCLUDE_RANGE_RATE", False))
            )
            if needs_velocity and velocities_key not in satellites_df.columns:
                raise GraphConstructionError(
                    f"EDGE_FEATURE_SET={feature_set!r} requires {velocities_key!r}"
                )

            index_fingerprint = self._index_fingerprint(satellites_df)
            position_fingerprint = (
                self._state_fingerprint(
                    satellites_df, positions_key, index_fingerprint, timestep
                )
                if self.enable_cache
                else None
            )
            positions = self._extract_positions(
                satellites_df,
                timestep,
                positions_key,
                state_fingerprint=position_fingerprint,
            )
            if positions.shape[0] < 2:
                raise GraphConstructionError("Non-empty edges require position states for two nodes")
            if torch.any(edge_index < 0) or torch.any(edge_index >= positions.shape[0]):
                raise GraphConstructionError("edge_index contains a node outside the position array")

            positions_tensor = torch.from_numpy(positions).to(torch.float32)
            velocities_tensor = None
            if needs_velocity:
                velocity_fingerprint = (
                    self._state_fingerprint(
                        satellites_df, velocities_key, index_fingerprint, timestep
                    )
                    if self.enable_cache
                    else None
                )
                velocities = self._extract_positions(
                    satellites_df,
                    timestep,
                    velocities_key,
                    state_fingerprint=velocity_fingerprint,
                )
                if velocities.shape != positions.shape:
                    raise GraphConstructionError(
                        "Velocity states must have the same [N, 3] shape as positions"
                    )
                velocities_tensor = torch.from_numpy(velocities).to(torch.float32)

            return self._compute_edge_attributes(
                positions_tensor, edge_index, velocities_tensor
            )
        except Exception as exc:  # pragma: no cover - exercised via contract tests
            logger.error("compute_edge_attributes failed: %s", exc)
            if self.fail_fast:
                if isinstance(exc, GraphConstructionError):
                    raise
                raise GraphConstructionError("compute_edge_attributes failed") from exc
            logger.warning(
                "Returning empty edge attributes because fail_fast=False was explicitly selected."
            )
            return _empty_edge_attr()

    def build_graph_for_sequence(
        self,
        satellites_df: pd.DataFrame,
        start_time_idx: int,
        seq_len: int,
        positions_key: str = "positions",
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        edge_index_seq: List[torch.Tensor] = []
        edge_attr_seq: List[torch.Tensor] = []

        for t in range(start_time_idx, start_time_idx + seq_len):
            edge_index, edge_attr = self.build_graph_edges(
                satellites_df, t, positions_key
            )
            edge_index_seq.append(edge_index)
            edge_attr_seq.append(edge_attr)

        return edge_index_seq, edge_attr_seq

    def _compute_edge_attributes(
        self, positions: torch.Tensor, edge_index: torch.Tensor,
        velocities: Optional[torch.Tensor] = None,
        prev_positions: Optional[torch.Tensor] = None,
        dt: float = 1.0
    ) -> torch.Tensor:
        """
        计算边特征
        
        Args:
            positions: [N, 3] 位置张量
            edge_index: [2, E] 边索引
            velocities: [N, 3] 速度张量（可选，用于速度特征）
            prev_positions: [N, 3] 上一时间步位置（可选，用于距离变化率）
            dt: 时间步长（小时；内部转换为秒）
        
        Returns:
            edge_attr: [E, D] 边特征，D由EDGE_FEATURE_SET和INCLUDE_RANGE_RATE决定
        """
        if edge_index.shape[1] == 0:
            return _empty_edge_attr()

        # 基础位置特征 [E, 7]: [‖Δr‖, Δr̂(3), Δr(3)]
        src = positions.index_select(0, edge_index[0])
        dst = positions.index_select(0, edge_index[1])
        rel = dst - src
        dists = torch.linalg.vector_norm(rel, dim=1, keepdim=True)
        directions = rel / (dists + 1e-8)
        edge_attr = torch.cat([dists, directions, rel], dim=1)
        
        # [FEATURE EXPANSION] 根据配置添加速度特征
        feature_set = getattr(config, 'EDGE_FEATURE_SET', 'r')
        
        v_rel = None
        v_src = None
        if velocities is not None:
            v_src = velocities.index_select(0, edge_index[0])
            v_dst = velocities.index_select(0, edge_index[1])
            v_rel = v_dst - v_src
        if feature_set in ['rv', 'rv_rtn', 'rv_rtn_dyn'] and v_rel is not None:
            # 添加速度特征 [E, 7]: [‖Δv‖, Δv̂(3), Δv(3)]
            v_norm = torch.linalg.vector_norm(v_rel, dim=1, keepdim=True)
            v_hat = v_rel / (v_norm + 1e-8)
            edge_attr = torch.cat([edge_attr, v_norm, v_hat, v_rel], dim=1)

        if feature_set in ['rv_rtn', 'rv_rtn_dyn'] and v_rel is not None and v_src is not None:
            rtn_features = self._project_relative_states_to_rtn(src, v_src, rel, v_rel)
            edge_attr = torch.cat([edge_attr, rtn_features], dim=1)
        
        # [OPTIMIZATION] 添加距离变化率特征（range rate）
        include_range_rate = getattr(config, 'INCLUDE_RANGE_RATE', False)
        if include_range_rate or feature_set == 'rv_rtn_dyn':
            if prev_positions is not None and prev_positions.shape == positions.shape:
                # 使用上一时间步计算距离变化率
                prev_src = prev_positions.index_select(0, edge_index[0])
                prev_dst = prev_positions.index_select(0, edge_index[1])
                prev_rel = prev_dst - prev_src
                prev_dists = torch.linalg.vector_norm(prev_rel, dim=1, keepdim=True)
                # Positions are in km and the public dt argument is hours.
                # Convert the finite difference to km/s so it matches the
                # velocity-projection branch below.
                dt_seconds = float(dt) * 3600.0
                if dt_seconds <= 0.0:
                    raise ValueError("dt must be positive when computing range_rate")
                range_rate = (dists - prev_dists) / dt_seconds  # km/s
            elif velocities is not None:
                # 使用速度近似距离变化率: dr/dt ≈ (v_dst - v_src) · r̂
                range_rate = torch.sum(v_rel * directions, dim=1, keepdim=True) if v_rel is not None else torch.zeros_like(dists)
            else:
                range_rate = torch.zeros_like(dists)
            
            edge_attr = torch.cat([edge_attr, range_rate], dim=1)
        
        return edge_attr.to(torch.float32)

    @staticmethod
    def _safe_normalize(vec: torch.Tensor, default_direction: Tuple[float, float, float]) -> torch.Tensor:
        """Normalize vec row-wise with a fallback direction when degenerate."""
        eps = 1e-8
        norm = torch.linalg.vector_norm(vec, dim=1, keepdim=True)
        normalized = vec / (norm + eps)
        default = vec.new_tensor(default_direction).unsqueeze(0).expand_as(vec)
        mask = norm > eps
        return torch.where(mask, normalized, default)

    def _project_relative_states_to_rtn(
        self,
        src_pos: torch.Tensor,
        src_vel: torch.Tensor,
        rel_pos: torch.Tensor,
        rel_vel: torch.Tensor,
    ) -> torch.Tensor:
        """
        Project relative position/velocity vectors into the RTN frame of the source node.

        Returns:
            Tensor with shape [E, 6]: (dr, dt, dn, dvr, dvt, dvn)
        """
        r_hat = self._safe_normalize(src_pos, (1.0, 0.0, 0.0))
        n_hat = self._safe_normalize(torch.cross(src_pos, src_vel, dim=1), (0.0, 0.0, 1.0))
        t_hat = self._safe_normalize(torch.cross(n_hat, r_hat, dim=1), (0.0, 1.0, 0.0))

        rot_matrix = torch.stack([r_hat, t_hat, n_hat], dim=1)  # [E, 3, 3]
        rel_pos_rtn = torch.bmm(rot_matrix, rel_pos.unsqueeze(-1)).squeeze(-1)
        rel_vel_rtn = torch.bmm(rot_matrix, rel_vel.unsqueeze(-1)).squeeze(-1)
        return torch.cat([rel_pos_rtn, rel_vel_rtn], dim=1)

    @staticmethod
    def _empty_edge_tensors() -> Tuple[torch.Tensor, torch.Tensor]:
        return _EMPTY_EDGE_INDEX.clone(), _empty_edge_attr()

    def _extract_state_slice(
        self,
        satellites_df: pd.DataFrame,
        state_key: str,
        time_idx: int,
        cache: Dict[Tuple[int, bytes], np.ndarray],
        state_fingerprint: Optional[bytes] = None,
    ) -> np.ndarray:
        """Extract one numeric [N, 3] state slice with mutation-safe caching."""
        if state_key not in satellites_df.columns:
            raise KeyError(f"Missing required state column: {state_key}")

        cache_key = None
        if self.enable_cache:
            if state_fingerprint is None:
                index_fingerprint = self._index_fingerprint(satellites_df)
                state_fingerprint = self._state_fingerprint(
                    satellites_df, state_key, index_fingerprint, time_idx
                )
            cache_key = (id(satellites_df), state_fingerprint)
            cached_states = cache.get(cache_key)
            if cached_states is not None:
                return cached_states

        try:
            state_vectors = []
            for state_sequence in satellites_df[state_key].to_list():
                state_array = np.asarray(state_sequence, dtype=np.float64)
                if state_array.ndim != 2 or state_array.shape[1] != 3:
                    raise GraphConstructionError(
                        f"{state_key!r} states must have shape [T, 3], got {state_array.shape}"
                    )
                if time_idx < 0 or time_idx >= state_array.shape[0]:
                    raise IndexError(
                        f"time_idx={time_idx} is outside {state_key!r} sequence length "
                        f"{state_array.shape[0]}"
                    )
                state_vectors.append(state_array[time_idx])
            state_slice = np.stack(state_vectors, axis=0)
        except GraphConstructionError:
            raise
        except Exception as exc:
            raise GraphConstructionError(
                f"Could not extract {state_key!r} state slice at time_idx={time_idx}"
            ) from exc

        if state_slice.shape != (len(satellites_df), 3):
            raise GraphConstructionError(
                f"{state_key!r} state slice must have shape [N, 3], got {state_slice.shape}"
            )
        if not np.isfinite(state_slice).all():
            raise GraphConstructionError(f"{state_key!r} state slice contains non-finite values")

        if cache_key is not None:
            # A cache hit is safe only when the content fingerprint for this
            # exact time slice matches. Retain one recent snapshot per
            # DataFrame to bound memory while supporting repeated requests.
            dataframe_id = id(satellites_df)
            for stale_key in [
                candidate for candidate in cache
                if candidate[0] == dataframe_id and candidate != cache_key
            ]:
                del cache[stale_key]
            cache[cache_key] = state_slice
        return state_slice

    def _extract_positions(
        self,
        satellites_df: pd.DataFrame,
        time_idx: int,
        state_key: str,
        state_fingerprint: Optional[bytes] = None,
    ) -> np.ndarray:
        """Return current [N, 3] states; invalid data is never zero-filled."""
        cache = (
            self.all_velocities_cache
            if "vel" in state_key
            else self.all_positions_cache
        )
        return self._extract_state_slice(
            satellites_df,
            state_key,
            time_idx,
            cache,
            state_fingerprint=state_fingerprint,
        )
