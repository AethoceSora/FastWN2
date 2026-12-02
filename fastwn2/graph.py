"""Bipartite grid/mesh message passing. Edges are sorted by receiver."""

import numpy as np
import torch


class Graph(torch.nn.Module):
    def __init__(self, path, device, *, fast=False):
        super().__init__()
        self.fast = fast
        self.segments = None
        self.uniform_three = False
        self.geometry_precision = None
        self.register_buffer("encoded_geometry", None, persistent=False)
        if fast:
            self.register_load_state_dict_post_hook(self._invalidate_geometry)
        self.register_buffer("message_weight_half", None, persistent=False)
        with np.load(path) as graph:
            if fast:
                # Edges are statically sorted by receiver. Split only between
                # receivers, so a segment is complete in exactly one chunk.
                receiver = graph["receiver"]
                offsets = np.searchsorted(receiver, np.arange(receiver[-1] + 2))
                self.register_buffer(
                    "offsets", torch.as_tensor(offsets, device=device), persistent=False
                )
                self.segments = []
                edge_chunk = 196608
                node = 0
                while node < len(offsets) - 1:
                    stop = (
                        int(
                            np.searchsorted(
                                offsets, offsets[node] + edge_chunk, side="right"
                            )
                        )
                        - 1
                    )
                    stop = max(node + 1, stop)
                    n_edges = np.diff(offsets[node : stop + 1])
                    degree = int(n_edges[0]) if np.all(n_edges == n_edges[0]) else 0
                    self.segments.append(
                        (slice(offsets[node], offsets[stop]), slice(node, stop), degree)
                    )
                    node = stop
                self.uniform_three = all(degree == 3 for _, _, degree in self.segments)
            for name in ("sender", "receiver", "features"):
                tensor = torch.as_tensor(graph[name], device=device)
                if name != "features":
                    tensor = tensor.long()
                self.register_buffer(name, tensor, persistent=False)

    def _invalidate_geometry(self, module, incompatible_keys):
        self.encoded_geometry = None

    @torch.inference_mode()
    def edge_geometry(self, weights, prefix, edge_weight):
        """Cache the geometry before its forecast-dependent scale and shift."""
        from .fast_graph import modulated_norm

        precision = torch.backends.cuda.matmul.fp32_precision
        if self.encoded_geometry is not None and self.geometry_precision == precision:
            return self.encoded_geometry
        shared = prefix + "/shared_dense/mlp"
        projected = self.features.new_empty(
            (len(self.features), weights.values[shared + "/linear_1:w"].shape[1])
        )
        neutral = projected.new_zeros((1, 2 * projected.shape[1]))
        for edges, _, _ in self.segments:
            x = self.features[edges] @ edge_weight
            hidden = torch.nn.functional.silu(
                x + weights.values[shared + "/linear_0:b"]
            )
            projected[edges] = modulated_norm(
                weights.linear(hidden, shared + "/linear_1"), neutral
            )
        self.encoded_geometry = projected
        self.geometry_precision = precision
        return projected


def message_passing(source, target, graph, conditioning, weights, *, to_mesh):
    direction = "grid_to_mesh" if to_mesh else "mesh_to_grid"
    edge_type = "points_to_mesh_nodes" if to_mesh else "mesh_to_points_nodes"
    prefix = direction + "_gnn"
    edge_encoder = prefix + "/edge_encoder"
    deep = prefix + "/deep_gnn"
    processor = deep + "/processor_edges_0_"
    edge_weight = weights.values[
        edge_encoder
        + "/split_input_matmul:w_spatial_feature=distance,rel_x,rel_y,rel_z"
    ]
    projected_sender = weights.linear(source, processor + "sender_" + edge_type)
    chunk = 65536 if graph.fast else 8192
    streamed = graph.fast and not to_mesh and graph.uniform_three
    projected_receiver = (
        None
        if to_mesh or streamed
        else weights.linear(target, processor + "receiver_" + edge_type)
    )
    aggregate = (
        None
        if streamed
        else torch.zeros_like(target, dtype=torch.float32 if to_mesh else target.dtype)
    )
    path = processor + edge_type
    if graph.fast:
        from .fast_graph import modulated_norm, norm_reduce, project_edges

        batches = graph.segments
        message_mod = weights.linear(
            conditioning, path + "/normalization/linear_norm_conditioning/linear"
        )
        geometry = graph.edge_geometry(weights, edge_encoder, edge_weight)
        geometry_mod = weights.linear(
            conditioning,
            edge_encoder
            + "/shared_dense/normalization/linear_norm_conditioning/linear",
        )
    else:
        batches = (
            (slice(i, i + chunk), None, 0) for i in range(0, len(graph.sender), chunk)
        )
    for sl, node_slice, degree in batches:
        receiver = graph.receiver[sl]
        if streamed:
            projected_receiver = weights.linear(
                target[node_slice], processor + "receiver_" + edge_type
            )
        if graph.fast:
            activated = project_edges(
                geometry[sl],
                weights.values[processor + "edge_" + edge_type + ":w"],
                projected_sender,
                projected_receiver,
                graph.sender[sl],
                receiver,
                weights.values[path + "/mlp/linear_0:b"],
                receiver_degree=degree if streamed else 0,
                geometry_mod=geometry_mod,
            )
            messages = torch.addmm(
                weights.values[path + "/mlp/linear_1:b"].half(),
                activated,
                graph.message_weight_half,
                out_dtype=torch.float16,
            )
            if streamed:
                block = target[node_slice]
                features = block.new_empty((len(block), 2 * block.shape[1]))
                norm_reduce(messages, message_mod, features, degree, nodes=block)
                block += weights.dense(
                    features, conditioning, deep + "/processor_nodes_0_point_nodes"
                )
                continue
            if degree == 3:
                norm_reduce(messages, message_mod, aggregate[node_slice], degree)
                continue
            messages = modulated_norm(messages, message_mod)
        else:
            edges = weights.dense(
                graph.features[sl] @ edge_weight,
                conditioning,
                edge_encoder + "/shared_dense",
                preprojected=True,
            )
            projected_edges = weights.linear(edges, processor + "edge_" + edge_type)
            hidden = projected_edges + projected_sender[graph.sender[sl]]
            if projected_receiver is not None:
                hidden = hidden + projected_receiver[receiver]
            messages = weights.dense(
                hidden, conditioning, processor + edge_type, preprojected=True
            )
        # Receivers are sorted in the geometry asset. Reduce in edge order
        # before adding each unique row, including rows split across chunks.
        values = messages.to(aggregate.dtype)
        if node_slice is None:
            nodes, counts = torch.unique_consecutive(receiver, return_counts=True)
            aggregate[nodes] += torch.segment_reduce(values, "sum", lengths=counts)
        elif degree:
            aggregate[node_slice] = values.view(-1, degree, values.shape[1]).sum(1)
        else:
            offsets = graph.offsets[node_slice.start : node_slice.stop + 1] - sl.start
            aggregate[node_slice] = torch.segment_reduce(
                values, "sum", offsets=offsets, unsafe=True
            )
    if streamed:
        return target
    if to_mesh:
        aggregate.div_(4)
    node_prefix = deep + "/processor_nodes_0_"
    target_kind = "mesh_nodes" if to_mesh else "point_nodes"
    for i in range(0, len(target), chunk):
        sl = slice(i, i + chunk)
        if (
            weights.values[node_prefix + target_kind + "/mlp/linear_0:w"].dtype
            == torch.float16
        ):
            features = torch.empty(
                (len(target[sl]), 2 * target.shape[1]),
                device=target.device,
                dtype=torch.float16,
            )
            torch.cat((target[sl], aggregate[sl]), dim=1, out=features)
        else:
            features = torch.cat([target[sl], aggregate[sl].to(target.dtype)], dim=-1)
        target[sl] += weights.dense(features, conditioning, node_prefix + target_kind)
    if to_mesh:
        for i in range(0, len(source), chunk):
            sl = slice(i, i + chunk)
            source[sl] += weights.dense(
                source[sl], conditioning, node_prefix + "point_nodes"
            )
    return target
