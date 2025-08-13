import re
from torch_geometric.data import HeteroData


class HierarchicalConnectedComponentData(HeteroData):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # InitialPairEncoding
        #   x: (num_nodes, num_node_features), node features
        #   pos: (num_nodes, 3), node positions
        #   edge_attr: (num_edges, num_edge_features), edge features
        #   edge_index: (2, num_edges), edge indices
        #   1-pair_index: (2, num_1-pairs), 1-pair indices
        #   1-pair_h: (num_1-pairs, num_hidden_features), 1-pair hidden features

        # HighestOrderPairEncoding
        #   order (or k): (int), order of connected component
        #   max_num_k_nodes: (int), maximum number of nodes in a k-connected component
        #   1-pair_h: (num_1-pairs, num_hidden_features), 1-pair hidden features
        #   index_to_select_{k}-pairs_from_init: (num_k_pairs,), index to select k-pairs from 1-pairs
        #   k-pair_pe: (num_k_pairs, num_pe_features), k-pair positional encoding
        #   k-pair_h: (B, num_hidden_features, maximal_num_k_nodes, maximal_num_k_nodes), dense k-pair hidden features

        # DenseBlock4O
        #   dense_4-pair_h: (B, num_hidden_features, maximal_num_4_nodes, maximal_num_4_nodes), dense 4-pair hidden features
        #   4-pair_index: (2, num_k_pairs), 4-pair indices
        #   4-node_batch: (num_k_nodes,), 4-node batch indices
        #   4-pair_h: (B, num_hidden_features, maximal_num_4_nodes, maximal_num_4_nodes), dense 4-pair hidden features

        # HighOrderPairEncoding
        #   order (or k): (int), order of (current) connected component
        #   higher_order (or h): (int), order of higher-order connected component
        #   max_num_k_nodes: (int), maximum number of nodes in a k-connected component
        #   1-pair_h: (num_1-pairs, num_hidden_features), 1-pair hidden features
        #   index_to_select_{k}-pairs_from_init: (num_k_pairs,), index to select k-pairs from 1-pairs
        #   k-pair_pe: (num_k_pairs, num_pe_features), k-pair positional encoding
        #   k-pair_h: (num_h_pairs, num_hidden_features), h-pair hidden features
        #   index_to_scatter_{h}-pairs_to_{k}-pairs: (num_k_pairs,), index to scatter h-pairs to k-pairs

        # DenseBlock3O
        #   dense_3-pair_h: (B, num_hidden_features, maximal_num_3_nodes, maximal_num_3_nodes), dense 3-pair hidden features
        #   3-pair_index: (2, num_k_pairs), 3-pair indices
        #   3-node_batch: (num_k_nodes,), 3-node batch indices
        #   3-pair_h: (B, num_hidden_features, maximal_num_3_nodes, maximal_num_3_nodes), dense 3-pair hidden features

        # DenseBlock2O
        #   dense_2-pair_h: (B, num_hidden_features, maximal_num_2_nodes, maximal_num_2_nodes), dense 2-pair hidden features
        #   2-pair_index: (2, num_k_pairs), 2-pair indices
        #   2-node_batch: (num_k_nodes,), 2-node batch indices
        #   2-pair_h: (B, num_hidden_features, maximal_num_2_nodes, maximal_num_2_nodes), dense 2-pair hidden features

    def _get_number_of_ho_pairs(self, order):
        return self[f"{order}o_pair_index"].size(1)

    def __inc__(self, key, value, *args, **kwargs):
        if re.match(r'^index_to_select_\d+o_pairs_from_pairs$', key):
            return self.num_nodes ** 2

        elif match := re.match(r'^index_to_scatter_\d+o_pairs_to_(\d+)o_pairs$', key):
            lower_order = int(match.group(1))
            return self._get_number_of_ho_pairs(lower_order)

        elif re.match(r'^\d+o_pair_index$', key):
            return self._get_number_of_ho_pairs(lower_order)
        else:
            return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if re.match(r'^index_to_select_\d+o_pairs_from_pairs$', key):
            return 0
        elif re.match(r'^index_to_scatter_\d+o_pairs_to_\d+o_pairs$', key):
            return 0
        elif re.match(r'^\d+o_pair_index$', key):
            return 1
        else:
            return super().__cat_dim__(key, value, *args, **kwargs)
