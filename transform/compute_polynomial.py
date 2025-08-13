import torch
from math import comb
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform


def compute_bernstein_polynomial(norm_adj: torch.Tensor, enc_dim: int):
    K = enc_dim - 2
    eye = torch.eye(norm_adj.size(0))
    adj0 = eye + norm_adj
    adj1 = eye - norm_adj

    base1_list = [eye, adj0 / 2.0] + [None] * (K - 1)
    base2_list = [eye, adj1 / 2.0] + [None] * (K - 1)
    for k in range(2, K + 1):
        lidx, ridx = k // 2, k - k // 2
        base1_list[k] = base1_list[lidx] @ base1_list[ridx]
        base2_list[k] = base2_list[lidx] @ base2_list[ridx]

    bp_base_list = [base1_list[K - k] @ base2_list[k] for k in range(K + 1)]
    bp_coef_list = [comb(K, k) for k in range(K + 1)]
    poly_list = [bp_base_list[k] * bp_coef_list[k] for k in range(K + 1)]
    poly_list = [eye] + poly_list
    poly = torch.stack(poly_list, dim=-1)  # n x n x enc_dim
    return poly


def compute_chebyshev_polynomial(norm_adj: torch.Tensor, enc_dim: int):
    eye = torch.eye(norm_adj.size(0))
    poly_list = [eye, norm_adj]
    while len(poly_list) < enc_dim:
        poly = 2 * norm_adj @ poly_list[-1] - poly_list[-2]
        poly_list.append(poly)

    poly = torch.stack(poly_list, dim=-1)  # n x n x enc_dim
    return poly


def compute_rrwp_polynomial(norm_adj: torch.Tensor, enc_dim: int):
    eye = torch.eye(norm_adj.size(0))
    poly_list = [eye, norm_adj]
    while len(poly_list) < enc_dim:
        pe = norm_adj @ poly_list[-1]
        poly_list.append(pe)

    poly = torch.stack(poly_list, dim=-1)  # n x n x enc_dim
    return poly


def compute_mixed_bern(norm_adj: torch.Tensor, enc_dim: int):
    K = enc_dim - 2
    eye = torch.eye(norm_adj.size(0))
    adj0 = eye + norm_adj
    adj1 = eye - norm_adj

    basis_2ddict = {
        1: {0: adj0, 1: adj1},
        2: {0: adj0 @ adj0, 1: adj0 @ adj1, 2: adj1 @ adj1}
    }
    #   k   ()//2    ()+1    ()//2   ()*2   a_idx   b_idx   k//2   a_idx // 2  b_idx // 2
    #   4     2        3       1       2      2       2       2       1           1
    #   6     3        4       2       4      4       2       3       2           1
    #   8     4        5       2       4      4       4       4       2           2
    for k in range(4, K + 1, 2):
        a_idx = ((k // 2) + 1) // 2 * 2
        b_idx = k - a_idx
        basis_dict = {
            (k // 2 - 1): basis_2ddict[a_idx][a_idx // 2] @ basis_2ddict[b_idx][b_idx // 2 - 1],
            (k // 2 + 1): basis_2ddict[a_idx][a_idx // 2] @ basis_2ddict[b_idx][b_idx // 2 + 1],
        }
        if k <= (K + 2) // 2 or k == K:
            new_basis = basis_2ddict[a_idx][a_idx // 2] @ basis_2ddict[b_idx][b_idx // 2 + 0]
            basis_dict[(k // 2 + 0)] = new_basis

        basis_2ddict[k] = basis_dict

    poly_list = [eye]
    for k in range(2, K + 1, 2):
        basis_2ddict[k][(k // 2 - 1)] *= ((2 ** -k) * comb(k, k // 2 - 1))
        basis_2ddict[k][(k // 2 + 1)] *= ((2 ** -k) * comb(k, k // 2 + 1))
        poly_list.append(basis_2ddict[k][(k // 2 - 1)])
        poly_list.append(basis_2ddict[k][(k // 2 + 1)])

    basis_2ddict[K][(K // 2)] *= ((2 ** -K) * comb(K, K // 2))
    poly_list.append(basis_2ddict[K][(K // 2)])
    poly = torch.stack(poly_list, dim=-1)  # n x n * k
    return poly


poly_method_dict = {
    "bern": compute_bernstein_polynomial,
    "cheb": compute_chebyshev_polynomial,
    "rrwp": compute_rrwp_polynomial,
    "mixed_bern": compute_mixed_bern,
}


class Polynomials(BaseTransform):
    def __init__(self, poly_method, enc_dim, **kwargs) -> None:
        super().__init__()
        self.enc_dim = enc_dim
        self._poly_method_name = poly_method
        self.poly_method = poly_method_dict[poly_method]

    def forward(self, data: Data) -> Data:
        edge_index = data.edge_index
        num_nodes = data.num_nodes

        # compute row-normalized matrix
        adj_sparse = torch.sparse_coo_tensor(
            edge_index,
            torch.ones((edge_index.size(1),)),
            (num_nodes, num_nodes),
            dtype=torch.float32,
        )
        adj = adj_sparse.to_dense()
        deg = adj.sum(dim=1, keepdim=True)
        deg_inv = 1.0 / deg
        deg_inv[deg_inv == float("inf")] = 0.0
        norm_adj = deg_inv * adj
        data["log(1+deg)"] = torch.log(1 + deg)

        poly = self.poly_method(norm_adj, self.enc_dim)
        data["loop_x"] = torch.diagonal(poly).permute((1, 0))
        data["pair_x"] = torch.flatten(poly, 0, 1)

        if "loop_idx" not in data:
            node_range = torch.arange(num_nodes)
            loop_idx = node_range * num_nodes + node_range
            data["loop_idx"] = loop_idx

        if "pair_index" not in data:
            full_mat = torch.ones((data.num_nodes, data.num_nodes), dtype=torch.short)
            full_index = full_mat.nonzero(as_tuple=False).t()
            data["pair_index"] = full_index
        return data

    def __repr__(self) -> str:
        return f"{self._poly_method_name}_{self.enc_dim}"
