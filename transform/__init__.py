from .e2fwl import E2FwlDataTransform
from .qm9_input_transform import QM9InputTransform

# from .compute_composed_conn_and_dist import ConnectivityAndDistance
from .compute_composed_conn_and_poly import ConnectivityAndPolynomial
from .compute_polynomial import Polynomials
# from .fuly_compute_composed_conn_and_dist import FullConnectivityDistance
from .fuly_compute_composed_conn_and_poly import FullConnectivityPolynomial

from .distances import RD, SPD


transform_dict = {
    "e2fwl": E2FwlDataTransform,
    "qm9_input_transform": QM9InputTransform,
    "poly": Polynomials,
    # "conn_dist": ConnectivityAndDistance,
    "conn_poly": ConnectivityAndPolynomial,
    # "full_conn_dist": FullConnectivityDistance,
    "full_conn_poly": FullConnectivityPolynomial,
    "RD": RD,
    "SPD": SPD,
}
