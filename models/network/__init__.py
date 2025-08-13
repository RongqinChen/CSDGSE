from .grit import GRIT_Net
from .ppgn import PPGN
from .ppgn_brec import PPGN_BREC
from .e2fwl_nets import E2FwlNet


network_dict = {
    "grit": GRIT_Net,
    "ppgn": PPGN,
    "ppgn_brec": PPGN_BREC,
    "e2fwl": E2FwlNet,
}
