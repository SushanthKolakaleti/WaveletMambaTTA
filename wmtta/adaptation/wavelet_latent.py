"""Direct wavelet refinement (E1w, E2-E4): the subband coefficients U^s themselves are the variables.

    U^s initialized at DWT(Z^0)^s;  Z~ = IDWT(U^LL, U^LH, U^HL, U^HH)

Subbands outside `refine_subbands` stay fixed at their initial value. Haar is orthonormal, so with
plain gradient descent this equals spatial refinement; Adam is not rotation invariant, so it does not.
"""
import torch.nn as nn

from ..modules.wavelet import SUBBANDS, idwt_haar


class WaveletDirect(nn.Module):
    def __init__(self, bands0, refine_subbands=SUBBANDS):
        super().__init__()
        self.names = list(SUBBANDS)
        self.bands = nn.ParameterList(
            [nn.Parameter(b.clone(), requires_grad=(s in refine_subbands)) for s, b in zip(SUBBANDS, bands0)]
        )

    def forward(self):
        bands = list(self.bands)
        return idwt_haar(bands), bands
