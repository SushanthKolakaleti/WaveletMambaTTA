"""One Mamba block with the standard mamba-ssm layer layout, in plain PyTorch.

Layers (d_model = 32, d_state = 16, d_conv = 3, expand = 2 -> d_inner = 64, dt_rank = 2):
    in_proj   Linear(d_model, 2 d_inner, bias=False)          4096
    conv1d    depthwise causal Conv1d(d_inner, kernel d_conv)   256
    x_proj    Linear(d_inner, dt_rank + 2 d_state, bias=False)  2176
    dt_proj   Linear(dt_rank, d_inner)                          192
    A_log     [d_inner, d_state]                               1024
    D         [d_inner]                                          64
    out_proj  Linear(d_inner, d_model, bias=False)             2048
    total                                                      9856

Initialization follows mamba-ssm (S4D-real A, inverse-softplus dt bias). If the `mamba_ssm`
package is installed, `build_mamba(..., backend="mamba_ssm")` gives its CUDA block instead.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .selective_scan import selective_scan


class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=3, expand=2, dt_min=1e-3, dt_max=0.1, dt_init_floor=1e-4):
        super().__init__()
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank**-0.5, self.dt_rank**-0.5)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp_min(dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u):
        """u: [b, l, d_model] -> [b, l, d_model]."""
        length = u.shape[1]
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :length].transpose(1, 2))  # causal conv
        dt, B, C = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        y = selective_scan(x, dt, -torch.exp(self.A_log), B, C, self.D)
        return self.out_proj(y * F.silu(z))


def build_mamba(d_model, d_state=16, d_conv=3, expand=2, backend="torch"):
    if backend == "torch":
        return MambaBlock(d_model, d_state, d_conv, expand)
    if backend == "mamba_ssm":
        from mamba_ssm import Mamba

        return Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    raise ValueError(f"unknown Mamba backend {backend}")
