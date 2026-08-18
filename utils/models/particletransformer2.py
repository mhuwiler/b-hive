import numpy as np
import torch
import torch.nn as nn
import copy
import math
import random
import warnings
from functools import partial
from typing import List
from scipy.special import softmax

from utils.models.base_model import Classifier_base

# _TTMD_EPS = 1e-9


# def helix_from_kinematics(dxy, dxyS, dz, dzS, eta, phi, pt, charge, Bz_GeV=0.3 * 3.8e-3):
#     px = pt * torch.cos(phi)
#     py = pt * torch.sin(phi)
#     pz = pt * torch.sinh(eta)
#     pt_safe = pt.clamp_min(_TTMD_EPS)

#     h = pt / (charge * Bz_GeV+ _TTMD_EPS)
#     sinp0 = -py / pt_safe
#     cosp0 = -px / pt_safe
#     tanlambda = -pz / pt_safe
#     p0 = torch.atan2(sinp0, cosp0)

#     x = -dxy * torch.sin(phi)
#     y = dxy * torch.cos(phi)
#     z = dz

#     return dict(h=h, sinp0=sinp0, cosp0=cosp0, tanlambda=tanlambda, p0=p0, x=x, y=y, z=z)


# def _ttmd_pairwise(t):
#     return t.unsqueeze(2), t.unsqueeze(1)


# def two_track_min_distance(helix, pair_mask, n_iter=4, max_jump=20.0, singular_thresh=10.0):
#     h_H, h_G = _ttmd_pairwise(helix['h'])
#     sinp0_H, sinp0_G = _ttmd_pairwise(helix['sinp0'])
#     cosp0_H, cosp0_G = _ttmd_pairwise(helix['cosp0'])
#     tanl_H, tanl_G = _ttmd_pairwise(helix['tanlambda'])
#     p0_H, p0_G = _ttmd_pairwise(helix['p0'])
#     x_H, x_G = _ttmd_pairwise(helix['x'])
#     y_H, y_G = _ttmd_pairwise(helix['y'])
#     z_H, z_G = _ttmd_pairwise(helix['z'])

#     a = x_H - x_G + h_G * sinp0_G - h_H * sinp0_H
#     b = y_H - y_G - h_G * cosp0_G + h_H * cosp0_H
#     c1 = h_H * tanl_H * tanl_H
#     c2 = -h_G * tanl_G * tanl_G
#     d1 = -h_G * tanl_G * tanl_H
#     d2 = h_H * tanl_G * tanl_H
#     e1 = tanl_H * (z_H - z_G - h_H * p0_H * tanl_H + h_G * p0_G * tanl_G)
#     e2 = tanl_G * (z_H - z_G - h_H * p0_H * tanl_H + h_G * p0_G * tanl_G)

#     pH = p0_H.clone()
#     pG = p0_G.clone()
#     failed = ~pair_mask.clone()

#     for _ in range(n_iter):
#         sinpH, cospH = torch.sin(pH), torch.cos(pH)
#         sinpG, cospG = torch.sin(pG), torch.cos(pG)

#         A11 = h_H * (-sinpH * (a - h_G * sinpG) + cospH * (b + h_G * cospG) + c1)
#         A22 = -h_G * (-sinpG * (a + h_H * sinpH) + cospG * (b - h_H * cospH) + c2)
#         A12 = h_H * (-h_G * cospG * cospH - h_G * sinpH * sinpG + d1)
#         A21 = -h_G * (h_H * cospG * cospH + h_H * sinpH * sinpG + d2)

#         det = A11 * A22 - A12 * A21
#         detI = torch.where(det.abs() > _TTMD_EPS, 1.0 / det, torch.zeros_like(det))

#         z1 = h_H * (cospH * (a - h_G * sinpG) + sinpH * (b + h_G * cospG) + c1 * pH + d1 * pG + e1)
#         z2 = -h_G * (cospG * (a + h_H * sinpH) + sinpG * (b - h_H * cospH) + c2 * pG + d2 * pH + e2)

#         dH = (z1 * A22 - z2 * A12) * detI
#         dG = (z2 * A11 - z1 * A21) * detI

#         step_bad = (A11 < 0) | (A22 < 0) | (detI.abs() > singular_thresh) | \
#                    torch.isnan(dH) | torch.isnan(dG) | torch.isinf(dH) | torch.isinf(dG)
#         failed = failed | step_bad

#         upd = (~failed).to(dH.dtype)
#         pH = pH - dH * upd
#         pG = pG - dG * upd

#     jump_bad = (helix['h'].unsqueeze(2) * (pH - p0_H)).abs() > max_jump
#     jump_bad = jump_bad | ((helix['h'].unsqueeze(1) * (pG - p0_G)).abs() > max_jump)
#     valid = pair_mask & (~failed) & (~jump_bad)

#     dirH = torch.stack([torch.sin(pH) - sinp0_H, -torch.cos(pH) + cosp0_H, tanl_H * (pH - p0_H)], dim=-1)
#     pointH = torch.stack([x_H, y_H, z_H], dim=-1) + h_H.unsqueeze(-1) * dirH
#     pathH = (pH - p0_H) * (h_H * torch.sqrt(1.0 + tanl_H * tanl_H))

#     dirG = torch.stack([torch.sin(pG) - sinp0_G, -torch.cos(pG) + cosp0_G, tanl_G * (pG - p0_G)], dim=-1)
#     pointG = torch.stack([x_G, y_G, z_G], dim=-1) + h_G.unsqueeze(-1) * dirG
#     pathG = (pG - p0_G) * (h_G * torch.sqrt(1.0 + tanl_G * tanl_G))

#     dist = (pointH - pointG).norm(dim=-1)

#     return dict(dist=dist, path_H=pathH, path_G=pathG, valid=valid)


# class VertexDistanceBias(nn.Module):
#     def __init__(self, num_head, Bz_GeV=0.3 * 3.8e-3, n_iter=4):
#         super().__init__()
#         self.Bz_GeV = Bz_GeV
#         self.n_iter = n_iter
#         self.feat_norm = nn.LayerNorm(4)
#         self.proj = nn.Linear(4, num_head)

#     def forward(self, dxy, dxyS, dz, dzS, eta, phi, pt, charge, cov, cpf_valid_mask, seq_len):
#         B, n_cpf = dxy.shape
#         helix = helix_from_kinematics(dxy, dxyS, dz, dzS, eta, phi, pt, charge, self.Bz_GeV)

#         pair_mask = cpf_valid_mask.unsqueeze(2) & cpf_valid_mask.unsqueeze(1)
#         eye = torch.eye(n_cpf, dtype=torch.bool, device=dxy.device).unsqueeze(0)
#         pair_mask = pair_mask & (~eye)

#         out = two_track_min_distance(helix, pair_mask, n_iter=self.n_iter)

#         sigma_dxy = (dxy / dxyS.clamp_min(_TTMD_EPS)).abs()
#         sigma_dz = (dz / dzS.clamp_min(_TTMD_EPS)).abs()
#         sigma_lam = cov[..., 3].clamp_min(0).sqrt()
#         sigma_phi = cov[..., 5].clamp_min(0).sqrt()

#         sdxy_H, sdxy_G = _ttmd_pairwise(sigma_dxy)
#         sdz_H, sdz_G = _ttmd_pairwise(sigma_dz)
#         slam_H, slam_G = _ttmd_pairwise(sigma_lam)
#         sphi_H, sphi_G = _ttmd_pairwise(sigma_phi)

#         var_total = (
#             sdxy_H ** 2 + sdxy_G ** 2 +
#             sdz_H ** 2 + sdz_G ** 2 +
#             (slam_H * out['path_H']) ** 2 + (sphi_H * out['path_H']) ** 2 +
#             (slam_G * out['path_G']) ** 2 + (sphi_G * out['path_G']) ** 2
#         ).clamp_min(_TTMD_EPS)
#         chi2_sig = (out['dist'] ** 2) / var_total

#         feats = torch.stack([
#             torch.log1p(out['dist'].clamp_min(0)),
#             torch.log1p(chi2_sig.clamp_min(0)),
#             out['path_H'],
#             out['path_G'],
#         ], dim=-1)
#         feats = feats * out['valid'].unsqueeze(-1).to(feats.dtype)
#         feats = self.feat_norm(feats)
#         feats = feats * out['valid'].unsqueeze(-1).to(feats.dtype)

#         bias = self.proj(feats)
#         bias = bias.permute(0, 3, 1, 2)

#         full = bias.new_zeros(B, bias.size(1), seq_len, seq_len)
#         full[:, :, :n_cpf, :n_cpf] = bias
#         return full


def normsq4_v2(p):
    r''' Minkowski square norm
         `\|p\|^2 = p[0]^2-p[1]^2-p[2]^2-p[3]^2`
    ''' 
    psq = torch.pow(p, 2)
    return 2 * psq[:, -1] - psq.sum(dim=1)

class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight
        
class LayerScale(nn.Module):
    def __init__(
            self,
            dim: int,
            init_values: float = 1e-5,
            inplace: bool = False,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


def drop_path(x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.

    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """

    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self):
        return f'drop_prob={round(self.drop_prob,3):0.3f}'

class SwiGLU(nn.Module):
    def __init__(self):
        super(SwiGLU, self).__init__()
        self.act = nn.SiLU()

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=-1)
        return x1 * self.act(x2)

class FFNBlock(nn.Module):
    def __init__(self, dim, mult, swiglu = True, dropout=0.1):
        super(FFNBlock, self).__init__()
        self.hid_dim = dim * 4 * 2 if swiglu else dim * 4
        self.dense_1 = nn.Linear(dim, self.hid_dim)
        
        self.activation = SwiGLU() if swiglu else nn.SiLU()
        self.dense_2 = nn.Linear(dim * 4, dim)
        self.dropout = nn.Dropout(dropout)
        self.attn_norm = RMSNorm(dim*4)

    def forward(self, x):
        x_proj = self.dense_1(x)

        x = self.attn_norm(self.activation(x_proj))

        x = self.dense_2(x)
        x = self.dropout(x)

        return x
    
def node_distance(x):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    return pairwise_distance


def delta_phi(a, b):
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def delta_r2(eta1, phi1, eta2, phi2):
    return (eta1 - eta2) ** 2 + delta_phi(phi1, phi2) ** 2


def to_pt2(x, eps=1e-8):
    pt2 = x[:, :2].square().sum(dim=1, keepdim=True)
    if eps is not None:
        pt2 = pt2.clamp(min=eps)
    return pt2


def to_m2(x, eps=1e-8):
    m2 = x[:, 3:4].square() - x[:, :3].square().sum(dim=1, keepdim=True)
    if eps is not None:
        m2 = m2.clamp(min=eps)
    return m2


def atan2(y, x):
    sx = torch.sign(x)
    sy = torch.sign(y)
    pi_part = (sy + sx * (sy**2 - 1)) * (sx - 1) * (-math.pi / 2)
    atan_part = torch.arctan(y / (x + (1 - sx**2))) * sx**2
    return atan_part + pi_part


def to_ptrapphim(x, return_mass=True, eps=1e-8, for_onnx=False):
    # x: (N, 4, ...), dim1 : (px, py, pz, E)
    px, py, pz, energy = x[:, :4, :].split((1, 1, 1, 1), dim=1)
    pt = torch.sqrt(to_pt2(x, eps=eps))
    rapidity = 0.5 * torch.log((1 + (2 * pz) / (energy - pz).clamp(min=1e-20)).clamp(min=1e-21))
    phi = (atan2 if for_onnx else torch.atan2)(py, px)

    if not return_mass:
        return torch.cat((pt, rapidity, phi), dim=1)
    else:
        m = torch.sqrt(to_m2(x, eps=eps))
        return torch.cat((pt, rapidity, phi, m), dim=1)


def boost(x, boostp4, eps=1e-8):
    # boost x to the rest frame of boostp4
    # x: (N, 4, ...), dim1 : (px, py, pz, E)
    p3 = -boostp4[:, :3] / boostp4[:, 3:].clamp(min=eps)
    b2 = p3.square().sum(dim=1, keepdim=True)
    gamma = (1 - b2).clamp(min=eps) ** (-0.5)
    gamma2 = (gamma - 1) / b2
    gamma2.masked_fill_(b2 == 0, 0)
    bp = (x[:, :3] * p3).sum(dim=1, keepdim=True)
    v = x[:, :3] + gamma2 * bp * p3 + x[:, 3:] * gamma * p3
    return v


def p3_norm(p, eps=1e-8):
    return p[:, :3] / p[:, :3].norm(dim=1, keepdim=True).clamp(min=eps)

def pairwise_lv_fts(xi, xj, num_outputs=4, eps=1e-8, for_onnx=False, is_charged=None, indices=None):
    xi_kin, xi_cov = xi[:, :4, :], xi[:, 4:, :]
    xj_kin, xj_cov = xj[:, :4, :], xj[:, 4:, :]


    pti, rapi, phii = to_ptrapphim(xi_kin, False, eps=None, for_onnx=for_onnx).split((1, 1, 1), dim=1)
    ptj, rapj, phij = to_ptrapphim(xj_kin, False, eps=None, for_onnx=for_onnx).split((1, 1, 1), dim=1)

    ai = torch.ne(pti, 0.0).to(xi.dtype)
    aj = torch.ne(ptj, 0.0).to(xi.dtype)
    mask = ai * aj

    if is_charged is not None and indices is not None:
        i, j = indices
        ci = is_charged[:, i]
        cj = is_charged[:, j]
        charged_pair_mask = (ci * cj).unsqueeze(1).to(xi.dtype)
        mask = mask * charged_pair_mask
       


    delta = delta_r2(rapi, phii, rapj, phij).sqrt()
    lndelta = torch.log(delta.clamp(min=eps) + 1)
    if num_outputs == 1:
        return lndelta

    if num_outputs > 1:
        ptmin = ((pti <= ptj) * pti + (pti > ptj) * ptj) if for_onnx else torch.minimum(pti, ptj)
        lnkt = torch.log((ptmin * delta).clamp(min=eps) + 1)
        lnz = torch.log((ptmin / (pti + ptj).clamp(min=eps)).clamp(min=eps) + 1)
        outputs = [lnkt, lnz, lndelta]

    if num_outputs > 3:
        xij = xi + xj
        lnm2 = torch.log(to_m2(xij, eps=eps) + 1)
        outputs.append(lnm2)

    if num_outputs > 6:
        ei, ej = xi[:, 3:4], xj[:, 3:4]
        emin = ((ei <= ej) * ei + (ei > ej) * ej) if for_onnx else torch.minimum(ei, ej)
        lnet = torch.log((emin * delta).clamp(min=eps))
        lnze = torch.log((emin / (ei + ej).clamp(min=eps)).clamp(min=eps))
        outputs += [lnet, lnze]

    if num_outputs > 8:
        costheta = (p3_norm(xi, eps=eps) * p3_norm(xj, eps=eps)).sum(dim=1, keepdim=True)
        sintheta = (1 - costheta**2).clamp(min=0, max=1).sqrt()
        outputs += [costheta, sintheta]

    outputs += [xi_cov, xj_cov]
    
    o = torch.cat(outputs, dim=1) * mask
    assert o.shape[1] == 16, f"Expected 16 channels, but got {o.shape[1]}"
    return o


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    # From https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/layers/weight_init.py
    """Fills the input Tensor with values drawn from a truncated
    normal distribution. The values are effectively drawn from the
    normal distribution :math:`\mathcal{N}(\text{mean}, \text{std}^2)`
    with values outside :math:`[a, b]` redrawn until they are within
    the bounds. The method used for generating the random values works
    best when :math:`a \leq \text{mean} \leq b`.
    Args:
        tensor: an n-dimensional `torch.Tensor`
        mean: the mean of the normal distribution
        std: the standard deviation of the normal distribution
        a: the minimum cutoff value
        b: the maximum cutoff value
    Examples:
        >>> w = torch.empty(3, 5)
        >>> nn.init.trunc_normal_(w)
    """

    def norm_cdf(x):
        
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn(
            "mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
            "The distribution of values may be incorrect.",
            stacklevel=2,
        )

    with torch.no_grad():


        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        tensor.uniform_(2 * l - 1, 2 * u - 1)


        tensor.erfinv_()


        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)

        tensor.clamp_(min=a, max=b)
        return tensor


def tril_indicesNEW(rows, cols, offset=0):
    return torch.ones(rows, cols).tril(offset).nonzero().t()


class PairEmbed(nn.Module):
    def __init__(
        self, input_dim, dims, normalize_input=True, activation="SiLU", eps=1e-8, for_onnx=False
    ):
        super().__init__()

        self.for_onnx = for_onnx
        self.pairwise_lv_fts = partial(pairwise_lv_fts, num_outputs=4, eps=eps, for_onnx=for_onnx)

        module_list = []
        for dim in dims:
            module_list.extend(
                [
                    nn.BatchNorm1d(input_dim),
                    nn.SiLU(),
                    nn.Conv1d(input_dim, dim, 1),
                ]
            )
            input_dim = dim
        self.embed = nn.Sequential(*module_list)

        self.out_dim = dims[-1]

    def forward(self, x, is_charged=None):
        batch_size, _, seq_len = x.size()
        if not self.for_onnx:
            i, j = torch.tril_indices(seq_len, seq_len, offset=-1, device=x.device)
            x = x.unsqueeze(-1).repeat(1, 1, 1, seq_len)
            xi = x[:, :, i, j]  # (batch, dim, seq_len*(seq_len+1)/2)
            xj = x[:, :, j, i]
            x = self.pairwise_lv_fts(xi, xj, is_charged=is_charged, indices=(i, j))
        else:
            i, j = tril_indicesNEW(seq_len, seq_len, offset=-1)  # old
            x = x.unsqueeze(-1).repeat(1, 1, 1, seq_len)
            xi = x[:, :, i, j]  # (batch, dim, seq_len*(seq_len+1)/2)
            xj = x[:, :, j, i]
            x = self.pairwise_lv_fts(xi, xj)
        elements = self.embed(x)  # (batch, embed_dim, num_elements)

        if not self.for_onnx:
            y = torch.zeros(
                batch_size, self.out_dim, seq_len, seq_len, dtype=elements.dtype, device=x.device
            )
            y[:, :, i, j] = elements
            y[:, :, j, i] = elements
        else:
            y = torch.zeros(
                batch_size, self.out_dim, seq_len, seq_len, dtype=elements.dtype, device=x.device
            )
            y[:, :, i, j] = elements
            y[:, :, j, i] = elements
        return y


def tile(a, dim, n_tile):
    init_dim = a.size(dim)
    repeat_idx = [1] * a.dim()
    repeat_idx[dim] = n_tile
    a = a.repeat(*(repeat_idx))
    order_index = torch.cuda.LongTensor(
        np.concatenate([init_dim * np.arange(n_tile) + i for i in range(init_dim)])
    )
    return torch.index_select(a, dim, order_index)

class InputConv(nn.Module):

    def __init__(self, in_chn, out_chn, dropout_rate = 0.1, **kwargs):
        super(InputConv, self).__init__(**kwargs)
        
        self.lin = torch.nn.Linear(in_chn, out_chn)
        self.bn1 = RMSNorm(in_chn)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, sc, skip = True):
        
        x2 = self.dropout(self.act(self.lin(self.bn1(x))))
        if skip:
            x = sc + x2
        else:
            x = x2
        return x

class InputProcess(nn.Module):
    def __init__(self, cpf_dim, vtx_dim, embed_dim, **kwargs):
        super(InputProcess, self).__init__(**kwargs)

        self.cpf_conv1 = InputConv(cpf_dim, embed_dim)
        self.cpf_conv3 = InputConv(embed_dim * 1, embed_dim)

        self.vtx_conv1 = InputConv(vtx_dim, embed_dim)
        self.vtx_conv3 = InputConv(embed_dim * 1, embed_dim)

    def forward(self, cpf, vtx):
    
        cpf = self.cpf_conv1(cpf, cpf, skip=False)
        cpf = self.cpf_conv3(cpf, cpf, skip=True)

        vtx = self.vtx_conv1(vtx, vtx, skip=False)
        vtx = self.vtx_conv3(vtx, vtx, skip=True)

        out = torch.cat((cpf, vtx), dim=1)

        return out


class InputProcess_JC(nn.Module):
    def __init__(self, cpf_dim, embed_dim, **kwargs):
        super().__init__(**kwargs)

        self.cpf_conv1 = InputConv(cpf_dim, embed_dim)
        self.cpf_conv3 = InputConv(embed_dim * 1, embed_dim)

    def forward(self, cpf):
    
        cpf = self.cpf_conv1(cpf, cpf, skip=False)
        cpf = self.cpf_conv3(cpf, cpf, skip=True)

        return cpf


class AttentionPooling(nn.Module):
    def __init__(self, **kwargs):
        super(AttentionPooling, self).__init__(**kwargs)

        self.ConvLayer = torch.nn.Conv1d(128, 1, kernel_size=1)
        self.Softmax = nn.Softmax(dim=-1)
        self.bn = torch.nn.BatchNorm1d(128, eps=0.001, momentum=0.1)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        a = self.ConvLayer(torch.transpose(x, 1, 2))
        a = self.Softmax(a)

        y = torch.matmul(a, x)
        y = torch.squeeze(y, dim=1)
        y = self.dropout(self.bn(self.act(y)))

        return y


class HF_TransformerEncoderLayer(nn.Module):
    r"""TransformerEncoderLayer is made up of self-attn and feedforward network.
    This standard encoder layer is based on the paper "Attention Is All You Need".
    Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez,
    Lukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. In Advances in
    Neural Information Processing Systems, pages 6000-6010. Users may modify or implement
    in a different way during application.
    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dropout: the dropout value (default=0.1).
        activation: the activation function of intermediate layer, relu or SiLU (default=relu).
    Examples::
       >>> encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8)
        >>> src = torch.rand(10, 32, 512)
        >>> out = encoder_layer(src)
    """

    def __init__(self, d_model, nhead, dropout=0.1, activation="relu", swiglu=True):
        super(HF_TransformerEncoderLayer, self).__init__()
        # MultiheadAttention
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # Implementation of Feedforward model
        self.attn_norm = RMSNorm(d_model)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = FFNBlock(d_model,4,swiglu = swiglu, dropout=dropout)

        self.activation = nn.SiLU()  # _get_activation_fn(activation)

    def __setstate__(self, state):
        if "activation" not in state:
            state["activation"] = nn.SiLU()
        super(HF_TransformerEncoderLayer, self).__setstate__(state)

    def forward(self, src, mask, padding_mask):
        r"""Pass the input through the encoder layer.
        Args:
            src: the sequence to the encoder layer (required).
            src_mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
        Shape:
            see the docs in Transformer class.
        """
        residual = src 
        src = self.attn_norm(src) 
        
        src = self.self_attn(
            src,
            src,
            src,
            attn_mask=mask,
            
        )[0]
        src = residual + src
        residual = src

        src = self.ffn_norm(src) 
        src = self.ffn(src)
        src = residual + src
        
        return src

class HF_TransformerEncoder(nn.Module):
    r"""TransformerEncoder is a stack of N encoder layers
    Args:
        encoder_layer: an instance of the TransformerEncoderLayer() class (required).
        num_layers: the number of sub-encoder-layers in the encoder (required).
        norm: the layer normalization component (optional).
    Examples::
        >>> encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8)
        >>> transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)
        >>> src = torch.rand(10, 32, 512)
        >>> out = transformer_encoder(src)
    """
    __constants__ = ["norm"]

    def __init__(self, encoder_layer, num_layers):
        super(HF_TransformerEncoder, self).__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(self, src, mask, padding_mask):
        r"""Pass the input through the encoder layers in turn.
        Args:
            src: the sequence to the encoder (required).
            mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
        Shape:
            see the docs in Transformer class.
        """
        output = src
        mask = mask
        padding_mask = padding_mask

        for mod in self.layers:
            output = mod(output, mask, padding_mask)

        return output


class CLS_TransformerEncoderLayer(nn.Module):
    r"""TransformerEncoderLayer is made up of self-attn and feedforward network.
    This standard encoder layer is based on the paper "Attention Is All You Need".
    Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez,
    Lukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. In Advances in
    Neural Information Processing Systems, pages 6000-6010. Users may modify or implement
    in a different way during application.
    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dropout: the dropout value (default=0.1).
        activation: the activation function of intermediate layer, relu or SiLU (default=relu).
    Examples::
        >>> encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8)
        >>> src = torch.rand(10, 32, 512)
        >>> out = encoder_layer(src)
    """

    def __init__(self, d_model, nhead, dropout=0.1, activation="relu", swiglu=True):
        super(CLS_TransformerEncoderLayer, self).__init__()

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        # Implementation of Feedforward model
        self.attn_norm = RMSNorm(d_model)
        self.ffn_norm = RMSNorm(d_model)
        self.cls_norm = RMSNorm(d_model)
        self.ffn = FFNBlock(d_model,4,swiglu = swiglu, dropout=dropout)

        self.activation = nn.SiLU()  # _get_activation_fn(activation)

    def __setstate__(self, state):
        if "activation" not in state:
            state["activation"] = nn.SiLU()
        super(CLS_TransformerEncoderLayer, self).__setstate__(state)

    def forward(self, cls_token, x, padding_mask):
        r"""Pass the input through the encoder layer.
        Args:
            src: the sequence to the encoder layer (required).
            src_mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
        Shape:
            see the docs in Transformer class.
        """
        residual = cls_token
        
        src = torch.cat((cls_token, x), dim=1)
        padding_mask = torch.cat((torch.zeros_like(padding_mask[:, :1]), padding_mask), dim=1)

        enc = self.cls_norm(cls_token)
        src = self.attn_norm(src)
        src = self.self_attn(enc, src, src, key_padding_mask=padding_mask)[0]
        src = residual + src
        residual = src

        src = self.ffn_norm(src) #Starting the Norm->FFN->LS->Dr series
        src = self.ffn(src)
        src = residual + src
        
        return src



class CLS_TransformerEncoder(nn.Module):
    r"""TransformerEncoder is a stack of N encoder layers
    Args:
        encoder_layer: an instance of the TransformerEncoderLayer() class (required).
        num_layers: the number of sub-encoder-layers in the encoder (required).
        norm: the layer normalization component (optional).
    Examples::
        >>> encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8)
        >>> transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)
        >>> src = torch.rand(10, 32, 512)
        >>> out = transformer_encoder(src)
    """
    __constants__ = ["norm"]

    def __init__(self, encoder_layer, num_layers):
        super(CLS_TransformerEncoder, self).__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    def forward(self, cls_token, src):
        r"""Pass the input through the encoder layers in turn.
        Args:
            src: the sequence to the encoder (required).
            mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
        Shape:
            see the docs in Transformer class.
        """
        output = cls_token
        mask = src

        for mod in self.layers:
            output = mod(output, mask)

        return output


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

def _get_activation_fn(activation):
    if activation == "relu":
        return nn.ReLU()
    elif activation == "SiLU":
        return nn.ReLU()

    raise RuntimeError("activation should be relu/SiLU, not {}".format(activation))


def build_E_p(tensor, is_cpf=False):  # pt, eta, phi, e (, coords)
    out = torch.zeros(tensor.shape[0], tensor.shape[1], 4, device=tensor.device, dtype=tensor.dtype)
    out[:, :, 0] = tensor[:, :, 0] * torch.cos(tensor[:, :, 2])  # Get px
    out[:, :, 1] = tensor[:, :, 0] * torch.sin(tensor[:, :, 2])  # Get py
    out[:, :, 2] = tensor[:, :, 0] * (0.5 * (torch.exp(tensor[:, :, 1]) - torch.exp(-tensor[:, :, 1])))  # torch.sinh(tensor[:,:,1]) #Get pz
    out[:, :, 3] = tensor[:, :, 3]  # Get E
    if is_cpf == True:
        out[:, :, 4:] = tensor[:, :, 4:]

    return out


def get_mass(x, eps=1e-8):
    m2 = x[:, :, 3:4].square() - x[:, :, :3].square().sum(dim=2, keepdim=True)
    if eps is not None:
        m2 = m2.clamp(min=eps)
    return torch.sqrt(m2)


class ParticleTransformer2(Classifier_base):
    
    
    classes = {
        "signal": ["ProbeTracks_isSig"],
    }

    integer_features = {
            "global_features": ["nSV", "BeamSpot_z", "BeamSpot_sigmaZ", "nProbeTracks", "BsToPhiPhiTo4K_Bs_pt", "BsToPhiPhiTo4K_Bs_eta"],
            "cpf_candidates": ["ProbeTracks_dxy", "ProbeTracks_dxyS", "ProbeTracks_dz", "ProbeTracks_dzS", "ProbeTracks_charge", "ProbeTracks_covQopQop", "ProbeTracks_covQopLam", "ProbeTracks_covQopPhi", "ProbeTracks_covLamLam", "ProbeTracks_covLamPhi", "ProbeTracks_covPhiPhi", "ProbeTracks_pt", "ProbeTracks_eta", "ProbeTracks_phi", "ProbeTracks_mass"],
            "vtx_features": ["SV_charge"],
    }

            

    def __init__(
        self,
        config,
        num_classes=2,
        num_enc=3,
        num_head=8,
        embed_dim=128,
        for_inference=False,
        build_4v=True,
        swiglu=True,
        per_track_classification=True,
        **kwargs
    ):        
        super().__init__(config, **kwargs)

        self.for_inference = for_inference
        self.build_4v = build_4v
        self.num_enc_layers = num_enc
        self.num_head = num_head
        self.dtype = torch.float16
        self.per_track_classification = per_track_classification

        _, cpf_dim, _, vtx_dim, _ = self.all_model_features_length()
        
        
        self.cpf_has_cov = cpf_dim >= 10
        cpf_sub = 10 if self.cpf_has_cov else 4
        
        c_dim = cpf_dim - cpf_sub
        v_dim = vtx_dim - 4

        self.InputProcess = InputProcess(c_dim, v_dim, embed_dim)
        self.Linear = nn.Linear(embed_dim, num_classes)
        if self.per_track_classification:
            self.TrackLinear = nn.Linear(embed_dim, num_classes)
            self.track_norm = RMSNorm(embed_dim)

        self.pair_embed = PairEmbed(16, [3*num_head,]*2 + [num_head], for_onnx=for_inference)
        # self.vtx_dist_bias = VertexDistanceBias(num_head=num_head)
        # self.use_vtx_bias = True
        # self.vtx_scale = nn.Parameter(torch.tensor(0.1))
        self.cls_norm = RMSNorm(embed_dim)

        EncoderLayer = HF_TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_head, dropout=0.1, swiglu=swiglu,
        )
        self.Encoder = HF_TransformerEncoder(EncoderLayer, num_layers=num_enc)

        self.CLS_EncoderLayer1 = CLS_TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_head, dropout=0.1, swiglu=swiglu,
        )
        if self.num_enc_layers > 3:
            self.CLS_EncoderLayer2 = CLS_TransformerEncoderLayer(
                d_model=embed_dim, nhead=num_head, dropout=0.1, swiglu=swiglu,
            )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim), requires_grad=True)
        trunc_normal_(self.cls_token, std=0.02)
    
    def forward(self, inpt):

        global_features, cpf_features, vtx_features = inpt[0], inpt[1], inpt[3]

        batch_size, n_cpf = cpf_features.shape[:2]
        n_vtx = vtx_features.shape[1] if vtx_features is not None else 0

        if self.cpf_has_cov:
            cpf = cpf_features[:, :, :-10]
            cpf_cov = cpf_features[:, :, -10:-4]
        else:
            cpf = cpf_features[:, :, :-4]
            cpf_cov = torch.zeros(batch_size, n_cpf, 6, device=cpf_features.device, dtype=cpf_features.dtype)

        # n_cpf_cols = cpf_features.shape[-1]
        # if self.use_vtx_bias and n_cpf_cols >= 15 and n_cpf > 0:
        #     dxy = cpf_features[:, :, 0]
        #     dxyS = cpf_features[:, :, 1]
        #     dz = cpf_features[:, :, 2]
        #     dzS = cpf_features[:, :, 3]
        #     charge = cpf_features[:, :, 4]
        #     cov_for_bias = cpf_features[:, :, 5:11]
        #     pt = cpf_features[:, :, 11]
        #     eta = cpf_features[:, :, 12]
        #     phi = cpf_features[:, :, 13]
        #     cpf_valid_mask = (pt != 0.0) & (charge != 0.0) 
        #     vtx_bias = self.vtx_dist_bias(dxy, dxyS, dz, dzS, eta, phi, pt, charge, cov_for_bias,
        #                                    cpf_valid_mask, seq_len=n_cpf + n_vtx)
        # else:
        #     vtx_bias = None

        vtx = vtx_features[:, :, :-4] if vtx_features is not None else None

        vtx_cov = torch.zeros(batch_size, n_vtx, 6, device=cpf_features.device, dtype=cpf_features.dtype)

        cpf_4v = cpf_features[:, :, -4:]
        vtx_4v = vtx_features[:, :, -4:] if vtx_features is not None else torch.zeros(batch_size, 0, 4, device=cpf_features.device, dtype=cpf_features.dtype)
    
        valid_masks = []
        if n_cpf > 0:
            valid_masks.append(cpf_4v[:, :, :1])
        if n_vtx > 0:
            valid_masks.append(vtx_4v[:, :, :1])

        padding_mask = torch.cat(valid_masks, dim=1)
        padding_mask = torch.eq(padding_mask[:, :, 0], 0.0)
        pad = (padding_mask.unsqueeze(1) + padding_mask.unsqueeze(2)).to(cpf.dtype) * torch.finfo(self.dtype).min

        if self.build_4v:
            cpf_4v = build_E_p(cpf_4v)
            if n_vtx > 0:
                vtx_4v = build_E_p(vtx_4v)

        enc = self.InputProcess(cpf, vtx)

        lorentz_vectors = torch.cat([vec for vec in (cpf_4v, vtx_4v) if vec.shape[1] > 0], dim=1)
        cov_vectors = torch.cat([vec for vec in (cpf_cov, vtx_cov) if vec.shape[1] > 0], dim=1)
        combined_vectors = torch.cat((lorentz_vectors, cov_vectors), dim=-1)

        v = combined_vectors.transpose(1, 2)
        attn_mask = self.pair_embed(v)
        attn_mask = attn_mask + pad.unsqueeze(dim=1)
        # if vtx_bias is not None:
        #     attn_mask = attn_mask + self.vtx_scale * vtx_bias

        enc = self.Encoder(enc, attn_mask.reshape(-1, v.size(-1), v.size(-1)), padding_mask)

        if self.per_track_classification:
            
            track_enc = enc[:, :n_cpf, :]
            output = self.TrackLinear(self.track_norm(track_enc))
            if self.for_inference:
                output = torch.softmax(output, dim=-1)
            return output

        cls_tokens = self.cls_token.expand(enc.size(0), 1, -1)
        cls_tokens = self.CLS_EncoderLayer1(cls_tokens, enc, padding_mask)
        if self.num_enc_layers > 3:
            cls_tokens = self.CLS_EncoderLayer2(cls_tokens, enc, padding_mask)
        
        x = torch.squeeze(cls_tokens, dim=1)
        
        output = self.Linear(self.cls_norm(x))
        if self.for_inference:
            output = torch.softmax(output, dim=1)

        return output

    def step(self, inpt, truth, loss_fn, attack=None, device="cpu", mixed_precision=True):
        with torch.autocast(device, enabled=mixed_precision):
            pred = self.forward(inpt)
            if self.per_track_classification:
                # pred: (batch, n_cpf, num_classes), truth: (batch, n_cpf) with
                # -1 marking padding tracks (excluded here), 0/1 for real tracks.
                pred_flat = pred.reshape(-1, pred.size(-1))
                truth_flat = truth.reshape(-1).long()
                valid = truth_flat >= 0
                loss = loss_fn(pred_flat[valid].float(), truth_flat[valid]).mean()
            else:
                loss = loss_fn(pred.float(), truth).mean()
        return pred, loss

    def calculate_roc_list(self, predictions, truth):
        from sklearn.metrics import roc_curve

        predictions = np.asarray(predictions)
        truth = np.asarray(truth)

        if np.abs(np.mean(np.sum(predictions, axis=-1)) - 1) > 1e-3:
            predictions = softmax(predictions, axis=-1)

      
        n_classes = predictions.shape[-1]
        flat_pred = predictions.reshape(-1, n_classes)
        flat_truth = truth.reshape(-1)

        valid = np.isin(flat_truth, [0, 1])

        signal_pred = flat_pred[:, 1]
        bg_pred = flat_pred[:, 0]

        with np.errstate(divide='ignore', invalid='ignore'):
            signal_vs_bg = np.where((signal_pred + bg_pred) > 0, signal_pred / (signal_pred + bg_pred), -1)

        is_signal = (flat_truth == 1) & valid
        no_veto = valid

        labels = ["signal_vs_bg"]
        discs = [signal_vs_bg]
        vetos = [no_veto]
        truths = [is_signal]

        return discs, truths, vetos, labels, ["signal-identification"], ["mis-id."]


class ParticleTransformer2_JetClass(Classifier_base):
    
    classes = {
        "QCD": ["label_QCD"],
        "Hbb": ["label_Hbb"],
        "Hcc": ["label_Hcc"],
        "Hgg": ["label_Hgg"],
        "H4q": ["label_H4q"],
        "Hqql": ["label_Hqql"],
        "Zqq": ["label_Zqq"],
        "Wqq": ["label_Wqq"],
        "Tbqq": ["label_Tbqq"],
        "Tbl": ["label_Tbl"]
    }   

    def __init__(
        self,
        config,
        num_classes=10,
        num_enc=8,
        num_head=8,
        embed_dim=128,
        for_inference=False,
        build_4v=False,
        swiglu=True,
        **kwargs
    ):        
        super().__init__(config, **kwargs)

        self.for_inference = for_inference
        self.build_4v = build_4v
        self.num_enc_layers = num_enc
        self.num_head = num_head
        self.dtype = torch.float16

        _, cpf_dim, _, _, _ = self.all_model_features_length()
        
        cpf_dim = cpf_dim - 4
        #npf_dim = npf_dim - 4
        #vtx_dim = vtx_dim - 4

        self.InputProcess = InputProcess_JC(cpf_dim, embed_dim)
        self.Linear = nn.Linear(embed_dim, num_classes)

        self.pair_embed = PairEmbed(4, [3*num_head,]*2 + [num_head], for_onnx=for_inference)
        self.cls_norm = RMSNorm(embed_dim)

        EncoderLayer = HF_TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_head, dropout=0.1, swiglu=swiglu,
        )
        self.Encoder = HF_TransformerEncoder(EncoderLayer, num_layers=num_enc)

        self.CLS_EncoderLayer1 = CLS_TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_head, dropout=0.1, swiglu=swiglu,
        )
        if self.num_enc_layers > 3:
            self.CLS_EncoderLayer2 = CLS_TransformerEncoderLayer(
                d_model=embed_dim, nhead=num_head, dropout=0.1, swiglu=swiglu,
            )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim), requires_grad=True)
        trunc_normal_(self.cls_token, std=0.02)
    
    def forward(self, inpt):

        global_features, cpf_features = inpt[0], inpt[1]
        cpf = cpf_features[:, :, :-4]
        cpf_4v = cpf_features[:, :, -4:]

        padding_mask = cpf_4v[:, :, :1]
        padding_mask = torch.eq(padding_mask[:, :, 0], 0.0)
        pad = (padding_mask.unsqueeze(1) + padding_mask.unsqueeze(2)).to(cpf.dtype) * torch.finfo(self.dtype).min

        if self.build_4v:
            cpf_4v = build_E_p(cpf_4v)

        enc = self.InputProcess(cpf)

        lorentz_vectors = cpf_4v
        v = lorentz_vectors.transpose(1, 2)
        attn_mask = self.pair_embed(v)
        attn_mask = attn_mask + pad.unsqueeze(dim=1)

        enc = self.Encoder(enc, attn_mask.reshape(-1, v.size(-1), v.size(-1)), padding_mask)

        cls_tokens = self.cls_token.expand(enc.size(0), 1, -1)
        cls_tokens = self.CLS_EncoderLayer1(cls_tokens, enc, padding_mask)
        if self.num_enc_layers > 3:
            cls_tokens = self.CLS_EncoderLayer2(cls_tokens, enc, padding_mask)
        
        x = torch.squeeze(cls_tokens, dim=1)
        
        output = self.Linear(self.cls_norm(x))
        if self.for_inference:
            output = torch.softmax(output, dim=1)

        return output