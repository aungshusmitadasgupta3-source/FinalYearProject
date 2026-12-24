from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class Sparsemax(nn.Module):
    """Sparsemax activation for sparse tabular feature selection."""

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        dim = -1
        sorted_input, _ = torch.sort(input_tensor, descending=True, dim=dim)
        input_size = input_tensor.size(dim)
        range_values = torch.arange(1, input_size + 1, device=input_tensor.device, dtype=input_tensor.dtype)

        bound = 1 + range_values * sorted_input
        cumsum_sorted = torch.cumsum(sorted_input, dim=dim)
        is_gt = bound > cumsum_sorted

        k = torch.sum(is_gt, dim=dim, keepdim=True).clamp(min=1)
        tau = (torch.gather(cumsum_sorted, dim, k - 1) - 1) / k
        return torch.clamp(input_tensor - tau, min=0)


class GLUBlock(nn.Module):
    """Gated Linear Unit block with BatchNorm and residual scaling."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features * 2, bias=False)
        self.bn = nn.BatchNorm1d(out_features * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn(self.fc(x))
        val, gate = out.chunk(2, dim=-1)
        return val * torch.sigmoid(gate)


class NIDS_TabNet(nn.Module):
    """Pure-PyTorch TabNet architecture compatible with Flower FedAvg."""

    def __init__(
        self,
        input_dim: int = 122,
        num_classes: int = 5,
        n_d: int = 32,
        n_a: int = 32,
        n_steps: int = 3,
        gamma: float = 1.3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.n_d = n_d
        self.n_a = n_a
        self.n_steps = n_steps
        self.gamma = gamma

        self.initial_bn = nn.BatchNorm1d(input_dim)
        self.shared_glu1 = GLUBlock(input_dim, n_d + n_a)
        self.shared_glu2 = GLUBlock(n_d + n_a, n_d + n_a)

        self.step_glus = nn.ModuleList([GLUBlock(n_d + n_a, n_d + n_a) for _ in range(n_steps)])
        self.attention_layers = nn.ModuleList([nn.Linear(n_a, input_dim, bias=False) for _ in range(n_steps)])
        self.attention_bns = nn.ModuleList([nn.BatchNorm1d(input_dim) for _ in range(n_steps)])

        self.sparsemax = Sparsemax()
        self.final_mapping = nn.Linear(n_d, num_classes, bias=False)

    def forward_with_masks(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_norm = self.initial_bn(x)
        prior_scales = torch.ones_like(x_norm)
        aggregated_decision = torch.zeros(x.size(0), self.n_d, device=x.device)
        total_mask = torch.zeros_like(x_norm)

        # Initial split
        h = self.shared_glu2(self.shared_glu1(x_norm))
        att_input = h[:, self.n_d:]

        for step in range(self.n_steps):
            mask_logits = self.attention_bns[step](self.attention_layers[step](att_input))
            mask = self.sparsemax(mask_logits * prior_scales)
            prior_scales = prior_scales * (self.gamma - mask)

            masked_x = mask * x_norm
            step_h = self.shared_glu2(self.shared_glu1(masked_x))
            step_h = self.step_glus[step](step_h)

            d_out = F.relu(step_h[:, :self.n_d])
            aggregated_decision = aggregated_decision + d_out
            att_input = step_h[:, self.n_d:]
            total_mask = total_mask + mask

        logits = self.final_mapping(aggregated_decision)
        return logits, total_mask / self.n_steps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_masks(x)
        return logits