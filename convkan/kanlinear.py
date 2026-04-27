# The implementation of the KANLinear layer is taken from https://github.com/Blealtan/efficient-kan
# with modification that enables grouped convolution provided by https://github.com/minh-nguyenhoang

import torch
import math


class KANLinear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        grid_size=5,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        enable_standalone_scale_spline=True,
        base_activation=torch.nn.SiLU,
        grid_eps=0.02,
        grid_range=(-1, 1),
        groups: int = 1,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        self.groups = groups

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (
                torch.arange(-spline_order, grid_size + spline_order + 1) * h
                + grid_range[0]
            )
            .expand(groups, in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)

        self.base_weight = torch.nn.Parameter(
            torch.empty(groups, out_features, in_features)
        )
        self.spline_weight = torch.nn.Parameter(
            torch.empty(groups, out_features, in_features, grid_size + spline_order)
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = torch.nn.Parameter(
                torch.empty(groups, out_features, in_features)
            )

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps

        self.reset_parameters()

    def reset_parameters(self):
        pass

    def b_splines(self, x: torch.Tensor):
        """
        Compute the B-spline bases for the given input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (groups, batch_size, in_features).

        Returns:
            torch.Tensor: B-spline bases tensor of shape (groups, batch_size, in_features, grid_size + spline_order).
        """
        pass

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        """
        Compute the coefficients of the curve that interpolates the given points.

        Args:
            x (torch.Tensor): Input tensor of shape (groups, batch_size, in_features).
            y (torch.Tensor): Output tensor of shape (groups, batch_size, in_features, out_features).

        Returns:
            torch.Tensor: Coefficients tensor of shape (groups, out_features, in_features, grid_size + spline_order).
        """
        pass

    @property
    def scaled_spline_weight(self):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin=0.01):
        pass

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        """
        Compute the regularization loss.

        This is a dumb simulation of the original L1 regularization as stated in the
        paper, since the original one requires computing absolutes and entropy from the
        expanded (batch, in_features, out_features) intermediate tensor, which is hidden
        behind the F.linear function if we want an memory efficient implementation.

        The L1 regularization is now computed as mean absolute value of the spline
        weights. The authors implementation also includes this term in addition to the
        sample-based regularization.
        """
        pass
