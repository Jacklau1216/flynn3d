import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Any, Dict, Optional, Tuple, Sequence
import math
import torchvision.models as models


class MobileNetAgent(nn.Module):
    """
    3D Agent that uses MobileNetV3-Large to process visual observations and a GRU for memory.
    Input: Stereo camera images (stacked horizontally) + 3D Wind Direction + Collision.
    Output: 3D Action [v_forward, yaw_rate, v_z] in [-1, 1].
    """
    def __init__(
        self,
        action_dim: int = 3,
        hidden_size: int = 256,
        dtype: torch.dtype = torch.float32,
        learn_policy_std: bool = False,
        policy_std_init: float = 0.3,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.dtype = dtype

        # 1. Visual Encoder: MobileNetV3-Large (Pretrained)
        self.backbone = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        first_conv_layer = self.backbone.features[0][0]
        self.backbone.features[0][0] = nn.Conv2d(
            1,
            first_conv_layer.out_channels,
            kernel_size=first_conv_layer.kernel_size,
            stride=first_conv_layer.stride,
            padding=first_conv_layer.padding,
            bias=False,
        )

        # Remove classifier (MobileNetV3-Large last channel size is 960)
        self.backbone.classifier = nn.Identity()
        self.feature_dim = 960

        # Wind direction is 3D vector [dx_rel, dy_rel, dz_rel]
        self.wind_dir_dim = 3
        # Collision is 1D scalar
        self.collision_dim = 1

        # 2. Memory: GRU Cell
        self.gru = nn.GRUCell(
            input_size=self.feature_dim + self.wind_dir_dim + self.collision_dim,
            hidden_size=hidden_size,
        )

        # 3. Policy Head
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

        # 4. Optional: Learnable Std
        if learn_policy_std:
            init_log_std = math.log(max(policy_std_init, 1e-6))
            self.policy_log_std = nn.Parameter(
                torch.full((self.action_dim,), float(init_log_std), dtype=dtype)
            )
        else:
            self.register_parameter("policy_log_std", None)

        # 5. Normalization stats (ImageNet - Grayscale)
        self.register_buffer("mean", torch.tensor([0.449]).view(1, 1, 1, 1))
        self.register_buffer("std", torch.tensor([0.226]).view(1, 1, 1, 1))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _process_images(self, obs: Dict[str, Any]) -> torch.Tensor:
        """
        Process raw observation dict into tensor batch.
        Concat left and right cameras -> (B, 1, 30, 60) UINT8 tensor (0-255).
        """
        cam_left = obs["cam_left"]
        cam_right = obs["cam_right"]

        if cam_left.ndim == 4 and cam_left.shape[-1] == 3:
            cam_left = cam_left.permute(0, 3, 1, 2)
            cam_right = cam_right.permute(0, 3, 1, 2)

        if cam_left.shape[-2:] != (30, 30):
            cam_left = F.interpolate(cam_left.float(), size=(30, 30), mode="area")
            cam_right = F.interpolate(cam_right.float(), size=(30, 30), mode="area")

        if cam_left.shape[1] == 3:
            cam_left = 0.299 * cam_left[:, 0:1] + 0.587 * cam_left[:, 1:2] + 0.114 * cam_left[:, 2:3]
            cam_right = 0.299 * cam_right[:, 0:1] + 0.587 * cam_right[:, 1:2] + 0.114 * cam_right[:, 2:3]

        x = torch.cat([cam_left, cam_right], dim=3)

        if x.dtype != torch.uint8:
            if x.max() <= 1.05 and x.dtype.is_floating_point:
                x = (x * 255).to(torch.uint8)
            else:
                x = x.to(torch.uint8)

        return x

    def _process_wind_direction(self, obs: Dict[str, Any]) -> torch.Tensor:
        """Extract 3D wind direction sensor."""
        sensors = obs["sensors"]
        vec = sensors.get("wind_direction", torch.zeros(1, 3, device=self.device))
        if vec.dim() == 1:
            vec = vec.unsqueeze(0)
        return vec.float()

    def _process_collision(self, obs: Dict[str, Any]) -> torch.Tensor:
        """Extract collision sensor."""
        sensors = obs["sensors"]
        col = sensors.get("collision", torch.zeros(1, device=self.device))
        if col.dim() == 1:
            col = col.unsqueeze(1)
        return col.float()

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def obs_to_x(self, obs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Wrapper to match ConnectomeAgent API."""
        return {
            "img": self._process_images(obs),
            "wind_direction": self._process_wind_direction(obs),
            "collision": self._process_collision(obs),
        }

    def forward(self, x: Dict[str, torch.Tensor], h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Single step forward.
        x: Dict {'img': (B, 1, H, W), 'wind_direction': (B, 3), 'collision': (B, 1)}
        h: (B, hidden_size)
        """
        img = x["img"]
        wind_dir = x["wind_direction"]
        col = x["collision"]

        if img.dtype == torch.uint8:
            img = img.float() / 255.0
            img = self._norm(img)

        vis_features = self.backbone(img)  # (B, 960)

        wind_dir = wind_dir.to(vis_features.device, dtype=vis_features.dtype)
        col = col.to(vis_features.device, dtype=vis_features.dtype)

        combined_features = torch.cat([vis_features, wind_dir, col], dim=1)  # (B, 964)

        h_next = self.gru(combined_features, h)
        action = self.policy_head(h_next)
        return action, h_next

    def step(
        self, h: torch.Tensor, obs: Dict[str, Any], x: Optional[Dict[str, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Inference step returning bounded 3D action [v_fwd, yaw_rate, v_z] in [-1, 1]."""
        if x is None:
            x = self.obs_to_x(obs)

        x["img"] = x["img"].to(self.device)
        x["wind_direction"] = x["wind_direction"].to(self.device)
        x["collision"] = x["collision"].to(self.device)
        h = h.to(self.device)

        action, h_next = self.forward(x, h)
        action_out = torch.tanh(action)
        return h_next, action_out

    def forward_sequence(
        self,
        xs: Dict[str, torch.Tensor],
        h_init: Optional[torch.Tensor] = None,
        checkpoint_steps: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Sequence processing for 3D training."""
        imgs = xs["img"]                  # (T, B, 1, H, W)
        wind_dirs = xs["wind_direction"]  # (T, B, 3)
        collisions = xs["collision"]      # (T, B, 1)

        T, B, C, H, W = imgs.shape

        if h_init is None:
            h = torch.zeros(B, self.hidden_size, device=self.device, dtype=self.dtype)
        else:
            h = h_init

        outs = []
        for t in range(T):
            x_t = {
                "img": imgs[t].to(self.device),
                "wind_direction": wind_dirs[t].to(self.device),
                "collision": collisions[t].to(self.device),
            }
            action, h = self.forward(x_t, h)
            outs.append(action)

        y_seq = torch.stack(outs, dim=0)
        y_out = torch.tanh(y_seq)
        return h, y_out, None

    def reset_vision_state(self):
        pass
