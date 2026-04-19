import torch
from torch import nn


class residual_block(nn.Module):
    def __init__(self, dims: int = 256):
        super().__init__()
        self.dims = dims
        layers = []
        for _ in range(4):
            linear = nn.Linear(self.dims, self.dims)
            nn.init.kaiming_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers += [linear, nn.LayerNorm(self.dims), nn.ReLU()]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        identity = x
        out = self.block(x)
        out = out + identity
        return out


class Critic(nn.Module):
    def __init__(self, in_dims=256, out_dims=64, width=256, depth=16, goal_dims=1):
        super().__init__()
        self.net_width: int = width
        self.net_depth: int = depth
        self.goal_dim: int = goal_dims
        self.in_dims: int = in_dims
        self.out_dims: int = out_dims
        assert self.net_depth % 4 == 0
        self.deepnet = nn.Sequential(
            *[residual_block(self.net_width) for _ in range(self.net_depth // 4)]
        )
        self.goal_proj = nn.Linear(self.in_dims, self.net_width)
        self.SA_proj = nn.Linear(self.in_dims, self.net_width)
        self.mlp_head = nn.Linear(self.net_width, self.out_dims)

    def forward(self, x, input_type: str):
        if input_type == "goal":
            out = self.goal_proj(x)
        else:
            out = self.SA_proj(x)
        out = self.deepnet(out)
        out = self.mlp_head(out)
        return out


class Actor(nn.Module):
    LOG_STD_MAX = 2
    LOG_STD_MIN = -5

    def __init__(self, in_dims=256, action_size=64, width=1024, depth=16):
        super().__init__()
        self.action_size = action_size
        self.net_width = width
        self.net_depth = depth
        assert self.net_depth % 4 == 0

        def lecun_uniform_(tensor):
            return nn.init.kaiming_uniform_(tensor, mode='fan_in', nonlinearity='linear')

        proj = nn.Linear(in_dims, self.net_width)
        lecun_uniform_(proj.weight)
        nn.init.zeros_(proj.bias)
        self.proj = nn.Sequential(proj, nn.LayerNorm(self.net_width), nn.SiLU())

        self.deepnet = nn.Sequential(
            *[residual_block(self.net_width) for _ in range(self.net_depth // 4)]
        )

        self.mean_head = nn.Linear(self.net_width, self.action_size)
        lecun_uniform_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)

        self.log_std_head = nn.Linear(self.net_width, self.action_size)
        lecun_uniform_(self.log_std_head.weight)
        nn.init.zeros_(self.log_std_head.bias)

    def forward(self, x):
        out = self.proj(x)
        out = self.deepnet(out)
        embedding = out
        mean = self.mean_head(out)
        log_std = self.log_std_head(out)
        log_std = torch.tanh(log_std)
        log_std = self.LOG_STD_MIN + 0.5 * (self.LOG_STD_MAX - self.LOG_STD_MIN) * (log_std + 1)
        return mean, log_std, embedding


