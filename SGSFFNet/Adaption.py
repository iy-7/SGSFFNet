import torch
from torch import nn
from timm.layers import Mlp, DropPath, use_fused_attn
from model import SpectralSharedEncoder
from torch.autograd import Function
from typing import Any, Callable, Dict, Optional, Set, Tuple, Type, Union, List
import torch.nn.functional as F
from torch.jit import Final
import torchvision.models as models
from torchvision.models import ResNet18_Weights
import numpy as np


class Attention(nn.Module):
    fused_attn: Final[bool]

    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            proj_bias: bool = True,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: Type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = use_fused_attn()

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.,
                attn_mask=mask
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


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


class Block(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            mlp_ratio: float = 4.,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            proj_bias: bool = True,
            proj_drop: float = 0.,
            attn_drop: float = 0.,
            init_values: Optional[float] = None,
            drop_path: float = 0.,
            act_layer: Type[nn.Module] = nn.GELU,
            norm_layer: Type[nn.Module] = nn.LayerNorm,
            mlp_layer: Type[nn.Module] = Mlp,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = mlp_layer(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            bias=proj_bias,
            drop=proj_drop,
        )
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), mask)))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


class Classifier(nn.Module):
    def __init__(self, embedding_dim=256, class_num=9):
        super().__init__()
        self.net = nn.Sequential(
            # nn.Linear(embedding_dim, class_num),
            nn.Linear(embedding_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            # nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            # nn.Dropout(0.3),
            nn.Linear(256, class_num),
            # nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


class Adapter(nn.Module):
    def __init__(self, d_model=256):
        super().__init__()

        self.adapter = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )

    def forward(self, x):
        h = self.adapter(x)
        return h


class SuperpixelPosEncoding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )

    def forward(self, centers):  # centers: [N, 2] or [B, N, 2]
        return self.mlp(centers)


class AdapterEncoder(nn.Module):
    def __init__(self,
                 backbone,
                 class_num=9,
                 unfrez_block_num=1,
                 frez_patch_embeding=False,
                 frez_normal=False,
                 frez_global_token=False, ):
        super().__init__()
        self.embedding_dim = backbone.embedding_dim
        self.max_band = backbone.max_band
        self.global_token = backbone.global_token

        self.cls = nn.Parameter(torch.zeros(1, 1, self.embedding_dim))
        torch.nn.init.normal_(self.cls, std=.02)
        # 冻结主干 
        if frez_normal:
            for p in backbone.parameters():
                p.requires_grad = False
            print('🧊 Whole backbone have been frozen.')
        else:
            for name, param in backbone.named_parameters():
                if "norm" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
            print('🔥 Normal layers have been unfrezed, 🧊 other layers have been frozen.')

        if frez_patch_embeding:
            print('🧊 Embedding layers have been frozen.')
        else:
            for p in backbone.embedding_layer_1.parameters():
                p.requires_grad = True
            for p in backbone.embedding_layer_2.parameters():
                p.requires_grad = True
            for p in backbone.embedding_layer_3.parameters():
                p.requires_grad = True
            for p in backbone.embedding_layer_4.parameters():
                p.requires_grad = True
            print('🔥 Embedding layers have been unfrozened.')

        if unfrez_block_num > 0:
            total = len(backbone.encoder_blocks)
            start = total - unfrez_block_num

            for i in range(start, total):
                for p in backbone.encoder_blocks[i].parameters():
                    p.requires_grad = True

            print(f"Total blocks: {total}, 🔥 unfreezing blocks[{start}:{total}]")

        if frez_global_token:
            self.global_token.requires_grad = False
            print('🧊 Global token have been frozen.')
        else:
            self.global_token.requires_grad = True
            print('🔥 Global token have been unfrozen.')

        self.embedding_layer_1 = backbone.embedding_layer_1

        self.embedding_layer_2 = backbone.embedding_layer_2

        self.embedding_layer_3 = backbone.embedding_layer_3

        self.embedding_layer_4 = backbone.embedding_layer_4

        self.div_term = backbone.div_term

        self.pe = backbone.pe

        # self.encoder_blocks = backbone.encoder_blocks
        self.encoder_blocks = nn.ModuleList([
            Block(self.embedding_dim, 8, 4., qkv_bias=True, norm_layer=nn.LayerNorm)
            for i in range(len(backbone.encoder_blocks))])

        self._load_pretrained_blocks(backbone.encoder_blocks)

        self.embed_adapters = Adapter(self.embedding_dim)

        self.superpixelposencoding = SuperpixelPosEncoding(self.embedding_dim)

        self.adapters = nn.ModuleList([
            Adapter(self.embedding_dim)
            for i in range(len(self.encoder_blocks))])

        self.proj1 = nn.Linear(self.embedding_dim, self.embedding_dim)
        # self.proj2 = nn.Linear(self.embedding_dim, self.embedding_dim)

        self.blocks = nn.ModuleList([
            Block(self.embedding_dim, 8, 2., qkv_bias=True, norm_layer=nn.LayerNorm)
            for i in range(3)])

        self.class_classifier = Classifier(self.embedding_dim, class_num)

        weights = ResNet18_Weights.DEFAULT
        self.cnn_stem = models.resnet18(weights=weights)
        self.cnn_stem.fc = nn.Linear(self.cnn_stem.fc.in_features, self.embedding_dim)

    def embedding(self, x):
        x1 = self.embedding_layer_1(x)
        x2 = self.embedding_layer_2(x)
        x3 = self.embedding_layer_3(x)
        x = torch.cat((x1, x2, x3), dim=1)
        x = self.embedding_layer_4(x)
        return x

    def encoder_forward(self, x, wave):
        B, N, C = x.shape  # (B,N,C)
        x = self.embedding(x.reshape(-1, 1, C))
        # (B,Wave) -> (B,1,Wave) -> (B,H*W,Wave) -> (B,H*W,Wave,1) -> (B*H*W,Wave,1)
        wave = ((wave - 400) / 10).unsqueeze(1).repeat(1, N, 1).unsqueeze(-1).view(-1, C, 1)
        x = x.transpose(2, 1)
        # (B,L,D)
        x = x + self.embed_adapters(x)
        pos_tokens = self.pe.repeat(x.shape[0], 1, 1)
        pos_tokens[:, :x.shape[1], 0::2] = torch.sin(self.div_term * wave)
        pos_tokens[:, :x.shape[1], 1::2] = torch.cos(self.div_term * wave)
        x = x + pos_tokens[:, :x.shape[1]]
        global_tokens = self.global_token.expand(x.shape[0], -1, -1)
        x = torch.cat((global_tokens, x), dim=1)
        # Encoder层
        for idx, block in enumerate(self.encoder_blocks):
            x = block(x)
            x = x + self.adapters[idx](x)
        features = x[:, 0].reshape(B, N, -1)
        return features

    def forward(self, x, sp, wave, pos, mask, ):

        # x-RGB  sp-spectral

        features = self.encoder_forward(sp, wave)
        # red_idx = np.argmin(np.abs(wave - 650))
        # green_idx = np.argmin(np.abs(wave - 550))
        # blue_idx = np.argmin(np.abs(wave - 475))
        features_cnn = self.cnn_stem(x[:, :3, :, :])
        # features = self.proj1(features) + features

        pos_encodings = self.superpixelposencoding(pos)

        features = features + pos_encodings

        cls_tokens = self.cls.expand(features.shape[0], -1, -1)
        features = torch.cat((cls_tokens, features), dim=1)

        cls_mask = torch.ones((features.shape[0], 1), dtype=torch.bool, device=mask.device)
        mask = torch.cat([cls_mask, mask], dim=1)
        mask = mask.unsqueeze(1).unsqueeze(1)
        attn_mask = torch.zeros_like(mask, dtype=sp.dtype)

        # 2. 把 "无效(False)" 的地方填成 -inf
        attn_mask.masked_fill_(~mask, float("-inf"))

        for idx, block in enumerate(self.blocks):
            features = block(features, attn_mask)

        feats = features[:, 0] + features_cnn  # + self.proj2(features[:,0])# + features[:,1:].mean(dim=1)

        class_output = self.class_classifier(feats)

        return class_output, feats

    def _load_pretrained_blocks(self, old_blocks):

        for new_blk, old_blk in zip(self.encoder_blocks, old_blocks):
            # ---- 1. 先迁移权重 ----
            old_state = old_blk.state_dict()
            new_state = new_blk.state_dict()

            filtered = {
                k: v for k, v in old_state.items()
                if k in new_state and new_state[k].shape == v.shape
            }
            new_blk.load_state_dict(filtered, strict=True)

            # ---- 2. 再迁移 requires_grad 状态 ----
            old_param_dict = dict(old_blk.named_parameters())
            for name, new_p in new_blk.named_parameters():
                if name in old_param_dict:
                    new_p.requires_grad = old_param_dict[name].requires_grad
                # else: 新增参数（比如你自己加的东西），保持默认 requires_grad=True 或你自己再改

        print("✔ 已继承预训练 Block 的权重和冻结状态(requires_grad)。")


def print_trainable_parameters(model):
    total = 0
    trainable = 0

    # print("\n=== Parameter Grad Status ===")
    for name, param in model.named_parameters():
        total += param.numel()
        if param.requires_grad:
            trainable += param.numel()
            status = "TRAIN ✔"
        else:
            status = "FROZEN ❄"

        # print(f"{name:50s} {str(param.shape):20s} {status}")

    print("\n=== Summary ===")
    print(f"Total parameters:     {total}")
    print(f"Trainable parameters: {trainable}")
    print(f"Frozen parameters:    {total - trainable}")
    print("============================\n")
