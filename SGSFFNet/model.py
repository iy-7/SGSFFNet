import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from timm.models.vision_transformer import Block, Mlp
from timm.models.layers import DropPath


def aggregate(x):
    return x[:, 0, :].unsqueeze(dim=1) + nn.AdaptiveAvgPool1d(1)(x[:, 1:, :].transpose(2, 1)).transpose(2, 1)



class SpectralSharedEncoder(nn.Module):
    def __init__(self,
                 embedding_dim=1024,
                 max_band=500,
                 encoder_depth=32,
                 decoder_depth=16,
                 num_heads=8,
                 mlp_ratio=4.,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.max_band = max_band
        self.global_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))

        self.embedding_layer_1 = nn.Sequential(
            nn.Conv1d(1, embedding_dim, 5, stride=1, padding='same'),
            nn.BatchNorm1d(embedding_dim),
            nn.GELU(), )

        self.embedding_layer_2 = nn.Sequential(
            nn.Conv1d(1, embedding_dim, 9, stride=1, padding='same'),
            nn.BatchNorm1d(embedding_dim),
            nn.GELU())

        self.embedding_layer_3 = nn.Sequential(
            nn.Conv1d(1, embedding_dim, 13, stride=1, padding='same'),
            nn.BatchNorm1d(embedding_dim),
            nn.GELU())

        self.embedding_layer_4 = nn.Sequential(
            nn.Conv1d(embedding_dim * 3, embedding_dim, 1, stride=1, padding='same'),
            nn.BatchNorm1d(embedding_dim),
            nn.GELU())
        self.div_term = nn.Parameter(torch.exp(torch.arange(0, embedding_dim, 2) * -(math.log(100.0) / embedding_dim)),
                                     requires_grad=False)
        # self.max_band = max_band
        self.pe = nn.Parameter(torch.zeros(1, max_band, embedding_dim), requires_grad=False)
        self.encoder_blocks = nn.ModuleList([
            Block(embedding_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(encoder_depth - 1)])

        self.transformer_encoder_layer = TransformerEncoderLayer(embedding_dim, num_heads, mlp_ratio, qkv_bias=True,
                                                                 qk_scale=None, norm_layer=norm_layer)

        self.corss_attn = Corss_Attention(embedding_dim, num_heads=num_heads, q_bias=True, q_scale=None)

        self.decoder_blocks = nn.ModuleList([
            Block(embedding_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(decoder_depth - 1)])

        self.norm1 = norm_layer(embedding_dim)
        self.norm2 = norm_layer(embedding_dim)
        self.decoder_layer = nn.Sequential(
            nn.Conv1d(embedding_dim, 1, 3, stride=1, padding='same'),
            # nn.BatchNorm1d(embedding_dim),
            nn.Sigmoid())

        self.initialize_weights()
        print("model initialized")

    def initialize_weights(self):
        torch.nn.init.normal_(self.global_token, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv1d):
            nn.init.kaiming_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def embedding(self, x):
        x1 = self.embedding_layer_1(x)
        x2 = self.embedding_layer_2(x)
        x3 = self.embedding_layer_3(x)
        x = torch.cat((x1, x2, x3), dim=1)
        x = self.embedding_layer_4(x)
        return x

    def random_masking(self, x, mask_ratio):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def encoder_forward(self, x, wave, mask_ratio):
        shape = x.shape  # (B,1,C) or (B,H,W,C)
        if x.dim() == 3:
            x = self.embedding(x)
            wave = ((wave - 400) / 10).unsqueeze(-1)
        elif x.dim() == 4:
            x = self.embedding(x.reshape(-1, 1, shape[-1]))
            # (B,Wave) -> (B,1,Wave) -> (B,H*W,Wave) -> (B,H*W,Wave,1) -> (B*H*W,Wave,1)
            wave = ((wave - 400) / 10).unsqueeze(1).repeat(1, shape[1] * shape[2], 1).unsqueeze(-1).view(-1, shape[-1],
                                                                                                         1)
        x = x.transpose(2, 1)

        pos_tokens = self.pe.repeat(x.shape[0], 1, 1)
        pos_tokens[:, :x.shape[1], 0::2] = torch.sin(self.div_term * wave)
        pos_tokens[:, :x.shape[1], 1::2] = torch.cos(self.div_term * wave)
        x = x + pos_tokens[:, :x.shape[1]]
        x, mask, ids_restore = self.random_masking(x, mask_ratio)
        global_tokens = self.global_token.expand(x.shape[0], -1, -1)
        x = torch.cat((global_tokens, x), dim=1)
        # Encoder层
        for block in self.encoder_blocks:
            x = block(x)
        x, k, v, attn = self.transformer_encoder_layer(x)

        z = aggregate(x)
        # z.view(B,H,W,-1) spatial feature
        return z, attn, k, v, ids_restore, pos_tokens, shape

    def decoder_forward(self, z, k, v, ids_restore, pos_tokens):

        x = self.corss_attn(z, k, v)  # No g
        x = self.norm1(x)
        # append mask tokens to sequence
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] - x.shape[1], 1)
        x_ = torch.cat([x, mask_tokens], dim=1)
        x = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # unshuffle

        x = x + pos_tokens[:, :x.shape[1]]
        for block in self.decoder_blocks:
            x = block(x)
        x = self.norm2(x).transpose(2, 1)
        x = self.decoder_layer(x)
        return x

    def forward(self, x, wave, mask_ratio):
        z, _, k, v, ids_restore, pos_tokens, _ = self.encoder_forward(x, wave, mask_ratio)
        x = self.decoder_forward(z, k, v, ids_restore, pos_tokens)
        return z, x


class TransformerEncoderLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x, k, v, attn = self.attn(self.norm1(x))
        x = x + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x, k, v, attn


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, k, v, attn


class Corss_Attention(nn.Module):
    def __init__(self, dim, num_heads=8, q_bias=False, q_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = q_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim, bias=q_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, k, v):
        B, N, C = x.shape
        q = self.qkv(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        # q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)
        k, v = [k[:, :, 1:, :], v[:, :, 1:, :]]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn.transpose(-1, -2) * v).transpose(1, 2).reshape(B, -1, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
