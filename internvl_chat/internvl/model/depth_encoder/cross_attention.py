import torch
import torch.nn as nn


class CrossAttention(nn.Module):
    def __init__(self, query_dim=1024, key_value_dim=1024, attn_dim=1024, num_heads=8):
        super().__init__()
        self.attn_dim = attn_dim
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads

        assert self.head_dim * num_heads == attn_dim, "attn_dim必须可被num_heads整除"

        # 维度对齐投影
        self.query = nn.Linear(query_dim, attn_dim)
        self.key = nn.Linear(key_value_dim, attn_dim)
        self.value = nn.Linear(key_value_dim, attn_dim)

        self.proj = nn.Linear(attn_dim, attn_dim)
        self.res_proj = nn.Identity() if query_dim == attn_dim else nn.Linear(query_dim, attn_dim)

        self.norm1 = nn.LayerNorm(query_dim)
        self.norm2 = nn.LayerNorm(attn_dim)
        self.gatting_head = nn.Sequential(nn.Linear(query_dim, 256), nn.ReLU(),nn.Linear(256, 1),nn.Sigmoid())

        self.mlp = nn.Sequential(nn.Linear(attn_dim, 4 * attn_dim), nn.GELU(), nn.Linear(4 * attn_dim, attn_dim))

    def forward(self, query_embeds, key_value_embeds, key_mask=None,use_tactile=None):
        
        # 输入维度检查
        B, N_p, _ = query_embeds.shape  # [B, N_p, D_p]
        B, N_r, _ = key_value_embeds.shape  # [B, N_r, D_r]

        # 残差连接准备
        residual = self.res_proj(query_embeds)  # [B, N_p, D_attn]

        # LayerNorm
        query_embeds = self.norm1(query_embeds)

        # 投影
        Q = self.query(query_embeds)  # [B, N_p, D_attn]
        K = self.key(key_value_embeds)  # [B, N_r, D_attn]
        V = self.value(key_value_embeds)  # [B, N_r, D_attn]

        # 多头重塑
        Q = Q.view(B, N_p, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, H, N_p, D]
        K = K.view(B, N_r, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, H, N_r, D]
        V = V.view(B, N_r, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, H, N_r, D]

        # 注意力计算
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim**0.5)  # [B, H, N_p, N_r]

        # 掩码处理
        if key_mask is not None:
            attn_scores = attn_scores.masked_fill(key_mask.unsqueeze(1).unsqueeze(2), -1e9)

        attn_weights = torch.softmax(attn_scores, dim=-1)

        # 上下文聚合
        context = torch.matmul(attn_weights, V)  # [B, H, N_p, D]
        context = context.permute(0, 2, 1, 3).reshape(B, N_p, self.attn_dim)  # [B, N_p, D_attn]

        # 投影和残差
        context = self.proj(context)
        context = context + residual

        # MLP
        residual = context
        context = self.norm2(context)
        context = self.mlp(context) + residual
        if use_tactile is not None:
            gating_score = self.gatting_head(key_value_embeds)
            return context, gating_score.mean(dim=1)
            # return context, None
        else:
            
            return context


class DualCrossAttention(nn.Module):
    def __init__(self, point_dim=1024, rgb_dim=1024, attn_dim=1024, num_heads=8):
        super().__init__()

        self.point_to_image = CrossAttention(
            query_dim=point_dim, key_value_dim=rgb_dim, attn_dim=attn_dim, num_heads=num_heads
        )

        self.image_to_point = CrossAttention(
            query_dim=rgb_dim, key_value_dim=point_dim, attn_dim=attn_dim, num_heads=num_heads
        )
        self.gatting_head = nn.Sequential(nn.Linear(point_dim, 256), nn.ReLU(),nn.Linear(256, 1),nn.Sigmoid())

        self.fusion = nn.Sequential(nn.Linear(attn_dim * 2, attn_dim * 4), nn.GELU(), nn.Linear(attn_dim * 4, attn_dim))

    def forward(self, point_feats, image_feats):
        point_to_image_out = self.point_to_image(query_embeds=point_feats, key_value_embeds=image_feats)

        image_to_point_out = self.image_to_point(query_embeds=image_feats, key_value_embeds=point_feats)
        
        B, N_p, D = point_to_image_out.shape
        _, N_r, _ = image_to_point_out.shape
        gating_score = self.gatting_head(image_feats)
        pooled_image_out = torch.nn.functional.adaptive_avg_pool1d((image_to_point_out*gating_score).permute(0, 2, 1), N_p).permute(
            0, 2, 1
        )  # [B, N_p, D]
        
        # pooled_image_out = torch.nn.functional.adaptive_avg_pool1d((image_to_point_out).permute(0, 2, 1), N_p).permute(
        #     0, 2, 1
        # )  # [B, N_p, D]

        
        fused_feats = torch.cat([point_to_image_out, pooled_image_out], dim=-1)

        return self.fusion(fused_feats),gating_score.mean(dim=1)  # [B, N_p, D]
        # return self.fusion(fused_feats), None


if __name__ == "__main__":
    cross_attention = CrossAttention()
    dual_cross_attention = DualCrossAttention()
    point_embeds = torch.randn(16, 64, 1024)
    rgb_embeds = torch.randn(16, 20, 1024)
    print(cross_attention(point_embeds, rgb_embeds).shape)
    v_t_emb,gating_score = dual_cross_attention(point_embeds, rgb_embeds)
    print(v_t_emb.shape,gating_score.shape,gating_score)
