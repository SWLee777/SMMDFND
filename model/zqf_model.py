from transformers import BertModel
import models_mae
from model.layers import *
from cn_clip.clip import load_from_name
import torch
from model.HiLo import HiLo
from model.PositionAwareTextMLP import PositionAwareTextMLP
from model.DFF import DFF
from model.CMSA import CMSA
class zqfMODEL(torch.nn.Module):
    def __init__(self, emb_dim, mlp_dims, bert, out_channels, dropout):
        super(zqfMODEL, self).__init__()
        self.domain_num = 9
        self.unified_dim, self.text_dim = emb_dim, 768
        self.image_dim = 768
        self.bert = BertModel.from_pretrained(bert).requires_grad_(False)

        self.model_size = "base"
        self.image_model = models_mae.__dict__["mae_vit_{}_patch16".format(self.model_size)](norm_pix_loss=False)
        self.image_model.cuda()
        checkpoint = torch.load('./mae_pretrain_vit_{}.pth'.format(self.model_size), map_location='cpu')
        self.image_model.load_state_dict(checkpoint['model'], strict=False)
        for param in self.image_model.parameters():
            param.requires_grad = False

        self.HiLo = HiLo(dim=768, num_heads=24, window_size=2, alpha=0.5)
        self.ClipModel, _ = load_from_name("ViT-B-16", device="cuda", download_root='./')
        self.FreqFusionFC = DFF(768,768)
        self.PositionAwareTextMLP = PositionAwareTextMLP(dim=768,window_size=5)
        self.domain_embedder = torch.nn.Embedding(num_embeddings=self.domain_num, embedding_dim=768)

        self.text_attention = MaskAttention(self.unified_dim)
        self.image_attention = TokenAttention(self.unified_dim)

        self.clip_fusion = clip_fuion(1024, 768, [348], 0.1)

        self.classifier = MLP(768, mlp_dims, dropout)
        self.MultimodalSMA = CMSA(768, 768, 768)

        self.attention = nn.Sequential(
            nn.Linear(768 * 2, 768),
            nn.Tanh(),
            nn.Linear(768, 1),
            nn.Sigmoid()
        )

        self.gate = nn.Sequential(
            nn.Linear(768 * 2, 768),  # 1536 -> 768
            nn.LayerNorm(768),        # 稳定训练
            nn.GELU(),                # 比ReLU更平滑
            nn.Linear(768, 768),      # 增强表达能力
            nn.Sigmoid()              # 输出[0,1]权重
        )

    def forward(self, **kwargs):
        category = kwargs['category']

        inputs = kwargs['content']#([32,197])
        masks = kwargs['content_masks']#([32,197])

        text_feature1 = self.bert(inputs, attention_mask=masks)[0]  # ([32, 197, 768])
        B,L,N = text_feature1.shape   #L:197 N:768 B:32
        text_feature2 = self.PositionAwareTextMLP(text_feature1)

        text_feature = text_feature1 + torch.layer_norm(text_feature2,
                                                        [text_feature2.size(-1)])  # 对text_feature2做LayerNorm ([32, 197, 768])

        image = kwargs['image']#([32,3,224,224])
        image_feature = self.image_model.forward_ying(image)  # ([32, 197, 768])
        patch_image_feature = self.HiLo(image_feature[:,1:,:])  #([32,196,768])
        image_feature = torch.cat((image_feature[:,0,:].unsqueeze(1),patch_image_feature), dim=1)#(32,197,768)

        clip_image = kwargs['clip_image']#([32,3,224,224])
        clip_text = kwargs['clip_text']#([32,52])
        with torch.no_grad():
            clip_image_feature = self.ClipModel.encode_image(clip_image)  # ([64, 512])
            clip_text_feature = self.ClipModel.encode_text(clip_text)  # ([64, 512])
            clip_image_feature /= clip_image_feature.norm(dim=-1, keepdim=True)
            clip_text_feature /= clip_text_feature.norm(dim=-1, keepdim=True)
        clip_fusion_feature = torch.cat((clip_image_feature, clip_text_feature), dim=-1)  # torch.Size([32, 1024])
        clip_fusion_feature = self.clip_fusion(clip_fusion_feature.float())  # torch.Size([32, 768])

        mult_feature = self.MultimodalSMA(text_feature,image_feature[:,1:,:].permute(0,2,1).reshape(B, N, 14, 14))#([32,768])

        idxs = torch.tensor([index for index in category]).view(-1, 1).cuda()
        domain_embedding = self.domain_embedder(idxs).squeeze(1)  ##([32, 768])

        clip_fusion_feature = self.FreqFusionFC(clip_fusion_feature, domain_embedding)#([32,768])
        text_atn_feature = self.text_attention(text_feature, masks)#([32,768])
        image_atn_feature, _ = self.image_attention(image_feature)#([32,768])

        d_text = domain_embedding - text_atn_feature  #([32,768])
        d_image = domain_embedding - image_atn_feature
        d_clip = domain_embedding - clip_fusion_feature

        deviations = torch.stack([d_text, d_image, d_clip],dim = 1)  #([32,3,768])
        # attn_weights = torch.softmax(torch.matmul(domain_embedding.unsqueeze(1),deviations.transpose(1,2)),dim = -1)
        attn_scores = torch.matmul(domain_embedding.unsqueeze(1),  # [32, 1, 3]
            deviations.transpose(1, 2)) / (768 ** 0.5)

        attn_weights = torch.softmax(attn_scores, dim=-1)#([32,1,3])
        # 分步计算加权和
        weighted_text = attn_weights[:, 0, 0].unsqueeze(-1) * text_atn_feature  # [batch_size, 1] * [batch_size, 768]
        weighted_image = attn_weights[:, 0, 1].unsqueeze(-1) * image_atn_feature
        weighted_clip = attn_weights[:, 0, 2].unsqueeze(-1) * clip_fusion_feature
        combined_feature = weighted_text + weighted_image + weighted_clip  # [32, 768]


        attention_weights = self.attention(torch.cat([mult_feature, combined_feature], dim=-1))#([32,1])
        final_combined = attention_weights * mult_feature + (1 - attention_weights) * combined_feature#([32,768])

        result0 =torch.sigmoid(self.classifier(combined_feature).squeeze(1))
        result1 = torch.sigmoid(self.classifier(text_atn_feature).squeeze(1))
        result2 = torch.sigmoid(self.classifier(image_atn_feature).squeeze(1))
        result3 = torch.sigmoid(self.classifier(clip_fusion_feature).squeeze(1))
        result4 = torch.sigmoid(self.classifier(mult_feature).squeeze(1))
        result5 = torch.sigmoid(self.classifier(final_combined).squeeze(1))
        return result0, result1, result2, result3, result4, result5,final_combined










