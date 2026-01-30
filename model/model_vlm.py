import os

import torch
import warnings
from .model_minimind import *
from typing import Optional, Tuple, List
from torch import nn
from transformers import CLIPProcessor, CLIPModel
from typing import List

warnings.filterwarnings('ignore')


class VLMConfig(MiniMindConfig):
    model_type = "minimind-v"

    def __init__(
            self,
            image_special_token: str = '@' * 196,
            image_ids: List = [34] * 196,
            **kwargs,
    ):
        self.image_special_token = image_special_token
        self.image_ids = image_ids
        super().__init__(**kwargs)

class VisionProj(nn.Module):
    def __init__(self, ve_hidden_size=768, hidden_size=512):
        super().__init__()
        self.ve_hidden_size = ve_hidden_size
        self.hidden_size = hidden_size
        self.vision_proj = nn.Sequential(
            nn.Linear(self.ve_hidden_size, self.hidden_size)
        )

    def forward(self, image_encoders):
        vision_proj = self.vision_proj(image_encoders)
        return vision_proj


# 继承自语言模型
class MiniMindVLM(MiniMindForCausalLM):
    config_class = VLMConfig

    def __init__(self, params: VLMConfig = None, vision_model_path="./model/vision_model/clip-vit-base-patch16"):
        super().__init__(params)
        if not params: params = VLMConfig()
        self.params = params
        self.vision_encoder, self.processor = self.__class__.get_vision_model(vision_model_path)
        self.vision_proj = VisionProj(hidden_size=params.hidden_size)

    @staticmethod
    def get_vision_model(model_path: str):
        from transformers import logging as hf_logging
        hf_logging.set_verbosity_error()
        if not os.path.exists(model_path):
            return None, None
        model = CLIPModel.from_pretrained(model_path)
        processor = CLIPProcessor.from_pretrained(model_path)
        # 冻结 vision_encoder 的所有参数
        for param in model.parameters():
            param.requires_grad = False
        return model.eval(), processor

    @staticmethod
    def image2tensor(image, processor):
        if image.mode in ['RGBA', 'LA']: image = image.convert('RGB')
        inputs = processor(images=image, return_tensors="pt")['pixel_values']
        return inputs

    @staticmethod
    def get_image_embeddings(image_tensors, vision_model):
        with torch.no_grad():
            outputs = vision_model.vision_model(pixel_values=image_tensors) # 输入是图像张量 batch x channels x height x width # 输出是transformer的对象
        img_embedding = outputs.last_hidden_state[:, 1:, :].squeeze()  # last_hidden_state的形状一般是(batch,seq_len,hidden_dim), 用[:, 1:, :] 跳过CLS token,也就是索性0,只保留patch的token; squeeze:移除维度为1的维度
        return img_embedding

    # count_vision_proj 内部操作：
    # 1. 找到 input_ids 中连续的 [34]*196 模式位置
    #    （34 是 '@' 的 token ID）
    # 2. 使用 VisionProj 将 vision_tensors 投影到 hidden_size
    #    nn.Linear(768, hidden_size)  # 例如：768 → 512
    # 3. 替换 hidden_states 中对应位置的嵌入
    #    那个位置的 196 个 '@' 嵌入被替换为 196 个视觉 token

    def count_vision_proj(self, tokens, h, vision_tensors=None, seqlen=512):
        def find_indices(tokens, image_ids):
            image_ids_tensor = torch.tensor(image_ids).to(tokens.device)
            len_image_ids = len(image_ids)
            if len_image_ids > tokens.size(1):
                return None
            tokens_view = tokens.unfold(1, len_image_ids, 1)
            matches = (tokens_view == image_ids_tensor).all(dim=2)
            return {
                batch_idx: [(idx.item(), idx.item() + len_image_ids - 1) for idx in
                            matches[batch_idx].nonzero(as_tuple=True)[0]]
                for batch_idx in range(tokens.size(0)) if matches[batch_idx].any()
            } or None

        image_indices = find_indices(tokens, self.params.image_ids)
        if vision_tensors is not None and image_indices:
            vision_proj = self.vision_proj(vision_tensors)
            if len(vision_proj.shape) == 3:
                vision_proj = vision_proj.unsqueeze(0)
            new_h = []
            for i in range(h.size(0)):
                if i in image_indices:
                    h_i = h[i]
                    img_idx = 0
                    for start_idx, end_idx in image_indices[i]:
                        if img_idx < vision_proj.size(1):
                            h_i = torch.cat((h_i[:start_idx], vision_proj[i][img_idx], h_i[end_idx + 1:]), dim=0)[
                                  :seqlen]
                            img_idx += 1
                    new_h.append(h_i)
                else:
                    new_h.append(h[i])
            return torch.stack(new_h, dim=0)
        return h


    """
    完整数据流图
    ┌─────────────────────────────────────────────────────────────────┐
    │ Step 1: 输入准备                                               │
    ├─────────────────────────────────────────────────────────────────┤
    │ input_ids: [34, 34, ..., 34, 456, 789, ...]  # 196个'@' + 文本 │
    │ pixel_values: (16, 1, 3, 224, 224)  # batch=16, 单图        │
    └─────────────────────────────────────────────────────────────────┘
                                ↓
    ┌─────────────────────────────────────────────────────────────────┐
    │ Step 2: 文本嵌入                                               │
    ├─────────────────────────────────────────────────────────────────┤
    │ hidden_states = embed_tokens(input_ids)                        │
    │ shape: (16, 512, 512)  # 196个占位符都有 learned embeddings   │
    └─────────────────────────────────────────────────────────────────┘
                                ↓
    ┌─────────────────────────────────────────────────────────────────┐
    │ Step 3: CLIP 编码                                             │
    ├─────────────────────────────────────────────────────────────────┤
    │ get_image_embeddings(pixel_values[:, 0, :, :, :])              │
    │ CLIP ViT-B/16: 224×224 → 196×768 patches                    │
    │ 输出: (16, 196, 768)                                         │
    └─────────────────────────────────────────────────────────────────┘
                                ↓
    ┌─────────────────────────────────────────────────────────────────┐
    │ Step 4: 跨模态投影                                             │
    ├─────────────────────────────────────────────────────────────────┤
    │ VisionProj(vision_tensors)                                     │
    │ nn.Linear(768, 512)  # 768维 → 512维（对齐LLM嵌入空间）       │
    │ 输出: (16, 1, 196, 512)                                       │
    └─────────────────────────────────────────────────────────────────┘
                                ↓
    ┌─────────────────────────────────────────────────────────────────┐
    │ Step 5: Token 替换                                            │
    ├─────────────────────────────────────────────────────────────────┤
    │ 找到 [34]*196 在 input_ids 中的位置                           │
    │ 替换 hidden_states[0:196] 为 vision_proj                      │
    │                                                              │
    │ 替换前:                                                      │
    │   hidden_states[0:196] = text_embeddings_of_@  # (16, 196, 512) │
    │                                                              │
    │ 替换后:                                                      │
    │   hidden_states[0:196] = vision_proj  # (16, 196, 512)         │
    │                                                              │
    │ 最终: (16, 512, 512) - 形状不变，但前196个token现在是视觉特征  │
    └─────────────────────────────────────────────────────────────────┘
                                ↓
    ┌─────────────────────────────────────────────────────────────────┐
    │ Step 6: LLM 前向传播                                          │
    ├─────────────────────────────────────────────────────────────────┤
    │ hidden_states → LLM layers → logits                           │
    │ 视觉特征和文本特征一起在 Transformer 层中交互！                    │
    └─────────────────────────────────────────────────────────────────┘
    """
    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None,
                past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                use_cache: bool = False,
                logits_to_keep: Union[int, torch.Tensor] = 0,
                pixel_values: Optional[torch.FloatTensor] = None,
                **args):
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, 'layers'): past_key_values = None
        past_key_values = past_key_values or [None] * len(self.model.layers)
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0

        hidden_states = self.model.dropout(self.model.embed_tokens(input_ids))

        if pixel_values is not None and start_pos == 0:
            if len(pixel_values.shape) == 6:
                pixel_values = pixel_values.squeeze(2)
            bs, num, c, im_h, im_w = pixel_values.shape
            stack_dim = 1 if bs > 1 else 0
            vision_tensors = torch.stack([
                MiniMindVLM.get_image_embeddings(pixel_values[:, i, :, :, :], self.vision_encoder)
                for i in range(num)
            ], dim=stack_dim)
            hidden_states = self.count_vision_proj(tokens=input_ids, h=hidden_states, vision_tensors=vision_tensors,
                                                   seqlen=input_ids.shape[1])

        # 位置编码
        position_embeddings = (
            self.model.freqs_cos[start_pos:start_pos + seq_length],
            self.model.freqs_sin[start_pos:start_pos + seq_length]
        )

        # Transformer 层前向传播
        presents = []
        for layer_idx, (layer, past_key_value) in enumerate(zip(self.model.layers, past_key_values)):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)
        
        # 输出层
        hidden_states = self.model.norm(hidden_states)

        aux_loss = sum([l.mlp.aux_loss for l in self.model.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(1).squeeze())
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)

        output = CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=presents, hidden_states=hidden_states)
        output.aux_loss = aux_loss
        return output
