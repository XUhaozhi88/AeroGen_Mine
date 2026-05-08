import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTextModel, CLIPTokenizer
from ldm.modules.diffusionmodules.util import timestep_embedding


class FourierEmbedder:
    def __init__(self, num_freqs=64, temperature=100):
        self.num_freqs = num_freqs
        self.temperature = temperature
        self.freq_bands = temperature ** (torch.arange(num_freqs) / num_freqs)

    @torch.no_grad()
    def __call__(self, x, cat_dim=-1):
        out = []
        for freq in self.freq_bands:
            out.append(torch.sin(freq * x))
            out.append(torch.cos(freq * x))
        return torch.cat(out, cat_dim)


class LocalTextEncoder(nn.Module):
    def __init__(self, text_encoder_name="openai/clip-vit-base-patch32", freeze=True, embed_dim=768):
        super().__init__()
        self.tokenizer = CLIPTokenizer.from_pretrained(text_encoder_name)
        self.text_encoder = CLIPTextModel.from_pretrained(text_encoder_name)
        self.embed_dim = embed_dim
        
        if freeze:
            for param in self.text_encoder.parameters():
                param.requires_grad = False
            self.text_encoder.eval()
    
    def encode_text(self, texts, max_length=77):
        if isinstance(texts, str):
            texts = [texts]
        
        inputs = self.tokenizer(
            texts,
            padding="max_length",
            max_length=max_length,
            truncation=True,
            return_tensors="pt"
        )
        
        with torch.no_grad():
            outputs = self.text_encoder(**inputs)
            text_embeddings = outputs.last_hidden_state
        
        return text_embeddings
    
    def forward(self, texts):
        return self.encode_text(texts)


class LocalBoxTextEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, text_encoder_name="openai/clip-vit-base-patch32", fourier_freqs=8, freeze_text_encoder=True):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        self.text_encoder = LocalTextEncoder(text_encoder_name, freeze=freeze_text_encoder)
        self.text_proj = nn.Linear(512, in_dim)
        
        self.fourier_embedder = FourierEmbedder(num_freqs=fourier_freqs)
        self.position_dim = fourier_freqs * 2 * 8
        
        self.fusion_linears = nn.Sequential(
            nn.Linear(self.in_dim + self.position_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim),
        )
        
        self.null_text_feature = nn.Parameter(torch.zeros([self.in_dim]))
        self.null_position_feature = nn.Parameter(torch.zeros([self.position_dim]))
        
        self.text_null = None
        self.xyxy_null = None
    
    def encode_local_texts(self, texts_list):
        all_embeddings = []
        max_obj = 15
        
        for texts in texts_list:
            if len(texts) == 0:
                embeddings = torch.zeros(max_obj, 77, 512, device=self.text_encoder.embed_dim if hasattr(self.text_encoder, 'embed_dim') else next(self.text_encoder.parameters()).device)
            else:
                batch_embeddings = []
                for text in texts:
                    emb = self.text_encoder.encode_text(text)
                    batch_embeddings.append(emb.squeeze(0))
                
                if len(batch_embeddings) < max_obj:
                    padding = torch.zeros(max_obj - len(batch_embeddings), 77, 512, device=batch_embeddings[0].device)
                    batch_embeddings.append(padding)
                elif len(batch_embeddings) > max_obj:
                    batch_embeddings = batch_embeddings[:max_obj]
                
                embeddings = torch.stack(batch_embeddings[:max_obj])
            
            all_embeddings.append(embeddings)
        
        return torch.stack(all_embeddings)
    
    def forward(self, boxes, masks, local_texts=None, return_text_embeds=False):
        boxes = boxes[0]
        masks = masks[0]
        
        B, N, _ = boxes.shape
        masks = masks.unsqueeze(-1)
        
        if local_texts is not None and len(local_texts) > 0 and local_texts[0]:
            text_embeddings = self.encode_local_texts(local_texts)
        else:
            text_embeddings = torch.zeros(B, N, 77, 512, device=boxes.device if boxes.is_cuda else 'cpu')
        
        text_embeddings = self.text_proj(text_embeddings)
        
        xyxy_embedding = self.fourier_embedder(boxes)
        
        if self.text_null is None or self.text_null.device != text_embeddings.device:
            self.text_null = self.null_text_feature.view(1, 1, -1).to(text_embeddings.device)
            self.xyxy_null = self.null_position_feature.view(1, 1, -1).to(xyxy_embedding.device)
        
        text_embeddings = text_embeddings * masks + (1 - masks) * self.text_null
        xyxy_embedding = xyxy_embedding * masks + (1 - masks) * self.xyxy_null
        
        fused = self.fusion_linears(torch.cat([text_embeddings, xyxy_embedding], dim=-1))
        
        if fused.shape[1] != B:
            fused = fused[:, :B, :]
        
        assert fused.shape == torch.Size([B, N, self.out_dim])
        
        if return_text_embeds:
            return fused, text_embeddings
        return fused

    def forward_compatible(self, text_embeddings, masks, boxes, txt_local=None):
        return self.forward(boxes, masks, txt_local)


class RBoxEncoderLocal(nn.Module):
    def __init__(self, in_dim, out_dim, text_encoder_name="openai/clip-vit-base-patch32", fourier_freqs=8, freeze_text_encoder=True):
        super().__init__()
        self.encoder = LocalBoxTextEncoder(in_dim, out_dim, text_encoder_name, fourier_freqs, freeze_text_encoder)
        self.in_dim = in_dim
        self.out_dim = out_dim
    
    def forward(self, text_embeddings, masks, boxes, txt_local=None):
        return self.encoder(boxes, masks, txt_local)


class GlobalLocalBoxTextEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, text_encoder_name="openai/clip-vit-base-patch32", fourier_freqs=8, freeze_text_encoder=True):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        self.local_encoder = LocalBoxTextEncoder(
            in_dim, out_dim, text_encoder_name, fourier_freqs, freeze_text_encoder
        )
        self.global_encoder = GlobalBoxEncoder(in_dim, out_dim, fourier_freqs)
        
    def forward(self, boxes, masks, global_text_embeds, local_texts):
        local_output = self.local_encoder(boxes, masks, local_texts)
        global_output = self.global_encoder(boxes, masks, global_text_embeds)
        
        return local_output, global_output


class GlobalBoxEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, fourier_freqs=8):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.fourier_embedder = FourierEmbedder(num_freqs=fourier_freqs)
        self.position_dim = fourier_freqs * 2 * 8

        self.linears = nn.Sequential(
            nn.Linear(self.in_dim + self.position_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim),
        )
        
        self.null_text_feature = nn.Parameter(torch.zeros([self.in_dim]))
        self.null_position_feature = nn.Parameter(torch.zeros([self.position_dim]))

    def forward(self, boxes, masks, text_embeddings):
        boxes = boxes[0]
        masks = masks[0]
        text_embeddings = text_embeddings[0]

        B, N, _ = boxes.shape 
        masks = masks.unsqueeze(-1)

        xyxy_embedding = self.fourier_embedder(boxes)

        text_null = self.null_text_feature.view(1, 1, -1)
        xyxy_null = self.null_position_feature.view(1, 1, -1)

        text_embeddings = text_embeddings * masks + (1 - masks) * text_null
        xyxy_embedding = xyxy_embedding * masks + (1 - masks) * xyxy_null

        objs = self.linears(torch.cat([text_embeddings, xyxy_embedding], dim=-1))
        return objs


class RBoxEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, fourier_freqs=8):
        super(RBoxEncoder, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim 

        self.fourier_embedder = FourierEmbedder(num_freqs=fourier_freqs)
        self.position_dim = fourier_freqs * 2 * 8

        self.linears = nn.Sequential(
            nn.Linear(self.in_dim + self.position_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim),
        )
        
        self.null_text_feature = torch.nn.Parameter(torch.zeros([self.in_dim]))
        self.null_position_feature = torch.nn.Parameter(torch.zeros([self.position_dim]))

    def forward(self, boxes, masks, text_embeddings):
        boxes = boxes[0]
        masks = masks[0]
        text_embeddings = text_embeddings[0]

        B, N, _ = boxes.shape 
        masks = masks.unsqueeze(-1)

        xyxy_embedding = self.fourier_embedder(boxes)

        text_null = self.null_text_feature.view(1, 1, -1)
        xyxy_null = self.null_position_feature.view(1, 1, -1)

        text_embeddings = text_embeddings * masks + (1 - masks) * text_null
        xyxy_embedding = xyxy_embedding * masks + (1 - masks) * xyxy_null

        objs = self.linears(torch.cat([text_embeddings, xyxy_embedding], dim=-1))
        assert objs.shape == torch.Size([B, N, self.out_dim])        
        return objs


class BoxEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, fourier_freqs=8):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim 

        self.fourier_embedder = FourierEmbedder(num_freqs=fourier_freqs)
        self.position_dim = fourier_freqs * 2 * 4

        self.linears = nn.Sequential(
            nn.Linear(self.in_dim + self.position_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim),
        )
        
        self.null_text_feature = torch.nn.Parameter(torch.zeros([self.in_dim]))
        self.null_position_feature = torch.nn.Parameter(torch.zeros([self.position_dim]))

    def forward(self, boxes, masks, text_embeddings):
        boxes=boxes[0]
        masks=masks[0]
        text_embeddings=text_embeddings[0]
        
        B, N, _ = boxes.shape 
        masks = masks.unsqueeze(-1)

        xyxy_embedding = self.fourier_embedder(boxes)

        text_null = self.null_text_feature.view(1, 1, -1)
        xyxy_null = self.null_position_feature.view(1, 1, -1)

        text_embeddings = text_embeddings * masks + (1 - masks) * text_null
        xyxy_embedding = xyxy_embedding * masks + (1 - masks) * xyxy_null

        objs = self.linears(torch.cat([text_embeddings, xyxy_embedding], dim=-1))
        return objs