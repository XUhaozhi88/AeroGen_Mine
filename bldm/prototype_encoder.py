"""
Visual Prototype Encoder: encodes prototype patches into embeddings.

Two encoding strategies:
  - PrototypeImageEncoder:   per-instance patch → 768-dim embedding
  - PrototypeLayoutEncoder:  paste patches onto canvas → feature map for LMA
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeImageEncoder(nn.Module):
    """
    Encode each prototype patch (128x128) into a 768-dim embedding.

    A lightweight CNN encoder. The output is concatenated with text + Fourier
    embeddings in RBoxEncoderWithPrototype.

    Architecture:
        Conv1: 3→64, stride 2
        Conv2: 64→128, stride 2
        Conv3: 128→256, stride 2
        Conv4: 256→512, stride 2
        GlobalAvgPool → 512
        Linear(512, 768) → 768
    """

    def __init__(self, input_size=128, embed_dim=768, in_channels=3):
        super().__init__()
        self.input_size = input_size
        self.embed_dim = embed_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, 2, 1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.GroupNorm(8, 256),
            nn.SiLU(),
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.GroupNorm(8, 512),
            nn.SiLU(),
        )

        # After 4x stride-2 downsampling: 128 → 8x8 feat map
        self.feat_size = input_size // 16  # = 8
        self.feat_dim = 512

        self.proj = nn.Sequential(
            nn.Linear(self.feat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        self.null_feature = nn.Parameter(torch.zeros(embed_dim))

    def forward(self, x):
        """
        Args:
            x: [B, C, H, W] normalized to [-1, 1]

        Returns:
            [B, embed_dim]
        """
        feat = self.encoder(x)                # [B, 512, 8, 8]
        feat = feat.flatten(2).mean(dim=-1)   # [B, 512] global avg pool
        out = self.proj(feat)                 # [B, 768]
        return out


class PrototypeLayoutEncoder(nn.Module):
    """
    Paste prototype patches onto a canvas via affine transforms,
    then encode the canvas into a feature map for LMA conditioning.

    More faithful to UAVGen's visual prototype layout image approach.
    """

    def __init__(self, canvas_size=64, embed_dim=320, patch_size=128):
        super().__init__()
        self.canvas_size = canvas_size
        self.embed_dim = embed_dim
        self.patch_size = patch_size

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.GroupNorm(8, 256),
            nn.SiLU(),
            nn.Conv2d(256, embed_dim, 4, 2, 1),  # → [B, embed_dim, 8, 8]
        )

        self.null_canvas = nn.Parameter(
            torch.zeros(1, embed_dim, canvas_size // 8, canvas_size // 8))

    def _paste_patches(self, prototype_patches, bboxes, masks, canvas_size_out):
        """
        Paste prototype patches onto a blank canvas at bbox positions.

        Args:
            prototype_patches: [B, N, 3, H, W] normalized to [-1, 1]
            bboxes: [B, N, 8] normalized coordinates (8-coord polygon)
            masks: [B, N] boolean valid mask
            canvas_size_out: int

        Returns:
            canvas: [B, 3, canvas_size_out, canvas_size_out]
        """
        B, N, C, H, W = prototype_patches.shape
        canvas = torch.zeros(B, C, canvas_size_out, canvas_size_out,
                             device=prototype_patches.device)

        for b in range(B):
            for n in range(N):
                if masks[b, n] == 0:
                    continue

                coords = bboxes[b, n].reshape(4, 2)  # [4, 2] normalized
                coords = coords * canvas_size_out      # scale to canvas

                x_min = int(coords[:, 0].min().item())
                y_min = int(coords[:, 1].min().item())
                x_max = int(coords[:, 0].max().item())
                y_max = int(coords[:, 1].max().item())

                w_box = max(x_max - x_min, 1)
                h_box = max(y_max - y_min, 1)

                patch_resized = F.interpolate(
                    prototype_patches[b, n].unsqueeze(0),
                    size=(h_box, w_box),
                    mode='bilinear',
                    align_corners=False,
                ).squeeze(0)  # [3, h_box, w_box]

                x_end = min(x_min + w_box, canvas_size_out)
                y_end = min(y_min + h_box, canvas_size_out)
                pw = x_end - x_min
                ph = y_end - y_min

                if pw > 0 and ph > 0:
                    canvas[b, :, y_min:y_end, x_min:x_end] = \
                        patch_resized[:, :ph, :pw]

        return canvas

    def forward(self, prototype_patches, bboxes, masks):
        """
        Args:
            prototype_patches: [B, N, 3, H_p, W_p]
            bboxes: [B, N, 8]
            masks: [B, N]

        Returns:
            [B, embed_dim, canvas_size//8, canvas_size//8]
        """
        canvas = self._paste_patches(
            prototype_patches, bboxes, masks, self.canvas_size)
        feat = self.encoder(canvas)  # [B, embed_dim, 8, 8]
        return feat
