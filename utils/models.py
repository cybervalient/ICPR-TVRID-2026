import torch
import torch.nn as nn
import torchvision.models as models
import lightning as L
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.nn as nn
from torchvision.models import resnet18
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
import torch
import torch.nn as nn
import torch
import torch.nn as nn

#-------------------------------------------------------
import torch
import torch.nn as nn
from torchvision import models

class DepthResNetEncoder2(nn.Module):
    """
    Codificador de profundidad basado en ResNet‑18.
    - Acepta entradas de 1 canal (profundidad) o 3 canales.
    - Soporta tensores 4D (B, C, H, W) y 5D (B, S, C, H, W).
    - Devuelve un vector de dimensión `embedding_size`.
    """

    def __init__(self,
                 embedding_size: int = 256,
                 pretrained: bool = True,
                 in_channels: int = 1):
        super().__init__()

        # -----------------------------------------------------------------
        # 1️⃣  Cargamos ResNet‑18 pre‑entrenado (o sin pesos)
        # -----------------------------------------------------------------
        backbone = models.resnet18(pretrained=pretrained)

        # -----------------------------------------------------------------
        # 2️⃣  Adaptamos la primera convolución al número de canales
        # -----------------------------------------------------------------
        if in_channels != 3:
            # En ResNet la primera capa es una Conv2d(3, 64, kernel=7, stride=2, padding=3)
            old_conv = backbone.conv1
            new_conv = nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            # Si usamos pesos pre‑entrenados, inicializamos el nuevo filtro
            # promediando los canales RGB.
            if pretrained:
                with torch.no_grad():
                    new_conv.weight[:] = old_conv.weight.mean(dim=1, keepdim=True)
            backbone.conv1 = new_conv

        # -----------------------------------------------------------------
        # 3️⃣  Quitamos la cabeza de clasificación (fc)
        # -----------------------------------------------------------------
        # ResNet‑18 termina con:
        #   backbone.avgpool  -> GlobalAvgPool
        #   backbone.fc       -> Linear(512, num_classes)
        # Queremos solo la parte convolucional hasta avgpool.
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # sin fc

        # -----------------------------------------------------------------
        # 4️⃣  Proyección final al tamaño de embedding deseado
        # -----------------------------------------------------------------
        self.proj = nn.Linear(512, embedding_size)   # 512 es el nº de canales de la última capa de ResNet‑18
        self.norm = nn.LayerNorm(embedding_size)     # opcional, estabiliza el embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, C, H, W)  o  (B, S, C, H, W)
        devuelve (B, embedding_size)
        """
        # -------------------------------------------------
        # Normalizamos la forma de entrada
        # -------------------------------------------------
        if x.dim() == 4:                 # (B, C, H, W)
            x = x.unsqueeze(1)           # (B, 1, C, H, W)

        B, S, C, H, W = x.shape          # noqa: E741

        # -------------------------------------------------
        # Fusionamos batch y secuencia → (B·S, C, H, W)
        # -------------------------------------------------
        x = x.view(B * S, C, H, W)

        # -------------------------------------------------
        # Pasamos por la columna ResNet (sin la fc)
        # -------------------------------------------------
        x = self.features(x)               # (B·S, 512, 1, 1)  (porque tiene avgpool al final)

        x = torch.flatten(x, 1)            # (B·S, 512)

        # -------------------------------------------------
        # Proyección al tamaño de embedding
        # -------------------------------------------------
        x = self.proj(x)                   # (B·S, embedding_size)
        x = self.norm(x)                  # opcional

        # -------------------------------------------------
        # Des‑apilamos la secuencia y agregamos (media)
        # -------------------------------------------------
        x = x.view(B, S, -1)               # (B, S, embedding_size)
        x = x.mean(dim=1)                  # (B, embedding_size)

        return x

class DepthMobileNetEncoder(nn.Module):
    def __init__(self,
                 embedding_size: int = 256,
                 pretrained: bool = True,
                 in_channels: int = 1):
        super().__init__()

        backbone = models.mobilenet_v2(pretrained=pretrained)

        # Adaptar primera capa a 1 canal
        if in_channels != 3:
            old_conv = backbone.features[0][0]   # MobileNetV2: ConvBNReLU
            new_conv = nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            if pretrained:
                with torch.no_grad():
                    new_conv.weight[:] = old_conv.weight.mean(dim=1, keepdim=True)
            backbone.features[0][0] = new_conv

        # MobileNetV2 termina con una capa de 1280 canales
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)      # (B, 1280, 1, 1)
        self.proj = nn.Linear(1280, embedding_size)
        self.norm = nn.LayerNorm(embedding_size)

    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(1)           # (B, 1, C, H, W)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)

        x = self.features(x)              # (B·S, 1280, h, w)
        x = self.pool(x).flatten(1)       # (B·S, 1280)
        x = self.proj(x)                  # (B·S, embedding)
        x = self.norm(x)

        x = x.view(B, S, -1).mean(dim=1)  # (B, embedding)
        return x
#-------------------------------------------------------
from torchvision.models import resnet18, ResNet18_Weights
#-------------------------------------------------------
class ResNetDepthEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        # Cargamos ResNet‑18 pre‑entrenado en ImageNet
        backbone = models.resnet18(pretrained=True)

        # Cambiamos la primera conv para aceptar 1 canal en vez de 3
        backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # Quitamos la capa fully‑connected y el pool final
        self.features = nn.Sequential(*list(backbone.children())[:-2])   # salida: (B·S, 512, H/32, W/32)

        # Global average pooling + proyección lineal
        self.pool = nn.AdaptiveAvgPool2d(1)   # (B·S, 512, 1, 1)
        self.fc   = nn.Linear(512, embedding_size)

    def forward(self, x):
        if x.dim() == 4:                 # (B, C, H, W)  → insertamos dim S=1
            x = x.unsqueeze(1)           # (B, 1, C, H, W)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)           # (B·S, 1, H, W)
        x = self.features(x)                # (B·S, 512, h, w)
        x = self.pool(x).flatten(1)         # (B·S, 512)
        x = self.fc(x)                      # (B·S, embedding)
        x = x.view(B, S, -1).mean(dim=1)    # (B, embedding)
        return x


# -------------------------------------------------
# IMPORTA `create_model` con fallback a torchvision
# -------------------------------------------------

# En cualquier archivo donde hagas:  from depthformer import DepthFormer
try:
    from depthformer import DepthFormer
except Exception as e:
    print("[WARN] DepthFormer no está disponible → usando fallback", e)

    import torch.nn as nn
    import torchvision.models as models

    class DepthFormer(nn.Module):
        """Implementación mínima compatible con la firma de DepthFormer."""
        def __init__(self,
                     pretrained=True,
                     embedding_size=768,
                     in_chans=1,
                     **kwargs):
            super().__init__()
            backbone = models.resnet18(pretrained=pretrained)

            # Adaptar a 1 canal de profundidad
            if in_chans != 3:
                old = backbone.conv1
                new = nn.Conv2d(in_chans,
                                old.out_channels,
                                kernel_size=old.kernel_size,
                                stride=old.stride,
                                padding=old.padding,
                                bias=False)
                if pretrained:
                    with torch.no_grad():
                        new.weight[:] = old.weight.mean(dim=1, keepdim=True)
                backbone.conv1 = new

            # Quitamos la cabeza de clasificación
            self.backbone = nn.Sequential(*list(backbone.children())[:-2])  # hasta layer4
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc   = nn.Linear(512, embedding_size)

        def forward(self, x):
            """
            x: (B, 1, H, W)    ← mapa de profundidad
            salida: (B, embedding_size)
            """
            x = self.backbone(x)            # (B, 512, h, w)
            x = self.pool(x).flatten(1)     # (B, 512)
            return self.fc(x)                # (B, embedding_size)


class DepthFormerEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        # depthformer exporta tanto encoder como decoder, usamos solo el encoder
        self.backbone = DepthFormer(pretrained=True).encoder   # devuelve (B·S, C, H', W')
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Linear(self.backbone.out_channels, embedding_size)

    def forward(self, x):
        if x.dim() == 4:                 # (B, C, H, W)  → insertamos dim S=1
           x = x.unsqueeze(1)           # (B, 1, C, H, W)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.backbone(x)
        x = self.pool(x).flatten(1)
        x = self.fc(x)
        return x.view(B, S, -1).mean(dim=1)
#------------------------------------------------------    
# utils/depth_vit_encoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F

def _build_vit_backbone(
    model_name: str = "vit_base_patch16_224",
    pretrained: bool = True,
    in_channels: int = 1,
):
    """
    Devuelve un backbone ViT y su dimensión de salida.
    Prioriza timm; si no está disponible recurre a torchvision.
    """
    # ------------------ timm ------------------
    try:
        import timm
        backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=in_channels,
            num_classes=0,
        )
        embed_dim = backbone.embed_dim
        return backbone, embed_dim
    except Exception:
        pass

    # --------------- torchvision ---------------
    try:
        import torchvision.models as models
        from torchvision.models.vision_transformer import VisionTransformer

        name_map = {
            "vit_base_patch16_224": "vit_b_16",
            "vit_small_patch16_224": "vit_s_16",
            "vit_large_patch16_224": "vit_l_16",
        }
        tv_name = name_map.get(model_name, "vit_b_16")
        vit: VisionTransformer = models.__dict__[tv_name](
            pretrained=pretrained,
            progress=True,
        )
        # Adaptar canal de entrada
        if in_channels != 3:
            old = vit.conv_proj
            new = nn.Conv2d(
                in_channels,
                old.out_channels,
                kernel_size=old.kernel_size,
                stride=old.stride,
                padding=old.padding,
                bias=False,
            )
            if pretrained:
                with torch.no_grad():
                    new.weight[:] = old.weight.mean(dim=1, keepdim=True)
            vit.conv_proj = new

        embed_dim = vit.hidden_dim

        class _Wrapper(nn.Module):
            def __init__(self, model: VisionTransformer):
                super().__init__()
                self.model = model

            def forward(self, x):
                # (B, C, H, W) → (B, N+1, D) ; token 0 es CLS
                out = self.model(x)
                return out[:, 0]               # solo el token CLS

        return _Wrapper(vit), embed_dim
    except Exception as e:
        raise ImportError(
            "No se encontró timm ni un ViT de torchvision compatible. "
            "Instala timm (`pip install timm`) o actualiza torchvision. "
            f"Detalle: {e}"
        ) from e


class DepthViTEncoder(nn.Module):
    """
    Encoder de profundidad basado en Vision‑Transformer.
    """
    def __init__(
        self,
        embedding_size: int = 256,
        vit_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        in_channels: int = 1,
    ):
        super().__init__()
        self.backbone, vit_dim = _build_vit_backbone(
            model_name=vit_name,
            pretrained=pretrained,
            in_channels=in_channels,
        )
        self.projector = nn.Linear(vit_dim, embedding_size)
        self.norm = nn.LayerNorm(embedding_size)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.num_features = 1
        self.embedding_layer = nn.Sequential(
            nn.Linear(self.num_features, vit_dim),
            nn.ReLU(inplace=True),
            nn.Linear(vit_dim, embedding_size),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, C, H, W) o (B, S, C, H, W)
        Devuelve (B, embedding_size)
        """
        if x.dim() == 4:          # (B, C, H, W) → añadimos dimensión de secuencia
            x = x.unsqueeze(1)    # (B, 1, C, H, W)

        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)          # (B·S, C, H, W)
        #feats = self.backbone(x)            # (B·S, vit_dim)
        feats = self.pool(x).flatten(1)           # (B·S, 1024)
        emb = self.embedding_layer(feats)      # (B·S, embedding_size)
        emb = emb.view(B, S, -1).mean(dim=1)   # (B, embedding_size)
        return emb       # media temporal → (B, embedding_size)
        return feats

#----------------------------------------------------------------------------
# Otros coddificadores
class SEResNetEncoder(nn.Module):
    def __init__(self,
                 embedding_size: int = 256,
                 pretrained: bool = True,
                 in_channels: int = 3):
        super().__init__()
        # -----------------------------------------------------------------
        # 1️⃣  Cargamos ResNet‑50 (sin pesos de clasificación)
        # -----------------------------------------------------------------
        backbone = models.resnet50(pretrained=pretrained)

        # -----------------------------------------------------------------
        # 2️⃣  Añadimos Squeeze‑Excitation a cada bloque (opcional, torchvision ya lo trae en `models.resnet50`)
        #     – Si quisieras un SE explícito, podrías usar `timm` o implementarlo manualmente.
        # -----------------------------------------------------------------
        # (En torchvision, ResNet‑50 no tiene SE por defecto; usamos `models.resnet50` normal.
        #  Para SE, recomiendo `timm.create_model('seresnet50', ...)`.)

        # -----------------------------------------------------------------
        # 3️⃣  Adaptamos la primera conv al número de canales
        # -----------------------------------------------------------------
        if in_channels != 3:
            old = backbone.conv1
            backbone.conv1 = nn.Conv2d(
                in_channels,
                old.out_channels,
                kernel_size=old.kernel_size,
                stride=old.stride,
                padding=old.padding,
                bias=False,
            )
            if pretrained:
                with torch.no_grad():
                    backbone.conv1.weight[:] = old.weight.mean(dim=1, keepdim=True)

        # -----------------------------------------------------------------
        # 4️⃣  Extraemos las capas convolucionales (sin fc)
        # -----------------------------------------------------------------
        self.features = nn.Sequential(*list(backbone.children())[:-2])  # hasta layer4, sin avgpool ni fc
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(2048, embedding_size)   # ResNet‑50 tiene 2048 canales finales
        self.norm = nn.LayerNorm(embedding_size)
        
        self.num_features = 2048
        self.embedding_layer = nn.Sequential(
            nn.Linear(self.num_features, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, embedding_size),
            nn.ReLU(inplace=True),
        )
        
    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(1)                # (B, 1, C, H, W)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)

        x = self.features(x)                  # (B·S, 2048, h, w)
        feats = self.pool(x).flatten(1)           # (B·S, 1024)
        emb = self.embedding_layer(feats)      # (B·S, embedding_size)
        emb = emb.view(B, S, -1).mean(dim=1)   # (B, embedding_size)
        return emb

class RegNetEncoder(nn.Module):
    def __init__(self,
                 embedding_size: int = 256,
                 pretrained: bool = True,
                 in_channels: int = 1):
        super().__init__()
        backbone = regnet_y_400mf(pretrained=pretrained)

        # Adaptamos la primera conv
        if in_channels != 3:
            old = backbone.stem[0]
            backbone.stem[0] = nn.Conv2d(
                in_channels,
                old.out_channels,
                kernel_size=old.kernel_size,
                stride=old.stride,
                padding=old.padding,
                bias=False,
            )
            if pretrained:
                with torch.no_grad():
                    backbone.stem[0].weight[:] = old.weight.mean(dim=1, keepdim=True)

        # Extraemos las capas convolucionales
        self.features = nn.Sequential(backbone.stem, backbone.trunk_output)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(440, embedding_size)   # RegNetY‑400MF termina con 440 canales
        self.norm = nn.LayerNorm(embedding_size)

    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)

        x = self.features(x)                  # (B·S, 440, h, w)
        x = self.pool(x).flatten(1)           # (B·S, 440)
        x = self.proj(x)                      # (B·S, embedding)
        x = self.norm(x)

        x = x.view(B, S, -1).mean(dim=1)      # (B, embedding)
        return x

from torchvision.models import densenet121

class DenseNetEncoder(nn.Module):
    def __init__(self,
                 embedding_size: int = 256,
                 pretrained: bool = True,
                 in_channels: int = 1):
        super().__init__()
        backbone = densenet121(pretrained=pretrained)

        # Adaptar primera conv
        if in_channels != 3:
            old = backbone.features.conv0
            backbone.features.conv0 = nn.Conv2d(
                in_channels,
                old.out_channels,
                kernel_size=old.kernel_size,
                stride=old.stride,
                padding=old.padding,
                bias=False,
            )
            if pretrained:
                with torch.no_grad():
                    backbone.features.conv0.weight[:] = old.weight.mean(dim=1, keepdim=True)

        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(1024, embedding_size)   # DenseNet‑121 termina con 1024 canales
        self.norm = nn.LayerNorm(embedding_size)
        
        self.num_features = 1024
        self.embedding_layer = nn.Sequential(
            nn.Linear(self.num_features, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, embedding_size),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)

        x = self.features(x)                  # (B·S, 1024, h, w)
        feats = self.pool(x).flatten(1)           # (B·S, 1024)
        emb = self.embedding_layer(feats)      # (B·S, embedding_size)
        emb = emb.view(B, S, -1).mean(dim=1)   # (B, embedding_size)
        return emb

from torchvision.models import mobilenet_v3_large

class MobileNetV3Encoder(nn.Module):
    def __init__(self,
                 embedding_size: int = 256,
                 pretrained: bool = True,
                 in_channels: int = 1):
        super().__init__()
        backbone = mobilenet_v3_large(pretrained=pretrained)

        # Adaptar primera capa
        if in_channels != 3:
            old = backbone.features[0][0]
            backbone.features[0][0] = nn.Conv2d(
                in_channels,
                old.out_channels,
                kernel_size=old.kernel_size,
                stride=old.stride,
                padding=old.padding,
                bias=False,
            )
            if pretrained:
                with torch.no_grad():
                    backbone.features[0][0].weight[:] = old.weight.mean(dim=1, keepdim=True)

        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(960, embedding_size)   # MobileNetV3‑Large termina con 960 canales
        self.norm = nn.LayerNorm(embedding_size)
        # -----------------------------------------------------------------
        # Capa de proyección al tamaño de embedding
        # -----------------------------------------------------------------
        self.num_features = 960 
        self.embedding_layer = nn.Sequential(
            nn.Linear(self.num_features, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, embedding_size),
            nn.ReLU(inplace=True),
        )
        
    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)

        x = self.features(x)                  # (B·S, 960, h, w)
        feats = self.pool(x).flatten(1)           # (B·S, 960)
        emb = self.embedding_layer(feats)      # (B·S, embedding_size)
        emb = emb.view(B, S, -1).mean(dim=1)   # (B, embedding_size)
        return emb

class RGBResNet50Encoder(nn.Module):
    def __init__(self, embedding_size: int, layers_not_frozen: int = 4):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        last_hidden = backbone.fc.in_features   # 2048

        # -----------------------------------------------------------------
        # Extraemos todas las capas excepto la fc final
        # -----------------------------------------------------------------
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])

        # -----------------------------------------------------------------
        # Capa de proyección al tamaño de embedding
        # -----------------------------------------------------------------
        self.embedding_layer = nn.Sequential(
            nn.Linear(last_hidden, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, embedding_size),
            nn.ReLU(inplace=True),
        )

        self._freeze_feature_extractor(layers_not_frozen)

    def _freeze_feature_extractor(self, layers_not_frozen: int):
        """Congela todas las capas excepto las últimas `layers_not_frozen`."""
        layers = list(self.feature_extractor.children())
        to_freeze = layers[:-layers_not_frozen] if layers_not_frozen > 0 else layers
        for layer in to_freeze:
            for p in layer.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # -------------------------------------------------
        # Normalizamos la forma de entrada (B,S,C,H,W) o (B,C,H,W)
        # -------------------------------------------------
        if x.dim() == 4:                 # (B, C, H, W)
            x = x.unsqueeze(1)           # (B, 1, C, H, W)

        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)       # (B·S, C, H, W)

        feats = self.feature_extractor(x)   # (B·S, 2048, 1, 1)
        feats = feats.view(feats.size(0), -1)   # (B·S, 2048)

        emb = self.embedding_layer(feats)      # (B·S, embedding_size)
        emb = emb.view(B, S, -1).mean(dim=1)   # (B, embedding_size)

        return emb


from torchvision.models import regnet_y_400mf

class RGBRegNetEncoder(nn.Module):
    def __init__(self,
                 embedding_size: int,
                 layers_not_frozen: int = 4):
        super().__init__()
        backbone = regnet_y_400mf(weights='DEFAULT')
        self.feature_extractor = nn.Sequential(backbone.stem, backbone.trunk_output)
        self.num_features = 440   # 440

        self.embedding_layer = nn.Sequential(
            nn.Linear(self.num_features, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, embedding_size),
            nn.ReLU(inplace=True),
        )

        self._freeze_feature_extractor(layers_not_frozen)

    def _freeze_feature_extractor(self, layers_not_frozen: int):
        """Congela todo excepto los últimos `layers_not_frozen` bloques."""
        # En RegNet, los bloques están dentro de trunk_output
        blocks = list(self.feature_extractor[1].children())   # trunk_output
        to_freeze = blocks[:-layers_not_frozen] if layers_not_frozen > 0 else blocks
        for block in to_freeze:
            for p in block.parameters():
                p.requires_grad = False

    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)

        feats = self.feature_extractor(x)       # (B·S, 440, h, w)
        feats = feats.mean(dim=[2, 3])          # global avg pool → (B·S, 440)

        emb = self.embedding_layer(feats)       # (B·S, embedding_size)
        emb = emb.view(B, S, -1).mean(dim=1)    # (B, embedding_size)

        return emb  


from torchvision.models import densenet121

class RGBDenseNetEncoder(nn.Module):
    def __init__(self,
                 embedding_size: int,
                 layers_not_frozen: int = 4):
        super().__init__()
        backbone = densenet121(weights='DEFAULT')
        self.feature_extractor = backbone.features
        self.num_features = backbone.features.norm5.num_features   # 1024

        self.embedding_layer = nn.Sequential(
            nn.Linear(self.num_features, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, embedding_size),
            nn.ReLU(inplace=True),
        )

        self._freeze_feature_extractor(layers_not_frozen)

    def _freeze_feature_extractor(self, layers_not_frozen: int):
        """Congela todos los *dense blocks* excepto los últimos `layers_not_frozen`."""
        # DenseNet tiene `denseblock1`, `denseblock2`, `denseblock3`, `denseblock4`
        blocks = list(self.feature_extractor.children())
        to_freeze = blocks[:-layers_not_frozen] if layers_not_frozen > 0 else blocks
        for block in to_freeze:
            for p in block.parameters():
                p.requires_grad = False

    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)

        feats = self.feature_extractor(x)       # (B·S, 1024, h, w)
        feats = feats.mean(dim=[2, 3])          # global avg pool → (B·S, 1024)

        emb = self.embedding_layer(feats)       # (B·S, embedding_size)
        emb = emb.view(B, S, -1).mean(dim=1)    # (B, embedding_size)

        return emb
#------------------------------------------------------
class ResNetFamilyEncoder(nn.Module):
    def __init__(self, variant: str, embedding_size: int, input_channels: int = 3):
        super().__init__()
        # Mapeo de variantes
        models_map = {
            '18': models.resnet18, '34': models.resnet34,
            '101': models.resnet101, '152': models.resnet152
        }
        
        base_model = models_map[variant](weights='DEFAULT')
        last_hidden = base_model.fc.in_features
        
        # Extractor (sin capa FC)
        self.feature_extractor = nn.Sequential(*list(base_model.children())[:-1])
        
        if input_channels != 3:
            self.feature_extractor[0] = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)

        self.embedding_layer = nn.Sequential(
            nn.Linear(last_hidden, 1024),
            nn.ReLU(),
            nn.Linear(1024, embedding_size)
        )

    def forward(self, x):
        x = _ensure_sequence(x)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        feats = self.feature_extractor(x).view(B * S, -1)
        return self.embedding_layer(feats).view(B, S, -1).mean(dim=1)
#------------------------------------------------------
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

class ImprovedConvNeXtEncoder(nn.Module):
    def __init__(self, embedding_size=512):
        super().__init__()
        # Usamos ConvNeXt Tiny como base potente y eficiente
        base_model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        
        # Extraemos el extractor de características
        self.features = base_model.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Capa de normalización y embedding mejorado
        self.norm = nn.LayerNorm(768, eps=1e-6) 
        self.fc = nn.Sequential(
            nn.Linear(768, 1024),
            nn.GELU(), # Usamos GELU para seguir el estándar ConvNeXt/ViT
            nn.Linear(1024, embedding_size)
        )

    def forward(self, x):
        x = _ensure_sequence(x)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.norm(x)
        
        emb = self.fc(x)
        return emb.view(B, S, -1).mean(dim=1)
#-------------------------------------------------------
class LeNetTVRID(nn.Module):
    def __init__(self, embedding_size: int, input_channels: int = 1):
        super().__init__()
        # Arquitectura clásica de 5 capas
        self.conv1 = nn.Conv2d(input_channels, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        
        # Capas densas (Adaptadas para el embedding de Re-ID)
        # Asumiendo entrada de 32x32, tras convs queda 5x5x16 = 400
        self.fc1 = nn.Linear(44944, 120)
        self.fc2 = nn.Linear(120, 84)
        self.embedding_layer = nn.Linear(84, embedding_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _ensure_sequence(x)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        emb = self.embedding_layer(x)
        return emb.view(B, S, -1).mean(dim=1)
#-------------------------------------------------------
class VGGEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        vgg16 = models.vgg16(weights='DEFAULT')
        # VGG entrega 512 * 7 * 7 = 25088 antes de las capas densas
        self.features = vgg16.features
        self.avgpool = vgg16.avgpool
        self.fc = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Linear(4096, embedding_size)
        )

    def forward(self, x):
        x = _ensure_sequence(x); B, S, C, H, W = x.shape
        x = self.features(x.view(B*S, C, H, W))
        x = self.avgpool(x).view(B*S, -1)
        return self.fc(x).view(B, S, -1).mean(dim=1)
#------------------------------------------------------
class GLVP3Encoder(nn.Module):
    """Específica para Depth en TVRID: Extrae rasgos globales y locales (partes del cuerpo)"""
    def __init__(self, embedding_size: int):
        super().__init__()
        self.backbone = models.resnet18(weights='DEFAULT')
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False) # Rama Depth
        
        # Pooling local para capturar cabeza, torso y piernas por separado
        self.local_pool = nn.AdaptiveAvgPool2d((3, 1)) # 3 regiones verticales

    def forward(self, x):
        # ... lógica de secuencia ...
        feats = self.backbone.layer4(self.backbone.layer3(self.backbone.layer2(self.backbone.layer1(self.backbone.conv1(x)))))
        global_f = nn.AdaptiveAvgPool2d(1)(feats).view(feats.size(0), -1)
        local_f = self.local_pool(feats).view(feats.size(0), -1)
        
        # Fusión GLVP: Global + Local
        combined = torch.cat([global_f, local_f], dim=1)
        return nn.Linear(combined.size(1), embedding_size)(combined)
#---------------------------------------------------------------------------
class DepthEnhancedMultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim debe ser divisible por num_heads"

        # Proyecciones lineales para Q, K, V
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        
        # Extractor de características de profundidad para el sesgo (Bias)
        self.depth_bias_conv = nn.Sequential(
            nn.Conv2d(1, num_heads, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_heads),
            nn.ReLU()
        )
        
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, rgb_feats, depth_map):
        """
        rgb_feats: (B, N, C) donde N es el número de patches/píxeles
        depth_map: (B, 1, H, W) mapa de profundidad original
        """
        B, N, C = rgb_feats.shape
        
        # 1. Generar Q, K, V desde los rasgos RGB
        q = self.q_proj(rgb_feats).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(rgb_feats).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(rgb_feats).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # 2. Calcular Scaled Dot-Product Attention
        scaling = self.head_dim ** -0.5
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scaling

        # 3. Inyectar el DEPTH ENHANCEMENT
        # Extraemos rasgos del mapa de profundidad y los adaptamos al tamaño de la matriz de atención
        # El bias de profundidad ayuda a resaltar la geometría del cuerpo (Top-View)
        depth_bias = self.depth_bias_conv(depth_map) # (B, num_heads, H, W)
        depth_bias = F.adaptive_avg_pool2d(depth_bias, (N, N)) # Ajustar a la matriz de atención
        
        # Sumamos el sesgo de profundidad a los pesos de atención
        attn_weights = attn_weights + depth_bias

        # 4. Softmax y salida
        attn_probs = F.softmax(attn_weights, dim=-1)
        out = torch.matmul(attn_probs, v)
        
        out = out.transpose(1, 2).contiguous().view(B, N, C)
        return self.out_proj(out)
#----------------------------------------------------------------------------
class AttributeAttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 8, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 8, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.attention(x)

class AANetTVRID(nn.Module):
    def __init__(self, embedding_size: int, num_attributes: int = 10):
        super().__init__()
        # Usamos ResNet18 como backbone para extraer mapas de características
        resnet = models.resnet18(weights='DEFAULT')
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        
        # Rama de Atención de Atributos
        self.attn_block = AttributeAttentionBlock(512)
        
        # Rama Global
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Capa final que fusiona Atributos + Global
        self.fc = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _ensure_sequence(x)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        
        # Extraer mapa de características (B*S, 512, H', W')
        features = self.backbone(x)
        
        # Aplicar Atención de Atributos
        attn_features = self.attn_block(features)
        
        # Pooling global
        pooled = self.global_pool(attn_features).view(B * S, -1)
        
        # Generar embedding
        emb = self.fc(pooled)
        return emb.view(B, S, -1).mean(dim=1)
#----------------------------------------------------------------------------
class AlexNetEncoder(nn.Module):
    def __init__(self, input_channels=3, embedding_size=512):
        super().__init__()
        alexnet = models.alexnet(pretrained=True)
        
        # Extraemos el 'features' y el 'avgpool'
        self.feature_extractor = alexnet.features
        self.avgpool = alexnet.avgpool
        
        # AlexNet tiene una salida de 256*6*6 antes de las capas densas
        # Después del avgpool (6x6) y flattened, son 256 * 6 * 6 = 9216
        # La primera capa dense de AlexNet tiene 4096 neuronas, la usamos como base
        self.fc = nn.Sequential(
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, embedding_size) # Tu capa final de embedding
        )

        if input_channels != 3:
            # Modificar la primera capa para 1 canal
            self.feature_extractor[0] = nn.Conv2d(input_channels, 64, kernel_size=11, stride=4, padding=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _ensure_sequence(x)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        
        feats = self.feature_extractor(x)
        feats = self.avgpool(feats)
        feats = feats.view(feats.size(0), -1) # Aplanar
        
        emb = self.fc(feats)
        return emb.view(B, S, -1).mean(dim=1) # Promediar secuencia
#------------------------------------------------------
import torch
import torch.nn as nn

def conv_batch(in_num, out_num, kernel_size=3, padding=1, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_num, out_num, kernel_size, stride, padding, bias=False),
        nn.BatchNorm2d(out_num),
        nn.SiLU() # YOLOv7 usa SiLU (Swish) por defecto
    )

class E_ELAN_Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        half = out_channels // 2
        self.c1 = conv_batch(in_channels, out_channels, 1, 0)
        self.c2 = conv_batch(in_channels, out_channels, 1, 0)
        self.c3 = conv_batch(out_channels, half, 3, 1)
        self.c4 = conv_batch(half, half, 3, 1)
        self.c5 = conv_batch(half, half, 3, 1)
        self.c6 = conv_batch(half, half, 3, 1)

    def forward(self, x):
        x1 = self.c1(x)
        x2 = self.c2(x)
        x3 = self.c3(x2)
        x4 = self.c4(x3)
        x5 = self.c5(x4)
        x6 = self.c6(x5)
        # Concatenación tipo YOLOv7
        return torch.cat([x1, x2, x3, x5], dim=1)

class YOLOv7Encoder(nn.Module):
    def __init__(self, input_channels=3, embedding_size=512):
        super().__init__()
        # Stem inicial
        self.stem = nn.Sequential(
            conv_batch(input_channels, 32, 3, 1),
            conv_batch(32, 64, 3, 1, stride=2),
            conv_batch(64, 64, 3, 1)
        )
        
        # Etapas de E-ELAN (Simplificadas para Re-ID)
        self.stage1 = E_ELAN_Block(64, 64)
        self.down1 = conv_batch(192, 128, 3, 1, stride=2) # Concat de stage1 da 256
        self.stage2 = E_ELAN_Block(128, 128)
        
        # Pooling global para colapsar dimensiones espaciales
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(384, embedding_size) # 512 canales tras concatenar stage2

    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(1)
        x = _ensure_sequence(x)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        
        x = self.avgpool(x).view(B * S, -1)
        emb = self.fc(x)
        return emb.view(B, S, -1).mean(dim=1)
#------------------------------------------------------
from torchvision.models.video import r3d_18 # Opcional si usas secuencias

class DarknetBlock(nn.Module):
    # Implementación simplificada del bloque residual de YOLOv3
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels , 1)
        self.conv2 = nn.Conv2d(in_channels , in_channels, 3, padding=1)
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.LeakyReLU(0.1)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn(self.conv1(x)))
        out = self.relu(self.bn(self.conv2(out)))
        return out + residual

class YOLOv3Encoder(nn.Module):
    def __init__(self, input_channels=3, embedding_size=512):
        super().__init__()
        # Stem inicial de YOLOv3
        self.conv_init = nn.Sequential(
            nn.Conv2d(input_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1)
        )
        
        # Simplificación de Darknet-53 (Capas profundas)
        self.res_layers = nn.Sequential(
            DarknetBlock(64),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            #DarknetBlock(128),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            # Aquí YOLOv3 extraería características para Re-ID
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, embedding_size)
        )

    def forward(self, x):
        x = _ensure_sequence(x)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        
        feats = self.conv_init(x)
        feats = self.res_layers(feats)
        feats = self.avgpool(feats).view(feats.size(0), -1)
        
        emb = self.fc(feats)
        return emb.view(B, S, -1).mean(dim=1)
#------------------------------------------------------
import torch
import torch.nn as nn

def conv_silu(in_c, out_c, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, s, p, bias=False),
        nn.BatchNorm2d(out_c),
        nn.SiLU()
    )

class Bottleneck(nn.Module):
    def __init__(self, c, shortcut=True):
        super().__init__()
        self.cv1 = conv_silu(c, c, k=3, s=1, p=1)
        self.cv2 = conv_silu(c, c, k=3, s=1, p=1)
        self.add = shortcut

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class C2f(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False):
        super().__init__()
        self.c = c2 // 2
        self.cv1 = conv_silu(c1, c2, 1, 1, 0)
        self.cv2 = conv_silu((2 + n) * self.c, c2, 1)  # n es el número de bottlenecks
        self.m = nn.ModuleList(Bottleneck(self.c, shortcut) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class YOLOv8Encoder(nn.Module):
    def __init__(self, input_channels=3, embedding_size=512):
        super().__init__()
        # Stem: Primera reducción espacial
        self.stem = conv_silu(input_channels, 32, k=3, s=2, p=1) 
        
        # Etapas principales (Backbone simplificado)
        self.stage1 = C2f(32, 64, n=1)
        self.down1 = conv_silu(64, 128, k=3, s=2, p=1)
        self.stage2 = C2f(128, 128, n=2)
        self.down2 = conv_silu(128, 256, k=3, s=2, p=1)
        self.stage3 = C2f(256, 256, n=2)
        
        # Cabeza de Re-ID
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, embedding_size)

    def forward(self, x):
        # Manejo de secuencia (B, S, C, H, W) -> (B*S, C, H, W)
        if x.ndim == 5:
            B, S, C, H, W = x.shape
            x = x.view(B * S, C, H, W)
        else:
            B, S = x.shape[0], 1

        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        
        x = self.avgpool(x).view(x.size(0), -1)
        emb = self.fc(x)
        
        # Restaurar dimensión de secuencia y promediar
        return emb.view(B, S, -1).mean(dim=1)       
#------------------------------------------------------
#Familia de Yolo:
class RGBCSPYOLOEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        # Stem: Convolución inicial para 3 canales
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU()
        )
        # Etapas CSP (Simulando C3/C2f de YOLOv5/v8)
        self.stage1 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU()
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.SiLU()
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.pool(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class DepthCSPYOLOEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        # Stem adaptado a 1 canal (Depth)
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU()
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU()
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.stem(x)
        x = self.stage1(x)
        x = self.pool(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)


class RGBELANYOLOEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        # Arquitectura de agregación tipo YOLOv7
        self.conv1 = nn.Conv2d(3, 32, 3, 2, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 2, 1)
        # Bloque ELAN (E-ELAN simplificado)
        self.elan = nn.ModuleList([
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.Conv2d(64, 64, 3, 1, 1)
        ])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, embedding_size) # Concatenación de ramas ELAN
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.conv2(self.conv1(x))
        # Lógica de agregación
        feat1 = self.elan[0](x)
        feat2 = self.elan[1](feat1)
        out = torch.cat([feat1, feat2], dim=1)
        out = self.pool(out)
        out = self.encoder(out)
        return out.view(B, S, -1).mean(dim=1)

class DepthELANYOLOEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 2, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 2, 1)
        self.elan_d = nn.Conv2d(64, 64, 3, 1, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.conv2(self.conv1(x))
        x = self.elan_d(x)
        x = self.pool(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class RGBDarknetEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        # Estructura clásica de bloques residuales Darknet
        self.layer1 = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.LeakyReLU(0.1))
        self.layer2 = nn.Sequential(nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.1))
        self.res_block = nn.Sequential(
            nn.Conv2d(64, 32, 1),
            nn.Conv2d(32, 64, 3, padding=1)
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(64, embedding_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.layer2(self.layer1(x))
        x = x + self.res_block(x) # Residual connection
        x = self.pool(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)


class DepthDarknetEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.layer1 = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.LeakyReLU(0.1))
        self.layer2 = nn.Sequential(nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.1))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(64, embedding_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.layer2(self.layer1(x))
        x = self.pool(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

#------------------------------------------------------
# Yolo v8 al Yolo v11
class RGBYOLOv8Encoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.SiLU()
        )
        self.c2f = nn.Sequential(
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(128, 256, 3, 2, 1),
            nn.SiLU()
        )
        self.encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.c2f(self.stem(x))
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class DepthYOLOv8Encoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.SiLU()
        )
        self.c2f = nn.Sequential(
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.SiLU()
        )
        self.encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.c2f(self.stem(x))
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class RGBYOLOv9Encoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, 2, 1)
        self.gelan = nn.Sequential(
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(128, 512, 3, 2, 1),
            nn.SiLU()
        )
        self.encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.gelan(self.stem(x))
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class DepthYOLOv9Encoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.stem = nn.Conv2d(1, 64, 3, 2, 1)
        self.gelan = nn.Sequential(
            nn.Conv2d(64, 256, 3, 2, 1),
            nn.SiLU()
        )
        self.encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.gelan(self.stem(x))
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class RGBYOLOv10Encoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        # Bloque SCDown (Spatial-Channel Downsampling)
        self.down = nn.Sequential(
            nn.Conv2d(3, 64, 3, 2, 1),
            nn.Conv2d(64, 64, 3, 1, 1, groups=64),
            nn.Conv2d(64, 128, 1, 1, 0),
            nn.SiLU()
        )
        self.encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.down(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class DepthYOLOv10Encoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(1, 64, 3, 2, 1),
            nn.Conv2d(64, 128, 1, 1, 0),
            nn.SiLU()
        )
        self.encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.down(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class RGBYOLOv11Encoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.c3k2 = nn.Sequential(
            nn.Conv2d(3, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 256, 3, 2, 1),
            nn.SiLU()
        )
        self.encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.c3k2(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class DepthYOLOv11Encoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.c3k2 = nn.Sequential(
            nn.Conv2d(1, 128, 3, 2, 1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(128, embedding_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.c3k2(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class RGBYOLOv12Encoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 128, 3, 2, 1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.Conv2d(128, 512, 3, 2, 1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.backbone(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class DepthYOLOv12Encoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 128, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(128, 512, 3, 2, 1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(512, embedding_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.backbone(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

#-----------------------------------------------------
class RGBSingRestSoftmax(nn.Module):
    def __init__(self, num_classes: int, embedding_size: int, label_smoothing: float = 0.1):
        super().__init__()
        # Módulo de Restauración Singular para RGB
        self.restoration = nn.Sequential(
            nn.Linear(embedding_size, embedding_size // 8),
            nn.ReLU(),
            nn.Linear(embedding_size // 8, embedding_size),
            nn.Sigmoid()
        )
        self.classifier = nn.Linear(embedding_size, num_classes)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, rgb_embedding: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Calcula la pérdida Softmax sobre características RGB restauradas.
        """
        # Limpieza de señales cromáticas ruidosas
        gate = self.restoration(rgb_embedding)
        restored_rgb = rgb_embedding * gate
        
        logits = self.classifier(restored_rgb)
        return self.criterion(logits, targets)

class DepthSingRestSoftmax(nn.Module):
    def __init__(self, num_classes: int, embedding_size: int, label_smoothing: float = 0.1):
        super().__init__()
        # Módulo de Restauración Singular para Depth (más agresivo)
        self.restoration = nn.Sequential(
            nn.Linear(embedding_size, embedding_size // 4),
            nn.LeakyReLU(0.1),
            nn.Linear(embedding_size // 4, embedding_size),
            nn.Sigmoid()
        )
        self.classifier = nn.Linear(embedding_size, num_classes)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, depth_embedding: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Calcula la pérdida Softmax sobre características de profundidad restauradas.
        """
        # Resalte de rasgos estructurales (cabeza, hombros, altura)
        gate = self.restoration(depth_embedding)
        restored_depth = depth_embedding * gate
        
        logits = self.classifier(restored_depth)
        return self.criterion(logits, targets)

# --- MÉTODO SING_REST (Módulo de Restauración de Características) ---
class SingRestBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        # Restaura la señal relevante mediante una puerta de atención singular
        self.gate = nn.Sequential(
            nn.Linear(channels, channels // 16),
            nn.ReLU(),
            nn.Linear(channels // 16, channels),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, Channels] (Embedding fusionado)
        attention = self.gate(x)
        return x * attention # "Restaura" y resalta los rasgos dominantes

# --- IMPLEMENTACIÓN DE SOFTMAX LOSS PARA TVRID ---
class SoftmaxLoss(nn.Module):
    def __init__(self, num_classes: int, embedding_size: int, label_smoothing: float = 0.1):
        super().__init__()
        # El método Sing_Rest se aplica como un pre-procesamiento al clasificador
        self.restoration = SingRestBlock(embedding_size)
        self.classifier = nn.Linear(embedding_size, num_classes)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, embedding: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embedding: Vector fusionado del backbone YOLO [B, embedding_size].
            targets: IDs de las identidades [B].
        """
        # 1. Aplicar Sing_Rest para limpiar el vector de identidad
        restored_feat = self.restoration(embedding)
        
        # 2. Proyectar al espacio de clases (Logits)
        logits = self.classifier(restored_feat)
        
        # 3. Calcular Softmax Cross-Entropy
        return self.criterion(logits, targets)

# --- FUNCIÓN DE UTILIDAD ---
def _ensure_sequence(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 4:
        return x.unsqueeze(1)  # B,1,C,H,W
    if x.ndim == 5:
        return x
    raise ValueError(f"Unsupported input shape {x.shape}")

class HUST_PartModule(nn.Module):
    def __init__(self, in_channels: int, num_parts: int = 4, embedding_size: int = 512):
        super().__init__()
        self.num_parts = num_parts
        
        # Reducción de dimensionalidad por cada parte (Franja horizontal)
        self.part_linear = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_channels, embedding_size // num_parts),
                nn.BatchNorm1d(embedding_size // num_parts),
                nn.ReLU()
            ) for _ in range(num_parts)
        ])
        
        # Vector de identidad global unificado
        self.global_feat = nn.Linear(in_channels, embedding_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: Mapa de características [B*S, C, H, W] proveniente de YOLO
        B_S, C, H, W = x.shape
        
        # 1. Particionamiento Horizontal (HUST-style)
        # Dividimos el mapa H x W en 'n' franjas
        part_features = []
        h_step = H // self.num_parts
        
        for i in range(self.num_parts):
            # Pooling local por franja
            part = x[:, :, i*h_step : (i+1)*h_step, :]
            part_pooled = F.adaptive_avg_pool2d(part, (1, 1)).view(B_S, -1)
            # Proyectar parte
            part_features.append(self.part_linear[i](part_pooled))
        
        # 2. Concatenación de partes (Diversidad Local)
        local_emb = torch.cat(part_features, dim=1) # [B*S, embedding_size]
        
        # 3. Suma con Global Pooling para robustez
        global_emb = F.adaptive_avg_pool2d(x, (1, 1)).view(B_S, -1)
        global_emb = self.global_feat(global_emb)
        
        return local_emb + global_emb # Fusión HUST

class RGB_HUST_Classifier(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 2048, embedding_size: int = 512):
        super().__init__()
        # HUST_PartModule divide el mapa espacial en franjas
        self.hust_module = HUST_PartModule(in_channels, num_parts=4, embedding_size=embedding_size)
        self.classifier = nn.Linear(embedding_size, num_classes)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(self, x: torch.Tensor, targets: torch.Tensor = None):
        # x suele venir como (B, S, C, H, W) desde el Encoder
        # Si el encoder ya hizo el colapso temporal, B_S = B
        if x.dim() == 5:
            B, S, C, H, W = x.shape
            x = x.view(B * S, C, H, W)
        else:
            B = x.size(0)
            S = 1

        # 1. Obtener embedding basado en partes horizontales
        embedding = self.hust_module(x) # Salida: [B*S, embedding_size]
        
        # 2. Colapso temporal (Promedio de la secuencia)
        embedding = embedding.view(B, S, -1).mean(dim=1)
        
        # 3. Clasificación / Inferencia
        logits = self.classifier(embedding)
        
        if targets is not None:
            return logits, self.criterion(logits, targets)
        
        # Importante: Normalizar para Re-ID en inferencia
        return F.normalize(embedding, p=2, dim=1)

class Depth_HUST_Classifier(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 512, embedding_size: int = 512):
        super().__init__()
        # Para Depth usamos 2 partes (superior/inferior) por la simplicidad de la silueta
        self.hust_module = HUST_PartModule(in_channels, num_parts=2, embedding_size=embedding_size)
        self.classifier = nn.Linear(embedding_size, num_classes)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(self, x: torch.Tensor, targets: torch.Tensor = None):
        if x.dim() == 5:
            B, S, C, H, W = x.shape
            x = x.view(B * S, C, H, W)
        else:
            B = x.size(0)
            S = 1

        embedding = self.hust_module(x)
        embedding = embedding.view(B, S, -1).mean(dim=1)
        
        logits = self.classifier(embedding)
        
        if targets is not None:
            return logits, self.criterion(logits, targets)
        
        return F.normalize(embedding, p=2, dim=1)
#-----------------------------------------------------
#Modelo Fusion
class TVRID_FusionModel(nn.Module):
    def __init__(self, rgb_encoder: nn.Module, depth_encoder: nn.Module, embedding_size: int):
        super().__init__()
        self.rgb_branch = rgb_encoder
        self.depth_branch = depth_encoder
        
        # Capa de proyección para fusionar ambas informaciones
        self.fusion_head = nn.Sequential(
            nn.Linear(embedding_size * 2, embedding_size),
            nn.BatchNorm1d(embedding_size),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, rgb_tensor, depth_tensor):
        # 1. Extraer embeddings de cada rama
        rgb_emb = self.rgb_branch(rgb_tensor)     # Output: [B, embedding_size]
        depth_emb = self.depth_branch(depth_tensor) # Output: [B, embedding_size]
        
        # 2. Concatenar
        combined = torch.cat([rgb_emb, depth_emb], dim=1) # Output: [B, embedding_size * 2]
        
        # 3. Fusión final
        final_embedding = self.fusion_head(combined)
        return final_embedding
#------------------------------------------------------
#Otras familias
class CSPDarknetEncoder(nn.Module):
    def __init__(self, embedding_size: int, in_channels: int = 3):
        super().__init__()
        # Simulación de arquitectura CSPNet / Darknet-53
        self.conv_layer_1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU()
        )
        # Bloque CSP (Cross Stage Partial)
        self.conv_layer_2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.SiLU()
        )
        self.conv_layer_3 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.conv_layer_1(x)
        x = self.conv_layer_2(x)
        x = self.conv_layer_3(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class EfficientRGBEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        # Basado en EfficientNet-B3
        effnet = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
        self.feature_extractor = effnet.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.encoder = nn.Sequential(
            nn.Linear(1555, embedding_size),
            nn.BatchNorm1d(embedding_size),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.feature_extractor(x)
        x = self.pool(x).view(x.size(0), -1)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class ViTYOLOEncoder(nn.Module):
    def __init__(self, embedding_size: int, in_channels: int = 3):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, 64, kernel_size=16, stride=16)
        # MHSA simplificado (Multi-Head Self Attention)
        self.attention = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (224//16)**2, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        attn_out, _ = self.attention(x, x, x)
        x = self.encoder(attn_out)
        return x.view(B, S, -1).mean(dim=1)

class BiFPNExtractor(nn.Module):
    def __init__(self, embedding_size: int, in_channels: int = 3):
        super().__init__()
        # Algoritmo BiFPN: Fusión bidireccional de escalas
        self.conv_down = nn.Conv2d(in_channels, 128, 3, stride=2, padding=1)
        self.conv_up = nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1)
        self.encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Asumiendo entrada de características de un backbone previo
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.conv_down(x)
        x = self.conv_up(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class RetinaReIDEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        # Feature Pyramid Network (FPN) style
        self.p3 = nn.Conv2d(3, 64, 3, stride=2, padding=1)
        self.p4 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.p5 = nn.Conv2d(128, 256, 3, stride=2, padding=1)
        self.encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.p3(x)
        x = self.p4(x)
        x = self.p5(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)


class RGBCSPDarknetEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        # Arquitectura base Darknet-53 / YOLOv5
        self.conv_layer_1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU()
        )
        self.conv_layer_2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.SiLU()
        )
        self.conv_layer_3 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.conv_layer_1(x)
        x = self.conv_layer_2(x)
        x = self.conv_layer_3(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class DepthCSPDarknetEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        # Optimizado para mapas de profundidad (1 canal)
        self.conv_layer_1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU()
        )
        self.conv_layer_2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 512, 3, padding=1),
            nn.SiLU()
        )
        self.conv_layer_3 = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.conv_layer_1(x)
        x = self.conv_layer_2(x)
        x = self.conv_layer_3(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class RGBEfficientEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        effnet = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
        self.feature_extractor = effnet.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1536, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.feature_extractor(x)
        x = self.pool(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)


class DepthEfficientEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        effnet = models.efficientnet_b3(weights=None)
        # Reemplazamos la primera capa para 1 canal
        effnet.features[0][0] = nn.Conv2d(1, 40, kernel_size=3, stride=2, padding=1, bias=False)
        self.feature_extractor = effnet.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1536, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.feature_extractor(x)
        x = self.pool(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)


class RGBViTYOLOEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 128, kernel_size=16, stride=16)
        self.attn = nn.MultiheadAttention(128, num_heads=8, batch_first=True)
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 14 * 14, embedding_size) # Para entrada 224x224
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x, _ = self.attn(x, x, x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class DepthViTYOLOEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.patch_embed = nn.Conv2d(1, 128, kernel_size=16, stride=16)
        self.attn = nn.MultiheadAttention(128, num_heads=4, batch_first=True)
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 14 * 14, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x, _ = self.attn(x, x, x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class RGBRetinaEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.p1 = nn.Conv2d(3, 64, 7, stride=2, padding=3)
        self.p2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.p3 = nn.Conv2d(128, 256, 3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.p3(self.p2(self.p1(x)))
        x = self.pool(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)

class DepthRetinaEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.p1 = nn.Conv2d(1, 64, 7, stride=2, padding=3)
        self.p2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.p3 = nn.Conv2d(128, 256, 3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, embedding_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4: x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.p3(self.p2(self.p1(x)))
        x = self.pool(x)
        x = self.encoder(x)
        return x.view(B, S, -1).mean(dim=1)


#------------------------------------------------------
class GoogLeNetRGBEncoder(nn.Module):
    def __init__(self, embedding_size: int, layers_not_frozen: int = 4):
        super().__init__()
        # Cargamos GoogLeNet con pesos por defecto (ImageNet)
        googlenet = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT)
        
        # En GoogLeNet, la entrada de la capa 'fc' es 1024
        last_hidden = googlenet.fc.in_features 
        
        # Extraemos el extractor de características:
        # Eliminamos las últimas dos capas: avgpool (que se aplicará manualmente) y fc
        # En GoogLeNet, los hijos incluyen transformaciones iniciales e bloques Inception
        self.feature_extractor = nn.Sequential(*list(googlenet.children())[:-2])
        
        # Añadimos un AdaptiveAvgPool para asegurar que el output sea (B*S, 1024, 1, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.embedding_layer = nn.Sequential(
            nn.Linear(last_hidden, 1024),
            nn.ReLU(),
            nn.Linear(1024, embedding_size),
            nn.ReLU(),
        )
        
        self._freeze_feature_extractor(layers_not_frozen)

    def _freeze_feature_extractor(self, layers_not_frozen: int):
        # GoogLeNet tiene menos "hijos" directos que ResNet (bloques inception vs layers)
        layers = list(self.feature_extractor.children())
        to_freeze = layers[:-layers_not_frozen] if layers_not_frozen > 0 else layers
        for layer in to_freeze:
            for p in layer.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Asumiendo que x viene como (B, S, C, H, W)
        # B: Batch, S: Sequence/Frames, C: Channels, H: Height, W: Width
        if x.dim() == 4:
            x = x.unsqueeze(1)
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        
        # Extracción de mapas de características
        feats = self.feature_extractor(x) 
        # Reducción espacial a 1x1
        feats = self.pool(feats)
        # Aplanar para el embedding layer: (B*S, 1024)
        feats = feats.view(feats.size(0), -1)
        
        # Capas densas de embedding
        emb = self.embedding_layer(feats)
        
        # Restaurar dimensiones originales y promediar la secuencia (S)
        # Esto colapsa la dimensión temporal/secuencia para obtener un único vector por batch
        emb = emb.view(B, S, -1).mean(dim=1)
        return emb
#------------------------------------------------------
class TripletLossM1(nn.Module):
    def __init__(self, margin: float = 0.5, use_l2_norm: bool = True):
        super().__init__()
        self.margin = margin
        self.use_l2_norm = use_l2_norm

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor
    ) -> torch.Tensor:
        if self.use_l2_norm:
            anchor = F.normalize(anchor, p=2, dim=1)
            positive = F.normalize(positive, p=2, dim=1)
            negative = F.normalize(negative, p=2, dim=1)

        # Distancia L2 (no al cuadrado)
        d_ap = F.pairwise_distance(anchor, positive, p=2)
        d_an = F.pairwise_distance(anchor, negative, p=2)

        loss = torch.relu(d_ap - d_an + self.margin)
        return loss.mean()
        
class GeMPooling(nn.Module):
    def __init__(self, p=3.0, eps=1e-6, trainable=True):
        super().__init__()
        #if trainable:
         #   self.p = float(p)#nn.Parameter(torch.tensor(p, dtype=torch.float32))
        #else:
        self.p = torch.tensor(p, dtype=torch.float32)
        self.eps = eps
        self.trainable = trainable
       
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        d_ap = (anchor - positive).pow(2).sum(dim=1)
        #d_an = (anchor - negative).pow(2).sum(dim=1)
   
        # x: [B, C, H, W]
        # Aseguramos que los valores sean positivos (típico tras ReLU)
        x = d_ap

        # Aplicamos GeM: (mean(x^p))^(1/p)
        # Usamos log para mayor estabilidad numérica (opcional, pero recomendado si p es grande)
       # if self.trainable:
            # Limitamos p a un rango razonable durante el entrenamiento
        #    p = self.p.clamp(min=1.0, max=10.0)
        #else:
        p = self.p

        # Método directo (suficiente para la mayoría de los casos)
        gem = x.pow(p).mean().pow(1.0 / p)
        return gem.mean()

class TripletLossM2(nn.Module):
    def __init__(self, margin: float = 0.5, normalize: bool = True):
        super().__init__()
        self.margin = margin
        self.normalize = normalize

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor
    ) -> torch.Tensor:
        # Opcional: normalizar embeddings (muy recomendado)
        if self.normalize:
            anchor = F.normalize(anchor, p=2, dim=1)
            positive = F.normalize(positive, p=2, dim=1)
            negative = F.normalize(negative, p=2, dim=1)

        # Distancia euclidiana al cuadrado (igual que en tu código original)
        d_ap = (anchor - positive).pow(2).sum(dim=1)  # shape: [B]
        d_an = (anchor - negative).pow(2).sum(dim=1)  # shape: [B]

        # Triplet loss con margen
        loss = torch.relu(d_ap - d_an + self.margin)

        # Evitar pérdida nula si no hay triplets activos
        return loss.mean()

# En tu RGBEncoder o DepthEncoder, sustituyes el .mean() por:
# self.pool = GeMPooling()
class TripletLoss(nn.Module):
    def __init__(self, margin: float):
        super().__init__()
        self.margin = margin

    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        d_ap = (anchor - positive).pow(2).sum(dim=1)
        d_an = (anchor - negative).pow(2).sum(dim=1)
        return torch.relu(d_ap - d_an + self.margin).mean()


def _ensure_sequence(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 4:
        return x.unsqueeze(1)  # B,1,C,H,W
    if x.ndim == 5:
        return x
    raise ValueError(f"Unsupported input shape {x.shape}")

#-------------------------------------------------------------
import torch
import torch.nn as nn

class SoftmaxLoss(nn.Module):
    def __init__(self, label_smoothing: float = 0.1):
        """
        Softmax Loss (Cross Entropy) para Re-ID.
        Incluye label_smoothing para mejorar la generalización en vistas cenitales.
        """
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Salida de la capa clasificadora del modelo [B, num_classes].
            targets: IDs de las personas (etiquetas reales) [B].
        """
        return self.criterion(logits, targets)

def _ensure_sequence(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 4:
        return x.unsqueeze(1)  # B,1,C,H,W
    if x.ndim == 5:
        return x
    raise ValueError(f"Unsupported input shape {x.shape}")
#-------------------------------------------------------------

class ResNetRGBEncoder(nn.Module):
    def __init__(self, embedding_size=512, arch='resnet50', pretrained=True):
        super().__init__()
        # Cargar modelo base sin la última capa
        if arch.startswith('resnet'):
            weights = 'IMAGENET1K_V1' if pretrained else None
            self.backbone = models.resnet50(weights=weights)
            self.backbone.fc = nn.Identity()  # quitamos clasificador
            feat_dim = 2048 if arch in ['resnet50', 'resnet101'] else 512
        else:
            raise ValueError(f"Arquitectura {arch} no soportada")

        self.projection = nn.Linear(feat_dim, embedding_size)

    def forward(self, x):
        # x: [B, 3, H, W] o [B, S, 3, H, W]
        if x.dim() == 5:
            B, S, C, H, W = x.shape
            x = x.view(B * S, C, H, W)
            x = self.backbone(x)          # [B*S, feat_dim]
            x = x.view(B, S, -1).mean(dim=1)
        else:
            x = self.backbone(x)
        x = self.projection(x)
        return x

        
class DepthEncoder(nn.Module):
    def __init__(self, embedding_size: int):
        super().__init__()
        self.conv_layer_1 = nn.Sequential(
            nn.Conv2d(1, 64, 3),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2, stride=2),
        )
        self.conv_layer_2 = nn.Sequential(
            nn.Conv2d(64, 512, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(512),
            nn.MaxPool2d(2),
        )
        self.conv_layer_3 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(512),
            nn.MaxPool2d(2),
        )
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=512 * 3 * 3, out_features=embedding_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _ensure_sequence(x)  # B,S,1,H,W
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        x = self.conv_layer_1(x)
        x = self.conv_layer_2(x)
        x = self.conv_layer_3(x)
        x = self.conv_layer_3(x)
        x = self.conv_layer_3(x)
        x = self.conv_layer_3(x)
        x = self.encoder(x)
        x = x.view(B, S, -1).mean(dim=1)
        return x


class RGBEncoder(nn.Module):
    def __init__(self, embedding_size: int, layers_not_frozen: int = 4):
        super().__init__()
        resnet50 = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        last_hidden = resnet50.fc.in_features
        self.feature_extractor = nn.Sequential(*list(resnet50.children())[:-1])
        self.embedding_layer = nn.Sequential(
            nn.Linear(last_hidden, 1024),
            nn.ReLU(),
            nn.Linear(1024, embedding_size),
            nn.ReLU(),
        )
        self._freeze_feature_extractor(layers_not_frozen)

    def _freeze_feature_extractor(self, layers_not_frozen: int):
        layers = list(self.feature_extractor.children())
        to_freeze = layers[:-layers_not_frozen] if layers_not_frozen > 0 else layers
        for layer in to_freeze:
            for p in layer.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _ensure_sequence(x)  # B,S,C,H,W
        B, S, C, H, W = x.shape
        x = x.view(B * S, C, H, W)
        feats = self.feature_extractor(x)
        feats = feats.view(feats.size(0), -1)
        emb = self.embedding_layer(feats)
        emb = emb.view(B, S, -1).mean(dim=1)
        return emb


class ReIDLightning(L.LightningModule):
    def __init__(
        self,
        embedding_size: int = 128,
        lr: float = 1e-3, # se puede cambiar el radio de aprendizaje
        margin: float = 0.25,  # se puede cambiar el margen
        anchor_modality: str = "rgb",
        positive_modality: str = "rgb",
        negative_modality: str = "rgb",
        rgb_layers_not_frozen: int = 4,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.depth_encoder =  DepthEncoder(embedding_size)   #DepthEncoder(embedding_size) esNetDepthEncoder(embedding_size)
        self.rgb_encoder = YOLOv7Encoder(input_channels=3, embedding_size=embedding_size)#GoogLeNetRGBEncoder(embedding_size, layers_not_frozen=rgb_layers_not_frozen) #DepthViTEncoder(embedding_size, vit_name="vit_base_patch16_224", pretrained=True, in_channels=3) #RGBDenseNetEncoder(embedding_size, layers_not_frozen=rgb_layers_not_frozen) ResNetRGBEncoder(embedding_size, arch='resnet50', pretrained=True) #RGBEncoder(embedding_size, layers_not_frozen=rgb_layers_not_frozen)
       # self.auto_encoder = Network(in_channel=embedding_size, out_channels_input=64)
        self.loss_fn = TripletLossM1(margin=0.3, use_l2_norm=True)  #TripletLossM1(margin=0.5, use_l2_norm=True)   #TripletLossM1(margin=0.5, use_l2_norm=True) #TripletLossM1(margin=0.3, use_l2_norm=True) #TripletLossM2(margin=0.3, use_l2_norm=True)  # GeMPooling(p=3.0, eps=1e-6, trainable=True)  tambien se puede cambiar TripletLoss(margin)

    def encode(self, x: torch.Tensor, modality: str) -> torch.Tensor:
        if modality == "rgb":
            return self.rgb_encoder(x)
        if modality == "depth":
            return self.depth_encoder(x)
        raise ValueError(f"Unknown modality {modality}")

    def training_step(self, batch, batch_idx):
        anchor = batch["anchor"]
        positive = batch["positive"]
        negative = batch["negative"]

        anchor_x = anchor[self.hparams.anchor_modality]
        positive_x = positive[self.hparams.positive_modality]
        negative_x = negative[self.hparams.negative_modality]

        anchor_out = self.encode(anchor_x, self.hparams.anchor_modality)
        positive_out = self.encode(positive_x, self.hparams.positive_modality)
        negative_out = self.encode(negative_x, self.hparams.negative_modality)

        loss = self.loss_fn(anchor_out, positive_out, negative_out)

        d_ap = (anchor_out - positive_out).pow(2).sum(1)
        d_an = (anchor_out - negative_out).pow(2).sum(1)
        correct = (d_ap < d_an).float().mean()

        self.log("train/loss", loss, prog_bar=True)
        self.log("train/accuracy", correct, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        if not {"anchor", "positive", "negative"} <= set(batch.keys()):
            return

        anchor_x = batch["anchor"][self.hparams.anchor_modality]
        positive_x = batch["positive"][self.hparams.positive_modality]
        negative_x = batch["negative"][self.hparams.negative_modality]

        anchor_out = self.encode(anchor_x, self.hparams.anchor_modality)
        positive_out = self.encode(positive_x, self.hparams.positive_modality)
        negative_out = self.encode(negative_x, self.hparams.negative_modality)

        loss = self.loss_fn(anchor_out, positive_out, negative_out)
        d_ap = (anchor_out - positive_out).pow(2).sum(1)
        d_an = (anchor_out - negative_out).pow(2).sum(1)
        correct = (d_ap < d_an).float().mean()

        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        self.log("val/accuracy", correct, prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, self.parameters()), lr=self.hparams.lr)
        # Adam optim.SGD optim.RMSprop optim.LBFGS optim.RAdam AdamW Adadelta
        return optimizer
