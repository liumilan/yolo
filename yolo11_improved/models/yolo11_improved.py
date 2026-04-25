import torch
import torch.nn as nn
import torch.nn.functional as F
from .transformer import TransformerBlock, TransformerEncoder
from .attention import SEBlock, CBAM, ECA, CoordinateAttention
from .fusion import ConvBnAct, DepthwiseSeparableConv, MultiLevelFusion, BiFPN, PANet


class C2f(nn.Module):
    def __init__(self, in_channels, out_channels, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c = int(out_channels * e)
        self.cv1 = ConvBnAct(in_channels, 2 * c, 1)
        self.cv2 = ConvBnAct((2 + n) * c, out_channels, 1)
        self.m = nn.ModuleList(Bottleneck(c, c, shortcut, g, e=1.0) for _ in range(n))
        
    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(out_channels * e)
        self.cv1 = ConvBnAct(in_channels, c_, 1)
        self.cv2 = ConvBnAct(c_, out_channels, 3, groups=g)
        self.add = shortcut and in_channels == out_channels
        
    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class SPPF(nn.Module):
    def __init__(self, in_channels, out_channels, k=5):
        super().__init__()
        c_ = in_channels // 2
        self.cv1 = ConvBnAct(in_channels, c_, 1)
        self.cv2 = ConvBnAct(c_ * 4, out_channels, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        
    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat((x, y1, y2, y3), 1))


class C2fTransformer(nn.Module):
    def __init__(self, in_channels, out_channels, n=1, num_heads=4, ff_dim=256, dropout=0.1):
        super().__init__()
        c_ = in_channels // 2
        self.cv1 = ConvBnAct(in_channels, c_, 1)
        self.cv2 = ConvBnAct(c_ * 2, out_channels, 1)
        
        self.transformer = TransformerBlock(
            embed_dim=c_,
            num_heads=num_heads,
            ff_dim=ff_dim,
            dropout=dropout
        )
        
    def forward(self, x):
        x1 = self.cv1(x)
        batch, channels, height, width = x1.shape
        
        # Reshape for transformer: (B, C, H, W) -> (B, H*W, C)
        x_flat = x1.flatten(2).transpose(1, 2)
        x_transformed = self.transformer(x_flat)
        
        # Reshape back: (B, H*W, C) -> (B, C, H, W)
        x_transformed = x_transformed.transpose(1, 2).view(batch, channels, height, width)
        
        return self.cv2(torch.cat([x1, x_transformed], dim=1))


class Backbone(nn.Module):
    def __init__(self, in_channels=3, depth=0.33, width=0.50):
        super().__init__()
        
        base_channels = [64, 128, 256, 512, 1024]
        channels = [int(c * width) for c in base_channels]
        
        # Stem
        self.stem = nn.Sequential(
            ConvBnAct(in_channels, channels[0], 3, stride=2),
            ConvBnAct(channels[0], channels[1], 3, stride=2)
        )
        
        # Stage 2
        self.stage2 = nn.Sequential(
            ConvBnAct(channels[1], channels[2], 3, stride=2),
            C2f(channels[2], channels[2], n=int(3 * depth), shortcut=True)
        )
        
        # Stage 3 with Transformer
        self.stage3 = nn.Sequential(
            ConvBnAct(channels[2], channels[3], 3, stride=2),
            C2f(channels[3], channels[3], n=int(6 * depth), shortcut=True),
            C2fTransformer(
                channels[3], channels[3], 
                num_heads=4, ff_dim=channels[3] * 2
            )
        )
        
        # Stage 4
        self.stage4 = nn.Sequential(
            ConvBnAct(channels[3], channels[4], 3, stride=2),
            C2f(channels[4], channels[4], n=int(3 * depth), shortcut=True),
            SPPF(channels[4], channels[4], k=5)
        )
        
        # Attention modules
        self.attention2 = CBAM(channels[2])
        self.attention3 = CoordinateAttention(channels[3])
        self.attention4 = ECA(channels[4])
        
    def forward(self, x):
        x = self.stem(x)
        x2 = self.stage2(x)
        x2 = self.attention2(x2)
        
        x3 = self.stage3(x2)
        x3 = self.attention3(x3)
        
        x4 = self.stage4(x3)
        x4 = self.attention4(x4)
        
        return [x2, x3, x4]


class Neck(nn.Module):
    def __init__(self, in_channels_list, out_channels=256, fusion_type='bifpn', attention_type='se'):
        super().__init__()
        
        if fusion_type == 'bifpn':
            self.fusion = BiFPN(in_channels_list, out_channels)
        elif fusion_type == 'panet':
            self.fusion = PANet(in_channels_list, out_channels)
        else:
            self.fusion = MultiLevelFusion(in_channels_list, out_channels, attention_type)
            
    def forward(self, features):
        return self.fusion(features)


class Detect(nn.Module):
    def __init__(self, nc=80, ch=()):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4
        
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                DepthwiseSeparableConv(x, x, 3),
                DepthwiseSeparableConv(x, x, 3),
                nn.Conv2d(x, 4 * self.reg_max, 1)
            ) for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                DepthwiseSeparableConv(x, x, 3),
                DepthwiseSeparableConv(x, x, 3),
                nn.Conv2d(x, self.nc, 1)
            ) for x in ch
        )
        
    def forward(self, x):
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        return x


class YOLO11Improved(nn.Module):
    def __init__(
        self,
        num_classes=80,
        in_channels=3,
        depth=0.33,
        width=0.50,
        fusion_type='bifpn',
        attention_type='se',
        pretrained=False
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.depth = depth
        self.width = width
        
        base_channels = [64, 128, 256, 512, 1024]
        channels = [int(c * width) for c in base_channels]
        
        # Backbone with Transformer and Attention
        self.backbone = Backbone(
            in_channels=in_channels,
            depth=depth,
            width=width
        )
        
        # Neck with Multi-level Fusion
        self.neck = Neck(
            in_channels_list=[channels[2], channels[3], channels[4]],
            out_channels=int(256 * width),
            fusion_type=fusion_type,
            attention_type=attention_type
        )
        
        # Detection head
        self.head = Detect(
            nc=num_classes,
            ch=[int(256 * width)] * 3
        )
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                    
    def forward(self, x):
        features = self.backbone(x)
        fused_features = self.neck(features)
        outputs = self.head(fused_features)
        return outputs
    
    def get_model_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024),
            'num_classes': self.num_classes,
            'depth': self.depth,
            'width': self.width
        }
