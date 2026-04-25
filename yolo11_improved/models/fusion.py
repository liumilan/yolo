import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import SEBlock, CBAM, ECA


class ConvBnAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=None, groups=1, act=True):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU() if act else nn.Identity()
        
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU()
        
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class BiFPN(nn.Module):
    def __init__(self, in_channels_list, out_channels, epsilon=1e-4):
        super().__init__()
        self.epsilon = epsilon
        self.num_levels = len(in_channels_list)
        self.out_channels = out_channels
        
        self.conv_layers = nn.ModuleList()
        for in_channels in in_channels_list:
            self.conv_layers.append(ConvBnAct(in_channels, out_channels, 1))
            
        self.top_down_convs = nn.ModuleList()
        for _ in range(self.num_levels - 1):
            self.top_down_convs.append(DepthwiseSeparableConv(out_channels, out_channels))
            
        self.bottom_up_convs = nn.ModuleList()
        for _ in range(self.num_levels - 1):
            self.bottom_up_convs.append(DepthwiseSeparableConv(out_channels, out_channels))
            
        self.top_down_weights = nn.ParameterList()
        for _ in range(self.num_levels - 1):
            self.top_down_weights.append(nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True))
            
        self.bottom_up_weights = nn.ParameterList()
        for _ in range(self.num_levels - 1):
            num_inputs = 2 if _ == 0 else 3
            self.bottom_up_weights.append(nn.Parameter(torch.ones(num_inputs, dtype=torch.float32), requires_grad=True))
            
    def forward(self, inputs):
        features = [conv(x) for conv, x in zip(self.conv_layers, inputs)]
        
        top_down_features = [features[-1]]
        for i in range(self.num_levels - 2, -1, -1):
            prev_size = features[i].shape[-2:]
            weights = F.relu(self.top_down_weights[i])
            weights = weights / (weights.sum() + self.epsilon)
            
            upsample = F.interpolate(top_down_features[0], size=prev_size, mode='nearest')
            merged = weights[0] * features[i] + weights[1] * upsample
            
            top_down_features.insert(0, self.top_down_convs[i](F.relu(merged)))
            
        bottom_up_features = [top_down_features[0]]
        for i in range(self.num_levels - 1):
            weights = F.relu(self.bottom_up_weights[i])
            weights = weights / (weights.sum() + self.epsilon)
            
            downsample = F.max_pool2d(bottom_up_features[-1], 2)
            
            if i == 0:
                merged = weights[0] * top_down_features[i + 1] + weights[1] * downsample
            else:
                merged = weights[0] * top_down_features[i + 1] + weights[1] * downsample + weights[2] * features[i + 1]
                
            bottom_up_features.append(self.bottom_up_convs[i](F.relu(merged)))
            
        return bottom_up_features


class MultiLevelFusion(nn.Module):
    def __init__(self, in_channels_list, out_channels, attention_type='se'):
        super().__init__()
        self.num_levels = len(in_channels_list)
        self.out_channels = out_channels
        
        self.lateral_convs = nn.ModuleList()
        for in_channels in in_channels_list:
            self.lateral_convs.append(ConvBnAct(in_channels, out_channels, 1))
            
        self.fpn_convs = nn.ModuleList()
        for _ in range(self.num_levels):
            self.fpn_convs.append(DepthwiseSeparableConv(out_channels, out_channels, 3))
            
        if attention_type == 'se':
            self.attention_layers = nn.ModuleList([SEBlock(out_channels) for _ in range(self.num_levels)])
        elif attention_type == 'cbam':
            self.attention_layers = nn.ModuleList([CBAM(out_channels) for _ in range(self.num_levels)])
        elif attention_type == 'eca':
            self.attention_layers = nn.ModuleList([ECA(out_channels) for _ in range(self.num_levels)])
        else:
            self.attention_layers = nn.ModuleList([nn.Identity() for _ in range(self.num_levels)])
            
    def forward(self, inputs):
        laterals = [lateral_conv(x) for lateral_conv, x in zip(self.lateral_convs, inputs)]
        
        # Top-down path
        for i in range(len(laterals) - 2, -1, -1):
            prev_size = laterals[i].shape[-2:]
            laterals[i] = laterals[i] + F.interpolate(laterals[i + 1], size=prev_size, mode='nearest')
            
        # Apply FPN convolutions and attention
        outputs = []
        for i, (fpn_conv, attention) in enumerate(zip(self.fpn_convs, self.attention_layers)):
            out = fpn_conv(laterals[i])
            out = attention(out)
            outputs.append(out)
            
        return outputs


class PANet(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.num_levels = len(in_channels_list)
        self.out_channels = out_channels
        
        # Lateral convolutions (1x1)
        self.lateral_convs = nn.ModuleList()
        for in_channels in in_channels_list:
            self.lateral_convs.append(ConvBnAct(in_channels, out_channels, 1))
            
        # Top-down convolutions
        self.top_down_convs = nn.ModuleList()
        for _ in range(self.num_levels):
            self.top_down_convs.append(DepthwiseSeparableConv(out_channels, out_channels, 3))
            
        # Bottom-up convolutions
        self.bottom_up_convs = nn.ModuleList()
        for _ in range(self.num_levels - 1):
            self.bottom_up_convs.append(DepthwiseSeparableConv(out_channels, out_channels, 3, stride=2))
            
    def forward(self, inputs):
        # Lateral connections
        laterals = [lateral_conv(x) for lateral_conv, x in zip(self.lateral_convs, inputs)]
        
        # Top-down path (FPN)
        top_down = [laterals[-1]]
        for i in range(len(laterals) - 2, -1, -1):
            prev_size = laterals[i].shape[-2:]
            upsample = F.interpolate(top_down[0], size=prev_size, mode='nearest')
            merged = laterals[i] + upsample
            top_down.insert(0, self.top_down_convs[i](merged))
            
        # Bottom-up path (PAN)
        bottom_up = [top_down[0]]
        for i in range(len(top_down) - 1):
            downsample = self.bottom_up_convs[i](bottom_up[-1])
            merged = top_down[i + 1] + downsample
            bottom_up.append(merged)
            
        return bottom_up


class AdaptiveFeatureFusion(nn.Module):
    def __init__(self, in_channels, num_levels=3):
        super().__init__()
        self.num_levels = num_levels
        
        self.attention_weights = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels * num_levels, in_channels, 1),
            nn.SiLU(),
            nn.Conv2d(in_channels, num_levels, 1),
            nn.Softmax(dim=1)
        )
        
        self.fusion_conv = DepthwiseSeparableConv(in_channels, in_channels, 3)
        
    def forward(self, features):
        batch_size = features[0].shape[0]
        channels = features[0].shape[1]
        
        # Resize all features to the same size
        target_size = features[0].shape[-2:]
        resized_features = []
        for feat in features:
            if feat.shape[-2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            resized_features.append(feat)
            
        # Concatenate for attention
        concat_features = torch.cat(resized_features, dim=1)
        
        # Compute attention weights
        weights = self.attention_weights(concat_features)
        weights = weights.view(batch_size, self.num_levels, 1, 1, 1)
        
        # Weighted sum
        weighted_features = []
        for i, feat in enumerate(resized_features):
            weighted_features.append(feat * weights[:, i])
            
        fused_feature = sum(weighted_features)
        fused_feature = self.fusion_conv(fused_feature)
        
        return fused_feature
