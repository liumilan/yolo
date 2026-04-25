import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def bbox_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, eps=1e-7):
    if xywh:
        b1_x1, b1_x2 = box1[..., 0] - box1[..., 2] / 2, box1[..., 0] + box1[..., 2] / 2
        b1_y1, b1_y2 = box1[..., 1] - box1[..., 3] / 2, box1[..., 1] + box1[..., 3] / 2
        b2_x1, b2_x2 = box2[..., 0] - box2[..., 2] / 2, box2[..., 0] + box2[..., 2] / 2
        b2_y1, b2_y2 = box2[..., 1] - box2[..., 3] / 2, box2[..., 1] + box2[..., 3] / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[..., 0], box1[..., 1], box1[..., 2], box1[..., 3]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[..., 0], box2[..., 1], box2[..., 2], box2[..., 3]

    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)

    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
    union = w1 * h1 + w2 * h2 - inter + eps

    iou = inter / union
    if CIoU or DIoU or GIoU:
        cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
        ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
        if CIoU or DIoU:
            c2 = cw ** 2 + ch ** 2 + eps
            rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 +
                    (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4
            if DIoU:
                return iou - rho2 / c2
            elif CIoU:
                v = (4 / math.pi ** 2) * torch.pow(torch.atan(w2 / h2) - torch.atan(w1 / h1), 2)
                with torch.no_grad():
                    alpha = v / (v - iou + (1 + eps))
                return iou - (rho2 / c2 + v * alpha)
        else:
            c_area = cw * ch + eps
            return iou - (c_area - union) / c_area
    else:
        return iou


class DFL(nn.Module):
    def __init__(self, c1=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        b, c, a = x.shape
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)


class YOLOLoss(nn.Module):
    def __init__(self, nc=80, reg_max=16, strides=(8, 16, 32), img_size=640):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.strides = strides
        self.nl = len(strides)
        self.no = nc + reg_max * 4
        self.img_size = img_size
        
        self.dfl = DFL(reg_max)
        
        self.box_ratio = 7.5
        self.cls_ratio = 0.5
        self.dfl_ratio = 1.5
        
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        
        self.anchor_points = None
        self.stride_scales = None

    def make_anchors(self, feats, strides, device='cpu'):
        anchor_points = []
        stride_scales = []
        
        for i, stride in enumerate(strides):
            h, w = feats[i].shape[2], feats[i].shape[3]
            
            shift_x = torch.arange(w, device=device) + 0.5
            shift_y = torch.arange(h, device=device) + 0.5
            
            yv, xv = torch.meshgrid(shift_y, shift_x, indexing='ij')
            anchor_point = torch.stack((xv, yv), 2)
            
            anchor_points.append(anchor_point.view(-1, 2) * stride)
            stride_scales.append(torch.full((h * w,), stride, device=device))
            
        self.anchor_points = torch.cat(anchor_points, 0)
        self.stride_scales = torch.cat(stride_scales, 0)
        
        return self.anchor_points, self.stride_scales

    def forward(self, preds, targets, device='cpu'):
        feats = []
        for pred in preds:
            feats.append(pred)
        
        bs = feats[0].shape[0]
        
        if self.anchor_points is None or len(self.anchor_points) == 0 or \
           self.anchor_points.device != device or self.anchor_points.shape[0] != \
           sum(f.shape[2] * f.shape[3] for f in feats):
            self.make_anchors(feats, self.strides, device)
        
        pred_distri = []
        pred_scores = []
        
        for i, pred in enumerate(feats):
            pred = pred.view(bs, self.no, -1).permute(0, 2, 1)
            pred_distri.append(pred[..., :self.reg_max * 4])
            pred_scores.append(pred[..., self.reg_max * 4:])
        
        pred_distri = torch.cat(pred_distri, 1)
        pred_scores = torch.cat(pred_scores, 1)
        
        decoded_bboxes_xyxy = self.df2bbox_xyxy(pred_distri, self.anchor_points)
        
        decoded_bboxes_xywh = torch.cat([
            (decoded_bboxes_xyxy[..., :2] + decoded_bboxes_xyxy[..., 2:]) / 2,
            decoded_bboxes_xyxy[..., 2:] - decoded_bboxes_xyxy[..., :2]
        ], dim=-1)
        
        loss = torch.zeros(3, device=device)
        
        total_box_loss = torch.tensor(0.0, device=device)
        total_dfl_loss = torch.tensor(0.0, device=device)
        total_cls_loss = torch.tensor(0.0, device=device)
        total_positives = 0
        
        for batch_idx in range(bs):
            batch_targets = targets[batch_idx]
            valid_mask = batch_targets[:, 0] >= 0
            batch_targets = batch_targets[valid_mask]
            
            if len(batch_targets) == 0:
                continue
            
            target_classes = batch_targets[:, 0].long()
            target_bboxes_normalized = batch_targets[:, 1:5]
            
            target_bboxes_xywh = target_bboxes_normalized * self.img_size
            
            target_bboxes_xyxy = torch.cat([
                target_bboxes_xywh[..., :2] - target_bboxes_xywh[..., 2:] / 2,
                target_bboxes_xywh[..., :2] + target_bboxes_xywh[..., 2:] / 2
            ], dim=-1)
            
            batch_pred_bboxes_xywh = decoded_bboxes_xywh[batch_idx]
            batch_pred_bboxes_xyxy = decoded_bboxes_xyxy[batch_idx]
            batch_pred_scores = pred_scores[batch_idx]
            batch_pred_distri = pred_distri[batch_idx]
            
            num_targets = len(batch_targets)
            num_anchors = len(batch_pred_bboxes_xywh)
            
            if num_targets == 0:
                continue
            
            iou = bbox_iou(batch_pred_bboxes_xywh.unsqueeze(1), target_bboxes_xywh.unsqueeze(0), xywh=True)
            
            num_candidates = min(10, num_anchors)
            
            assigned_anchors = []
            assigned_targets = []
            assigned_ious = []
            
            for target_idx in range(num_targets):
                topk_values, topk_indices = iou[:, target_idx].topk(num_candidates)
                
                for anchor_idx, iou_val in zip(topk_indices, topk_values):
                    assigned_anchors.append(anchor_idx)
                    assigned_targets.append(target_idx)
                    assigned_ious.append(iou_val.detach())
            
            if len(assigned_anchors) == 0:
                continue
            
            assigned_anchors = torch.tensor(assigned_anchors, device=device, dtype=torch.long)
            assigned_targets = torch.tensor(assigned_targets, device=device, dtype=torch.long)
            assigned_ious = torch.tensor(assigned_ious, device=device)
            
            unique_anchors, anchor_counts = assigned_anchors.unique(return_counts=True)
            
            if len(unique_anchors) == 0:
                continue
            
            selected_assigned = []
            
            for anchor_idx in unique_anchors:
                anchor_mask = assigned_anchors == anchor_idx
                if anchor_mask.sum() == 1:
                    selected_assigned.append(torch.where(anchor_mask)[0][0])
                else:
                    anchor_indices = torch.where(anchor_mask)[0]
                    best_iou_idx = assigned_ious[anchor_indices].argmax()
                    selected_assigned.append(anchor_indices[best_iou_idx])
            
            selected_assigned = torch.tensor(selected_assigned, device=device, dtype=torch.long)
            
            final_anchors = assigned_anchors[selected_assigned]
            final_targets = assigned_targets[selected_assigned]
            final_ious = assigned_ious[selected_assigned]
            
            num_pos = len(final_anchors)
            total_positives += num_pos
            
            if num_pos == 0:
                continue
            
            pred_bboxes_selected = batch_pred_bboxes_xywh[final_anchors]
            target_bboxes_selected = target_bboxes_xywh[final_targets]
            
            iou_loss = 1.0 - bbox_iou(pred_bboxes_selected, target_bboxes_selected, CIoU=True)
            box_loss = (iou_loss.squeeze(-1) * (final_ious + 1e-6)).sum()
            
            target_classes_selected = target_classes[final_targets]
            
            cls_target = torch.zeros_like(batch_pred_scores)
            cls_target[final_anchors, target_classes_selected] = 1.0
            
            cls_loss = (self.bce(batch_pred_scores, cls_target).sum(dim=-1) * (final_ious.sum() > 0).float()).sum()
            
            pred_distri_selected = batch_pred_distri[final_anchors]
            
            target_bboxes_xyxy_selected = target_bboxes_xyxy[final_targets]
            anchor_points_selected = self.anchor_points[final_anchors]
            
            target_lt = anchor_points_selected - target_bboxes_xyxy_selected[..., :2]
            target_rb = target_bboxes_xyxy_selected[..., 2:] - anchor_points_selected
            target_dfl = torch.cat([target_lt, target_rb], dim=-1)
            
            target_dfl_clamped = target_dfl.clamp(0, self.reg_max - 1.01)
            target_left = target_dfl_clamped.floor().long()
            target_right = target_left + 1
            weight_right = target_dfl_clamped - target_left
            weight_left = 1.0 - weight_right
            
            pred_distri_reshaped = pred_distri_selected.view(-1, 4, self.reg_max)
            
            num_pos = len(final_anchors)
            
            pred_for_dfl = pred_distri_reshaped.permute(1, 0, 2).contiguous().view(4 * num_pos, self.reg_max)
            
            target_left_flat = target_left.permute(1, 0).contiguous().view(-1)
            target_right_flat = target_right.permute(1, 0).contiguous().view(-1)
            weight_left_flat = weight_left.permute(1, 0).contiguous().view(-1)
            weight_right_flat = weight_right.permute(1, 0).contiguous().view(-1)
            
            loss_left = F.cross_entropy(pred_for_dfl, target_left_flat, reduction='none')
            loss_right = F.cross_entropy(pred_for_dfl, target_right_flat, reduction='none')
            
            dfl_loss_per = (loss_left * weight_left_flat + loss_right * weight_right_flat)
            dfl_loss = dfl_loss_per.sum()
            
            total_box_loss = total_box_loss + box_loss
            total_dfl_loss = total_dfl_loss + dfl_loss
            total_cls_loss = total_cls_loss + cls_loss
        
        if total_positives > 0:
            loss[0] = total_box_loss / max(total_positives, 1) * self.box_ratio
            loss[1] = total_dfl_loss / max(total_positives, 1) * self.dfl_ratio
            loss[2] = total_cls_loss / max(total_positives, 1) * self.cls_ratio
        
        total_loss = loss.sum()
        
        return {
            'total_loss': total_loss,
            'box_loss': loss[0],
            'dfl_loss': loss[1],
            'cls_loss': loss[2],
        }

    def df2bbox_xyxy(self, dist, anchor_points):
        b, a, c = dist.shape
        dist = dist.view(b, a, 4, c // 4).softmax(3)
        weight = dist.new_tensor(range(c // 4))
        dist = (dist * weight).sum(3)
        
        lt = dist[..., :2]
        rb = dist[..., 2:]
        
        x1y1 = anchor_points - lt
        x2y2 = anchor_points + rb
        
        return torch.cat([x1y1, x2y2], dim=-1)
