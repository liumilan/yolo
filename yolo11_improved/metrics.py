import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict
from collections import defaultdict

from .loss import bbox_iou, DFL


class YOLOPostProcess(nn.Module):
    def __init__(self, nc=80, reg_max=16, strides=(8, 16, 32), conf_thres=0.25, iou_thres=0.45):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.strides = strides
        self.nl = len(strides)
        self.no = nc + reg_max * 4
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        
        self.dfl = DFL(reg_max) if reg_max > 1 else nn.Identity()
        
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

    def df2bbox(self, dist, anchor_points):
        b, a, c = dist.shape
        dist = dist.view(b, a, 4, c // 4).softmax(3)
        weight = dist.new_tensor(range(c // 4))
        dist = (dist * weight).sum(3)
        
        lt = dist[..., :2]
        rb = dist[..., 2:]
        
        x1y1 = anchor_points - lt
        x2y2 = anchor_points + rb
        
        return torch.cat([x1y1, x2y2], -1)

    def forward(self, preds, device='cpu'):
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
        
        pred_scores = pred_scores.sigmoid()
        
        pred_bboxes = self.df2bbox(pred_distri, self.anchor_points)
        
        return pred_bboxes, pred_scores

    def nms(self, pred_bboxes, pred_scores, conf_thres=None, iou_thres=None):
        if conf_thres is None:
            conf_thres = self.conf_thres
        if iou_thres is None:
            iou_thres = self.iou_thres
        
        results = []
        
        for batch_idx in range(pred_bboxes.shape[0]):
            batch_bboxes = pred_bboxes[batch_idx]
            batch_scores = pred_scores[batch_idx]
            
            max_scores, classes = batch_scores.max(dim=-1)
            
            conf_mask = max_scores > conf_thres
            
            filtered_bboxes = batch_bboxes[conf_mask]
            filtered_scores = max_scores[conf_mask]
            filtered_classes = classes[conf_mask]
            
            if len(filtered_bboxes) == 0:
                results.append({
                    'boxes': torch.empty(0, 4),
                    'scores': torch.empty(0),
                    'classes': torch.empty(0, dtype=torch.long)
                })
                continue
            
            unique_classes = filtered_classes.unique()
            
            final_boxes = []
            final_scores = []
            final_classes = []
            
            for cls in unique_classes:
                cls_mask = filtered_classes == cls
                
                cls_bboxes = filtered_bboxes[cls_mask]
                cls_scores = filtered_scores[cls_mask]
                
                sorted_indices = cls_scores.argsort(descending=True)
                cls_bboxes = cls_bboxes[sorted_indices]
                cls_scores = cls_scores[sorted_indices]
                
                keep_indices = []
                
                while len(cls_bboxes) > 0:
                    keep_indices.append(0)
                    
                    if len(cls_bboxes) == 1:
                        break
                    
                    current_bbox = cls_bboxes[0:1]
                    remaining_bboxes = cls_bboxes[1:]
                    
                    ious = bbox_iou(current_bbox.repeat(len(remaining_bboxes), 1),
                                   remaining_bboxes, xywh=False)
                    
                    low_iou_mask = ious < iou_thres
                    cls_bboxes = remaining_bboxes[low_iou_mask]
                    cls_scores = cls_scores[1:][low_iou_mask]
                
                original_indices = sorted_indices[torch.tensor(keep_indices)]
                final_boxes.append(filtered_bboxes[cls_mask][original_indices])
                final_scores.append(filtered_scores[cls_mask][original_indices])
                final_classes.append(filtered_classes[cls_mask][original_indices])
            
            if final_boxes:
                results.append({
                    'boxes': torch.cat(final_boxes),
                    'scores': torch.cat(final_scores),
                    'classes': torch.cat(final_classes)
                })
            else:
                results.append({
                    'boxes': torch.empty(0, 4),
                    'scores': torch.empty(0),
                    'classes': torch.empty(0, dtype=torch.long)
                })
        
        return results


class MeanAveragePrecision:
    def __init__(self, nc=80, iou_thresholds=None):
        self.nc = nc
        if iou_thresholds is None:
            self.iou_thresholds = np.linspace(0.5, 0.95, 10)
        else:
            self.iou_thresholds = iou_thresholds
        
        self.reset()

    def reset(self):
        self.pred_boxes = defaultdict(list)
        self.pred_scores = defaultdict(list)
        self.pred_classes = defaultdict(list)
        self.target_boxes = defaultdict(list)
        self.target_classes = defaultdict(list)
        self.target_difficult = defaultdict(list)

    def update(self, predictions, targets):
        for batch_idx in range(len(predictions)):
            pred = predictions[batch_idx]
            target = targets[batch_idx]
            
            target = target[target[:, 0] >= 0]
            
            self.pred_boxes[batch_idx].append(pred['boxes'].cpu().numpy())
            self.pred_scores[batch_idx].append(pred['scores'].cpu().numpy())
            self.pred_classes[batch_idx].append(pred['classes'].cpu().numpy())
            
            target_boxes_xyxy = self.xywh2xyxy(target[:, 1:5])
            self.target_boxes[batch_idx].append(target_boxes_xyxy.cpu().numpy())
            self.target_classes[batch_idx].append(target[:, 0].long().cpu().numpy())
            self.target_difficult[batch_idx].append(np.zeros(len(target), dtype=bool))

    @staticmethod
    def xywh2xyxy(boxes):
        x1y1 = boxes[..., :2] - boxes[..., 2:] / 2
        x2y2 = boxes[..., :2] + boxes[..., 2:] / 2
        return torch.cat([x1y1, x2y2], dim=-1)

    def compute_ap(self, recall, precision):
        recall = np.concatenate(([0.0], recall, [1.0]))
        precision = np.concatenate(([0.0], precision, [0.0]))
        
        for i in range(precision.size - 1, 0, -1):
            precision[i - 1] = np.maximum(precision[i - 1], precision[i])
        
        indices = np.where(recall[1:] != recall[:-1])[0]
        
        ap = np.sum((recall[indices + 1] - recall[indices]) * precision[indices + 1])
        
        return ap, precision, recall

    def compute_iou(self, box1, boxes):
        box1 = box1.reshape(1, 4)
        boxes = boxes.reshape(-1, 4)
        
        xi1 = np.maximum(box1[:, 0], boxes[:, 0])
        yi1 = np.maximum(box1[:, 1], boxes[:, 1])
        xi2 = np.minimum(box1[:, 2], boxes[:, 2])
        yi2 = np.minimum(box1[:, 3], boxes[:, 3])
        
        inter_area = np.maximum(xi2 - xi1, 0) * np.maximum(yi2 - yi1, 0)
        
        box1_area = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
        boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        
        union_area = box1_area + boxes_area - inter_area
        
        iou = inter_area / np.maximum(union_area, 1e-8)
        
        return iou

    def compute(self):
        all_aps = defaultdict(list)
        
        for batch_idx in self.pred_boxes:
            pred_boxes = np.concatenate(self.pred_boxes[batch_idx]) if self.pred_boxes[batch_idx] else np.empty((0, 4))
            pred_scores = np.concatenate(self.pred_scores[batch_idx]) if self.pred_scores[batch_idx] else np.empty(0)
            pred_classes = np.concatenate(self.pred_classes[batch_idx]) if self.pred_classes[batch_idx] else np.empty(0, dtype=int)
            
            target_boxes = np.concatenate(self.target_boxes[batch_idx]) if self.target_boxes[batch_idx] else np.empty((0, 4))
            target_classes = np.concatenate(self.target_classes[batch_idx]) if self.target_classes[batch_idx] else np.empty(0, dtype=int)
            target_difficult = np.concatenate(self.target_difficult[batch_idx]) if self.target_difficult[batch_idx] else np.empty(0, dtype=bool)
            
            unique_classes = np.unique(np.concatenate([pred_classes, target_classes])) if len(pred_classes) > 0 or len(target_classes) > 0 else []
            
            for cls in unique_classes:
                cls = int(cls)
                
                pred_mask = pred_classes == cls
                cls_pred_boxes = pred_boxes[pred_mask]
                cls_pred_scores = pred_scores[pred_mask]
                
                target_mask = target_classes == cls
                cls_target_boxes = target_boxes[target_mask]
                cls_target_difficult = target_difficult[target_mask]
                
                if len(cls_pred_boxes) == 0 and len(cls_target_boxes) == 0:
                    continue
                elif len(cls_pred_boxes) == 0:
                    for iou_thr in self.iou_thresholds:
                        all_aps[(cls, iou_thr)].append(0.0)
                    continue
                elif len(cls_target_boxes) == 0:
                    for iou_thr in self.iou_thresholds:
                        all_aps[(cls, iou_thr)].append(0.0)
                    continue
                
                sorted_indices = np.argsort(-cls_pred_scores)
                cls_pred_boxes = cls_pred_boxes[sorted_indices]
                cls_pred_scores = cls_pred_scores[sorted_indices]
                
                num_preds = len(cls_pred_boxes)
                num_targets = len(cls_target_boxes)
                
                for iou_thr in self.iou_thresholds:
                    tp = np.zeros(num_preds, dtype=bool)
                    fp = np.zeros(num_preds, dtype=bool)
                    target_used = np.zeros(num_targets, dtype=bool)
                    
                    for pred_idx in range(num_preds):
                        pred_box = cls_pred_boxes[pred_idx]
                        
                        if num_targets == 0:
                            fp[pred_idx] = True
                            continue
                        
                        ious = self.compute_iou(pred_box, cls_target_boxes)
                        max_iou_idx = np.argmax(ious)
                        max_iou = ious[max_iou_idx]
                        
                        if max_iou >= iou_thr:
                            if not target_used[max_iou_idx] and not cls_target_difficult[max_iou_idx]:
                                tp[pred_idx] = True
                                target_used[max_iou_idx] = True
                            elif cls_target_difficult[max_iou_idx]:
                                continue
                            else:
                                fp[pred_idx] = True
                        else:
                            fp[pred_idx] = True
                    
                    tp_cumsum = np.cumsum(tp)
                    fp_cumsum = np.cumsum(fp)
                    
                    recall = tp_cumsum / np.maximum(num_targets - np.sum(cls_target_difficult), 1e-8)
                    precision = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, 1e-8)
                    
                    ap, _, _ = self.compute_ap(recall, precision)
                    all_aps[(cls, iou_thr)].append(ap)
        
        results = {}
        
        per_class_ap_50 = {}
        per_class_ap = {}
        
        for cls in range(self.nc):
            ap_50_list = all_aps.get((cls, 0.5), [])
            ap_list = [all_aps.get((cls, iou_thr), []) for iou_thr in self.iou_thresholds]
            
            if ap_50_list:
                per_class_ap_50[cls] = np.mean(ap_50_list)
            
            ap_list_flat = []
            for al in ap_list:
                ap_list_flat.extend(al)
            if ap_list_flat:
                per_class_ap[cls] = np.mean(ap_list_flat)
        
        all_ap_50 = []
        all_ap = []
        for cls in range(self.nc):
            if cls in per_class_ap_50:
                all_ap_50.append(per_class_ap_50[cls])
            if cls in per_class_ap:
                all_ap.append(per_class_ap[cls])
        
        results['map_50'] = np.mean(all_ap_50) if all_ap_50 else 0.0
        results['map'] = np.mean(all_ap) if all_ap else 0.0
        results['per_class_ap_50'] = per_class_ap_50
        results['per_class_ap'] = per_class_ap
        
        return results


class DetectorEvaluator:
    def __init__(self, nc=80, reg_max=16, strides=(8, 16, 32), conf_thres=0.001, iou_thres=0.6):
        self.nc = nc
        self.postprocess = YOLOPostProcess(nc=nc, reg_max=reg_max, strides=strides,
                                            conf_thres=conf_thres, iou_thres=iou_thres)
        self.metric = MeanAveragePrecision(nc=nc)
        
    def reset(self):
        self.metric.reset()
        
    def update(self, predictions, targets, device='cpu'):
        pred_bboxes, pred_scores = self.postprocess(predictions, device=device)
        nms_results = self.postprocess.nms(pred_bboxes, pred_scores)
        self.metric.update(nms_results, targets)
        
    def compute(self):
        return self.metric.compute()
