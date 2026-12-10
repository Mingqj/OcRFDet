# Copyright (c) Zhijia. All rights reserved.

# Author: Peidong Li

import torch
import torch.nn.functional as F
import torch.nn as nn
from mmcv.runner import force_fp32

from mmdet.models import DETECTORS
from .. import builder
# from .bevdet import BEVDet, BEVDet4D, BEVStereo4D
from .bevdet_vggt import BEVDetVGGT, BEVDet4DVGGT, BEVStereo4DVGGT
from mmdet.models.backbones.resnet import ResNet
import cv2
import matplotlib.pyplot as plt
import numpy as np
import random

@DETECTORS.register_module()
class OcRFDetVGGT(BEVDetVGGT):
    
    def extract_img_feat(self, img, img_metas, **kwargs):
        """Extract features of images."""
        rots, trans, intrins, post_rots, post_trans, bda, sensor2egos, ego2globals, imgs_wo_norm, imgs_wo_aug, c2w = img[1:]
        mlp_input = self.img_view_transformer.get_mlp_input(
                    rots, trans, intrins, post_rots, post_trans, bda)
        x = self.image_encoder(img[0])
        inputs=[x, rots, trans, intrins, post_rots, post_trans, bda, mlp_input, img[0], imgs_wo_norm, imgs_wo_aug, c2w]
        x, depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all] = self.img_view_transformer(inputs)
        x = self.bev_encoder(x)
        if self.training:
            return [x], depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all]
        else:
            return [x], depth, bev_mask

    def extract_feat(self, points, img, img_metas, **kwargs):
        """Extract features from images and points."""
        if self.training:
            img_feats, depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all], F_ts = self.extract_img_feat(img, img_metas, **kwargs)
            # img_feats, depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all] = self.extract_img_feat(img, img_metas, **kwargs)
        else:
            img_feats, depth, bev_mask = self.extract_img_feat(img, img_metas, **kwargs)
        pts_feats = None
        if self.training:
            return (img_feats, pts_feats, depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all], F_ts)
            # return (img_feats, pts_feats, depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all])

        else:
            return (img_feats, pts_feats, depth, bev_mask)

    def simple_test(self,
                    points,
                    img_metas,
                    img=None,
                    rescale=False,
                    **kwargs):
        """Test function without augmentaiton."""
        img_feats, _, _, _ = self.extract_feat(
            points, img=img, img_metas=img_metas, **kwargs)
        bbox_list = [dict() for _ in range(len(img_metas))]
        img_metas = img_metas._data[0] ##############################
        bbox_pts = self.simple_test_pts(img_feats, img_metas, rescale=rescale)
        for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
            result_dict['pts_bbox'] = pts_bbox

        return bbox_list

    def forward_dummy(self,
                      points=None,
                      img_metas=None,
                      img_inputs=None,
                      **kwargs):
        img_feats, _, _, _ = self.extract_feat(
            points, img=img_inputs, img_metas=img_metas, **kwargs)
        assert self.with_pts_bbox
        outs = self.pts_bbox_head(img_feats)
        return outs

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img_inputs=None,
                      proposals=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        img_feats, pts_feats, depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all]= self.extract_feat(
            points, img=img_inputs, img_metas=img_metas, **kwargs)

        gt_depth = kwargs['gt_depth']
        gt_semantic = kwargs['gt_semantic']
        # loss_depth, loss_ce_semantic = \
        #     self.img_view_transformer.get_loss(depth, bev_mask[1], gt_depth, gt_semantic)
        # losses = dict(loss_depth=loss_depth, loss_ce_semantic=loss_ce_semantic)

        gt_bev_mask = kwargs['gt_bev_mask']

        loss_depth, loss_ce_semantic, loss_gs_color, loss_gs_ssim, loss_render_depth = \
            self.img_view_transformer.get_loss(depth, bev_mask[1], gt_depth, gt_semantic, gt_bboxes, cam_idx_list, render_imgs, gt_images,  render_image_G_all, render_image_N_all, render_depth, render_depth_G_all, render_depth_N_all)
        losses = dict(loss_depth=loss_depth, loss_ce_semantic=loss_ce_semantic, loss_gs_color=loss_gs_color, loss_gs_ssim=loss_gs_ssim, loss_render_depth=loss_render_depth)
        # losses = dict(loss_depth=loss_depth, loss_ce_semantic=loss_ce_semantic)

        if opacity_alpha_view != None:
            loss_bev_opacity = self.img_view_transformer.prob.get_bev_opacity_loss(gt_bev_mask, opacity_alpha_view.squeeze(1)) # opacity_alpha_view: [B, 1, 128, 128]
            losses.update(loss_bev_opacity)

        loss_bev_mask = self.img_view_transformer.prob.get_bev_mask_loss(gt_bev_mask, bev_mask[0])
        losses.update(loss_bev_mask)

        losses_pts = self.forward_pts_train(img_feats, gt_bboxes_3d,
                                            gt_labels_3d, img_metas,
                                            gt_bboxes_ignore)
        losses.update(losses_pts)
        return losses

import matplotlib.pyplot as plt
import torch
import os
import torchvision.utils as vutils
i = 0




def _make_homogeneous_transform(rotation, translation):
    """Build camera-to-ego transform from a 3x3 rotation and 3-vector."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(rotation, dtype=np.float64)
    T[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return T


def normalize_tensor(x):
    """
    Min-max normalization to [0,1]
    """
    x_min = x.min()
    x_max = x.max()
    return (x - x_min) / (x_max - x_min)

def visualize_cost_volume(student_cost, save_path="vis/cost_volume.png"):
    """
    Visualize normalized cost volume heatmap.

    Args:
        student_cost: [B, G, D, H, W]
        teacher_cost: [B, G, D, H, W] (optional)
    """

    with torch.no_grad():

        student = student_cost[0].mean(dim=0)  # [D,H,W]
        student = student.max(dim=0)[0]        # [H,W]

        # print()

        student = normalize_tensor(student).cpu().numpy()
        fig, ax = plt.subplots(figsize=(5,4))
        ax.imshow(student, cmap="jet", vmin=0, vmax=1)
        ax.set_title("Cost Volume")
        ax.axis("off")

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()

def visualize_multiview_images(img, save_path):
    """
    img: torch.Tensor [1, 6, 3, 256, 704]
    save_path: str
    """

    # 去掉 batch
    imgs = img.squeeze(0)  # [6, 3, 256, 704]

    # 拼接成一行
    grid = vutils.make_grid(
        imgs,
        nrow=6,        # 一行6张
        padding=5,
        normalize=True
    )

    grid = grid.permute(1, 2, 0).cpu().numpy()

    plt.figure(figsize=(18,4))
    plt.imshow(grid)
    plt.axis("off")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight', dpi=200)
    plt.close()

@DETECTORS.register_module()
class OcRFDet4DVGGT(OcRFDetVGGT, BEVStereo4DVGGT):

    def resize_img(self, img: torch.Tensor,
                   new_h: int = 294,
                   new_w: int = 518) -> torch.Tensor:
        B, V, C, H, W = img.shape
        img_reshape = img.view(B * V, C, H, W)
        img_resized = F.interpolate(
            img_reshape,
            size=(new_h, new_w),
            mode='bilinear',
            align_corners=False
        )
        img_resized = img_resized.view(B, V, C, new_h, new_w)
        return img_resized
    
    
    def get_pair_indices(self):
        i1 = random.randint(0, 5)
        i2 = (i1 + 1) % 6

        special_pairs = {5: 3, 3: 5}
        if i2 in special_pairs:
            i2 = special_pairs[i2]
        return i1, i2
    

    def rectify_feature_pair(
        self,
        feats,
        rots,
        trans,
        intrins,
        post_rots,
        post_trans,
        cam_idx1,
        cam_idx2,
        original_image_size=(1600, 900),
        augmented_image_size=None,
    ):
        """
        Rectify a two-camera feature pair by inverse warping.

        Args:
            feats: [B, 2, C, Hf, Wf]. Features must correspond to the
                   augmented input images (here, the aligned ViT-grid features).
            rots/trans: camera-to-ego extrinsics, [B, V, 3, 3]/[B, V, 3].
            intrins: original camera intrinsics, [B, V, 3, 3].
            post_rots/post_trans: image augmentation transforms mapping original
                   image pixels to augmented image pixels.
            original_image_size: (width, height) in the coordinate system of
                   intrins. nuScenes raw images are normally 1600x900.
            augmented_image_size: (height, width) of `img` fed to image_encoder.

        Returns:
            rectified_feats: [B, 2, C, Hf, Wf]
            valid_masks: [B, 2, 1, Hf, Wf]
        """
        B, V, C, Hf, Wf = feats.shape
        assert V == 2, "rectify_feature_pair expects exactly two views."
        assert augmented_image_size is not None

        W0, H0 = original_image_size
        H_aug, W_aug = augmented_image_size
        device, dtype = feats.device, feats.dtype

        rectified = []
        masks = []

        # Feature-grid coordinates are interpreted as samples over the
        # original rectified image domain. grid_sample then maps them to
        # the augmented input feature grid.
        yy, xx = torch.meshgrid(
            torch.arange(Hf, device=device, dtype=torch.float32),
            torch.arange(Wf, device=device, dtype=torch.float32),
            indexing="ij",
        )
        u_rect = (xx + 0.5) * (float(W0) / Wf) - 0.5
        v_rect = (yy + 0.5) * (float(H0) / Hf) - 0.5
        p_rect = torch.stack(
            [u_rect, v_rect, torch.ones_like(u_rect)], dim=0
        ).reshape(3, -1)

        for b in range(B):
            i, j = cam_idx1, cam_idx2

            K1 = intrins[b, i].detach().float().cpu().numpy().astype(np.float64)
            K2 = intrins[b, j].detach().float().cpu().numpy().astype(np.float64)
            R1_ego = rots[b, i].detach().float().cpu().numpy().astype(np.float64)
            R2_ego = rots[b, j].detach().float().cpu().numpy().astype(np.float64)
            t1_ego = trans[b, i].detach().float().cpu().numpy().astype(np.float64)
            t2_ego = trans[b, j].detach().float().cpu().numpy().astype(np.float64)

            T_ego_cam1 = _make_homogeneous_transform(R1_ego, t1_ego)
            T_ego_cam2 = _make_homogeneous_transform(R2_ego, t2_ego)
            T_cam2_cam1 = np.linalg.inv(T_ego_cam2) @ T_ego_cam1
            R21 = T_cam2_cam1[:3, :3]
            t21 = T_cam2_cam1[:3, 3]

            # nuScenes images are treated as undistorted here.
            dist1 = np.zeros((5, 1), dtype=np.float64)
            dist2 = np.zeros((5, 1), dtype=np.float64)
            R1_rect, R2_rect, P1_rect, P2_rect, _, roi1, roi2 = cv2.stereoRectify(
                K1, dist1, K2, dist2, (W0, H0), R21, t21,
                flags=cv2.CALIB_ZERO_DISPARITY,
                alpha=0,
            )

            sample_rectified = []
            sample_masks = []

            for view_id, K, R_rect, P_rect, roi in (
                (0, K1, R1_rect, P1_rect, roi1),
                (1, K2, R2_rect, P2_rect, roi2),
            ):
                # Rectified pixel -> rectified camera ray -> original camera ray.
                P_rect_3x3 = P_rect[:, :3]
                rays_rect = np.linalg.solve(
                    P_rect_3x3, p_rect.detach().cpu().numpy()
                )
                rays_orig = R_rect.T @ rays_rect
                p_orig = K @ rays_orig

                z = p_orig[2]
                u_orig = p_orig[0] / np.maximum(z, 1e-6)
                v_orig = p_orig[1] / np.maximum(z, 1e-6)

                # Apply the same image augmentation used before the backbone:
                # p_aug = post_rot @ p_orig + post_trans.
                post_R = post_rots[b, (i, j)[view_id]].detach().float().cpu().numpy()
                post_t = post_trans[b, (i, j)[view_id]].detach().float().cpu().numpy()
                p_orig_h = np.stack(
                    [u_orig, v_orig, np.ones_like(u_orig)], axis=0
                )
                p_aug = post_R @ p_orig_h + post_t.reshape(3, 1)
                z_aug = p_aug[2]
                u_aug = p_aug[0] / np.maximum(z_aug, 1e-6)
                v_aug = p_aug[1] / np.maximum(z_aug, 1e-6)

                # grid_sample coordinates for features extracted from the
                # augmented image. This also accounts for the resize to the
                # teacher ViT input and its patch-grid resolution.
                grid_x = 2.0 * (u_aug + 0.5) / float(W_aug) - 1.0
                grid_y = 2.0 * (v_aug + 0.5) / float(H_aug) - 1.0
                grid_np = np.stack([grid_x, grid_y], axis=-1).reshape(Hf, Wf, 2)

                valid_np = (
                    (z > 1e-6)
                    & (z_aug > 1e-6)
                    & (u_aug >= 0) & (u_aug <= W_aug - 1)
                    & (v_aug >= 0) & (v_aug <= H_aug - 1)
                ).reshape(Hf, Wf)

                # The OpenCV ROI is defined in rectified image coordinates.
                x_roi, y_roi, w_roi, h_roi = roi
                if w_roi > 0 and h_roi > 0:
                    valid_np &= (
                        (u_rect.detach().cpu().numpy() >= x_roi)
                        & (u_rect.detach().cpu().numpy() < x_roi + w_roi)
                        & (v_rect.detach().cpu().numpy() >= y_roi)
                        & (v_rect.detach().cpu().numpy() < y_roi + h_roi)
                    )

                grid = torch.from_numpy(grid_np).to(
                    device=device, dtype=torch.float32
                ).unsqueeze(0)
                feat_rect = F.grid_sample(
                    feats[b:b+1, view_id],
                    grid.to(dtype=feats.dtype),
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                )
                valid_mask = torch.from_numpy(valid_np).to(
                    device=device, dtype=torch.bool
                ).view(1, 1, Hf, Wf)

                sample_rectified.append(feat_rect)
                sample_masks.append(valid_mask)

            rectified.append(torch.stack(sample_rectified, dim=1))
            masks.append(torch.stack(sample_masks, dim=1))

        rectified = torch.cat(rectified, dim=0)
        masks = torch.cat(masks, dim=0)
        return rectified, masks

    def build_cost_volume(self, feats, max_disp=8, method='group_corr', groups=32, type=None, index=None, valid_masks=None):
        """
        Build stereo cost volume without for-loops.

        Args:
            feats: torch.Tensor, shape [B, 2, C, H, W]
            max_disp: int, max disparity (in feature pixels). D = max_disp + 1
            method: 'concat' | 'group_corr' | 'variance'
            groups: number of groups for group-wise correlation (only for 'group_corr').

        Returns:
            cost_vol: torch.Tensor
        """
        B, V, C, H, W = feats.shape
        assert V == 2, "expected 2-view features for stereo"
        left, right = feats[:, 0], feats[:, 1]  # [B, C, H, W]
        D = max_disp + 1
        device = feats.device

        if method == 'concat':
            # 构建右视图的shifted版本
            idx = torch.arange(W, device=device).view(1, 1, 1, W).expand(B, 1, D, W)
            shift_idx = torch.clamp(idx - torch.arange(D, device=device).view(1, 1, D, 1), min=0)
            r_shift = right.unsqueeze(2).expand(B, C, D, H, W)
            r_shift = r_shift.permute(0, 1, 3, 2, 4)  # [B, C, H, D, W]
            r_shift = r_shift[..., shift_idx]  # 使用索引取值
            r_shift = r_shift.permute(0, 1, 3, 2, 4)  # [B, C, D, H, W]
            left_expand = left.unsqueeze(2).expand(-1, -1, D, -1, -1)
            cost = torch.cat([left_expand, r_shift], dim=1)  # [B, 2C, D, H, W]
            return cost

        elif method == 'group_corr':
            assert C % groups == 0
            ch_per_group = C // groups
            left_g = left.view(B, groups, ch_per_group, H, W)
            right_g = right.view(B, groups, ch_per_group, H, W)

            # 构建右图shifted版本
            W_idx = torch.arange(W, device=device).view(1, 1, 1, W).expand(B, 1, D, W)
            shift_idx = torch.clamp(W_idx - torch.arange(D, device=device).view(1, 1, D, 1), min=0)
            right_g_expand = right_g.unsqueeze(2).expand(B, groups, D, ch_per_group, H, W)  # [B, G, D, Cg, H, W]
            # 利用 gather 索引取值
            right_g_shifted = torch.gather(right_g_expand, 5, shift_idx.unsqueeze(3).unsqueeze(4).expand(B, groups, D, ch_per_group, H, W))
            # 计算group correlation
            left_g_expand = left_g.unsqueeze(2).expand(B, groups, D, ch_per_group, H, W)
            cost = (left_g_expand * right_g_shifted).sum(dim=3)  # [B, groups, D, H, W]

            if valid_masks is not None:
                # valid_masks: [B, 2, 1, H, W]
                left_mask = valid_masks[:, 0]   # [B, 1, H, W]
                right_mask = valid_masks[:, 1]  # [B, 1, H, W]
                right_mask_expand = right_mask.unsqueeze(2).expand(B, 1, D, H, W)
                right_mask_shifted = torch.gather(
                    right_mask_expand,
                    4,
                    shift_idx.unsqueeze(3).expand(B, 1, D, H, W)
                )
                disparity_valid = (
                    W_idx >= torch.arange(D, device=device).view(1, 1, D, 1)
                ).unsqueeze(3)  # [B, 1, D, 1, W]
                valid_volume = (
                    left_mask.unsqueeze(2)
                    * right_mask_shifted
                    * disparity_valid.to(left_mask.dtype)
                )  # [B, 1, D, H, W]
                cost = cost * valid_volume

            # No clamped-border matches are used: invalid disparities are masked.
            return cost

        elif method == 'variance':
            # stacked variance
            left_expand = left.unsqueeze(2).expand(B, C, D, H, W)
            W_idx = torch.arange(W, device=device).view(1, 1, 1, W).expand(B, 1, D, W)
            shift_idx = torch.clamp(W_idx - torch.arange(D, device=device).view(1, 1, D, 1), min=0)
            right_expand = right.unsqueeze(2).expand(B, C, D, H, W)
            right_shifted = torch.gather(right_expand, 4, shift_idx.unsqueeze(1).expand(B, C, D, H, W))
            stacked = torch.stack([left_expand, right_shifted], dim=0)  # [2, B, C, D, H, W]
            cost = torch.var(stacked, dim=0, unbiased=False)
            return cost

        else:
            raise ValueError("Unknown method")


    def prepare_bev_feat(self, img, rot, tran, sensor2keyego, ego2global, intrin,
                         post_rot, post_tran, bda, mlp_input, feat_prev_iv,
                         k2s_sensor, extra_ref_frame, imgs_wo_norm, imgs_wo_aug, c2w, key_frame):
        if extra_ref_frame:
            stereo_feat = self.extract_stereo_ref_feat(img)
            return None, None, None, stereo_feat, None

        stereo = True
        if stereo == True:
            # global i
            # visualize_multiview_images(img, "/opt/data/private/codeN2/DualBEV/work_dirs/Save/cost_volume/image_" + str(i) + ".png")

            x, stereo_feat = self.image_encoder(img, stereo=stereo) # x: torch.Size([4, 6, 256, 16, 44]), img: torch.Size([4, 6, 3, 256, 704])
            
            if self.training and key_frame:
                x_resize = self.resize_img(img.detach())
                # VGGT, GD
                B, S, _, H, W = x_resize.shape
                _, Sf, Cf, Hf, Wf = x.shape
                cam_idx_list1, cam_idx_list2 = self.get_pair_indices()

                # Student features must remain outside no_grad so that the
                # student cost-volume loss can back-propagate to the backbone.
                x_s = torch.cat([
                    x[:, cam_idx_list1:cam_idx_list1+1, ...],
                    x[:, cam_idx_list2:cam_idx_list2+1, ...]
                ], dim=1)

                x_t = torch.cat([
                    x_resize[:, cam_idx_list1:cam_idx_list1+1, ...],
                    x_resize[:, cam_idx_list2:cam_idx_list2+1, ...]
                ], dim=1)
                with torch.no_grad():
                    aggregated_tokens_list, patch_start_idx = self.aggregator(x_t)
                    token_img = aggregated_tokens_list[-1][:, :, patch_start_idx:]
                    patch_h, patch_w = H // 14, W // 14
                    token_img = token_img.reshape(B * 2, -1, token_img.shape[-1])
                    token_img = token_img.permute(0, 2, 1).reshape(
                        B, 2, token_img.shape[-1], patch_h, patch_w
                    )

                # Align student features to the teacher token grid.
                x_aligned = self.aligner(x_s, token_img)

                # Rectify both teacher and student features using the same
                # pair-wise geometry and the same sampling grid.
                joint_features = torch.cat([token_img, x_aligned], dim=2)
                joint_rectified, rect_valid_masks = self.rectify_feature_pair(
                    joint_features,
                    rot, tran, intrin, post_rot, post_tran,
                    cam_idx_list1, cam_idx_list2,
                    original_image_size=(1600, 900),
                    augmented_image_size=img.shape[-2:],
                )
                token_img_rect, x_aligned_rect = torch.split(
                    joint_rectified, [token_img.shape[2], x_aligned.shape[2]], dim=2
                )

                cost_volume_t = self.build_cost_volume(
                    token_img_rect, max_disp=4, method='group_corr',
                    groups=64, type='teacher', index=i,
                    valid_masks=rect_valid_masks
                )
                cost_volume_s = self.build_cost_volume(
                    x_aligned_rect, max_disp=4, method='group_corr',
                    groups=64, type='student', index=i,
                    valid_masks=rect_valid_masks
                )
                # i += 1


            metas = dict(k2s_sensor=k2s_sensor,
                        intrins=intrin,
                        post_rots=post_rot,
                        post_trans=post_tran,
                        frustum=self.img_view_transformer.cv_frustum.to(x),
                        cv_downsample=4,
                        downsample=self.img_view_transformer.downsample,
                        grid_config=self.img_view_transformer.grid_config,
                        cv_feat_list=[feat_prev_iv, stereo_feat])
            bev_feat, depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all] = self.img_view_transformer(
                [x, rot, tran, intrin, post_rot, post_tran, bda, mlp_input, img, imgs_wo_norm, imgs_wo_aug, c2w], metas)
        else:
            x, stereo_feat = self.image_encoder(img)
            bev_feat, depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all] = self.img_view_transformer(
                [x, rot, tran, intrin, post_rot, post_tran, bda,
                mlp_input, img, imgs_wo_norm, imgs_wo_aug, c2w])
        if self.pre_process:
            bev_feat = self.pre_process_net(bev_feat)[0]

        if self.training and key_frame:
            return bev_feat, depth, bev_mask, stereo_feat, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all], [cost_volume_t, cost_volume_s]
        if self.training:
            return bev_feat, depth, bev_mask, stereo_feat, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all], None
        else:
            return bev_feat, depth, bev_mask, stereo_feat, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all], None

        # if self.training and key_frame:
        #     return bev_feat, depth, bev_mask, stereo_feat, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all]
        # if self.training:
        #     return bev_feat, depth, bev_mask, stereo_feat, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all]
        # else:
        #     return bev_feat, depth, bev_mask, stereo_feat, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all]

    def extract_img_feat_sequential(self, inputs, feat_prev):
        imgs, rots_curr, trans_curr, intrins = inputs[:4]
        rots_prev, trans_prev, post_rots, post_trans, bda, imgs_wo_norm, imgs_wo_aug, c2w, sensor2keyego, ego2global = inputs[4:]
        bev_feat_list = []
        mlp_input = self.img_view_transformer.get_mlp_input(
            rots_curr[0:1, ...], trans_curr[0:1, ...], intrins, post_rots,
            post_trans, bda[0:1, ...])
        inputs_curr = (imgs, rots_curr[0:1, ...], trans_curr[0:1, ...],
                       intrins, post_rots, post_trans, bda[0:1,
                                                           ...], mlp_input)
        if self.training:
            bev_feat, depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all], F_ts = self.prepare_bev_feat(*inputs_curr)
            # bev_feat, depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all] = self.prepare_bev_feat(*inputs_curr)
        else:
            bev_feat, depth, bev_mask= self.prepare_bev_feat(*inputs_curr)
        bev_feat_list.append(bev_feat)

        _, C, H, W = feat_prev.shape
        feat_prev = \
            self.shift_feature(feat_prev,
                               [trans_curr, trans_prev],
                               [rots_curr, rots_prev],
                               bda)
        bev_feat_list.append(feat_prev.view(1, (self.num_frame - 1) * C, H, W))

        bev_feat = torch.cat(bev_feat_list, dim=1)
        x = self.bev_encoder(bev_feat)
        if self.training:
            return [x], depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all], F_ts
        else:
            return [x], depth, bev_mask

        # if self.training:
        #     return [x], depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all]
        # else:
        #     return [x], depth, bev_mask

    def extract_img_feat(self,
                         img,
                         img_metas,
                         pred_prev=False,
                         sequential=False,
                         **kwargs):
        if sequential:
            return self.extract_img_feat_sequential(img, **kwargs)
        imgs, rots, trans, intrins, post_rots, post_trans, \
        bda, sensor2keyegos, ego2globals, curr2adjsensor, imgs_wo_norm, imgs_wo_aug, c2ws = self.prepare_inputs(img, stereo=True)
        """Extract features of images."""
        bev_feat_list = []
        depth_key_frame = None
        feat_prev_iv = None
        for fid in range(self.num_frame-1, -1, -1):
            img, rot, tran, sensor2keyego, ego2global, intrin, post_rot, post_tran, img_wo_norm, img_wo_aug, c2w = \
                imgs[fid], rots[fid], trans[fid], sensor2keyegos[fid], ego2globals[fid], intrins[fid], \
                post_rots[fid], post_trans[fid], imgs_wo_norm[fid], imgs_wo_aug[fid], c2ws[fid]
            key_frame = fid == 0
            extra_ref_frame = fid == self.num_frame-self.extra_ref_frames
            if key_frame or self.with_prev:
                if self.align_after_view_transfromation:
                    sensor2keyego, ego2global = sensor2keyegos[0], ego2globals[0]
                mlp_input = self.img_view_transformer.get_mlp_input(
                    rots[0], trans[0], intrin,
                    post_rot, post_tran, bda)
                inputs_curr = (img, rot, tran, sensor2keyego, ego2global, intrin,
                               post_rot, post_tran, bda, mlp_input,
                               feat_prev_iv, curr2adjsensor[fid],
                               extra_ref_frame, img_wo_norm, img_wo_aug, c2w, key_frame)
                if key_frame:
                    bev_feat, depth, bev_mask, feat_curr_iv, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all], F_ts  = \
                        self.prepare_bev_feat(*inputs_curr)
                    # bev_feat, depth, bev_mask, feat_curr_iv, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all] = \
                    #     self.prepare_bev_feat(*inputs_curr)
                    depth_key_frame = depth
                    bev_mask_key_frame = bev_mask
                else:
                    with torch.no_grad():
                        bev_feat, depth, bev_mask, feat_curr_iv, _, *others  = \
                            self.prepare_bev_feat(*inputs_curr) # > 3th epoch
                if not extra_ref_frame:
                    bev_feat_list.append(bev_feat)
                feat_prev_iv = feat_curr_iv
        if pred_prev:
            # Todo
            assert False
        if not self.with_prev:
            bev_feat_key = bev_feat_list[0]
            if len(bev_feat_key.shape) ==4:
                b,c,h,w = bev_feat_key.shape
                bev_feat_list = \
                    [torch.zeros([b,
                                  c * (self.num_frame -
                                       self.extra_ref_frames - 1),
                                  h, w]).to(bev_feat_key), bev_feat_key]
            else:
                b, c, z, h, w = bev_feat_key.shape
                bev_feat_list = \
                    [torch.zeros([b,
                                  c * (self.num_frame -
                                       self.extra_ref_frames - 1), z,
                                  h, w]).to(bev_feat_key), bev_feat_key]
        if self.align_after_view_transfromation:
            for adj_id in range(self.num_frame-2):
                bev_feat_list[adj_id] = \
                    self.shift_feature(bev_feat_list[adj_id],
                                       [sensor2keyegos[0],
                                        sensor2keyegos[self.num_frame-2-adj_id]],
                                       bda)
        bev_feat = torch.cat(bev_feat_list, dim=1)
        x = self.bev_encoder(bev_feat)
        if self.training:
            return [x], depth_key_frame, bev_mask_key_frame, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all], F_ts
            # return [x], depth_key_frame, bev_mask_key_frame, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all]
        else:
            return [x], depth_key_frame, bev_mask_key_frame

    def mean_threshold_iou(self, mask, prediction):
        """
        使用预测值的均值作为阈值，并计算对应的 IoU。

        参数:
            mask (numpy.ndarray): 真实的 BEV Mask，形状为 [H, W]，布尔类型。
            prediction (numpy.ndarray): 预测的 BEV Mask，形状为 [H, W]，值在0-1之间。

        返回:
            float: 均值阈值及其对应的 IoU 值。
        """
        x, y = np.meshgrid(np.arange(128), np.arange(128))
        depth_map = np.sqrt((x - 64)**2 + (y - 64)**2)  # 计算每个像素到中心的距离
        depth_ranges = [(0, 16), (16, 32), (32, 48), (48, 64)]
        ious = []

        for depth_range in depth_ranges:
            mean_threshold = np.mean(prediction) * 2 / 3
            binary_prediction = prediction >= mean_threshold

            min_depth, max_depth = depth_range
            
            # 创建深度区间的掩码
            depth_mask = (depth_map >= min_depth) & (depth_map < max_depth) # (128, 128)
            
            # self.visualize_bev_transparency_matrix(torch.tensor(depth_mask).cuda().unsqueeze(0).unsqueeze(0), channel_idx=None, combine_channels=True)
            
            # 在当前深度区间内提取 BEV 和 GT 的掩码
            bev_layer = np.logical_and(binary_prediction, depth_mask)
            gt_layer = np.logical_and(mask, depth_mask)
            
            # 计算当前区间的 IoU
            intersection = np.logical_and(gt_layer, bev_layer).sum()
            union = np.logical_or(gt_layer, bev_layer).sum()
            iou = intersection / (union + 0.01)
            ious.append(iou)

        # mean_iou = np.mean(ious)

        mean_threshold = np.mean(prediction) * 2 / 3
        binary_prediction = prediction >= mean_threshold
        
        intersection = np.logical_and(mask, binary_prediction).sum()
        union = np.logical_or(mask, binary_prediction).sum()
        
        mean_iou = intersection / (union + 0.01)

        
        return ious, mean_iou

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img_inputs=None,
                      proposals=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        img_feats, pts_feats, depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all], F_ts = self.extract_feat(
            points, img=img_inputs, img_metas=img_metas, **kwargs)
        
        # t_feat = F.normalize(F_ts[0], p=2, dim=1)
        # s_feat = F.normalize(F_ts[1], p=2, dim=1)  
        # loss_mse_KD = self.criterion(t_feat, s_feat)
        # loss_mse_KD = self.criterion(F_ts[0], F_ts[1])
        
        # img_feats, pts_feats, depth, bev_mask, [render_imgs, gt_images, render_image_G_all, render_image_N_all, opacity_alpha_view, cam_idx_list, render_depth, render_depth_G_all, render_depth_N_all] = self.extract_feat(
        #     points, img=img_inputs, img_metas=img_metas, **kwargs)

        loss_Smoothl1_KD = F.smooth_l1_loss(F_ts[0], F_ts[1], beta=1.0) * 0.1

        s_flat = F_ts[0].flatten(1)
        t_flat = F_ts[1].flatten(1)
        loss_cos_KD = 1 - F.cosine_similarity(s_flat, t_flat, dim=1).mean()
        
        gt_depth, gt_semantic, gt_bev_mask = kwargs['gt_depth'], kwargs['gt_semantic'], kwargs['gt_bev_mask']
        loss_depth, loss_ce_semantic, loss_gs_color, loss_gs_ssim, loss_render_depth = \
            self.img_view_transformer.get_loss(depth, bev_mask[1], gt_depth, gt_semantic, gt_bboxes, cam_idx_list, render_imgs, gt_images,  render_image_G_all, render_image_N_all, render_depth, render_depth_G_all, render_depth_N_all)
        losses = dict(loss_depth=loss_depth, loss_ce_semantic=loss_ce_semantic, loss_gs_color=loss_gs_color, loss_gs_ssim=loss_gs_ssim, loss_render_depth=loss_render_depth, loss_Smoothl1_KD=loss_Smoothl1_KD, loss_cos_KD=loss_cos_KD)
        # losses = dict(loss_depth=loss_depth, loss_ce_semantic=loss_ce_semantic, loss_gs_color=loss_gs_color, loss_gs_ssim=loss_gs_ssim, loss_render_depth=loss_render_depth)

        if opacity_alpha_view != None:
            loss_bev_opacity = self.img_view_transformer.prob.get_bev_opacity_loss(gt_bev_mask, opacity_alpha_view.squeeze(1)) # opacity_alpha_view: [B, 1, 128, 128]
            losses.update(loss_bev_opacity)

        loss_bev_mask = self.img_view_transformer.prob.get_bev_mask_loss(gt_bev_mask, bev_mask[0])
        losses.update(loss_bev_mask)

        losses_pts = self.forward_pts_train(img_feats, gt_bboxes_3d,
                                            gt_labels_3d, img_metas,
                                            gt_bboxes_ignore)
        losses.update(losses_pts)
        return losses