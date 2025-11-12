import torch.nn as nn
import torch
from torch.nn import functional as F
import torch.nn.functional as fnn
from torch.autograd import Variable
import numpy as np
from torchvision import models

class Vgg19(torch.nn.Module):
    def __init__(self, requires_grad=False):
        super(Vgg19, self).__init__()
        vgg_pretrained_features = models.vgg19(pretrained=True).features
        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()
        self.slice5 = torch.nn.Sequential()
        for x in range(2):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(2, 7):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(7, 12):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(12, 21):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
        for x in range(21, 30):
            self.slice5.add_module(str(x), vgg_pretrained_features[x])
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, X):
        h_relu1 = self.slice1(X)
        h_relu2 = self.slice2(h_relu1) 
        h_relu3 = self.slice3(h_relu2)
        h_relu4 = self.slice4(h_relu3)
        h_relu5 = self.slice5(h_relu4) 
        return [h_relu1, h_relu2, h_relu3, h_relu4, h_relu5]

class LocalContrastLoss(nn.Module):
    def __init__(self, device, patch_num, ablation=False):

        super(LocalContrastLoss, self).__init__()
        self.vgg = Vgg19().to(device)
        self.l1 = nn.L1Loss().to(device)
        self.weights = [1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0]
        self.patch_num = patch_num
        self.ab = ablation

    def forward(self, x, gt, push1, push2):
        total_loss = 0.0
        loss = 0.0
        for num in range(self.patch_num):
            a_vgg, p_vgg, n_vgg, m_vgg = self.vgg(x[num]), self.vgg(gt[num]), self.vgg(push1[num]), self.vgg(push2[num])
            for i in range(len(a_vgg)):
                d_ap = self.l1(a_vgg[i], p_vgg[i].detach())
                if not self.ab:
                    d_an = self.l1(a_vgg[i], n_vgg[i].detach())
                    d_am = self.l1(a_vgg[i], m_vgg[i].detach())
                    contrastive = d_ap / (d_an + d_am + 1e-7)
                else:
                    contrastive = d_ap

                loss += self.weights[i] * contrastive
            total_loss += loss
        return total_loss / self.patch_num





class VGGFeatureExtractor(nn.Module):
    def __init__(self):
        super(VGGFeatureExtractor, self).__init__()
        vgg = models.vgg19(pretrained=True).features
        # 保留浅层和中层特征（聚焦纹理、结构信息）
        self.layers = nn.ModuleList([
            vgg[:2],   # conv1_1 -> relu1_1
            vgg[2:4],  # conv1_2 -> relu1_2
            vgg[4:7],  # conv2_1 -> relu2_1
            vgg[7:9],  # conv2_2 -> relu2_2
        ])
        # 冻结VGG参数
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        features = []
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        return features  


class CounterfactualGenerator:
    @staticmethod
    def generate_abnormal_A(A, batch_size, prob=0.5):
        # A为三通道（B,3,H,W），生成反事实A
        if torch.rand(1) < prob:
            # 跨样本替换A
            permuted_idx = torch.randperm(batch_size)
            A_abnormal = A[permuted_idx]
        else:
            # 极端值扰动（纯白/纯黑）
            A_abnormal = torch.where(torch.rand_like(A) < 0.5, torch.ones_like(A), torch.zeros_like(A))
        return A_abnormal

    @staticmethod
    def generate_abnormal_t(t):
        # t为三通道（B,3,H,W），生成反事实t
        if torch.rand(1) < 0.5:
            # 逻辑反转
            t_abnormal = 1 - t
        else:
            # 过度高斯模糊（破坏空间梯度）
            kernel = torch.ones(11, 11, device=t.device) / 121.0
            kernel = kernel.unsqueeze(0).unsqueeze(0)  # (1,1,11,11)
            # 对三通道分别模糊
            t_abnormal = F.conv2d(t, kernel.repeat(3,1,1,1), padding=5, groups=3)
        return t_abnormal

    @staticmethod
    def generate_abnormal_J(J, prob=0.5):
        # J为三通道（B,3,H,W），生成反事实J
        if torch.rand(1) < prob:
            # 颜色通道打乱（三通道随机重排）
            J_abnormal = J[:, torch.randperm(3), :, :]
        else:
            # 细节丢失（下采样+上采样）
            B, C, H, W = J.shape
            J_abnormal = F.interpolate(F.interpolate(J, size=(H//8, W//8), mode='bilinear'), 
                                      size=(H, W), mode='bilinear')
        return J_abnormal


class CausalContrastLoss(nn.Module):
    def __init__(self, device,ablation=False):
        super(CausalContrastLoss, self).__init__()
        self.feature_extractor = VGGFeatureExtractor().to(device)  # VGG特征提取器（三通道输入）
        self.counterfactual = CounterfactualGenerator()
        self.weights = [1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0]
        self.l1 = nn.L1Loss().to(device)
        self.ab = ablation

    def forward(self, I, J, t, A):
        # 提取变量的特征
        feats_I = self.feature_extractor(I)  
        feats_J = self.feature_extractor(J)  
        feats_A = self.feature_extractor(A)  
        feats_t = self.feature_extractor(t)  

        # 生成反事实变量
        A_abnormal = self.counterfactual.generate_abnormal_A(A, batch_size=I.shape[0])
        t_abnormal = self.counterfactual.generate_abnormal_t(t)
        J_abnormal = self.counterfactual.generate_abnormal_J(J)

        # 提取反事实变量的特征
        feats_A_abn = self.feature_extractor(A_abnormal)
        feats_J_abn = self.feature_extractor(J_abnormal)
        feats_t_abn = self.feature_extractor(t_abnormal)

        loss = 0.0 
        i= 0
        for f_I, f_J, f_A,f_t, f_A_abn, f_J_abn, f_t_abn in zip(feats_I, feats_J, feats_A,feats_t,feats_A_abn,feats_J_abn,feats_t_abn):

            f_fused = f_J * f_t + f_A * (1 - f_t)
            d_ap = self.l1(f_fused, f_I)
            if not self.ab:
                # 反例融合特征（分别替换A、t、J为异常值）
                f_neg_A = f_J * f_t + f_A_abn * (1 - f_t)  # A异常
                f_neg_t = f_J * f_t_abn + f_A * (1 - f_t_abn)  # t异常
                f_neg_J = f_J_abn * f_t + f_A * (1 - f_t)  # J异常
                d_aA = self.l1(f_fused,f_neg_A)
                d_at = self.l1(f_fused,f_neg_t)
                d_aJ = self.l1(f_fused,f_neg_J)
                contrastive = d_ap / (d_aA + d_at + d_aJ + 1e-7)
            else:
                contrastive = d_ap

            loss += self.weights[i] * contrastive
            i+=1

        return loss