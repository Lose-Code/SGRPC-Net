import math
import torch
from torch import nn
#from torchstat import stat  # 查看网络参数

class Mix(nn.Module):
    def __init__(self, m=-0.80):
        super(Mix, self).__init__()
        w = torch.nn.Parameter(torch.FloatTensor([m]), requires_grad=True)
        w = torch.nn.Parameter(w, requires_grad=True)
        self.w = w
        self.mix_block = nn.Sigmoid()

    def forward(self, fea1, fea2):
        mix_factor = self.mix_block(self.w)
        out = fea1 * mix_factor.expand_as(fea1) + fea2 * (1 - mix_factor.expand_as(fea2))
        return out





class Attention(nn.Module):
    def __init__(self, channel,b=1, gamma=2):
        super(Attention, self).__init__()
        self.pool_h_mean = nn.AdaptiveAvgPool2d((None, 1))# 保持H维度，压缩W维度到1
        self.pool_w_mean = nn.AdaptiveAvgPool2d((1, None))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.fc = nn.Conv2d(channel, channel, 1, padding=0, bias=True)
        self.conv_mean = nn.Conv2d(channel, channel, kernel_size=1, stride=1, padding=0)
        self.bn_mean = nn.BatchNorm2d(channel)
        t = int(abs((math.log(channel, 2) + b) / gamma))
        k = t if t % 2 else t + 1
        self.conv1 = nn.Conv1d(1, 1, kernel_size=k, padding=int(k / 2), bias=False)
        self.sigmoid = nn.Sigmoid()
        self.mix = Mix()


    def forward(self, x):
        n, c, h, w = x.size()
        # print('3----3', x.size())
        # Mean pooling branch
        x_h_mean = self.pool_h_mean(x)# 形状：[N, C, H, 1]
        x_w_mean = self.pool_w_mean(x).permute(0, 1, 3, 2)# 形状：[N, C, w, 1]
        x_h_mean = self.bn_mean(self.conv_mean(x_h_mean))
        x_w_mean = self.bn_mean(self.conv_mean(x_w_mean))

        F = self.avg_pool(x)# 形状：[N, C, 1, 1]
        F = (self.fc(F))# 形状：[N, C, 1, w]
        F1 = F.expand(n,c,1,h)
        F2 = F.expand(n,c,1,w)

        x_h_mean = torch.matmul(F1,x_h_mean)# 形状：[N, C, 1, 1]
        x_w_mean = torch.matmul(F2,x_w_mean)# 形状：[N, C, 1, 1]
        out1 = self.sigmoid(x_h_mean)
        out2 = self.sigmoid(x_w_mean)
        out = self.mix(out1, out2)
        out = self.conv1(out.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        out = self.sigmoid(out)
        return x*out










if __name__ == '__main__':
    input = torch.rand(1,256,320,448)

    A = Attention(channel=256)
    #stat(A, input_size=[64, 1, 1])
    y = A(input)
    print(y.size())


