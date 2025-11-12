import torch
from torch import nn
import torchvision.transforms.functional as F
from torchvision.utils import save_image
from PIL import Image
from torchvision.transforms import transforms

class ResnetBlock(nn.Module):

    def __init__(self, dim, down=True, first=False, levels=3, bn=False):
        super(ResnetBlock, self).__init__()
        blocks = []
        for i in range(levels):
            blocks.append(Block(dim=dim, bn=bn))
        self.res = nn.Sequential(
            *blocks
        ) if not first else None
        self.downsample_layer = nn.Sequential(
            nn.InstanceNorm2d(dim, eps=1e-6) if not bn else nn.BatchNorm2d(dim, eps=1e-6),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim * 2, kernel_size=3, stride=2)
        ) if down else None
        self.stem = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(dim, 64, kernel_size=7),
            nn.InstanceNorm2d(64, eps=1e-6)
        ) if first else None

    def forward(self, x):
        if self.stem is not None:
            out = self.stem(x)
            return out
        out = x + self.res(x)
        if self.downsample_layer is not None:
            out = self.downsample_layer(out)
        return out


class Block(nn.Module):

    def __init__(self, dim, bn=False):
        super(Block, self).__init__()

        conv_block = []
        conv_block += [nn.ReflectionPad2d(1)]
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=0),
                       nn.InstanceNorm2d(dim) if not bn else nn.BatchNorm2d(dim, eps=1e-6),
                       nn.LeakyReLU()]

        conv_block += [nn.ReflectionPad2d(1)]
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=0),
                       nn.InstanceNorm2d(dim) if not bn else nn.BatchNorm2d(dim, eps=1e-6)]

        self.conv_block = nn.Sequential(*conv_block)

    def forward(self, x):
        out = x + self.conv_block(x)
        return out


class PALayer(nn.Module):

    def __init__(self, channel):
        super(PALayer, self).__init__()
        self.pa = nn.Sequential(
            nn.Conv2d(channel, channel // 8, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // 8, 1, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.pa(x)
        return x * y


class ConvBlock(nn.Module):

    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True,
                 bn=False, bias=False):
        super(ConvBlock, self).__init__()
        self.out_channels = out_planes
        self.relu = nn.LeakyReLU(inplace=False) if relu else None
        self.pad = nn.ReflectionPad2d(padding)
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=0,
                              dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.InstanceNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if not bn else nn.BatchNorm2d(
            out_planes, eps=1e-5, momentum=0.01, affine=True)

    def forward(self, x):
        if self.relu is not None:
            x = self.relu(x)
        x = self.pad(x)
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        return x


class Fusion_Block(nn.Module):

    def __init__(self, channel, bn=False, res=False):
        super(Fusion_Block, self).__init__()
        self.bn = nn.InstanceNorm2d(channel, eps=1e-5, momentum=0.01, affine=True) if not bn else nn.BatchNorm2d(
            channel, eps=1e-5, momentum=0.01, affine=True)
        self.merge = nn.Sequential(
            ConvBlock(channel, channel, kernel_size=(3, 3), stride=1, padding=1),
            nn.LeakyReLU(inplace=False)
        ) if not res else None
        self.block = ResnetBlock(channel, down=False, levels=2, bn=bn) if res else None

    def forward(self, o, s):
        o_bn = self.bn(o) if self.bn is not None else o
        x = o_bn + s
        if self.merge is not None:
            x = self.merge(x)
        if self.block is not None:
            x = self.block(x)
        return x


class FE_Block(nn.Module):

    def __init__(self, plane1, plane2, res=True):
        super(FE_Block, self).__init__()
        self.dsc = ConvBlock(plane1, plane2, kernel_size=(3, 3), stride=2, padding=1, relu=False)

        self.merge = nn.Sequential( 
            ConvBlock(plane2, plane2, kernel_size=(3, 3), stride=1, padding=1),
            nn.LeakyReLU(inplace=False)
        ) if not res else None
        self.block = ResnetBlock(plane2, down=False, levels=2) if res else None

    def forward(self, p, s):
        x = s + self.dsc(p)
        if self.merge is not None:
            x = self.merge(x)
        if self.block is not None:
            x = self.block(x)
        return x


class Iter_Downsample(nn.Module):
    def __init__(self, ):
        super(Iter_Downsample, self).__init__()
        self.ds1 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        self.ds2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)

    def forward(self, x):
        x1 = self.ds1(x)
        x2 = self.ds2(x1)
        return x, x1, x2


class CALayer(nn.Module):

    def __init__(self, channel):
        super(CALayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.ca = nn.Sequential(
            nn.Conv2d(channel, channel // 8, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // 8, channel, 1, padding=0, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.ca(y)
        return x * y


class ConvGroups(nn.Module):

    def __init__(self, in_planes, bn=False):
        super(ConvGroups, self).__init__()
        self.iter_ds = Iter_Downsample()
        self.lcb1 = nn.Sequential(
            ConvBlock(in_planes, 16, kernel_size=(3, 3), padding=1), ConvBlock(16, 16, kernel_size=1, stride=1),
            ConvBlock(16, 16, kernel_size=(3, 3), padding=1, bn=bn),
            ConvBlock(16, 64, kernel_size=1, bn=bn, relu=False))
        self.lcb2 = nn.Sequential(
            ConvBlock(in_planes, 32, kernel_size=(3, 3), padding=1), ConvBlock(32, 32, kernel_size=1),
            ConvBlock(32, 32, kernel_size=(3, 3), padding=1), ConvBlock(32, 32, kernel_size=1, stride=1, bn=bn),
            ConvBlock(32, 32, kernel_size=(3, 3), padding=1, bn=bn),
            ConvBlock(32, 128, kernel_size=1, bn=bn, relu=False))
        self.lcb3 = nn.Sequential(
            ConvBlock(in_planes, 64, kernel_size=(3, 3), padding=1), ConvBlock(64, 64, kernel_size=1),
            ConvBlock(64, 64, kernel_size=(3, 3), padding=1), ConvBlock(64, 64, kernel_size=1, bn=bn),
            ConvBlock(64, 64, kernel_size=(3, 3), padding=1, bn=bn),
            ConvBlock(64, 256, kernel_size=1, bn=bn, relu=False))

    def forward(self, x):
        img1, img2, img3 = self.iter_ds(x)
        s1 = self.lcb1(img1)
        s2 = self.lcb2(img2)
        s3 = self.lcb3(img3)
        return s1, s2, s3


def padding_image(image, h, w):
    assert h >= image.size(2)
    assert w >= image.size(3)
    padding_top = (h - image.size(2)) // 2
    padding_down = h - image.size(2) - padding_top
    padding_left = (w - image.size(3)) // 2
    padding_right = w - image.size(3) - padding_left
    out = torch.nn.functional.pad(image, (padding_left, padding_right, padding_top, padding_down), mode='reflect')
    return out, padding_left, padding_left + image.size(3), padding_top, padding_top + image.size(2)

def cut_image(image, patch_num):
    Batch, height, width, Channel = image.shape[0], image.shape[2], image.shape[3], image.shape[1]
    item_width = int(width / patch_num)
    item_height = int(height / patch_num)
    box_list = []
    # (left, upper, right, lower)
    for i in range(0, patch_num):  # 两重循环，生成n张图片基于原图的位置
        for j in range(0, patch_num):
            # print((i*item_width,j*item_width,(i+1)*item_width,(j+1)*item_width))
            # box = (j * item_width, i * item_height, (j + 1) * item_width, (i + 1) * item_height)
            # box = [i * item_height,j * item_width,(i + 1) * item_height,(j + 1) * item_width]
            box = [i * item_height, j * item_width, item_width, item_width]
            box_list.append(box)
    #print(box_list)

    image_list = [F.crop(image, *box) for box in box_list]  # Image.crop(left, up, right, below)
    return image_list  # 包含一个batch中裁剪的所有图片


import torch
import torchvision.transforms.functional as F


def get_random_crop_params(orig_h: int, orig_w: int, crop_h: int, crop_w: int):
    """
    生成随机裁剪参数（可复用的偏移量）

    Args:
        orig_h: 原始高度
        orig_w: 原始宽度
        crop_h: 裁剪高度
        crop_w: 裁剪宽度

    Returns:
        (top, left): 裁剪起始坐标
    """
    if orig_h < crop_h or orig_w < crop_w:
        raise ValueError(f"原始尺寸({orig_h}x{orig_w})小于裁剪尺寸({crop_h}x{crop_w})")

    max_y = orig_h - crop_h
    max_x = orig_w - crop_w

    top = torch.randint(0, max_y + 1, (1,)).item()
    left = torch.randint(0, max_x + 1, (1,)).item()

    return top, left


def save_images_from_list(image_list, output_folder, base_name='image'):

    import os
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for i, img in enumerate(image_list):
        filename = f"{base_name}_{i}.png"
        filepath = os.path.join(output_folder, filename)
        save_image(img.data[:1], filepath)
        print(f"Saved: {filepath}")


def multi_crop_consistency(image_batches, patch_num, crop_size=224):
    """
    对多个批次应用相同的一组随机裁剪位置

    Args:
        image_batches: 批次列表 [batch1, batch2, ...]
        crop_size: 裁剪尺寸
        num_crops: 每个批次生成的裁剪数量

    Returns:
        cropped_batches: 裁剪后的批次列表
    """
    # 获取参考尺寸（假设所有批次尺寸相同）
    _, _, h, w = image_batches[0].shape

    # 生成一组固定的裁剪位置
    crop_params = [
        get_random_crop_params(h, w, crop_size, crop_size)
        for _ in range(patch_num)
    ]

    # 对每个批次应用相同的裁剪位置组
    results = []

    for image in image_batches:
        # 对当前批次应用所有裁剪位置
        batch_crops = [
            F.crop(image, top, left, crop_size, crop_size)
            for top, left in crop_params
        ]
        results.append(batch_crops)

    return results









if __name__ == '__main__':
    img = Image.open(r'D:\Datasets\NH21\test\hazy\22.png')
    img = transforms.ToTensor()(img)
    img = img.unsqueeze(0)

    images = cut_image(img,8)
    save_images_from_list(images, 'output_images')

#batch_list = [batch1, batch2, batch3]  # 三个不同批次
#cropped_results = multi_crop_consistency(batch_list, 224, 5)