import os
import argparse

import torch
from thop import profile


class Options:
    def __init__(self):
        self.parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    def initialize(self):
        self.parser.add_argument('--train_root', default=r'D:\Datasets\NH21/train',help='Training path')
        self.parser.add_argument('--test_root', default=r'D:\Datasets\NH21\test', help='Testing path')
        self.parser.add_argument('--batch_size', type=int, default=4, help='input batch size')
        self.parser.add_argument('--epochs', type=int, default=10000, help='Total number of training')
        self.parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate')
        self.parser.add_argument('--patch_num', type=int, default=4, help='Square it to a patch_number')
        self.parser.add_argument('--crop_size', type=int, default=128, help='crop size')
        self.parser.add_argument('--device', type=str, default='0', help='GPU id')
        self.parser.add_argument('--is_continue', default=True, help='Whether to continue')
        self.parser.add_argument('--model_path', default='./model/best_model.pth', help='Loading model')
        self.parser.add_argument('--test_model_path', default='./model/best_model.pth', help='Loading test model')
        self.parser.add_argument('--out_hazy_path', default='./images/input')
        self.parser.add_argument('--d_out_size', type=int,default=30, help='discriminator output shape')
        self.parser.add_argument('--out_clear_path', default='./images/clear')
        self.parser.add_argument('--out_log_path', default='./Log/log_train')
        return self.parser.parse_args(),self.parser.parse_known_args()

    def print_args(self, args, models=None):
        """打印所有参数和模型信息"""
        print("\n============ 运行参数 ============")
        for arg in vars(args):
            print(f"{arg:>15}: {getattr(args, arg)}")

        # 如果有模型，打印模型信息
        if models:
            print("\n============ 模型信息 ============")
            #total_params = 0
            # if isinstance(models, dict):
            #     # 处理多个模型的情况
            #     for name, model in models.items():
            #         model_params = self.calculate_parameters(model)
            #         print(f"{name:>15}: {model_params:,} 参数")
            #         total_params += model_params
            # elif isinstance(models, nn.Module):
            #     # 处理单个模型的情况
            flops, flops_g,total_params = self.calculate(models)
            #model_params_m = total_params / 1e6  # 转换为M单位

            print(f"{'Params':>15}: {total_params:,} ({self.format_params(total_params)})")
            print(f"{'FLOPs':>15}: {flops:,} ({flops_g:.2f}G)")

            #print(f"{'总计':>15}: {total_params:,} 参数")

        print("\n===================================\n")

    # 在GPU上计算FLOPs
    def calculate(self, model, input_shape=(1,3,256,256)):
        """计算模型的FLOPs（考虑设备）"""
        # 创建输入张量并移到设备
        input_tensor = torch.randn(input_shape).cuda()

        # 使用thop计算FLOPs
        flops, params = profile(model, inputs=(input_tensor,), verbose=False)

        # 转换为GMac单位
        flops_g = flops / 1e9

        return flops, flops_g,params
    @staticmethod
    def format_params(params):
        """格式化参数数量显示（带千分位和单位）"""
        if params >= 1e6:
            return f"{params / 1e6:.2f}M"
        elif params >= 1e3:
            return f"{params / 1e3:.1f}K"
        else:
            return f"{params}"

option = Options()
args,(opt,_) = option.initialize()


if not os.path.exists('./model'):
    os.makedirs('./model')
if not os.path.exists('./Log/max_log'):
    os.makedirs('./Log/max_log')
if not os.path.exists(opt.out_log_path):
    os.makedirs(opt.out_log_path)
if not os.path.exists(opt.out_hazy_path):
    os.makedirs(opt.out_hazy_path)
if not os.path.exists(opt.out_clear_path):
    os.makedirs(opt.out_clear_path)



