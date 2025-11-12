from torch import nn

from GAN import Generator
from Parameter import Parameter


class BaseModel(nn.Module):
    def __init__(self):
        super(BaseModel, self).__init__()
        self.dehaze = Generator()
        self.para = Parameter()

    def forward(self, x):
        G_dehaze = self.dehaze(x)
        P_haze, P_dehaze,other = self.para(x, G_dehaze)
        return G_dehaze, P_haze, P_dehaze,other
