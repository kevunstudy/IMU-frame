import numpy as np
import math
import torch
from dataclasses import dataclass
from typing import Optional, Union, List

@dataclass
class GNSS:
    time: torch.Tensor  # 时间戳 (秒)
    blh: Union[torch.Tensor]  # 经纬高 [lat, lon, h] (弧度, 弧度, 米)
    std: Union[torch.Tensor]  # 经纬高标准差 (弧度, 弧度, 米)
    isvalid: torch.Tensor  # 是否有效

@dataclass
class IMU:
    time: torch.Tensor  # 时间戳 (秒)
    dt: torch.Tensor  # 时间间隔 (秒)
    dtheta: Union[torch.Tensor]  # 角增量 [dx, dy, dz] (弧度)
    dvel: Union[torch.Tensor]  # 速度增量 [dvx, dvy, dvz] (米)
    odovel: torch.Tensor  # 里程计增量 (米)

    def print_imu(self):
        print(f"time: {self.time}, dt: {self.dt}")
        print(f"dtheta: {self.dtheta}")
        print(f"dvel: {self.dvel}")
        print(f"odovel: {self.odovel}")


@dataclass
class Pose:
    R: Union[torch.Tensor]  # 旋转矩阵 (导航系到机体系)
    t: Union[torch.Tensor]  # 平移向量 [x_N, y_E, z_D] (米)


