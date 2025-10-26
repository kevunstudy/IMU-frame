import torch
from dataclasses import dataclass
from src.common.logging import Logging, LOGI
from src.common.quaterniond import Quaterniond
# 角度转换常量
R2D = 180.0 / torch.pi  # 弧度转度
D2R = torch.pi / 180.0  # 度转弧度

@dataclass
class Attitude:
    """
    姿态结构体：表示导航系到机体系的姿态
    """
    qbn:  Quaterniond  # 四元数 [w, x, y, z]
    cbn: torch.Tensor  # 旋转矩阵
    euler: torch.Tensor  # 欧拉角 [roll, pitch, yaw] (弧度)

    def __post_init__(self):
        """验证和规范化输入"""
  
        self.cbn = self.cbn.to(dtype=torch.float64)
        self.euler = self.euler.to(dtype=torch.float64)

        # if self.qbn.shape != (4,):
        #     raise ValueError(f"qbn must be a 4-element vector, got shape {self.qbn.shape}")
        if self.cbn.shape != (3, 3):
            raise ValueError(f"cbn must be a 3x3 matrix, got shape {self.cbn.shape}")
        if self.euler.shape != (3,):
            raise ValueError(f"euler must be a 3-element vector, got shape {self.euler.shape}")

        self.qbn = self.qbn.normalize()


@dataclass
class PVA:
    """
    位置速度姿态结构体
    """
    pos: torch.Tensor # 位置 [lat, lon, alt] (弧度, 弧度, 米)
    vel: torch.Tensor  # 速度 [vx, vy, vz] (米/秒)
    att: Attitude  # 姿态

    def __post_init__(self):

        self.pos = self.pos.to(dtype=torch.float64)
        self.vel = self.vel.to(dtype=torch.float64)

        if self.pos.shape != (3,):
            raise ValueError(f"pos must be a 3-element vector, got shape {self.pos.shape}")
        if self.vel.shape != (3,):
            raise ValueError(f"vel must be a 3-element vector, got shape {self.vel.shape}")


@dataclass
class ImuError:
    """
    IMU 误差结构体
    """
    gyrbias: torch.Tensor  # 陀螺仪零偏 (弧度/秒)
    accbias: torch.Tensor  # 加速度计零偏 (米/秒^2)
    gyrscale: torch.Tensor  # 陀螺仪比例因子误差
    accscale: torch.Tensor  # 加速度计比例因子误差

    def __post_init__(self):
        self.gyrbias = self.gyrbias.to(dtype=torch.float64)
        self.accbias = self.accbias.to(dtype=torch.float64)
        self.gyrscale = self.gyrscale.to(dtype=torch.float64)
        self.accscale = self.accscale.to(dtype=torch.float64)

        if self.gyrbias.shape != (3,):
            raise ValueError(f"gyrbias must be a 3-element vector, got shape {self.gyrbias.shape}")
        if self.accbias.shape != (3,):
            raise ValueError(f"accbias must be a 3-element vector, got shape {self.accbias.shape}")
        if self.gyrscale.shape != (3,):
            raise ValueError(f"gyrscale must be a 3-element vector, got shape {self.gyrscale.shape}")
        if self.accscale.shape != (3,):
            raise ValueError(f"accscale must be a 3-element vector, got shape {self.accscale.shape}")
        

@dataclass
class NavState:
    """
    导航状态结构体
    """
    pos: torch.Tensor  # 位置 [lat, lon, alt] (弧度, 弧度, 米)
    vel: torch.Tensor  # 速度 [vx, vy, vz] (米/秒)
    euler: torch.Tensor  # 欧拉角 [roll, pitch, yaw] (弧度)
    imuerror: ImuError  # IMU 误差

    def __post_init__(self):

        self.pos = self.pos.to(dtype=torch.float64)
        self.vel = self.vel.to(dtype=torch.float64)
        self.euler = self.euler.to(dtype=torch.float64)

        if self.pos.shape != (3,):
            raise ValueError(f"pos must be a 3-element vector, got shape {self.pos.shape}")
        if self.vel.shape != (3,):
            raise ValueError(f"vel must be a 3-element vector, got shape {self.vel.shape}")
        if self.euler.shape != (3,):
            raise ValueError(f"euler must be a 3-element vector, got shape {self.euler.shape}")
        

@dataclass
class ImuNoise:
    """
    IMU 噪声参数结构体
    """
    arw: torch.Tensor  # 角随机游走 (弧度/√秒)
    vrw: torch.Tensor  # 速度随机游走 (米/秒/√秒)
    gbstd: torch.Tensor  # 陀螺仪零偏标准差 (弧度/秒)
    abstd: torch.Tensor  # 加速度计零偏标准差 (米/秒^2)
    gsstd: torch.Tensor  # 陀螺仪比例因子标准差
    asstd: torch.Tensor  # 加速度计比例因子标准差
    corrtime: torch.Tensor  # 相关时间 (秒)

    def __post_init__(self):

        self.arw = self.arw.to(dtype=torch.float64)
        self.vrw = self.vrw.to(dtype=torch.float64)
        self.gbstd = self.gbstd.to(dtype=torch.float64)
        self.abstd = self.abstd.to(dtype=torch.float64)
        self.gsstd = self.gsstd.to(dtype=torch.float64)
        self.asstd = self.asstd.to(dtype=torch.float64)

        if self.arw.shape != (3,):
            raise ValueError(f"arw must be a 3-element vector, got shape {self.arw.shape}")
        if self.vrw.shape != (3,):
            raise ValueError(f"vrw must be a 3-element vector, got shape {self.vrw.shape}")
        if self.gbstd.shape != (3,):
            raise ValueError(f"gbstd must be a 3-element vector, got shape {self.gbstd.shape}")
        if self.abstd.shape != (3,):
            raise ValueError(f"abstd must be a 3-element vector, got shape {self.abstd.shape}")
        if self.gsstd.shape != (3,):
            raise ValueError(f"gsstd must be a 3-element vector, got shape {self.gsstd.shape}")
        if self.asstd.shape != (3,):
            raise ValueError(f"asstd must be a 3-element vector, got shape {self.asstd.shape}")
        if self.corrtime < 0:
            raise ValueError(f"corrtime must be non-negative, got {self.corrtime}")


@dataclass
class GINSOptions:
    """
    KF-GINS 配置参数结构体
    """
    imupath: str  # IMU 数据文件路径
    gnsspath: str  # GNSS 数据文件路径
    outputpath: str  # 输出路径
    imudatalen: int  # IMU 数据长度
    imudatarate: float  # IMU 数据率 (Hz)
    starttime: float  # 开始时间 (秒)
    endtime: float  # 结束时间 (秒, -1 表示直到文件末尾)
    initstate: NavState  # 初始导航状态
    initstate_std: NavState  # 初始导航状态标准差
    imunoise: ImuNoise  # IMU 噪声参数
    antlever: torch.Tensor  # 天线杠杆臂 (米)

    def __post_init__(self):

        self.antlever = self.antlever.to(dtype=torch.float64)

        if self.antlever.shape != (3,):
            raise ValueError(f"antlever must be a 3-element vector, got shape {self.antlever.shape}")
        if not isinstance(self.imupath, str):
            raise ValueError(f"imupath must be a string, got {type(self.imupath)}")
        if not isinstance(self.gnsspath, str):
            raise ValueError(f"gnsspath must be a string, got {type(self.gnsspath)}")
        if not isinstance(self.outputpath, str):
            raise ValueError(f"outputpath must be a string, got {type(self.outputpath)}")
        if not isinstance(self.imudatalen, int):
            raise ValueError(f"imudatalen must be an integer, got {type(self.imudatalen)}")
        if self.imudatarate <= 0:
            raise ValueError(f"imudatarate must be positive, got {self.imudatarate}")
        if self.starttime < 0:
            raise ValueError(f"starttime must be non-negative, got {self.starttime}")

    def print_options(self):
        LOGI("---------------KF-GINS Options:---------------")
        LOGI(" - Data Paths:")
        LOGI("\t- IMU data path: %s", self.imupath)
        LOGI("\t- GNSS data path: %s", self.gnsspath)
        LOGI("\t- Output path: %s", self.outputpath)
        LOGI("\t- IMU data length: %d", self.imudatalen)
        LOGI("\t- IMU data rate: %.2f Hz", self.imudatarate)
        LOGI("\t- Start time: %.2f s", self.starttime)
        LOGI("\t- End time: %s", "until end" if self.endtime == -1 else f"{self.endtime:.2f} s")
        
        LOGI(" - Initial State:")
        pos = self.initstate.pos
        if isinstance(pos, torch.Tensor):
            pos = pos.cpu().numpy()
        LOGI("\t- initial position: %.12f  %.12f  %.6f [deg, deg, m]",
             pos[0] * R2D, pos[1] * R2D, pos[2])
        Logging.print_matrix(self.initstate.vel, prefix="\t- initial velocity: ")
        Logging.print_matrix(self.initstate.euler * R2D, prefix="\t- initial attitude: ")
        Logging.print_matrix(self.initstate.imuerror.gyrbias * R2D * 3600, prefix="\t- initial gyrbias: ")
        Logging.print_matrix(self.initstate.imuerror.accbias * 1e5, prefix="\t- initial accbias: ")
        Logging.print_matrix(self.initstate.imuerror.gyrscale * 1e6, prefix="\t- initial gyrscale: ")
        Logging.print_matrix(self.initstate.imuerror.accscale * 1e6, prefix="\t- initial accscale: ")

        LOGI(" - Initial State STD:")
        Logging.print_matrix(self.initstate_std.pos, prefix="\t- initial position std: ")
        Logging.print_matrix(self.initstate_std.vel, prefix="\t- initial velocity std: ")
        Logging.print_matrix(self.initstate_std.euler * R2D, prefix="\t- initial attitude std: ")
        Logging.print_matrix(self.initstate_std.imuerror.gyrbias * R2D * 3600, prefix="\t- initial gyrbias std: ")
        Logging.print_matrix(self.initstate_std.imuerror.accbias * 1e5, prefix="\t- initial accbias std: ")
        Logging.print_matrix(self.initstate_std.imuerror.gyrscale * 1e6, prefix="\t- initial gyrscale std: ")
        Logging.print_matrix(self.initstate_std.imuerror.accscale * 1e6, prefix="\t- initial accscale std: ")

        LOGI(" - IMU noise:")
        Logging.print_matrix(self.imunoise.arw * R2D * 60, prefix="\t- arw: ")
        Logging.print_matrix(self.imunoise.vrw * 60, prefix="\t- vrw: ")
        Logging.print_matrix(self.imunoise.gbstd * R2D * 3600, prefix="\t- gyrbias std: ")
        Logging.print_matrix(self.imunoise.abstd * 1e5, prefix="\t- accbias std: ")
        Logging.print_matrix(self.imunoise.gsstd * 1e6, prefix="\t- gyrscale std: ")
        Logging.print_matrix(self.imunoise.asstd * 1e6, prefix="\t- accscale std: ")
        LOGI("\t- correlation time: %.6f [h]", self.imunoise.corrtime / 3600.0)

        Logging.print_matrix(self.antlever, prefix="\t- Antenna leverarm: ")
        LOGI("")