import logging
import sys
import os
import numpy as np
import torch
from typing import Union, Optional

class Logging:
    """
    OB_GINS 日志类，基于 Python logging 模块，支持标准输出和文件输出，矩阵打印和浮点数格式化。
    """
    _initialized = False

    @staticmethod
    def initialization(logtostderr: bool = True, logtofile: bool = False, filename: Optional[str] = None, debug: bool = False):
        """
        初始化日志系统

        参数:
            logtostderr: 是否输出到标准输出
            logtofile: 是否输出到文件
            filename: 日志文件名，若 logtofile=True 则必须提供
            debug: 是否启用调试日志（对应 C++ 的 DCHECK_IS_ON）
        """
        if Logging._initialized:
            logging.warning("Logging system already initialized.")
            return

        # 设置日志级别
        log_level = logging.DEBUG if debug else logging.INFO

        # 配置日志格式
        log_format = "%(asctime)s [%(levelname)s] %(message)s"
        logging.basicConfig(
            level=log_level,
            format=log_format,
            handlers=[]
        )

        # 添加标准输出处理
        if logtostderr:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(logging.Formatter(log_format))
            logging.getLogger().addHandler(console_handler)

        # 添加文件输出处理
        if logtofile:
            if filename is None:
                raise ValueError("Filename must be provided when logtofile is True.")
            file_handler = logging.FileHandler(filename)
            file_handler.setFormatter(logging.Formatter(log_format))
            logging.getLogger().addHandler(file_handler)

        Logging._initialized = True

        # 日志初始化完成
        logging.info("Logging system initialized with logtostderr=%s, logtofile=%s, debug=%s",
                     logtostderr, logtofile, debug)

    @staticmethod
    def print_matrix(matrix: Union[np.ndarray, torch.Tensor, list], prefix: str = "Matrix: ") -> None:
        """
        打印矩阵，显示行列数，单列矩阵按转置输出

        参数:
            matrix: numpy.ndarray, torch.Tensor 或 list
            prefix: 打印前缀
        """
        # 转换为 numpy 数组以统一处理
        if isinstance(matrix, torch.Tensor):
            matrix = matrix.cpu().numpy()
        elif isinstance(matrix, list):
            matrix = np.array(matrix)
        elif not isinstance(matrix, np.ndarray):
            raise ValueError("Matrix must be numpy.ndarray, torch.Tensor, or list")

        # 获取矩阵形状
        rows, cols = matrix.shape if len(matrix.shape) == 2 else (matrix.shape[0], 1)

        # 打印前缀和形状
        logging.info("%s %dx%d", prefix, rows, cols)

        # 单列矩阵按转置输出
        if cols == 1:
            logging.info("%s", np.array2string(matrix.T, precision=6, suppress_small=True))
        else:
            logging.info("%s", np.array2string(matrix, precision=6, suppress_small=True))

    @staticmethod
    def double_data(data: float) -> str:
        """
        格式化浮点数，保留 6 位小数

        参数:
            data: 浮点数值
        返回:
            格式化后的字符串
        """
        return f"{data:.6f}"
    

# 日志宏定义
LOGI = logging.info
LOGW = logging.warning
LOGE = logging.error
LOGF = logging.critical

# 调试宏（根据环境变量或初始化时的 debug 参数控制）
if os.environ.get("DEBUG_LOGGING", "0") == "1":
    DLOGI = LOGI
    DLOGW = LOGW
    DLOGE = LOGE
    DLOGF = LOGF
else:
    def _noop(*args, **kwargs): pass
    DLOGI = _noop
    DLOGW = _noop
    DLOGE = _noop
    DLOGF = _noop

# demo
# import numpy as np
# from logging import Logging
# from imu_navigation import IMUNavigation, Pose  # 假设上一部分的代码在 imu_navigation.py 中

# # 初始化日志
# Logging.initialization(logtostderr=True, logtofile=True, filename="navigation.log", debug=True)

# # 示例日志
# LOGI("Starting OB_GINS navigation system")
# DLOGI("This is a debug message, only shown when DEBUG_LOGGING=1 or debug=True")

# # 初始化导航
# nav = IMUNavigation()

# # 示例矩阵和向量
# R = np.eye(3)
# t = np.array([100.0, 200.0, -50.0])
# pose = Pose(R=R, t=t)

# # 打印矩阵和向量
# Logging.print_matrix(R, prefix="Rotation Matrix: ")
# Logging.print_matrix(t, prefix="Translation Vector: ")

# # 格式化浮点数
# lat = 0.785398  # 45 度
# LOGI("Latitude: %s radians", Logging.double_data(lat))

# # 导航示例
# origin = np.array([np.pi/4, np.pi/4, 1000.0])
# global_pos = np.array([np.pi/4 + 0.0001, np.pi/4 + 0.0001, 1100.0])
# local = nav.global2local(origin, global_pos, backend="numpy")
# Logging.print_matrix(local, prefix="Local NED Coordinates: ")