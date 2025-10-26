import torch
import torch.nn.functional as F
from .sensor_types import GNSS, IMU, Pose
import math
from src.common.quaterniond import Quaterniond

# WGS84椭球模型参数
# NOTE:如果使用其他椭球模型需要修改椭球参数
WGS84_WIE = 7.2921151467E-5;       #地球自转角速度
WGS84_F   = 0.0033528106647474805; #扁率
WGS84_RA  = 6378137.0000000000;    #长半轴a
WGS84_RB  = 6356752.3142451793;    #短半轴b
WGS84_GM0 = 398600441800000.00;    #地球引力常数
WGS84_E1  = 0.0066943799901413156; #第一偏心率平方
WGS84_E2  = 0.0067394967422764341; #第二偏心率平方

class Earth:
    def gravity(blh:torch.Tensor):
        lat, lon, h = blh
        sinphi = torch.sin(lat)
        sin2 = sinphi**2
        sin4 = sinphi**4
        sin6 = sinphi**6
        sin8 = sinphi**8

        # normal gravity at equator, 赤道处正常重力
        gamma_a = 9.7803267715
        # series expansion of normal gravity at given latitude, 给定纬度处正常重力的级数展开
        gamma_0 = gamma_a * (1 + 0.0052790414 * sin2 + 0.0000232718 * sin4 + 0.0000001262 * sin6 +
                                    0.0000000007 * sin8)
        # changes of normal gravity with height, 正常重力随高度变化
        gamma = gamma_0 - (3.086e-6 - 0.000000004 * sin2)*h + 0.72e-12 * (h **2)
        return gamma
    
    # 计算子午圈半径和卯酉圈半径
    def meridianPrimeVerticalRadius(lat:torch.Tensor):
        tmp = torch.sin(lat)
        tmp = tmp**2
        tmp     = 1 - WGS84_E1 * tmp
        sqrttmp = torch.sqrt(tmp)
        return WGS84_RA * (1 - WGS84_E1) / (sqrttmp * tmp), WGS84_RA / sqrttmp
    
    # 计算卯酉圈半径
    def RN(lat:torch.Tensor):
        sinphi = torch.sin(lat)
        W = torch.sqrt(1 - WGS84_E1 * (sinphi**2))
        N = WGS84_RA / W
        return N
    
    # n系(导航坐标系)到e系(地心地固坐标系)转换矩阵
    def cne(blh: torch.Tensor):
        lat, lon, _ = blh
        sin, cos = torch.sin, torch.cos
        sinlat, coslat = sin(lat), cos(lat)
        sinlon, coslon = sin(lon), cos(lon)

        zero = torch.zeros((), dtype=lat.dtype, device=lat.device)

        return torch.tensor([
            [-sinlat * coslon, -sinlon, -coslat * coslon],
            [-sinlat * sinlon, coslon, -coslat * sinlon],
            [coslat, zero, -sinlat]
        ], dtype=lat.dtype, device=lat.device)
    
    # n系(导航坐标系)到e系(地心地固坐标系)转换四元数
    def qne(blh):
        """
        n系(导航坐标系) -> e系(地心地固坐标系) 转换四元数
        blh: [lat(rad), lon(rad), h]  # 输入必须是弧度
        backend: "math" | "numpy" | "torch"
        """
        lat, lon, h = blh

        coslon = torch.cos(lon * 0.5)
        sinlon = torch.sin(lon * 0.5)
        coslat = torch.cos(-math.pi * 0.25 - lat * 0.5)
        sinlat = torch.sin(-math.pi * 0.25 - lat * 0.5)

        q = Quaterniond([coslat * coslon,
                        -sinlat * sinlon,
                        sinlat * coslon,
                        coslat * sinlon])
        return q.normalize()
    

    # 从n系到e系转换四元数得到纬度和经度
    def blh( q:Quaterniond, height:torch.tensor, backend="numpy"):
        """
        从 n系->e系 四元数恢复纬度、经度
        q: 四元数 [w, x, y, z]
        height: 高度
        backend: "math" | "numpy" | "torch"
        """
        w, x, y, z = q.data
        lat = -2 * torch.atan(y / w) - math.pi * 0.5
        lon =  2 * torch.atan2(z, w)
        return torch.stack([lat, lon, height.clone().detach()])
    
    # 大地坐标(纬度、经度和高程)转地心地固坐标
    def blh2ecef( blh):
        """
        大地坐标 (lat, lon, h) -> ECEF (x, y, z)
        输入: blh = [lat(rad), lon(rad), h(m)]
        输出: [x, y, z] (与 backend 对应类型)
        """
        lat, lon, h = blh
        
        sinlat = torch.sin(lat); coslat = torch.cos(lat)
        sinlon = torch.sin(lon); coslon = torch.cos(lon)
        rn = Earth.RN(lat)
        rnh = rn + h
        x = rnh * coslat * coslon
        y = rnh * coslat * sinlon
        z = (rnh - rn * WGS84_E1) * sinlat

        return torch.stack([x, y, z], device=blh.device)
    

    # 地心地固坐标转大地坐标
    def ecef2blh(ecef):
        # 计算水平投影距离 p
        p = torch.sqrt(ecef[0]**2 + ecef[1]**2)
        if p < 1e-10:  # 靠近地极，p ≈ 0
            lat = torch.sign(ecef[2]) * torch.pi / 2
            lon = torch.tensor(0.0, dtype=torch.float64)
            h = torch.abs(ecef[2]) - WGS84_RA * torch.sqrt(1.0 - WGS84_E1)
            return torch.tensor([lat, lon, h], dtype=torch.float64)
        # 初始化
        lat, lon, h = 0.0, 0.0, 0.0
        max_iter = 100
        h2 = h
        # 初始纬度估计

        lat = torch.atan(ecef[2] / (p * (1.0 - WGS84_E1)))
        lon = 2.0 * torch.atan2(ecef[1], ecef[0] + p)

        # 迭代更新纬度和高度
        for _ in range(max_iter):
            h_prev = h
            rn = Earth.RN(lat)  # 主垂曲率半径
            h = p / torch.cos(lat) - rn
            lat = torch.atan(ecef[2] / (p * (1.0 - WGS84_E1 * rn / (rn + h))))
            if torch.abs(h - h_prev) <= 1e-4:
                break
        else:
            print(f"Warning: ecef2blh did not converge after {max_iter} iterations")
        
        return torch.tensor([lat, lon, h], dtype=torch.float64)
    

    # n系相对位置转大地坐标相对位置
    def DRi(blh):
        """
        计算从大地坐标变化率到导航系速度的转换矩阵 D_ri（仅支持 PyTorch 后端）
        参数:
            blh: [lat, lon, h] 大地坐标 (纬度弧度, 经度弧度, 高度米)，torch.Tensor 形状为 (3,)
        返回:
            3x3 矩阵 D_ri（torch.Tensor）
        """
        # 输入验证
        blh = torch.as_tensor(blh, dtype=torch.float64)
        if blh.shape != (3,):
            raise ValueError(f"Expected blh to be a 3-element tensor, got shape {blh.shape}")

        # 计算 R_M 和 R_N
        rmn = Earth.meridianPrimeVerticalRadius(blh[0])

        # 构造对角矩阵元素
        diag_elements = torch.tensor([
            1.0 / (rmn[0] + blh[2]),  # 纬度方向
            1.0 / ((rmn[1] + blh[2]) * torch.cos(blh[0])),  # 经度方向
            -1.0  # 高度方向
        ], dtype=torch.float64)

        # 返回对角矩阵
        return torch.diag(diag_elements)
    
    # 大地坐标相对位置转n系相对位置
    def DR(blh):
        rmn = Earth.meridianPrimeVerticalRadius(blh[0])
        # 构造对角矩阵元素
        diag_elements = torch.tensor([
            rmn[0] + blh[2],  # 纬度方向
            (rmn[1] + blh[2]) * torch.cos(blh[0]),  # 经度方向
            -1.0  # 高度方向
        ], dtype=torch.float64)    
        # 返回对角矩阵
        return torch.diag(diag_elements)    
    

    # 局部坐标(在origin处展开)转大地坐标
    def local2global(origin, local):
        ecef0 = Earth.blh2ecef(origin)
        cn0e =  Earth.cne(origin)
        ecef1 = ecef0 + cn0e @ local
        blh1  = Earth.ecef2blh(ecef1)
        return blh1
    
    # 大地坐标转局部坐标(在origin处展开)
    def global2local(origin, global_):
        ecef0 = Earth.blh2ecef(origin)
        cn0e  = Earth.cne(origin)
        ecef1 = Earth.blh2ecef(global_)
        return cn0e.T @ (ecef1 - ecef0)
    
    def local2global_Pose(origin, local:Pose):
        ecef0 = Earth.blh2ecef(origin)
        cn0e  = Earth.cne(origin)
        ecef1 = ecef0 + cn0e @ local.t
        blh1  = Earth.ecef2blh(ecef1)
        cn1e  = Earth.cne(blh1)
        return Pose(t=blh1,R=cn1e.T @ cn0e @ local.R)
    
    def global2local_Pose(origin, global_:Pose):
        ecef0 = Earth.blh2ecef(origin)
        cn0e  = Earth.cne(origin)
        ecef1 = Earth.blh2ecef(global_.t)
        cn1e  = Earth.cne(global_.t)
        return Pose(t=cn0e.T @ (ecef1 - ecef0),R=cn0e.T @ cn1e @ global_.R)


    # 地球自转角速度投影到e系
    def iewe(self):
        return torch.tensor([0.0, 0.0, WGS84_WIE], dtype=torch.float64)
    
    # 地球自转角速度投影到n系
    def iewn(self, lat = None,origin = None,local = None):
        if local is not None and local is not None:
            global_ = Earth.local2global(origin, local)
            lat = global_[0] 
        return torch.tensor([WGS84_WIE * torch.cos(lat), 0, -WGS84_WIE * torch.sin(lat)], dtype=torch.float64, device=lat.device)   
    
    # n系相对于e系转动角速度投影到n系
    def enwn(vel,rmn = None,blh = None,origin = None,local = None):
        if local is not None and local is not None:    
            global_ = Earth.local2global(origin, local)
            rmn = Earth.meridianPrimeVerticalRadius(global_[0])             
        return torch.tensor([vel[1] / (rmn[1] + blh[2]),  
                             -vel[0] / (rmn[0] + blh[2]),
                               -vel[1] * torch.tan(blh[0]) / (rmn[1] + blh[2])], 
                               dtype=torch.float64, device=origin.device)   