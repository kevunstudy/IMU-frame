from .kf_gins_types import PVA, ImuError, ImuNoise, GINSOptions
from src.common.sensor_types import IMU
from src.common.earth import Earth,WGS84_WIE
import numpy as np
from src.common.rotation import Rotation
import torch

from .kf_gins_types import PVA, ImuError, ImuNoise, GINSOptions,Attitude


class INSMech:
    def insMesh(pvapre:PVA,pvacur:PVA,imupre:IMU,imucur:IMU):
        # perform velocity update, position updata and attitude update in sequence, irreversible order
        # 依次进行速度更新、位置更新、姿态更新, 不可调换顺序
        # print(f"Input pvapre.vel: {pvapre.vel}, imucur.dvel: {imucur.dvel}")
        # vel = INSMech.velUpdate(pvapre, pvacur, imupre, imucur)
        
        # pos = INSMech.posUpdate(pvapre, pvacur, imupre, imucur)
        # att = INSMech.attUpdate(pvapre, pvacur, imupre, imucur)
        # return PVA(vel=vel,pos=pos,att=att)
        pvacur.vel = INSMech.velUpdate(pvapre, pvacur, imupre, imucur)
        pvacur.pos = INSMech.posUpdate(pvapre, pvacur, imupre, imucur)
        pvacur.att = INSMech.attUpdate(pvapre, pvacur, imupre, imucur)
        return pvacur
    
    def posUpdate(pvapre:PVA,pvacur:PVA,imupre:IMU,imucur:IMU):
        # 重新计算中间时刻的速度和位置
        # recompute velocity and position at k-1/2
        midvel = (pvacur.vel + pvapre.vel) / 2
        midpos = pvapre.pos + Earth.DRi(pvapre.pos) @ midvel * imucur.dt / 2
        # 重新计算中间时刻地理参数
        # recompute rmrn, wie_n, wen_n at k-1/2
        rmrn = Earth.meridianPrimeVerticalRadius(midpos[0])

        wen_n = torch.stack([
            midvel[1] / (rmrn[1] + midpos[2]),
            -midvel[0] / (rmrn[0] + midpos[2]),
            -midvel[1] * torch.tan(midpos[0]) / (rmrn[1] + midpos[2])
        ])
        

        # print(torch.cos(midpos[0]))
        # print(torch.tensor(0.0, dtype=torch.float64))
        # print(-WGS84_WIE * torch.sin(midpos[0]))
        wie_n = torch.stack([
            WGS84_WIE * torch.cos(midpos[0]),
            torch.tensor(0.0, dtype=torch.float64),
            -WGS84_WIE * torch.sin(midpos[0])
        ])
        # 重新计算 k时刻到k-1时刻 n系旋转矢量
        # recompute n-frame rotation vector (n(k) with respect to n(k-1)-frame)
        temp1 = (wie_n + wen_n) * imucur.dt
        qnn = Rotation.rotvec2quaternion(temp1)
        # e系转动等效旋转矢量 (k-1时刻k时刻，所以取负号)
        # e-frame rotation vector (e(k-1) with respect to e(k)-frame)
        temp2 = torch.tensor([0, 0, -WGS84_WIE * imucur.dt], dtype=torch.float64)
        qee = Rotation.rotvec2quaternion(temp2)
        # 位置更新完成
        # position update finish
        qne = Earth.qne(pvapre.pos)
        qne = (qee * qne * qnn).normalize()
        # pvacur.pos[2] = pvapre.pos[2] - midvel[2] * imucur.dt
        return Earth.blh(qne, pvapre.pos[2] - midvel[2] * imucur.dt)

    def velUpdate(pvapre:PVA,pvacur:PVA,imupre:IMU,imucur:IMU):
        # 计算地理参数，子午圈半径和卯酉圈半径，地球自转角速度投影到n系, n系相对于e系转动角速度投影到n系，重力值
        # calculate geographic parameters, Meridian and Mao unitary radii,
        # earth rotational angular velocity projected to n-frame,
        # rotational angular velocity of n-frame to e-frame projected to n-frame, and gravity
        rmrn = Earth.meridianPrimeVerticalRadius(pvapre.pos[0])
        wie_n = torch.tensor([
            WGS84_WIE * torch.cos(pvapre.pos[0]),
            0,
            -WGS84_WIE * torch.sin(pvapre.pos[0])
        ], dtype=torch.float64)
        wen_n = torch.tensor([
            pvapre.vel[1] / (rmrn[1] + pvapre.pos[2]),
            -pvapre.vel[0] / (rmrn[0] + pvapre.pos[2]),  # 修正：使用当前高度
            -pvapre.vel[1] * torch.tan(pvapre.pos[0]) / (rmrn[1] + pvapre.pos[2])
        ], dtype=torch.float64)
        gravity = Earth.gravity(pvapre.pos)


        # 旋转效应和双子样划桨效应
        # rotational and sculling motion
        temp1 = torch.linalg.cross(imucur.dtheta, imucur.dvel) / 2
        temp2 = torch.linalg.cross(imupre.dtheta, imucur.dvel) / 12
        temp3 = torch.linalg.cross(imupre.dvel, imucur.dtheta) / 12
        # b系比力积分项
        # velocity increment due to the specific force
        d_vfb = imucur.dvel + temp1 + temp2 + temp3
        # 比力积分项投影到n系
        # velocity increment dut to the specfic force projected to the n-frame
        temp1 = (wie_n + wen_n) * imucur.dt / 2
        cnn = torch.eye(3, dtype=torch.float64) - Rotation.skewSymmetric(temp1)
        d_vfn = cnn @ pvapre.att.cbn @ d_vfb
        # 计算重力/哥式积分项
        # velocity increment due to the gravity and Coriolis force
        gl = torch.tensor([0, 0, gravity], dtype=torch.float64)
        d_vgn = (gl - torch.linalg.cross((2 * wie_n + wen_n), pvapre.vel)) * imucur.dt
        # =============================以下计算是将重力/哥氏积分项投影到中间时刻代替运动过程中变化的重力/哥氏积分项=============================
        # 得到中间时刻速度
        # velocity at k-1/2
        midvel = pvapre.vel + (d_vfn + d_vgn) / 2
        # 外推得到中间时刻位置
        # position extrapolation to k-1/2
        qnn = Rotation.rotvec2quaternion(temp1)
        temp2 = torch.tensor([0, 0, -WGS84_WIE * imucur.dt / 2], dtype=torch.float64)
        qee = Rotation.rotvec2quaternion(temp2)
        qne = Earth.qne(pvapre.pos)
        qne = (qee * qne * qnn).normalize()
        midpos = Earth.blh(qne, pvapre.pos[2] - midvel[2] * imucur.dt / 2)

        # 重新计算中间时刻的rmrn, wie_e, wen_n
        # recompute rmrn, wie_n, and wen_n at k-1/2
        rmrn = Earth.meridianPrimeVerticalRadius(midpos[0])
        wie_n = torch.tensor([
            WGS84_WIE * torch.cos(midpos[0]),
            0,
            -WGS84_WIE * torch.sin(midpos[0])
        ], dtype=torch.float64)
        wen_n = torch.tensor([
            midvel[1] / (rmrn[1] + midpos[2]),
            -midvel[0] / (rmrn[0] + midpos[2]),
            -midvel[1] * torch.tan(midpos[0]) / (rmrn[1] + midpos[2])
        ], dtype=torch.float64)
        temp3 = (wie_n + wen_n) * imucur.dt / 2
        cnn = torch.eye(3, dtype=torch.float64) - Rotation.skewSymmetric(temp3)
        d_vfn = cnn @ pvapre.att.cbn @ d_vfb

        gl = torch.tensor([0, 0, Earth.gravity(midpos)], dtype=torch.float64)
        d_vgn = (gl - torch.linalg.cross((2 * wie_n + wen_n), midvel)) * imucur.dt

        return pvapre.vel + d_vfn + d_vgn

    def attUpdate(pvapre:PVA,pvacur:PVA,imupre:IMU,imucur:IMU):
        #  重新计算中间时刻的速度和位置
        # recompute velocity and position at k-1/2
        midvel = (pvapre.vel + pvacur.vel) / 2
        qne_pre = Earth.qne(pvapre.pos)
        qne_cur = Earth.qne(pvacur.pos)
        temp1 = Rotation.quaternion2vector((qne_cur.inverse() * qne_pre).normalize())
        qne_mid = (qne_pre * Rotation.rotvec2quaternion(temp1 / 2).inverse()).normalize()
        midpos = Earth.blh(qne_mid, (pvacur.pos[2] + pvapre.pos[2]) / 2)
        # 重新计算中间时刻地理参数
        # recompute rmrn, wie_n, wen_n at k-1/2
        rmrn = Earth.meridianPrimeVerticalRadius(midpos[0])
        wie_n = torch.tensor([
            WGS84_WIE * torch.cos(midpos[0]),
            0,
            -WGS84_WIE * torch.sin(midpos[0])
        ], dtype=torch.float64)
        wen_n = torch.tensor([
            midvel[1] / (rmrn[1] + midpos[2]),
            -midvel[0] / (rmrn[0] + midpos[2]),
            -midvel[1] * torch.tan(midpos[0]) / (rmrn[1] + midpos[2])
        ], dtype=torch.float64)
        # 重新计算 k时刻到k-1时刻 b系旋转矢量
        # recompute b-frame rotation vector (b(k) with respect to b(k-1)-frame)
        temp1 = -(wie_n + wen_n) * imucur.dt
        qnn = Rotation.rotvec2quaternion(temp1)

        # 计算b系旋转四元数 补偿二阶圆锥误差
        # b-frame rotation vector (b(k) with respect to b(k-1)-frame)
        # compensate the second-order coning correction term.
        temp1 = imucur.dtheta + torch.linalg.cross(imupre.dtheta, imucur.dtheta) / 12
        qbb = Rotation.rotvec2quaternion(temp1)


        qbn = (qnn * pvapre.att.qbn * qbb).normalize()
        cbn = Rotation.quaternion2matrix(qbn)
        euler = Rotation.matrix2euler(cbn)
        return Attitude(qbn=qbn,cbn=cbn,euler=euler)