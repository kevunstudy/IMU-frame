from src.common.sensor_types import IMU,GNSS
from src.kf_gins.kf_gins_types import PVA, ImuError, ImuNoise, GINSOptions,NavState,Attitude
from src.common.rotation import Rotation
import numpy as np
import torch
from src.kf_gins.insmech import INSMech
from src.common.earth import Earth,WGS84_WIE
import torch.nn as nn
import math



D2R = torch.pi / 180.0
class GIEngine(nn.Module):
    # 状态ID和噪声ID
    # state ID and noise ID
    StateID = {
        'P_ID': 0,
        'V_ID': 3,
        'PHI_ID': 6,
        'BG_ID': 9,
        'BA_ID': 12,
        'SG_ID': 15,
        'SA_ID': 18
    }
    NoiseID = {
        'VRW_ID': 0,
        'ARW_ID': 3,
        'BGSTD_ID': 6,
        'BASTD_ID': 9,
        'SGSTD_ID': 12,
        'SASTD_ID': 15
    }
    RANK      = 21
    NOISERANK = 18
    def __init__(self, options,imu_init):
        super(GIEngine, self).__init__()
        self.options_ = options
        


        self.timestamp_ = nn.Parameter(torch.tensor(0.0, dtype=torch.float64), requires_grad=False)
        # 更新时间对齐误差，IMU状态和观测信息误差小于它则认为两者对齐
        # update time align error
        self.TIME_ALIGN_ERR = nn.Parameter(torch.tensor(0.001, dtype=torch.float64), requires_grad=False)
        
        # IMU和GNSS原始数据
        # raw imudata and gnssdata
        # 初始位置、速度、欧拉角
        # self.pos = nn.Parameter(
        #     torch.tensor([
        #         self.options_['initpos'][0] * D2R,
        #         self.options_['initpos'][1] * D2R,
        #         self.options_['initpos'][2]
        #     ], dtype=torch.float64), 
        #     requires_grad=False
        # )
        # self.vel = nn.Parameter(
        #     torch.tensor(self.options_['initvel'], dtype=torch.float64),
        #     requires_grad=False
        # )
        # self.euler = nn.Parameter(
        #     torch.tensor(self.options_['initatt'], dtype=torch.float64) * D2R,
        #     requires_grad=False
        # )
        
        # # 初始化上一刻PVA
        self.pos_pre = nn.Parameter(
            torch.tensor([
                self.options_['initpos'][0] * D2R,
                self.options_['initpos'][1] * D2R,
                self.options_['initpos'][2]
            ], dtype=torch.float64),
            requires_grad=False
        )
        self.vel_pre = nn.Parameter(
            torch.tensor(self.options_['initvel'], dtype=torch.float64),
            requires_grad=False
        )
        self.euler_pre = nn.Parameter(
            torch.tensor(self.options_['initatt'], dtype=torch.float64) * D2R,
            requires_grad=False
        )

        # 当前时刻的IMU
        self.imu_time = nn.Parameter(imu_init["time"].clone().detach(), requires_grad=False)
        self.dtheta = nn.Parameter(imu_init["dtheta"].clone().detach(), requires_grad=False)
        self.dvel = nn.Parameter(imu_init["dvel"].clone().detach(), requires_grad=False)
        self.imu_dt = nn.Parameter(torch.tensor(0.0, dtype=torch.float64), requires_grad=False)    
        # 当前时刻的GNSS
        self.GNSS_time = nn.Parameter(torch.tensor(0.0, dtype=torch.float64), requires_grad=False)
        self.blh = nn.Parameter(torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64), requires_grad=False)
        self.blh_std = nn.Parameter(torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64), requires_grad=False)
        self.GNSSisvalid = nn.Parameter(torch.tensor(False, dtype=torch.bool), requires_grad=False)

        # 初始状态标准差
        self.initposstd = nn.Parameter(
            torch.tensor(self.options_['initposstd'], dtype=torch.float64),
            requires_grad=False
        )
        self.initvelstd = nn.Parameter(
            torch.tensor(self.options_['initvelstd'], dtype=torch.float64),
            requires_grad=False
        )
        self.initattstd = nn.Parameter(
            torch.tensor(self.options_['initattstd'], dtype=torch.float64) * D2R,
            requires_grad=False
        )
        
        # 传感器标定相关参数
        self.gyrbias = nn.Parameter(
            torch.tensor(self.options_['initgyrbias'], dtype=torch.float64),
            requires_grad=False
        )
        self.accbias = nn.Parameter(
            torch.tensor(self.options_['initaccbias'], dtype=torch.float64),
            requires_grad=False
        )
        self.gyrscale = nn.Parameter(
            torch.tensor(self.options_['initgyrscale'], dtype=torch.float64),
            requires_grad=False
        )
        self.accscale = nn.Parameter(
            torch.tensor(self.options_['initaccscale'], dtype=torch.float64),
            requires_grad=False
        )
        
        # IMU噪声建模参数, IMU的三个轴
        self.arw = nn.Parameter(
            torch.tensor(self.options_['imunoise']['arw'], dtype=torch.float64),
            requires_grad=False
        )
        self.vrw = nn.Parameter(
            torch.tensor(self.options_['imunoise']['vrw'], dtype=torch.float64),
            requires_grad=False
        )
        self.gbstd = nn.Parameter(
            torch.tensor(self.options_['imunoise']['gbstd'], dtype=torch.float64),
            requires_grad=False
        )
        self.abstd = nn.Parameter(
            torch.tensor(self.options_['imunoise']['abstd'], dtype=torch.float64),
            requires_grad=False
        )
        self.gsstd = nn.Parameter(
            torch.tensor(self.options_['imunoise']['gsstd'], dtype=torch.float64),
            requires_grad=False
        )
        self.asstd = nn.Parameter(
            torch.tensor(self.options_['imunoise']['asstd'], dtype=torch.float64),
            requires_grad=False
        )
        self.corrtime = nn.Parameter(
            torch.tensor(self.options_['imunoise']['corrtime'], dtype=torch.float64),
            requires_grad=False
        )

        # 天线杆臂相关参数
        self.antlever = nn.Parameter(
            torch.tensor(self.options_['antlever'], dtype=torch.float64),
            requires_grad=False
        )
        
        # Kalman滤波相关
        # ekf variables
        Cov_ = np.zeros((self.RANK, self.RANK))
        Qc_ = np.zeros((self.NOISERANK, self.NOISERANK))
        dx_ = np.zeros((self.RANK, 1))
        
        # 设置角随机游走 (ARW) 噪声
        Qc_[self.NoiseID['ARW_ID']:self.NoiseID['ARW_ID']+3, 
            self.NoiseID['ARW_ID']:self.NoiseID['ARW_ID']+3] = np.diag(self.arw * self.arw)
        # 设置速度随机游走 (VRW) 噪声
        Qc_[self.NoiseID['VRW_ID']:self.NoiseID['VRW_ID']+3, 
            self.NoiseID['VRW_ID']:self.NoiseID['VRW_ID']+3] = np.diag(self.vrw * self.vrw)
        # 设置陀螺仪偏差标准差 (BGSTD) 噪声
        Qc_[self.NoiseID['BGSTD_ID']:self.NoiseID['BGSTD_ID']+3, 
            self.NoiseID['BGSTD_ID']:self.NoiseID['BGSTD_ID']+3] = np.diag(
            2 / self.corrtime * (self.gbstd * self.gbstd)
        )
        # 设置加速度计偏差标准差 (BASTD) 噪声
        Qc_[self.NoiseID['BASTD_ID']:self.NoiseID['BASTD_ID']+3, 
            self.NoiseID['BASTD_ID']:self.NoiseID['BASTD_ID']+3] = np.diag(
            2 / self.corrtime * (self.abstd * self.abstd)
        )
        # 设置陀螺仪尺度因子标准差 (SGSTD) 噪声
        Qc_[self.NoiseID['SGSTD_ID']:self.NoiseID['SGSTD_ID']+3, 
            self.NoiseID['SGSTD_ID']:self.NoiseID['SGSTD_ID']+3] = np.diag(
            2 / self.corrtime * (self.gsstd * self.gsstd)
        )
        # 设置加速度计尺度因子标准差 (SASTD) 噪声
        Qc_[self.NoiseID['SASTD_ID']:self.NoiseID['SASTD_ID']+3, 
            self.NoiseID['SASTD_ID']:self.NoiseID['SASTD_ID']+3] = np.diag(
            2 / self.corrtime * (self.asstd * self.asstd)
        )
        
        # 设置初始状态协方差
        # 设置位置 (P) 协方差
        Cov_[self.StateID['P_ID']:self.StateID['P_ID']+3, 
             self.StateID['P_ID']:self.StateID['P_ID']+3] = np.diag(self.initposstd * self.initposstd)
        # 设置速度 (V) 协方差
        Cov_[self.StateID['V_ID']:self.StateID['V_ID']+3, 
             self.StateID['V_ID']:self.StateID['V_ID']+3] = np.diag(self.initvelstd * self.initvelstd)
        # 设置欧拉角 (PHI) 协方差
        Cov_[self.StateID['PHI_ID']:self.StateID['PHI_ID']+3, 
             self.StateID['PHI_ID']:self.StateID['PHI_ID']+3] = np.diag(self.initattstd * self.initattstd)
        # 设置陀螺仪偏差 (BG) 协方差
        Cov_[self.StateID['BG_ID']:self.StateID['BG_ID']+3, 
             self.StateID['BG_ID']:self.StateID['BG_ID']+3] = np.diag(self.gyrbias * self.gyrbias)
        # 设置加速度计偏差 (BA) 协方差
        Cov_[self.StateID['BA_ID']:self.StateID['BA_ID']+3, 
             self.StateID['BA_ID']:self.StateID['BA_ID']+3] = np.diag(self.accbias * self.accbias)
        # 设置陀螺仪尺度因子 (SG) 协方差
        Cov_[self.StateID['SG_ID']:self.StateID['SG_ID']+3, 
             self.StateID['SG_ID']:self.StateID['SG_ID']+3] = np.diag(self.gyrscale * self.gyrscale)
        # 设置加速度计尺度因子 (SA) 协方差
        Cov_[self.StateID['SA_ID']:self.StateID['SA_ID']+3, 
             self.StateID['SA_ID']:self.StateID['SA_ID']+3] = np.diag(self.accscale * self.accscale)
        
        # 转换为 torch.Tensor 并注册为 buffer
                
        self.Cov_ = nn.Parameter(torch.tensor(Cov_, dtype=torch.float64), requires_grad=False)
        self.Qc_ = nn.Parameter(torch.tensor(Qc_, dtype=torch.float64), requires_grad=False)
        self.dx_ = nn.Parameter(torch.tensor(dx_, dtype=torch.float64), requires_grad=False)

    def forward(self,imu_time,dtheta,dvel,GNSS_time,blh,blh_std,GNSSisvalid = torch.tensor(False, dtype=torch.bool)):

        # att=Attitude(
        #     qbn=Rotation.euler2quaternion(self.euler),
        #     cbn=Rotation.euler2matrix(self.euler),
        #     euler=self.euler
        # )  
        # pvacur_ = PVA(pos=self.pov,vel=self.vel,att=att)

        att_pre=Attitude(
            qbn=Rotation.euler2quaternion(self.euler_pre),
            cbn=Rotation.euler2matrix(self.euler_pre),
            euler=self.euler_pre
        )  
        pvapre_ = PVA(pos=self.pos_pre,vel=self.vel_pre,att=att_pre)

        if GNSSisvalid:
            gnss = GNSS(GNSS_time,blh,blh_std,GNSSisvalid)
            self.GNSS_time.data = GNSS_time
            self.blh.data = blh
            self.blh_std.data = blh_std
            self.GNSSisvalid.data = GNSSisvalid
        else:
            gnss = GNSS(self.GNSS_time,self.blh,self.blh_std,self.GNSSisvalid)

        pvacur_ = pvapre_

        imu_cur = IMU(imu_time,imu_time-self.imu_time,dtheta,dvel,torch.tensor(0.0, dtype=torch.float64))
        imu_pre = IMU(self.imu_time,self.imu_dt,self.dtheta,self.dvel,torch.tensor(0.0, dtype=torch.float64))
        pvacur_ = self.newImuProcess(pvacur_,pvapre_,imu_cur,imu_pre,gnss)


        
        self.euler_pre.data = pvacur_.att.euler
        self.pos_pre.data = pvacur_.pos
        self.vel_pre.data = pvacur_.vel

        self.imu_dt.data = imu_time-self.imu_time
        self.imu_time.data = imu_time
        self.dtheta.data = dtheta
        self.dvel.data = dvel
        return self.getNavState()

    

    def imuCompensate(self, imu:IMU) -> IMU:
        """
        补偿IMU误差
        Compensate IMU error
        """
        dt = imu.dt
        if dt <= 0:
            return imu
        # 补偿IMU零偏
        imu.dtheta = imu.dtheta - self.gyrbias * imu.dt
        imu.dvel = imu.dvel - self.accbias * imu.dt
        # 补偿IMU比例因子
        gyrscale = torch.ones(3, dtype=torch.float64) + self.gyrscale
        accscale = torch.ones(3, dtype=torch.float64) + self.accscale
        imu.dtheta = imu.dtheta / gyrscale  # 逐元素除法，相当于 cwiseInverse
        imu.dvel = imu.dvel / accscale      # 逐元素除法，相当于 cwiseInverse
        return imu
    
    def getNavState(self):
        return self.pos_pre.data, self.vel_pre.data, self.euler_pre.data, self.gyrbias.data, self.accbias.data, self.gyrscale.data, self.accscale.data
    
    # 获取当前时间
    def timestamp(self):
        return self.timestamp_

    # 获取当前状态协方差
    def getCovariance(self):
            return self.Cov_

    def isToUpdate(self,imutime1, imutime2, updatetime):

        if abs(imutime1 - updatetime) < self.TIME_ALIGN_ERR:
            # 更新时间靠近imutime1
            # updatetime is near to imutime1
            return 1
        elif abs(imutime2 - updatetime) <= self.TIME_ALIGN_ERR:
            # 更新时间靠近imutime2
            # updatetime is near to imutime2
            return 2
        elif imutime1 < updatetime and updatetime < imutime2:
            # 更新时间在imutime1和imutime2之间, 但不靠近任何一个
            # updatetime is between imutime1 and imutime2, but not near to either
            return 3
        else:
            # 更新时间不在imutimt1和imutime2之间，且不靠近任何一个
            # updatetime is not bewteen imutime1 and imutime2, and not near to either.
            return 0
        

    def newImuProcess(self,pvacur_:PVA,pvapre_:PVA,imu_cur:IMU,imu_pre:IMU,gnss_data:GNSS)->PVA:
        # 当前IMU时间作为系统当前状态时间,
        # set current IMU time as the current state time
        self.timestamp_.data  = imu_cur.time
        # 如果GNSS有效，则将更新时间设置为GNSS时间
        # set update time as the gnss time if gnssdata is valid
        updatetime = gnss_data.time if self.GNSSisvalid else -1
        res = self.isToUpdate(imu_pre.time, imu_cur.time, updatetime)
        if res == 0:
            # 只传播导航状态
            # only propagate navigation state
            # print(f"{self.imucur_.dtheta}, {self.imucur_.dvel}, {self.imucur_.dt}")
            pvacur_ = self.insPropagation(pvacur_, pvapre_, imu_cur, imu_pre)
        elif res == 1:
            # GNSS数据靠近上一历元，先对上一历元进行GNSS更新
            # gnssdata is near to the previous imudata, we should firstly do gnss update
            self.gnssUpdate(pvacur_,gnss_data,self.antlever)
            pvacur_ = self.stateFeedback(pvacur_)
            pvapre_ = pvacur_
            pvacur_ = self.insPropagation(pvacur_, pvapre_, imu_cur, imu_pre)
        elif res == 2:
            # GNSS数据靠近当前历元，先对当前IMU进行状态传播
            # gnssdata is near current imudata, we should firstly propagate navigation state
            pvacur_ = self.insPropagation(pvacur_, pvapre_, imu_cur, imu_pre)
            self.gnssUpdate(pvacur_,gnss_data,self.antlever)
            pvacur_ = self.stateFeedback(pvacur_)
        else:
            # GNSS数据在两个IMU数据之间(不靠近任何一个), 将当前IMU内插到整秒时刻
            # gnssdata is between the two imudata, we interpolate current imudata to gnss time
            midimu = self.imuInterpolate(imu_pre, imu_cur, updatetime)
            # 对前一半IMU进行状态传播
            # propagate navigation state for the first half imudata
            pvacur_ = self.insPropagation(pvacur_, pvapre_, midimu, imu_pre) 
            # 整秒时刻进行GNSS更新，并反馈系统状态
            # do GNSS position update at the whole second and feedback system states
            self.gnssUpdate(pvacur_,gnss_data,self.antlever)
            pvacur_ = self.stateFeedback(pvacur_)
            # 对后一半IMU进行状态传播
            # propagate navigation state for the second half imudata
            pvapre_ = pvacur_
            pvacur_ = self.insPropagation(pvacur_, pvapre_, imu_cur, midimu) 
        return pvacur_


    def insPropagation(self,pvacur_:PVA,pvapre_:PVA,imu_cur:IMU,imu_pre:IMU)->PVA:
        # 对当前IMU数据(imucur)补偿误差, 上一IMU数据(imupre)已经补偿过了
        # compensate imu error to 'imucur', 'imupre' has been compensated
        imu_cur = self.imuCompensate(imu_cur)
        imu_pre = self.imuCompensate(imu_pre)
        pvacur_ = INSMech.insMesh(pvapre=pvacur_, pvacur=pvapre_,imupre =imu_pre, imucur=imu_cur)
        # 系统噪声传播，姿态误差采用phi角误差模型
        # system noise propagate, phi-angle error model for attitude error
        # 初始化Phi阵(状态转移矩阵)，F阵，Qd阵(传播噪声阵)，G阵(噪声驱动阵)
        # initialize Phi (state transition), F matrix, Qd(propagation noise) and G(noise driven) matrix
        Phi = torch.zeros_like(self.Cov_)
        F = torch.zeros_like(self.Cov_)
        Qd = torch.zeros_like(self.Cov_)
        G = torch.zeros((GIEngine.RANK, GIEngine.NOISERANK), dtype=torch.float64)
        Phi = torch.eye(GIEngine.RANK, GIEngine.RANK, dtype=torch.float64)        
        # 使用上一历元状态计算状态转移矩阵
        # compute state transition matrix using the previous state        
        rmrn = Earth.meridianPrimeVerticalRadius(pvapre_.pos[0])
        gravity = Earth.gravity(pvapre_.pos)
        wie_n = WGS84_WIE * torch.stack([torch.cos(pvapre_.pos[0]), torch.tensor(0.0, dtype=torch.float64), -torch.sin(pvapre_.pos[0])])
        wen_n = torch.stack([
            pvapre_.vel[1] / (rmrn[1] + pvapre_.pos[2]),
            -pvapre_.vel[0] / (rmrn[0] + pvapre_.pos[2]),
            -pvapre_.vel[1] * torch.tan(pvapre_.pos[0]) / (rmrn[1] + pvapre_.pos[2])
            ])

        rmh   = rmrn[0] + pvapre_.pos[2]
        rnh   = rmrn[1] + pvapre_.pos[2]
        accel = imu_cur.dvel / imu_cur.dt
        omega = imu_cur.dtheta / imu_cur.dt

        # 位置误差
        # velocity error
        temp = torch.zeros((3,3), dtype=torch.float64)
        temp[0, 0]                = -pvapre_.vel[2] / rmh
        temp[0, 2]                = pvapre_.vel[0] / rmh
        temp[1, 0]                = pvapre_.vel[1] * torch.tan(pvapre_.pos[0]) / rnh
        temp[1, 1]                = -(pvapre_.vel[2] + pvapre_.vel[0] * torch.tan(pvapre_.pos[0])) / rnh
        temp[1, 2]                = pvapre_.vel[1] / rnh
        F[self.StateID['P_ID']:self.StateID['P_ID']+3, self.StateID['P_ID']:self.StateID['P_ID']+3] = temp
        F[self.StateID['P_ID']:self.StateID['P_ID']+3, self.StateID['V_ID']:self.StateID['V_ID']+3] = torch.eye(3,dtype=torch.float64)


        # 速度误差
        # velocity error
        temp = torch.zeros((3,3), dtype=torch.float64)
        temp[0, 0] = -2 * pvapre_.vel[1] * WGS84_WIE * torch.cos(pvapre_.pos[0]) / rmh - torch.pow(pvapre_.vel[1], 2) / rmh / rnh / torch.pow(torch.cos(pvapre_.pos[0]), 2)
        temp[0, 2] = pvapre_.vel[0] * pvapre_.vel[2] / rmh / rmh - torch.pow(pvapre_.vel[1], 2) * torch.tan(pvapre_.pos[0]) / rnh / rnh
        temp[1, 0] = 2 * WGS84_WIE * (pvapre_.vel[0] * torch.cos(pvapre_.pos[0]) - pvapre_.vel[2] * torch.sin(pvapre_.pos[0])) / rmh + pvapre_.vel[0] * pvapre_.vel[1] / rmh / rnh / pow(torch.cos(pvapre_.pos[0]), 2)
        temp[1, 2] = (pvapre_.vel[1] * pvapre_.vel[2] + pvapre_.vel[0] * pvapre_.vel[1] * torch.tan(pvapre_.pos[0])) / rnh / rnh
        temp[2, 0] = 2 * WGS84_WIE * pvapre_.vel[1] * torch.sin(pvapre_.pos[0]) / rmh
        temp[2, 2] = -torch.pow(pvapre_.vel[1], 2) / rnh / rnh - torch.pow(pvapre_.vel[0], 2) / rmh / rmh + 2 * gravity / (torch.sqrt(rmrn[0] * rmrn[1]) + pvapre_.pos[2])
        F[self.StateID['V_ID']:self.StateID['V_ID']+3, self.StateID['P_ID']:self.StateID['P_ID']+3] = temp
        temp = torch.zeros((3,3), dtype=torch.float64)
        temp[0, 0]                  = pvapre_.vel[2] / rmh
        temp[0, 1]                  = -2 * (WGS84_WIE * torch.sin(pvapre_.pos[0]) + pvapre_.vel[1] * torch.tan(pvapre_.pos[0]) / rnh)
        temp[0, 2]                  = pvapre_.vel[0] / rmh
        temp[1, 0]                  = 2 * WGS84_WIE * torch.sin(pvapre_.pos[0]) + pvapre_.vel[1] * torch.tan(pvapre_.pos[0]) / rnh
        temp[1, 1]                  = (pvapre_.vel[2] + pvapre_.vel[0] * torch.tan(pvapre_.pos[0])) / rnh
        temp[1, 2]                  = 2 * WGS84_WIE * torch.cos(pvapre_.pos[0]) + pvapre_.vel[1] / rnh
        temp[2, 0]                  = -2 * pvapre_.vel[0] / rmh
        temp[2, 1]                  = -2 * (WGS84_WIE * torch.cos(pvapre_.pos[0]) + pvapre_.vel[1] / rnh)
        F[self.StateID['V_ID']:self.StateID['V_ID']+3, self.StateID['V_ID']:self.StateID['V_ID']+3] = temp
        F[self.StateID['V_ID']:self.StateID['V_ID']+3, self.StateID['PHI_ID']:self.StateID['PHI_ID']+3] = Rotation.skewSymmetric(pvapre_.att.cbn @ accel)
        F[self.StateID['V_ID']:self.StateID['V_ID']+3, self.StateID['BA_ID']:self.StateID['BA_ID']+3] = pvapre_.att.cbn
        F[self.StateID['V_ID']:self.StateID['V_ID']+3, self.StateID['SA_ID']:self.StateID['SA_ID']+3] = pvapre_.att.cbn @ torch.diag(accel)




        # 姿态误差
        # attitude error    
        temp = torch.zeros((3,3), dtype=torch.float64)
        temp[0, 0] = -WGS84_WIE * torch.sin(pvapre_.pos[0]) / rmh
        temp[0, 2] = pvapre_.vel[1] / rnh / rnh
        temp[1, 2] = -pvapre_.vel[0] / rmh / rmh
        temp[2, 0] = -WGS84_WIE * torch.cos(pvapre_.pos[0]) / rmh - pvapre_.vel[1] / rmh / rnh / pow(torch.cos(pvapre_.pos[0]), 2)
        temp[2, 2] = -pvapre_.vel[1] * torch.tan(pvapre_.pos[0]) / rnh / rnh    
        F[self.StateID['PHI_ID']:self.StateID['PHI_ID']+3, self.StateID['P_ID']:self.StateID['P_ID']+3] = temp
        temp = torch.zeros((3,3), dtype=torch.float64)
        temp[0, 1]                    = 1 / rnh
        temp[1, 0]                    = -1 / rmh
        temp[2, 1]                    = -torch.tan(pvapre_.pos[0]) / rnh
        F[self.StateID['PHI_ID']:self.StateID['PHI_ID']+3, self.StateID['V_ID']:self.StateID['V_ID']+3] = temp
        F[self.StateID['PHI_ID']:self.StateID['PHI_ID']+3, self.StateID['PHI_ID']:self.StateID['PHI_ID']+3] = -Rotation.skewSymmetric(wie_n + wen_n)
        F[self.StateID['PHI_ID']:self.StateID['PHI_ID']+3, self.StateID['BG_ID']:self.StateID['BG_ID']+3] = -pvapre_.att.cbn
        F[self.StateID['PHI_ID']:self.StateID['PHI_ID']+3, self.StateID['SG_ID']:self.StateID['SG_ID']+3] = -pvapre_.att.cbn @ torch.diag(omega)
        # IMU零偏误差和比例因子误差，建模成一阶高斯-马尔科夫过程
        # imu bias error and scale error, modeled as the first-order Gauss-Markov process
        F[self.StateID['BG_ID']:self.StateID['BG_ID']+3, self.StateID['BG_ID']:self.StateID['BG_ID']+3] = -1 / self.corrtime * torch.eye(3,dtype=torch.float64) 
        F[self.StateID['BA_ID']:self.StateID['BA_ID']+3, self.StateID['BA_ID']:self.StateID['BA_ID']+3] = -1 / self.corrtime * torch.eye(3,dtype=torch.float64) 
        F[self.StateID['SG_ID']:self.StateID['SG_ID']+3, self.StateID['SG_ID']:self.StateID['SG_ID']+3] = -1 / self.corrtime * torch.eye(3,dtype=torch.float64) 
        F[self.StateID['SA_ID']:self.StateID['SA_ID']+3, self.StateID['SA_ID']:self.StateID['SA_ID']+3] = -1 / self.corrtime * torch.eye(3,dtype=torch.float64) 
        # 系统噪声驱动矩阵
        # system noise driven matrix
        F[self.StateID['V_ID']:self.StateID['V_ID']+3, self.NoiseID['VRW_ID']:self.NoiseID['VRW_ID']+3] = pvapre_.att.cbn
        F[self.StateID['PHI_ID']:self.StateID['PHI_ID']+3, self.NoiseID['ARW_ID']:self.NoiseID['ARW_ID']+3] = pvapre_.att.cbn
        F[self.StateID['BG_ID']:self.StateID['BG_ID']+3, self.NoiseID['BGSTD_ID']:self.NoiseID['BGSTD_ID']+3] = torch.eye(3,dtype=torch.float64)
        F[self.StateID['BA_ID']:self.StateID['BA_ID']+3, self.NoiseID['BASTD_ID']:self.NoiseID['BASTD_ID']+3] = torch.eye(3,dtype=torch.float64)
        F[self.StateID['SG_ID']:self.StateID['SG_ID']+3, self.NoiseID['SGSTD_ID']:self.NoiseID['SGSTD_ID']+3] = torch.eye(3,dtype=torch.float64)
        F[self.StateID['SA_ID']:self.StateID['SA_ID']+3, self.NoiseID['SASTD_ID']:self.NoiseID['SASTD_ID']+3] = torch.eye(3,dtype=torch.float64)  

        # 状态转移矩阵
        # compute the state transition matrix
        Phi = torch.eye(GIEngine.RANK, GIEngine.RANK, dtype=torch.float64) + F * imu_cur.dt
        Qd = G @ self.Qc_ @ G.transpose(0, 1) * imu_cur.dt
        Qd = (Phi @ Qd @ Phi.transpose(0, 1) + Qd) / 2
        # EKF预测传播系统协方差和系统误差状态
        # do EKF predict to propagate covariance and error state
        self.EKFPredict(Phi, Qd)
        return pvacur_
    
    def EKFPredict(self, Phi, Qd):
        self.Cov_.data = Phi @ self.Cov_ @ Phi.transpose(0, 1) + Qd
        self.dx_.data  = Phi @ self.dx_

    def gnssUpdate(self,pvacur_:PVA,gnssdata:GNSS,antlever:torch.Tensor):
        Dr_inv = Earth.DRi(pvacur_.pos)
        Dr = Earth.DR(pvacur_.pos)
        antenna_pos = Dr_inv @ pvacur_.att.cbn @ antlever + pvacur_.pos
        dz = Dr @ (antenna_pos - gnssdata.blh)
        # print(f"self.imucur_.dvel:{self.imucur_.dvel}")
        # 构造GNSS位置观测矩阵
        # construct GNSS position measurement matrix

        H_gnsspos = torch.zeros((3, self.Cov_.shape[0]), dtype=torch.float64)
        H_gnsspos[0:3, self.StateID['P_ID']:self.StateID['P_ID']+3] = torch.eye(3,dtype=torch.float64)
        H_gnsspos = torch.zeros((3, self.Cov_.shape[0]), dtype=torch.float64)
        H_gnsspos[0:3, self.StateID['PHI_ID']:self.StateID['PHI_ID']+3] = Rotation.skewSymmetric(pvacur_.att.cbn @ antlever)


        # 位置观测噪声阵
        # construct measurement noise matrix
        std_squared = gnssdata.std * gnssdata.std
        R_gnsspos = torch.diag(std_squared)
        # EKF更新协方差和误差状态
        # do EKF update to update covariance and error state
        self.EKFUpdate(dz, H_gnsspos, R_gnsspos)
        # GNSS更新之后设置为不可用
        # Set GNSS invalid after update
        self.GNSSisvalid.data = torch.tensor(False,dtype=torch.bool)



    def EKFUpdate(self, dz, H, R):
        # 计算Kalman增益
        # Compute Kalman Gain
        temp         = (H @ self.Cov_ @ H.transpose(0,1) + torch.tensor(R,dtype=torch.float64)).clone().detach() 
        temp = temp + torch.eye(temp.shape[0]) * 1e-10
        K = self.Cov_ @ H.transpose(0,1) @ torch.linalg.inv(temp)


        # 更新系统误差状态和协方差
        # update system error state and covariance
        I = torch.eye(self.Cov_.shape[0], self.Cov_.shape[0], dtype=torch.float64)
        I = I - K @ H
        # 如果每次更新后都进行状态反馈，则更新前dx_一直为0，下式可以简化为：dx_ = K * dz
        # if state feedback is performed after every update, dx_ is always zero before the update
        # the following formula can be simplified as : dx_ = K * dz
        self.dx_.data  = self.dx_ + K @ (dz - H @ self.dx_)
        self.Cov_.data = I @ self.Cov_ @ I.transpose(0,1) + K @ R @ K.transpose(0,1)


    def stateFeedback(self,pvacur_:PVA):
        # 位置误差反馈
        # posisiton error feedback
        delta_r = self.dx_[self.StateID['P_ID']:self.StateID['P_ID']+3,0:1].flatten()
        Dr_inv = Earth.DRi(pvacur_.pos)
        pvacur_.pos = pvacur_.pos - Dr_inv @ delta_r
        
        # 速度误差反馈
        # velocity error feedback
        vectemp = self.dx_[self.StateID['V_ID']:self.StateID['V_ID']+3,0:1].flatten()
        pvacur_.vel = pvacur_.vel - vectemp
        # 姿态误差反馈
        # attitude error feedback
        vectemp = self.dx_[self.StateID['PHI_ID']:self.StateID['PHI_ID']+3,0:1].flatten()
        qpn = Rotation.rotvec2quaternion(vectemp)
        pvacur_.att.qbn = qpn*pvacur_.att.qbn
        pvacur_.att.cbn = Rotation.quaternion2matrix(pvacur_.att.qbn)
        pvacur_.att.euler = Rotation.matrix2euler(pvacur_.att.cbn)
        
        # IMU零偏误差反馈
        # IMU bias error feedback
        vectemp = self.dx_[self.StateID['BG_ID']:self.StateID['BG_ID']+3,0:1].flatten()
        self.gyrbias.data = self.gyrbias + vectemp
        vectemp = self.dx_[self.StateID['BA_ID']:self.StateID['BA_ID']+3,0:1].flatten()
        self.accbias.data = self.accbias + vectemp

        # IMU比例因子误差反馈
        # IMU sacle error feedback
        vectemp = self.dx_[self.StateID['SG_ID']:self.StateID['SG_ID']+3,0:1].flatten()
        self.gyrscale.data = self.gyrscale + vectemp
        vectemp = self.dx_[self.StateID['SA_ID']:self.StateID['SA_ID']+3,0:1].flatten()
        self.accscale.data = self.accscale + vectemp

        # 误差状态反馈到系统状态后,将误差状态清零
        # set 'dx' to zero after feedback error state to system state
        self.dx_.data = torch.zeros((GIEngine.RANK, 1), dtype=torch.float64, device=self.dx_.device)
        return pvacur_



    def imuInterpolate(self, imu1:IMU, imu2:IMU, timestamp:torch.Tensor):
        """
        IMU数据线性内插
        Linear interpolate IMU data
        """
        if timestamp <= imu1.time or timestamp >= imu2.time:
            return imu2
        lamda = (timestamp - imu1.time) / (imu2.time - imu1.time)
        midimu = IMU(time=timestamp, dtheta=imu2.dtheta*lamda, dvel=imu2.dvel*lamda, dt=timestamp-imu1.time,odovel=torch.tensor(0.0,torch.float64))
        # self.imucur_.dtheta = imu2.dtheta - midimu.dtheta
        # self.imucur_.dvel   = imu2.dvel - midimu.dvel
        # self.imucur_.dt     = imu2.dt - midimu.dt
        return midimu