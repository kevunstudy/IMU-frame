import numpy as np
import yaml
from datetime import datetime
from src.dataloader import StreamIMUDataset,StreamGPSDataset,align_datasets
import torch
from torch.utils.data import Dataset, DataLoader
from src.common.logging import Logging, LOGI, LOGE
from src.kf_gins.kf_gins_types import Attitude, PVA, ImuError, NavState, ImuNoise, GINSOptions
from tqdm import tqdm
from src.kf_gins.gi_engine import GIEngine


class GetGnss:
    def __init__(self,gps_dataset:StreamGPSDataset):
        self.inum = 0
        self.data_gnss = gps_dataset

    def data(self,imu_time):
        if self.inum < len(self.data_gnss) and imu_time > self.data_gnss[self.inum]["time"]:
            self.inum += 1
            return self.data_gnss[self.inum]["time"],self.data_gnss[self.inum]["blh"],self.data_gnss[self.inum]["std"],torch.tensor(True,dtype=torch.bool)
        else:
            return self.data_gnss[self.inum]["time"],self.data_gnss[self.inum]["blh"],self.data_gnss[self.inum]["std"],torch.tensor(False,dtype=torch.bool)



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='dataset/kf-gins.yaml',help='use .yaml config file')
    parser.add_argument('--epoch', type=int, default=300, help='epoch number')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    parser.add_argument('--decay_rate', type=float, default=0.1, help='decay rate of learning rate')
    parser.add_argument('--decay_epoch', type=int, default=80, help='every n epochs decay learning rate')
    parser.add_argument('--load', type=str, default=None, help='train from checkpoints')
    parser.add_argument('--gpu_id', type=str, default='0,1', help='train use gpu')
    opt = parser.parse_args()

    print(f"Usage: {opt.cfg}")
    print("\nKF-GINS: An EKF-Based GNSS/INS Integrated Navigation System")
    ts = datetime.now()
    print((f"Start time: {ts}"))
    config_file = opt.cfg
    try:
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
        print(f"Successfully loaded configuration file: {config_file}")
    except yaml.YAMLError as e:
        print(f"Failed to read configuration file. Please check the path and format of the configuration file! Error: {e}")
        exit()
    except FileNotFoundError:
        print(f"Configuration file not found: {config_file}")
        exit()
    Logging.initialization(logtostderr=True, logtofile=True, filename="kf_gins.log", debug=True)

    for key, value in config.items():
        print(f"{key}: {value}")
    # ========================== dataloader ===============================
    imu_dataset = StreamIMUDataset(config['imupath'], cache_lines=10000)
    gps_dataset = StreamGPSDataset(config['gnsspath'], cache_lines=10000)
    # 获取对齐索引
    print(f"\n对齐数据集")
    starttime = torch.tensor(config['starttime'], dtype=torch.float64)
    imu_idx, gps_idx = align_datasets(imu_dataset, gps_dataset, starttime)
    print(f"对齐结果：IMU 起始索引={imu_idx}, GPS 起始索引={gps_idx}")

    #  构造GIEngine
    #  Construct GIEngine
    giengine = GIEngine(config,imu_dataset[imu_idx])
    imu_time = imu_dataset[imu_idx]["time"].clone().detach()
    # print(gps_dataset[0])
    # print(imu_dataset[0])
    # 调整数据集偏移量
    imu_dataset.set_offset(imu_idx + 1)
    gps_dataset.set_offset(gps_idx)
    print(f"IMU 数据集长度：{len(imu_dataset)}, GPS 数据集长度：{len(gps_dataset)}")
    print(f"\n从 IMU 索引 {imu_idx} 和 GPS 索引 {gps_idx} 开始加载")

    imu_data = imu_dataset[0]
    gps_data = gps_dataset[0]
    ouput = giengine(imu_data['time'],imu_data['dtheta'],imu_data['dvel'],gps_data['time'],gps_data['blh'],gps_data['std'])
    getgnss = GetGnss(gps_dataset)
    
    gnss_i = 0
    gnss_len = len(gps_dataset)
    gnsstime,gnssblh,gnssstd,stdisvalid = gps_dataset[0]["time"],gps_dataset[0]["blh"],gps_dataset[0]["std"],torch.tensor(True,dtype=torch.bool)
    for imu_data in tqdm(imu_dataset, desc="处理Dataset IMU", unit="sample"):  
        imu_time = imu_data["time"].clone().detach()
        ouput = giengine(imu_data['time'],imu_data['dtheta'],imu_data['dvel'],gnsstime,gnssblh,gnssstd,stdisvalid)


        gnsstime,gnssblh,gnssstd,stdisvalid = getgnss.data(imu_time)
        # print(imu_time,gnsstime,stdisvalid)
        
        # if stdisvalid:
        # break


            



    











