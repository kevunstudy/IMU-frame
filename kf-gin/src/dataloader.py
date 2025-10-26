import torch
from torch.utils.data import Dataset, DataLoader
import linecache
import os
import time
import math

class StreamIMUDataset(Dataset):
    def __init__(self, file_path, cache_lines=10000):
        self.file_path = file_path
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"IMU 文件 {file_path} 不存在")
        
        # 记录有效行的索引位置
        self.valid_line_indices = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):  # line_num从1开始
                stripped_line = line.strip()
                if stripped_line:  # 只保留非空行
                    # 额外验证行格式是否正确
                    parts = stripped_line.split()
                    if len(parts) == 7:
                        try:
                            # 尝试转换第一个元素为float，验证格式
                            float(parts[0])
                            self.valid_line_indices.append(line_num)
                        except ValueError:
                            print(f"警告: IMU 第 {line_num} 行时间格式无效，已跳过")
                    else:
                        print(f"警告: IMU 第 {line_num} 行包含 {len(parts)} 个元素，预期为7个，已跳过")
        
        if not self.valid_line_indices:
            raise ValueError("IMU 文件为空或没有有效的数据行")
            
        self.num_valid_lines = len(self.valid_line_indices)
        self.num_lines = self.num_valid_lines  # 保持兼容性
        self.cache_lines = cache_lines
        self.cache = {}
        self.offset = 0  # 默认偏移量为0（基于有效行的偏移）

    def set_offset(self, offset):
        """动态设置偏移量（基于有效行的索引）"""
        if offset >= self.num_valid_lines:
            raise ValueError(f"偏移量 {offset} 超出 IMU 有效行数 {self.num_valid_lines}")
        self.offset = offset

    def __len__(self):
        return self.num_valid_lines - self.offset   # 返回剩余有效行数

    def __getitem__(self, idx):
        # 计算有效行索引
        valid_idx = idx + self.offset
        if valid_idx >= self.num_valid_lines:
            raise IndexError("Index out of range")
            
        # 获取实际文件中的行号
        line_idx = self.valid_line_indices[valid_idx]
        
        # 从缓存或文件中获取行内容
        if line_idx in self.cache:
            line = self.cache[line_idx]
        else:
            line = linecache.getline(self.file_path, line_idx).strip()
            self.cache[line_idx] = line
            # 控制缓存大小
            if len(self.cache) > self.cache_lines:
                self.cache.pop(next(iter(self.cache)))

        try:
            # 先分割字符串
            parts = line.split()
            if len(parts) != 7:
                raise ValueError(f"有 {len(parts)} 个值，预期为 7")
                
            # 直接转换为float，不进行四舍五入，保留完整精度
            data = [float(part) for part in parts]
            data_tensor = torch.tensor(data, dtype=torch.float64)
            
        except ValueError as e:
            raise ValueError(f"解析 IMU 第 {line_idx} 行出错：{line}, {str(e)}")

        return {
            'time': data_tensor[0],
            'dtheta': data_tensor[1:4],
            'dvel': data_tensor[4:7]
        }

    def clear_cache(self):
        linecache.clearcache()
        self.cache.clear()

    def starttime(self):
        if not self.valid_line_indices:
            raise ValueError("没有有效的IMU数据行")
            
        first_line_idx = self.valid_line_indices[0]
        line = linecache.getline(self.file_path, first_line_idx).strip()
        
        try:
            # 直接转换，保留完整精度
            first_part = line.split()[0]
            time_val = float(first_part)  # 不使用round()
            return torch.tensor(time_val, dtype=torch.float64).item()
        except (IndexError, ValueError) as e:
            raise ValueError(f"解析第一行时间出错: {line}, 错误: {str(e)}")

    def endtime(self):
        if not self.valid_line_indices:
            raise ValueError("没有有效的IMU数据行")
            
        last_line_idx = self.valid_line_indices[-1]
        line = linecache.getline(self.file_path, last_line_idx).strip()
        
        try:
            # 直接转换，保留完整精度
            first_part = line.split()[0]
            time_val = float(first_part)  # 不使用round()
            return torch.tensor(time_val, dtype=torch.float64).item()
        except (IndexError, ValueError) as e:
            raise ValueError(f"解析最后一行时间出错: {line}, 错误: {str(e)}")
    
    

class StreamGPSDataset(Dataset):
    def __init__(self, file_path, cache_lines=10000):
        self.file_path = file_path
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"GPS 文件 {file_path} 不存在")
        
        # 记录有效行的索引位置
        self.valid_line_indices = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):  # line_num从1开始
                stripped_line = line.strip()
                if stripped_line:  # 只保留非空行
                    # 验证行格式是否正确
                    parts = stripped_line.split()
                    if len(parts) == 7:
                        try:
                            # 尝试转换第一个元素为float，验证格式
                            float(parts[0])
                            self.valid_line_indices.append(line_num)
                        except ValueError:
                            print(f"警告: GPS 第 {line_num} 行时间格式无效，已跳过")
                    else:
                        print(f"警告: GPS 第 {line_num} 行包含 {len(parts)} 个元素，预期为7个，已跳过")
        
        if not self.valid_line_indices:
            raise ValueError("GPS 文件为空或没有有效的数据行")
            
        self.num_valid_lines = len(self.valid_line_indices)
        self.num_lines = self.num_valid_lines  # 保持兼容性
        self.cache_lines = cache_lines
        self.cache = {}
        self.offset = 0  # 默认偏移量为0（基于有效行的偏移）

    def set_offset(self, offset):
        """动态设置偏移量（基于有效行的索引）"""
        if offset >= self.num_valid_lines:
            raise ValueError(f"偏移量 {offset} 超出 GPS 有效行数 {self.num_valid_lines}")
        self.offset = offset

    def __len__(self):
        return self.num_valid_lines - self.offset  # 返回剩余有效行数

    def __getitem__(self, idx):
        # 计算有效行索引
        valid_idx = idx + self.offset
        if valid_idx >= self.num_valid_lines:
            raise IndexError("Index out of range")
            
        # 获取实际文件中的行号
        line_idx = self.valid_line_indices[valid_idx]
        
        # 从缓存或文件中获取行内容
        if line_idx in self.cache:
            line = self.cache[line_idx]
        else:
            line = linecache.getline(self.file_path, line_idx).strip()
            self.cache[line_idx] = line
            # 控制缓存大小
            if len(self.cache) > self.cache_lines:
                self.cache.pop(next(iter(self.cache)))

        try:
            # 先分割字符串
            parts = line.split()
            if len(parts) != 7:
                raise ValueError(f"有 {len(parts)} 个值，预期为 7")
                
            # 转换为float
            data = [float(part) for part in parts]
        except ValueError as e:
            raise ValueError(f"解析 GPS 第 {line_idx} 行出错：{line}, {str(e)}")

        time_val = torch.tensor(data[0], dtype=torch.float64)
        blh = torch.tensor(data[1:4], dtype=torch.float64)
        std = torch.tensor(data[4:7], dtype=torch.float64)
        D2R = math.pi / 180.0
        blh[0] *= D2R
        blh[1] *= D2R

        return {
            'time': time_val,
            'blh': blh,
            'std': std
        }

    def clear_cache(self):
        linecache.clearcache()
        self.cache.clear()

    def starttime(self):
        if not self.valid_line_indices:
            raise ValueError("没有有效的GPS数据行")
            
        first_line_idx = self.valid_line_indices[0]
        line = linecache.getline(self.file_path, first_line_idx).strip()
        
        try:
            first_part = line.split()[0]
            return float(first_part)
        except (IndexError, ValueError) as e:
            raise ValueError(f"解析GPS第一行时间出错: {line}, 错误: {str(e)}")

    def endtime(self):
        if not self.valid_line_indices:
            raise ValueError("没有有效的GPS数据行")
            
        last_line_idx = self.valid_line_indices[-1]
        line = linecache.getline(self.file_path, last_line_idx).strip()
        
        try:
            first_part = line.split()[0]
            return float(first_part)
        except (IndexError, ValueError) as e:
            raise ValueError(f"解析GPS最后一行时间出错: {line}, 错误: {str(e)}")
    

def align_datasets(imu_dataset, gps_dataset, starttime, endtime=-1):
    """
    对齐 IMU 和 GPS 数据集到指定的 starttime，返回对齐后的起始索引。
    模仿 C++ 代码逻辑，检查时间范围并跳过时间戳小于 starttime 的数据。
    """
    imu_start = imu_dataset.starttime()
    imu_end = imu_dataset.endtime()
    gps_start = gps_dataset.starttime()
    gps_end = gps_dataset.endtime()

    if endtime < 0:
        endtime = imu_end
    if endtime > 604800 or starttime < imu_start or starttime > endtime:
        raise ValueError(f"处理时间错误：starttime={starttime}, endtime={endtime}, IMU范围=[{imu_start}, {imu_end}]")

    imu_idx = 0
    while imu_idx < imu_dataset.num_lines:
        imu_data = imu_dataset[imu_idx]
        if imu_data['time'].item() >= starttime:
            break
        imu_idx += 1
    if imu_idx >= imu_dataset.num_lines:
        raise ValueError("IMU 数据无法对齐：没有时间戳 >= starttime")

    gps_idx = 0
    while gps_idx < gps_dataset.num_lines:
        gps_data = gps_dataset[gps_idx]
        if gps_data['time'].item() > starttime:
            break
        gps_idx += 1
    if gps_idx >= gps_dataset.num_lines:
        raise ValueError("GPS 数据无法对齐：没有时间戳 > starttime")

    return imu_idx, gps_idx

def test_dataloader(dataset, dataset_name, file_path, num_lines, batch_size=2, num_batches=1000):
    print(f"\n测试 {dataset_name} 文件：{file_path}，假设行数：{num_lines}，batch_size={batch_size}，num_batches={num_batches}")
    
    try:
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        
        print(f"运行 {dataset_name} DataLoader...")
        start_time = time.time()
        for i, batch in enumerate(dataloader):
            if i >= min(num_batches, len(dataset) // batch_size):
                break
            _ = batch['time'], batch.get('dtheta', batch.get('blh')), batch.get('dvel', batch.get('std'))
        run_time = time.time() - start_time
        
        total_samples = min(num_batches, len(dataset) // batch_size) * batch_size
        samples_per_second = total_samples / run_time if run_time > 0 else float('inf')
        print(f"处理 {total_samples} 个样本耗时 {run_time:.3f} 秒")
        print(f"吞吐量：{samples_per_second:.2f} 样本/秒")
        
        dataset.clear_cache()
    except Exception as e:
        print(f"错误：{e}")

if __name__ == "__main__":
    imu_file = "/mnt/c/work/imu_lab/IMU-frame/dataset/Leador-A15.txt"
    gps_file = "/mnt/c/work/imu_lab/IMU-frame/dataset/GNSS-RTK.txt"
    try:
        # 先创建数据集
        imu_dataset = StreamIMUDataset(imu_file, cache_lines=10000)
        gps_dataset = StreamGPSDataset(gps_file, cache_lines=10000)
        
        # 获取对齐索引
        print(f"\n对齐数据集")
        starttime = torch.tensor(456300, dtype=torch.float64)
        imu_idx, gps_idx = align_datasets(imu_dataset, gps_dataset, starttime)
        print(f"对齐结果：IMU 起始索引={imu_idx}, GPS 起始索引={gps_idx}")

        # 调整数据集偏移量
        imu_dataset.set_offset(imu_idx)
        gps_dataset.set_offset(gps_idx)
        print(f"IMU 数据集长度：{len(imu_dataset)}, GPS 数据集长度：{len(gps_dataset)}")
        print(f"\n从 IMU 索引 {imu_idx} 和 GPS 索引 {gps_idx} 开始加载")
        test_dataloader(imu_dataset, "IMU", imu_file, num_lines=10000, batch_size=1, num_batches=1000)
        test_dataloader(gps_dataset, "GPS", gps_file, num_lines=10000, batch_size=1, num_batches=1000)
        test_dataloader(imu_dataset, "IMU", imu_file, num_lines=100000, batch_size=1, num_batches=1000)
        test_dataloader(gps_dataset, "GPS", gps_file, num_lines=100000, batch_size=1, num_batches=1000)
    except Exception as e:
        print(f"错误：{e}")