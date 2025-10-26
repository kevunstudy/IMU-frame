import torch
import torch.nn.functional as F

class Quaterniond:
    """
    单个四元数运算类（不支持批量处理）
    四元数格式: [w, x, y, z]，其中w为实部，x,y,z为虚部
    """
    def __init__(self, data):
        """初始化四元数：接收长度为4的序列/张量，转为1D张量"""
        self.data = torch.as_tensor(data, dtype=torch.float64).view(4)
        if self.data.numel() != 4:
            raise ValueError(f"四元数必须包含4个元素，实际为{self.data.numel()}")

    @classmethod
    def from_rotation_matrix(cls, rot_mat, eps=1e-12):
        """从3x3旋转矩阵创建四元数（显式指定归一化维度dim=0）"""
        # 验证旋转矩阵形状（强制转为3x3）
        rot_mat = torch.as_tensor(rot_mat, dtype=torch.float64).view(3, 3)
        if rot_mat.shape != (3, 3):
            raise ValueError(f"旋转矩阵必须是3x3，实际为{rot_mat.shape}")
        
        # 提取矩阵元素（直接按行索引，避免批量维度问题）
        m00, m01, m02 = rot_mat[0, 0], rot_mat[0, 1], rot_mat[0, 2]
        m10, m11, m12 = rot_mat[1, 0], rot_mat[1, 1], rot_mat[1, 2]
        m20, m21, m22 = rot_mat[2, 0], rot_mat[2, 1], rot_mat[2, 2]
        
        # 计算矩阵迹，按迹选择最优计算路径（标量运算，无维度问题）
        tr = m00 + m11 + m22
        if tr > 0:
            s = torch.sqrt(tr + 1.0 + eps) * 2.0
            w, x, y, z = 0.25 * s, (m21 - m12)/s, (m02 - m20)/s, (m10 - m01)/s
        elif m00 > m11 and m00 > m22:
            s = torch.sqrt(1.0 + m00 - m11 - m22 + eps) * 2.0
            w, x, y, z = (m21 - m12)/s, 0.25 * s, (m01 + m10)/s, (m02 + m20)/s
        elif m11 > m22:
            s = torch.sqrt(1.0 + m11 - m00 - m22 + eps) * 2.0
            w, x, y, z = (m02 - m20)/s, (m01 + m10)/s, 0.25 * s, (m12 + m21)/s
        else:
            s = torch.sqrt(1.0 + m22 - m00 - m11 + eps) * 2.0
            w, x, y, z = (m10 - m01)/s, (m02 + m20)/s, (m12 + m21)/s, 0.25 * s
        
        # 关键修复：显式指定dim=0，确保1D张量归一化维度正确
        quat_data = torch.tensor([w, x, y, z], dtype=torch.float64)
        quat_data = F.normalize(quat_data, p=2, dim=0, eps=eps)  # 显式dim=0
        
        # 确保四元数符号一致性（实部为负时取反）
        if quat_data[0] < 0:
            quat_data = -quat_data
            
        return cls(quat_data)
    
    def from_angle_axis(angle, axis):
        """从旋转角度和轴构造四元数。"""
        half_angle = angle / 2
        w = torch.cos(half_angle)
        sin_half = torch.sin(half_angle)
        x, y, z = axis * sin_half
        return Quaterniond(torch.tensor([w, x, y, z], dtype=torch.float64, device=axis.device))
    # ------------------------------
    # 以下为其他核心方法（均已适配单个四元数）
    # ------------------------------
    @property
    def w(self):
        return self.data[0].item()  # 返回Python标量，避免张量维度问题
    
    @property
    def x(self):
        return self.data[1].item()
    
    @property
    def y(self):
        return self.data[2].item()
    
    @property
    def z(self):
        return self.data[3].item()
    
    def conjugate(self):
        """返回共轭四元数（实部不变，虚部取反）"""
        return Quaterniond([self.w, -self.x, -self.y, -self.z])
    
    def norm(self):
        """计算四元数范数（标量结果）"""
        return torch.norm(self.data, dim=0).item()
    
    def normalize(self):
        """归一化四元数为单位四元数（显式dim=0）"""
        normalized_data = F.normalize(self.data, p=2, dim=0, eps=1e-12)
        return Quaterniond(normalized_data)
    
    def __mul__(self, other):
        """四元数乘法：self * other（纯标量运算，无维度问题）"""
        if not isinstance(other, Quaterniond):
            raise TypeError("乘法操作数必须是Quaterniond类型")
        w = self.w*other.w - self.x*other.x - self.y*other.y - self.z*other.z
        x = self.w*other.x + self.x*other.w + self.y*other.z - self.z*other.y
        y = self.w*other.y - self.x*other.z + self.y*other.w + self.z*other.x
        z = self.w*other.z + self.x*other.y - self.y*other.x + self.z*other.w
        return Quaterniond([w, x, y, z])
    
    def to_rotation_matrix(self):
        """转换为3x3旋转矩阵（返回纯3x3张量，无额外维度）"""
        w, x, y, z = self.w, self.x, self.y, self.z
        return torch.tensor([
            [w**2+x**2-y**2-z**2, 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), w**2-x**2+y**2-z**2, 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), w**2-x**2-y**2+z**2]
        ], dtype=torch.float64)
    
    def rotate_vector(self, vec):
        """旋转三维向量（输入输出均为Python列表，避免张量维度问题）"""
        vec = torch.as_tensor(vec, dtype=torch.float64).view(3)  # 强制转为1D向量
        if vec.numel() != 3:
            raise ValueError(f"待旋转向量必须包含3个元素，实际为{vec.numel()}")
        # 旋转公式：q * 纯四元数(v) * q的共轭
        vec_quat = Quaterniond([0.0, vec[0].item(), vec[1].item(), vec[2].item()])
        rotated = self * vec_quat * self.conjugate().normalize()
        return [rotated.x, rotated.y, rotated.z]  # 返回Python列表，无维度问题

    def inverse(self):
        """
        计算四元数的逆（高精度实现）
        对于单位四元数，逆等于其共轭（实部不变，虚部取反）
        对于非单位四元数，逆 = 共轭 / 范数的平方
        """
        # 计算共轭四元数（实部不变，虚部取反）
        conjugate_data = torch.tensor(
            [self.w, -self.x, -self.y, -self.z],
            dtype=self.data.dtype,
            device=self.data.device
        )
        
        # 计算四元数的范数平方（避免开方操作，提高精度）
        norm_sq = self.w**2 + self.x**2 + self.y**2 + self.z**2
        
        # 处理范数接近零的特殊情况（避免除以零）
        EPS = 1e-12  # 高精度场景下的epsilon
        if norm_sq < EPS:
            raise ValueError("无法计算零范数四元数的逆")
        
        # 逆 = 共轭 / 范数平方
        inverse_data = conjugate_data / norm_sq
        return Quaterniond(inverse_data)

    def to(self, device):
        """移动四元数到指定设备（CPU/GPU）"""
        return Quaterniond(self.data.to(device))
    
    def cpu(self):
        return self.to(torch.device("cpu"))
    
    def cuda(self):
        return self.to(torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    
    def __repr__(self):
        """友好的打印格式（显示标量值，无张量信息）"""
        return f"Quaterniond(w={self.w:.4f}, x={self.x:.4f}, y={self.y:.4f}, z={self.z:.4f})"


# ------------------------------
# 测试代码（验证无维度错误）
# ------------------------------
if __name__ == "__main__":
    # 1. 测试从单位旋转矩阵创建四元数（应返回单位四元数）
    unit_rot_mat = torch.eye(3, dtype=torch.float64)  # 单位矩阵（无旋转）
    quat = Quaterniond.from_rotation_matrix(unit_rot_mat)
    print("1. 单位矩阵对应的四元数：", quat)
    # 预期输出：Quaterniond(w=1.0000, x=0.0000, y=0.0000, z=0.0000)
    
    # 2. 测试四元数乘法（单位四元数×任意四元数=原四元数）
    q1 = Quaterniond([1.0, 0.0, 0.0, 0.0])  # 单位四元数
    q2 = Quaterniond([0.7071, 0.7071, 0.0, 0.0])  # 90度旋转四元数
    q3 = q1 * q2
    print("2. 单位四元数×旋转四元数：", q3)
    # 预期输出：Quaterniond(w=0.7071, x=0.7071, y=0.0000, z=0.0000)
    
    # 3. 测试向量旋转（无旋转四元数应保持向量不变）
    vec = [1.0, 0.0, 0.0]
    rotated_vec = quat.rotate_vector(vec)
    print("3. 无旋转时的向量旋转结果：", [round(v, 4) for v in rotated_vec])
    # 预期输出：[1.0, 0.0, 0.0]
    
    # 4. 测试旋转矩阵回传（四元数转矩阵应与原矩阵一致）
    recovered_rot = quat.to_rotation_matrix()
    print("4. 四元数回传的旋转矩阵：\n", torch.round(recovered_rot, decimals=4))
    # 预期输出：3x3单位矩阵