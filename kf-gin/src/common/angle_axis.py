import torch
from src.common.quaterniond import Quaterniond  # 导入之前实现的四元数类

class AngleAxis:
    """
    角轴旋转表示类（类似Eigen::AngleAxisd）
    用旋转角度(弧度)和旋转轴表示三维旋转
    """
    def __init__(self, angle, axis):
        """
        初始化角轴旋转
        参数:
            angle: 旋转角度（弧度），标量
            axis: 旋转轴，形状为(3,)的序列或张量（会被归一化）
        """
        # 转换为张量并确保轴是单位向量
        self.angle = torch.as_tensor(angle, dtype=torch.float64)
        self.axis = torch.as_tensor(axis, dtype=torch.float64).view(3)
        self.axis = torch.nn.functional.normalize(self.axis, dim=0, eps=1e-12)
        
        # 缓存常用计算结果（避免重复计算）
        self._half_angle = self.angle / 2.0
        self._sin_half = torch.sin(self._half_angle)
        self._cos_half = torch.cos(self._half_angle)

    @classmethod
    def from_quaternion(cls, quaternion):
        """从四元数创建角轴表示（对应Eigen::AngleAxisd(quaternion)）"""
        if not isinstance(quaternion, Quaterniond):
            raise TypeError("输入必须是Quaterniond实例")
        
        # 提取四元数分量（已归一化）
        w, x, y, z = quaternion.w, quaternion.x, quaternion.y, quaternion.z
        w_tensor = torch.tensor(w, dtype=torch.float64)
        
        # 计算旋转角度：θ = 2 * arccos(w)
        eps = 1e-12
        w_clamped = torch.clamp(w_tensor, -1.0 + eps, 1.0 - eps)
        angle = 2.0 * torch.acos(w_clamped)
        
        # 处理小角度特殊情况
        if angle < eps:
            return cls(0.0, [1.0, 0.0, 0.0])  # 角度为0时轴任意
        
        # 计算旋转轴：axis = (x, y, z) / sin(θ/2)
        sin_half = torch.sin(angle / 2.0)
        axis = torch.tensor([x, y, z], dtype=torch.float64) / sin_half
        return cls(angle, axis)

    @classmethod
    def from_rotation_matrix(cls, rot_mat):
        """从旋转矩阵创建角轴表示"""
        # 先转换为四元数，再转换为角轴（利用已实现的高效转换）
        quat = Quaterniond.from_rotation_matrix(rot_mat)
        return cls.from_quaternion(quat)

    def to_quaternion(self):
        """转换为四元数"""
        # 四元数公式：(cos(θ/2), sin(θ/2)*x, sin(θ/2)*y, sin(θ/2)*z)
        w = self._cos_half
        x = self._sin_half * self.axis[0]
        y = self._sin_half * self.axis[1]
        z = self._sin_half * self.axis[2]
        return Quaterniond([w, x, y, z])

    def to_rotation_matrix(self):
        """转换为3x3旋转矩阵"""
        # 使用罗德里格斯公式（Rodrigues' rotation formula）
        theta = self.angle
        c = torch.cos(theta)
        s = torch.sin(theta)
        t = 1.0 - c
        
        x, y, z = self.axis[0], self.axis[1], self.axis[2]
        
        # 罗德里格斯公式展开
        return torch.tensor([
            [t*x*x + c,   t*x*y - s*z, t*x*z + s*y],
            [t*x*y + s*z, t*y*y + c,   t*y*z - s*x],
            [t*x*z - s*y, t*y*z + s*x, t*z*z + c]
        ], dtype=torch.float64)

    def rotate_vector(self, vec):
        """应用旋转到三维向量"""
        vec = torch.as_tensor(vec, dtype=torch.float64).view(3)
        # 使用四元数旋转（利用已有高效实现）
        return self.to_quaternion().rotate_vector(vec)

    def to_rotation_vector(self):
        """转换为旋转向量（角度×轴）"""
        return self.angle * self.axis

    def __repr__(self):
        return f"AngleAxis(angle={self.angle.item():.4f}, axis=[{self.axis[0]:.4f}, {self.axis[1]:.4f}, {self.axis[2]:.4f}])"


# 性能测试与示例
if __name__ == "__main__":
    import time

    # 1. 测试基本功能
    print("=== 基本功能测试 ===")
    # 绕Z轴旋转90度（π/2弧度）
    aa = AngleAxis(torch.pi/2, [0.0, 0.0, 1.0])
    print("角轴表示:", aa)
    
    quat = aa.to_quaternion()
    print("转换为四元数:", quat)
    
    rot_mat = aa.to_rotation_matrix()
    print("转换为旋转矩阵:\n", torch.round(rot_mat, decimals=4))
    
    rot_vec = aa.to_rotation_vector()
    print("转换为旋转向量:", rot_vec)

    # 2. 测试从四元数创建
    print("\n=== 从四元数创建 ===")
    aa2 = AngleAxis.from_quaternion(quat)
    print("从四元数恢复的角轴:", aa2)

    # 3. 性能测试（批量转换耗时）
    print("\n=== 性能测试 ===")
    start = time.time()
    for _ in range(10000):
        # 模拟10000次四元数→角轴→旋转矩阵的转换
        aa = AngleAxis.from_quaternion(quat)
        mat = aa.to_rotation_matrix()
    end = time.time()
    print(f"10000次转换耗时: {end - start:.4f}秒")
    print(f"单次转换平均耗时: {(end - start)/10000*1e6:.2f}微秒")
