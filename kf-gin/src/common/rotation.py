import torch
from src.common.quaterniond import Quaterniond
from src.common.angle_axis import AngleAxis

class Rotation:
    def matrix2quaternion(matrix):
        return Quaterniond.from_rotation_matrix(matrix)
    
    def quaternion2matrix(quaternion:Quaterniond):
        return quaternion.to_rotation_matrix()
    
    def matrix2euler(dcm:torch.Tensor):
        if dcm.shape != (3, 3):
                raise ValueError("Input matrix must be 3x3")
        euler = torch.zeros(3,device=dcm.device)
        euler[1] = torch.atan(-dcm[2,0] / torch.sqrt(dcm[2,1]**2 + dcm[2,2]**2))

        if dcm[2,0] <= -0.999:
            euler[0] = 0
            euler[2] = torch.atan2((dcm[1,2] - dcm[0,1]), (dcm[0,2] + dcm[1,1]))
            print("[WARNING] Rotation.matrix2euler: Singular Euler Angle! Set the roll angle to 0!")
        elif dcm[2,0] >= 0.999:
            euler[0] = 0
            euler[2] = torch.pi + torch.atan2((dcm[1,2] + dcm[0,1]), (dcm[0,2] - dcm[1,1]))
            print("[WARNING] Rotation.matrix2euler: Singular Euler Angle! Set the roll angle to 0!")
        else:
            euler[0] = torch.atan2(dcm[2,1], dcm[2,2])
            euler[2] = torch.atan2(dcm[1,0], dcm[0,0])

        # heading 0~2PI   
        if euler[2] < 0:
            euler[2] = 2 * torch.pi + euler[2]
        return euler

    def quaternion2euler(quaternion:Quaterniond):
        return Rotation.matrix2euler(quaternion.to_rotation_matrix())
    
    def rotvec2quaternion(rotvec: torch.Tensor):
        angle = torch.norm(rotvec)
        eps = 1e-8  # 放宽小角度阈值
        device = rotvec.device
        if angle < eps:
            half_angle = angle / 2
            w = 1.0 - angle**2 / 8  # 小角度近似
            xyz = rotvec / 2
            q = torch.tensor([w, xyz[0], xyz[1], xyz[2]], dtype=torch.float64, device=device)
            return Quaterniond(q / torch.norm(q))  # 归一化
        vec = rotvec / angle
        half_angle = angle / 2
        w = torch.cos(half_angle)
        xyz = vec * torch.sin(half_angle)
        q = torch.tensor([w, xyz[0], xyz[1], xyz[2]], dtype=torch.float64, device=device)
        return Quaterniond(q / torch.norm(q))  # 归一化
    
    def quaternion2vector(quaternion):
        axisd = AngleAxis.from_quaternion(quaternion)
        return axisd.angle * axisd.axis
    
    # RPY --> C_b^n, ZYX顺序
    def euler2matrix(euler):
        # 将欧拉角转换为张量并提取各轴旋转角度
        euler_tensor = torch.as_tensor(euler, dtype=torch.float64).view(3)
        roll, pitch, yaw = euler_tensor[0], euler_tensor[1], euler_tensor[2]
        # 1. 绕X轴旋转（roll）
        rx = AngleAxis(roll, [1.0, 0.0, 0.0])  # 对应Eigen::AngleAxisd(euler[0], UnitX())
        rx_mat = rx.to_rotation_matrix()
        # 2. 绕Y轴旋转（pitch）
        ry = AngleAxis(pitch, [0.0, 1.0, 0.0])  # 对应Eigen::AngleAxisd(euler[1], UnitY())
        ry_mat = ry.to_rotation_matrix()
        # 3. 绕Z轴旋转（yaw）
        rz = AngleAxis(yaw, [0.0, 0.0, 1.0])  # 对应Eigen::AngleAxisd(euler[2], UnitZ())
        rz_mat = rz.to_rotation_matrix()
        # 4. 旋转矩阵乘法：R = Rz * Ry * Rx（与Eigen乘法顺序完全一致）
        # 注意：矩阵乘法顺序与旋转施加顺序相反（先乘的矩阵对应后施加的旋转）
        rot_mat = rz_mat @ ry_mat @ rx_mat  # 等价于Rz * Ry * Rx
        return rot_mat
    
    def euler2quaternion(euler):
        # 将欧拉角转换为张量并提取各轴旋转角度
        euler_tensor = torch.as_tensor(euler, dtype=torch.float64).view(3)
        roll, pitch, yaw = euler_tensor[0], euler_tensor[1], euler_tensor[2]
        # 1. 绕X轴旋转的角轴 -> 四元数（roll）
        qx = AngleAxis(roll, [1.0, 0.0, 0.0]).to_quaternion()  # 对应Eigen::AngleAxisd(euler[0], UnitX())
        # 2. 绕Y轴旋转的角轴 -> 四元数（pitch）
        qy = AngleAxis(pitch, [0.0, 1.0, 0.0]).to_quaternion()  # 对应Eigen::AngleAxisd(euler[1], UnitY())
        # 3. 绕Z轴旋转的角轴 -> 四元数（yaw）
        qz = AngleAxis(yaw, [0.0, 0.0, 1.0]).to_quaternion()  # 对应Eigen::AngleAxisd(euler[2], UnitZ())
        # 4. 四元数乘法：q = qz * qy * qx（与Eigen中角轴乘法顺序一致）
        # 注意：四元数乘法顺序与旋转施加顺序相反（先乘的四元数对应后施加的旋转）
        quaternion = qz * qy * qx
        return quaternion

    def skewSymmetric(vector):
        """
        生成三维向量的反对称矩阵（完全对应Eigen的skewSymmetric函数）
        对于向量 v = [v0, v1, v2]，反对称矩阵为：
            [  0, -v2,  v1]
            [ v2,   0, -v0]
            [-v1,  v0,   0]
        参数:
            vector: 三维向量，形状为(3,)的序列、数组或张量
        返回:
            torch.Tensor: 3x3反对称矩阵
        """
        # 将输入转换为张量并提取分量
        vec = torch.as_tensor(vector, dtype=torch.float64).view(3)
        v0, v1, v2 = vec[0], vec[1], vec[2]
        
        # 构造反对称矩阵（与Eigen的初始化方式一一对应）
        mat = torch.tensor([
            [0.0, -v2,  v1],
            [v2,  0.0, -v0],
            [-v1, v0,  0.0]
        ], dtype=torch.float64)
        
        return mat

    def quaternionleft(q):
        """
        生成四元数左乘矩阵（4x4），满足 q × p = quaternionleft(q) @ p（向量形式）
        对应Eigen的quaternionleft函数
        参数:
            q: Quaterniond对象，单位四元数
        返回:
            torch.Tensor: 4x4左乘矩阵
        """
        if not isinstance(q, Quaterniond):
            raise TypeError("输入必须是Quaterniond类的实例")
        # 提取四元数分量
        w = q.w
        x = q.x
        y = q.y
        z = q.z
        vec = torch.tensor([x, y, z], dtype=torch.float64)  # 虚部向量
        # 初始化4x4矩阵
        ans = torch.zeros((4, 4), dtype=torch.float64)
        # 填充矩阵元素（与Eigen代码一一对应）
        ans[0, 0] = w  # ans(0, 0) = q.w()
        ans[0, 1:4] = -vec  # ans.block<1,3>(0,1) = -q.vec().transpose()
        ans[1:4, 0] = vec  # ans.block<3,1>(1,0) = q.vec()
        # ans.block<3,3>(1,1) = q.w()*I + skewSymmetric(q.vec())
        identity = torch.eye(3, dtype=torch.float64)
        skew = Rotation.skewSymmetric(vec)
        ans[1:4, 1:4] = w * identity + skew
        return ans

    def quaternionright(p):
        """
        生成四元数右乘矩阵（4x4），满足 p × q = quaternionright(q) @ p（向量形式）
        对应Eigen的quaternionright函数
        参数:
            p: Quaterniond对象，单位四元数
        返回:
            torch.Tensor: 4x4右乘矩阵
        """
        if not isinstance(p, Quaterniond):
            raise TypeError("输入必须是Quaterniond类的实例")
        
        # 提取四元数分量
        w = p.w
        x = p.x
        y = p.y
        z = p.z
        vec = torch.tensor([x, y, z], dtype=torch.float64)  # 虚部向量
        # 初始化4x4矩阵
        ans = torch.zeros((4, 4), dtype=torch.float64)
        # 填充矩阵元素（与Eigen代码一一对应）
        ans[0, 0] = w  # ans(0, 0) = p.w()
        ans[0, 1:4] = -vec  # ans.block<1,3>(0,1) = -p.vec().transpose()
        ans[1:4, 0] = vec  # ans.block<3,1>(1,0) = p.vec()
        # ans.block<3,3>(1,1) = p.w()*I - skewSymmetric(p.vec())
        identity = torch.eye(3, dtype=torch.float64)
        skew = Rotation.skewSymmetric(vec)
        ans[1:4, 1:4] = w * identity - skew  # 与左乘矩阵的区别：这里是减号
        return ans