import torch
import numpy as np
import time
import matplotlib.pyplot as plt
from src.kf_gins.insmech import INSMech
from src.common.sensor_types import IMU
from src.common.rotation import Rotation
from src.kf_gins.kf_gins_types import PVA, Attitude
from src.common.earth import WGS84_WIE, Earth
from src.common.quaterniond import Quaterniond

def euler_to_rotation_matrix(euler, device='cpu'):
    """将欧拉角（滚转、俯仰、偏航）转换为 3x3 旋转矩阵（3-2-1 序）。"""
    roll, pitch, yaw = euler
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    
    rot_mat = torch.tensor([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr]
    ], dtype=torch.float64, device=device)
    return rot_mat

def add_imu_noise(dtheta, dvel, arw=0.05, vrw=0.05, dt=0.01, seed=42):
    """为 IMU 数据添加高斯噪声，模拟真实 IMU 的噪声特性。"""
    torch.manual_seed(seed)
    sigma_dtheta = arw * np.pi / 180 / np.sqrt(3600) * np.sqrt(dt)
    sigma_dvel = vrw / np.sqrt(3600) * np.sqrt(dt)
    dtheta_noisy = dtheta + torch.normal(mean=0.0, std=sigma_dtheta, size=dtheta.shape, 
                                        dtype=torch.float64, device=dtheta.device)
    dvel_noisy = dvel + torch.normal(mean=0.0, std=sigma_dvel, size=dvel.shape, 
                                    dtype=torch.float64, device=dvel.device)
    return dtheta_noisy, dvel_noisy

def from_angle_axis(angle, axis):
    """从旋转角度和轴构造四元数。"""
    half_angle = angle / 2
    w = torch.cos(half_angle)
    sin_half = torch.sin(half_angle)
    x, y, z = axis * sin_half
    return Quaterniond(torch.tensor([w, x, y, z], dtype=torch.float64, device=axis.device))

import numpy as np
import torch
import matplotlib.pyplot as plt

# Assuming necessary classes and functions like PVA, Attitude, IMU, INSMech, Quaterniond, euler_to_rotation_matrix, add_imu_noise are defined elsewhere.
# Also assuming Rotation is from scipy.spatial.transform or similar if available.

def compute_ideal_imu_increments(pva, dt, device='cpu', odovel=None):
    """Compute ideal IMU increments (dtheta, dvel) for given PVA assuming constant velocity and attitude in navigation frame."""
    OMEGA_IE = 7.2921151467e-5
    A = 6378137.0
    E2 = 0.00669437999014
    
    pos = pva.pos
    vel = pva.vel
    cbn = pva.att.cbn  # Assuming cbn is C_b^n
    cnb = cbn.T  # C_n^b
    
    L = pos[0]
    h = pos[2]
    sin_L = torch.sin(L)
    cos_L = torch.cos(L)
    
    denom = torch.sqrt(1 - E2 * sin_L**2)
    Rn = A / denom
    Rm = A * (1 - E2) / denom**3
    
    # omega_en_n
    omega_en_n = torch.tensor([
        vel[1] / (Rn + h),
        -vel[0] / (Rm + h),
        -vel[1] * torch.tan(L) / (Rn + h)
    ], dtype=torch.float64, device=device)
    
    # omega_ie_n (NED convention, z down positive)
    omega_ie_n = OMEGA_IE * torch.tensor([
        cos_L,
        0.0,
        sin_L
    ], dtype=torch.float64, device=device)
    
    # omega_in_n
    omega_in_n = omega_ie_n + omega_en_n
    
    # omega_ib_b
    omega_ib_b = torch.matmul(cnb, omega_in_n)
    dtheta = omega_ib_b * dt
    
    # Gravity (Somigliana formula approximation)
    sin_2L = torch.sin(2 * L)
    g0 = 9.780327 * (1 + 0.0053024 * sin_L**2 - 0.0000058 * sin_2L**2)
    g = g0 - 3.086e-6 * h
    g_n = torch.tensor([0.0, 0.0, g], dtype=torch.float64, device=device)  # g positive down
    
    # Cross term: (2 omega_ie_n + omega_en_n) x vel
    cross_term = torch.linalg.cross(2 * omega_ie_n + omega_en_n, vel)
    
    # f_n
    f_n = cross_term - g_n
    
    # f_b
    f_b = torch.matmul(cnb, f_n)
    dvel = f_b * dt
    
    # If odovel is provided, use it; else zero (assuming no odometer for pure INS test)
    if odovel is None:
        odovel = torch.zeros(3, dtype=torch.float64, device=device)
    
    return dtheta, dvel, odovel

def compute_expected_pos(pos, vel, dt, device='cpu'):
    """Compute expected position update assuming constant velocity over dt."""
    A = 6378137.0
    E2 = 0.00669437999014
    
    L = pos[0]
    h = pos[2]
    sin_L = torch.sin(L)
    cos_L = torch.cos(L)
    
    denom = torch.sqrt(1 - E2 * sin_L**2)
    Rn = A / denom
    Rm = A * (1 - E2) / denom**3
    
    dlat = vel[0] * dt / (Rm + h)
    dlon = vel[1] * dt / (Rn + h) / cos_L
    dh = -vel[2] * dt  # Assuming vd positive down, height decreases
    
    return pos + torch.tensor([dlat, dlon, dh], dtype=torch.float64, device=device)

def test_insmech(num_steps=1, noise_level=None, test_case="default"):
    """Improved test for INS mechanization algorithm to measure computational errors in parameters.
    Uses ideal IMU increments for constant PVA, checks if vel/att remain constant, pos updates as expected.
    Supports multi-step to observe accumulation errors (drift due to parameter mismatches or approximations).
    """
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    pos = torch.tensor([np.deg2rad(30.0), np.deg2rad(120.0), 100.0], 
                       dtype=torch.float64, device=device)
    vel = torch.tensor([10., 10.0, 10.], 
                       dtype=torch.float64, device=device)
    euler = torch.tensor([0.1, 0.2, 0.3], 
                         dtype=torch.float64, device=device)
    
    try:
        cbn = Rotation.euler2matrix(euler)
    except AttributeError:
        cbn = euler_to_rotation_matrix(euler, device=device)
    
    qbn = Quaterniond.from_rotation_matrix(cbn)
    att = Attitude(qbn=qbn, cbn=cbn, euler=euler)
    pvainit = PVA(pos=pos.clone().detach(), vel=vel.clone().detach(), att=att)
    import copy
    pvapre = copy.deepcopy(pvainit)  # Use clone if PVA has clone method, else deepcopy
    pvacur = copy.deepcopy(pvainit)
    
    dt = 0.01
    timestamp = 1.0
    
    if test_case == "static":
        vel = torch.zeros_like(vel)
        pvainit.vel = vel
        pvapre.vel = vel
        pvacur.vel = vel
    
    if test_case == "zero_dtheta":
        # Override for special case
        pass  # Will compute ideal but set dtheta=0 to test sensitivity
    elif test_case == "large_dtheta":
        pass  # Can override after computing
    elif test_case == "no_odovel":
        odovel = torch.zeros(3, dtype=torch.float64, device=device)
    else:
        odovel = None  # Compute ideal sets to 0
    
    # Compute ideal increments based on initial PVA
    dtheta, dvel, odovel = compute_ideal_imu_increments(pvainit, dt, device, odovel)
    
    if test_case == "zero_dtheta":
        dtheta = torch.zeros_like(dtheta)
    elif test_case == "large_dtheta":
        dtheta = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64, device=device)
    elif test_case == "no_odovel":
        odovel = torch.zeros_like(odovel)
    
    if noise_level:
        arw, vrw = noise_level
        dtheta, dvel = add_imu_noise(dtheta, dvel, arw=arw, vrw=vrw, dt=dt)
    
    pos_changes = []  # Not errors, but changes
    vel_errors = []
    att_errors = []
    times = []
    
    for i in range(num_steps):
        imupre = IMU(
            time=torch.tensor(timestamp, dtype=torch.float64, device=device),
            dt=torch.tensor(dt, dtype=torch.float64, device=device),
            dtheta=dtheta.clone().detach(),
            dvel=dvel.clone().detach(),
            odovel=odovel.clone().detach()
        )
        imucur = IMU(
            time=torch.tensor(timestamp + dt, dtype=torch.float64, device=device),
            dt=torch.tensor(dt, dtype=torch.float64, device=device),
            dtheta=dtheta.clone().detach(),
            dvel=dvel.clone().detach(),
            odovel=odovel.clone().detach()
        )
        
        if i == 0:
            print(f"\nTest Case: {test_case}, Steps: {num_steps}, Noise: {noise_level}")
            print("Initial PVA:")
            print("Position (lat, lon, height):", pvainit.pos.cpu().numpy())
            print("Velocity (m/s):", pvainit.vel.cpu().numpy())
            print("Attitude Euler (rad):", pvainit.att.euler.cpu().numpy())
            print("Ideal dtheta:", dtheta.cpu().numpy())
            print("Ideal dvel:", dvel.cpu().numpy())
            print("odovel:", odovel.cpu().numpy())
        
        result = INSMech.insMesh(pvapre, pvacur, imupre, imucur)
        pvapre = copy.deepcopy(pvacur)
        pvacur = copy.deepcopy(result)
        timestamp += dt
        
        # For multi-step, expected is cumulative, but since using constant increments, approximate
        pos_changes.append((pvacur.pos - pvainit.pos).cpu().numpy())
        vel_errors.append((pvacur.vel - pvainit.vel).cpu().numpy())
        att_errors.append((pvacur.att.euler - pvainit.att.euler).cpu().numpy())
        times.append(timestamp)
    
    print("\nTest INSMech Results (Final):")
    print("Position (lat, lon, height):", result.pos.cpu().numpy())
    print("Velocity (m/s):", result.vel.cpu().numpy())
    print("Attitude Euler angles (rad):", result.att.euler.cpu().numpy())
    print("Position change (rad, rad, m):", pos_changes[-1])
    print("Velocity error (m/s):", vel_errors[-1])
    print("Attitude error (rad):", att_errors[-1])
    
    # Compute expected final pos for single step or approximate for multi (cumulative simple integration)
    expected_pos = compute_expected_pos(pvainit.pos, pvainit.vel, dt * num_steps, device)
    expected_pos_change = (expected_pos - pvainit.pos).cpu().numpy()
    print("Expected position change (approx for multi-step):", expected_pos_change)
    pos_diff = (result.pos - expected_pos).cpu().numpy()
    print("Position diff from expected:", pos_diff)
    
    if num_steps > 1:
        plt.figure(figsize=(10, 8))
        plt.subplot(3, 1, 1)
        plt.plot(times, [change[2] for change in pos_changes], label="Height change (m)")
        plt.xlabel("Time (s)")
        plt.ylabel("Height Change (m)")
        plt.legend()
        plt.subplot(3, 1, 2)
        plt.plot(times, vel_errors, label=["Vel N", "Vel E", "Vel D"])
        plt.xlabel("Time (s)")
        plt.ylabel("Velocity Error (m/s)")
        plt.legend()
        plt.subplot(3, 1, 3)
        plt.plot(times, att_errors, label=["Roll", "Pitch", "Yaw"])
        plt.xlabel("Time (s)")
        plt.ylabel("Attitude Error (rad)")
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    # Assertions for correctness (vel and att should have zero error, pos match expected)
    # Tolerances for floating-point and approximation in multi-step
    tol = 1e-10 if num_steps == 1 else 1e-6 * num_steps * dt
    assert torch.allclose(result.vel, pvainit.vel, atol=tol), f"Velocity error too large: {torch.norm(result.vel - pvainit.vel)}"
    assert torch.allclose(result.att.euler, pvainit.att.euler, atol=tol), f"Attitude error too large: {torch.norm(result.att.euler - pvainit.euler)}"
    assert torch.allclose(result.pos, expected_pos, atol=tol), f"Position diff too large: {torch.norm(result.pos - expected_pos)}"
    
    # For parameter error measurement, if drift in vel/att >0, it indicates mismatch in params like omega_ie, g, etc.
    vel_drift_norm = np.linalg.norm(vel_errors[-1])
    att_drift_norm = np.linalg.norm(att_errors[-1])
    pos_diff_norm = np.linalg.norm(pos_diff)
    print(f"Measured vel drift norm: {vel_drift_norm:.2e} m/s (should be ~0 if params correct)")
    print(f"Measured att drift norm: {att_drift_norm:.2e} rad (should be ~0 if params correct)")
    print(f"Measured pos diff norm: {pos_diff_norm:.2e} (should be ~0 if params correct)")
    
    print("INSMech test passed successfully!")

def benchmark_insmech(num_steps=10000):
    """测试 INSMech 的计算性能。"""
    import time
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pos = torch.tensor([np.deg2rad(30.0), np.deg2rad(120.0), 100.0], dtype=torch.float64, device=device)
    vel = torch.tensor([10.0, 20.0, 5.0], dtype=torch.float64, device=device)
    euler = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64, device=device)
    cbn = euler_to_rotation_matrix(euler, device=device)
    qbn = Quaterniond.from_rotation_matrix(cbn)
    att = Attitude(qbn=qbn, cbn=cbn, euler=euler)
    pvapre = PVA(pos=pos.clone().detach(), vel=vel.clone().detach(), att=att)
    pvacur = PVA(pos=pos.clone().detach(), vel=vel.clone().detach(), att=att)
    
    dt = 0.01
    timestamp = 1.0
    dtheta = torch.tensor([0.001, 0.002, 0.003], dtype=torch.float64, device=device)
    dvel = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64, device=device)
    odovel = torch.tensor([0.05, 0.1, 0.0], dtype=torch.float64, device=device)
    
    imupre = IMU(time=torch.tensor(timestamp, dtype=torch.float64, device=device), 
                 dt=torch.tensor(dt, dtype=torch.float64, device=device), 
                 dtheta=dtheta.clone().detach(), dvel=dvel.clone().detach(), odovel=odovel.clone().detach())
    imucur = IMU(time=torch.tensor(timestamp + dt, dtype=torch.float64, device=device), 
                 dt=torch.tensor(dt, dtype=torch.float64, device=device), 
                 dtheta=dtheta.clone().detach(), dvel=dvel.clone().detach(), odovel=odovel.clone().detach())
    
    start_time = time.time()
    for _ in range(num_steps):
        result = INSMech.insMesh(pvapre, pvacur, imupre, imucur)
    elapsed = time.time() - start_time
    print(f"\nBenchmark: Processed {num_steps} steps in {elapsed:.3f}s, {num_steps/elapsed:.3f} steps/s")

def test_edge_cases():
    """测试边角情况的 INSMech 性能。"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pos = torch.tensor([np.deg2rad(30.0), np.deg2rad(120.0), 100.0], dtype=torch.float64, device=device)
    vel = torch.tensor([10.0, 20.0, 5.0], dtype=torch.float64, device=device)
    euler = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64, device=device)
    cbn = euler_to_rotation_matrix(euler, device=device)
    qbn = Quaterniond.from_rotation_matrix(cbn)
    att = Attitude(qbn=qbn, cbn=cbn, euler=euler)
    
    dt = 0.01
    timestamp = 1.0
    dtheta = torch.tensor([0.001, 0.002, 0.003], dtype=torch.float64, device=device)
    dvel = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64, device=device)
    odovel = torch.tensor([0.05, 0.1, 0.0], dtype=torch.float64, device=device)
    
    edge_cases = [
        ("Zero dtheta", torch.zeros(3, dtype=torch.float64, device=device), dvel.clone(), odovel.clone()),
        ("Large dtheta", torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64, device=device), dvel.clone(), odovel.clone()),
        ("No odometry", dtheta.clone(), dvel.clone(), torch.zeros(3, dtype=torch.float64, device=device))
    ]
    
    for case_name, dtheta_test, dvel_test, odovel_test in edge_cases:
        pvapre = PVA(pos=pos.clone().detach(), vel=vel.clone().detach(), att=att)
        pvacur = PVA(pos=pos.clone().detach(), vel=vel.clone().detach(), att=att)
        
        print(f"\nTesting {case_name}:")
        imupre = IMU(time=torch.tensor(timestamp, dtype=torch.float64, device=device), 
                     dt=torch.tensor(dt, dtype=torch.float64, device=device), 
                     dtheta=dtheta_test, dvel=dvel_test, odovel=odovel_test)
        imucur = IMU(time=torch.tensor(timestamp + dt, dtype=torch.float64, device=device), 
                     dt=torch.tensor(dt, dtype=torch.float64, device=device), 
                     dtheta=dtheta_test.clone().detach(), dvel=dvel_test.clone().detach(), 
                     odovel=odovel_test.clone().detach())
        
        result = INSMech.insMesh(pvapre, pvacur, imupre, imucur)
        print("Position (lat, lon, height):", result.pos.cpu().numpy())
        print("Velocity (m/s):", result.vel.cpu().numpy())
        print("Attitude Euler angles (rad):", result.att.euler.cpu().numpy())
        print("Position error (deg, deg, m):", (result.pos - pos).cpu().numpy())
        print("Velocity error (m/s):", (result.vel - vel).cpu().numpy())
        print("Attitude error (rad):", (result.att.euler - euler).cpu().numpy())

def test_noise_levels():
    """测试不同 IMU 噪声等级的性能。"""
    noise_levels = [
        ("Consumer", 0.5, 0.5),
        ("Industrial", 0.05, 0.05),
        ("Tactical", 0.01, 0.01)
    ]
    
    for imu_type, arw, vrw in noise_levels:
        print(f"\nTesting {imu_type} IMU (ARW={arw}°/√hr, VRW={vrw} m/s/√hr):")
        test_insmech(num_steps=100, noise_level=(arw, vrw), test_case=f"{imu_type}_noise")

def test_quaternion_update():
    """验证四元数姿态更新的正确性。"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    euler = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64, device=device)
    cbn = euler_to_rotation_matrix(euler, device=device)
    qbn = Quaterniond.from_rotation_matrix(cbn)
    
    dtheta = torch.tensor([0.001, 0.002, 0.003], dtype=torch.float64, device=device)
    angle = torch.norm(dtheta)
    axis = dtheta / (angle + 1e-12)
    q_delta = from_angle_axis(angle, axis)
    qbn_updated = qbn * q_delta
    try:
        euler_updated = Rotation.matrix2euler(qbn_updated.to_rotation_matrix())
    except AttributeError:
        cbn_updated = qbn_updated.to_rotation_matrix()
        roll = torch.atan2(cbn_updated[2, 1], cbn_updated[2, 2])
        pitch = torch.asin(-cbn_updated[2, 0])
        yaw = torch.atan2(cbn_updated[1, 0], cbn_updated[0, 0])
        euler_updated = torch.tensor([roll, pitch, yaw], dtype=torch.float64, device=device)
    
    print("\nQuaternion Update Test:")
    print("Initial Euler (rad):", euler.cpu().numpy())
    print("Updated Euler (rad):", euler_updated.cpu().numpy())
    print("Euler change (rad):", (euler_updated - euler).cpu().numpy())

def test_imu_bias(num_steps=6000, gyro_bias=0.01, accel_bias=0.1):
    """测试 IMU 偏置对长时间积分的影响。"""
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    pos = torch.tensor([np.deg2rad(30.0), np.deg2rad(120.0), 100.0], dtype=torch.float64, device=device)
    vel = torch.tensor([10.0, 20.0, 5.0], dtype=torch.float64, device=device)
    euler = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64, device=device)
    cbn = euler_to_rotation_matrix(euler, device=device)
    qbn = Quaterniond.from_rotation_matrix(cbn)
    att = Attitude(qbn=qbn, cbn=cbn, euler=euler)
    pvapre = PVA(pos=pos.clone().detach(), vel=vel.clone().detach(), att=att)
    pvacur = PVA(pos=pos.clone().detach(), vel=vel.clone().detach(), att=att)
    
    dt = 0.01
    timestamp = 1.0
    dtheta = torch.tensor([0.001, 0.002, 0.003], dtype=torch.float64, device=device)
    dvel = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64, device=device)
    odovel = torch.tensor([0.05, 0.1, 0.0], dtype=torch.float64, device=device)
    
    gyro_bias = torch.tensor([gyro_bias] * 3, dtype=torch.float64, device=device) * np.pi / 180 / 3600
    accel_bias = torch.tensor([accel_bias] * 3, dtype=torch.float64, device=device) / 1000
    
    pos_errors, vel_errors, att_errors = [], [], []
    times = []
    
    for i in range(num_steps):
        dtheta_biased = dtheta + gyro_bias * dt
        dvel_biased = dvel + accel_bias * dt
        imupre = IMU(time=torch.tensor(timestamp, dtype=torch.float64, device=device), 
                     dt=torch.tensor(dt, dtype=torch.float64, device=device), 
                     dtheta=dtheta_biased, dvel=dvel_biased, odovel=odovel.clone().detach())
        imucur = IMU(time=torch.tensor(timestamp + dt, dtype=torch.float64, device=device), 
                     dt=torch.tensor(dt, dtype=torch.float64, device=device), 
                     dtheta=dtheta_biased.clone().detach(), dvel=dvel_biased.clone().detach(), 
                     odovel=odovel.clone().detach())
        
        result = INSMech.insMesh(pvapre, pvacur, imupre, imucur)
        pvapre = pvacur
        pvacur = result
        timestamp += dt
        
        pos_errors.append((pvacur.pos - pos).cpu().numpy())
        vel_errors.append((pvacur.vel - vel).cpu().numpy())
        att_errors.append((pvacur.att.euler - euler).cpu().numpy())
        times.append(timestamp)
    
    print(f"\nIMU Bias Test (Gyro bias={gyro_bias}°/s, Accel bias={accel_bias}mg):")
    print("Final Position error (deg, deg, m):", pos_errors[-1])
    print("Final Velocity error (m/s):", vel_errors[-1])
    print("Final Attitude error (rad):", att_errors[-1])
    
    plt.figure(figsize=(10, 8))
    plt.subplot(3, 1, 1)
    plt.plot(times, [err[2] for err in pos_errors], label="Height error (m)")
    plt.xlabel("Time (s)")
    plt.ylabel("Height Error (m)")
    plt.legend()
    plt.subplot(3, 1, 2)
    plt.plot(times, [err for err in vel_errors], label=["Vel X", "Vel Y", "Vel Z"])
    plt.xlabel("Time (s)")
    plt.ylabel("Velocity Error (m/s)")
    plt.legend()
    plt.subplot(3, 1, 3)
    plt.plot(times, [err for err in att_errors], label=["Roll", "Pitch", "Yaw"])
    plt.xlabel("Time (s)")
    plt.ylabel("Attitude Error (rad)")
    plt.legend()
    plt.tight_layout()
    plt.show()

def test_gravity_compensation():
    """验证重力补偿是否正确。"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pos = torch.tensor([np.deg2rad(30.0), np.deg2rad(120.0), 100.0], dtype=torch.float64, device=device)
    vel = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64, device=device)
    euler = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64, device=device)
    cbn = euler_to_rotation_matrix(euler, device=device)
    qbn = Quaterniond.from_rotation_matrix(cbn)
    att = Attitude(qbn=qbn, cbn=cbn, euler=euler)
    pvapre = PVA(pos=pos.clone().detach(), vel=vel.clone().detach(), att=att)
    pvacur = PVA(pos=pos.clone().detach(), vel=vel.clone().detach(), att=att)
    
    dt = 0.01
    timestamp = 1.0
    dtheta = torch.zeros(3, dtype=torch.float64, device=device)
    dvel = torch.zeros(3, dtype=torch.float64, device=device)
    odovel = torch.zeros(3, dtype=torch.float64, device=device)
    
    imupre = IMU(time=torch.tensor(timestamp, dtype=torch.float64, device=device), 
                 dt=torch.tensor(dt, dtype=torch.float64, device=device), 
                 dtheta=dtheta, dvel=dvel, odovel=odovel)
    imucur = IMU(time=torch.tensor(timestamp + dt, dtype=torch.float64, device=device), 
                 dt=torch.tensor(dt, dtype=torch.float64, device=device), 
                 dtheta=dtheta.clone().detach(), dvel=dvel.clone().detach(), odovel=odovel.clone().detach())
    
    result = INSMech.insMesh(pvapre, pvacur, imupre, imucur)
    print("\nGravity Compensation Test (Static, zero inputs):")
    print("Position (lat, lon, height):", result.pos.cpu().numpy())
    print("Velocity (m/s):", result.vel.cpu().numpy())
    print("Attitude Euler angles (rad):", result.att.euler.cpu().numpy())
    print("Position error (deg, deg, m):", (result.pos - pos).cpu().numpy())
    print("Velocity error (m/s):", (result.vel - vel).cpu().numpy())
    print("Attitude error (rad):", (result.att.euler - euler).cpu().numpy())

if __name__ == "__main__":
    test_insmech(num_steps=1, noise_level=None, test_case="default")

    # test_noise_levels()
    # test_insmech(num_steps=6000, noise_level=(0.05, 0.05), test_case="long_term")
    # test_edge_cases()
    # test_quaternion_update()
    # test_imu_bias(num_steps=6000, gyro_bias=0.01, accel_bias=0.1)
    # test_gravity_compensation()
    # benchmark_insmech(num_steps=10000)