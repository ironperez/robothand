import numpy as np
from math import cos, sin

class ModifiedDHRobot:
    def __init__(self, dh_params):
        """
        初始化机械臂DH参数
        :param dh_params: 改进DH参数列表，每个元素为[alpha, a, d, theta]的列表
                         单位：弧度(mm) 或 弧度(m) （需统一单位制）
        """
        self.dh_params = dh_params
        self.num_joints = len(dh_params)

    def get_transform_matrix(self, alpha, a, d, theta):
        """
        计算单个关节的改进DH变换矩阵
        :param alpha: 绕x轴的旋转角 (连杆扭角)
        :param a: 沿x轴的平移量 (连杆长度)
        :param d: 沿z轴的平移量 (连杆偏移)
        :param theta: 绕z轴的旋转角 (关节角度)
        :return: 4x4齐次变换矩阵
        """
        # 注意：改进DH参数的变换顺序为：
        # Rot_x(alpha) -> Trans_x(a) -> Rot_z(theta) -> Trans_z(d)
        ct = cos(theta)
        st = sin(theta)
        ca = cos(alpha)
        sa = sin(alpha)
        
        return np.array([
            [ct, -st,  0, a],
            [ca*st,  ct*ca, -sa, -d*sa],
            [sa*st,  sa*ct,  ca,    d*ca],
            [0,      0,      0,    1]
        ])

    def forward_kinematics(self, joint_angles):
        """
        计算正运动学
        :param joint_angles: 关节角度列表（弧度）
        :return: 末端执行器的位姿 (4x4齐次变换矩阵)
        """
        assert len(joint_angles) == self.num_joints, "关节角度数量与DH参数不匹配"
        
        T = np.eye(4)  # 初始化单位矩阵
        
        for i in range(self.num_joints):
            # 获取当前关节的DH参数
            alpha, a, d, theta = self.dh_params[i]
            
            # 将当前关节角度代入theta
            current_theta = theta + joint_angles[i]
            
            # 计算当前关节变换矩阵
            Ti = self.get_transform_matrix(alpha, a, d, current_theta)
            
            # 累积变换矩阵
            T = T @ Ti  # 使用矩阵乘法运算符
            
        return T

    @staticmethod #静态类
    def get_position_orientation(T):
        """
        从变换矩阵中提取位置和欧拉角
        :param T: 4x4齐次变换矩阵
        :return: position (x, y, z), orientation (roll, pitch, yaw) 单位：弧度
        """
        position = T[:3, 3]
        #态方法不访问类或实例属
        # 计算欧拉角 (ZYX顺序)
        sy = np.sqrt(T[0,0]**2 + T[1,0]**2)
        singular = sy < 1e-6
        
        if not singular:
            roll = np.arctan2(T[2,1], T[2,2])
            pitch = np.arctan2(-T[2,0], sy)
            yaw = np.arctan2(T[1,0], T[0,0])
        else:
            roll = np.arctan2(-T[1,2], T[1,1])
            pitch = np.arctan2(-T[2,0], sy)
            yaw = 0
        
        return position, np.array([roll, pitch, yaw])

if __name__ == "__main__":
    # 示例：六连杆机械臂改进DH参数
    
    # 初始化各轴长度
    #确认各个关节长度，为如下确定
    # 
    #       a4 |-----------.---->
    #          .    d4       dt
    #       a3 |
    #      a2  |
    #    ------|
    # d1|    
    #   |
    # ——————    
    d1 = 1    
    a2 = 1
    a3 = 1
    d4 = 1
    a4 = 1
    dt = 1
    j1 = 0
    j2 = 0
    j3 = 0
    j4 = 0
    j5 = 0
    j6 = 0





    # Format: [alpha, a, d, theta] (单位：弧度，米)
    dh_params = [
        [0, 0, d1, 0],    # 关节1
        [np.pi/2, a2, 0, 0+np.pi/2],      # 关节2
        [0, a3, 0, 0],    # 关节3
        [np.pi/2,a4,d4,0], #关节4
        [-np.pi/2,0,0,0], #关节5
        [np.pi/2,0,0,0], #关节6
        [0,0,dt,0]
    ]
    
    # 初始化机械臂
    robot = ModifiedDHRobot(dh_params)
    
    # 测试案例：所有关节角度为0
    joint_angles = [j1, j2,j3,
                    j4,j5,j6,0]
    T = robot.forward_kinematics(joint_angles)
    position, orientation = robot.get_position_orientation(T)
    
    print("末端位置:", position)
    print("末端姿态（欧拉角）:", orientation)
