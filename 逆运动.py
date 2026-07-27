import numpy as np
from math import cos, sin,atan2, sqrt, pi, acos, radians

#输入一个参数矩阵，角度已经提前定义
class ModifiedDHRobotIK:
    def __init__(self, dh_params):
        self.dh_params = dh_params
        self.num_joints = len(dh_params)
#此逆解只适合6轴机器人
    def inverse_kinematics(self,T_target):
        """
        6轴机器人逆运动学解析解（腕部解耦方法）
        :param T_target: 目标位姿（4x4齐次变换矩阵）
        :param dh_params: DH参数表 [a, alpha, d, theta]（最后一行为末端工具）
        :return: 所有可能的关节角度解列表
        """
    #提取DH参数,使用改进DH包括d_t
    # Format: [alpha, a, d, theta] (单位：弧度，米)
    #其中
        _, _, d_1, _ = self.dh_params[0]
        _, a_2, _, _ = self.dh_params[1]
        _, a_3, _, _ = self.dh_params[2]
        _, a_4, d_4, _ = self.dh_params[3]
        _, _, _, _ = self.dh_params[4]
        _, _, _, _ = self.dh_params[5]
        _, _, d_t, _ = self.dh_params[6]

    # ----------------- 第一步：计算腕部中心点（Wrist Center） -----------------
    #最后矩阵求逆，与目标举证向乘，得到腕部矩阵T。
    #腕部中心位置为三集中为一点，目标位置离腕部距离为dt、
        Ti = self.get_transform_matrix(0, 0, d_t, 0)
        Ti = np.linalg.inv(Ti)
        T = T_target @ Ti
        R_target = T[:3,:3]
        P_target = T[:3, 3]
        xc,yc,zc = P_target
        nx = R_target[0,0]
        ax = R_target[0,2]
        ny = R_target[1,0]
        ay = R_target[1,2]
        nz = R_target[2,0]
        az = R_target[2,2]
     # ----------------- 第二步：解前三关节（theta1,theta2,theta3）此三角度为原点偏差角度 -----------------
     #解关节1
        theta1_1 = atan2(yc, xc)
     #解关节3
        LBC = sqrt(a_4**2+d_4**2)
        LAC = sqrt((a_3+a_4)**2+d_4**2)
        LAB = a_3
        LACp = sqrt((sqrt(xc**2+yc**2)-a_2)**2+(zc-d_1)**2)
        c3p = (LAB**2+LBC**2-LACp**2)/(2*LAB*LBC)
        C3B = (LAB**2+LBC**2-LAC**2)/(2*LAB*LBC)
        theta3_1 = acos(c3p)-acos(C3B)#适合远点
        #theta3_2 = acos(C3B)-acos(c3p)#适合近点
    #另外有一种解法，不过扭曲过大，不适合工业机器人
    #解关节2
        LBCp = sqrt((sqrt(xc**2+yc**2)-a_2)**2+(zc-d_1-a_3)**2)
        c2p = (LAB**2+LACp**2-LBCp**2)/(2*LAB*LACp)
        C2B = (LAB**2+LACp**2-LBC**2)/(2*LAB*LACp)
        theta2_1 = acos(c2p)-acos(C2B)#适合远点
        theta2_2 = -acos(c2p)-acos(C2B)#只适合近点
        
    #另外有其他两种解法，不过扭曲过大，不适合工业机器人
    #-------------------第三步：求最优角度(本例求转动角度最小)

        if abs(theta2_1)<abs(theta2_2):
            theta2 = theta2_1
        else:
            theta2 = theta2_2
        theta1 = theta1_1
        theta3 = theta3_1
    #-------------------赋值
        c1 = cos(theta1)
        s1 = sin(theta1)
        c23 = cos(theta2+theta3)
        s23 = sin(theta2+theta3)

    # ----------------- 第四步：解后1三关节（theta4,theta5,theta6）-----------------
    #解关节4
        h1 = ax*c1*c23+ay*s1*c23+az*s23
        h2 = ax*s1-ay*c1
        theta4 = atan2(h2,h1)
        s52 = h1**2+h2**2
    #-------------------赋值
        c4 = cos(theta4)
        s4 = sin(theta4)
    #-------------------判断是否处于奇异位-----------------------
    #解关节5
        if s52 < 1:
            print("theta5处于奇异位,万相锁")
            theta5 = 0
            theta4 = 0
        else:
            p1 = ax*(s1*s4+c1*c4*c23)+ay(s1*c4*c23-c1*s4)+az*(c4*s23)
            p2 = ax*(c1*s23)+ay*(s1*s23)+az*(-c23)
            theta5 = atan2(p1,p2)
    #-------------------赋值       
            c5 = cos(theta5)
            s5 = sin(theta5)
    #解关节6
        m11 = s1*s4*c5-c1*s5*s23+c1*c4*c23
        m12 = -c1*s4*c5-s1*s5*s23+s1*c4*c23
        m13 = s5*c23+c4*c5*s23
        m31 = s1*c4-c1*s4*c23
        m32 = -c1*c4-s1*s4*c23
        m33 = -s4*s23
        theta6 = atan2(nx*m31+ny*m32+nz*m33,nx*m11+ny*m12+nz*m13)
        solutions = []
        solutions.append([theta1, theta2, theta3,theta4,theta5,theta6])
        return solutions
        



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
    @staticmethod
    def get_euler_transform_matrix(position, euler_angles):
        """
        从位置和欧拉角（ZYX顺序）构建4x4齐次变换矩阵
        :param position: [x, y, z] 位置向量
        :param euler_angles: [roll, pitch, yaw] 欧拉角（弧度）
        :return: 4x4齐次变换矩阵
        """
        x, y, z = position
        roll, pitch, yaw = euler_angles
    
        # 计算旋转矩阵（ZYX顺序：R = Rz(yaw) * Ry(pitch) * Rx(roll))
        cr, sr = cos(roll), sin(roll)
        cp, sp = cos(pitch), sin(pitch)
        cy, sy = cos(yaw), sin(yaw)
    
        R = np.array([
            [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
            [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
            [  -sp,            cp*sr,            cp*cr]
            ])
    
        # 构建齐次变换矩阵
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [x, y, z]
    
        return T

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
    #---------------输入目标位置姿势
    position_x = 3
    position_y = 0
    position_z = 3
    euler_angles_x = radians(180)
    euler_angles_y = radians(-90)
    euler_angles_z = radians(0)
    position = [position_x,position_y,position_z]
    euler_angles = [euler_angles_x,euler_angles_y,euler_angles_z]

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
    robot = ModifiedDHRobotIK(dh_params)
    T_target = robot.get_euler_transform_matrix(position,euler_angles)
    T_target=np.round(T_target,2)
    solutions = robot.inverse_kinematics(T_target)
    print("各关节角度：",solutions)
    # 测试案例：输入目标姿势与位置

     