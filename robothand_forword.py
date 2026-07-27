import sys
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QLineEdit, QPushButton, 
                             QFormLayout, QGroupBox)
from PyQt5.QtCore import Qt
import numpy as np
from math import cos, sin

#初始化界面
class RobotKinematicsUI(QMainWindow):
    def __init__(self):
        super().__init__()
        #标题布局
        self.setWindowTitle("机械臂正运动学计算器")
        self.setGeometry(100, 100, 800, 600)

        # 主控件
        self.main_widget = QWidget()
        self.setCentralWidget(self.main_widget) #中心控件
        # 主布局，水平布局
        self.main_layout = QHBoxLayout()
        self.main_widget.setLayout(self.main_layout)
        # 左侧参数输入区
        self.setup_parameter_input()  
        # 右侧结果显示区
        self.setup_result_display()
        # 初始化机器人模型
        self.init_robot_model()
        # 计算初始结果
        self.calculate()
    #左侧输入
    def setup_parameter_input(self):
        """设置参数输入区域,生成界面如下"""
        '''
        ┌─────────────────────────────────┐
        │ 参数和关节角度                    │
        ├─────────────────────────────────┤
        │ d1 (mm)   [1.0       ]          │
        │ a2 (mm)   [1.0       ]          │
        │ ...                             │
        │ j1 (deg)  [0.0       ]          │
        │ j2 (deg)  [0.0       ]          │
        │ ...                             │
        └─────────────────────────────────┘
        '''
        #表布局
        param_group = QGroupBox("DH参数和关节角度")
        param_layout = QFormLayout()

        # 六轴机械臂关键参数输入
        self.dh_inputs = {}
        dh_params = [
            ('d1 (mm)', '1.0'), 
            ('a2 (mm)', '1.0'),
            ('a3 (mm)', '1.0'),
            ('d4 (mm)', '1.0'),
            ('a4 (mm)', '1.0'),
            ('dt (mm)', '1.0')
        ]
        for name, default in dh_params:
            line_edit = QLineEdit(default)#创建文本输入框
            line_edit.setAlignment(Qt.AlignRight)  #文本右对齐
            line_edit.textChanged.connect(self.calculate)  # 绑定计算函数，实时计算
            self.dh_inputs[name.split()[0]] = line_edit  # 存入字典（键为 'd1'）
            param_layout.addRow(QLabel(name), line_edit)  # 添加到布局 
        
        # 关节移动角度输入
        self.joint_inputs = {}
        joint_params = [
            ('j1 (deg)', '0.0'),
            ('j2 (deg)', '0.0'),
            ('j3 (deg)', '0.0'),
            ('j4 (deg)', '0.0'),
            ('j5 (deg)', '0.0'),
            ('j6 (deg)', '0.0')
        ]
        
        for name, default in joint_params:
            line_edit = QLineEdit(default)  #创建文本输入框
            line_edit.setAlignment(Qt.AlignRight)   #文本右对齐
            line_edit.textChanged.connect(self.calculate) # 绑定计算函数，实时计算
            self.joint_inputs[name.split()[0]] = line_edit # 存入字典（键为 'j1'）
            param_layout.addRow(QLabel(name), line_edit)    # 添加到布局 
        
        param_group.setLayout(param_layout) # 将表单布局设置到分组框
        self.main_layout.addWidget(param_group, 1) #添加入主布局
    def setup_result_display(self):
        """设置结果显示区域,生成界面如下"""
        '''
        ┌───────────────────────────────┐
        │         计算结果               │
        ├───────────────────────────────┤
        │ 末端位置 (mm)                  │
        │   X: [ 0.000 ]                │
        │   Y: [ 0.000 ]                │
        │   Z: [ 0.000 ]                │
        ├───────────────────────────────┤
        │ 末端姿态 (度)                   │
        │   Roll: [ 0.000 ]             │
        │   Pitch: [ 0.000 ]            │
        │   Yaw: [ 0.000 ]              │
        ├───────────────────────────────┤
        │ 变换矩阵                       │
        │   1.000  0.000  0.000  0.000  │
        │   0.000  1.000  0.000  0.000  │
        │   0.000  0.000  1.000  0.000  │
        │   0.000  0.000  0.000  1.000  │
        └───────────────────────────────┘
        '''
        #垂直布局
        result_group = QGroupBox("计算结果")
        result_layout = QVBoxLayout()
        
        # 末端位置显示，表布局
        pos_group = QGroupBox("末端位置 (mm)")
        pos_layout = QFormLayout()
        
        self.pos_labels = {}
        for axis in ['X', 'Y', 'Z']:
            label = QLabel("0.000")
            label.setAlignment(Qt.AlignRight)#文本右对其
            self.pos_labels[axis] = label
            pos_layout.addRow(QLabel(f"{axis}:"), label)#添加入布局
        
        pos_group.setLayout(pos_layout)#添加入分组框
        result_layout.addWidget(pos_group)#添加入主布局
        
        # 末端姿态显示
        orient_group = QGroupBox("末端姿态 (度)")
        orient_layout = QFormLayout()
        
        self.orient_labels = {}
        for angle in ['Roll', 'Pitch', 'Yaw']:
            label = QLabel("0.000")
            label.setAlignment(Qt.AlignRight)
            self.orient_labels[angle] = label
            orient_layout.addRow(QLabel(f"{angle}:"), label)
        
        orient_group.setLayout(orient_layout)
        result_layout.addWidget(orient_group)
        
        # 变换矩阵显示
        matrix_group = QGroupBox("变换矩阵")
        self.matrix_label = QLabel()
        self.matrix_label.setAlignment(Qt.AlignCenter)
        self.matrix_label.setStyleSheet("font-family: monospace;")
        result_layout.addWidget(self.matrix_label)
        
        result_group.setLayout(result_layout)
        self.main_layout.addWidget(result_group, 2)
    
    def init_robot_model(self):
        """初始化机器人模型"""
        d1 = 1    
        a2 = 1
        a3 = 1
        d4 = 1
        a4 = 1
        dt = 1
        dh_params = [
        [0, 0, d1, 0],    # 关节1
        [np.pi/2, a2, 0, 0+np.pi/2],      # 关节2
        [0, a3, 0, 0],    # 关节3
        [np.pi/2,a4,d4,0], #关节4
        [-np.pi/2,0,0,0], #关节5
        [np.pi/2,0,0,0], #关节6
        [0,0,dt,0]
    ]
        self.robot = ModifiedDHRobot(dh_params)
    #参数输入
    def get_input_values(self):
        """获取所有输入值"""
        try:
            dh_values = {
                'd1': float(self.dh_inputs['d1'].text()),
                'a2': float(self.dh_inputs['a2'].text()),
                'a3': float(self.dh_inputs['a3'].text()),
                'd4': float(self.dh_inputs['d4'].text()),
                'a4': float(self.dh_inputs['a4'].text()),
                'dt': float(self.dh_inputs['dt'].text())
            }
            joint_values = {
                'j1': np.deg2rad(float(self.joint_inputs['j1'].text())),
                'j2': np.deg2rad(float(self.joint_inputs['j2'].text())),
                'j3': np.deg2rad(float(self.joint_inputs['j3'].text())),
                'j4': np.deg2rad(float(self.joint_inputs['j4'].text())),
                'j5': np.deg2rad(float(self.joint_inputs['j5'].text())),
                'j6': np.deg2rad(float(self.joint_inputs['j6'].text()))
            }
            return dh_values, joint_values
        except ValueError:
            return None, None
    #计算结果
    def calculate(self):
        """计算正运动学并更新显示"""
        #获取输入
        dh_values, joint_values = self.get_input_values()
        #检查是否为数字输入
        if dh_values is None or joint_values is None:
            self.show_error("输入无效，请输入数字")
            return
        
        # 更新DH参数
        dh_params = [
            [0, 0, dh_values['d1'], 0],                     # 关节1
            [np.pi/2, dh_values['a2'], 0, 0+np.pi/2],       # 关节2
            [0, dh_values['a3'], 0, 0],                     # 关节3
            [np.pi/2, dh_values['a4'], dh_values['d4'], 0], # 关节4
            [-np.pi/2, 0, 0, 0],                            # 关节5
            [np.pi/2, 0, 0, 0],                            # 关节6
            [0, 0, dh_values['dt'], 0]                     # 末端
        ]
        self.robot.dh_params = dh_params
        #更新角度
        joint_angles = [
            joint_values['j1'],
            joint_values['j2'],
            joint_values['j3'],
            joint_values['j4'],
            joint_values['j5'],
            joint_values['j6'],
            0  # 末端没有关节
        ]
        try:
            T = self.robot.forward_kinematics(joint_angles)
            position, orientation = self.robot.get_position_orientation(T)
            
        # 更新显示
            self.update_display(position, orientation, T)
        except Exception as e:
            self.show_error(f"计算错误: {str(e)}")

    def update_display(self, position, orientation, T):
        """更新结果显示"""
        # 位置 (mm)
        self.pos_labels['X'].setText(f"{position[0]*1000:.3f}")
        self.pos_labels['Y'].setText(f"{position[1]*1000:.3f}")
        self.pos_labels['Z'].setText(f"{position[2]*1000:.3f}")
        
        # 姿态 (度)
        self.orient_labels['Roll'].setText(f"{np.rad2deg(orientation[0]):.3f}")
        self.orient_labels['Pitch'].setText(f"{np.rad2deg(orientation[1]):.3f}")
        self.orient_labels['Yaw'].setText(f"{np.rad2deg(orientation[2]):.3f}")
        
        # 变换矩阵
        matrix_text = ""
        for row in T:
            matrix_text += " ".join([f"{x:8.3f}" for x in row]) + "\n"
        self.matrix_label.setText(matrix_text)
    
    def show_error(self, message):
        """显示错误信息"""
        for label in self.pos_labels.values():
            label.setText("ERROR")
        for label in self.orient_labels.values():
            label.setText("ERROR")
        self.matrix_label.setText(message)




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
    app = QApplication(sys.argv)
    window = RobotKinematicsUI()
    window.show()
    sys.exit(app.exec_())