"""
IK Solver Package
================

这是一个基于 C++ 实现的机器人逆运动学求解器的 Python 接口。

主要功能：
- 支持 URDF 模型导入
- 支持松弛 IK 求解
- 支持肘部位置控制

示例：
    >>> import ik_solver
    >>> solver = ik_solver.Solver("robot.urdf", "config/solver.yaml")
    >>> result = solver.solve(target_pose)
"""

import os
import sys

# 添加库路径
lib_path = os.path.join(os.path.dirname(__file__), 'lib')
if sys.platform == 'linux':
    os.environ['LD_LIBRARY_PATH'] = f"{lib_path}:{os.environ.get('LD_LIBRARY_PATH', '')}"


from typing import Tuple, List, Union, Optional
import numpy as np
from enum import Enum
import logging

# 从类型定义模块导入类型
from .ik_typing import (
    Vector2, Vector3, Vector4, Vector7,
    Vector18, Matrix3, Matrix4
)

# 从 C++ 模块导入核心功能
from ._core import Solver as _Solver
from ._core import RobotPart as _RobotPart

# 版本信息
__author__ = "Wang Wenhao"

class RobotPart(Enum):
    """机器人部件枚举类型"""
    LEFT_ARM = _RobotPart.LEFT_ARM   # 左臂
    RIGHT_ARM = _RobotPart.RIGHT_ARM # 右臂
    HEAD = _RobotPart.HEAD           # 头部

class Solver:
    """IK求解器类，提供机器人运动学求解功能。
    
    这个类封装了C++实现的IK求解器，提供了友好的Python接口。
    支持多种目标更新方式（矩阵、四元数、RPY角）和增量更新。
    """
    
    def __init__(self, urdf_path: str, config_path: str, 
                 use_relaxed_ik: bool = True, use_elbow: bool = True) -> None:
        """初始化IK求解器
        
        Args:
            urdf_path: URDF文件路径
            config_path: 优化器配置文件路径
            use_relaxed_ik: 是否使用松弛IK求解
            use_elbow: 是否使用肘部控制
        """
        self._solver = _Solver(urdf_path, config_path, use_relaxed_ik, use_elbow)
    
    def set_debug_mode(self, enable: bool) -> None:
        """设置是否启用调试输出
        
        Args:
            enable: 是否启用调试输出
        """
        self._solver.set_debug_mode(enable)
    
    def get_debug_mode(self) -> bool:
        """获取当前调试输出状态
        
        Returns:
            bool: 当前是否启用调试输出
        """
        return self._solver.get_debug_mode()
    
    def initialize_states(self, left_arm_init: Vector7, right_arm_init: Vector7, head_init: Vector2) -> None:
        """初始化机器人各部分状态
        
        Args:
            left_arm_init: 左臂初始关节角度 (7维)
            right_arm_init: 右臂初始关节角度 (7维)
            head_init: 头部初始关节角度 (2维)
        """
        self._solver.initialize_states(left_arm_init, right_arm_init, head_init)
    
    def compute_fk(self, q: Vector18, start_link: str, end_link: str) -> Matrix4:
        """计算任意两个link之间的前向运动学
        
        Args:
            q: 完整机器人关节角度向量 (18维)
            start_link: 起始link名称
            end_link: 目标link名称
            
        Returns:
            4x4变换矩阵
        """
        return self._solver.compute_fk(q, start_link, end_link)
    
    def compute_part_fk(self, q_part: Union[Vector7, Vector2], part: RobotPart, from_base: bool = False) -> Matrix4:
        """计算机器人各部分的前向运动学
        
        Args:
            q_part: 部件关节角度向量 (手臂7维/头部2维)
            part: 机器人部件
            from_base: 是否从base计算变换
            
        Returns:
            4x4变换矩阵
        """
        return self._solver.compute_part_fk(q_part, part._value_, from_base)
    
    def compute_part_fk_with_elbow(self, q_part: Vector7, part: RobotPart, from_base: bool = False) -> Tuple[Matrix4, Matrix4]:
        """计算机器人手臂的末端执行器和肘部位姿
        
        Args:
            q_part: 手臂关节角度向量 (7维)
            part: 机器人部件 (只支持LEFT_ARM和RIGHT_ARM)
            from_base: 是否从base计算变换
            
        Returns:
            包含两个4x4变换矩阵的元组: (末端执行器位姿, 肘部位姿)
            
        Raises:
            ValueError: 如果part不是LEFT_ARM或RIGHT_ARM
        """
        if part not in [RobotPart.LEFT_ARM, RobotPart.RIGHT_ARM]:
            raise ValueError("compute_part_fk_with_elbow只支持LEFT_ARM和RIGHT_ARM")
        return tuple(self._solver.compute_part_fk_with_elbow(q_part, part._value_, from_base))
    
    def update_target_mat(self, part: RobotPart, target_pos: Vector3, target_rot: Matrix3) -> None:
        """使用位置和旋转矩阵更新目标
        
        Args:
            part: 机器人部件
            target_pos: 目标位置 (3维)
            target_rot: 目标旋转矩阵 (3x3)
        """
        self._solver.update_target_mat(part._value_, target_pos, target_rot)
    
    def update_target_mat_with_elbow(self, part: RobotPart, target_pos: Vector3, target_rot: Matrix3,
                                   elbow_pos: Vector3, elbow_rot: Matrix3) -> None:
        """使用位置和旋转矩阵更新目标（包含肘部）
        
        Args:
            part: 机器人部件 (只支持LEFT_ARM和RIGHT_ARM)
            target_pos: 目标位置 (3维)
            target_rot: 目标旋转矩阵 (3x3)
            elbow_pos: 肘部目标位置 (3维)
            elbow_rot: 肘部目标旋转矩阵 (3x3)
            
        Raises:
            ValueError: 如果part不是LEFT_ARM或RIGHT_ARM
        """
        if part not in [RobotPart.LEFT_ARM, RobotPart.RIGHT_ARM]:
            raise ValueError("update_target_mat_with_elbow只支持LEFT_ARM和RIGHT_ARM")
        self._solver.update_target_mat_with_elbow(part._value_, target_pos, target_rot, 
                                                elbow_pos, elbow_rot)
    
    def update_target_quat(self, part: RobotPart, target_pos: Vector3, target_quat: Vector4) -> None:
        """使用位置和四元数更新目标
        
        Args:
            part: 机器人部件
            target_pos: 目标位置 (3维)
            target_quat: 目标四元数 (x,y,z,w)
        """
        self._solver.update_target_quat(part._value_, target_pos, target_quat)
    
    def update_target_quat_with_elbow(self, part: RobotPart, target_pos: Vector3, target_quat: Vector4,
                                    elbow_pos: Vector3, elbow_quat: Vector4) -> None:
        """使用位置和四元数更新目标（包含肘部）
        
        Args:
            part: 机器人部件 (只支持LEFT_ARM和RIGHT_ARM)
            target_pos: 目标位置 (3维)
            target_quat: 目标四元数 (x,y,z,w)
            elbow_pos: 肘部目标位置 (3维)
            elbow_quat: 肘部目标四元数 (x,y,z,w)
            
        Raises:
            ValueError: 如果part不是LEFT_ARM或RIGHT_ARM
        """
        if part not in [RobotPart.LEFT_ARM, RobotPart.RIGHT_ARM]:
            raise ValueError("update_target_quat_with_elbow只支持LEFT_ARM和RIGHT_ARM")
        self._solver.update_target_quat_with_elbow(part._value_, target_pos, target_quat,
                                                 elbow_pos, elbow_quat)
    
    # def update_target_rpy(self, part: RobotPart, target_pos: Vector3, target_rpy: Vector3) -> None:
    #     """使用位置和RPY角更新目标
        
    #     Args:
    #         part: 机器人部件
    #         target_pos: 目标位置 (3维)
    #         target_rpy: 目标RPY角 (3维)
    #     """
    #     self._solver.update_target_rpy(part._value_, target_pos, target_rpy)
    
    # def update_target_rpy_with_elbow(self, part: RobotPart, target_pos: Vector3, target_rpy: Vector3,
    #                                elbow_pos: Vector3, elbow_rpy: Vector3) -> None:
    #     """使用位置和RPY角更新目标（包含肘部）
        
    #     Args:
    #         part: 机器人部件 (只支持LEFT_ARM和RIGHT_ARM)
    #         target_pos: 目标位置 (3维)
    #         target_rpy: 目标RPY角 (3维)
    #         elbow_pos: 肘部目标位置 (3维)
    #         elbow_rpy: 肘部目标RPY角 (3维)
            
    #     Raises:
    #         ValueError: 如果part不是LEFT_ARM或RIGHT_ARM
    #     """
    #     if part not in [RobotPart.LEFT_ARM, RobotPart.RIGHT_ARM]:
    #         raise ValueError("update_target_rpy_with_elbow只支持LEFT_ARM和RIGHT_ARM")
    #     self._solver.update_target_rpy_with_elbow(part._value_, target_pos, target_rpy,
    #                                             elbow_pos, elbow_rpy)
    
    def update_target_delta_mat(self, part: RobotPart, delta_pos: Vector3, delta_rot: Matrix3) -> None:
        """使用增量位置和旋转矩阵更新目标
        
        Args:
            part: 机器人部件
            delta_pos: 增量位置 (3维)
            delta_rot: 增量旋转矩阵 (3x3)
        """
        self._solver.update_target_delta_mat(part._value_, delta_pos, delta_rot)
    
    def update_target_delta_mat_with_elbow(self, part: RobotPart, delta_pos: Vector3, delta_rot: Matrix3,
                                         delta_elbow_pos: Vector3, delta_elbow_rot: Matrix3) -> None:
        """使用增量位置和旋转矩阵更新目标（包含肘部）
        
        Args:
            part: 机器人部件 (只支持LEFT_ARM和RIGHT_ARM)
            delta_pos: 增量位置 (3维)
            delta_rot: 增量旋转矩阵 (3x3)
            delta_elbow_pos: 肘部增量位置 (3维)
            delta_elbow_rot: 肘部增量旋转矩阵 (3x3)
            
        Raises:
            ValueError: 如果part不是LEFT_ARM或RIGHT_ARM
        """
        if part not in [RobotPart.LEFT_ARM, RobotPart.RIGHT_ARM]:
            raise ValueError("update_target_delta_mat_with_elbow只支持LEFT_ARM和RIGHT_ARM")
        self._solver.update_target_delta_mat_with_elbow(part._value_, delta_pos, delta_rot,
                                                      delta_elbow_pos, delta_elbow_rot)
    
    def update_target_delta_quat(self, part: RobotPart, delta_pos: Vector3, delta_quat: Vector4) -> None:
        """使用增量位置和四元数更新目标
        
        Args:
            part: 机器人部件
            delta_pos: 增量位置 (3维)
            delta_quat: 增量四元数 (x,y,z,w)
        """
        self._solver.update_target_delta_quat(part._value_, delta_pos, delta_quat)
    
    def update_target_delta_quat_with_elbow(self, part: RobotPart, delta_pos: Vector3, delta_quat: Vector4,
                                          delta_elbow_pos: Vector3, delta_elbow_quat: Vector4) -> None:
        """使用增量位置和四元数更新目标（包含肘部）
        
        Args:
            part: 机器人部件 (只支持LEFT_ARM和RIGHT_ARM)
            delta_pos: 增量位置 (3维)
            delta_quat: 增量四元数 (x,y,z,w)
            delta_elbow_pos: 肘部增量位置 (3维)
            delta_elbow_quat: 肘部增量四元数 (x,y,z,w)
            
        Raises:
            ValueError: 如果part不是LEFT_ARM或RIGHT_ARM
        """
        if part not in [RobotPart.LEFT_ARM, RobotPart.RIGHT_ARM]:
            raise ValueError("update_target_delta_quat_with_elbow只支持LEFT_ARM和RIGHT_ARM")
        self._solver.update_target_delta_quat_with_elbow(part._value_, delta_pos, delta_quat,
                                                       delta_elbow_pos, delta_elbow_quat)
    
    # def update_target_delta_rpy(self, part: RobotPart, delta_pos: Vector3, delta_rpy: Vector3) -> None:
    #     """使用增量位置和RPY角更新目标
        
    #     Args:
    #         part: 机器人部件
    #         delta_pos: 增量位置 (3维)
    #         delta_rpy: 增量RPY角 (3维)
    #     """
    #     self._solver.update_target_delta_rpy(part._value_, delta_pos, delta_rpy)
    
    # def update_target_delta_rpy_with_elbow(self, part: RobotPart, delta_pos: Vector3, delta_rpy: Vector3,
    #                                      delta_elbow_pos: Vector3, delta_elbow_rpy: Vector3) -> None:
    #     """使用增量位置和RPY角更新目标（包含肘部）
        
    #     Args:
    #         part: 机器人部件 (只支持LEFT_ARM和RIGHT_ARM)
    #         delta_pos: 增量位置 (3维)
    #         delta_rpy: 增量RPY角 (3维)
    #         delta_elbow_pos: 肘部增量位置 (3维)
    #         delta_elbow_rpy: 肘部增量RPY角 (3维)
            
    #     Raises:
    #         ValueError: 如果part不是LEFT_ARM或RIGHT_ARM
    #     """
    #     if part not in [RobotPart.LEFT_ARM, RobotPart.RIGHT_ARM]:
    #         raise ValueError("update_target_delta_rpy_with_elbow只支持LEFT_ARM和RIGHT_ARM")
    #     self._solver.update_target_delta_rpy_with_elbow(part._value_, delta_pos, delta_rpy,
    #                                                   delta_elbow_pos, delta_elbow_rpy)
    
    def solve_left_arm(self) -> Vector7:
        """求解左臂IK
        
        Returns:
            左臂关节角度解 (7维)
        """
        return self._solver.solve_left_arm()
    
    def solve_right_arm(self) -> Vector7:
        """求解右臂IK
        
        Returns:
            右臂关节角度解 (7维)
        """
        return self._solver.solve_right_arm()
    
    def solve_head(self) -> Vector2:
        """求解头部IK
        
        Returns:
            头部关节角度解 (2维)
        """
        return self._solver.solve_head()
    
    def get_current_state(self, part: RobotPart) -> Union[Vector7, Vector2]:
        """获取指定部位的当前状态
        
        Args:
            part: 机器人部件
            
        Returns:
            当前关节角度 (手臂7维/头部2维)
        """
        return self._solver.get_current_state(part._value_)
    
    def get_current_target(self, part: RobotPart) -> Tuple[Vector3, Matrix3]:
        """获取指定部位的当前目标
        
        Args:
            part: 机器人部件
            
        Returns:
            (目标位置, 目标旋转矩阵) 的元组
        """
        return self._solver.get_current_target(part._value_)

# 明确指定可以从包中导入的符号
__all__ = [
    'Solver',
    'RobotPart',
    'Vector2',
    'Vector3',
    'Vector4',
    'Vector7',
    'Vector18',
    'Matrix3',
    'Matrix4',
    '__author__'
]

# 配置日志
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())  # 避免"无处理程序"警告

def _check_environment() -> None:
    """检查运行环境是否满足要求"""
    try:
        import numpy
        logger.debug(f"Found numpy version {numpy.__version__}")
    except ImportError:
        logger.warning("NumPy is required for optimal performance")

_check_environment()
