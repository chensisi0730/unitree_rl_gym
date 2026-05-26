这个目录存放的是 Unitree G1 人形机器人的 3D 网格模型文件（Mesh Files） ，用于物理仿真和可视化。

## 具体作用
### 1. 视觉渲染
- 这些 .STL 文件包含了 G1 机器人各个连杆（link）的几何形状
- 在 Isaac Gym / MuJoCo 仿真中用于 可视化 机器人外观
- 每个 STL 文件对应 URDF 中定义的一个 link 的视觉/碰撞几何体
### 2. 碰撞检测
- 物理引擎使用这些网格进行 碰撞检测
- 决定了机器人各部位之间、以及机器人与环境之间的接触和交互
### 3. URDF 引用
- 在 G1 的 URDF 文件（ g1.urdf 或 g1_23dof.urdf ）中，通过 <mesh filename="..."> 标签引用这些文件
- 例如：
  ```
  <visual>
    <geometry>
      <mesh filename="meshes/
      pelvis.STL"/>
    </geometry>
  </visual>
  ```
## 文件组织
从列表可以看到，G1 的网格按身体部位组织：

部位 文件示例 躯干 pelvis.STL , torso_link.STL , waist_yaw_link.STL 头部 head_link.STL 左臂 left_shoulder_*.STL , left_elbow_link.STL , left_wrist_*.STL 右臂 right_shoulder_*.STL , right_elbow_link.STL , right_wrist_*.STL 左手 left_hand_palm_link.STL , left_hand_index_*.STL , left_hand_thumb_*.STL 右手 right_hand_palm_link.STL , right_hand_index_*.STL , right_hand_thumb_*.STL 左腿 left_hip_*.STL , left_knee_link.STL , left_ankle_*.STL 右腿 right_hip_*.STL , right_knee_link.STL , right_ankle_*.STL

## 版本差异
注意到有些文件带有 _rev_1_0 后缀，这表明 G1 机器人有 不同硬件版本 ：

- 标准版本（23自由度）
- 修订版 1.0（可能关节配置不同）
## 与你项目的关联
既然你正在做 OPENARM 主从机械臂 + G1 人形机器人 的装配任务，这些网格文件：

1. 是仿真训练的基础——没有它们就无法可视化 G1
2. 如果你后续需要把 OPENARM 装到 G1 上，可能需要修改 URDF，添加新的 mesh 或调整相对位置
3. 在 Isaac Lab 或 MuJoCo 中导入 G1 时，这些 mesh 路径必须正确配置