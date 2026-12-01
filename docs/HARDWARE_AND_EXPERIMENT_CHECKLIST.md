# 真实相机、机械臂与测试物体准备清单（Hardware & Experiment Readiness Checklist）

> **设计原则**：当前全部 M1–M3 算法代码、自定义多物体 6D 引擎、手眼标定契约、闭环伺服/NBV 控制器及 HUD 视频录制引擎均已跑通并完成仿真/BOP 实测。当你准备好以下硬件与实物后，**无需修改任何算法代码**，按本文步骤接入即可直接采集真机闭环数据与录制 IROS 2027 实机视频。

---

## 一、建议采购 / 准备的硬件清单（通用桌面级，不绑定特定品牌）

| 类别 | 推荐规格 / 选型参考 | 关键要求 | 本仓库对应接入模块 |
|---|---|---|---|
| **1. 桌面级 6-DoF 机械臂** | UR5e / UR3e、Franka Research 3、xArm 6/7、JAKA Zu5、Aubo i5 或实验室现有任意 6-DoF 臂 | • 工作半径 $\ge 60\text{ cm}$，重复定位精度 $\le 0.1\text{ mm}$<br>• 支持至少 20–50 Hz 位姿/伺服控制（RTDE / MoveIt Servo / SDK / REST 桥接） | `src/robot/interfaces.py::HTTPJSONRobotArmAdapter`（实现 5 个标准 REST 端点即可接入任意品牌） |
| **2. 末端执行器（夹爪）** | 平行二指自适应电动夹爪（如 Robotiq 2F-85、大寰 AG-95、因时/知行二指爪） | • 最大张开行程 $\ge 85\text{ mm}$（覆盖本仓库全部 5 件复杂测试件）<br>• 可选配夹爪闭合宽度/力反馈（用于抓空重抓校验） | `RobotArmInterface.set_gripper(width_m, force_n)` |
| **3. RGB-D 深度相机** | **首选 Intel RealSense D435i 或 D405/D455**（或 Orbbec Femto Bolt / Azure Kinect / 工业 RGB 相机） | • 同步输出 $\ge 30\text{ Hz}$ 对齐 RGB + Depth（`640×480` 或 `1280×720`）<br>• 建议同时具备**固定全局视角（Eye-to-Hand）**用于方向 A 动态推挤测试，以及**腕部支架（Eye-in-Hand）**用于方向 D 主动多视角 NBV | `src/robot/interfaces.py::RealSenseRGBDCamera`（装好 `pyrealsense2` 即开箱即用）；纯 RGB 可用 `OpenCVUSBCamera` |
| **4. 工业照明套件（方向 C 专用）** | 1 盏可调亮度桌面漫反射顶灯 + 1 支可手持移动强光 LED 聚光手电/工业条形灯 | • 用于复现“移动强光斑扫射不锈钢管接头与梯形水管”的抗高光实机对照视频 | `src/next/specular_render.py` + `src/robot/hud_video.py` |
| **5. 标定板与安装支架** | A4 铝基/硬质 ChArUco 标定板（如 `7×5`, 方格 `30 mm`, ArUco `22 mm`）+ 相机 3D 打印腕部法兰转接件 | • 用于 OpenCV `cv2.calibrateHandEye` 标定，确保重投影误差 $< 1.0\text{ mm}$ | `src/robot/transforms.py::HandEyeCalibration` |
| **6. 推理主机** | 现有 RTX 3090 工作站（或同级 $\ge 12\text{ GB}$ VRAM GPU，有线/USB 3.2 直连相机与机械臂网口） | • 复用当前 `free6d` conda 环境；如接 RealSense 仅需 `pip install pyrealsense2` | 全栈即插即用 |

---

## 二、复杂“刁钻”测试物体清单（可直接 3D 打印 + 五金采购）

本仓库已通过 `python -m src.scripts.generate_complex_objects` 生成 5 件**水密、严格毫米比例、可直接切片 3D 打印**的 `.stl` 模型及配套 `.ply` CAD（位于 `assets/complex_objects/`）：

| 编号 | 文件路径 | 物理尺寸 & 特性 | 准备方式 | 重点验证方向 |
|---|---|---|---|---|
| **obj 1** | [trapezoidal_pipe.stl](file:///home/work/jianyu/free6d/assets/complex_objects/trapezoidal_pipe.stl) | 117×62×44 mm，梯形截面+32°斜切端面+偏置侧凸台 | **直接 3D 打印（蓝/灰色 PLA 或 PETG）**，也可辅以五金市场异形 PVC 梯形弯管/三通（需 3D 扫描或卡尺建 CAD） | 方向 A 动态推挤跟抓、方向 B 准对称破缺、方向 D 堆叠 NBV |
| **obj 2** | [flange_3dprint.stl](file:///home/work/jianyu/free6d/assets/complex_objects/flange_3dprint.stl) | Ø84×42 mm，纯单色无纹理 6 孔对称法兰盘（$C_6$ 对称） | **直接 3D 打印（哑光白/浅灰 PLA）**；建议同时打印配套圆柱插销底座以演示毫米级对孔插装 | 方向 B 对称等价类防翻转 + Z 轴深度锁死精密插装 |
| **obj 3** | [l_bracket_3dprint.stl](file:///home/work/jianyu/free6d/assets/complex_objects/l_bracket_3dprint.stl) + [l_bracket_3dprint_tolerant.stl](file:///home/work/jianyu/free6d/assets/complex_objects/l_bracket_3dprint_tolerant.stl) | 95×65×55 mm 薄壁加强筋 L 形支架（含 `+2.5 mm` 翘曲公差对比件） | **直接 3D 打印两件**（正常件 + 翘曲公差件，单色 PLA/ABS） | 方向 D 非标公差件免精准 CAD 适配与 NBV 融合 |
| **obj 4** | [specular_coupling.stl](file:///home/work/jianyu/free6d/assets/complex_objects/specular_coupling.stl) | Ø70×34 mm 薄壁阶梯金属管接头 | **五金采购亮面 304 不锈钢管接头/法兰/扳手/剪刀**（或将本 STL 做电镀/金属漆喷涂） | 方向 C 高反光金属移动光斑抗扰抓取 |
| **obj 5** | [small_precision_block.stl](file:///home/work/jianyu/free6d/assets/complex_objects/small_precision_block.stl) | 16×12×13.5 mm（直径 `24.1 mm < 29 mm`） | **树脂/高精 FDM 3D 打印**或机加工小铝块 | 验证修复原版 `--unit auto` 对 `<29 mm` 小零件 1000× 缩放失效 |

> **额外建议**：若实验室已有现成 YCB 实物（如木块、金属剪刀、番茄罐头、碗等），可直接复用 `datasets/bop23_challenge/datasets/ycbv/models/` 现成 CAD 与真实物体对照测试！

---

## 三、硬件到位后的 4 步极速接入流程（预计 1–2 天跑通真机）

### 第 1 步：手眼标定并保存 `hand_eye.json`
采集 15–20 组机械臂末端位姿 $T_{\text{base,ee}}$ 与相机观测 ChArUco 位姿 $T_{\text{cam,board}}$，调用 OpenCV `cv2.calibrateHandEye` 求解 $T_{\text{base,cam}}$（Eye-to-Hand）或 $T_{\text{ee,cam}}$（Eye-in-Hand），并通过 `HandEyeCalibration.save("outputs/hand_eye.json")` 落盘（验证重投影误差 $< 1.0\text{ mm}$）。

### 第 2 步：启动机械臂轻量 REST 桥接（仅 5 个端点）
在你的机械臂控制机上暴露以下 5 个 JSON 接口（任意 SDK/ROS2 节点约 60 行 Python 即可完成）：
- `GET /ee_pose` → `{"T_base_ee": [[4x4 meters]]}`
- `POST /move_pose` → 输入 `{"T_base_ee": [[4x4]], "speed": 0.25}` → 返回 `{"ok": true}`
- `POST /servo_step` → 输入 `{"T_base_ee": [[4x4]], "max_step_m": 0.02, "max_step_deg": 6.0}` → 返回 `{"T_base_ee": [[4x4]]}`
- `POST /gripper` → 输入 `{"width_m": 0.04, "force_n": 20.0}` → 返回 `{"ok": true}`
- `GET /gripper` → `{"width_m": 0.04}`

### 第 3 步：一键运行真机闭环抓取与自动录制 HUD 视频
```bash
# 示例 1：Direction A+B 动态扰动闭环抓取 + 自动录制 1080p/480p HUD 实机视频
python -m src.scripts.run_real_robot_grasp \
  --camera realsense \
  --arm_url http://127.0.0.1:8080 \
  --hand_eye outputs/hand_eye.json \
  --manifest assets/complex_objects/manifest.json \
  --obj_id 1 \
  --mode closed_loop \
  --save_video outputs/real_robot_dirAB_pipe.mp4

# 示例 2：Direction D Eye-in-Hand 主动多视角 NBV 闭环抓取
python -m src.scripts.run_real_robot_grasp \
  --camera realsense \
  --arm_url http://127.0.0.1:8080 \
  --hand_eye outputs/hand_eye_eih.json \
  --manifest assets/complex_objects/manifest.json \
  --obj_id 3 \
  --mode active_nbv \
  --save_video outputs/real_robot_dirD_nbv.mp4
```

### 第 4 步：真机定量实验记录表（直接回填 IROS 2027 论文 Table V）
待硬件就绪后，按以下协议各做 **20 次重复抓取**，直接填入 `paper/iros2027_streamsym6d.tex` 中的 `[PENDING_REAL_ROBOT_HW]` 槽位：
1. **静态单物抓取**（5 种复杂件各 10 次 = 50 次）：对比 `Baseline Free6D (Open-Loop)` vs `StreamSym-6D (RGB)` vs `StreamSym-6D (RGB-D)`。
2. **动态人手推挤扰动跟抓**（梯形水管 + 3D 打印支架，逼近距目标 10 cm 时水平推动 4–6 cm，20 次）：对比 `Open-Loop` vs `StreamSym-6D Closed-Loop`。
3. **对称无纹理法兰精密对孔插装**（20 次）：记录 Z 轴碰撞/抓空率、平均腕部关节转角节省与最终插装成功率。
4. **移动强光 LED 扫射金属接头 + 遮挡堆叠 NBV 抓取**（各 20 次）：录制一镜到底第三视角 + 左下角实时 HUD 对比视频（2–3 分钟，H.264 MP4，体积 $< 30\text{ MB}$ 以符合 IROS Papercept 上传限制）。
