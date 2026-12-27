import time
import numpy as np
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("unitree_go2/scene.xml")
data = mujoco.MjData(model)

# 서 있는 자세 (엉덩이, 허벅지, 종아리 각도 / 라디안)
stand = np.array([0.0, 0.9, -1.8] * 4)

# 초기 자세 설정
data.qpos[2] = 0.30
data.qpos[7:19] = stand
mujoco.mj_forward(model, data)

KP = 100.0   # 목표 각도로 당기는 힘
KD = 1.0    # 흔들림을 줄이는 감쇠

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        t0 = time.time()

        q = data.qpos[7:19]      # 현재 관절 각도
        dq = data.qvel[6:18]     # 현재 관절 속도
        data.ctrl[:] = KP * (stand - q) - KD * dq

        mujoco.mj_step(model, data)
        viewer.sync()
        wait = model.opt.timestep - (time.time() - t0)
        if wait > 0:
            time.sleep(wait)