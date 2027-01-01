import sys
import time
import numpy as np
import mujoco
import mujoco.viewer

START = np.array([-3.0, -3.0])   # 공 시작 위치
GOAL = np.array([3.0, 3.0])      # 목표 위치


def build_xml(num_obstacles=6, seed=0):
    """seed가 같으면 같은 장애물 배치가 나오는 환경 XML을 만든다."""
    rng = np.random.default_rng(seed)
    walls = []
    tries = 0
    while len(walls) < num_obstacles and tries < 1000:
        tries += 1
        pos = rng.uniform(-4.0, 4.0, size=2)
        # 시작점, 목표점 근처에는 장애물을 두지 않음
        if np.linalg.norm(pos - START) < 1.5 or np.linalg.norm(pos - GOAL) < 1.5:
            continue
        half_len = rng.uniform(0.3, 1.0)   # 벽 길이의 절반
        half_thick = 0.1                   # 벽 두께의 절반
        angle = rng.uniform(0, 180)        # 벽 방향(도)
        walls.append(
            f'<geom name="wall{len(walls)}" type="box" '
            f'pos="{pos[0]:.3f} {pos[1]:.3f} 0.25" '
            f'size="{half_len:.3f} {half_thick} 0.25" '
            f'euler="0 0 {angle:.1f}" rgba="0.8 0.3 0.3 1"/>'
        )
    wall_xml = "\n    ".join(walls)

    return f"""
<mujoco model="point_env">
  <option timestep="0.005"/>
  <worldbody>
    <light pos="0 0 4" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.8 0.8 0.8 1"/>
    {wall_xml}
    <geom name="goal" type="cylinder" pos="{GOAL[0]} {GOAL[1]} 0.01" size="0.2 0.01"
          rgba="0.2 0.8 0.2 1" contype="0" conaffinity="0"/>
    <body name="ball" pos="{START[0]} {START[1]} 0.15">
      <joint name="slide_x" type="slide" axis="1 0 0" damping="2"/>
      <joint name="slide_y" type="slide" axis="0 1 0" damping="2"/>
      <geom name="ball_geom" type="sphere" size="0.15" mass="1" rgba="0.2 0.4 0.9 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="push_x" joint="slide_x" gear="10" ctrlrange="-1 1"/>
    <motor name="push_y" joint="slide_y" gear="10" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else int(time.time()) % 100000
    print("seed:", seed)

    model = mujoco.MjModel.from_xml_string(build_xml(num_obstacles=6, seed=seed))
    data = mujoco.MjData(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            t0 = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()
            wait = model.opt.timestep - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)