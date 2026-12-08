#!/usr/bin/env python3
"""Движение динамических препятствий в Gazebo по траекториям из JSON сцены.

Позиция каждого препятствия — та же функция времени симуляции, что в обучающем
симуляторе (uav_nav.scene.DynamicObstacle.position), поэтому rl_navigator_node
знает точное положение препятствий для расчёта столкновений и зазора.

Работает через gz-transport (без ROS): сервис /world/<мир>/set_pose_vector
(системa UserCommands из server.config PX4 — та же, через которую PX4 спавнит дрон).

  python3 ros2/dynamic_obstacles_node.py --scene worlds/SC7a_clutter_field_low.json

Если модуль gz.transport не найден:
  sudo apt install python3-gz-transport13 python3-gz-msgs10
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from uav_nav.scene import Scene  # noqa: E402


def import_gz():
    for tr, ms in (("gz.transport13", "gz.msgs10"), ("gz.transport14", "gz.msgs11"),
                   ("gz.transport", "gz.msgs")):
        try:
            transport = __import__(tr, fromlist=["Node"])
            clock = __import__(ms + ".clock_pb2", fromlist=["Clock"])
            pose_v = __import__(ms + ".pose_v_pb2", fromlist=["Pose_V"])
            pose = __import__(ms + ".pose_pb2", fromlist=["Pose"])
            boolean = __import__(ms + ".boolean_pb2", fromlist=["Boolean"])
            return transport.Node, clock.Clock, pose_v.Pose_V, pose.Pose, boolean.Boolean
        except ImportError:
            continue
    sys.exit("Не найден python-модуль gz.transport. Установите:\n"
             "  sudo apt install python3-gz-transport13 python3-gz-msgs10")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--world", default=None, help="имя мира (по умолчанию из JSON)")
    ap.add_argument("--rate", type=float, default=30.0, help="частота обновления, Гц (реального времени)")
    args = ap.parse_args()

    scene = Scene.load(args.scene)
    world = args.world or scene.name
    if not scene.dynamic:
        sys.exit("В сцене нет динамических препятствий")
    GzNode, Clock, Pose_V, Pose, Boolean = import_gz()
    node = GzNode()
    sim_t = {"t": None}

    def on_clock(msg):
        sim_t["t"] = msg.sim.sec + msg.sim.nsec * 1e-9

    for topic in (f"/world/{world}/clock", "/clock"):
        node.subscribe(Clock, topic, on_clock)
    srv_vec = f"/world/{world}/set_pose_vector"
    srv_one = f"/world/{world}/set_pose"
    print(f"Мир: {world}, препятствий: {len(scene.dynamic)}. Жду часов симуляции…", flush=True)
    while sim_t["t"] is None:
        time.sleep(0.1)
    print("Часы есть — двигаю препятствия (Ctrl+C — стоп)", flush=True)

    use_vector = True
    period = 1.0 / args.rate
    n_fail = 0
    last_print = 0.0
    while True:
        t0 = time.time()
        t = sim_t["t"]
        req = Pose_V()
        for d in scene.dynamic:
            p = d.position(t)
            ps = req.pose.add()
            ps.name = d.name
            ps.position.x, ps.position.y, ps.position.z = float(p[0]), float(p[1]), float(p[2])
            ps.orientation.w = 1.0
        ok = False
        if use_vector:
            ok, rep = node.request(srv_vec, req, Pose_V, Boolean, 200)
            ok = ok and rep.data
            if not ok:
                n_fail += 1
                if n_fail > 5:
                    print("set_pose_vector не отвечает — перехожу на set_pose по одному", flush=True)
                    use_vector = False
        if not use_vector:
            ok = True
            for ps in req.pose:
                r, rep = node.request(srv_one, ps, Pose, Boolean, 200)
                ok &= bool(r and rep.data)
        if time.time() - last_print > 10.0:
            print(f"t_sim = {t:8.1f} с, обновление {'OK' if ok else 'ОШИБКА'}", flush=True)
            last_print = time.time()
        time.sleep(max(0.0, period - (time.time() - t0)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
