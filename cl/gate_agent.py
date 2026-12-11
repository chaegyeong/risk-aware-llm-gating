"""closed-loop 에이전트 (carla37, py3.7). 센서·전처리 전 단계·제어는 LMDriveAgent 와 같고,
모델 추론만 model_server.py (lmdrive env) 에 소켓으로 맡긴다. torch 불필요.

환경변수
  VG_PORT   : 모델 서버 포트 (필수)
  VG_LOG    : 스텝 로그 폴더 (steps_*.jsonl)
  VG_WP_FLIP: 1 이면 모델 웨이포인트 y 부호를 뒤집어 LMDrive 관례(전방 = −y)로 맞춤 (check 결과에 따라)
  VG_WP_DT  : 웨이포인트 간격 (s). desired_speed = |wp1 − wp0| / VG_WP_DT  (LMDrive 0.5)
"""
import json
import random
import math
import os
import time
from multiprocessing.connection import Client

import numpy as np
import carla

from leaderboard.autoagents import autonomous_agent
from team_code.planner import RoutePlanner, InstructionPlanner
from team_code.pid_controller import PIDController
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider


def get_entry_point():
    return "GateAgent"


class Cfg:  # LMDrive lmdriver_config.py 의 제어기 값
    turn_KP, turn_KI, turn_KD, turn_n = 1.25, 0.75, 0.3, 40
    speed_KP, speed_KI, speed_KD, speed_n = 5.0, 0.5, 1.0, 40
    max_throttle, brake_speed, brake_ratio, clip_delta = 0.75, 0.1, 1.1, 0.35


def pack(a):
    a = np.ascontiguousarray(a)
    return (a.tobytes(), a.shape, str(a.dtype))


class GateAgent(autonomous_agent.AutonomousAgent):
    def setup(self, path_to_conf_file):
        self.track = autonomous_agent.Track.SENSORS
        self.step = -1
        self._stuck_n, self._rev_left, self._rev_steer, self._unstuck_cnt, self._post_left = 0, 0, 0.0, 0, 0   # VG_UNSTUCK: 갇힘 탈출
        self.initialized = False
        self.cfg = Cfg()
        self.turn_controller = PIDController(K_P=Cfg.turn_KP, K_I=Cfg.turn_KI, K_D=Cfg.turn_KD, n=Cfg.turn_n)
        self.speed_controller = PIDController(K_P=Cfg.speed_KP, K_I=Cfg.speed_KI, K_D=Cfg.speed_KD, n=Cfg.speed_n)
        self.prev_lidar, self.prev_control = None, None
        self.curr_instruction = "Drive safely."
        self.mis_left, self.mis_active = 0, False
        self.wp_flip = os.environ.get("VG_WP_FLIP", "0") == "1"
        self.wp_dt = float(os.environ.get("VG_WP_DT", "0.5"))
        self.conn = Client(("localhost", int(os.environ["VG_PORT"])), authkey=b"vlmgate")
        self.conn.send({"cmd": "reset"}); self.conn.recv()
        logdir = os.environ.get("VG_LOG", ".")
        os.makedirs(logdir, exist_ok=True)
        self.log = open(os.path.join(logdir, "steps_%d.jsonl" % int(time.time() * 1000)), "w")
        self.save_every = int(os.environ.get("VG_SAVE_RGB", "0"))
        self.frame_dir = self.log.name.replace("steps_", "frames_").replace(".jsonl", "")
        if self.save_every: os.makedirs(self.frame_dir, exist_ok=True)

    def _init(self):
        self._route_planner = RoutePlanner(5, 50.0)
        self._route_planner.set_route(self._global_plan, True)
        name = getattr(self, "scenario_cofing_name", None) or "route_0"
        self._instruction_planner = InstructionPlanner(name, True)
        self._town = getattr(self, "town_id", None) or CarlaDataProvider.get_map().name.split("/")[-1]
        self.initialized = True

    def sensors(self):
        cam = lambda i, x, yaw, w, h: {"type": "sensor.camera.rgb", "x": x, "y": 0.0, "z": 2.3, "roll": 0.0,
                                        "pitch": 0.0, "yaw": yaw, "width": w, "height": h, "fov": 100, "id": i}
        return [cam("rgb_front", 1.3, 0.0, 1200, 900), cam("rgb_left", 1.3, -60.0, 400, 300),
                cam("rgb_right", 1.3, 60.0, 400, 300), cam("rgb_rear", -1.3, 180.0, 400, 300),
                {"type": "sensor.lidar.ray_cast", "x": 1.3, "y": 0.0, "z": 2.5, "roll": 0.0, "pitch": 0.0,
                 "yaw": -90.0, "id": "lidar"},
                {"type": "sensor.other.imu", "x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
                 "sensor_tick": 0.05, "id": "imu"},
                {"type": "sensor.other.gnss", "x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
                 "sensor_tick": 0.01, "id": "gps"},
                {"type": "sensor.speedometer", "reading_frequency": 20, "id": "speed"}]

    def tick(self, input_data):
        rgb = {k: input_data[k][1][:, :, 2::-1] for k in ("rgb_front", "rgb_left", "rgb_right", "rgb_rear")}  # BGRA→RGB
        gps = input_data["gps"][1][:2]
        speed = input_data["speed"][1]["speed"]
        compass = input_data["imu"][1][-1]
        if math.isnan(compass):
            compass = 0.0
        pos = (gps - self._route_planner.mean) * self._route_planner.scale
        lidar = input_data["lidar"][1][..., :4]
        full = lidar if self.prev_lidar is None else np.concatenate([lidar, self.prev_lidar])
        self.prev_lidar = lidar
        next_wp, next_cmd = self._route_planner.run_step(pos)
        theta = compass + np.pi / 2
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        tp = R.T.dot(np.array([next_wp[0] - pos[0], next_wp[1] - pos[1]]))
        return dict(rgb=rgb, lidar=full, gps=pos, speed=speed, compass=compass, next_waypoint=next_wp,
                    next_command=next_cmd.value, measurements=[pos[0], pos[1], compass, speed], target_point=tp)

    def hazard(self):
        """특권 정보로 최소 TTC (보행자·차량, 30 m 이내 접근 중인 것만). derive_events 의 TTC 정의와 같음."""
        ego = CarlaDataProvider.get_hero_actor()
        el, ev = ego.get_location(), ego.get_velocity()
        best, best_w, best_f = 1e9, 1e9, 1e9
        fwd = ego.get_transform().get_forward_vector()
        for a in CarlaDataProvider.get_world().get_actors():
            tid = a.type_id
            if a.id == ego.id or not (tid.startswith("walker.") or tid.startswith("vehicle.")):
                continue
            l, v = a.get_location(), a.get_velocity()
            px, py = l.x - el.x, l.y - el.y
            d = math.hypot(px, py)
            if d > 30.0 or d < 0.1:
                continue
            closing = -((px * (v.x - ev.x)) + (py * (v.y - ev.y))) / d
            if closing > 0.1:
                t = d / closing
                best = min(best, t)
                if tid.startswith("walker."):
                    best_w = min(best_w, t)
                lon = px * fwd.x + py * fwd.y; lat = abs(-px * fwd.y + py * fwd.x)
                if lon > 0 and lat <= 3.5:
                    best_f = min(best_f, t)
        self._ttc_f = best_f
        return best, best_w

    def _wait_reason(self):
        """v4: 정지가 정당한 이유가 있으면 그 이유(str), 없으면 None. 특권 정보 사용."""
        try:
            ego = CarlaDataProvider.get_hero_actor()
            if ego.is_at_traffic_light() and ego.get_traffic_light_state() in (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow):
                return "light"
            tf = ego.get_transform(); el = tf.location; fwd = tf.get_forward_vector()
            for a in CarlaDataProvider.get_world().get_actors():
                tid = a.type_id
                if a.id == ego.id or not (tid.startswith("vehicle.") or tid.startswith("walker.")): continue
                l = a.get_location(); px, py = l.x - el.x, l.y - el.y
                lon = px * fwd.x + py * fwd.y; lat = abs(-px * fwd.y + py * fwd.x)
                if tid.startswith("vehicle.") and 0 < lon <= 12.0 and lat <= 2.5: return "front_vehicle"
                if tid.startswith("walker.") and 0 < lon <= 10.0 and lat <= 3.0: return "front_walker"
        except Exception: pass
        return None

    def hazard2(self):
        """로깅용: 보행자·이륜차 최근접 거리와 이륜차 TTC (동작에 사용 안 함)."""
        ego = CarlaDataProvider.get_hero_actor(); el, ev = ego.get_location(), ego.get_velocity()
        d_w, d_b, ttc_b = 1e9, 1e9, 1e9
        if not hasattr(self, "_seen"): self._seen = {}
        age_w = age_b = -1
        for a in CarlaDataProvider.get_world().get_actors():
            tid = a.type_id
            if a.id == ego.id: continue
            two = tid.startswith("vehicle.") and str(a.attributes.get("number_of_wheels", "4")) == "2"
            if not (tid.startswith("walker.") or two): continue
            l, v = a.get_location(), a.get_velocity(); px, py = l.x - el.x, l.y - el.y; d = math.hypot(px, py)
            self._seen.setdefault(a.id, self.step); age = (self.step - self._seen[a.id]) / 20.0
            if tid.startswith("walker."):
                if d < d_w: d_w, age_w = d, age
                continue
            if d < d_b: d_b, age_b = d, age
            if 0.1 < d <= 30.0:
                closing = -((px * (v.x - ev.x)) + (py * (v.y - ev.y))) / d
                if closing > 0.1: ttc_b = min(ttc_b, d / closing)
        return dict(d_w=round(d_w, 1), d_b=round(d_b, 1), ttc_b=round(ttc_b, 2), age_w=round(age_w, 1), age_b=round(age_b, 1))

    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        self.step += 1
        td = self.tick(input_data)
        if self.step < 20:
            return carla.VehicleControl(steer=0.0, throttle=0.0, brake=1.0)
        if self.step % 2 != 0 and self.step > 4:
            return self.prev_control

        inst = self._instruction_planner.command2instruct(self._town, td, self._route_planner.route)
        if os.environ.get("VG_MISLEAD", "1") == "1":
            # LangAuto 평가와 동일 (LMDrive lmdriver_agent.py): 지시문이 바뀔 때 20 % 확률로 오도 지시문을 20 번 갱신 동안 유지
            mis = self._instruction_planner.command2mislead(self._town, td)
            if inst and inst != self.curr_instruction:
                if self.mis_left > 0:
                    self.mis_left -= 1
                else:
                    self.mis_active = bool(mis) and random.random() < 0.2
                    self.curr_instruction = mis if self.mis_active else inst
                    self.mis_left = 20 if self.mis_active else 0
        elif inst:
            self.curr_instruction = inst
        _rb = False   # 원본 LMDrive 의 end_prob>0.75 버퍼 리셋을 '새 지시 도착' 으로 근사 (VG_RESET_ON_INST=1 일 때만)
        if os.environ.get("VG_RESET_ON_INST") == "1" and inst and inst != getattr(self, "_last_nav", None):
            _rb = getattr(self, "_last_nav", None) is not None
        if inst: self._last_nav = inst
        ttc, ttc_w = self.hazard()
        hz = self.hazard2()
        if self.save_every and self.step % self.save_every == 0:
            from PIL import Image
            Image.fromarray(np.ascontiguousarray(td["rgb"]["rgb_front"])).resize((400, 300)).save(os.path.join(self.frame_dir, "%06d.jpg" % self.step), quality=85)
        msg = {k: pack(v) for k, v in td["rgb"].items()}
        msg.update(lidar=pack(td["lidar"].astype(np.float32)), speed=float(td["speed"]),
                   text=self.curr_instruction, ttc=float(ttc), reset_buf=_rb,
                   near=bool(hz["d_w"] < 8 or hz["d_b"] < 10 or ttc <= 3.0))
        self.conn.send(msg)
        r = self.conn.recv()
        wp = np.array(r["wp"], dtype=np.float32).reshape(5, 2)
        if self.wp_flip:
            wp[:, 1] *= -1
        fresh = bool(r.get("fresh", True))
        _wp_raw = wp.copy()
        _pos, _cmp = np.asarray(td["gps"], dtype=np.float64), float(td["compass"])
        _rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        def _to_now(w0, p0, c0):   # 옛 차량 좌표계 → 월드 → 현재 차량 좌표계 (tick 의 target_point 와 같은 변환)
            world = (_rot(c0 + np.pi / 2) @ w0.T).T + p0
            return (_rot(_cmp + np.pi / 2).T @ (world - _pos).T).T
        def _path_d(pts, w):       # 점들 → 새 경로선(원점+wp) 최소거리 평균
            P = np.vstack([[0.0, 0.0], w]); out = []
            for q in pts:
                ds = []
                for a, b in zip(P[:-1], P[1:]):
                    ab = b - a; t = np.clip(np.dot(q - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1); ds.append(np.linalg.norm(q - (a + t * ab)))
                out.append(min(ds))
            return float(np.mean(out))
        _chk = None
        _ref = getattr(self, "_wp_ref", None)
        if fresh:
            if _ref is not None:
                _chk = (round(_path_d(_to_now(*_ref), wp), 3), round(_path_d(_ref[0], wp), 3))
            self._wp_ref = (wp.astype(np.float64).copy(), _pos.copy(), _cmp)
        elif os.environ.get("VG_WP_COMP") == "1" and _ref is not None:
            wp = _to_now(*_ref).astype(np.float32)
        _N = int(os.environ.get("VG_WP_RAMP", "0")); _ramp = 0.0
        if _N > 0:
            _call_now = float(r["theta"]) > 0.5
            if getattr(self, "_prev_call", None) is not None and _call_now != self._prev_call: self._ramp_left = _N
            self._prev_call = _call_now
            _pu = getattr(self, "_prev_used", None)
            if getattr(self, "_ramp_left", 0) > 0 and _pu is not None:
                _al = 1.0 - self._ramp_left / (_N + 1.0); _ramp = 1.0 - _al
                wp = (_al * wp + (1.0 - _al) * _to_now(*_pu)).astype(np.float32); self._ramp_left -= 1
            self._prev_used = (wp.astype(np.float64).copy(), _pos.copy(), _cmp)
        _cap = None; _slow = False
        if os.environ.get("VG_RISK_SLOW", "0") == "1" and "wp_fast" in r and float(r["theta"]) > 0.5 and not r.get("nav", False):
            _wpf = np.array(r["wp_fast"], dtype=np.float32).reshape(5, 2)
            _cap = float(np.linalg.norm(_wpf[0] - _wpf[1]) / self.wp_dt); _slow = True   # 위험 게이트 호출 프레임: 종방향은 fast 이하로
        steer, throttle, brake = self.control_pid(wp, td["speed"], cap=_cap)
        if float(r.get("brake_p", 0.0)) > 0.5: throttle, brake = 0.0, 1.0   # VLM 제동 플래그
        if brake < 0.05:
            brake = 0.0
        if brake > 0.1:
            throttle = 0.0
        if os.environ.get("VG_UNSTUCK","0")=="1" and self.step > 20:
            _spd=float(td["speed"]); _vlm_brake=float(r.get("brake_p",0.0))>0.5
            if self._rev_left > 0:                                   # 후진 중
                self._rev_left -= 1; steer, throttle, brake = self._rev_steer, 0.5, 0.0
                control = carla.VehicleControl(steer=float(steer), throttle=float(throttle), brake=0.0, reverse=True)
                self.log.write(json.dumps(dict(step=self.step, t=round(float(timestamp),2), speed=round(_spd,2), unstuck="rev"))+"\n"); return control
            if self._post_left > 0:                                  # 후진 직후 2 s: 반대 steer 유지 (재진입 방지)
                self._post_left -= 1; steer = -self._rev_steer
            if _spd < 0.2 and throttle > 0.3 and not _vlm_brake: self._stuck_n += 1
            else: self._stuck_n = 0
            # v3: 스로틀/제동 무관하게 VG_IDLE_STEPS 스텝(600 = 30 s) 이상 정지 + 전방 장애물 없음(보행자>8 m, 차량>10 m) → 탈출
            self._idle_n = getattr(self, "_idle_n", 0) + 1 if _spd < 0.2 else 0
            _idle_go = False; _idle_max = int(os.environ.get("VG_IDLE_STEPS","0"))
            if _idle_max > 0 and self._idle_n >= _idle_max:
                _hz = self.hazard2(); _idle_go = _hz["d_w"] > 8 and _hz["d_b"] > 10
                if _idle_go: _idle_go = not self._wait_reason()   # v4: 정당한 대기(신호·앞차·전방 보행자)면 탈출 금지
                if not _idle_go: self._idle_n = 0
            if (self._stuck_n >= 80 or _idle_go) and self._unstuck_cnt < int(os.environ.get("VG_UNSTUCK_MAX","6")):   # 4 s 막힘 → 1.5 s 후진
                self._stuck_n = 0; self._idle_n = 0; self._unstuck_cnt += 1; self._rev_left = 30; self._rev_steer = -float(steer) * 0.8; self._post_left = 40
                self.log.write(json.dumps(dict(step=self.step, t=round(float(timestamp),2), unstuck="start", n=self._unstuck_cnt))+"\n")
        control = carla.VehicleControl(steer=float(steer) * 0.8, throttle=float(throttle), brake=float(brake))
        self.prev_control = control
        self.log.write(json.dumps(dict(step=self.step, t=round(float(timestamp), 2), speed=round(float(td["speed"]), 2),
                                       ttc=round(ttc, 2), ttc_w=round(ttc_w, 2), ttc_f=round(getattr(self, "_ttc_f", 1e9), 2), theta=r["theta"],
                                       p_call=round(r["p_call"], 3), learned=r["learned"], risk=r["risk"], brake_p=round(float(r.get("brake_p", 0.0)), 3), p_sel=round(float(r.get("p_sel", -1.0)), 3),
                                       steer=round(float(steer), 3), throttle=round(float(throttle), 3),
                                       brake=float(brake), slow=_slow, ramp=round(_ramp, 2), inst=self.curr_instruction, mislead=self.mis_active, **hz, fresh=fresh, chk=_chk, wp_raw=np.round(_wp_raw,2).tolist(), wp_used=np.round(wp,2).tolist(), wp_srv=(np.round(np.array(r["wp"]),2).tolist() if r.get("wp") is not None else None), wp_fast=(np.round(np.array(r["wp_fast"]),2).tolist() if r.get("wp_fast") is not None else None), tp=np.round(td["target_point"],2).tolist())) + "\n")
        if self.step % 100 == 0:
            self.log.flush()
        return control

    def control_pid(self, waypoints, speed, cap=None):
        waypoints = waypoints.copy()
        waypoints[:, 1] *= -1                        # LMDrive: 전방이 −y → +y 로
        desired_speed = np.linalg.norm(waypoints[0] - waypoints[1]) / self.wp_dt
        if cap is not None: desired_speed = min(desired_speed, cap)
        brake = desired_speed < Cfg.brake_speed or (speed / max(desired_speed, 1e-6)) > Cfg.brake_ratio
        aim = (waypoints[1] + waypoints[0]) / 2.0
        angle = np.degrees(np.pi / 2 - np.arctan2(aim[1], aim[0])) / 90
        if speed < 0.01:
            angle = 0.0
        steer = np.clip(self.turn_controller.step(angle), -1.0, 1.0)
        delta = np.clip(desired_speed - speed, 0.0, Cfg.clip_delta)
        throttle = np.clip(self.speed_controller.step(delta), 0.0, Cfg.max_throttle)
        throttle = throttle if not brake else 0.0
        return steer, throttle, float(brake)

    def destroy(self):
        try:
            self.log.close()
            self.conn.close()
        except Exception:
            pass
