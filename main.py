"""
Main Pipeline Orchestrator.
Ties together: video capture → detection → tracking → density →
movement → alerts → prediction → HUD → web server.
"""

import argparse
import gc
import os
import sys
import threading
import time

# Check for required dependencies
def check_dependencies():
    missing = []
    for pkg, mod in [
        ("opencv-python-headless", "cv2"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("fastapi", "fastapi"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)

    if missing:
        print("\n" + "=" * 60)
        print("  ERROR: Missing Required Dependencies")
        print("=" * 60)
        print(f"\nMissing packages: {', '.join(missing)}")
        print(f"Install with: pip install {' '.join(missing)}")
        print("=" * 60 + "\n")
        sys.exit(1)


check_dependencies()

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config.settings import (
    DEFAULT_SOURCE,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    TARGET_FPS,
    SIMULATION_MODE,
    API_HOST,
    API_PORT,
)
from src.tracker import MultiTracker
from src.density import DensityAnalyzer
from src.movement import MovementAnalyzer
from src.alerts import AlertEngine
from src.predictor import LSTMRiskPredictor
from src.lost_child import LostChildDetector
from src.social_distance import SocialDistanceMonitor
from src.simulator import CrowdSimulator
from src.logger import EventLogger
from src.notifications import NotificationPipeline
from src.hud import HUDRenderer
from src.acoustic import AcousticDetector
from src.voice_alert import VoiceAlertSystem
from src.explainability import ExplainabilityEngine
from src.digital_twin import DigitalTwin
from src.weather import WeatherMonitor
from src.zone_manager import ZoneManager
from src.behavior_classifier import BehaviorClassifier
from src.recorder import IncidentRecorder
from src.restricted_zones import RestrictedZoneEnforcer
from src.cluster_analysis import ClusterAnalyzer
from web.server import update_state, get_state, start_server


class CrowdSafetyPipeline:
    def __init__(
        self,
        source=None,
        sim_mode: bool = False,
        show_window: bool = True,
        headless: bool = False,
    ):
        self.source = source if source is not None else DEFAULT_SOURCE
        self.sim_mode = sim_mode or SIMULATION_MODE
        self.show_window = show_window and not headless
        self.headless = headless
        self.running = False
        self.paused = False

        # Lazy-load PersonDetector only when live camera/video is used (saves ~300MB RAM in sim mode)
        self._detector = None

        # Core modules
        self.tracker = MultiTracker()
        self.density = None
        self.movement = MovementAnalyzer()
        self.alert_eng = AlertEngine()
        self.predictor = LSTMRiskPredictor()
        self.lost_child = LostChildDetector()
        self.social_dist = SocialDistanceMonitor()
        self.logger = EventLogger()
        self.notifier = NotificationPipeline()
        self.simulator = None
        self.hud = None

        # Advanced Modules
        self.acoustic = AcousticDetector()
        self.voice = VoiceAlertSystem()
        self.explainer = ExplainabilityEngine()
        self.digital_twin = DigitalTwin()
        self.weather = WeatherMonitor()
        self.behavior_cls = BehaviorClassifier()
        self.recorder = IncidentRecorder(fps=min(TARGET_FPS, 15))
        self.cluster_analyzer = ClusterAnalyzer(cluster_radius=40)
        self.zone_mgr = ZoneManager(FRAME_WIDTH, FRAME_HEIGHT)
        self.zone_enforcer = RestrictedZoneEnforcer(self.zone_mgr)

        # Register notification callbacks
        self.alert_eng.register_callback(self._on_alert)
        self.alert_eng.register_callback(self.notifier.send_all)
        self.alert_eng.register_callback(self._safe_voice_alert)
        self.alert_eng.register_callback(lambda e: self.recorder.trigger(e.level))

        # FPS tracking
        self._frame_count = 0
        self._total_frames = 0
        self._fps = 0.0
        self._fps_ts = time.time()

        # Previous centers for motion heatmap
        self._prev_centers = {}

        print("=" * 60)
        print("  CrowdSafe AI — Intelligent Crowd Safety System")
        print(f"  Mode: {'SIMULATION' if self.sim_mode else 'LIVE'}")
        print(f"  Source: {self.source}")
        print("=" * 60)

    @property
    def detector(self):
        if self._detector is None:
            from src.detector import PersonDetector
            self._detector = PersonDetector()
        return self._detector

    def _safe_voice_alert(self, event):
        try:
            self.voice.speak(event.level)
        except Exception:
            pass

    def _on_alert(self, event):
        self.logger.log(
            event_type="ALERT",
            level=event.level,
            message=event.message,
            data=event.metrics,
        )
        print(f"\n[ALERT] {event.level}: {event.message}\n")

    def _draw_fallback_boxes(self, frame: np.ndarray, detections) -> np.ndarray:
        """Lightweight bounding box renderer used when YOLO detector is not loaded."""
        for det in detections:
            cv2.rectangle(frame, (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2)), (0, 220, 120), 2)
            tid = getattr(det, "track_id", None)
            if tid is not None:
                cv2.putText(
                    frame,
                    f"ID {tid}",
                    (int(det.x1), max(15, int(det.y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 220, 120),
                    1,
                )
        return frame

    def run(self):
        self.running = True
        try:
            self.acoustic.start()
        except Exception as e:
            print(f"[Pipeline] Acoustic monitor disabled (no audio device): {e}")

        update_state(running=True)

        cap = None
        if not self.sim_mode:
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                print(f"[Pipeline] Cannot open source: {self.source}. Switching to simulation.")
                self.sim_mode = True

        if self.sim_mode:
            self.simulator = CrowdSimulator(FRAME_WIDTH, FRAME_HEIGHT)

        if cap and cap.isOpened():
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or FRAME_WIDTH
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or FRAME_HEIGHT
        else:
            W, H = FRAME_WIDTH, FRAME_HEIGHT

        self.density = DensityAnalyzer(W, H)
        self.hud = HUDRenderer(W, H)

        effective_fps = min(TARGET_FPS, 15) if self.headless else TARGET_FPS
        frame_interval = 1.0 / max(1, effective_fps)

        try:
            while self.running:
                t_start = time.time()

                # ── Get frame ──────────────────────────────────
                if self.sim_mode:
                    frame = self.simulator.render_blank_frame()
                    state = get_state()
                    sim_cmd = state.pop("sim_cmd", None)
                    if sim_cmd:
                        self.simulator.set_mode(sim_cmd)
                    raw_detections = self.simulator.step()
                else:
                    ret, frame = cap.read()
                    if not ret:
                        print("[Pipeline] End of video or stream lost.")
                        break
                    frame = cv2.resize(frame, (W, H))
                    raw_detections = self.detector.detect(frame)

                # Feed raw frame to rolling JPEG incident recorder before overlays
                self.recorder.update(frame)

                # ── Track ──────────────────────────────────────
                tracked = self.tracker.update(raw_detections)

                # ── Density ────────────────────────────────────
                density = self.density.compute_global_density(tracked)
                density_level = self.density.get_density_level(density)
                zone_grid = self.density.compute_zone_density(tracked)
                count = len(tracked)
                occupancy_pct = self.density.get_occupancy_pct(count)
                self.density.update_counts(count, density)

                # ── Heatmap ────────────────────────────────────
                heatmap = self.density.update_heatmap(tracked)
                curr_centers = {d.track_id: d.center for d in tracked}
                self.density.update_motion_heatmap(self._prev_centers, curr_centers)
                self._prev_centers = curr_centers

                # ── Movement ───────────────────────────────────
                speeds = self.movement.update(tracked)
                avg_speed = self.movement.get_avg_speed(speeds)
                self.movement.update_baseline(avg_speed)
                speed_mult = self.movement.get_speed_multiplier(avg_speed)
                speed_level = self.movement.detect_speed_spike(avg_speed)
                direction_entropy = self.movement.compute_direction_entropy(tracked)
                compressed, avg_dist, pressure_wave = self.movement.detect_compression(tracked)

                if pressure_wave:
                    self.logger.log(
                        "PRESSURE_WAVE",
                        "CRITICAL",
                        "A dangerous crowd compression wave was detected propagating through the tracked area.",
                    )

                flow_vectors = self.movement.compute_flow_vectors(tracked, scale=4)
                behaviors = self.movement.detect_behaviors(tracked, avg_speed)

                anomalies = self.behavior_cls.assess_anomalies(tracked, speeds, flow_vectors)
                self.digital_twin.update(tracked, speeds, flow_vectors)

                # ── Social distance ────────────────────────────
