#!/usr/bin/env python3
"""
main.py — SIH AI Surveillance Orchestrator
==========================================
Opens ONE camera/video source, runs all CV modules concurrently,
collects every event into a single events.jsonl, and saves a snapshot
frame every 15 frames so the live dashboard can display it.

Usage:
    python main.py                              # uses config.yaml defaults
    python main.py --source 0                  # webcam
    python main.py --source path/to/video.mp4
    python main.py --source rtsp://...         # IP cam
    python main.py --headless                  # no cv2 window (Docker/server)
    python main.py --camera-id cam_03          # override camera ID

Threading model
---------------
• Fast modules (tamper, lowlight) — run synchronously on main thread every frame
• Slow modules (detection, face, anpr, pose) — submitted to a ThreadPoolExecutor
  each are given a dedicated "slot": if the previous frame's future hasn't
  finished yet, we skip submitting until it resolves (avoids queue pile-up)
• A separate daemon thread handles cv2.imshow so one slow model never freezes
  the on-screen display
"""

import argparse
import logging
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, Future

import cv2
import yaml

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("orchestrator")

# ── Path bootstrap ─────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, os.path.join(ROOT, "modules")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ── Adapter imports ────────────────────────────────────────────────────────────
from modules.integration.event_writer    import EventWriter       # noqa: E402
from modules.integration.tamper_adapter  import TamperAdapter     # noqa: E402
from modules.integration.lowlight_adapter import LowlightAdapter  # noqa: E402
from modules.integration.detection_adapter import DetectionAdapter # noqa: E402
from modules.integration.face_adapter   import FaceAdapter        # noqa: E402
from modules.integration.anpr_adapter   import AnprAdapter        # noqa: E402
from modules.integration.pose_adapter   import PoseAdapter        # noqa: E402


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_source(s):
    """'0' → int 0 for webcam; anything else stays a string (path/URL)."""
    if s is None:
        return 0
    try:
        return int(s)
    except (ValueError, TypeError):
        return s


def _load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── Orchestrator ──────────────────────────────────────────────────────────────

class Orchestrator:
    """Initialises every module, runs the main frame loop, collects events."""

    def __init__(self, cfg: dict, headless: bool = False):
        self.cfg      = cfg
        self.headless = headless
        self._running = True
        self.frame_idx = 0

        # ── Output paths ───────────────────────────────────────────────────
        out_dir = cfg.get("output", {}).get("dir", "output")
        os.makedirs(out_dir, exist_ok=True)

        self.events_path   = cfg.get("output", {}).get("events_file",   "output/events.jsonl")
        self.snapshot_path = cfg.get("output", {}).get("snapshot_file", "output/latest_frame.jpg")

        self.event_writer = EventWriter(self.events_path)

        # ── Per-module run intervals ────────────────────────────────────────
        self.intervals = cfg.get("intervals", {})

        # ── Camera / device ────────────────────────────────────────────────
        camera_id = cfg.get("camera_id", "cam_01")
        device    = cfg.get("device", "cpu")
        fps       = float(cfg.get("fps", 30))

        # ── Load adapters (each wrapped in try/except so one failure doesn't
        #    prevent the others from loading) ──────────────────────────────
        self.adapters: dict = {}
        self._load_adapters(camera_id, device, fps)

    # ── Adapter initialisation ────────────────────────────────────────────────

    def _try_load(self, name: str, factory):
        """Call factory(); on failure log and return None."""
        try:
            adapter = factory()
            log.info("✓  %-18s loaded", name)
            return adapter
        except Exception:
            log.exception("✗  %s failed to load — module disabled", name)
            return None

    def _load_adapters(self, camera_id, device, fps):
        cfg = self.cfg
        tamper_cfg   = cfg.get("tamper",   {})
        lowlight_cfg = cfg.get("lowlight", {})
        det_cfg      = cfg.get("detection", {})
        anpr_cfg     = cfg.get("anpr",     {})
        pose_cfg     = cfg.get("pose",     {})

        log.info("─── Loading modules ───────────────────────────────────")

        self.adapters["tamper"] = self._try_load("tamper_detect", lambda: TamperAdapter(
            fps=fps, camera_id=camera_id, **{
                k: tamper_cfg[k] for k in (
                    "blackout_brightness", "blackout_variance",
                    "freeze_threshold", "freeze_duration", "recovery_frames"
                ) if k in tamper_cfg
            }
        ))

        self.adapters["lowlight"] = self._try_load("lowlight_enhance", lambda: LowlightAdapter(
            camera_id=camera_id,
            brightness_threshold=lowlight_cfg.get("brightness_threshold", 80),
        ))

        fence = det_cfg.get("fence", {})
        self.adapters["detection"] = self._try_load("detection_tracking", lambda: DetectionAdapter(
            model_path   = det_cfg.get("model", "yolov8s.pt"),
            device       = device,
            confidence   = det_cfg.get("confidence", 0.20),
            classes      = det_cfg.get("classes", [0]),
            camera_id    = camera_id,
            fence_point1 = tuple(fence.get("point1", [200, 570])),
            fence_point2 = tuple(fence.get("point2", [1800, 570])),
            fps          = fps,
        ))

        self.adapters["face"] = self._try_load("face_recognition", lambda: FaceAdapter(
            camera_id=camera_id,
        ))

        weights = anpr_cfg.get("weights", os.path.join(ROOT, "modules", "anpr", "weights", "best.pt"))
        if os.path.exists(weights):
            self.adapters["anpr"] = self._try_load("anpr", lambda: AnprAdapter(
                weights_path=weights, device=device, camera_id=camera_id,
            ))
        else:
            log.warning("✗  anpr             — weights not found at %s (skipped)", weights)
            self.adapters["anpr"] = None

        self.adapters["pose"] = self._try_load("pose_suspicious", lambda: PoseAdapter(
            camera_id              = camera_id,
            dwell_threshold_sec    = pose_cfg.get("dwell_threshold_sec",    8.0),
            movement_tolerance_px  = pose_cfg.get("movement_tolerance_px",  40),
            enable_weapon          = pose_cfg.get("enable_weapon",          True),
        ))

        log.info("─── Module loading complete ────────────────────────────")

    # ── Main loop ─────────────────────────────────────────────────────────────

    def _safe_process(self, name: str, adapter, frame) -> list:
        """Call adapter.process_frame() with full exception isolation."""
        try:
            return adapter.process_frame(frame, self.frame_idx) or []
        except Exception:
            log.exception("Module %s crashed on frame %d", name, self.frame_idx)
            return []

    def _display_loop(self, frame_q: queue.Queue):
        """Daemon thread: shows the latest frame; 'q' stops the orchestrator."""
        while self._running:
            try:
                frame = frame_q.get(timeout=1.0)
                cv2.imshow("SIH AI Surveillance — press Q to quit", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    log.info("'q' pressed — stopping.")
                    self._running = False
            except queue.Empty:
                pass
            except Exception:
                log.exception("Display loop error")

    def run(self):
        source = _parse_source(self.cfg.get("source", 0))
        cap    = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {source!r}")

        real_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        log.info("Opened source: %r  |  %.1f fps reported", source, real_fps)
        log.info("Events → %s", self.events_path)

        # Optional display thread
        display_q: queue.Queue = queue.Queue(maxsize=1)
        if not self.headless:
            disp_t = threading.Thread(
                target=self._display_loop, args=(display_q,), daemon=True
            )
            disp_t.start()

        # Pending futures from previous frame (name → Future)
        pending: dict[str, Future] = {}
        slow_names = ["detection", "face", "anpr", "pose"]

        with ThreadPoolExecutor(max_workers=5, thread_name_prefix="sih") as pool:
            try:
                while self._running:
                    ret, frame = cap.read()
                    if not ret:
                        log.info("Source exhausted — pipeline finished.")
                        break

                    self.frame_idx += 1
                    events = []

                    # ── Collect results from PREVIOUS frame's futures ──────
                    resolved = []
                    for name, fut in pending.items():
                        if fut.done():
                            try:
                                events.extend(fut.result())
                            except Exception:
                                log.exception("Module %s result error", name)
                            resolved.append(name)
                    for n in resolved:
                        del pending[n]

                    # ── Inline fast modules (every frame) ─────────────────
                    ll = self.adapters.get("lowlight")
                    if ll:
                        try:
                            frame, ll_evts = ll.process_frame(frame, self.frame_idx)
                            events.extend(ll_evts)
                        except Exception:
                            log.exception("lowlight crashed")

                    tm = self.adapters.get("tamper")
                    if tm:
                        events.extend(self._safe_process("tamper", tm, frame))

                    # ── Submit slow modules to thread pool ────────────────
                    for name in slow_names:
                        adapter = self.adapters.get(name)
                        if not adapter:
                            continue
                        interval = self.intervals.get(name, 1)
                        if self.frame_idx % interval != 0:
                            continue
                        if name in pending:
                            # Still running from a prior frame — skip this frame
                            continue
                        pending[name] = pool.submit(
                            self._safe_process, name, adapter, frame.copy()
                        )

                    # ── Persist events ─────────────────────────────────────
                    for evt in events:
                        self.event_writer.write(evt)

                    # ── Snapshot for dashboard (every 15 frames ≈ 0.5 s) ──
                    if self.frame_idx % 15 == 0:
                        try:
                            cv2.imwrite(self.snapshot_path, frame)
                        except Exception:
                            pass

                    # ── Feed display thread (non-blocking) ─────────────────
                    if not self.headless:
                        try:
                            display_q.put_nowait(frame)
                        except queue.Full:
                            pass

                    # ── Progress log every 150 frames ─────────────────────
                    if self.frame_idx % 150 == 0:
                        log.info("Frame %d | events so far: %d",
                                 self.frame_idx, self.event_writer._count)

            except KeyboardInterrupt:
                log.info("Interrupted — flushing remaining futures …")

            finally:
                # Drain any still-running futures
                for name, fut in pending.items():
                    try:
                        events = fut.result(timeout=5.0)
                        for evt in events:
                            self.event_writer.write(evt)
                    except Exception:
                        log.warning("Module %s did not finish cleanly", name)

        try:
            cap.release()
        except Exception:
            pass

        self.event_writer.close()

        try:
            if not self.headless:
                cv2.destroyAllWindows()
        except Exception:
            pass

        # Close pose model cleanly
        try:
            pose = self.adapters.get("pose")
            if pose and hasattr(pose, "close"):
                pose.close()
        except Exception:
            pass

        log.info("Orchestrator done. Total frames: %d", self.frame_idx)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SIH AI Surveillance Orchestrator — runs all modules on one source"
    )
    parser.add_argument(
        "--source",
        help="Camera index (0), video file path, or rtsp:// URL (overrides config.yaml)"
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config YAML (default: config.yaml)"
    )
    parser.add_argument(
        "--camera-id", dest="camera_id",
        help="Camera ID string, e.g. cam_01 (overrides config.yaml)"
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Disable cv2.imshow — use this in Docker or on headless servers"
    )
    args = parser.parse_args()

    cfg = _load_config(args.config)

    if args.source is not None:
        cfg["source"] = args.source
    if args.camera_id is not None:
        cfg["camera_id"] = args.camera_id

    log.info("SIH AI Surveillance starting  |  source=%s  |  camera=%s  |  device=%s",
             cfg.get("source"), cfg.get("camera_id"), cfg.get("device"))

    orch = Orchestrator(cfg, headless=args.headless)
    orch.run()


if __name__ == "__main__":
    main()
