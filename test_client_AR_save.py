"""Wrapper around test_client_AR_droid that saves every action chunk to .npz.

Usage:
    python test_client_AR_save.py --port 5000 --out /tmp/actions_ast_on_r1.npz
"""
import argparse
import logging
import os
import time
import uuid

import cv2
import numpy as np

import eval_utils.policy_server as policy_server
from eval_utils.policy_client import WebsocketClientPolicy
from test_client_AR import (
    CAMERA_FILES,
    VIDEO_DIR,
    ACTION_HORIZON,
    RELATIVE_OFFSETS,
    build_frame_schedule,
    load_camera_frames,
    _make_obs_from_video,
)


def run_and_save(host: str, port: int, num_chunks: int, prompt: str, out_path: str, session_id: str):
    client = WebsocketClientPolicy(host=host, port=port)
    meta = client.get_server_metadata()
    cfg = policy_server.PolicyServerConfig(**meta)
    logging.info(f"Server config: {cfg}")
    logging.info(f"Session ID: {session_id}")

    camera_frames = load_camera_frames()
    total_frames = min(v.shape[0] for v in camera_frames.values())
    chunks = build_frame_schedule(total_frames, num_chunks)

    collected = []
    times = []

    # Initial
    obs = _make_obs_from_video(camera_frames, [0], prompt, session_id)
    t0 = time.time(); a = client.infer(obs); dt = time.time()-t0
    collected.append(a); times.append(dt)
    logging.info(f"initial: shape={a.shape} time={dt:.2f}s")

    for i, frame_indices in enumerate(chunks):
        obs = _make_obs_from_video(camera_frames, frame_indices, prompt, session_id)
        t0 = time.time(); a = client.infer(obs); dt = time.time()-t0
        collected.append(a); times.append(dt)
        logging.info(f"chunk {i}: shape={a.shape} time={dt:.2f}s")

    client.reset({})

    actions = np.stack(collected, axis=0)  # (C, 24, 8)
    np.savez(out_path, actions=actions, times=np.array(times))
    logging.info(f"Saved {actions.shape} to {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--num-chunks", type=int, default=15)
    p.add_argument("--prompt", default="Move the pan forward and use the brush in the middle of the plates to brush the inside of the pan")
    p.add_argument("--out", required=True)
    p.add_argument("--session-id", default=None, help="Fixed session id for deterministic obs routing")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    sid = args.session_id or str(uuid.uuid4())
    run_and_save(args.host, args.port, args.num_chunks, args.prompt, args.out, sid)


if __name__ == "__main__":
    main()
