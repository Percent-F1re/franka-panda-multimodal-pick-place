"""Record TWO comparable SAC Pick-and-Place demos from the already-tested V3 environment.

- Same original 46D/4D pretrained SAC actor, same seeded cube initial offset.
- DLS and official robosuite OSC run *independent* closed-loop policies.
- Find a case that passes the existing 1-second unified physical audit in BOTH.
- Render with MuJoCo's offscreen Renderer, not desktop/window capture.
- Write MP4 + compact looping GIF for each controller. No training, no physics edits.

Run from the GitHub repository root; see README_DEMOS_AND_FIGURES.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def make_camera(env, *, azimuth: float, elevation: float, distance: float):
    import mujoco
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    # The camera follows no moving object; maintain the same viewpoint in
    # both controller demos. Position is based on the original nominal cube.
    nominal_cube = np.asarray(env.s4.CUBE_POS, dtype=float)
    camera.lookat[:] = nominal_cube + np.array([0.0, 0.025, 0.14])
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


def make_gif(frames, path: Path, *, fps: int, sample_stride: int) -> None:
    from PIL import Image
    if not frames:
        raise RuntimeError("No animation frames captured")
    duration = round(1000 * sample_stride / fps)
    palette = Image.Palette.ADAPTIVE
    gifs = [image.convert("P", palette=palette, colors=128) for image in frames]
    gifs[0].save(path, save_all=True, append_images=gifs[1:],
                 duration=duration, loop=0, optimize=True, disposal=2)


def record_one(model, env, *, mode: str, seed: int, offset: np.ndarray,
               case_index: int, out: Path, fps: int, width: int, height: int,
               gif_width: int, gif_stride: int, azimuth: float,
               elevation: float, distance: float, overwrite: bool) -> dict:
    import mujoco
    import imageio.v2 as imageio
    from PIL import Image
    from legacy_dual_benchmark import eval_one

    mp4 = out / f"sac_{mode}.mp4"
    gif = out / f"sac_{mode}.gif"
    tmp = out / f"sac_{mode}.tmp.mp4"
    if not overwrite and (mp4.exists() or gif.exists()):
        raise FileExistsError(f"Demo already exists ({mode}). Use --overwrite to replace it.")
    if tmp.exists():
        tmp.unlink()

    try:
        renderer = mujoco.Renderer(env.model, height=height, width=width)
    except Exception as ex:
        raise RuntimeError(
            "Could not initialize MuJoCo offscreen renderer. On Windows, "
            "run in a desktop session with working OpenGL drivers; "
            "check MUJOCO_GL configuration. No simulator/controller edits are required."
        ) from ex

    cam = make_camera(env, azimuth=azimuth, elevation=elevation, distance=distance)
    downsampled = []
    frame_count = 0
    thumb_height = max(1, int(round(height * gif_width / width)))
    resample = Image.Resampling.LANCZOS

    def capture_frame(writer):
        nonlocal frame_count
        renderer.update_scene(env.data, camera=cam)
        rgb = np.asarray(renderer.render(), dtype=np.uint8).copy()
        writer.append_data(rgb)
        if frame_count % gif_stride == 0:
            thumb = Image.fromarray(rgb).resize((gif_width, thumb_height), resample)
            downsampled.append(thumb)
        frame_count += 1

    original_step = env.step
    original_reset = env.reset
    success = False
    result = None
    trace = []
    try:
        # imageio-ffmpeg supplies the ffmpeg binary, including on Windows.
        with imageio.get_writer(str(tmp), format="FFMPEG", fps=fps,
                                codec="libx264", pixelformat="yuv420p",
                                macro_block_size=16) as writer:
            def reset_and_record(*args, **kwargs):
                ret = original_reset(*args, **kwargs)
                capture_frame(writer)
                return ret

            def step_and_record(action):
                ret = original_step(action)
                capture_frame(writer)
                return ret

            # Instrument only the video presentation; all actual environment
            # and benchmark steps remain in existing tested eval_one().
            env.reset = reset_and_record
            env.step = step_and_record
            result, trace = eval_one(model, env, seed=seed, offset=offset,
                                     post_hold="target", save_trace=True)
            success = bool(result["unified_success"])
            # One post-audit final image, after the existing 1s held-target test.
            # This is a visual endpoint, not an additional control action.
            for _ in range(max(1, fps // 3)):
                capture_frame(writer)
    finally:
        env.reset = original_reset
        env.step = original_step
        renderer.close()

    if not success:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Repeat rollout did not pass unified audit: {mode}, case={case_index}, {result}")
    tmp.replace(mp4)
    make_gif(downsampled, gif, fps=fps, sample_stride=gif_stride)

    trace_path = out / f"sac_{mode}_case_{case_index:03d}_trace.csv"
    if trace:
        with trace_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=trace[0].keys())
            writer.writeheader()
            writer.writerows(trace)
    print(f"[RECORDED] {mode.upper()} case={case_index} seed={seed} "
          f"strict_success={success} frames={frame_count} "
          f"mp4={mp4.name} gif={gif.name}")
    return {
        "controller": mode,
        "seed": seed,
        "case_index": case_index,
        "xy_offset_m": [float(v) for v in offset],
        "video_mp4": mp4.name,
        "video_gif": gif.name,
        "trace_csv": trace_path.name,
        "sim_steps": int(result["steps"]),
        "unified_success": success,
        "final_xy_error_mm": float(result["final_xy_error_mm"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Original SAC checkpoint zip")
    parser.add_argument("--mode", choices=("dls", "osc", "both"), default="both")
    parser.add_argument("--seed", type=int, default=42000, help="Baseline PRNG seed")
    parser.add_argument("--case", type=int, default=None,
                        help="Optional 1-based case, otherwise auto-find strict-success case")
    parser.add_argument("--max-cases", type=int, default=30,
                        help="Max seeded cases to scan to find success for both controllers")
    parser.add_argument("--max-episode-steps", type=int, default=600)
    parser.add_argument("--out", type=Path, default=Path("assets/demos"))
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=544)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--gif-width", type=int, default=480)
    parser.add_argument("--gif-stride", type=int, default=2)
    parser.add_argument("--azimuth", type=float, default=135.0)
    parser.add_argument("--elevation", type=float, default=-25.0)
    parser.add_argument("--distance", type=float, default=1.25)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (args.max_cases < 1 or args.max_episode_steps < 1 or args.seed < 0 or
            args.fps < 1 or args.gif_stride < 1 or args.width < 32 or
            args.height < 32 or args.gif_width < 32 or args.distance <= 0):
        parser.error("Invalid case count, seed, dimensions, fps, gif options or camera distance")
    if args.case is not None and args.case < 1:
        parser.error("--case must be >= 1")
    if args.width % 2 or args.height % 2:
        parser.error("--width and --height must be even for H.264 video encoding")
    model_path = args.model.expanduser().resolve()
    if not model_path.is_file():
        parser.error(f"Checkpoint not found: {model_path}")
    out = args.out.expanduser().resolve()
    modes = ["dls", "osc"] if args.mode == "both" else [args.mode]

    # Defer simulator imports to keep --help usable without native dependencies.
    from envs.panda_dual_controller import PandaDualControllerEnv
    from legacy_dual_benchmark import eval_one
    from legacy_sac_checkpoint import load_legacy_sac

    envs = {}
    try:
        for mode in modes:
            envs[mode] = PandaDualControllerEnv(
                controller=mode, task="pickplace", max_episode_steps=args.max_episode_steps
            )
            assert envs[mode].action_space.shape == (4,)
            assert envs[mode].observation_space.shape == (46,)
        model = load_legacy_sac(model_path, envs[modes[0]])
        end_case = max(args.max_cases, args.case or 0)
        offsets = np.random.default_rng(args.seed).uniform(-0.04, 0.04, size=(end_case, 2))
        indices = [args.case] if args.case is not None else range(1, end_case + 1)
        chosen = None
        chosen_rows = {}
        for idx in indices:
            candidate = offsets[idx - 1]
            rows = {}
            for mode in modes:
                record, _ = eval_one(model, envs[mode], seed=args.seed + idx - 1,
                                     offset=candidate, post_hold="target", save_trace=False)
                rows[mode] = record
            passed = all(bool(r["unified_success"]) for r in rows.values())
            print(f"[SCAN] case={idx} seed={args.seed+idx-1} "
                  + " ".join(f"{m.upper()}={r['unified_success']}" for m, r in rows.items()))
            if passed:
                chosen = idx
                chosen_rows = rows
                break
        if chosen is None:
            raise RuntimeError("No all-success case in the searched range. "
                               "Increase --max-cases or choose --case N with confirmed success.")
        out.mkdir(parents=True, exist_ok=True)
        if not args.overwrite:
            conflicts = [str(out / f"sac_{m}.{ext}") for m in modes
                         for ext in ("gif", "mp4") if (out / f"sac_{m}.{ext}").exists()]
            if conflicts:
                raise FileExistsError(f"Existing demo media would be overwritten: {conflicts}")
        print(f"[SELECTED] case={chosen} same cube XY offset="
              f"{[float(x) for x in offsets[chosen-1]]} for every mode")
        records = []
        for mode in modes:
            records.append(record_one(
                model, envs[mode], mode=mode, seed=args.seed + chosen - 1,
                offset=offsets[chosen-1], case_index=chosen, out=out,
                fps=args.fps, width=args.width, height=args.height,
                gif_width=args.gif_width, gif_stride=args.gif_stride,
                azimuth=args.azimuth, elevation=args.elevation,
                distance=args.distance, overwrite=args.overwrite,
            ))
        meta = {
            "recording_kind": "representative successful cases (selection bias; not performance statistics)",
            "model_sha256": sha256(model_path),
            "seed_start": args.seed,
            "case_index": chosen,
            "same_xy_offset_for_modes": [float(x) for x in offsets[chosen - 1]],
            "selection_success_checks": {m: bool(chosen_rows[m]["unified_success"]) for m in modes},
            "video_fps": args.fps,
            "gif_sample_stride": args.gif_stride,
            "post_hold": "target",
            "episodes": records,
        }
        (out / "demo_metadata.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("DEMO RECORDING PASSED; saved to", out)
    finally:
        for env in envs.values():
            env.close()


if __name__ == "__main__":
    main()
