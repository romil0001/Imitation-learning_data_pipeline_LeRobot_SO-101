from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from so101.agy_vlm import VlmPickPlaceDetection
from so101.local_pointer import (
    D405_FOCAL_PX_640,
    DEFAULT_FLORENCE_MODEL_ID,
    LocalFlorencePointer,
    PointDetection,
    _pick_best_detection,
    check_wrist_held_local,
    estimate_container_height_local,
    estimate_elevation_from_base_local,
    estimate_object_height_multicam_local,
    inspect_wrist_hover_local,
    locate_pick_place_local,
    parse_pick_place_phrases,
    verify_task_done_local,
)


def _load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path))
    assert bgr is not None, f"Failed to read {path}"
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def test_pick_best_detection_filters_left_arm_and_oversized_boxes() -> None:
    arm_box = PointDetection(
        label="cube",
        cx_px=98.0,
        cy_px=220.5,
        cx_norm=98.0 / 640.0,
        cy_norm=220.5 / 480.0,
        bbox_xyxy=(0.0, 134.0, 196.0, 307.0),
    )
    near_arm_box = PointDetection(
        label="cube",
        cx_px=150.0,
        cy_px=210.0,
        cx_norm=150.0 / 640.0,
        cy_norm=210.0 / 480.0,
        bbox_xyxy=(90.0, 150.0, 210.0, 270.0),
    )
    oversized_box = PointDetection(
        label="cube",
        cx_px=320.0,
        cy_px=240.0,
        cx_norm=0.5,
        cy_norm=0.5,
        bbox_xyxy=(40.0, 20.0, 600.0, 460.0),
    )
    desk_cube = PointDetection(
        label="cube",
        cx_px=358.5,
        cy_px=111.5,
        cx_norm=358.5 / 640.0,
        cy_norm=111.5 / 480.0,
        bbox_xyxy=(343.0, 93.0, 374.0, 130.0),
    )

    picked = _pick_best_detection(
        [arm_box, near_arm_box, oversized_box, desk_cube],
        min_cx_px=120.0,
        max_area_frac=0.15,
        image_wh=(640, 480),
    )
    assert picked == desk_cube
    assert _pick_best_detection([], image_wh=(640, 480)) is None
    assert _pick_best_detection([arm_box], image_wh=(640, 480)) == arm_box


def test_pick_best_detection_rejects_bottom_border_glare_sliver() -> None:
    bottom_sliver = PointDetection(
        label="cube",
        cx_px=339.0,
        cy_px=472.5,
        cx_norm=339.0 / 640.0,
        cy_norm=472.5 / 480.0,
        bbox_xyxy=(298.0, 465.0, 380.0, 480.0),
    )
    desk_cube = PointDetection(
        label="cube",
        cx_px=389.0,
        cy_px=300.5,
        cx_norm=389.0 / 640.0,
        cy_norm=300.5 / 480.0,
        bbox_xyxy=(372.0, 282.0, 406.0, 319.0),
    )
    assert _pick_best_detection([bottom_sliver, desk_cube], image_wh=(640, 480)) == desk_cube
    assert _pick_best_detection([bottom_sliver], image_wh=(640, 480), strict=True) is None


def test_locate_and_verify_with_mock_pointer(tmp_path: Path) -> None:
    class FakePointer:
        model_id = "mock-florence"
        device = type("Dev", (), {"type": "cpu"})()

        def locate(self, rgb_uint8: np.ndarray, phrase: str) -> list[PointDetection]:
            if phrase == "cube":
                return [
                    PointDetection("cube", 358.5, 111.5, 358.5 / 640.0, 111.5 / 480.0, (343.0, 93.0, 374.0, 130.0))
                ]
            if phrase == "bowl":
                return [
                    PointDetection("bowl", 361.5, 301.0, 361.5 / 640.0, 301.0 / 480.0, (301.0, 240.0, 422.0, 362.0))
                ]
            return []

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    det = locate_pick_place_local(img, pointer=FakePointer(), save_dir=tmp_path)  # type: ignore[arg-type]
    assert isinstance(det, VlmPickPlaceDetection)
    assert det.pick_uv == (358, 112)
    assert det.place_uv == (362, 301)

    res_pre = verify_task_done_local(img, pointer=FakePointer(), save_dir=tmp_path)  # type: ignore[arg-type]
    assert res_pre["success"] is False
    assert res_pre["cube_in_bowl"] is False
    assert res_pre["bowl_empty"] is True

    class FakeDonePointer(FakePointer):
        def locate(self, rgb_uint8: np.ndarray, phrase: str) -> list[PointDetection]:
            if phrase == "cube":
                return [
                    PointDetection("cube", 360.0, 300.0, 360.0 / 640.0, 300.0 / 480.0, (345.0, 285.0, 375.0, 315.0))
                ]
            return super().locate(rgb_uint8, phrase)

    res_done = verify_task_done_local(img, pointer=FakeDonePointer(), save_dir=tmp_path)  # type: ignore[arg-type]
    assert res_done["success"] is True
    assert res_done["cube_in_bowl"] is True
    assert res_done["bowl_empty"] is False


def test_florence_cached_on_saved_overhead_and_verify(tmp_path: Path) -> None:
    ep0_dir = Path("data/datasets/so101_rubiks_cube_bowl/episodes/000000")
    mp4s = list(ep0_dir.glob("*overhead*.mp4")) if ep0_dir.is_dir() else []
    if not mp4s:
        pytest.skip("Dataset episode 000000 overhead video not found")

    try:
        pointer = LocalFlorencePointer(
            model_id=DEFAULT_FLORENCE_MODEL_ID,
            local_files_only=True,
        )
    except Exception as exc:  # pragma: no cover - depends on local HF cache
        pytest.skip(f"Cached Florence-2 model unavailable offline: {exc}")

    cap = cv2.VideoCapture(str(mp4s[0]))
    try:
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok_first, bgr_first = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n_frames - 5))
        ok_last, bgr_last = cap.read()
    finally:
        cap.release()
    assert ok_first and bgr_first is not None
    assert ok_last and bgr_last is not None

    rgb_first = cv2.cvtColor(bgr_first, cv2.COLOR_BGR2RGB)
    rgb_last = cv2.cvtColor(bgr_last, cv2.COLOR_BGR2RGB)

    det = locate_pick_place_local(
        rgb_first,
        pointer=pointer,
        save_dir=tmp_path,
    )
    assert abs(det.pick_uv[0] - 328) <= 15
    assert abs(det.pick_uv[1] - 71) <= 15
    assert abs(det.place_uv[0] - 320) <= 15
    assert abs(det.place_uv[1] - 330) <= 15
    assert det.duration_s < 5.0

    pre_verify = verify_task_done_local(
        rgb_first,
        pointer=pointer,
        save_dir=tmp_path,
    )
    assert pre_verify["cube_in_bowl"] is False
    assert pre_verify["success"] is False

    post_verify = verify_task_done_local(
        rgb_last,
        pointer=pointer,
        save_dir=tmp_path,
    )
    assert post_verify["cube_in_bowl"] is True
    assert post_verify["success"] is True


def test_estimate_elevation_from_base_local() -> None:
    class FakeBasePtr:
        def __init__(self, dets: list[PointDetection]) -> None:
            self._dets = dets

        def locate(self, _rgb: np.ndarray, _phrase: str) -> list[PointDetection]:
            return list(self._dets)

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Out-of-FOV u=-238 should return detected=False cleanly.
    oof = estimate_elevation_from_base_local(
        img,
        pointer=FakeBasePtr([]),  # type: ignore[arg-type]
        expected_u_px=-238.0,
        v_table_px=290.0,
        dv_dz_px_per_mm=2.2,
    )
    assert oof.detected is False
    assert oof.stand_mm == 0.0

    # Elevated cube: v_table=304.2, y1=180.0, dv/dz=2.196 -> z_top=56.56mm -> stand~26.6mm
    elevated = estimate_elevation_from_base_local(
        img,
        pointer=FakeBasePtr([
            PointDetection("cube", 45.5, 212.0, 45.5 / 640.0, 212.0 / 480.0, (0.0, 180.0, 91.0, 244.0)),
            PointDetection("cube", 45.5, 239.0, 45.5 / 640.0, 239.0 / 480.0, (0.0, 180.0, 91.0, 298.0)),
        ]),
        expected_u_px=-15.0,
        v_table_px=304.2,
        dv_dz_px_per_mm=2.196,
    )
    assert elevated.detected is True
    assert 24.0 <= elevated.stand_mm <= 29.0

    # Flat on table: v_table=304.2, y1=239.0, dv/dz=2.196 -> z_top=29.7mm -> stand=0.0mm
    flat = estimate_elevation_from_base_local(
        img,
        pointer=FakeBasePtr([
            PointDetection("cube", 45.5, 270.0, 45.5 / 640.0, 270.0 / 480.0, (0.0, 239.0, 91.0, 302.0)),
        ]),
        expected_u_px=-15.0,
        v_table_px=304.2,
        dv_dz_px_per_mm=2.196,
    )
    assert flat.detected is True
    assert flat.stand_mm == 0.0


def test_inspect_wrist_hover_and_held_local() -> None:
    class FakeWristPtr:
        def __init__(self, dets: list[PointDetection]) -> None:
            self._dets = dets

        def locate(self, _rgb: np.ndarray, _phrase: str) -> list[PointDetection]:
            return list(self._dets)

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Cube box [300..390, 260..350], cx=345 (width=90 -> mm_per_px=30/90=0.333), gap_x=352 -> lat_err=-2.3mm
    depth = np.full((480, 640), 180, dtype=np.uint16)
    depth[260:350, 300:390] = 125  # table_depth=180, cube_depth=125 -> 180-125-30 = 25.0mm stand!
    obs_elevated = inspect_wrist_hover_local(
        img,
        depth,
        pointer=FakeWristPtr([PointDetection("cube", 345.0, 305.0, 345.0 / 640.0, 305.0 / 480.0, (300.0, 260.0, 390.0, 350.0))]),
        gap_x_px=352.0,
    )
    assert obs_elevated.detected is True
    assert obs_elevated.stand_mm == pytest.approx(25.0, abs=0.5)
    assert obs_elevated.lat_err_mm == pytest.approx(-2.3, abs=0.2)

    depth_flat = np.full((480, 640), 180, dtype=np.uint16)
    depth_flat[260:350, 300:390] = 150  # 180-150-30 = 0.0mm stand
    obs_flat = inspect_wrist_hover_local(
        img,
        depth_flat,
        pointer=FakeWristPtr([PointDetection("cube", 372.0, 305.0, 372.0 / 640.0, 305.0 / 480.0, (327.0, 260.0, 417.0, 350.0))]),
        gap_x_px=352.0,
    )
    assert obs_flat.stand_mm == 0.0
    assert obs_flat.lat_err_mm > 5.0

    held_yes = check_wrist_held_local(
        img,
        pointer=FakeWristPtr([PointDetection("cube", 350.0, 360.0, 350.0 / 640.0, 360.0 / 480.0, (310.0, 310.0, 390.0, 410.0))]),
        gap_x_px=352.0,
    )
    assert held_yes["held"] is True

    held_no = check_wrist_held_local(
        img,
        pointer=FakeWristPtr([]),
        gap_x_px=352.0,
    )
    assert held_no["held"] is False

    held_side_finger = check_wrist_held_local(
        img,
        pointer=FakeWristPtr([PointDetection("cube", 444.0, 406.5, 444.0 / 640.0, 406.5 / 480.0, (364.0, 334.0, 524.0, 479.0))]),
        gap_x_px=352.0,
    )
    assert held_side_finger["held"] is False

    held_bottom_table = check_wrist_held_local(
        img,
        pointer=FakeWristPtr([PointDetection("cube", 366.5, 455.5, 366.5 / 640.0, 455.5 / 480.0, (330.0, 432.0, 403.0, 479.0))]),
        gap_x_px=352.0,
    )
    assert held_bottom_table["held"] is False


def test_verify_with_leftover_empty_box_on_table(tmp_path: Path) -> None:
    class FakeBoxOnTablePtr:
        model_id = "mock-florence"

        def locate(self, _rgb: np.ndarray, phrase: str) -> list[PointDetection]:
            if phrase == "cube":
                return [
                    PointDetection("cube", 382.0, 92.0, 382.0 / 640.0, 92.0 / 480.0, (360.0, 68.0, 404.0, 116.0))
                ]
            if phrase == "bowl":
                return [
                    PointDetection("bowl", 378.5, 326.0, 378.5 / 640.0, 326.0 / 480.0, (317.0, 265.0, 440.0, 387.0))
                ]
            return []

    pre_img = np.full((480, 640, 3), 180, dtype=np.uint8)
    post_empty = pre_img.copy()
    res_empty = verify_task_done_local(
        post_empty,
        pointer=FakeBoxOnTablePtr(),  # type: ignore[arg-type]
        save_dir=tmp_path,
        pre_rgb=pre_img,
    )
    assert res_empty["success"] is False
    assert res_empty["cube_in_bowl"] is False

    post_filled = pre_img.copy()
    # Colorful cube sitting inside the bowl ellipse around (378, 326).
    post_filled[312:340, 364:392] = (230, 60, 40)
    res_filled = verify_task_done_local(
        post_filled,
        pointer=FakeBoxOnTablePtr(),  # type: ignore[arg-type]
        save_dir=tmp_path,
        pre_rgb=pre_img,
    )
    assert res_filled["cube_in_bowl"] is True
    assert res_filled["success"] is True


def test_parse_pick_place_phrases() -> None:
    assert parse_pick_place_phrases("Place the Rubik's cube in the bowl") == ("cube", "bowl")
    assert parse_pick_place_phrases("Put the cube in the cup") == ("cube", "cup")
    assert parse_pick_place_phrases("Put the Rubik's cube into the wine glass") == ("cube", "wine glass")
    assert parse_pick_place_phrases("Pick up the red block and drop it in the mug") == ("red block", "mug")
    assert parse_pick_place_phrases("Take the Rubik's cube out of the bowl and place it on the table") == ("cube", "table")
    assert parse_pick_place_phrases("Take the pink box out of the bowl and place it on the table") == ("pink box", "table")


def test_estimate_container_height_local() -> None:
    class FakeContainerPtr:
        def __init__(self, base_dets: list[PointDetection], wrist_dets: list[PointDetection]) -> None:
            self._base = base_dets
            self._wrist = wrist_dets
            self._calls = 0

        def locate(self, rgb_uint8: np.ndarray, _phrase: str) -> list[PointDetection]:
            # Convention in this test: channel 0 == 10 for base_rgb, 20 for wrist_rgb.
            tag = int(rgb_uint8[0, 0, 0])
            self._calls += 1
            return list(self._base if tag == 10 else self._wrist)

    base_img = np.full((480, 640, 3), 10, dtype=np.uint8)
    wrist_img = np.full((480, 640, 3), 20, dtype=np.uint8)

    # 1. Bowl in base: v_table=314.8, y1=161.0, dv_dz=2.358 -> ~65.2 mm
    bowl_est = estimate_container_height_local(
        base_img,
        place_phrase="bowl",
        pointer=FakeContainerPtr(
            [PointDetection("bowl", 521.0, 241.0, 521.0 / 640.0, 241.0 / 480.0, (403.0, 161.0, 639.0, 321.0))],
            [],
        ),  # type: ignore[arg-type]
        expected_u_px=555.0,
        v_table_px=314.8,
        dv_dz_px_per_mm=2.358,
    )
    assert bowl_est.detected is True
    assert bowl_est.source == "base"
    assert 55.0 <= bowl_est.rim_height_mm <= 75.0

    # 2. Cup in base: y1=77.0 -> ~100.8 mm
    cup_est = estimate_container_height_local(
        base_img,
        place_phrase="cup",
        pointer=FakeContainerPtr(
            [PointDetection("cup", 545.0, 195.0, 545.0 / 640.0, 195.0 / 480.0, (495.0, 77.0, 595.0, 314.0))],
            [],
        ),  # type: ignore[arg-type]
        expected_u_px=555.0,
        v_table_px=314.8,
        dv_dz_px_per_mm=2.358,
    )
    assert cup_est.detected is True
    assert cup_est.source == "base"
    assert 95.0 <= cup_est.rim_height_mm <= 108.0

    # 3. Tall wine glass clipped at top of base (y1=0), visible in wrist at rest with depth 340 mm.
    w_depth = np.full((480, 640), 340, dtype=np.uint16)
    glass_est = estimate_container_height_local(
        base_img,
        wrist_rgb=wrist_img,
        wrist_depth_mm=w_depth,
        place_phrase="wine glass",
        pointer=FakeContainerPtr(
            [PointDetection("wine glass", 540.0, 155.0, 540.0 / 640.0, 155.0 / 480.0, (480.0, 0.0, 600.0, 310.0))],
            [PointDetection("wine glass", 390.0, 290.0, 390.0 / 640.0, 290.0 / 480.0, (340.0, 140.0, 440.0, 440.0))],
        ),  # type: ignore[arg-type]
        expected_u_px=555.0,
        v_table_px=314.8,
        dv_dz_px_per_mm=2.358,
        overhead_diam_mm=75.0,
    )
    assert glass_est.detected is True
    assert glass_est.clipped_top is True
    assert glass_est.source == "base+wrist_rest"
    assert glass_est.rim_height_mm >= 130.0


def test_locate_excludes_bright_container_and_picks_inner_cube(tmp_path: Path) -> None:
    class FakeWhiteBowlPtr:
        model_id = "mock-florence"
        device = type("Dev", (), {"type": "cpu"})()

        def locate(self, _rgb: np.ndarray, phrase: str) -> list[PointDetection]:
            if phrase == "bowl":
                return [
                    PointDetection("bowl", 404.0, 338.5, 404.0 / 640.0, 338.5 / 480.0, (310.0, 245.0, 498.0, 432.0))
                ]
            if phrase == "cube":
                # First box duplicates the bright white bowl; second is cube+box; third is inner cube.
                return [
                    PointDetection("cube", 403.5, 338.0, 403.5 / 640.0, 338.0 / 480.0, (310.0, 245.0, 497.0, 431.0)),
                    PointDetection("cube", 306.0, 141.0, 306.0 / 640.0, 141.0 / 480.0, (280.0, 115.0, 332.0, 167.0)),
                    PointDetection("cube", 306.5, 132.0, 306.5 / 640.0, 132.0 / 480.0, (290.0, 115.0, 323.0, 149.0)),
                ]
            return []

    img = np.full((480, 640, 3), 240, dtype=np.uint8)
    det = locate_pick_place_local(img, pointer=FakeWhiteBowlPtr(), save_dir=tmp_path)  # type: ignore[arg-type]
    assert det.pick_uv == (306, 132)
    assert det.place_uv == (404, 338)

    # Also test verify_task_done_local when ONLY the white bowl matches "cube" (empty white bowl -> False).
    class FakeOnlyBowlMatchPtr(FakeWhiteBowlPtr):
        def locate(self, _rgb: np.ndarray, phrase: str) -> list[PointDetection]:
            if phrase == "cube":
                return [
                    PointDetection("cube", 403.5, 338.0, 403.5 / 640.0, 338.0 / 480.0, (310.0, 245.0, 497.0, 431.0))
                ]
            return super().locate(_rgb, phrase)

    res = verify_task_done_local(img, pointer=FakeOnlyBowlMatchPtr(), save_dir=tmp_path)  # type: ignore[arg-type]
    assert res["cube_in_bowl"] is False
    assert res["success"] is False


def test_verify_bright_white_bowl_with_washed_out_object(tmp_path: Path) -> None:
    class FakeBrightBowlPtr:
        def locate(self, _rgb: np.ndarray, phrase: str) -> list[PointDetection]:
            if phrase == "bowl":
                return [
                    PointDetection("bowl", 404.0, 338.5, 404.0 / 640.0, 338.5 / 480.0, (310.0, 245.0, 498.0, 432.0))
                ]
            return []

    pre_white = np.full((480, 640, 3), 252, dtype=np.uint8)
    post_unchanged = pre_white.copy()
    res_unchanged = verify_task_done_local(
        post_unchanged,
        pointer=FakeBrightBowlPtr(),  # type: ignore[arg-type]
        save_dir=tmp_path,
        pre_rgb=pre_white,
    )
    assert res_unchanged["cube_in_bowl"] is False
    assert res_unchanged["success"] is False

    # Washed-out gray/pastel object (S < 30, diff > 25) resting off-center inside the bright bowl ellipse.
    post_washed = pre_white.copy()
    post_washed[325:345, 360:380] = (195, 180, 175)  # 400 px, diff > 55, S ~ 26
    res_washed = verify_task_done_local(
        post_washed,
        pointer=FakeBrightBowlPtr(),  # type: ignore[arg-type]
        save_dir=tmp_path,
        pre_rgb=pre_white,
    )
    assert res_washed["cube_in_bowl"] is True
    assert res_washed["success"] is True


def test_locate_falls_back_to_ovd_when_cpg_returns_full_frame(tmp_path: Path) -> None:
    class FakeCupOvdPtr:
        model_id = "mock-florence"
        device = type("Dev", (), {"type": "cpu"})()

        def locate(
            self,
            _rgb: np.ndarray,
            phrase: str,
            *,
            task_prompt: str | None = None,
        ) -> list[PointDetection]:
            if phrase == "cup":
                if task_prompt == "<OPEN_VOCABULARY_DETECTION>":
                    return [
                        PointDetection("cup", 98.0, 221.0, 98.0 / 640.0, 221.0 / 480.0, (0.0, 133.0, 196.0, 309.0)),
                        PointDetection("cup", 392.0, 344.5, 392.0 / 640.0, 344.5 / 480.0, (326.0, 262.0, 458.0, 427.0)),
                    ]
                # CPG returns full frame (0, 0, 639, 479)
                return [
                    PointDetection("coffee", 319.5, 239.5, 0.5, 0.5, (0.0, 0.0, 639.0, 479.0)),
                ]
            if phrase == "cube":
                return [
                    PointDetection("cube", 328.0, 138.0, 328.0 / 640.0, 138.0 / 480.0, (310.0, 120.0, 346.0, 156.0)),
                ]
            return []

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    det = locate_pick_place_local(
        img,
        pick_phrase="cube",
        place_phrase="cup",
        pointer=FakeCupOvdPtr(),  # type: ignore[arg-type]
        save_dir=tmp_path,
    )
    assert det.pick_uv == (328, 138)
    assert det.place_uv == (392, 344)


def test_estimate_container_height_from_wrist_3d_table_plane() -> None:
    class FakeStackedPtr:
        def locate(self, rgb_uint8: np.ndarray, _phrase: str, **_kw: object) -> list[PointDetection]:
            tag = int(rgb_uint8[0, 0, 0])
            if tag == 10:
                return [
                    PointDetection("bowl", 522.0, 189.0, 522.0 / 640.0, 189.0 / 480.0, (405.0, 0.0, 639.0, 378.0))
                ]
            return [
                PointDetection("bowl", 424.0, 353.0, 424.0 / 640.0, 353.0 / 480.0, (350.0, 290.0, 498.0, 416.0))
            ]

    base_img = np.full((480, 640, 3), 10, dtype=np.uint8)
    wrist_img = np.full((480, 640, 3), 20, dtype=np.uint8)

    # Synthesize tilted wrist D405 plane: ny*Y + nz*Z = h_cam - height_mm
    h, w = 480, 640
    fy, cy = D405_FOCAL_PX_640, 240.0
    ny, nz, h_cam = 0.948, 0.317, 312.6
    vv = np.arange(h, dtype=np.float64)[:, None]
    denom = ny * ((vv - cy) / fy) + nz
    denom = np.maximum(denom, 0.15)
    z_table = np.broadcast_to(h_cam / denom, (h, w)).copy()
    # Elevated bowl in bbox [350..498, 290..416] with rim at 155 mm above table.
    z_elev = (h_cam - 155.0) / denom
    z_table[290:416, 350:498] = z_elev[290:416]
    depth_u16 = np.clip(np.round(z_table), 120.0, 900.0).astype(np.uint16)

    est = estimate_container_height_local(
        base_img,
        wrist_rgb=wrist_img,
        wrist_depth_mm=depth_u16,
        place_phrase="bowl",
        pointer=FakeStackedPtr(),  # type: ignore[arg-type]
        expected_u_px=555.0,
        v_table_px=314.8,
        dv_dz_px_per_mm=2.358,
        overhead_diam_mm=120.0,
    )
    assert est.detected is True
    assert est.clipped_top is True
    assert est.source == "base+wrist_rest"
    assert 140.0 <= est.rim_height_mm <= 170.0


def test_verify_rejects_displaced_empty_bowl(tmp_path: Path) -> None:
    class FakeDisplacedBowlPtr:
        model_id = "mock-florence"

        def locate(self, _rgb: np.ndarray, phrase: str, **_kw: object) -> list[PointDetection]:
            if phrase == "bowl":
                return [
                    PointDetection(
                        "bowl",
                        268.0,
                        418.0,
                        268.0 / 640.0,
                        418.0 / 480.0,
                        (208.0, 357.0, 328.0, 479.0),
                    )
                ]
            return []

    # Low-saturation tan wood background (S ~ 54 <= 65) with neutral gray bowl displaced by 120 px.
    pre_img = np.full((480, 640, 3), (170, 152, 134), dtype=np.uint8)
    pre_img[272:392, 292:412] = (120, 120, 120)

    post_img = np.full((480, 640, 3), (170, 152, 134), dtype=np.uint8)
    post_img[357:479, 208:328] = (120, 120, 120)

    res = verify_task_done_local(
        post_img,
        pointer=FakeDisplacedBowlPtr(),  # type: ignore[arg-type]
        save_dir=tmp_path,
        pre_rgb=pre_img,
        pre_place_uv=(352.0, 332.0),
    )
    assert res["success"] is False
    assert res["cube_in_bowl"] is False
    assert res["bowl_empty"] is True
    assert "place_shift=" in res["reason"]


def test_multicam_object_height_fuses_base_depth_and_rejects_wrist_finger() -> None:
    class FakeMulticamPtr:
        def locate(self, rgb_uint8: np.ndarray, phrase: str, **_kw: object) -> list[PointDetection]:
            tag = int(rgb_uint8[0, 0, 0])
            if tag == 10:  # base camera
                if phrase == "cube":
                    return [
                        PointDetection("cube", 63.0, 260.0, 63.0 / 640.0, 260.0 / 480.0, (0.0, 173.0, 126.0, 349.0)),
                    ]
                if phrase == "bowl":
                    return [
                        PointDetection("bowl", 520.0, 189.0, 520.0 / 640.0, 189.0 / 480.0, (402.0, 0.0, 639.0, 378.0)),
                    ]
            else:  # wrist camera
                if phrase == "cube":
                    # Bogus detection on the close orange/black gripper finger (depth ~ 115mm < 185mm)
                    return [
                        PointDetection("cube", 180.0, 405.0, 180.0 / 640.0, 405.0 / 480.0, (115.0, 340.0, 245.0, 470.0)),
                    ]
                if phrase == "bowl":
                    return [
                        PointDetection("bowl", 418.0, 353.0, 418.0 / 640.0, 353.0 / 480.0, (345.0, 290.0, 492.0, 416.0)),
                    ]
            return []

    base_img = np.full((480, 640, 3), 10, dtype=np.uint8)
    wrist_img = np.full((480, 640, 3), 20, dtype=np.uint8)

    h, w = 480, 640
    f = D405_FOCAL_PX_640
    vv, uu = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")

    # Synthesize base depth: plane ny*Y + nz*Z = h_cam (h_cam=45mm, ny=0.996, nz=0.085)
    b_ny, b_nz, b_h = 0.996, 0.085, 45.0
    b_denom = np.maximum(b_ny * ((vv - 240.0) / f) + b_nz, 0.12)
    b_z = b_h / b_denom
    b_z[b_z > 520.0] = 520.0
    # Cube on pedestal top band (55mm tall above table at bbox [0..126, 173..260])
    # Wait: top of cube at height 55mm gives ny*Y + nz*Z = 45 - 55 = -10mm -> at Y < 0 (above camera horizon y < 240), Z = (-10 - ny*(y/f)*Z) -> solve Z = (b_h - 55) / b_denom?
    # Note: for y < 240, b_ny * ((v-240)/f) is negative! So when target h > b_h (55 > 45), b_h - 55 < 0 and numerator/denom both < 0 -> valid positive Z!
    # Put cube foreground directly around Z=150mm at true height 55mm:
    # From b_h - (b_ny * (v-240)/f * z + b_nz * z) = 55 => z = (b_h - 55) / (b_ny * (v-240)/f + b_nz)
    cube_denom = b_ny * ((vv - 240.0) / f) + b_nz
    cube_z = np.where(cube_denom < -0.02, (b_h - 55.0) / cube_denom, 150.0)
    b_z[173:240, 0:126] = np.clip(cube_z[173:240, 0:126], 110.0, 220.0)
    # Clipped foreground bowl on the right of base view (d ~ 125mm)
    b_z[0:378, 402:639] = 125.0
    base_depth_u16 = np.clip(np.round(b_z), 70.0, 600.0).astype(np.uint16)

    # Synthesize wrist depth: plane h_cam=330mm, gripper finger at d=115mm, stacked bowl rim 162mm at [345..492, 290..416]
    w_ny, w_nz, w_h = 0.946, 0.324, 330.0
    w_denom = np.maximum(w_ny * ((vv - 240.0) / f) + w_nz, 0.15)
    w_z = w_h / w_denom
    w_z[340:470, 115:245] = 115.0  # Gripper finger (must be rejected!)
    w_z[290:416, 345:492] = (w_h - 162.0) / w_denom[290:416, 345:492]
    wrist_depth_u16 = np.clip(np.round(w_z), 80.0, 850.0).astype(np.uint16)

    ptr = FakeMulticamPtr()
    cube_est = estimate_object_height_multicam_local(
        "cube",
        overhead_uv=(332.0, 124.0),
        base_rgb=base_img,
        base_depth_mm=base_depth_u16,
        base_expected_u_px=0.0,
        base_v_table_px=335.0,
        base_dv_dz_px_per_mm=2.99,
        wrist_rgb=wrist_img,
        wrist_depth_mm=wrist_depth_u16,
        wrist_expected_u_px=260.0,
        pointer=ptr,  # type: ignore[arg-type]
        prefer_top_small_box=True,
    )
    assert cube_est.detected is True
    assert cube_est.wrist_depth_mm is None  # Gripper finger at d=115mm was rejected!
    assert cube_est.base_depth_mm is not None and 50.0 <= cube_est.base_depth_mm <= 60.0
    assert 50.0 <= cube_est.height_mm <= 60.0

    bowl_est = estimate_object_height_multicam_local(
        "bowl",
        overhead_uv=(356.0, 328.0),
        base_rgb=base_img,
        base_depth_mm=base_depth_u16,
        base_expected_u_px=588.0,
        base_v_table_px=327.0,
        base_dv_dz_px_per_mm=2.67,
        wrist_rgb=wrist_img,
        wrist_depth_mm=wrist_depth_u16,
        wrist_expected_u_px=515.0,
        pointer=ptr,  # type: ignore[arg-type]
        prefer_top_small_box=False,
        pinhole_only_wrist_container=True,
    )
    assert bowl_est.detected is True
    assert bowl_est.base_clipped_top is True
    assert bowl_est.wrist_depth_mm is not None and 154.0 <= bowl_est.wrist_depth_mm <= 170.0
    assert 154.0 <= bowl_est.height_mm <= 170.0


def test_locate_disambiguates_cube_from_separate_pink_box(tmp_path: Path) -> None:
    class FakePropsPtr:
        model_id = "mock-florence"
        device = type("Dev", (), {"type": "cpu"})()

        def locate(self, _rgb: np.ndarray, phrase: str, **_kw: object) -> list[PointDetection]:
            if phrase == "cube":
                return [
                    PointDetection("cube", 352.5, 108.0, 352.5 / 640.0, 108.0 / 480.0, (328.0, 81.0, 377.0, 135.0)),
                    PointDetection("cube", 384.0, 204.0, 384.0 / 640.0, 204.0 / 480.0, (367.0, 185.0, 401.0, 223.0)),
                ]
            if phrase == "pink box":
                return [
                    PointDetection("pink box", 352.0, 107.5, 352.0 / 640.0, 107.5 / 480.0, (327.0, 80.0, 377.0, 135.0)),
                ]
            if phrase == "bowl":
                return [
                    PointDetection("bowl", 359.5, 358.5, 359.5 / 640.0, 358.5 / 480.0, (299.0, 297.0, 420.0, 420.0)),
                ]
            return []

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    det = locate_pick_place_local(img, pointer=FakePropsPtr(), save_dir=tmp_path)  # type: ignore[arg-type]
    assert det.pick_uv == (384, 204)
    assert det.place_uv == (360, 358)


def test_verify_rejects_empty_bowl_with_exposure_shift_and_cube_outside(tmp_path: Path) -> None:
    class FakeOutsideCubePtr:
        model_id = "mock-florence"

        def locate(self, _rgb: np.ndarray, phrase: str, **_kw: object) -> list[PointDetection]:
            if phrase == "bowl":
                return [
                    PointDetection("bowl", 357.0, 283.0, 357.0 / 640.0, 283.0 / 480.0, (296.0, 222.0, 418.0, 344.0))
                ]
            if phrase == "cube":
                return [
                    PointDetection("cube", 375.5, 114.5, 375.5 / 640.0, 114.5 / 480.0, (356.0, 93.0, 395.0, 136.0))
                ]
            return []

    class FakeNoCubePtr(FakeOutsideCubePtr):
        def locate(self, _rgb: np.ndarray, phrase: str, **_kw: object) -> list[PointDetection]:
            if phrase == "cube":
                return []
            return super().locate(_rgb, phrase, **_kw)

    pre_rgb = np.full((480, 640, 3), 150, dtype=np.uint8)
    post_shifted = np.full((480, 640, 3), 180, dtype=np.uint8)

    res_outside = verify_task_done_local(
        post_shifted,
        pointer=FakeOutsideCubePtr(),  # type: ignore[arg-type]
        save_dir=tmp_path,
        pre_rgb=pre_rgb,
    )
    assert res_outside["cube_in_bowl"] is False
    assert res_outside["success"] is False

    res_no_cube = verify_task_done_local(
        post_shifted,
        pointer=FakeNoCubePtr(),  # type: ignore[arg-type]
        save_dir=tmp_path,
        pre_rgb=pre_rgb,
    )
    assert res_no_cube["cube_in_bowl"] is False
    assert res_no_cube["success"] is False


def test_verify_rejects_empty_transparent_glass_with_wood_grain_and_cube_outside(tmp_path: Path) -> None:
    class FakeGlassOutsideCubePtr:
        model_id = "mock-florence"

        def locate(self, _rgb: np.ndarray, phrase: str, **_kw: object) -> list[PointDetection]:
            if phrase in ("transparent glass", "glass", "bowl"):
                return [
                    PointDetection(phrase, 320.0, 260.0, 320.0 / 640.0, 260.0 / 480.0, (265.0, 200.0, 375.0, 320.0))
                ]
            if phrase == "cube":
                return [
                    PointDetection("cube", 520.0, 120.0, 520.0 / 640.0, 120.0 / 480.0, (500.0, 100.0, 540.0, 140.0))
                ]
            return []

    # Neutral pre-table background inside transparent glass
    pre_rgb = np.full((480, 640, 3), 140, dtype=np.uint8)
    # Slight warm wood-grain illumination bump (<25 RGB change -> changed_px_strong == 0, yet HSV S > 65 -> post_colorful > 20)
    post_wood_flicker = np.full((480, 640, 3), 140, dtype=np.uint8)
    post_wood_flicker[235:285, 295:345] = np.array([158, 138, 105], dtype=np.uint8)

    res = verify_task_done_local(
        post_wood_flicker,
        place_phrase="transparent glass",
        pointer=FakeGlassOutsideCubePtr(),  # type: ignore[arg-type]
        save_dir=tmp_path,
        pre_rgb=pre_rgb,
    )
    assert res["cube_in_bowl"] is False
    assert res["success"] is False


def test_inspect_wrist_hover_rejects_gripper_finger_and_picks_real_cube() -> None:
    class FakeFingerAndCubePtr:
        def __init__(self, dets: list[PointDetection]) -> None:
            self._dets = dets

        def locate(self, _rgb: np.ndarray, _phrase: str) -> list[PointDetection]:
            return list(self._dets)

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full((480, 640), 220, dtype=np.uint16)
    depth[355:479, 130:233] = 112  # left gripper finger close to camera (<140mm)
    depth[345:435, 535:629] = 188  # real cube farther down on table

    finger_det = PointDetection("cube", 181.5, 417.0, 181.5 / 640.0, 417.0 / 480.0, (130.0, 355.0, 233.0, 479.0))
    cube_det = PointDetection("cube", 582.0, 390.0, 582.0 / 640.0, 390.0 / 480.0, (535.0, 345.0, 629.0, 435.0))

    obs_both = inspect_wrist_hover_local(
        img,
        depth,
        pointer=FakeFingerAndCubePtr([finger_det, cube_det]),  # type: ignore[arg-type]
        gap_x_px=352.0,
    )
    assert obs_both.detected is True
    assert obs_both.cx_px == pytest.approx(582.0)

    obs_only_finger = inspect_wrist_hover_local(
        img,
        depth,
        pointer=FakeFingerAndCubePtr([finger_det]),  # type: ignore[arg-type]
        gap_x_px=352.0,
    )
    assert obs_only_finger.detected is False

    corner_glitch_det = PointDetection("cube", 42.0, 446.5, 42.0 / 640.0, 446.5 / 480.0, (10.0, 415.0, 74.0, 478.0))
    obs_corner_glitch = inspect_wrist_hover_local(
        img,
        depth,
        pointer=FakeFingerAndCubePtr([corner_glitch_det]),  # type: ignore[arg-type]
        gap_x_px=352.0,
    )
    assert obs_corner_glitch.detected is False
