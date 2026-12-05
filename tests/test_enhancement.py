import cv2
import numpy as np
import pytest

from anpr.enhancement import enhance as E


def plate_img(brightness=200, text_col=20):
    img = np.full((40, 160, 3), brightness, np.uint8)
    cv2.putText(img, "AB12CDE", (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (text_col,) * 3, 2)
    return img


def test_sharpness_detects_motion_blur():
    img = plate_img()
    k = np.zeros((1, 15), np.float32)
    k[0, :] = 1 / 15  # horizontal motion blur
    blurred = cv2.filter2D(img, -1, k)
    assert E.sharpness(img) > 3 * E.sharpness(blurred)
    assert E.is_blurry(blurred, threshold=E.sharpness(img) / 2)
    assert not E.is_blurry(img, threshold=E.sharpness(img) / 2)


def test_gamma_brightens_and_darkens():
    img = np.full((10, 10), 64, np.uint8)
    assert E.apply_gamma(img, 0.5).mean() > 64
    assert E.apply_gamma(img, 2.0).mean() < 64
    g = E.auto_gamma(img, 0.5)
    assert abs(E.apply_gamma(img, g).mean() - 128) < 10


def test_clahe_increases_local_contrast_on_dark_crop():
    img = plate_img(brightness=40, text_col=20)
    out = E.clahe(img, 3.0)
    assert E.to_gray(out).std() > E.to_gray(img).std()


def test_night_detection_and_enhancement_brightens():
    dark = plate_img(brightness=35, text_col=10)
    assert E.is_night(dark)
    out, rep = E.enhance_plate(dark)
    assert rep.night
    assert E.mean_brightness(out) > E.mean_brightness(dark) + 30


def test_glare_reduction_reduces_saturated_area():
    img = plate_img()
    cv2.circle(img, (80, 20), 8, (255, 255, 255), -1)  # small specular highlight
    before = E.overexposed_ratio(img, 250)
    out = E.reduce_glare(img, 250)
    assert E.overexposed_ratio(out, 250) < before


def test_large_overexposure_is_compressed():
    img = np.full((40, 160, 3), 252, np.uint8)
    img[10:30, 20:140] = 150
    out = E.reduce_glare(img, 240)
    assert out.max() <= 255 and out.mean() < img.mean()


def test_denoise_reduces_noise():
    rng = np.random.default_rng(0)
    img = plate_img().astype(np.int16)
    noisy = np.clip(img + rng.normal(0, 25, img.shape), 0, 255).astype(np.uint8)
    out = E.denoise(noisy, 10)
    assert np.abs(out.astype(int) - img).mean() < np.abs(noisy.astype(int) - img).mean()


def test_enhance_plate_keeps_geometry_and_reports():
    img = plate_img()
    out, rep = E.enhance_plate(img)
    assert out.shape[1] / out.shape[0] == pytest.approx(img.shape[1] / img.shape[0], rel=0.05)
    assert rep.sharpness > 0 and not rep.night


def test_enhance_rejects_empty():
    with pytest.raises(ValueError):
        E.enhance_plate(np.zeros((0, 0, 3), np.uint8))


def test_best_frame_selector_prefers_sharp_and_confident():
    sharp = plate_img()
    blurred = cv2.GaussianBlur(sharp, (9, 9), 4)
    sel = E.BestFrameSelector(k=2)
    sel.offer(blurred, 0.9, {"i": 0})
    sel.offer(sharp, 0.9, {"i": 1})
    sel.offer(sharp, 0.2, {"i": 2})  # same image, poor detector confidence
    assert len(sel) == 2
    assert sel.best()[2]["i"] == 1


def test_frame_night_mode_only_for_dark_frames():
    bright = np.full((50, 50, 3), 150, np.uint8)
    assert E.enhance_frame_for_detection(bright) is bright
    dark = np.full((50, 50, 3), 20, np.uint8)
    assert E.enhance_frame_for_detection(dark).mean() > 20
