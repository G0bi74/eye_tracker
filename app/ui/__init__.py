"""Modular PySide6 UI package for Beam Eye Tracker."""

from app.ui.calibration_wizard import (
    CalibrationWizard,
    GazeDotCanvas,
    calibration_accuracy_pct,
    calibration_model_label,
    calibration_quality_label,
)
from app.ui.curve_editor import ResponseCurveEditorWidget
from app.ui.gaze_overlay import GazeOverlayWindow
from app.ui.main_window import BeamEyeTrackerApp
from app.ui.smart_blur_overlay import SmartBlurOverlayWindow
from app.ui.widgets import HeadOrientationGizmo, VideoPreviewWidget

__all__ = [
    "BeamEyeTrackerApp",
    "CalibrationWizard",
    "GazeDotCanvas",
    "GazeOverlayWindow",
    "HeadOrientationGizmo",
    "ResponseCurveEditorWidget",
    "SmartBlurOverlayWindow",
    "VideoPreviewWidget",
    "calibration_accuracy_pct",
    "calibration_model_label",
    "calibration_quality_label",
]
