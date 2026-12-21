# Beam Eye Tracker - Mechanics & Parameters Specification

This document formalizes the parameters, algorithms, protocols, configuration values, and native functions extracted and decompiled from `BeamEyeTracker.exe` (PE 64-bit, SHA256: `bde5c2e84014398b8e0079d553e386f1935bdc882e2d9874f16a77cd799aa7ea`).

---

## 1. Decompiled Engine & Native Function Architecture

The executable combines a native PE bootloader, a Nuitka-compiled Python 3.12 runtime, and Qt6 (PySide6) GUI framework. The following functions were decompiled via Ghidra in Deep Mode:

### `0x145055310`: PE Executable Entry Point (`entry`)
- **Address**: `0x145055310`
- **Role**: Program entry point.
- **Decompilation Analysis**:
  ```c
  void entry(void) {
    FUN_1450553d0();
    ExitProcess(0);
  }
  ```
- **Behavior**: Calls the runtime loader `FUN_1450553d0` and terminates cleanly upon exit.

### `0x1450553d0`: Bootloader & Embedded Payload Unpacker
- **Address**: `0x1450553d0`
- **Role**: Memory decryption and runtime initialization.
- **Decompilation Analysis**:
  - Validates PE signature (`0x5A4D` for 'MZ' and `0x4550` for 'PE').
  - Resolves `kernel32.dll` dynamically.
  - Decrypts the embedded Python runtime payload using an XOR key loop:
    ```c
    *local_b30 = *local_b30 ^ local_bf8;
    ```
  - Unpacks and prepares the Nuitka compiled Python environment.

### `0x140001000`: Runtime Module Initializer (`FUN_140001000`)
- **Address**: `0x140001000`
- **Role**: Nuitka Python 3.12 subsystem initialization.
- **Decompilation Analysis**:
  - Sets up `__nuitka_version__` sequence struct:
    ```c
    PyStructSequence_InitType(&DAT_144f4bc20, &PTR_s___nuitka_version___144f3a100);
    DAT_144f4b8a0 = PyStructSequence_New(&DAT_144f4bc20);
    ```
  - Initializes release version tuple `(4, 1, 3, "release", 0)` and binds to `__main__`.

### `0x1400013b0`: Compiled Method Dispatcher (`FUN_1400013b0`)
- **Address**: `0x1400013b0`
- **Role**: Type enforcement and dispatch for tracker class methods.
- **Decompilation Analysis**:
  - Performs runtime type checking:
    ```c
    iVar1 = PyObject_IsInstance(param_2, *(undefined8 *)(param_1 + 0x18));
    if (iVar1 < 1) {
      PyErr_Format(PyExc_TypeError, "unbound compiled_method %s%s must be called with %s instance as first argument", ...);
    }
    ```

### `0x140009370`: High-Frequency Frame Loop (`FUN_140009370`)
- **Address**: `0x140009370` (Size: 1586 bytes, 436 instructions)
- **Role**: Core tracking frame evaluation loop.
- **Decompilation Analysis**:
  - Evaluates video capture and tracker iterators.
  - Manages thread concurrency and GIL during AI inference:
    ```c
    PyEval_SaveThread();
    PyEval_AcquireThread(param_1);
    Py_MakePendingCalls();
    ```
  - Dispatches filtered 6DoF poses and eye gaze coordinates to listeners.

### `0x14000aa70`: Tracker Event & Signal Dispatcher (`FUN_14000aa70`)
- **Address**: `0x14000aa70` (Size: 676 bytes, 194 instructions)
- **Role**: Signal emitter forwarding tracking updates to the UI, OpenTrack UDP socket, and virtual joystick/FreeTrack drivers.

### `0x14000b440`: Parameter & Bound Validator (`FUN_14000b440`)
- **Address**: `0x14000b440` (Size: 444 bytes, 122 instructions)
- **Role**: Verifies parameter boundary constraints for sensitivities, deadzones, and filter coefficients.

### `0x14000b740`: 6DoF Data Unpacker & Normalizer (`FUN_14000b740`)
- **Address**: `0x14000b740` (Size: 3515 bytes, 941 instructions)
- **Role**: Unpacks coordinate tuples `(x, y, z, yaw, pitch, roll)` from AI estimator outputs and validates dimensionality against enums:
  ```c
  PyUnicode_FromFormat("not enough values to unpack (expected %d, got %d)", 2, ...);
  PyUnicode_FromFormat("too many values to unpack (expected %d)", 2);
  ```

---

## 2. Navigation & UI Structure

Located around string table `0x141f5d060` - `0x141f5d120`:
- **General Tab Group**:
  - `Tracker`: Primary tracking status, camera feed preview, face detection mesh (68 landmarks), calibration trigger.
  - `Camera`: Video input device selector, resolution, target FPS (30/60), camera position (`Top` or `Bottom` of screen), tilt angle (-30° to +30°).
  - `General`: Auto-start on system boot, minimize to system tray, language selection (English, German, French, etc.).
  - `Performance`: FPS cap (30/60/120), CPU threading mode (Eco, Balanced, Ultra), low latency mode.
  - `Hotkeys`: Re-center tracking key (F12), Pause/Resume tracking key (F11), Toggle Overlay key (F10).
- **Features Tab Group**:
  - `In-Game Camera`: Gaming profiles, 6DoF pitch/yaw/roll/x/y/z sensitivities, deadzones, non-linear response curves.
  - `Game Connection`: Output communication mode:
    - `Head Tracking Device Emulation` (FreeTrack 2.0 / NPClient64 TrackIR emulation)
    - `UDP over Network` (OpenTrack UDP protocol, default port 4242)
    - `Through OpenTrack Application`
  - `Gaze Overlay`: Screen bubble indicator, radius, RGB color, alpha transparency, smoothing.
  - `Productivity & Privacy`: Mouse gaze warp / jump across screens, touchpad warp, privacy screen blur/dimming when looking away.

---

## 3. Tracking & Filter Parameters

Extracted from `TrackerSettingsConfig` (`0x141f0e320`):
- `head_tracking_translation_beta`: `0.05` (1-Euro filter translation speed coefficient)
- `head_tracking_translation_fcmin`: `1.0` Hz (1-Euro filter minimum cutoff frequency for translation)
- `head_tracking_rotation_beta`: `0.08` (1-Euro filter rotation speed coefficient)
- `head_tracking_rotation_fcmin`: `1.2` Hz (1-Euro filter minimum cutoff frequency for rotation)
- `head_rotation_adaptive_exponent`: `1.5` (Adaptive steady filter exponent)
- `head_rotation_adaptive_importance`: `0.5` (Relative weight between responsiveness and stability)

### 1-Euro Filter Formula:
Given input signal $x$, sampling interval $dt$:
$$\hat{dx} = \frac{x - x_{prev}}{dt}$$
$$edx = \alpha(dt, f_{cutoff, d}) \cdot \hat{dx} + (1 - \alpha(dt, f_{cutoff, d})) \cdot edx_{prev}$$
$$f_{cutoff} = fc_{min} + \beta \cdot |edx|$$
$$\alpha(dt, f_{cutoff}) = \frac{1}{1 + \frac{1}{2 \pi \cdot f_{cutoff} \cdot dt}}$$
$$\hat{x} = \alpha(dt, f_{cutoff}) \cdot x + (1 - \alpha(dt, f_{cutoff})) \cdot \hat{x}_{prev}$$

---

## 4. In-Game Camera & Response Curves

Observed at `0x141ef3b90` - `0x141ef4350`:
- `DEFAULT_IMMERSIVE_CAMERA_BASIC_ENABLE_HEAD_TRACKING`: `true`
- `DEFAULT_IMMERSIVE_CAMERA_BASIC_ENABLE_EYE_TRACKING`: `true`
- `IMMERSIVE_CAMERA_BASIC_HEAD_TRACKING_SENSITIVITY`: `1.0` (range 0.1 - 3.0)
- `IMMERSIVE_CAMERA_BASIC_HEAD_TRACKING_RESPONSIVENESS`: `1.0` (range 0.1 - 2.5)
- `IMMERSIVE_CAMERA_BASIC_EYE_TRACKING_SENSITIVITY`: `0.75` (range 0.1 - 2.5)
- `IMMERSIVE_CAMERA_BASIC_EYE_TRACKING_RESPONSIVENESS`: `0.8` (range 0.1 - 2.5)
- `IMMERSIVE_CAMERA_ADVANCED_HEAD_YAW_MAX_OUTPUT`: `90.0` degrees
- `IMMERSIVE_CAMERA_ADVANCED_HEAD_PITCH_MAX_OUTPUT`: `60.0` degrees
- `IMMERSIVE_CAMERA_ADVANCED_HEAD_ROLL_MAX_OUTPUT`: `45.0` degrees
- `IMMERSIVE_CAMERA_ADVANCED_HEAD_ROTATION_DEADZONE`: `2.0` degrees
- `IMMERSIVE_CAMERA_ADVANCED_HEAD_ROTATION_EXPONENT_PERCENTAGE`: `1.4`

### Response Curve Equation:
$$v_{normalized} = \text{clamp}\left(\frac{|input| - deadzone}{max\_input - deadzone}, 0.0, 1.0\right)$$
$$output = \text{sign}(input) \cdot (v_{normalized})^{exponent} \cdot max\_output$$

---

## 5. Game Connection & OpenTrack UDP Protocol

Observed at `0x141f0fae0` & `0x141f034eb`:
- Default OpenTrack UDP Port: `4242` (Range: 1024 - 65535)
- Packet format: 48 bytes binary Little-Endian (6 x `f64` double precision):
  - `[0..8]`: X translation (cm)
  - `[8..16]`: Y translation (cm)
  - `[16..24]`: Z translation (cm)
  - `[24..32]`: Yaw rotation (degrees)
  - `[32..40]`: Pitch rotation (degrees)
  - `[40..48]`: Roll rotation (degrees)

---

## 6. Gaze Overlay Settings

Observed at `0x141f0cf50`:
- `gaze_overlay_for_streaming_enabled`: `true`
- `gaze_overlay_color_red`: `120` (0-255)
- `gaze_overlay_color_green`: `90` (0-255)
- `gaze_overlay_color_blue`: `230` (0-255) [Beam Purple signature hue `#785ae6`]
- `gaze_overlay_color_alpha`: `180` (0-255)
- `gaze_overlay_radius_percentage`: `45` px / screen %

---

## 7. Productivity & Privacy Settings

Observed at `0x141f0e020`:
- `mouse_jump_mode`: Enabled / Disabled
- `mouse_warp_on_touchpad_touch`: `true`
- `blur_intensity`: `70%`
- `dim_intensity`: `60%`
- `system_lock_timeout`: `120s`
