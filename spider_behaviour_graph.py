# === HACK TO STOP ROBOHAT FROM CRASHING THE CAMERA ===
import sys
from unittest.mock import MagicMock
sys.modules['libcamera'] = MagicMock()

import os
import csv
import time
import math
import numpy as np
import cv2
import torch
from torch import nn

try:
    from robohatlib.Robohat import Robohat
    from testlib import TestConfig
except ImportError:
    print("CRITICAL ERROR: Failed to import Robohatlib or TestConfig. Run this inside the robohat folder.")
    raise


# ============================================================================ #
# 1. NEURAL NETWORK ARCHITECTURE
# ============================================================================ #
class Network(nn.Module):
    def __init__(self, input_size: int, output_size: int, hidden_size: int) -> None:
        super(Network, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, output_size)

        self.hidden_activation = nn.ELU()
        self.output_activation = nn.Tanh()

        for param in self.parameters():
            param.requires_grad = False

    @torch.inference_mode()
    def forward(self, state):
        x = torch.Tensor(state)
        x = self.hidden_activation(self.fc1(x))
        x = self.hidden_activation(self.fc2(x))
        x = self.output_activation(self.fc4(x)) * (math.pi / 2)
        return x.detach().numpy()


@torch.no_grad()
def fill_parameters(net: nn.Module, vector: torch.Tensor):
    address = 0
    for p in net.parameters():
        d = p.data.view(-1)
        n = len(d)
        d[:] = torch.as_tensor(vector[address: address + n], device=d.device)
        address += n


# ============================================================================ #
# 2. VISION PROCESSING
# ============================================================================ #
def isolate_orange(frame):
    frame = cv2.medianBlur(frame, 3)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # OLD: [0, 40, 40] to [50, 255, 255] (Too wide, picks up skin and grey)
    # NEW: Narrower range. 
    # Hue 0-20 is pure orange. 
    # Saturation > 80 ignores grey/skin (which is usually desaturated).
    # Value > 80 ensures we only see bright, lit objects.
    lower_orange = np.array([0, 130, 120])
    upper_orange = np.array([15, 255, 255])
    
    return cv2.inRange(hsv, lower_orange, upper_orange)


def analyze_sections(orange_mask):
    sections = np.array_split(orange_mask, 3, axis=1)

    def get_orange_percentage(section):
        total_pixels = section.size
        if total_pixels == 0:
            return 0.0
        return cv2.countNonZero(section) / total_pixels

    return [
        get_orange_percentage(sections[0]),
        get_orange_percentage(sections[1]),
        get_orange_percentage(sections[2]),
    ]


# ============================================================================ #
# 3. STATE BUILDERS
# ============================================================================ #
def build_physical_input(time_sec, vision_inputs, last_actions, mode):
    robot_state = np.concatenate([np.zeros(3), last_actions])
    phase_inputs = [2 * np.sin(time_sec * 2.0 * np.pi), 2 * np.cos(time_sec * 2.0 * np.pi)]
    aux = [0.0, -1.0] if mode == "SEARCH" else [0.0, 0.0]
    return np.concatenate([robot_state, vision_inputs, phase_inputs, aux]).astype(np.float32)


def corrected_servo_degrees(commands_rad: np.ndarray):
    inversion_mask = np.array([1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    corrected_command = commands_rad * inversion_mask
    angle_deg = 90.0 + np.degrees(corrected_command)
    safe_angle = np.clip(angle_deg, 20.0, 160.0)
    return safe_angle


def send_to_servos(robohat: Robohat, commands_rad: np.ndarray):
    safe_angles = corrected_servo_degrees(commands_rad)
    for pin_id, angle_deg in enumerate(safe_angles):
        robohat.set_servo_single_angle(pin_id, float(angle_deg))


# ============================================================================ #
# 4. CSV LOGGER
# ============================================================================ #
def create_logger(csv_path):
    f = open(csv_path, "w", newline="")
    writer = csv.writer(f)
    writer.writerow([
        "t", "fsm_state", "fsm_state_num", "left_orange", "center_orange", 
        "right_orange", "total_orange", "phase_sin", "phase_cos",
        "cmd_rad_0", "cmd_rad_1", "cmd_rad_2", "cmd_rad_3",
        "cmd_rad_4", "cmd_rad_5", "cmd_rad_6", "cmd_rad_7",
        "servo_deg_0", "servo_deg_1", "servo_deg_2", "servo_deg_3",
        "servo_deg_4", "servo_deg_5", "servo_deg_6", "servo_deg_7",
        "delta_cmd_abs_sum", "delta_servo_abs_sum", "battery_voltage" # <--- ADDED
    ])
    return f, writer

# ============================================================================ #
# 5. MAIN
# ============================================================================ #
def main():
    print("======================================")
    print("STARTING PYTORCH AI - SIM TO REAL")
    print("======================================")

    print("Connecting to Robohat hardware...")
    robohat = Robohat(
        TestConfig.SERVOASSEMBLY_1_CONFIG,
        TestConfig.SERVOASSEMBLY_2_CONFIG,
        TestConfig.TOPBOARD_ID_SWITCH
    )
    robohat.init(
        TestConfig.SERVOBOARD_1_DATAS_LIST,
        TestConfig.SERVOBOARD_2_DATAS_LIST
    )

    robohat.do_buzzer_beep()
    robohat.start_servo_drivers()
    robohat.set_servo_direct_mode(True)

    print("Standing up to neutral...")
    send_to_servos(robohat, np.zeros(8, dtype=np.float32))
    time.sleep(2.0)

    print("Waking up Pi Camera...")
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

    print("Letting the sensor adjust to the light...")
    time.sleep(2.0)

    if not cap.isOpened():
        print("WARNING: Cannot open camera! Vision will be blind.")
    else:
        print("Flushing the dark startup buffer...")
        for _ in range(30):
            cap.read()

    print("Loading PyTorch Neural Networks...")
    networks = {
        "SEARCH": Network(18, 8, 32),
        "APPROACH": Network(18, 8, 32)
    }

    try:
        w_search = np.load("best_weights_search.npy")
        w_approach = np.load("best_weights_approach.npy")
        fill_parameters(networks["SEARCH"], torch.tensor(w_search, dtype=torch.float32))
        fill_parameters(networks["APPROACH"], torch.tensor(w_approach, dtype=torch.float32))
        print("AI Weights loaded successfully.")
    except Exception as e:
        print(f"CRITICAL ERROR loading .npy files: {e}")
        return

    log_name = f"robot_log_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log_file, log_writer = create_logger(log_name)
    print(f"Logging to: {log_name}")

    print("\nAI is now alive. Show it an Orange target! Press CTRL+C to stop.")
    start_time = time.time()
    last_actions = np.zeros(8, dtype=np.float32)
    last_servo_deg = corrected_servo_degrees(last_actions)
    fsm_state = "SEARCH"

    try:
        while True:
            vision_inputs = [0.0, 0.0, 0.0]
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    small_frame = cv2.resize(frame, (32, 24), interpolation=cv2.INTER_NEAREST)
                    mask = isolate_orange(small_frame)
                    vision_inputs = analyze_sections(mask)

            left, center, right = vision_inputs
            total_orange = float(sum(vision_inputs))

            if fsm_state == "SEARCH":
                if total_orange > 0.008 or center > 0.005:
                    fsm_state = "APPROACH"
            elif fsm_state == "APPROACH":
                if total_orange < 0.003 and center < 0.002:
                    fsm_state = "SEARCH"

            print(
                f"Vision [L, C, R]: {left:.3f}, {center:.3f}, {right:.3f} | "
                f"Total: {total_orange:.3f} | State: {fsm_state}"
            )

            t = time.time() - start_time
            state_input = build_physical_input(t, vision_inputs, last_actions, fsm_state)
            current_action = networks[fsm_state].forward(state_input)

            # This dampens the sudden motor spikes that cause power failures
            current_action = 0.9 * last_actions + 0.1 * current_action
            current_servo_deg = corrected_servo_degrees(current_action)

            delta_cmd_abs_sum = float(np.sum(np.abs(current_action - last_actions)))
            delta_servo_abs_sum = float(np.sum(np.abs(current_servo_deg - last_servo_deg)))

            send_to_servos(robohat, current_action)

            phase_sin = 2 * np.sin(t * 2.0 * np.pi)
            phase_cos = 2 * np.cos(t * 2.0 * np.pi)

            try:
                current_voltage = robohat.get_topboard_adc().get_voltage_of_battery()
            except:
                current_voltage = 0.0 # Default if the call fails

            row = [
            t, fsm_state, 0 if fsm_state == "SEARCH" else 1,
            left, center, right, total_orange, phase_sin, phase_cos,
            *current_action.tolist(),
            *current_servo_deg.tolist(),
            delta_cmd_abs_sum, delta_servo_abs_sum,
            current_voltage # <--- Replace 0.0 with this variable
            ]

            log_writer.writerow(row)
            log_file.flush()

            last_actions = current_action
            last_servo_deg = current_servo_deg

            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[!] Force Quit detected (CTRL+C).")

    finally:
        print("Relaxing servos and powering down...")
        if cap.isOpened():
            cap.release()

        send_to_servos(robohat, np.zeros(8, dtype=np.float32))
        time.sleep(0.5)

        robohat.stop_servo_drivers()
        robohat.exit_program()

        log_file.close()
        print("Spider powered down safely.")


if __name__ == "__main__":
    main()