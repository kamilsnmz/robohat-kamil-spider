import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_fsm_and_vision(df, out_path="plot_fsm_vision.png"):
    fig, ax1 = plt.subplots(figsize=(12, 5))

    ax1.plot(df["t"], df["total_orange"], label="Total orange", linewidth=2)
    ax1.plot(df["t"], df["center_orange"], label="Center orange", linewidth=1.8, alpha=0.9)
    ax1.plot(df["t"], df["left_orange"], label="Left orange", linewidth=1.2, alpha=0.6)
    ax1.plot(df["t"], df["right_orange"], label="Right orange", linewidth=1.2, alpha=0.6)
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Orange pixel fraction")
    ax1.set_title("Target visibility and FSM state")
    ax1.grid(True, alpha=0.3)

    search_mask = df["fsm_state_num"] == 0
    approach_mask = df["fsm_state_num"] == 1

    ax1.fill_between(df["t"], 0, 1, where=search_mask,
                     transform=ax1.get_xaxis_transform(),
                     alpha=0.08, color="red", label="SEARCH")
    ax1.fill_between(df["t"], 0, 1, where=approach_mask,
                     transform=ax1.get_xaxis_transform(),
                     alpha=0.08, color="green", label="APPROACH")

    ax1.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_joint_angles(df, out_path="plot_joint_angles.png"):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(df["t"], df["servo_deg_0"], label="Leg1_Yaw")
    axes[0].plot(df["t"], df["servo_deg_1"], label="Leg1_Pitch")
    axes[0].set_ylabel("Angle [deg]")
    axes[0].set_title("Leg 1 servo commands over time")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for i in range(8):
        axes[1].plot(df["t"], df[f"servo_deg_{i}"], label=f"J{i}", linewidth=1.1)
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Angle [deg]")
    axes[1].set_title("All 8 servo commands")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(ncol=4, fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_effort(df, out_path="plot_effort.png"):
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(df["t"], df["delta_cmd_abs_sum"], label="Sum |Δcommand| [rad]", linewidth=1.8)
    ax.plot(df["t"], df["delta_servo_abs_sum"], label="Sum |Δservo angle| [deg]", linewidth=1.8, alpha=0.85)

    smooth = df["delta_servo_abs_sum"].rolling(window=10, min_periods=1).mean()
    ax.fill_between(df["t"], smooth, alpha=0.25, label="Smoothed servo effort")

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Mechanical effort proxy")
    ax.set_title("Mechanical effort over time")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    if len(sys.argv) < 2:
        # for x fill in the log number, e.g., recorded_run_1.csv
        print("Usage: python plot_robot_log.py recorded_run_x.csv")
        sys.exit(1)

    csv_path = sys.argv[1]
    df = pd.read_csv(csv_path)

    plot_fsm_and_vision(df)
    plot_joint_angles(df)
    plot_effort(df)

    print("Saved:")
    print(" - plot_fsm_vision.png")
    print(" - plot_joint_angles.png")
    print(" - plot_effort.png")


if __name__ == "__main__":
    main()