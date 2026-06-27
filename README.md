# robohat-kamil-spider

This repository contains the code used to run the physical Spider robot on the RoboHat-compatible Raspberry Pi setup.

## Physical setup

To run the physical Spider robot:

1. Flash or prepare the SD card with the required RoboHat repository and dependencies.
2. Insert the SD card into the Raspberry Pi mounted on the robot.
3. Power on the robot and connect to the Raspberry Pi over SSH using its IP address.
4. Navigate to the RoboHat project folder.
5. Run the physical control script.

## SSH access

Use SSH to connect to the Raspberry Pi:

```bash
ssh robohat@<RASPBERRY_PI_IP>
```

Replace `<RASPBERRY_PI_IP>` with the actual IP address of the robot.

## Run command

After connecting, run:

```bash
cd /home/robohat/robohat/
libcamerify python3 spider_behaviour_graph.py
```

## Notes

- The script `spider_behaviour_graph.py` starts the physical Spider robot behavior.
- `libcamerify` is used so the camera can be accessed correctly from the Python script.
- Make sure the RoboHat environment, camera access, and servo connections are set up before running the script.

## Repository purpose

This repository is intended for the hardware-side execution of the Spider robot experiments. The physical experiments were run on a RoboHat-compatible setup on the Raspberry Pi.

