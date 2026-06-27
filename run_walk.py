import sys
import time
from robohatlib.Robohat import Robohat
from testlib import TestConfig
from testlib.Walk import Walk

def main():
    print("Initializing Robohat hardware layers...")

    # 1. Initialize the board connections (I2C, SPI, and pins)
    robohat = Robohat(TestConfig.SERVOASSEMBLY_1_CONFIG, TestConfig.SERVOASSEMBLY_2_CONFIG, TestConfig.TOPBOARD_ID_SWITCH)
    robohat.init(TestConfig.SERVOBOARD_1_DATAS_LIST, TestConfig.SERVOBOARD_2_DATAS_LIST)

    # 2. Sound the buzzer to let you know it successfully booted
    robohat.do_buzzer_beep()

    # 3. Spin up the hardware PWM controllers
    robohat.start_servo_drivers()
    print("Hardware ready! Starting walk routine in 2 seconds...")
    time.sleep(2)

    try:
        # 4. Fire up your Walk class instance
        movement = Walk(robohat)
        movement.start_walking()

    except KeyboardInterrupt:
        print("\nHalting robot safely...")
    finally:
        robohat.exit_program()

if __name__ == "__main__":
    main()
