"""!
The state machine that implements the logic.
"""
from PyQt5.QtCore import QThread, Qt, pyqtSignal, pyqtSlot, QTimer
import time
import numpy as np
import rclpy
import cv2
from collections import deque
from kinematics import IK_geometric

class StateMachine():
    """!
    @brief      This class describes a state machine.

                TODO: Add states and state functions to this class to implement all of the required logic for the armlab
    """

    def __init__(self, rxarm, camera):
        """!
        @brief      Constructs a new instance.

        @param      rxarm   The rxarm
        @param      planner  The planner
        @param      camera   The camera
        """
        self.rxarm = rxarm
        self.camera = camera
        self.status_message = "State: Idle"
        self.current_state = "idle"
        self.next_state = "idle"
        self.cycling_status = False
        self.waypoints = [
            [-np.pi/2,       -0.5,      -0.3,          0.0,        0.0],
            [0.75*-np.pi/2,   0.5,       0.3,     -np.pi/3,    np.pi/2],
            [0.5*-np.pi/2,   -0.5,      -0.3,      np.pi/2,        0.0],
            [0.25*-np.pi/2,   0.5,       0.3,     -np.pi/3,    np.pi/2],
            [0.0,             0.0,       0.0,          0.0,        0.0],
            [0.25*np.pi/2,   -0.5,      -0.3,          0.0,    np.pi/2],
            [0.5*np.pi/2,     0.5,       0.3,     -np.pi/3,        0.0],
            [0.75*np.pi/2,   -0.5,      -0.3,          0.0,    np.pi/2],
            [np.pi/2,         0.5,       0.3,     -np.pi/3,        0.0],
            [0.0,             0.0,       0.0,          0.0,        0.0]]
        self.taught_waypoints = []
        self.store = deque()


    def clearStore(self):
        self.store = deque()
        print(f"Store Cleared: {self.store}")

    def PixelToWorld(self, x, y):

        pixel = np.array([[x], [y], [1]])

        # world homogeneous coordinate
        world_h = np.linalg.inv(self.camera.H_matrix) @ pixel
        world_h /= world_h[2, 0] 
        u, v = int(world_h[0, 0]), int(world_h[1, 0])

        # bounds check
        if 0 <= v < self.camera.DepthFrameRaw.shape[0] and 0 <= u < self.camera.DepthFrameRaw.shape[1]:
            z_world = self.camera.DepthFrameRaw[v, u]

            if z_world == 0 or np.isnan(z_world):
                return

            # normalized image coordinate
            pixel_vec = np.array([[world_h[0, 0]], [world_h[1, 0]], [1]])
            cam_coords = np.linalg.inv(self.camera.intMat) @ pixel_vec
            cam_coords *= z_world

            world_coords = self.camera.extMat @ cam_coords + self.camera.d
            return world_coords


    def move_to_pose(self, pose):
        solutions = IK_geometric(pose)
        time.sleep(1)
        if solutions[1]:
            print(f'Performing: Beg Int Solution 1 - {solutions[1]}')
            self.rxarm.set_positions(solutions[1])
        # elif solutions[0]:
        #     print(f'Performing: Beg Int Solution 0 - {solutions[0]}')
        #     self.rxarm.set_positions(solutions[0])

    def task3(self):
        blocks = self.camera.block_detections
        large_drop_off = [200, 150]
        large_drops = 0

        for block in blocks:
            large_drops += 1
            drop_offset = large_drops * 40
            drop_x = large_drop_off[0]
            drop_y = large_drop_off[1]
            drop_z_above = drop_offset + 50
            drop_z = drop_offset

            world_coords = self.PixelToWorld(block['rect'][0][0], block['rect'][0][1])
            x_block, y_block = world_coords[0, 0], world_coords[1, 0]
            angle = block['angle']
            print(f"World coordinates of block: x={x_block:.2f}, y={y_block:.2f}, angle={angle:.2f}")

             # Go above block
            print("Moving above block...")
            self.move_to_pose((x_block, y_block, 115, angle, np.pi/2, -np.pi/2))
            time.sleep(2)

            # Go down to pick block
            print("Lowering to pick block...")
            self.move_to_pose((x_block, y_block, 30, angle, np.pi/2, -np.pi/2))
            time.sleep(2)

            # Grasp block
            print("Grasping block...")
            self.rxarm.gripper.grasp()
            self.rxarm.gripper_closed = True
            time.sleep(2)

            # Lift block
            print("Lifting block...")
            self.move_to_pose((x_block, y_block, 115, 0, np.pi/2, -np.pi/2))
            time.sleep(2)

            # Move above drop zone
            print(f"Moving above drop-off zone at x={drop_x}, z={drop_z_above}...")
            self.move_to_pose((drop_x, drop_y, drop_z_above, 0, np.pi/2, -np.pi/2))
            time.sleep(2)

            # Move down to place block
            print(f"Lowering block to drop height z={drop_z}...")
            self.move_to_pose((drop_x, drop_y, drop_z, 0, np.pi/2, -np.pi/2))
            time.sleep(2)

            # Release block
            print("Releasing block...")
            self.rxarm.gripper.release()
            self.rxarm.gripper_closed = False
            time.sleep(2)

            # Move back up
            print("Returning to above drop-off position...")
            self.move_to_pose((drop_x, drop_y, drop_z_above, 0, np.pi/2, -np.pi/2))
            time.sleep(2)


    def task1_level1(self):
        large_drop_off = [150, 1]
        small_drop_off = [-150, 1]
        colors = ['red', 'red2', 'orange', 'yellow', 'green', 'blue', 'purple']
        sizes = ['large', 'small']
        drop_off_small_1 = [1.63, .14, .44, 1.06, 1.68]
        drop_off_small_2 = [1.63, .115, 0.411, 25, 1.7]
        drop_off_small_3 = [1.63, 0, .365, 1.237, 1.7]

        blocks = self.camera.block_detections
        small_drops = 0
        large_drops = 0

        for size in sizes:
            for color in colors:
                item_name = size + ' ' + color
                for block in blocks:
                    if block['name'] == item_name:
                        print(f"\nFound block: {item_name}")

                        if size == 'small':
                            small_drops += 1
                            drop_offset = small_drops * 25
                            drop_x = small_drop_off[0]
                            drop_y = small_drop_off[1]
                            drop_z_above = drop_offset + 50
                            drop_z = drop_offset
                        else:
                            large_drops += 1
                            drop_offset = large_drops * 30
                            drop_x = large_drop_off[0]
                            drop_y = large_drop_off[1]
                            drop_z_above = drop_offset + 50
                            drop_z = drop_offset

                        world_coords = self.PixelToWorld(block['rect'][0][0], block['rect'][0][1])
                        x_block, y_block = world_coords[0, 0], world_coords[1, 0]
                        angle = block['angle']
                        print(f"World coordinates of block: x={x_block:.2f}, y={y_block:.2f}, angle={angle:.2f}")

                        # Go above block
                        print("Moving above block...")
                        self.move_to_pose((x_block, y_block, 115, angle, np.pi/2, -np.pi/2))
                        time.sleep(2)

                        # Go down to pick block
                        print("Lowering to pick block...")
                        self.move_to_pose((x_block, y_block, 20, angle, np.pi/2, -np.pi/2))
                        time.sleep(2)

                        # Grasp block
                        print("Grasping block...")
                        self.rxarm.gripper.grasp()
                        self.rxarm.gripper_closed = True
                        time.sleep(2)

                        # Lift block
                        print("Lifting block...")
                        self.move_to_pose((x_block, y_block, 115, 0, np.pi/2, -np.pi/2))
                        time.sleep(2)

                        # Move above drop zone
                        print(f"Moving above drop-off zone at x={drop_x}, z={drop_z_above}...")
                        self.move_to_pose((drop_x, drop_y, drop_z_above, 0, np.pi/2, -np.pi/2))
                        time.sleep(2)

                        # Move down to place block
                        print(f"Lowering block to drop height z={drop_z}...")
                        self.move_to_pose((drop_x, drop_y, drop_z, 0, np.pi/2, -np.pi/2))
                        time.sleep(2)

                        # Release block
                        print("Releasing block...")
                        self.rxarm.gripper.release()
                        self.rxarm.gripper_closed = False
                        time.sleep(2)

                        # Move back up
                        print("Returning to above drop-off position...")
                        self.move_to_pose((drop_x, drop_y, drop_z_above, 0, np.pi/2, -np.pi/2))
                        time.sleep(2)

            
    def task2(self):
        drop_positions = {
            'red': -125,
            'red2': -75,
            'orange': -25,
            'yellow': 25,
            'green': 75,
            'blue': 125,
            'purple': 175
        }

        for block in self.camera.block_detections:
            print(block['color'])
            world_coords = self.PixelToWorld(block['rect'][0][0], block['rect'][0][1])

            x_block, y_block = world_coords[0, 0], world_coords[1, 0]
            print(f'Block pick up location: {world_coords}')

            # Go above block
            self.move_to_pose((x_block, y_block, 115, block['angle'], np.pi/2, -np.pi/2))
            time.sleep(2)

            # Go down to pick block
            self.move_to_pose((x_block, y_block, 30, block['angle'], np.pi/2, -np.pi/2))
            time.sleep(2)
            self.rxarm.gripper.grasp()
            self.rxarm.gripper_closed = True
            time.sleep(2)

            # Lift block
            self.move_to_pose((x_block, y_block, 115, 0, np.pi/2, -np.pi/2))
            time.sleep(2)

            # Drop-off block
            color = block['color']
            if color in drop_positions:
                x_drop = drop_positions[color]
                y_drop = 200
                z_drop = 25

                print(f'Block drop off location (x position): {x_drop}')
                # Move above drop zone
                self.move_to_pose((x_drop, y_drop, z_drop + 50, np.pi/2, np.pi/2, -np.pi/2))
                time.sleep(2)

                # Move down to place
                self.move_to_pose((x_drop, y_drop, z_drop, np.pi/2, np.pi/2, -np.pi/2))
                time.sleep(2)
                self.rxarm.gripper.release()
                self.rxarm.gripper_closed = False
                time.sleep(2)

                # Move back up
                self.move_to_pose((x_drop, y_drop, z_drop + 50, np.pi/2, np.pi/2, -np.pi/2))
                time.sleep(2)

                


    def set_next_state(self, state):
        """!
        @brief      Sets the next state.

            This is in a different thread than run so we do nothing here and let run handle it on the next iteration.

        @param      state  a string representing the next state.
        """
        self.next_state = state

    def run(self):
        """!
        @brief      Run the logic for the next state

                    This is run in its own thread.

                    TODO: Add states and functions as needed.
        """

        # IMPORTANT: This function runs in a loop. If you make a new state, it will be run every iteration.
        #            The function (and the state functions within) will continuously be called until the state changes.

        if self.next_state == "initialize_rxarm":
            self.initialize_rxarm()

        if self.next_state == "idle":
            self.idle()

        if self.next_state == "estop":
            self.estop()

        if self.next_state == "execute":
            self.execute()

        if self.next_state == "calibrate":
            self.calibrate()

        if self.next_state == "detect":
            self.detect()

        if self.next_state == "manual":
            self.manual()


    """Functions run for each state"""

    def manual(self):
        """!
        @brief      Manually control the rxarm
        """
        self.status_message = "State: Manual - Use sliders to control arm"
        self.current_state = "manual"

    def idle(self):
        """!
        @brief      Do nothing
        """
        self.status_message = "State: Idle - Waiting for input"
        self.current_state = "idle"

    def estop(self):
        """!
        @brief      Emergency stop disable torque.
        """
        self.status_message = "EMERGENCY STOP - Check rxarm and restart program"
        self.current_state = "estop"
        self.rxarm.disable_torque()

    def execute(self):
        """!
        @brief      Go through all waypoints
        TODO: Implement this function to execute a waypoint plan
              Make sure you respect estop signal
        """
        self.status_message = "State: Execute - Executing motion plan"
        for waypoint in self.waypoints:
            print(f'Moving to position {waypoint}')
            self.rxarm.set_positions(waypoint)
            print(f'Resting for 3 seconds')
            time.sleep(3)
            print("Continue Path")
        self.next_state = "idle"
        print("Status switched to idle")

    def add_taught_waypoint(self):
        pos = self.rxarm.get_positions()
        print(f'Current Positions: {pos}')
        self.taught_waypoints.append(pos)
        print(f'New Taught Waypoints: {self.taught_waypoints}')

    def add_release_gripper_waypoint(self):
        self.rxarm.gripper.release()
        self.rxarm.gripper_closed = False
        self.taught_waypoints.append(0)
        print(f'New Taught Waypoints: {self.taught_waypoints}')

    def add_grasp_gripper_waypoint(self):
        self.rxarm.gripper.grasp()
        self.rxarm.gripper_closed = True
        self.taught_waypoints.append(1)
        print(f'New Taught Waypoints: {self.taught_waypoints}')

    def reset_taught_waypoints(self):
        self.taught_waypoints = []
        print(f'Reset Taught Waypoints: {self.taught_waypoints}')

    def repeat_taught_waypoints(self):
        self.initialize_rxarm()
        
        for waypoint in self.taught_waypoints:
            if not isinstance(waypoint, int):
                print(f'Moving to position {waypoint}')
                self.rxarm.set_positions(waypoint)
                print(f'Resting for 3 seconds')
            else:
                self.rxarm.gripper.grasp() if waypoint == 1 else self.rxarm.gripper.release()
                print('Changing gripper state')

            time.sleep(2)
            print("Continue Path")
        self.next_state = "idle"
        print("Status switched to idle")
        self.rxarm.sleep()

    def cycle_repeat_taught_waypoints(self):
        self.initialize_rxarm()
        while (True):
            for waypoint in self.taught_waypoints:
                if not isinstance(waypoint, int):
                    print(f'Moving to position {waypoint}')
                    self.rxarm.set_positions(waypoint)
                    print(f'Resting for 3 seconds')
                else:
                    self.rxarm.gripper.grasp() if waypoint == 1 else self.rxarm.gripper.release()
                    print('Changing gripper state')

                time.sleep(2)
                print("Continue Path")
        self.next_state = "idle"
        print("Status switched to idle")
        self.rxarm.sleep()

    def calibrate(self):
        """!
        @brief      Gets the user input to perform the calibration
        """
        self.current_state = "calibrate"
        self.next_state = "idle"

        """TODO Perform camera calibration routine here"""
        D = np.array([0.1656775176525116, -0.4904286861419678,
                    -0.003437934210523963, -6.432404916267842e-06,
                    0.44397300481796265], dtype=np.float32)

        intMat = np.array([[909.27049, 0.0, 681.75073],
                        [0.0, 908.549186, 413.363512],
                        [0.0, 0.0, 1.0]], dtype=np.float32)

        world_points_dict = {
            1: [-250, -25, 0],
            2: [250, -25, 0],
            3: [250, 275, 0],
            4: [-250, 275, 0]
        }

        image_points_dict = {}

        msg = self.camera.tag_detections

        for tag in msg.detections:
            tag_id = tag.id
            if tag_id in world_points_dict:
                image_points_dict[tag_id] = [tag.centre.x, tag.centre.y]

        world_points = []
        image_points = []

        for tag_id in range(1, 5):
            if tag_id in image_points_dict:
                world_points.append(world_points_dict[tag_id])
                image_points.append(image_points_dict[tag_id])

        world_points = np.array(world_points, dtype=np.float32)  # Shape: (N, 3)
        image_points = np.array(image_points, dtype=np.float32)  # Shape: (N, 2)

        _, rvec, tvec = cv2.solvePnP(
            world_points,
            image_points,
            intMat,
            D,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        R, _ = cv2.Rodrigues(rvec)

        extMat = R.T            # Transpose to get camera-to-world rotation
        d = - extMat @ tvec       # Transformed translation vector

        print("Rotation Matrix (R):\n", R)
        print("Translation Vector (t):\n", tvec)
        print("Camera Position in World Coordinates (d):\n", d)

        self.status_message = "Calibration - Completed Calibration"

        src_pts = []
        for tag in msg.detections:
            src_pts.append([tag.centre.x, tag.centre.y])

        src_pts = np.array(src_pts).reshape((4,2))
        cos_theta3_prime: 1.2476873984768835

        # destination points (4 corners) to apply homography transform to
        dest_pts = np.array([354, 540, 926, 540, 926, 225, 354, 225]).reshape((4, 2))

        H = cv2.findHomography(src_pts, dest_pts)[0]
        print(f'Homography Matrix: {H}')
        self.camera.H_matrix = H
        print("Homography:", H)
        # Homography Matrix: [[ 1.22797028e+00 -9.09642547e-02 -1.67557406e+02]
        # [ 1.14745566e-02  1.07696715e+00 -7.82828388e+01]
        # [ 1.69357755e-05 -1.30930170e-04  1.00000000e+00]]

        self.camera.extMat = extMat
        self.camera.R = R
        self.camera.d = d
        self.camera.distortion = D
        self.camera.tvec = tvec
        self.camera.intMat = intMat


        # # Draw green dots to represent the source points
        # for pt in src_pts:
        #     cv2.circle(image, tuple(pt), 5, (0, 255, 0), -1)

        # # Draw red dots to represent the destination points
        # for pt in dest_pts:
        #     cv2.circle(new_img, tuple(pt), 5, (0, 0, 255), -1)

    def readStore(self):
        if len(self.store) > 0:
            action = self.store.popleft()
            if action['type'] == 'point':
                pose = action['position'][0], action['position'][1], action['position'][2] + 100, 0, np.pi/2, -np.pi/2
                solutions = IK_geometric(pose)
                print(f'Performing: Beg Int Solution 1 - {solutions[1]}')
                self.rxarm.set_positions(solutions[1])
                time.sleep(2)

                pose = action['position'][0], action['position'][1], action['position'][2] + 20, 0, np.pi/2, -np.pi/2
                solutions = IK_geometric(pose)
                print(f'Performing: Solution 1 - {solutions[1]}')
                self.rxarm.set_positions(solutions[1])
                print('Releasing')
                time.sleep(2)

                self.rxarm.gripper.release()
                self.rxarm.gripper_closed = False
                pose = action['position'][0], action['position'][1], action['position'][2] + 100, 0, np.pi/2, -np.pi/2
                solutions = IK_geometric(pose)
                print(f'Performing: End Int Solution 1 - {solutions[1]}')
                self.rxarm.set_positions(solutions[1])
                time.sleep(2)

            elif action['type'] == 'block':
                pose = action['worldX'], action['worldY'], action['z'] + 100, action['angle'], np.pi/2, -np.pi/2
                solutions = IK_geometric(pose)
                print(f'Performing: Beg Int Solution 1 - {solutions[1]}')
                self.rxarm.set_positions(solutions[1])
                time.sleep(2)

                pose = action['worldX'], action['worldY'], action['z'] - 10, action['angle'], np.pi/2, -np.pi/2
                solutions = IK_geometric(pose)
                print(f'Performing: Solution 1 - {solutions[1]}')
                self.rxarm.set_positions(solutions[1])
                print('Grasping')
                time.sleep(2)
                self.rxarm.gripper.grasp()
                self.rxarm.gripper_closed = True
                pose = action['worldX'], action['worldY'], action['z'] + 100, action['angle'], np.pi/2, -np.pi/2
                solutions = IK_geometric(pose)
                print(f'Performing: End Int Solution 1 - {solutions[1]}')
                self.rxarm.set_positions(solutions[1])
                time.sleep(2)
        # else:
        #     self.rxarm.arm.go_to_home_pose()
    """ TODO """
    def detect(self):
        """!
        @brief      Detect the blocks
        """
        time.sleep(1)

    def initialize_rxarm(self):
        """!
        @brief      Initializes the rxarm.
        """
        self.current_state = "initialize_rxarm"
        self.status_message = "RXArm Initialized!"
        if not self.rxarm.initialize():
            print('Failed to initialize the rxarm')
            self.status_message = "State: Failed to initialize the rxarm!"
            time.sleep(5)
        self.next_state = "idle"

class StateMachineThread(QThread):
    """!
    @brief      Runs the state machine
    """
    updateStatusMessage = pyqtSignal(str)
    
    def __init__(self, state_machine, parent=None):
        """!
        @brief      Constructs a new instance.

        @param      state_machine  The state machine
        @param      parent         The parent
        """
        QThread.__init__(self, parent=parent)
        self.sm=state_machine

    def run(self):
        """!
        @brief      Update the state machine at a set rate
        """
        while True:
            self.sm.run()
            self.updateStatusMessage.emit(self.sm.status_message)
            self.sm.readStore()
            time.sleep(0.05)