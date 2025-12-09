#!/usr/bin/env python3

"""!
Class to represent the camera.
"""
 
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor, MultiThreadedExecutor

import cv2
import time
import numpy as np
from PyQt5.QtGui import QImage
from PyQt5.QtCore import QThread, pyqtSignal, QTimer
from std_msgs.msg import String
from sensor_msgs.msg import Image, CameraInfo
from apriltag_msgs.msg import *
from cv_bridge import CvBridge, CvBridgeError


class Camera():
    """!
    @brief      This class describes a camera.
    """

    def __init__(self):
        """!
        @brief      Construcfalsets a new instance.
        """
        self.VideoFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.GridFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.TagImageFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.DepthFrameRaw = np.zeros((720,1280)).astype(np.uint16)
        """ Extra arrays for colormaping the depth image"""
        self.DepthFrameHSV = np.zeros((720,1280, 3)).astype(np.uint8)
        self.DepthFrameRGB = np.zeros((720,1280, 3)).astype(np.uint8)
        self.H_matrix = np.identity(3)
        self.R = np.array([])
        self.tvec = np.array([])
        self.d = np.array([])
        self.extMat = np.array([])
        self.intMat = np.array([])
        self.Distortion = np.array([])


        # mouse clicks & calibration variables
        self.camera_calibrated = False
        self.intrinsic_matrix = np.eye(3)
        self.extrinsic_matrix = np.eye(4)
        self.last_click = np.array([0, 0]) # This contains the last clicked position
        self.new_click = False # This is automatically set to True whenever a click is received. Set it to False yourself after processing a click
        self.rgb_click_points = np.zeros((5, 2), int)
        self.depth_click_points = np.zeros((5, 2), int)
        self.grid_x_points = np.arange(-450, 500, 50)
        self.grid_y_points = np.arange(-175, 525, 50)
        self.grid_points = np.array(np.meshgrid(self.grid_x_points, self.grid_y_points))
        self.tag_detections = np.array([])
        self.tag_locations = [[-250, -25], [250, -25], [250, 275], [-250, 275]]
        """ block info """
        self.block_contours = np.array([])
        self.block_detections = np.array([])
        self.WarpedVideoFrame = np.zeros((720,1280, 3)).astype(np.uint8)

    def processVideoFrame(self):
        """!
        @brief      Process a video frame
        """
        # self.frames += 1
        
        # diff = cv2.absdiff(self.last_frame, self.VideoFrame)
        # diff = diff.max()
        # print(diff)
        # if diff > 10:
        #     self.frames_detected += 1
        # self.blockDetector()

        # print(f'Frames: {self.frames}')
        # print(f'Frames Detected: {self.frames_detected}')

    def ColorizeDepthFrame(self):
        """!
        @brief Converts frame to colormaped formats in HSV and RGB
        """
        self.DepthFrameHSV[..., 0] = self.DepthFrameRaw >> 1
        self.DepthFrameHSV[..., 1] = 0xFF
        self.DepthFrameHSV[..., 2] = 0x9F
        self.DepthFrameRGB = cv2.cvtColor(self.DepthFrameHSV,
                                          cv2.COLOR_HSV2RGB)

    def loadVideoFrame(self):
        """!
        @brief      Loads a video frame.
        """
        self.VideoFrame = cv2.cvtColor(
            cv2.imread("data/rgb_image.png", cv2.IMREAD_UNCHANGED),
            cv2.COLOR_BGR2RGB)

    def loadDepthFrame(self):
        """!
        @brief      Loads a depth frame.
        """
        self.DepthFrameRaw = cv2.imread("data/raw_depth.png",
                                        0).astype(np.uint16)

    def convertQtVideoFrame(self):
        """!
        @brief      Converts frame to format suitable for Qt

        @return     QImage
        """

        try:
            frame = cv2.resize(self.VideoFrame, (1280, 720))
            if len(self.H_matrix) > 0:
                frame = cv2.warpPerspective(frame, self.H_matrix, (frame.shape[1], frame.shape[0]))
            # frame = self.blockDetector(frame)
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            
            return img
        except:
            return None
    
    def convertQtGridFrame(self):
        """!
        @brief      Converts frame to format suitable for Qt

        @return     QImage
        """

        try:
            frame = cv2.resize(self.GridFrame, (1280, 720))
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            return img
        except:
            return None

    def convertQtDepthFrame(self):
        """!
       @brief      Converts colormaped depth frame to format suitable for Qt

       @return     QImage
       """
        try:
            img = QImage(self.DepthFrameRGB, self.DepthFrameRGB.shape[1],
                         self.DepthFrameRGB.shape[0], QImage.Format_RGB888)
            return img
        except:
            return None

    def convertQtTagImageFrame(self):
        """!
        @brief      Converts tag image frame to format suitable for Qt

        @return     QImage
        """

        try:
            frame = cv2.resize(self.TagImageFrame, (1280, 720))
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            return img
        except:
            return None

    def getAffineTransform(self, coord1, coord2):
        """!
        @brief      Find the affine matrix transform between 2 sets of corresponding coordinates.

        @param      coord1  Points in coordinate frame 1
        @param      coord2  Points in coordinate frame 2

        @return     Affine transform between coordinates.
        """
        pts1 = coord1[0:3].astype(np.float32)
        pts2 = coord2[0:3].astype(np.float32)
        print(cv2.getAffineTransform(pts1, pts2))
        return cv2.getAffineTransform(pts1, pts2)

    def loadCameraCalibration(self, file):
        """!
        @brief      Load camera intrinsic matrix from file.

                    TODO: use this to load in any calibration files you need to

        @param      file  The file
        """
        pass

    def transformPixelToWorld(self, x, y):
        pixel = np.array([[x], [y], [1]])

        # Compute world homogeneous coordinate
        world_h = np.linalg.inv(self.H_matrix) @ pixel
        world_h /= world_h[2, 0] 
        u, v = int(world_h[0, 0]), int(world_h[1, 0])

        # Bounds check
        if 0 <= v < self.DepthFrameRaw.shape[0] and 0 <= u < self.DepthFrameRaw.shape[1]:
            z_world = self.DepthFrameRaw[v, u]

            if z_world == 0 or np.isnan(z_world):
                return

            # normalized image coordinate
            pixel_vec = np.array([[world_h[0, 0]], [world_h[1, 0]], [1]])
            cam_coords = np.linalg.inv(self.intMat) @ pixel_vec
            cam_coords *= z_world

            # Transform to world coordinates
            world_coords = self.extMat @ cam_coords + self.d
            return world_coords

    def blockDetector(self, frame):
        """!
        @brief Detects colored blocks using HSV thresholds and draws minAreaRect.
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

        # HSV threshold
        color_ranges = {
            'red':    ((0, 120, 70), (10, 255, 255)),      # First part of red spectrum
            'red2':   ((170, 120, 70), (179, 255, 255)),  # Second part of red spectrum
            'yellow': ((20, 100, 100), (30, 255, 255)),
            'green':  ((40, 50, 50), (90, 255, 255)),
            'orange': ((11, 150, 150), (20, 255, 255)),
            'blue':   ((100, 180, 50), (130, 255, 255)),
            'purple': ((100, 30, 60), (150, 155, 255))
        }

        all_contours = []
        block_detections = []

        for color_name, (lower, upper) in color_ranges.items():
            lower_np = np.array(lower)
            upper_np = np.array(upper)

            mask = cv2.inRange(hsv, lower_np, upper_np)

            # Morphological cleaning
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)

            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if 700 < area < 3000:
                    rect = cv2.minAreaRect(cnt)
                    box = cv2.boxPoints(rect)
                    box = np.int0(box)
                    if 70 < rect[0][0] < 1215 and 30 < rect[0][1] < 680:
                        cv2.drawContours(frame, [box], 0, (0, 255, 255), 2)
                        org = (int(rect[0][0]), int(rect[0][1]))
                        # world_org = self.transformPixelToWorld(int(rect[0][0]), int(rect[0][1]))
                        title_org = (int(rect[0][0]), int(rect[0][1] - 10))
                        angle_org = (int(rect[0][0]), int(rect[0][1] - 20))
                        area_org = (int(rect[0][0]), int(rect[0][1] - 30))
                        # newer_org = (int(rect[0][0]), int(rect[0][1] - 20))

                        size = 'large' if area > 1400 else 'small'
                        t = size + ' ' + color_name
                        cv2.putText(frame, t, title_org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, 6)
                        cv2.putText(frame, str(org), org, cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, 6)
                        cv2.putText(frame, str(rect[2]), angle_org, cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, 6)
                        cv2.putText(frame, str(area), area_org, cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, 6)
                        # cv2.putText(frame, str((world_org[0,0], world_org[0,1])), newer_org, cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, 6)
                        cv2.circle(frame, org, 3, (0, 255, 0), -1)
                        all_contours.append(cnt)
                        block_detections.append({
                            'type': 'block',
                            'name': t,
                            'color': color_name,
                            'rect': rect,
                            'box': box,
                            'angle': rect[2] * np.pi / 180
                        })

        self.block_contours = all_contours
        self.block_detections = block_detections

        return frame

    # def getBlockAngleFromDepthImage(self, center_x, center_y):
    #     depthframe = self.DepthFrameRaw


    def detectBlocksInDepthImage(self):
        """!
        @brief      Detect blocks from depth
212
                    TODO: Implement a blob detector to find blocks in the depth image
        """
        pass

    def projectGridInRGBImage(self):
        """!
        @brief      projects the grid points on the board into pixel coordinates. 
                    Copies self.VideoFrame to self.GridFrame and draws on self.GridFrame 
                    the grid intersection points from self.grid_points.
        """
        if len(self.intMat) > 0: 
            x_coords = self.grid_points[0].ravel()
            y_coords = self.grid_points[1].ravel()
            
            object_points = np.vstack((x_coords, y_coords, np.zeros_like(x_coords))).T
            
            object_points = object_points.astype(np.float32)

            projected_points, _ = cv2.projectPoints(
                object_points, 
                self.R, 
                self.tvec, 
                self.intMat, 
                self.Distortion
            )
            
            projected_points = projected_points.reshape(-1, 2)
            
            modified_image = self.VideoFrame.copy()
            
            for point in projected_points:
                pixel_x = int(round(point[0]))
                pixel_y = int(round(point[1]))
                
                center_coordinates = (pixel_x, pixel_y)
                radius = 5
                color = (255, 0, 0)
                
                cv2.circle(modified_image, center_coordinates, radius, color)
                    
            self.GridFrame = modified_image
            
    def drawTagsInRGBImage(self, msg):
        """
        @brief      Draw tags from the tag detection

                    TODO: Use the tag detections output, to draw the corners/center/tagID of
                    the apriltags on the copy of the RGB image. And output the video to self.TagImageFrame.
                    Message type can be found here: /opt/ros/humble/share/apriltag_msgs/msg

                    center of the tag: (detection.centre.x, detection.centre.y) they are floats
                    id of the tag: detection.id
        """
        modified_image = self.VideoFrame.copy()
        # print(msg.detections[0].centre)
        # print(msg.detections[0].centre.x)
        # print(type(msg.detections[0].centre.x))

        for tag in msg.detections:
            cv2.putText(modified_image, f'ID:{tag.id}', (int(tag.centre.x)-10, int(tag.centre.y)-25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,0,0), 2, cv2.LINE_AA)
            cv2.rectangle(modified_image, (int(tag.corners[0].x), int(tag.corners[0].y)), (int(tag.corners[2].x), int(tag.corners[2].y)), (0,200,0), 2)
            cv2.circle(modified_image, (int(tag.centre.x), int(tag.centre.y)), int(2), (0,255,255), 2)
        self.TagImageFrame = modified_image

class ImageListener(Node):
    def __init__(self, topic, camera):
        super().__init__('image_listener')
        self.topic = topic
        self.bridge = CvBridge()
        self.image_sub = self.create_subscription(Image, topic, self.callback, 10)
        self.camera = camera

    def callback(self, data):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, data.encoding)
        except CvBridgeError as e:
            print(e)
        self.camera.VideoFrame = cv_image


class TagDetectionListener(Node):
    def __init__(self, topic, camera):
        super().__init__('tag_detection_listener')
        self.topic = topic
        self.tag_sub = self.create_subscription(
            AprilTagDetectionArray,
            topic,
            self.callback,
            10
        )
        self.camera = camera

    def callback(self, msg):
        self.camera.tag_detections = msg
        if np.any(self.camera.VideoFrame != 0):
            self.camera.drawTagsInRGBImage(msg)


class CameraInfoListener(Node):
    def __init__(self, topic, camera):
        super().__init__('camera_info_listener')  
        self.topic = topic
        self.tag_sub = self.create_subscription(CameraInfo, topic, self.callback, 10)
        self.camera = camera

    def callback(self, data):
        self.camera.intrinsic_matrix = np.reshape(data.k, (3, 3))
        # print(self.camera.intrinsic_matrix)


class DepthListener(Node):
    def __init__(self, topic, camera):
        super().__init__('depth_listener')
        self.topic = topic
        self.bridge = CvBridge()
        self.image_sub = self.create_subscription(Image, topic, self.callback, 10)
        self.camera = camera

    def callback(self, data):
        try:
            cv_depth = self.bridge.imgmsg_to_cv2(data, data.encoding)
            # cv_depth = cv2.rotate(cv_depth, cv2.ROTATE_180)
        except CvBridgeError as e:
            print(e)
        self.camera.DepthFrameRaw = cv_depth
        # self.camera.DepthFrameRaw = self.camera.DepthFrameRaw / 2
        self.camera.ColorizeDepthFrame()


class VideoThread(QThread):
    updateFrame = pyqtSignal(QImage, QImage, QImage, QImage)

    def __init__(self, camera, parent=None):
        QThread.__init__(self, parent=parent)
        self.camera = camera
        image_topic = "/camera/color/image_raw"
        depth_topic = "/camera/aligned_depth_to_color/image_raw"
        camera_info_topic = "/camera/color/camera_info"
        tag_detection_topic = "/detections"
        image_listener = ImageListener(image_topic, self.camera)
        depth_listener = DepthListener(depth_topic, self.camera)
        camera_info_listener = CameraInfoListener(camera_info_topic,
                                                  self.camera)
        tag_detection_listener = TagDetectionListener(tag_detection_topic,
                                                      self.camera)
        
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(image_listener)
        self.executor.add_node(depth_listener)
        self.executor.add_node(camera_info_listener)
        self.executor.add_node(tag_detection_listener)

    def run(self):
        if __name__ == '__main__':
            cv2.namedWindow("Image window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Depth window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Tag window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Grid window", cv2.WINDOW_NORMAL)
            time.sleep(0.5)
        try:
            while rclpy.ok():
                start_time = time.time()
                rgb_frame = self.camera.convertQtVideoFrame()
                depth_frame = self.camera.convertQtDepthFrame()
                tag_frame = self.camera.convertQtTagImageFrame()
                self.camera.projectGridInRGBImage()
                grid_frame = self.camera.convertQtGridFrame()
                if ((rgb_frame != None) & (depth_frame != None)):
                    self.updateFrame.emit(
                        rgb_frame, depth_frame, tag_frame, grid_frame)
                self.executor.spin_once() # comment this out when run this file alone.
                elapsed_time = time.time() - start_time
                sleep_time = max(0.03 - elapsed_time, 0)
                time.sleep(sleep_time)

                if __name__ == '__main__':
                    cv2.imshow(
                        "Image window",
                        cv2.cvtColor(self.camera.VideoFrame, cv2.COLOR_RGB2BGR))
                    cv2.imshow("Depth window", self.camera.DepthFrameRGB)
                    cv2.imshow(
                        "Tag window",
                        cv2.cvtColor(self.camera.TagImageFrame, cv2.COLOR_RGB2BGR))
                    cv2.imshow("Grid window",
                        cv2.cvtColor(self.camera.GridFrame, cv2.COLOR_RGB2BGR))
                    cv2.waitKey(3)
                    # time.sleep(0.03)
        except KeyboardInterrupt:
            pass
        
        self.executor.shutdown()
        

def main(args=None):
    rclpy.init(args=args)
    try:
        camera = Camera()
        videoThread = VideoThread(camera)
        videoThread.start()
        try:
            videoThread.executor.spin()
        finally:
            videoThread.executor.shutdown()
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()