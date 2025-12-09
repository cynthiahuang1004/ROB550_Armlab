"""!
Implements Forward and Inverse kinematics with DH parametrs and product of exponentials

TODO: Here is where you will write all of your kinematics functions
There are some functions to start with, you may need to implement a few more
"""

import numpy as np
# expm is a matrix exponential function
from scipy.linalg import expm
from scipy.spatial.transform import Rotation as R

def clamp(angle):
    """!
    @brief      Clamp angles between (-pi, pi]

    @param      angle  The angle

    @return     Clamped angle
    """
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle <= -np.pi:
        angle += 2 * np.pi
    return angle

# Denavit-Hartenberg method
def FK_dh(dh_params, joint_angles, link):
    """!
    @brief      Get the 4x4 transformation matrix from link to world

                TODO: implement this function

                Calculate forward kinematics for rexarm using DH convention

                return a transformation matrix representing the pose of the desired link

                note: phi is the euler angle about the y-axis in the base frame

    @param      dh_params     The dh parameters as a 2D list each row represents a link and has the format [a, alpha, d,
                              theta]
    @param      joint_angles  The joint angles of the links
    @param      link          The link to transform from

    @return     a transformation matrix representing the pose of the desired link
    """
    pass


def get_transform_from_dh(a, alpha, d, theta):
    """!
    @brief      Gets the transformation matrix T from dh parameters.

    TODO: Find the T matrix from a row of a DH table

    @param      a      a meters
    @param      alpha  alpha radians
    @param      d      d meters
    @param      theta  theta radians

    @return     The 4x4 transformation matrix.
    """
    pass


def get_euler_angles_from_T(T):
    """!
    @brief      Gets the euler angles from a transformation matrix.

                TODO: Implement this function return the 3 Euler angles from a 4x4 transformation matrix T
                If you like, add an argument to specify the Euler angles used (xyx, zyz, etc.)

    @param      T     transformation matrix

    @return     The euler angles from T.
    """
    pass


def rot_x(phi):
    c = np.cos(phi)
    s = np.sin(phi)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s, c]])

def rot_y(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, 0, s],
                     [0, 1, 0],
                     [-s, 0, c]])

def rot_z(psi):
    c = np.cos(psi)
    s = np.sin(psi)
    return np.array([[c, -s, 0],
                     [s, c, 0],
                     [0, 0, 1]])

def theta_4_5(theta1, theta2, theta3, R_50):
    Rot_1 = rot_z(theta1)
    Rot_2 = rot_x(theta2)
    Rot_3 = rot_x(theta3)

    Rot_30 = Rot_3 @ Rot_2 @ Rot_1
    Rot_53 = R_50 @ Rot_30.T 
    theta5 = np.arccos(Rot_53[0,0])
    theta4 = np.arccos(Rot_53[1,1])
    # theta5 = np.arctan2(Rot_53[0,2], Rot_53[0,0])
    # theta4 = np.arctan2(-Rot_53[2,1], Rot_53[1,1])

    return theta4, theta5


# def IK_geometric(dh_params, pose):
def IK_geometric(pose):

    """!
    @brief      Get all possible joint configs that produce the pose.

                TODO: Convert a desired end-effector pose vector as np.array to joint angles

    @param      dh_params  The dh parameters
    @param      pose       The desired pose vector as np.array

    @return     All four possible joint configurations in a numpy array 4x4 where each row is one possible joint
                configuration
    """


    # Extract EE position and orientation, convert to Rot matrix
    print(f'Pose: {pose}')
    x, y, z, phi, theta, psi = pose
    z = z - 10
    T_50 = pose_to_T(pose)
    R_50 = T_50[:3, :3]
    # R_50 = R.from_euler('zyz', [psi, theta, phi], degrees=False).as_matrix()
    print(f'R_50: {R_50}')

    # Robot link lenghts
    d1 = 103.91
    d3 = 200
    a3 = 50
    l1 = 205.73
    l2 = 200
    l3 = 181

    # Wrist coordinates
    xc = x - l3 * R_50[0,1]
    yc = y - l3 * R_50[1,1]
    zc = z - l3 * R_50[2,1]
    print(f'wrist coords: {xc, yc, zc}')

    # Solve for theta1
    theta1_1 = np.arctan2(yc, xc) - np.pi/2
    theta1_2 = np.pi + theta1_1
    print(f'Theta1_1: {theta1_1}')
    print(f'Theta1_2: {theta1_2}')

    # Solve for theta2 and theta3
    r = np.sqrt(xc*xc + yc*yc)
    s = zc - d1
    print(f'r: {r}')
    print(f's: {s}')

    alpha = np.arctan2(d3, a3)
    print(f'alpha: {alpha}')
    cos_theta3_prime = (r*r + s*s - l1*l1 - l2*l2) / (2 * l1 * l2)
    print(f'cos_theta3_prime: {cos_theta3_prime}')
    if -1 <= cos_theta3_prime <= 1:
        theta3_prime = np.arccos(cos_theta3_prime)
    else:
        raise ValueError(f"arccos domain error: value {cos_theta3_prime} is outside [-1, 1]")
    print(f'theta3_prime: {theta3_prime}')
    theta3_1 = - theta3_prime - alpha
    print(f'theta3_1: {theta3_1}')
    theta3_2 = theta3_prime - alpha
    print(f'theta3_2: {theta3_2}')

    beta = np.arctan2(a3, d3)
    print(f'beta: {beta}')
    theta2_prime_1 = np.arctan2(s, r) - np.arctan2(l2 * np.sin(theta3_prime), l1 + l2 * np.cos(theta3_prime))
    print(f'theta2_prime_1: {theta2_prime_1}')
    theta2_prime_2 = np.arctan2(s, r) - np.arctan2(l2 * np.sin(-theta3_prime), l1 + l2 * np.cos(-theta3_prime))
    print(f'theta2_prime_2: {theta2_prime_2}')
    theta2_1 = -theta2_prime_1 - beta + np.pi/2
    print(f'theta2_1: {theta2_1}')
    theta2_2 = -theta2_prime_2 - beta + np.pi/2
    print(f'theta2_2: {theta2_2}')

    # Sovle for theta4
    theta4_1 = -(psi - theta2_prime_1 - theta3_prime) 
    # theta4_1, theta5_2 = theta_4_5(theta1_1, theta2_1, theta3_1, R_50)
    print(f'theta4_1: {theta4_1}')
    theta4_2 = -(psi - theta2_prime_2 + theta3_prime) 
    # theta4_2, theta5_1 = theta_4_5(theta1_1, theta2_2, theta3_2, R_50)
    print(f'theta4_2: {theta4_2}')

    joint_angles = [[clamp(theta1_1), clamp(theta2_1), clamp(theta3_1), clamp(theta4_1), theta1_1 + phi],
                    [clamp(theta1_1), clamp(theta2_2), clamp(theta3_2), clamp(theta4_2), theta1_1 + phi],
                    # [clamp(theta1_2), clamp(), clamp(), clamp(), theta5],
                    # [clamp(theta1_2), clamp(), clamp(), clamp(), theta5]
                    ]
    return joint_angles


def pose_to_T(pose):
    x, y, z, phi, theta, psi = pose

    # ZYZ Rotation Matrix
    R = np.array([
        [np.cos(phi)*np.cos(theta)*np.cos(psi) - np.sin(phi)*np.sin(psi),
         -np.cos(phi)*np.cos(theta)*np.sin(psi) - np.sin(phi)*np.cos(psi),
         np.cos(phi)*np.sin(theta)],
       
        [np.sin(phi)*np.cos(theta)*np.cos(psi) + np.cos(phi)*np.sin(psi),
         -np.sin(phi)*np.cos(theta)*np.sin(psi) + np.cos(phi)*np.cos(psi),
         np.sin(phi)*np.sin(theta)],
       
        [-np.sin(theta)*np.cos(psi),
         np.sin(theta)*np.sin(psi),
         np.cos(theta)]
    ])
   
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T


# Product of Exponentials method

def FK_pox(joint_angles, m_mat, s_lst):
    """!
    @brief      Get a  representing the pose of the desired link

                TODO: implement this function, Calculate forward kinematics for rexarm using product of exponential
                formulation return a 4x4 homogeneous matrix representing the pose of the desired link

    @param      joint_angles  The joint angles
                m_mat         The M matrix
                s_lst         List of screw vectors

    @return     a 4x4 homogeneous matrix representing the pose of the desired link
    """

    T = np.eye(4)

    offsets = [0.0015339808305725455, -0.019941750913858414, -0.05062136799097061, -0.0076699042692780495, -0.003067961661145091]

    for i in range(len(joint_angles)):
        s_vector = s_lst[:, i]
        w = s_vector[0:3]
        v = s_vector[3:6]
        s_matrix = to_s_matrix(w, v)
        T_i = expm(s_matrix * (joint_angles[i] + offsets[i]))
        T = T @ T_i

    T_final = T @ m_mat

    return T_final


def to_s_matrix(w, v):
    """!
    @brief      Convert to s matrix.

    TODO: implement this function
    Find the [s] matrix for the POX method e^([s]*theta)

    @param      w     { parameter_description }
    @param      v     { parameter_description }

    @return     { description_of_the_return_value }
    """
    s_matrix = np.zeros((4, 4))
    
    s_matrix[0, 1] = -w[2]  # -ωz
    s_matrix[0, 2] =  w[1]  #  ωy
    s_matrix[1, 0] =  w[2]  #  ωz
    s_matrix[1, 2] = -w[0]  # -ωx
    s_matrix[2, 0] = -w[1]  # -ωy
    s_matrix[2, 1] =  w[0]  #  ωx
    
    s_matrix[:3, 3] = v
    
    return s_matrix


def get_pose_from_T(T):
    """!
    @brief      Gets the pose from T.

                TODO: implement this function return the 6DOF pose vector from a 4x4 transformation matrix T

    @param      T     transformation matrix

    @return     The pose vector from T. [x, y, z, φ, θ, ψ]
    """
    position = T[0:3, 3]
    phi = np.arctan2(T[1, 2], -T[0, 2])
    theta = np.arccos(T[2, 2])
    psi = np.arctan2(T[2, 1], T[2, 0])
    
    return [position[0], position[1], position[2], phi, theta, psi]

# if __name__ == "__main__":
#     # joint angles in radians
#     joint_angles = [0, 0, -np.pi/2, 0, 0.0]
    
#     T_final = FK_pox(joint_angles, m_mat, s_lst)
#     print("T_final: \n", T_final)
    
#     pose = get_pose_from_T(T_final)
#     print(f"[x, y, z, φ, θ, ψ] = [{pose[0]:.4f}, {pose[1]:.4f}, {pose[2]:.4f}, "
#           f"{pose[3]:.4f}, {pose[4]:.4f}, {pose[5]:.4f}]")