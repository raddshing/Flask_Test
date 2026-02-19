import sys
import os
base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))

import cv2
import pandas as pd
import numpy as np
from datetime import datetime
import math

import mediapipe as mp
import traceback
import copy


def staticAnalysis(img_path):
    
    try:
        pt_220 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219]
        
        # 왼쪽과 오른쪽 포인트 220쌍
        left_list = [109, 108, 107, 67, 69, 66, 103, 104, 105, 54, 68, 63, 21, 71, 70, 162, 139, 156, 127, 34, 143, 35, 124, 46, 53, 52, 65, 55, 226, 113, 225, 224, 223, 222, 221, 193, 130, 247, 30, 29, 27, 28, 56, 189, 190, 33, 246, 161, 160, 159, 158, 157, 173, 133, 7, 163, 144, 145, 153, 154, 155, 25, 110, 24, 23, 22, 26, 112, 243, 244, 245, 122, 31, 228, 229, 230, 231, 232, 233, 111, 117, 118, 119, 120, 121, 128, 234, 227, 116, 100, 47, 114, 188, 142, 126, 217, 174, 196, 209, 198, 236, 3, 129, 49, 131, 134, 51, 102, 48, 115, 220, 45, 64, 219, 218, 237, 44, 235, 166, 79, 239, 98, 240, 59, 75, 60, 20, 238, 241, 125, 242, 141, 99, 97, 93, 137, 123, 50, 101, 36, 203, 205, 206, 132, 177, 147, 187, 207, 58, 215, 213, 172, 138, 192, 216, 92, 165, 167, 212, 186, 57, 185, 40, 39, 37, 61, 76, 62, 184, 74, 73, 72, 183, 42, 41, 38, 78, 191, 80, 81, 82, 95, 88, 178, 87, 96, 89, 179, 86, 77, 90, 180, 85, 146, 91, 181, 84, 202, 43, 106, 182, 83, 204, 194, 201, 214, 210, 211, 32, 208, 135, 169, 170, 140, 171, 136, 150, 149, 176, 148]
        right_list = [338, 337, 336, 297, 299, 296, 332, 333, 334, 284, 298, 293, 251, 301, 300, 389, 368, 383, 356, 264, 372, 265, 353, 276, 283, 282, 295, 285, 446, 342, 445, 444, 443, 442, 441, 417, 359, 467, 260, 259, 257, 258, 286, 413, 414, 263, 466, 388, 387, 386, 385, 384, 398, 362, 249, 390, 373, 374, 380, 381, 382, 255, 339, 254, 253, 252, 256, 341, 463, 464, 465, 351, 261, 448, 449, 450, 451, 452, 453, 340, 346, 347, 348, 349, 350, 357, 454, 447, 345, 329, 277, 343, 412, 371, 355, 437, 399, 419, 429, 420, 456, 248, 358, 279, 360, 363, 281, 331, 278, 344, 440, 275, 294, 439, 438, 457, 274, 455, 392, 309, 459, 327, 460, 289, 305, 290, 250, 458, 461, 354, 462, 370, 328, 326, 323, 366, 352, 280, 330, 266, 423, 425, 426, 361, 401, 376, 411, 427, 288, 435, 433, 397, 367, 416, 436, 322, 391, 393, 432, 410, 287, 409, 270, 269, 267, 291, 306, 292, 408, 304, 303, 302, 407, 272, 271, 268, 308, 415, 310, 311, 312, 324, 318, 402, 317, 325, 319, 403, 316, 307, 320, 404, 315, 375, 321, 405, 314, 422, 273, 335, 406, 313, 424, 418, 421, 434, 430, 431, 262, 428, 364, 394, 395, 369, 396, 365, 379, 378, 400, 377]

        # 분석할 랜드마크
        initial_landmarks = []

        # MediaPipe 검출기 생성 매개변수
        max_num_faces = 1
        min_detection_confidence = 0.7
        min_tracking_confidence = 0.5
        model_complexity = 1

        # MediaPipe face mesh 검출기 생성
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=max_num_faces,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            refine_landmarks=True,
        )

        n = np.fromfile(img_path, np.uint8)
        src = cv2.imdecode(n, cv2.IMREAD_COLOR)

        height, width, channels = src.shape
        
        img = copy.deepcopy(src)

        # 환자의 좌우가 반전되어 있기 때문에 flip 적용
        img = cv2.flip(img, 1)

        # 환자시점 랜드마크 추출
        results = face_mesh.process(img)

        if results.multi_face_landmarks is not None:
            for face_landmarks in results.multi_face_landmarks:
                # landmark point list
                lp = []

                cnt = 0
                # landmark 연산
                for index, landmark in enumerate(face_landmarks.landmark):
                    if landmark.visibility < 0 or landmark.presence < 0:
                        continue

                    landmark_x = landmark.x
                    landmark_y = landmark.y
                    landmark_z = landmark.z
                    
                    # 3d Coordinates
                    lp.append([landmark_x, landmark_y, landmark_z])

                initial_landmarks = np.array(lp)


        # # 거리 대칭성
        # 정중면 공식 연산
        std_normal_vector = np.array([(initial_landmarks[473][0] - initial_landmarks[468][0]), (initial_landmarks[473][1] - initial_landmarks[468][1]), (initial_landmarks[473][2] - initial_landmarks[468][2])]) # 양쪽 홍채를 가로지르는 법선 벡터
        unit_std_normal_vector = std_normal_vector / np.linalg.norm(std_normal_vector)

        mid_point = np.array([(initial_landmarks[473][0] + initial_landmarks[468][0])/2, (initial_landmarks[473][1] + initial_landmarks[468][1])/2, (initial_landmarks[473][2] + initial_landmarks[468][2])/2]) # 두 홍채 사이 중간 점

        a = unit_std_normal_vector[0]
        b = unit_std_normal_vector[1]
        c = unit_std_normal_vector[2]
        d = (mid_point[0]*a) + (mid_point[1]*b) + (mid_point[2]*c)

        plane = [a, b, c, d] #return [a, b, c, d] # ax + by + cz = d

        dist_symm_list = []

        # for match_idx, L_idx, R_idx in symm_match_keypoinst_list:
        for idx in range(len(pt_220)):
                
            # source frame 에 대해 대칭성 계산
            L_keypoint = initial_landmarks[left_list[idx]]
            R_keypoint = initial_landmarks[right_list[idx]]

            [a, b, c, d] = plane
            squaredsum = a*a+b*b+c*c
            px, py, pz = R_keypoint
            normlen = 1.0 / math.sqrt(squaredsum)
            nx = a * normlen # normal unit vector
            ny = b * normlen
            nz = c * normlen
            ox = a * (d) / squaredsum
            oy = b * (d) / squaredsum
            oz = c * (d) / squaredsum
            dott = nx * (px - ox) + ny * (py - oy) + nz * (pz - oz) #
            rx = px - nx * dott # 수선의 발 x
            ry = py - ny * dott # 수선의 발 y
            rz = pz - nz * dott # 수선의 발 z
            symx = 2 * rx - px #
            symy = 2 * ry - py
            symz = 2 * rz - pz
            sym_point = [symx, symy, symz]
            point_distance = abs(math.sqrt(math.pow(L_keypoint[0] - sym_point[0], 2) + math.pow(L_keypoint[1] - sym_point[1], 2) + math.pow(L_keypoint[2] - sym_point[2], 2)))
            source_symm_dist = point_distance
            
            # muscle_summation_dist[muscle_index] += source_symm_dist
            dist_symm_list.append(source_symm_dist)

        # # 각도 대칭성
        # angle_symm_list = cal_single_angle_symm(initial_landmarks, pt_220)

        # 가운테 키포인트에 대한 노말 유닛 벡터 계산 [1, 2, 3]
        std_normal_vector = np.array([(initial_landmarks[473][0] - initial_landmarks[468][0]), (initial_landmarks[473][1] - initial_landmarks[468][1]), (initial_landmarks[473][2] - initial_landmarks[468][2])]) # 양쪽 홍채를 가로지르는 법선 벡터
        unit_std_normal_vector = std_normal_vector / np.linalg.norm(std_normal_vector)

        angle_symm_list = []

        for idx in range(len(pt_220)):

            # 대칭성 계산
            L_keypoint = initial_landmarks[left_list[idx]]
            R_keypoint = initial_landmarks[right_list[idx]]

            compare_normal_vector = L_keypoint - R_keypoint
            unit_compare_normal_vector = compare_normal_vector / np.linalg.norm(compare_normal_vector)
            symm_val = np.abs(np.inner(unit_std_normal_vector, unit_compare_normal_vector))

            angle_symm_list.append(symm_val)

        for i in range(len(angle_symm_list)):
            angle_symm_list[i] = np.arccos(angle_symm_list[i]) # return value radian
            angle_symm_list[i] = angle_symm_list[i]*(180/np.pi)

        dist_symm = sum(dist_symm_list) / len(dist_symm_list)
        angle_symm = sum(angle_symm_list) / len(angle_symm_list)

        # 백분율로 변환
        DSS = (1 - (dist_symm / max(dist_symm_list))) * 100
        ASS = (1 - (angle_symm / 180.0)) * 100

        now = datetime.now() # 현재 시간을 가져옵니다.
        current_date = now.strftime("%B %d, %Y")
        current_time = now.strftime("%H:%M") # 시간을 hh:mm 형식으로 포맷합니다.
        print(f"\nHere is the result of the analysis at {current_time} on {current_date}. This shows the distance symmetry score (D.S.S) and angle symmetry score (A.S.S).")

        print('\n')
        print('Result of all landmarks')

        print(' -    D.S.S:  %.2f' % DSS)
        print(' -    A.S.S:  %.2f' % ASS)
    
    except:
        print(traceback.format_exc())

    return DSS, ASS