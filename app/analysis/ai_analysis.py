import os
import numpy as np
import pandas as pd
import cv2
import mediapipe as mp
import csv
import torch
import torch.nn.functional as F
import torch.nn as nn

class Face_Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1,8,kernel_size=3, padding='same')
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding='same')
        self.drop05 = nn.Dropout2d(p=0.5)
        self.drop25 = nn.Dropout1d(p=0.25)
        self.drop2d25 = nn.Dropout2d(p=0.25)
        self.fc1 = nn.Linear(44944,512)
        self.fc2 = nn.Linear(512,6)
        self.conv1_batchnorm = nn.BatchNorm2d(num_features=8)
        self.conv2_batchnorm = nn.BatchNorm2d(num_features=16)
        self.conv3_batchnorm = nn.BatchNorm2d(num_features=32)
        self.conv4_batchnorm = nn.BatchNorm2d(num_features=64)

    def forward(self,x):
        out = F.relu(self.conv1_batchnorm(self.conv1(x)))
        out = F.max_pool2d(out,3)
        out = F.relu(self.conv2_batchnorm(self.conv2(out)))
        out = F.max_pool2d(out,3)
        out = self.drop2d25(out)
        out = out.view(-1,44944)
        out = F.relu(self.fc1(out))
        out = self.drop25(out)
        out = self.fc2(out)
        out = F.softmax(out,dim=1)

        return out

def convert_and_predict(video):
    try:
        # Step 1: Initialize MediaPipe Face Mesh
        max_num_faces = 1
        min_detection_confidence = 0.7
        min_tracking_confidence = 0.5
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            refine_landmarks=True,
        )

        # Step 2: Load video and process frames
        cap = cv2.VideoCapture(video)
        cap_frames = []
        frame_step = 5

        while True:
            ret, src = cap.read()
            if not ret:
                break

            view_img = cv2.flip(src.copy(), 1)
            results = face_mesh.process(view_img)

            if results.multi_face_landmarks is not None:
                for face_landmarks in results.multi_face_landmarks:
                    temp_landmarks = [[landmark.x, landmark.y, landmark.z] for landmark in face_landmarks.landmark]
                    cap_frames.append(temp_landmarks)

        cap.release()
        cv2.destroyAllWindows()

        # Step 3: Calculate landmark displacement
        pt_MV = []
        for idx in range(len(cap_frames)):
            if (idx != 0) and (idx % frame_step == 0):
                pre_x = [landmark[0] for landmark in cap_frames[idx - frame_step]]
                pre_y = [landmark[1] for landmark in cap_frames[idx - frame_step]]
                next_x = [landmark[0] for landmark in cap_frames[idx]]
                next_y = [landmark[1] for landmark in cap_frames[idx]]
                vx = [nx - px for nx, px in zip(next_x, pre_x)]
                vy = [ny - py for ny, py in zip(next_y, pre_y)]

                temp_MV = [(vx[ld_id] ** 2 + vy[ld_id] ** 2) ** 1.2 for ld_id in range(len(vx))]
                pt_MV.append(temp_MV)

        # Step 4: Write to CSV
        windows_user_name_DBPD = os.path.expanduser('~') + '/DBPD/'
        if not os.path.exists(windows_user_name_DBPD):
            os.mkdir(windows_user_name_DBPD)
        csv_path = open(windows_user_name_DBPD + 'DBPD_MSS.csv', 'w', newline='')
        writer = csv.writer(csv_path)
        writer.writerow([x for x in range(478)])
        for data in pt_MV:
            writer.writerow('{:.15f}'.format(x) if isinstance(x, float) else x for x in data)
        csv_path.close()

        # Step 5: Normalize and convert to image
        df = pd.read_csv(windows_user_name_DBPD + 'DBPD_MSS.csv')
        data_array = df.to_numpy()
        normalized_data = (data_array - data_array.min()) / (data_array.max() - data_array.min())
        normalized_data *= 255
        normalized_data = normalized_data.astype(np.uint8)
        img = cv2.resize(normalized_data, (478, 478))

        # Step 6: Model prediction
        model = Face_Net().to('cuda')
        model.load_state_dict(torch.load(os.path.join(os.path.dirname(__file__), 'face.pt')))
        model.eval()

        # Convert image to tensor
        raw_img = torch.tensor(img)
        raw_img = torch.unsqueeze(raw_img, 0)
        raw_img = torch.unsqueeze(raw_img, 0)
        raw_img = raw_img.float().to('cuda')

        # Perform prediction
        predicted = model(raw_img)
        y_label = torch.argmax(predicted, dim=1)
        HBG = y_label.item() + 1
        ACC = int(predicted[0][y_label].item() * 100)
        
        print(f"HBG: {HBG}, ACC: {ACC}")

        return HBG, ACC

    except Exception as e:
        print(f"Error in convert_and_predict: {e}")
        return None, None