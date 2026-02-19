import sys
import os
base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from datetime import datetime
import math

import mediapipe as mp
import traceback
import copy

import matplotlib.pyplot as plt

import io
import base64
from PIL import Image

def dynamicAnalysis(vd_path, motion):

    try:
        # 구글 표준 무표정 랜드마크
        ref_x = [-0.0, -0.0, -0.0, 0.463928, -0.0, -0.0, -0.0, 4.253081, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.416106, 7.08796, 2.628639, 3.198363, 3.775151, 4.465819, 2.164289, 3.208229, 2.673803, 3.745193, 4.161018, 5.062006, 2.266659, 4.445859, 7.21453, 5.799793, 2.844939, 0.711452, 0.606033, 1.431615, 1.91491, 1.131043, 1.563548, 2.650112, 0.427049, 0.496396, 5.253307, 1.718698, 1.608635, 1.651267, 4.765501, 0.478306, 3.734964, 4.588603, 6.279331, 1.220941, 2.193489, 3.102642, 6.719682, 1.193824, 0.729766, 2.456206, 2.204823, 4.985894, 1.592294, 2.644548, 2.760292, 3.523964, 5.599763, 3.063932, 5.720968, 6.374393, 0.672728, 1.26256, 1.732553, 1.043625, 2.321234, 2.056846, 2.153084, 0.946874, 1.469132, 1.02434, 0.533422, 0.76972, 0.699606, 0.669687, 0.630947, 0.583218, 1.53717, 1.6156, 1.729053, 1.838624, 2.36825, 7.542244, -0.0, 1.826614, 1.929558, 0.597442, 1.405627, 0.662449, 2.34234, 3.327324, 1.726175, 5.133204, 4.538641, 3.986562, 2.169681, 1.395634, 1.6195, 1.891399, 4.195832, 5.733342, 1.859887, 4.988612, 1.303263, 1.305757, 6.46517, 5.258659, 4.432338, 3.300681, 2.430178, 1.820731, 0.563221, 6.338145, 5.587698, 0.242624, 1.611251, 7.743095, 1.391142, 1.785794, 4.670959, 1.33397, 7.270895, 1.856432, 0.923388, 5.000589, 5.085276, 7.159291, 5.843051, 6.847258, 2.412942, 0.179909, 2.103655, 6.407571, 3.670075, 3.177186, 2.196121, 6.234883, 1.292924, 3.210651, 4.068926, -0.0, -0.0, 2.724032, 2.28846, 1.998311, 6.13004, 2.28846, 2.724032, 3.177186, 3.670075, 4.018389, 7.555811, 4.018389, -0.0, 1.776217, 1.222237, 0.731493, -0.0, 4.135272, 3.311811, 1.313701, 5.940524, 1.998311, 0.901447, -0.0, 2.308977, 6.954154, 1.098819, 1.181124, 1.255818, 1.325085, 1.546388, 1.953754, 2.117802, 2.285339, 2.85016, 5.278538, 0.946709, 1.314173, 1.78, 1.84511, 5.436187, 0.766444, 1.938616, -0.0, 0.516573, -0.0, 1.246815, -0.0, -0.0, 0.997827, 3.288807, 2.311631, 2.68025, 3.832928, 2.96186, 4.386901, 1.217295, 1.542374, 3.878377, 3.084037, 3.747321, 6.094129, 4.588995, 6.583231, 3.49258, 1.255543, 1.126122, 1.443109, 0.923043, 1.755386, 2.632589, 3.388062, 4.075766, 4.62291, 5.171755, 7.297331, 4.706828, 4.071712, 3.269817, 2.527572, 1.970894, 1.579543, 7.664182, 1.397041, 0.884838, 0.767097, 0.460213, 0.748618, 1.236408, 0.387306, 0.319925, 1.639633, 1.255645, 1.031362, 4.253081, 4.53, -0.463928, -4.253081, -0.416106, -7.08796, -2.628639, -3.198363, -3.775151, -4.465819, -2.164289, -3.208229, -2.673803, -3.745193, -4.161018, -5.062006, -2.266659, -4.445859, -7.21453, -5.799793, -2.844939, -0.711452, -0.606033, -1.431615, -1.91491, -1.131043, -1.563548, -2.650112, -0.427049, -0.496396, -5.253307, -1.718698, -1.608635, -1.651267, -4.765501, -0.478306, -3.734964, -4.588603, -6.279331, -1.220941, -2.193489, -3.102642, -6.719682, -1.193824, -0.729766, -2.456206, -2.204823, -4.985894, -1.592294, -2.644548, -2.760292, -3.523964, -5.599763, -3.063932, -5.720968, -6.374393, -0.672728, -1.26256, -1.732553, -1.043625, -2.321234, -2.056846, -2.153084, -0.946874, -1.469132, -1.02434, -0.533422, -0.76972, -0.699606, -0.669687, -0.630947, -0.583218, -1.53717, -1.6156, -1.729053, -1.838624, -2.36825, -7.542244, -1.826614, -1.929558, -0.597442, -1.405627, -0.662449, -2.34234, -3.327324, -1.726175, -5.133204, -4.538641, -3.986562, -2.169681, -1.395634, -1.6195, -1.891399, -4.195832, -5.733342, -1.859887, -4.988612, -1.303263, -1.305757, -6.46517, -5.258659, -4.432338, -3.300681, -2.430178, -1.820731, -0.563221, -6.338145, -5.587698, -0.242624, -1.611251, -7.743095, -1.391142, -1.785794, -4.670959, -1.33397, -7.270895, -1.856432, -0.923388, -5.000589, -5.085276, -7.159291, -5.843051, -6.847258, -2.412942, -0.179909, -2.103655, -6.407571, -3.670075, -3.177186, -2.196121, -6.234883, -1.292924, -3.210651, -4.068926, -2.724032, -2.28846, -1.998311, -6.13004, -2.28846, -2.724032, -3.177186, -3.670075, -4.018389, -7.555811, -4.018389, -1.776217, -1.222237, -0.731493, -4.135272, -3.311811, -1.313701, -5.940524, -1.998311, -0.901447, -2.308977, -6.954154, -1.098819, -1.181124, -1.255818, -1.325085, -1.546388, -1.953754, -2.117802, -2.285339, -2.85016, -5.278538, -0.946709, -1.314173, -1.78, -1.84511, -5.436187, -0.766444, -1.938616, -0.516573, -1.246815, -0.997827, -3.288807, -2.311631, -2.68025, -3.832928, -2.96186, -4.386901, -1.217295, -1.542374, -3.878377, -3.084037, -3.747321, -6.094129, -4.588995, -6.583231, -3.49258, -1.255543, -1.126122, -1.443109, -0.923043, -1.755386, -2.632589, -3.388062, -4.075766, -4.62291, -5.171755, -7.297331, -4.706828, -4.071712, -3.269817, -2.527572, -1.970894, -1.579543, -7.664182, -1.397041, -0.884838, -0.767097, -0.460213, -0.748618, -1.236408, -0.387306, -0.319925, -1.639633, -1.255645, -1.031362, -4.253081, -4.53]
        ref_y = [3.406404, 1.126865, 2.089024, -0.955357, 0.46317, -0.365669, -2.473255, -2.577646, -4.019042, -4.885979, -8.261778, 3.706811, 3.918301, 3.994436, 4.5424, 4.745577, 5.019567, 5.365123, 6.149624, 1.501095, 1.466449, -5.434801, -2.035898, -1.985815, -2.039402, -2.42295, -2.189867, -3.223926, -3.205337, -3.165286, -3.059069, -1.934418, 7.425768, -2.663991, -2.263009, -2.349546, 0.720868, 3.329355, 3.924562, 3.500953, 3.803146, 3.973937, 4.082763, 5.003649, 1.094134, 0.475659, -3.881582, -0.974609, 0.942516, 0.610868, 0.701554, -0.295766, -4.50823, -4.302037, -6.615427, -4.142165, -3.100317, 4.352984, 4.788645, 1.306795, 1.593712, 4.342621, 4.304508, -4.802461, 1.257709, -4.524654, -5.100971, -8.005976, -5.71547, -6.566144, -4.254584, -4.78559, 3.688016, 3.787691, 3.952767, 1.464973, 4.329069, 4.477671, 4.276322, 1.035249, 4.036351, 3.989851, 3.993222, 6.095394, 5.29185, 4.94977, 4.695101, 4.517982, 4.423206, 4.475942, 4.61868, 4.828746, 3.106237, 1.049282, 1.724003, 4.399531, 4.411831, 2.013686, 1.714196, 1.819321, -0.572222, -0.104863, 0.919165, -7.485602, -6.319907, -5.109487, 5.440433, -5.011963, -6.599217, -8.236377, -2.235205, -1.411738, -2.355757, -3.074654, -1.416453, 0.672779, -0.937119, -0.945811, -0.722096, -0.861641, -1.131492, -1.467954, -2.307693, 0.529279, -3.208071, 1.462857, -0.339326, -2.364999, -1.851048, 0.978284, -2.664461, 0.283761, 2.890917, -2.585245, -0.073076, 6.135128, 7.17859, 0.81182, 5.248023, -3.662916, 8.258853, 1.689864, 0.163946, -2.236021, -2.360153, -2.294265, 4.598322, 1.94443, 9.29592, 8.533278, 7.993109, -6.54539, 9.403378, -2.315802, -2.398891, -2.496547, -3.399261, -2.886504, -2.96181, -2.964136, -2.927714, -2.857357, -4.106811, -2.483695, 2.521945, 2.683946, 1.182444, 2.536683, -3.271027, 6.996638, 7.660815, 8.639995, 6.223629, -2.743838, -1.236992, 8.765243, 8.974196, 2.439843, 4.458788, 4.579996, 4.787901, 5.106507, 5.819392, 4.183892, 4.137093, 4.051196, 3.66572, 2.238942, -1.907628, -3.104912, -2.86, 4.09888, 4.030482, -3.182131, 6.61441, -1.059413, -1.583572, -1.728369, -0.230297, 7.942194, 6.991499, 6.930921, 5.382514, 1.566237, 6.111567, 1.537326, 2.274215, 2.683286, 7.834465, 0.136843, 6.041764, 6.809842, 4.503545, 3.205991, 4.728726, 3.941269, 3.19582, -0.802341, 0.933602, 1.142774, 0.529042, -3.529117, -3.713828, -3.721976, -3.675413, -3.474691, -2.535753, -0.763172, -1.651, -1.476821, -1.470659, -1.617311, -1.858505, -2.097941, -0.673132, 1.340139, -0.65874, 0.968035, 1.334106, 1.067994, 1.585568, 1.40999, 1.607931, -2.556298, -2.467144, -2.382663, -2.772296, -2.91, -0.955357, -2.577646, 1.466449, -5.434801, -2.035898, -1.985815, -2.039402, -2.42295, -2.189867, -3.223926, -3.205337, -3.165286, -3.059069, -1.934418, 7.425768, -2.663991, -2.263009, -2.349546, 0.720868, 3.329355, 3.924562, 3.500953, 3.803146, 3.973937, 4.082763, 5.003649, 1.094134, 0.475659, -3.881582, -0.974609, 0.942516, 0.610868, 0.701554, -0.295766, -4.50823, -4.302037, -6.615427, -4.142165, -3.100317, 4.352984, 4.788645, 1.306795, 1.593712, 4.342621, 4.304508, -4.802461, 1.257709, -4.524654, -5.100971, -8.005976, -5.71547, -6.566144, -4.254584, -4.78559, 3.688016, 3.787691, 3.952767, 1.464973, 4.329069, 4.477671, 4.276322, 1.035249, 4.036351, 3.989851, 3.993222, 6.095394, 5.29185, 4.94977, 4.695101, 4.517982, 4.423206, 4.475942, 4.61868, 4.828746, 3.106237, 1.049282, 4.399531, 4.411831, 2.013686, 1.714196, 1.819321, -0.572222, -0.104863, 0.919165, -7.485602, -6.319907, -5.109487, 5.440433, -5.011963, -6.599217, -8.236377, -2.235205, -1.411738, -2.355757, -3.074654, -1.416453, 0.672779, -0.937119, -0.945811, -0.722096, -0.861641, -1.131492, -1.467954, -2.307693, 0.529279, -3.208071, 1.462857, -0.339326, -2.364999, -1.851048, 0.978284, -2.664461, 0.283761, 2.890917, -2.585245, -0.073076, 6.135128, 7.17859, 0.81182, 5.248023, -3.662916, 8.258853, 1.689864, 0.163946, -2.236021, -2.360153, -2.294265, 4.598322, 1.94443, 9.29592, 8.533278, 7.993109, -2.315802, -2.398891, -2.496547, -3.399261, -2.886504, -2.96181, -2.964136, -2.927714, -2.857357, -4.106811, -2.483695, 2.683946, 1.182444, 2.536683, 6.996638, 7.660815, 8.639995, 6.223629, -2.743838, -1.236992, 8.974196, 2.439843, 4.458788, 4.579996, 4.787901, 5.106507, 5.819392, 4.183892, 4.137093, 4.051196, 3.66572, 2.238942, -1.907628, -3.104912, -2.86, 4.09888, 4.030482, -3.182131, 6.61441, -1.583572, -0.230297, 6.930921, 5.382514, 1.566237, 6.111567, 1.537326, 2.274215, 2.683286, 7.834465, 0.136843, 6.041764, 6.809842, 4.503545, 3.205991, 4.728726, 3.941269, 3.19582, -0.802341, 0.933602, 1.142774, 0.529042, -3.529117, -3.713828, -3.721976, -3.675413, -3.474691, -2.535753, -0.763172, -1.651, -1.476821, -1.470659, -1.617311, -1.858505, -2.097941, -0.673132, 1.340139, -0.65874, 0.968035, 1.334106, 1.067994, 1.585568, 1.40999, 1.607931, -2.556298, -2.467144, -2.382663, -2.772296, -2.91]
        ref_z = [5.979507, 7.475604, 6.058267, 6.633583, 7.58658, 7.24287, 5.788627, 3.279702, 5.284764, 5.385258, 4.481535, 5.864924, 5.56943, 5.219482, 5.404754, 5.529457, 5.601448, 5.535441, 5.071372, 7.112196, 6.447657, 0.09962, 3.848121, 3.796952, 3.646194, 3.155168, 3.851822, 4.115822, 4.092203, 3.972409, 3.719554, 2.776093, 4.389812, 3.173422, 0.07315, 2.204059, 4.43313, 5.877044, 5.444923, 5.496189, 5.02893, 5.189648, 4.842263, 4.188483, 7.360529, 7.440358, 3.363159, 4.558359, 5.814193, 5.581319, 3.534632, 7.101013, 4.550454, 4.048484, 1.42585, 5.106035, 4.000575, 4.095905, -1.745401, 5.737747, 5.833208, 4.283884, 4.162499, 3.751977, 5.456949, 4.921559, 5.01599, 3.729163, 2.724259, 4.529981, 2.830852, 1.591691, 5.737804, 5.417779, 5.000579, 5.662455, 4.258156, 4.520883, 4.038093, 6.512274, 4.604908, 4.926693, 5.138202, 4.985883, 5.448304, 5.509612, 5.449371, 5.339869, 4.74547, 4.813632, 4.854463, 4.823737, 4.868096, -2.431321, 6.60139, 4.399021, 4.497052, 5.866456, 5.241087, 5.863759, 4.294303, 4.11386, 5.273355, 2.660442, 3.683424, 4.466315, 4.455874, 5.316032, 4.921106, 4.274997, 3.375099, 2.431726, 3.843181, 3.083858, 4.831091, 6.415959, 1.689873, 2.974312, 3.522615, 3.872784, 4.039035, 4.224124, 5.566789, 1.881175, 2.687839, 7.071491, 4.895421, -2.005167, 4.448999, 4.85047, 3.084075, 6.097047, -2.252455, 3.757904, 6.671944, 1.892523, 0.714711, -0.072044, 0.924091, 0.724695, 4.119213, 6.573301, 4.566119, 1.560843, 3.63523, 3.775704, 4.479786, 1.663542, 4.094063, 2.802001, 1.925119, 5.027311, 4.264492, 3.777151, 3.697603, 3.689148, 2.038516, 3.775031, 3.871767, 3.876973, 3.724325, 3.482983, -0.991917, 3.440898, 5.932265, 5.213116, 5.952465, 5.815343, 5.236015, 2.67197, 3.382963, 4.702456, -0.631468, 3.74403, 5.754256, 4.891441, 3.60907, -0.131163, 5.120727, 5.189564, 5.237051, 5.20501, 4.757893, 4.431713, 4.555096, 4.582438, 4.484994, 2.861224, 5.196779, 4.231404, 3.881555, 4.247264, 2.109852, 4.861453, 4.521085, 6.774605, 6.148363, 6.31675, 5.681036, 5.181173, 5.153478, 4.979576, 3.795752, 4.590085, 4.096152, 4.137731, 4.440943, 3.643886, 4.969286, 5.201008, 3.311079, 3.814195, 3.726453, 1.473482, 2.983221, 0.070268, 4.130198, 5.307551, 6.538785, 5.905127, 7.003423, 4.327696, 4.364629, 4.309028, 4.076063, 3.646321, 2.670867, -0.048769, 3.109532, 3.476944, 3.731945, 3.865444, 3.961782, 4.084996, -2.435867, 5.630378, 6.233232, 7.077932, 6.787447, 6.798303, 5.48049, 6.957705, 6.508676, 3.863736, 4.2038, 4.615849, 3.315305, 3.339685, 6.633583, 3.279702, 6.447657, 0.09962, 3.848121, 3.796952, 3.646194, 3.155168, 3.851822, 4.115822, 4.092203, 3.972409, 3.719554, 2.776093, 4.389812, 3.173422, 0.07315, 2.204059, 4.43313, 5.877044, 5.444923, 5.496189, 5.02893, 5.189648, 4.842263, 4.188483, 7.360529, 7.440358, 3.363159, 4.558359, 5.814193, 5.581319, 3.534632, 7.101013, 4.550454, 4.048484, 1.42585, 5.106035, 4.000575, 4.095905, -1.745401, 5.737747, 5.833208, 4.283884, 4.162499, 3.751977, 5.456949, 4.921559, 5.01599, 3.729163, 2.724259, 4.529981, 2.830852, 1.591691, 5.737804, 5.417779, 5.000579, 5.662455, 4.258156, 4.520883, 4.038093, 6.512274, 4.604908, 4.926693, 5.138202, 4.985883, 5.448304, 5.509612, 5.449371, 5.339869, 4.74547, 4.813632, 4.854463, 4.823737, 4.868096, -2.431321, 4.399021, 4.497052, 5.866456, 5.241087, 5.863759, 4.294303, 4.11386, 5.273355, 2.660442, 3.683424, 4.466315, 4.455874, 5.316032, 4.921106, 4.274997, 3.375099, 2.431726, 3.843181, 3.083858, 4.831091, 6.415959, 1.689873, 2.974312, 3.522615, 3.872784, 4.039035, 4.224124, 5.566789, 1.881175, 2.687839, 7.071491, 4.895421, -2.005167, 4.448999, 4.85047, 3.084075, 6.097047, -2.252455, 3.757904, 6.671944, 1.892523, 0.714711, -0.072044, 0.924091, 0.724695, 4.119213, 6.573301, 4.566119, 1.560843, 3.63523, 3.775704, 4.479786, 1.663542, 4.094063, 2.802001, 1.925119, 3.777151, 3.697603, 3.689148, 2.038516, 3.775031, 3.871767, 3.876973, 3.724325, 3.482983, -0.991917, 3.440898, 5.213116, 5.952465, 5.815343, 2.67197, 3.382963, 4.702456, -0.631468, 3.74403, 5.754256, 3.60907, -0.131163, 5.120727, 5.189564, 5.237051, 5.20501, 4.757893, 4.431713, 4.555096, 4.582438, 4.484994, 2.861224, 5.196779, 4.231404, 3.881555, 4.247264, 2.109852, 4.861453, 4.521085, 6.148363, 5.681036, 4.979576, 3.795752, 4.590085, 4.096152, 4.137731, 4.440943, 3.643886, 4.969286, 5.201008, 3.311079, 3.814195, 3.726453, 1.473482, 2.983221, 0.070268, 4.130198, 5.307551, 6.538785, 5.905127, 7.003423, 4.327696, 4.364629, 4.309028, 4.076063, 3.646321, 2.670867, -0.048769, 3.109532, 3.476944, 3.731945, 3.865444, 3.961782, 4.084996, -2.435867, 5.630378, 6.233232, 7.077932, 6.787447, 6.798303, 5.48049, 6.957705, 6.508676, 3.863736, 4.2038, 4.615849, 3.315305, 3.339685]

        # print(len(ref_x), len(ref_y), len(ref_z))

        # 구글 표준 무표정 랜드마크
        ref_landmarks = []
        # for ref_idx in range(len(ref_x)):
        for ref_idx in range(478):
            if ref_idx >= 468:
                ref_landmarks.append([0, 0, 0])
            else:
                ref_landmarks.append([ref_x[ref_idx], ref_y[ref_idx], ref_z[ref_idx]])

        # 왼쪽과 오른쪽 포인트 220쌍
        list_L = [109, 108, 107, 67, 69, 66, 103, 104, 105, 54, 68, 63, 21, 71, 70, 162, 139, 156, 127, 34, 143, 35, 124, 46, 53, 52, 65, 55, 226, 113, 225, 224, 223, 222, 221, 193, 130, 247, 30, 29, 27, 28, 56, 189, 190, 33, 246, 161, 160, 159, 158, 157, 173, 133, 7, 163, 144, 145, 153, 154, 155, 25, 110, 24, 23, 22, 26, 112, 243, 244, 245, 122, 31, 228, 229, 230, 231, 232, 233, 111, 117, 118, 119, 120, 121, 128, 234, 227, 116, 100, 47, 114, 188, 142, 126, 217, 174, 196, 209, 198, 236, 3, 129, 49, 131, 134, 51, 102, 48, 115, 220, 45, 64, 219, 218, 237, 44, 235, 166, 79, 239, 98, 240, 59, 75, 60, 20, 238, 241, 125, 242, 141, 99, 97, 93, 137, 123, 50, 101, 36, 203, 205, 206, 132, 177, 147, 187, 207, 58, 215, 213, 172, 138, 192, 216, 92, 165, 167, 212, 186, 57, 185, 40, 39, 37, 61, 76, 62, 184, 74, 73, 72, 183, 42, 41, 38, 78, 191, 80, 81, 82, 95, 88, 178, 87, 96, 89, 179, 86, 77, 90, 180, 85, 146, 91, 181, 84, 202, 43, 106, 182, 83, 204, 194, 201, 214, 210, 211, 32, 208, 135, 169, 170, 140, 171, 136, 150, 149, 176, 148]
        list_R = [338, 337, 336, 297, 299, 296, 332, 333, 334, 284, 298, 293, 251, 301, 300, 389, 368, 383, 356, 264, 372, 265, 353, 276, 283, 282, 295, 285, 446, 342, 445, 444, 443, 442, 441, 417, 359, 467, 260, 259, 257, 258, 286, 413, 414, 263, 466, 388, 387, 386, 385, 384, 398, 362, 249, 390, 373, 374, 380, 381, 382, 255, 339, 254, 253, 252, 256, 341, 463, 464, 465, 351, 261, 448, 449, 450, 451, 452, 453, 340, 346, 347, 348, 349, 350, 357, 454, 447, 345, 329, 277, 343, 412, 371, 355, 437, 399, 419, 429, 420, 456, 248, 358, 279, 360, 363, 281, 331, 278, 344, 440, 275, 294, 439, 438, 457, 274, 455, 392, 309, 459, 327, 460, 289, 305, 290, 250, 458, 461, 354, 462, 370, 328, 326, 323, 366, 352, 280, 330, 266, 423, 425, 426, 361, 401, 376, 411, 427, 288, 435, 433, 397, 367, 416, 436, 322, 391, 393, 432, 410, 287, 409, 270, 269, 267, 291, 306, 292, 408, 304, 303, 302, 407, 272, 271, 268, 308, 415, 310, 311, 312, 324, 318, 402, 317, 325, 319, 403, 316, 307, 320, 404, 315, 375, 321, 405, 314, 422, 273, 335, 406, 313, 424, 418, 421, 434, 430, 431, 262, 428, 364, 394, 395, 369, 396, 365, 379, 378, 400, 377]

        area0_green = [161, 162, 163, 165, 166, 167, 168, 169, 170, 172, 173, 174, 176, 177, 178, 179, 181, 182, 183, 185, 186, 187, 189, 190, 191, 193, 194, 195]
        area1_blue = [142, 156, 155, 154, 159, 160, 158, 197, 198, 199] + area0_green
        area2_yellow = [102, 140, 121, 142, 156, 157, 155, 154, 159]
        area3_red = [164, 171, 175, 180, 184, 188, 192, 196] + area0_green

        eyebrow = [2, 5, 8, 11, 14, 17, 22, 23, 24, 25, 26, 27, 29, 30, 31, 32, 33, 34, 43]
        eye = [21, 22, 28, 29, 30, 31, 32, 33, 34, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85]
        mouth = [142, 147, 154, 155, 156, 158, 159, 160, 161, 162, 163, 165, 166, 167, 168, 169, 170, 172, 173, 174, 176, 177, 178, 179, 181, 182, 183, 185, 186, 187, 189, 190, 191, 193, 194, 195, 197, 198, 199, 200, 202, 203, 205, 206, 207]
        
        mss_result = dict()
        areas = ['area0_green', 'area1_blue', 'area2_yellow', 'area3_red']
        f_areas = ['eye', 'eyebrow', 'mouth']
        
        # motion 표정 선택 파라미터 구분
        if motion == 'big-smile':
            areas = ['area0_green', 'area1_blue', 'area2_yellow', 'area3_red']
            f_areas = ['mouth']
        elif motion == 'blinking-motion':
            areas = []
            f_areas = ['eye']
        elif motion == 'eyebrow-motion':
            areas = []
            f_areas = ['eyebrow']

        for area in f_areas:
            key = f'{area}'
            mss_result[f'{key} MSS'] = 0.0
        for area in areas:
            key = f'{area}'
            mss_result[f'{key} MSS'] = 0.0
        
        # 분석할 랜드마크
        frames_landmarks = []

        # 미디어파이프 설정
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

        # # 영상 가져오기
        cap = cv2.VideoCapture(vd_path)

        cnt = 0
        
        detect_frames = []
        while True:
            # 영상 프레임 가져오기
            ret, src = cap.read()
            if not ret:
                break

            f_img = copy.deepcopy(src)

            # 랜드마크 추출 원활화를 위한 채널 순서 수정
            f_img = cv2.cvtColor(f_img, cv2.COLOR_BGR2RGB)

            # 랜드마크 추출
            results = face_mesh.process(f_img)

            if results.multi_face_landmarks is not None:
                for face_landmarks in results.multi_face_landmarks:
                    temp_marks = []
                    for id, landmark in enumerate(face_landmarks.landmark):
                        temp_marks.append([landmark.x, landmark.y, landmark.z])

                    frames_landmarks.append(temp_marks)

                detect_frames.append(src)
                cnt += 1
            else:
                prev_landmarks = None
        
        graph_flag = False

        # 부위별 및 4 area 영역 연산
        for area in f_areas + areas:

            key = f'{area}'
            select_pt_list = []
            graph_flag = True

            if key == 'eye':
                type_id = 'Eye closure'
                select_pt_list = eye
            elif key == 'eyebrow':
                type_id = 'Eyebrow'
                select_pt_list = eyebrow
            elif key == 'mouth':
                type_id = 'Big smile'
                select_pt_list = mouth
            
            if motion == 'big-smile' and key != 'mouth':
                graph_flag = False

                if key == 'area0_green':
                    type_id = 'Big smile'
                    select_pt_list = area0_green
                elif key == 'area1_blue':
                    type_id = 'Big smile' 
                    select_pt_list = area1_blue
                elif key == 'area2_yellow':
                    type_id = 'Big smile'
                    select_pt_list = area2_yellow
                elif key == 'area3_red':
                    type_id = 'Big smile'
                    select_pt_list = area3_red

            # # score 연산
            # 거리 값 체크
            chk_d_value_idxs = []
            chk_d_values = []
            chk_d_diff_values = []

            for idx in range(len(frames_landmarks)):

                # if idx != 0:

                # 정합을 위한 np 배열화
                A = np.array(ref_landmarks)
                B = np.array(frames_landmarks[idx])

                # x, y만 사용
                A = np.delete(A, 2, axis=1)
                B = np.delete(B, 2, axis=1)

                # 위치 정합
                # 무게중심 계산
                a_centroid = np.mean(A, axis=0)
                b_centroid = np.mean(B, axis=0)

                # 무게중심을 원점으로 이동
                A = A - a_centroid
                B = B - b_centroid

                # 크기 정합
                # 두 특정 포인트 사이의 거리 반환
                a_w_distance = np.linalg.norm(A[127] - A[356])
                b_w_distance = np.linalg.norm(B[127] - B[356])

                a_h_distance = np.linalg.norm(A[10] - A[152])
                b_h_distance = np.linalg.norm(B[10] - B[152])

                w_ratio = float(a_w_distance)/float(b_w_distance)    
                h_ratio = float(a_h_distance)/float(b_h_distance)

                for n in range(len(B)):
                    B[n][0] = B[n][0] * w_ratio
                    B[n][1] = B[n][1] * h_ratio

                prev_landmarks, next_landmarks = A, B

                # 랜드마크 움직임 연산
                init_x = [ld[0] for ld in prev_landmarks]
                init_y = [ld[1] for ld in prev_landmarks]

                now_x = [ld[0] for ld in next_landmarks]
                now_y = [ld[1] for ld in next_landmarks]

                pt_x = [nx - px for nx, px in zip(now_x, init_x)]
                pt_y = [ny - py for ny, py in zip(now_y, init_y)]

                ## 키프레임 추출 기준 값 연산
                # eye
                eye_pt = [45, 46, 47, 48, 49, 50, 51, 52, 53, 60, 59, 58, 57, 56, 55, 54]
                # 눈 랜드마크
                chk_pt_R = []
                chk_pt_L = []
                for ld_id, ld_data in enumerate(eye_pt):
                    chk_pt_R.append(list_R[ld_data])
                    chk_pt_L.append(list_L[ld_data])
                
                R_idx_list = []
                L_idx_list = []
                for ld_id in range(len(next_landmarks)):
                    if ld_id in chk_pt_R:
                        R_idx_list.append(next_landmarks[ld_id])
                    if ld_id in chk_pt_L:
                        L_idx_list.append(next_landmarks[ld_id])
                
                
                set_x = [p[0] for p in R_idx_list]
                set_y = [p[1] for p in R_idx_list]
                eye_R_area = 0.5 * abs(sum(set_x[i] * set_y[i + 1] - set_y[i] * set_x[i + 1] for i in range(-1, len(R_idx_list) - 1)))

                set_x = [p[0] for p in L_idx_list]
                set_y = [p[1] for p in L_idx_list]
                eye_L_area = 0.5 * abs(sum(set_x[i] * set_y[i + 1] - set_y[i] * set_x[i + 1] for i in range(-1, len(L_idx_list) - 1)))

                eye_value = eye_R_area + eye_L_area

                # eyebrow
                eyebrow_pt = [2, 5, 8, 11, 14, 17]

                # 눈썹 거리 계산
                len_brow_list = []
                len_brow_diff = []

                # 6번과 10번 랜드마크의 기울기 계산
                x_6, y_6 = next_landmarks[6]
                x_10, y_10 = next_landmarks[10]
                slope_6_10 = (y_10 - y_6) / (x_10 - x_6) if (x_10 - x_6) != 0 else float('inf')

                # 수직선의 기울기
                if slope_6_10 != float('inf'):
                    perpendicular_slope = -1 / slope_6_10
                else:
                    perpendicular_slope = 0  # x축과 평행한 경우

                # 10번 랜드마크를 지나는 수직선의 방정식 y = mx + c에서 c 계산
                c_10 = y_10 - perpendicular_slope * x_10

                for ld_id, ld_data in enumerate(eyebrow_pt):
                    idx_R = list_R[ld_data]
                    idx_L = list_L[ld_data]

                    # 오른쪽과 왼쪽 눈썹의 좌표
                    x_R, y_R = next_landmarks[idx_R]
                    x_L, y_L = next_landmarks[idx_L]

                    # 오른쪽 눈썹과 수직선 사이의 수직 거리 계산
                    if slope_6_10 != float('inf'):
                        distance_R = abs(perpendicular_slope * x_R - y_R + c_10) / (perpendicular_slope**2 + 1)**0.5
                        distance_L = abs(perpendicular_slope * x_L - y_L + c_10) / (perpendicular_slope**2 + 1)**0.5
                    else:
                        # 수직선이 x축과 평행한 경우 (수평 거리 계산)
                        distance_R = abs(x_R - x_10)
                        distance_L = abs(x_L - x_10)

                    # 오른쪽과 왼쪽 눈썹의 차이
                    y_diff_RL = abs(distance_R - distance_L)
                    
                    len_brow_list.append(distance_R)
                    len_brow_list.append(distance_L)

                    len_brow_diff.append(y_diff_RL)

                eyebrow_value = min(len_brow_list)
                eyebrow_diff_value = max(len_brow_diff)


                # mouth
                mouth_chk_pt = [78, 191, 95, 80, 88, 81, 178, 82, 87, 13, 14, 312, 317, 311, 402, 310, 318, 415, 324, 308]
                
                idx_list = []
                for ld_id in range(len(next_landmarks)):
                    if ld_id in mouth_chk_pt:
                        idx_list.append(next_landmarks[ld_id])
                
                set_x = [p[0] for p in idx_list]
                set_y = [p[1] for p in idx_list]
                mouth_area = 0.5 * abs(sum(set_x[i] * set_y[i + 1] - set_y[i] * set_x[i + 1] for i in range(-1, len(idx_list) - 1)))

                # 큰 웃음 상하좌우 길이 계산
                d_len_W = np.sqrt((next_landmarks[61][0] - next_landmarks[291][0]) ** 2 + (next_landmarks[61][1] - next_landmarks[291][1]) ** 2)
                d_len_H = np.sqrt((next_landmarks[0][0] - next_landmarks[17][0]) ** 2 + (next_landmarks[0][1] - next_landmarks[17][1]) ** 2)
                
                d_mouth = d_len_W + d_len_H

                mouth_value = d_mouth + mouth_area

                chk_d_value_idxs.append(idx)
                chk_d_diff_values.append(eyebrow_diff_value)

                if type_id == 'Eyebrow':
                    chk_d_values.append(eyebrow_value)
                elif type_id == 'Eye closure':
                    chk_d_values.append(eye_value)
                elif type_id == 'Big smile':
                    chk_d_values.append(mouth_value)
                else:
                    print('error')

                # else:
                #     pass

            # 키프레임 추출
            if type_id == 'Eyebrow':
                # eyebrow_value가 최소이면서 eyebrow_diff_value가 최대인 인덱스
                min_eyebrow_idx = chk_d_values.index(min(chk_d_values))  # eyebrow_value가 최소인 인덱스
                max_diff_value_idx = max(
                    (i for i in range(len(chk_d_values)) if chk_d_values[i] == chk_d_values[min_eyebrow_idx]),
                    key=lambda i: chk_d_diff_values[i]
                )
                
                # eyebrow_value가 최대이면서 eyebrow_diff_value가 최소인 인덱스
                max_eyebrow_idx = chk_d_values.index(max(chk_d_values))  # eyebrow_value가 최대인 인덱스
                min_diff_value_idx = min(
                    (i for i in range(len(chk_d_values)) if chk_d_values[i] == chk_d_values[max_eyebrow_idx]),
                    key=lambda i: chk_d_diff_values[i]
                )

                max_peak = chk_d_value_idxs[max_diff_value_idx]
                min_peak = chk_d_value_idxs[min_diff_value_idx]

            elif type_id == 'Eye closure':
                target_idx = chk_d_values.index(min(chk_d_values))
                max_peak = chk_d_value_idxs[target_idx]
                target_idx = chk_d_values.index(max(chk_d_values))
                min_peak = chk_d_value_idxs[target_idx]
            else:
                target_idx = chk_d_values.index(max(chk_d_values))
                max_peak = chk_d_value_idxs[target_idx]
                target_idx = chk_d_values.index(min(chk_d_values))
                min_peak = chk_d_value_idxs[target_idx]


            # # 키프레임 랜드마크 움직임 연산
            # 정합을 위한 np 배열화
            A = np.array(frames_landmarks[min_peak])
            B = np.array(frames_landmarks[max_peak])

            # TODO: 키프레임 출력 및 랜드마크 그래프 출력
            if graph_flag:
                key_values = np.array(chk_d_values)

                min_val = min(key_values)
                max_val = max(key_values)
                normalized_values = [(val - min_val) / (max_val - min_val) for val in key_values]

                # fig와 ax 객체 생성
                fig, ax = plt.subplots(figsize=(10, 6))

                # 그래프 그리기 (ax를 사용하여 수정)
                ax.plot(normalized_values, marker='', linestyle='-', color='#4169E1')
                # ax.invert_yaxis()  # y 축 반전
                ax.axvline(x=min_peak, color='red', linestyle='--', label='Min Peak')
                ax.axvline(x=max_peak, color='#32CD32', linestyle='--', label='Max Peak')
                ax.set_xlabel('Frame Index', fontsize=14)
                ax.set_ylabel(f'Eye Area', fontsize=14)
                ax.grid(True)

                # plt 그래프를 Base64로 인코딩하여 저장
                buf = io.BytesIO()
                fig.savefig(buf, format='png')  # fig 객체를 사용하여 저장
                buf.seek(0)
                img_graph_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
                mss_result[f'key value graph'] = img_graph_base64

                # # 그래프 보여주기
                # plt.show()

                fig, ax = plt.subplots(figsize=(10, 5))

                # OpenCV 이미지를 Base64로 인코딩하여 mss_result에 저장
                _, buffer_min = cv2.imencode('.png', detect_frames[min_peak])
                img_min_base64 = base64.b64encode(buffer_min).decode('utf-8')
                mss_result[f'key rest'] = img_min_base64

                _, buffer_max = cv2.imencode('.png', detect_frames[max_peak])
                img_max_base64 = base64.b64encode(buffer_max).decode('utf-8')
                mss_result[f'key exp'] = img_max_base64

                # # 키프레임 확인을 위한 OpenCV imshow
                # cv2.imshow(f'{type_id} rest (frame num: {min_peak})', detect_frames[min_peak])
                # cv2.imshow(f'{type_id} exp (frame num: {max_peak})', detect_frames[max_peak])
                # cv2.waitKey(0)

                A_aligned = np.array(frames_landmarks[min_peak])
                B_aligned = np.array(frames_landmarks[max_peak])

                # y축 반전을 위해 y 값에 -1을 곱함
                A_aligned[:, 1] *= -1
                B_aligned[:, 1] *= -1

                # 산점도 그리기
                ax.scatter(A_aligned[:, 0], A_aligned[:, 1], c='blue', label='A (Aligned)', alpha=0.5, s=10)
                ax.scatter(B_aligned[:, 0], B_aligned[:, 1], c='red', label='B (Aligned)', alpha=0.5, s=10)

                ax.set_title(f'Aligned Landmark Points ({type_id}) - Before Regi')
                ax.set_xlabel('X coordinate')
                ax.set_ylabel('Y coordinate')
                ax.legend()
                ax.axis('equal')

                # plt 그래프를 Base64로 인코딩하여 저장
                buf = io.BytesIO()
                plt.savefig(buf, format='png')
                buf.seek(0)
                img_graph_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
                mss_result[f'before regi'] = img_graph_base64

                # # 그래프 보여주기
                # plt.show()


            # x, y만 사용
            A = np.delete(A, 2, axis=1)
            B = np.delete(B, 2, axis=1)

            # 위치 정합
            # 무게중심 계산
            a_centroid = np.mean(A, axis=0)
            b_centroid = np.mean(B, axis=0)

            # 무게중심을 원점으로 이동
            A = A - a_centroid
            B = B - b_centroid

            # 크기 정합
            # 두 특정 포인트 사이의 거리 반환
            a_w_distance = np.linalg.norm(A[127] - A[356])
            b_w_distance = np.linalg.norm(B[127] - B[356])

            a_h_distance = np.linalg.norm(A[10] - A[152])
            b_h_distance = np.linalg.norm(B[10] - B[152])

            w_ratio = float(a_w_distance)/float(b_w_distance)    
            h_ratio = float(a_h_distance)/float(b_h_distance)

            for n in range(len(B)):
                B[n][0] = B[n][0] * w_ratio
                B[n][1] = B[n][1] * h_ratio

            previous_landmarks, present_landmarks = A, B

            # TODO: 정합 후 랜드마크 출력
            if graph_flag:
                fig, ax = plt.subplots(figsize=(10, 5))
                # ax.clear()

                A_aligned = A.copy()
                B_aligned = B.copy()

                # y축 반전을 위해 y 값에 -1을 곱함
                A_aligned[:, 1] *= -1
                B_aligned[:, 1] *= -1

                # 산점도 그리기
                # if show_ref:  # ref_landmarks 표시 여부에 따라 조건부로 그림
                ax.scatter(A_aligned[:, 0], A_aligned[:, 1], c='blue', label='A (Aligned)', alpha=0.5, s=10)
                
                ax.scatter(B_aligned[:, 0], B_aligned[:, 1], c='red', label='B (Aligned)', alpha=0.5, s=10)
                
                ax.set_title(f'Aligned Landmark Points ({type_id}) - After Regi')
                ax.set_xlabel('X coordinate')
                ax.set_ylabel('Y coordinate')
                ax.legend()
                ax.axis('equal')              
                
                # plt 그래프를 Base64로 인코딩하여 저장
                buf = io.BytesIO()
                plt.savefig(buf, format='png')
                buf.seek(0)
                img_graph_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
                mss_result[f'after regi'] = img_graph_base64

                # # 그래프 보여주기
                # plt.show()

                graph_flag = False

            
            rest_x = np.array([landmark[0] for landmark in previous_landmarks])
            rest_y = np.array([landmark[1] for landmark in previous_landmarks])
            exp_x = np.array([landmark[0] for landmark in present_landmarks])
            exp_y = np.array([landmark[1] for landmark in present_landmarks])

            ref_x = exp_x - rest_x
            ref_y = exp_y - rest_y

            # 랜드마크 영역 이동량 연산
            symmetry_scores_x_d = []
            symmetry_scores_y_d = []

            # 대칭성 점수 및 편차/표준편차 계산을 위한 리스트 초기화
            symmetry_scores = []

            right_movements = []
            left_movements = []

            for ld_id, ld_data in enumerate(select_pt_list):
                R_id = list_R[ld_data]
                L_id = list_L[ld_data]

                # x축 대칭성 점수 계산
                symmetry_score_x = abs(ref_x[R_id] + ref_x[L_id])
                # y축 대칭성 점수 계산
                symmetry_score_y = abs(ref_y[R_id] - ref_y[L_id])

                # 대칭성 점수 추가
                symmetry_scores.append(symmetry_score_x + symmetry_score_y)

                symmetry_score_x_d = abs(ref_x[R_id]) + abs(ref_x[L_id])
                symmetry_score_y_d = abs(ref_y[R_id]) + abs(ref_y[L_id])
                
                symmetry_scores_x_d.append(symmetry_score_x_d)
                symmetry_scores_y_d.append(symmetry_score_y_d)


            # 랜드마크 이동값 
            score_x_d = np.mean(symmetry_scores_x_d)
            score_y_d = np.mean(symmetry_scores_y_d)

            score_d = score_x_d + score_y_d

            # 대칭성 점수의 평균 계산
            mean_symmetry_score = np.mean(symmetry_scores)

            # 최종 점수 계산
            final_score = mean_symmetry_score / (score_d + 1e-6)

            mss_score = (1 - final_score) * 100

            mss_result[f'{key} MSS'] = mss_score


        # # 결과 출력
        # now = datetime.now() # 현재 시간을 가져옵니다.
        # current_date = now.strftime("%B %d, %Y")
        # current_time = now.strftime("%H:%M") # 시간을 hh:mm 형식으로 포맷합니다.
        # print(f"\nHere is the result of the analysis at {current_time} on {current_date}. This shows the movement symmetry scores (M.S.S).")
        # print('\n')
        
        # # 부위별 결과
        # print('Analysis of facial regions')
        # result_areas = ['eye', 'eyebrow', 'mouth']
        # f_areas = ['Eye', 'Eye Brow', 'Mouth']
        # for i, t0 in enumerate(result_areas):

            
        #     print(f"{f_areas[i]}:")
        #     area_str = " -    M.S.S: {:05.2f}"
        #     row = area_str.format(
        #         mss_result[t0 + ' MSS'],
        #     )
        #     print(row)
        # print('\n')

        # # 4area 결과
        # areas = ['area0_green', 'area1_blue', 'area2_yellow', 'area3_red']

        # print(f"Analysis of selected mouth regions by Asan Medical Center")
        # for i, t0 in enumerate(areas):
        #     print(f"Area{i}:")
        #     area_str = " -    M.S.S: {:05.2f}"
        #     row = area_str.format(
        #         mss_result[t0 + ' MSS'],
        #     )
        #     print(row)
        # print('\n')

        print('return value:')
        print(mss_result.keys())

        cap.release()
        cv2.destroyAllWindows()

    except:
        print(traceback.format_exc())

    return mss_result