from flask import render_template, request, jsonify, redirect, url_for, send_file
from app import app
from app.analysis.dynamic_analysis import dynamicAnalysis
from app.analysis.static_analysis import staticAnalysis
from app.analysis.ai_analysis import convert_and_predict
import os

@app.route('/')
def home():
    return redirect('title')

@app.route('/title')
def index():
    return render_template('title.html')

@app.route('/analysis_dynamic')
def dynamic():
    return render_template('analysis_dynamic.html')

@app.route('/analysis_static')
def analysis_static():
    return render_template('analysis_static.html')

@app.route('/deep_learning')
def deep_learning():
    return render_template('deep_learning.html')

@app.route('/chart')
def chart():
    return render_template('chart.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/analysis/dynamic_analysis', methods=['POST'])
def analysis_dynamic():
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided"}), 400
    
    video = request.files['video']
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], video.filename)
    video.save(video_path)
    
    motion = request.form.get('expression')
    result = dynamicAnalysis(video_path, motion)
    
    # os.remove(video_path)
    
    return jsonify(result)

@app.route('/analysis/static_analysis', methods=['POST'])
def static_analysis():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400

        image = request.files['image']
        if image.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        # 이미지 파일 저장 경로 설정
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], image.filename)
        image.save(image_path)

        # 분석 함수 호출
        DSS, ASS = staticAnalysis(image_path)
        
        # os.remove(image_path)

        # 결과를 JSON으로 반환
        return jsonify({
            'DSS': DSS,
            'ASS': ASS
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/analysis/ai_analysis', methods=['POST'])
def ai_analysis():
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided"}), 400
    
    video = request.files['video']
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], video.filename)
    video.save(video_path)
    
    HBG, ACC = convert_and_predict(video_path)
    
    # os.remove(video_path)
    
    return jsonify({
        'HBG': HBG,
        'ACC': ACC                
    })
