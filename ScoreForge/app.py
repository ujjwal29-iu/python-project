"""
Enhanced Flask Application for Multi-Subject Student Exam Prediction
Features: Dynamic subject selection, grade classification, recommendations, comparison with average
"""
from flask import Flask, request, render_template, jsonify
from src.pipeline.predict_pipeline import (
    CustomData, PredictPipeline,
    get_grade, get_grade_color, get_recommendation, calculate_average_scores
)

app = Flask(__name__)

ALL_SUBJECTS = {
    'math':        {'label': 'Mathematics',   'icon': '∑',  'color': '#6C63FF'},
    'chemistry':   {'label': 'Chemistry',     'icon': '⚗',  'color': '#FF6B6B'},
    'physics':     {'label': 'Physics',       'icon': '⚛',  'color': '#4ECDC4'},
    'english':     {'label': 'English',       'icon': '✍',  'color': '#FFD93D'},
    'linux':       {'label': 'Linux',         'icon': '🐧', 'color': '#95E1D3'},
    'python':      {'label': 'Python',        'icon': '🐍', 'color': '#F38181'},
    'biology':     {'label': 'Biology',       'icon': '🧬', 'color': '#A8E6CF'},
    'history':     {'label': 'History',       'icon': '📜', 'color': '#FFAAA5'},
    'geography':   {'label': 'Geography',     'icon': '🌍', 'color': '#85C1E9'},
    'economics':   {'label': 'Economics',     'icon': '📈', 'color': '#F8C471'},
    'statistics':  {'label': 'Statistics',   'icon': '📊', 'color': '#BB8FCE'},
    'java':        {'label': 'Java',          'icon': '☕', 'color': '#FAD7A0'},
}

@app.route('/')
def index():
    return render_template('home.html', all_subjects=ALL_SUBJECTS)

@app.route('/predictdata', methods=['POST'])
def predict_datapoint():
    try:
        data = CustomData(
            gender=request.form.get('gender'),
            race_ethnicity=request.form.get('ethnicity'),
            parental_level_of_education=request.form.get('parental_level_of_education'),
            lunch=request.form.get('lunch'),
            test_preparation_course=request.form.get('test_preparation_course'),
            study_hours=float(request.form.get('study_hours', 5))
        )

        selected_subjects = request.form.getlist('subjects')
        if not selected_subjects:
            selected_subjects = list(ALL_SUBJECTS.keys())[:6]

        midterm_scores = {}
        for subject in selected_subjects:
            score = request.form.get(f'{subject}_midterm')
            if score and score.strip():
                try:
                    midterm_scores[subject] = int(score)
                except:
                    pass

        pred_df = data.get_data_as_data_frame()
        predict_pipeline = PredictPipeline()
        predictions = predict_pipeline.predict(pred_df)
        avg_scores = calculate_average_scores()

        results = []
        for subject in selected_subjects:
            meta = ALL_SUBJECTS.get(subject, {'label': subject.capitalize(), 'icon': '📚', 'color': '#888'})
            predicted = round(predictions.get(subject, 0), 1)
            midterm = midterm_scores.get(subject, None)
            grade = get_grade(predicted)
            color = get_grade_color(grade)
            avg = avg_scores.get(subject, 60)
            diff = round(predicted - avg, 1)
            comparison = "above" if diff > 0 else "below" if diff < 0 else "at"
            recommendations = get_recommendation(subject, midterm, predicted)

            results.append({
                'subject': subject,
                'subject_display': meta['label'],
                'icon': meta['icon'],
                'accent': meta['color'],
                'midterm': midterm,
                'predicted': predicted,
                'grade': grade,
                'color': color,
                'avg': avg,
                'diff': diff,
                'comparison': comparison,
                'recommendations': recommendations
            })

        total_predicted = sum(r['predicted'] for r in results)
        overall_avg = round(total_predicted / len(results), 1) if results else 0
        overall_grade = get_grade(overall_avg)

        grade_counts = {'A': 0, 'B': 0, 'C': 0, 'D': 0, 'F': 0}
        for r in results:
            g = r['grade']
            if g in ['A+', 'A']:  grade_counts['A'] += 1
            elif g == 'B':        grade_counts['B'] += 1
            elif g == 'C':        grade_counts['C'] += 1
            elif g == 'D':        grade_counts['D'] += 1
            else:                 grade_counts['F'] += 1

        return render_template('home.html',
                               all_subjects=ALL_SUBJECTS,
                               results=results,
                               overall_avg=overall_avg,
                               overall_grade=overall_grade,
                               grade_counts=grade_counts,
                               has_midterm=bool(midterm_scores))

    except Exception as e:
        return render_template('home.html', all_subjects=ALL_SUBJECTS, error=str(e))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
