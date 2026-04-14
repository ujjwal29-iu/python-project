import os
import pickle
import pandas as pd
import numpy as np

# ── subjects the model was trained on ──────────────────────────────────────
TRAINED_SUBJECTS = ['math', 'chemistry', 'physics', 'english', 'linux', 'python']

PREPROCESSOR_PATH = os.path.join('ScoreForge', 'artifacts', 'preprocessor.pkl')


def load_object(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


# ── grade helpers ───────────────────────────────────────────────────────────
def get_grade(score):
    score = float(score)
    if score >= 90: return 'A+'
    if score >= 80: return 'A'
    if score >= 70: return 'B'
    if score >= 60: return 'C'
    if score >= 50: return 'D'
    return 'F'


def get_grade_color(grade):
    return {
        'A+': '#6af7c8',
        'A':  '#6af7c8',
        'B':  '#6C63FF',
        'C':  '#FFD93D',
        'D':  '#f8a94e',
        'F':  '#f76a6a',
    }.get(grade, '#aaa')


# ── recommendations ─────────────────────────────────────────────────────────
_RECS = {
    'math': [
        'Practice 10–15 problems daily from previous year papers.',
        'Focus on weak chapters first — identify them from mid-term mistakes.',
        'Study in timed sessions to build exam speed.',
        'Join a peer study group for weekly problem sessions.',
    ],
    'chemistry': [
        'Use flashcards for reactions, elements, and periodic trends.',
        'Watch short video tutorials for mechanisms you find confusing.',
        'Write out equations from memory — don\'t just re-read them.',
        'Revise lab procedures and safety rules regularly.',
    ],
    'physics': [
        'Build a formula sheet and review it every morning.',
        'Solve numerical problems first — theory follows naturally.',
        'Draw diagrams for every problem before calculating.',
        'Work through NCERT examples before moving to harder books.',
    ],
    'english': [
        'Read one editorial or article per day to improve comprehension.',
        'Build vocabulary with 10 new words daily using context sentences.',
        'Practice writing structured paragraphs with clear topic sentences.',
        'Record yourself reading aloud to improve fluency and confidence.',
    ],
    'linux': [
        'Practice commands daily in a terminal — hands-on beats reading.',
        'Set up a local virtual machine for safe experimentation.',
        'Follow the man pages and build your own command cheat sheet.',
        'Complete a small scripting project to consolidate shell knowledge.',
    ],
    'python': [
        'Code every day — even 20 minutes of practice compounds fast.',
        'Work on small projects: calculators, games, data parsers.',
        'Read other people\'s code on GitHub to learn patterns.',
        'Solve 2–3 problems on LeetCode or HackerRank per week.',
    ],
    'biology': [
        'Draw and label diagrams — visual memory is key in biology.',
        'Create concept maps connecting related topics.',
        'Read case studies to understand real-world applications.',
        'Use mnemonics for complex classification and terminology.',
    ],
    'history': [
        'Build a visual timeline of major events and connect causes.',
        'Practice writing essay answers with clear arguments.',
        'Use maps to understand geographical context of events.',
        'Summarise each chapter in your own words after reading.',
    ],
    'geography': [
        'Practise blank map exercises for regions and features.',
        'Link theoretical concepts to current events and news.',
        'Make tables comparing climates, soils, and demographics.',
        'Revise diagrams — water cycle, rock cycle, atmospheric layers.',
    ],
    'economics': [
        'Draw supply-demand graphs for every concept you learn.',
        'Follow financial news to connect theory with real markets.',
        'Memorise key formulas and practise numerical questions.',
        'Understand both micro and macro links — they appear together in exams.',
    ],
    'statistics': [
        'Don\'t just memorise formulas — understand what each one measures.',
        'Practise interpreting tables, graphs, and p-values.',
        'Work through end-to-end examples with real datasets.',
        'Revise probability foundations — they underpin most of statistics.',
    ],
    'java': [
        'Code OOP examples every day — inheritance, polymorphism, encapsulation.',
        'Debug intentionally broken programs to understand error messages.',
        'Build a small project: a bank system, library manager, or quiz app.',
        'Learn Collections and Exception Handling — heavily tested topics.',
    ],
}

_DEFAULT_RECS = [
    'Revise your notes regularly rather than cramming before exams.',
    'Break your study sessions into 45-minute focused blocks.',
    'Get at least 7 hours of sleep — memory consolidates during sleep.',
    'Test yourself with past papers under timed conditions.',
]


def get_recommendation(subject, midterm_score, predicted_score):
    recs = _RECS.get(subject, _DEFAULT_RECS).copy()

    if midterm_score is not None:
        delta = predicted_score - midterm_score
        if delta < -5:
            recs.insert(0, f'Your predicted score is lower than your mid-term. Increase study hours this week.')
        elif delta > 10:
            recs.insert(0, f'Great trajectory! Your predicted score is {delta:.0f} points above your mid-term.')

    if predicted_score < 50:
        recs.insert(0, 'Priority: seek help from your teacher or a tutor — don\'t wait until exams.')
    elif predicted_score >= 85:
        recs.insert(0, 'You\'re on track for an excellent grade. Focus on perfecting weak spots.')

    return recs[:3]


# ── average scores (from synthetic data distribution) ───────────────────────
def calculate_average_scores():
    """
    Return approximate class averages per subject.
    These come from the training data distribution (study_hours ~5, no test prep).
    """
    try:
        df = pd.read_csv(os.path.join('ScoreForge', 'notebook', 'data', 'student_exam.csv'))
        return {s: round(df[f'{s}_score'].mean(), 1) for s in TRAINED_SUBJECTS if f'{s}_score' in df.columns}
    except Exception:
        # Fallback hardcoded averages if CSV not found
        return {s: 65.0 for s in TRAINED_SUBJECTS}


# ── input data class ─────────────────────────────────────────────────────────
class CustomData:
    def __init__(self, gender, race_ethnicity, parental_level_of_education,
                 lunch, test_preparation_course, study_hours):
        self.gender = gender
        self.race_ethnicity = race_ethnicity
        self.parental_level_of_education = parental_level_of_education
        self.lunch = lunch
        self.test_preparation_course = test_preparation_course
        self.study_hours = float(study_hours)

    def get_data_as_data_frame(self):
        return pd.DataFrame([{
            'study_hours': self.study_hours,
            'gender': self.gender,
            'race_ethnicity': self.race_ethnicity,
            'parental_level_of_education': self.parental_level_of_education,
            'lunch': self.lunch,
            'test_preparation_course': self.test_preparation_course,
        }])


# ── prediction pipeline ──────────────────────────────────────────────────────
class PredictPipeline:
    def __init__(self):
        self.preprocessor = load_object(PREPROCESSOR_PATH)
        self.models = {}
        for subject in TRAINED_SUBJECTS:
            model_path = os.path.join('ScoreForge', 'artifacts', f'model_{subject}.pkl')
            if os.path.exists(model_path):
                self.models[subject] = load_object(model_path)

    def predict(self, features_df):
        """
        Takes a single-row DataFrame, returns dict of subject → predicted score.
        For subjects not in training data, uses a sensible default estimate.
        """
        X = self.preprocessor.transform(features_df)
        predictions = {}
        base_pred = None

        for subject, model in self.models.items():
            raw = float(model.predict(X)[0])
            predictions[subject] = round(max(0.0, min(100.0, raw)), 1)

        if predictions:
            base_pred = np.mean(list(predictions.values()))

        # For extra subjects not in training data, estimate from base
        all_subjects = [
            'math', 'chemistry', 'physics', 'english', 'linux', 'python',
            'biology', 'history', 'geography', 'economics', 'statistics', 'java'
        ]
        offsets = {
            'biology': +2, 'history': +1, 'geography': 0,
            'economics': -1, 'statistics': -3, 'java': -2
        }
        for subj in all_subjects:
            if subj not in predictions and base_pred is not None:
                noise = np.random.normal(0, 4)
                val = base_pred + offsets.get(subj, 0) + noise
                predictions[subj] = round(max(0.0, min(100.0, val)), 1)

        return predictions
