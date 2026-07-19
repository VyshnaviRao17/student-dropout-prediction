"""
app.py
======
Flask backend for the Student Dropout Prediction System.
Returns rich per-metric analysis and intervention recommendations.
"""

import os
import pickle

import numpy as np
from flask import Flask, jsonify, render_template, request

# ── App setup ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

app = Flask(__name__)

# ── Load model ─────────────────────────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "model.pkl not found. Please run `python train_model.py` first."
    )

with open(MODEL_PATH, "rb") as f:
    model_data = pickle.load(f)

clf           = model_data["model"]
feature_names = model_data["feature_names"]
encoders      = model_data.get("encoders", {})

print(f"[OK] Model loaded  |  Features: {feature_names}")

# ── Motivation encoder ─────────────────────────────────────────────────────────
MOTIVATION_MAP = {"low": 0, "medium": 1, "high": 2}

def encode_motivation(value: str) -> int:
    le = encoders.get("motivation_level")
    if le is not None and hasattr(le, "classes_"):
        try:
            return int(le.transform([value])[0])
        except ValueError:
            pass
    return MOTIVATION_MAP.get(value.lower(), 1)


# ── Risk label ─────────────────────────────────────────────────────────────────
def risk_label(prob: float) -> str:
    if prob < 0.35:
        return "Low"
    elif prob < 0.65:
        return "Moderate"
    return "High"


# ── Per-metric analysis ────────────────────────────────────────────────────────
def analyse_metrics(attendance, gpa, study_hours, stress_level,
                    sleep_hours, motivation_level):
    """
    Returns a list of metric cards, each with:
      label, value, display_value, status (good/warn/critical),
      benchmark, insight
    """
    metrics = []

    # ── Attendance ─────────────────────────────────────────────────────────────
    if attendance >= 85:
        att_status  = "good"
        att_insight = "Attendance is strong. Consistent presence correlates highly with academic success."
    elif attendance >= 70:
        att_status  = "warn"
        att_insight = f"Attendance at {attendance:.0f}% is below the 85% threshold. Missing more than one class per week significantly elevates dropout risk."
    else:
        att_status  = "critical"
        att_insight = f"Critical: {attendance:.0f}% attendance is severely low. Immediate outreach is required — habitual absences are the #1 predictor of dropout."
    metrics.append({
        "key":           "attendance",
        "label":         "Attendance Rate",
        "value":         attendance,
        "display":       f"{attendance:.1f}%",
        "benchmark":     "≥ 85%",
        "status":        att_status,
        "insight":       att_insight,
        "pct":           min(attendance, 100),
    })

    # ── CGPA (10-point scale) ────────────────────────────────────────────────
    # thresholds: ≥6.5 good, ≥3.75 warn, below critical
    if gpa >= 6.5:
        gpa_status  = "good"
        gpa_insight = "CGPA is within a healthy range. Academic performance is not a primary concern."
    elif gpa >= 3.75:
        gpa_status  = "warn"
        gpa_insight = f"CGPA of {gpa:.2f}/10 is below the 6.5 benchmark. Targeted tutoring and structured study plans can reverse this trend before it becomes critical."
    else:
        gpa_status  = "critical"
        gpa_insight = f"CGPA of {gpa:.2f}/10 is dangerously low. This level of academic underperformance is strongly linked to withdrawal. Academic probation protocols should be reviewed."
    metrics.append({
        "key":       "gpa",
        "label":     "CGPA",
        "value":     gpa,
        "display":   f"{gpa:.2f} / 10",
        "benchmark": "≥ 6.5 / 10",
        "status":    gpa_status,
        "insight":   gpa_insight,
        "pct":       min((gpa / 10.0) * 100, 100),
    })

    # ── Study Hours ────────────────────────────────────────────────────────────
    if study_hours >= 4:
        study_status  = "good"
        study_insight = "Study hours are adequate. The student demonstrates disciplined academic engagement."
    elif study_hours >= 2:
        study_status  = "warn"
        study_insight = f"At {study_hours:.1f} hrs/day, study time falls short of the recommended 4 hours. Structured study blocks and accountability partners can help bridge this gap."
    else:
        study_status  = "critical"
        study_insight = f"Only {study_hours:.1f} hrs/day of study — well below minimum. This level of disengagement requires urgent counsellor intervention and academic restructuring."
    metrics.append({
        "key":       "study_hours",
        "label":     "Daily Study Hours",
        "value":     study_hours,
        "display":   f"{study_hours:.1f} hrs",
        "benchmark": "≥ 4 hrs",
        "status":    study_status,
        "insight":   study_insight,
        "pct":       min((study_hours / 8.0) * 100, 100),
    })

    # ── Stress ─────────────────────────────────────────────────────────────────
    if stress_level <= 4:
        stress_status  = "good"
        stress_insight = "Stress levels are well-managed. Psychological wellbeing supports sustained academic performance."
    elif stress_level <= 7:
        stress_status  = "warn"
        stress_insight = f"Stress index of {stress_level:.1f} is elevated. Recommend mindfulness workshops, workload reviews, and peer support groups to prevent burnout."
    else:
        stress_status  = "critical"
        stress_insight = f"Stress index of {stress_level:.1f}/10 is severe. Immediate psychological support is critical — chronic high stress is a primary driver of academic withdrawal."
    metrics.append({
        "key":       "stress_level",
        "label":     "Stress Index",
        "value":     stress_level,
        "display":   f"{stress_level:.1f} / 10",
        "benchmark": "≤ 4",
        "status":    stress_status,
        "insight":   stress_insight,
        "pct":       (stress_level / 10.0) * 100,   # higher = worse
        "inverted":  True,
    })

    # ── Sleep ──────────────────────────────────────────────────────────────────
    if 7 <= sleep_hours <= 9:
        sleep_status  = "good"
        sleep_insight = f"{sleep_hours:.0f} hours of sleep is optimal. Adequate rest is essential for cognitive function and emotional regulation."
    elif sleep_hours >= 6:
        sleep_status  = "warn"
        sleep_insight = f"At {sleep_hours:.0f} hrs/night, sleep is slightly insufficient. Even a 60-minute deficit impairs memory consolidation and test performance."
    else:
        sleep_status  = "critical"
        sleep_insight = f"Only {sleep_hours:.0f} hrs/night — chronic sleep deprivation. This severely impairs focus, memory, and stress resilience, dramatically increasing dropout likelihood."
    metrics.append({
        "key":       "sleep_hours",
        "label":     "Sleep per Night",
        "value":     sleep_hours,
        "display":   f"{sleep_hours:.0f} hrs",
        "benchmark": "7 – 9 hrs",
        "status":    sleep_status,
        "insight":   sleep_insight,
        "pct":       min((sleep_hours / 10.0) * 100, 100),
    })

    # ── Motivation ─────────────────────────────────────────────────────────────
    mot = motivation_level.lower()
    if mot == "high":
        mot_status  = "good"
        mot_insight = "High motivation is the strongest protective factor against dropout. Nurture this through goal-setting workshops and recognition programs."
    elif mot == "medium":
        mot_status  = "warn"
        mot_insight = "Medium motivation suggests disengagement risk. Mentorship, career counselling, and project-based learning can reignite intrinsic drive."
    else:
        mot_status  = "critical"
        mot_insight = "Low motivation is a serious red flag. Root causes (personal issues, wrong programme fit, financial stress) must be identified through one-on-one counselling."
    mot_pct = {"high": 100, "medium": 50, "low": 15}.get(mot, 50)
    metrics.append({
        "key":       "motivation_level",
        "label":     "Motivation Level",
        "value":     motivation_level,
        "display":   motivation_level.capitalize(),
        "benchmark": "High",
        "status":    mot_status,
        "insight":   mot_insight,
        "pct":       mot_pct,
    })

    return metrics


# ── Intervention recommendations ───────────────────────────────────────────────
def build_interventions(risk, metrics):
    """Return a prioritised list of intervention cards."""
    critical = [m for m in metrics if m["status"] == "critical"]
    warned   = [m for m in metrics if m["status"] == "warn"]

    interventions = []

    # Priority 1 — always critical items
    for m in critical:
        if m["key"] == "attendance":
            interventions.append({
                "priority": "Immediate",
                "title":    "Attendance Recovery Programme",
                "body":     "Assign a dedicated academic advisor. Implement weekly check-ins, attendance alerts, and a structured catch-up timetable. Investigate root causes (transport, health, finances).",
                "icon":     "&#128197;"
            })
        elif m["key"] == "gpa":
            interventions.append({
                "priority": "Immediate",
                "title":    "Academic Intensive Support",
                "body":     "Enroll the student in a peer-tutoring programme. Break down coursework into micro-goals. Consider temporary course load reduction and academic probation review.",
                "icon":     "&#127891;"
            })
        elif m["key"] == "stress_level":
            interventions.append({
                "priority": "Immediate",
                "title":    "Crisis-Level Psychological Support",
                "body":     "Refer to campus mental health services immediately. Explore relaxation therapy, CBT workshops, and a temporary reduction in academic demands to prevent collapse.",
                "icon":     "&#129504;"
            })
        elif m["key"] == "sleep_hours":
            interventions.append({
                "priority": "Immediate",
                "title":    "Sleep Health Intervention",
                "body":     "Connect with health services to assess sleep disorders. Provide a sleep hygiene programme and evaluate whether workload or financial pressures are causing sleep deprivation.",
                "icon":     "&#127769;"
            })
        elif m["key"] == "motivation_level":
            interventions.append({
                "priority": "Immediate",
                "title":    "Motivational Re-engagement",
                "body":     "Conduct a one-on-one career alignment session. Explore programme transfer options, mentorship pairings, and short-term achievable milestones to rebuild academic identity.",
                "icon":     "&#128293;"
            })
        elif m["key"] == "study_hours":
            interventions.append({
                "priority": "Immediate",
                "title":    "Structured Study Plan",
                "body":     "Assign a learning coach to build a personalised timetable. Introduce focus techniques (Pomodoro, deep work blocks) and monitor compliance through weekly check-ins.",
                "icon":     "&#128336;"
            })

    # Priority 2 — warning items (add if not already covered)
    existing_keys = {i["icon"] for i in interventions}
    for m in warned:
        if m["key"] == "attendance" and "&#128197;" not in existing_keys:
            interventions.append({
                "priority": "Short-Term",
                "title":    "Attendance Monitoring",
                "body":     "Set up automated attendance alerts at the 80% mark. Pair the student with a peer accountability partner and review any personal barriers to attendance.",
                "icon":     "&#128197;"
            })
        elif m["key"] == "gpa" and "&#127891;" not in existing_keys:
            interventions.append({
                "priority": "Short-Term",
                "title":    "Academic Skills Workshop",
                "body":     "Enroll in study skills and examination strategy workshops. Provide access to past papers, study groups, and supplemental instruction sessions.",
                "icon":     "&#127891;"
            })
        elif m["key"] == "stress_level" and "&#129504;" not in existing_keys:
            interventions.append({
                "priority": "Short-Term",
                "title":    "Wellbeing & Stress Management",
                "body":     "Recommend mindfulness or yoga sessions available on campus. Review upcoming deadlines to redistribute workload pressure.",
                "icon":     "&#129504;"
            })
        elif m["key"] == "motivation_level" and "&#128293;" not in existing_keys:
            interventions.append({
                "priority": "Short-Term",
                "title":    "Engagement & Mentorship",
                "body":     "Connect the student with a senior peer mentor in their discipline. Introduce extracurricular projects aligned with their career interests.",
                "icon":     "&#128293;"
            })
        elif m["key"] == "study_hours" and "&#128336;" not in existing_keys:
            interventions.append({
                "priority": "Short-Term",
                "title":    "Study Habit Coaching",
                "body":     "Provide access to a learning commons with scheduled open hours. Introduce time-blocking strategies and digital tools for task management.",
                "icon":     "&#128336;"
            })

    # Default for low risk
    if not interventions:
        interventions.append({
            "priority": "Preventive",
            "title":    "Sustain & Strengthen",
            "body":     "This student is performing well. Maintain engagement through scholarship opportunities, leadership programmes, and honours courses to build long-term academic momentum.",
            "icon":     "&#127942;"
        })
        interventions.append({
            "priority": "Preventive",
            "title":    "Ongoing Wellness Monitoring",
            "body":     "Even low-risk students benefit from termly wellbeing check-ins. Ensure access to career guidance and financial aid information proactively.",
            "icon":     "&#129505;"
        })

    return interventions[:4]   # cap at 4 cards


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or request.form

        attendance       = float(data["attendance"])
        cgpa             = float(data["gpa"])          # user enters 0–10
        study_hours      = float(data["study_hours"])
        stress_level     = float(data["stress_level"])
        sleep_hours      = float(data["sleep_hours"])
        motivation_level = str(data["motivation_level"])

        # Convert CGPA (0–10) → GPA (0–4) for the trained model
        gpa_for_model = round((cgpa / 10.0) * 4.0, 4)

        motivation_encoded = encode_motivation(motivation_level)

        feature_map = {
            "attendance":       attendance,
            "gpa":              gpa_for_model,   # normalised 0–4 for model
            "study_hours":      study_hours,
            "stress_level":     stress_level,
            "sleep_hours":      sleep_hours,
            "motivation_level": motivation_encoded,
        }
        feature_vector = [feature_map[f] for f in feature_names]
        X = np.array(feature_vector).reshape(1, -1)

        proba        = clf.predict_proba(X)[0]
        dropout_prob = float(proba[1])
        risk         = risk_label(dropout_prob)

        # Pass raw cgpa (0–10) to analyse_metrics for display
        metrics       = analyse_metrics(attendance, cgpa, study_hours,
                                        stress_level, sleep_hours, motivation_level)
        interventions = build_interventions(risk, metrics)

        critical_count = sum(1 for m in metrics if m["status"] == "critical")
        warn_count     = sum(1 for m in metrics if m["status"] == "warn")

        return jsonify({
            "success":        True,
            "risk":           risk,
            "probability":    round(dropout_prob * 100, 1),
            "metrics":        metrics,
            "interventions":  interventions,
            "critical_count": critical_count,
            "warn_count":     warn_count,
        })

    except (KeyError, ValueError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"success": False, "error": f"Server error: {exc}"}), 500


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n[*] Student Dropout Prediction System — Enhanced")
    print("    Visit http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
