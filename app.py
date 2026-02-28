from flask import Flask, render_template, request
import pandas as pd
import joblib
import hashlib
import random

app = Flask(__name__)

xgb_model = joblib.load("xgb_model.pkl")

base_features = [
    "timing_std_dev",
    "linguistic_diversity",
    "comment_similarity",
    "engagement_burst_score",
    "network_clustering_coef",
    "follower_following_ratio"
]

def generate_behaviour(username):
    seed = int(hashlib.md5(username.encode()).hexdigest(), 16) % (10**8)
    random.seed(seed)

    behaviour = {
        "timing_std_dev": random.uniform(0.5, 5.0),
        "linguistic_diversity": random.uniform(0.3, 0.9),
        "comment_similarity": random.uniform(0.1, 0.9),
        "engagement_burst_score": random.uniform(0.1, 0.9),
        "network_clustering_coef": random.uniform(0.1, 0.9),
        "follower_following_ratio": random.uniform(0.2, 3.0)
    }

    suspicious_keywords = ["crypto", "official", "free", "giveaway", "shop"]

    for word in suspicious_keywords:
        if word in username.lower():
            behaviour["comment_similarity"] += 0.2
            behaviour["engagement_burst_score"] += 0.2
            behaviour["network_clustering_coef"] += 0.2
            behaviour["linguistic_diversity"] -= 0.1

    return behaviour


def classify_threat(prob):
    if prob > 75:
        return "Coordinated Bot Cluster", "High"
    elif prob > 50:
        return "Artificial Amplification Network", "Medium"
    elif prob > 30:
        return "Suspicious Behaviour Pattern", "Low"
    else:
        return "Organic Behaviour", "Low"


@app.route("/", methods=["GET", "POST"])
def index():

    result = None

    if request.method == "POST":

        username = request.form.get("username")

        if username:

            behaviour = generate_behaviour(username)
            df = pd.DataFrame([behaviour])
            df["anomaly_score"] = 0.5

            final_features = base_features + ["anomaly_score"]

            bot_prob = float(
                xgb_model.predict_proba(df[final_features])[0][1]
            ) * 100

            threat_label, risk_level = classify_threat(bot_prob)

            # Risk breakdown (derived from features)
            timing_risk = behaviour["timing_std_dev"] * 20
            linguistic_risk = (1 - behaviour["linguistic_diversity"]) * 100
            network_risk = behaviour["network_clustering_coef"] * 100
            burst_risk = behaviour["engagement_burst_score"] * 100

            intelligence_summary = f"""
Intelligence Assessment for @{username}:

Classification: {threat_label}
Bot Probability: {round(bot_prob,2)}%

Behavioural signals indicate elevated coordination metrics
in timing, clustering, and burst engagement patterns.
Further monitoring recommended if classified as high risk.
"""

            result = {
                "username": username,
                "bot_probability": round(bot_prob, 2),
                "threat_label": threat_label,
                "risk_level": risk_level,
                "timing_risk": round(timing_risk, 2),
                "linguistic_risk": round(linguistic_risk, 2),
                "network_risk": round(network_risk, 2),
                "burst_risk": round(burst_risk, 2),
                "features": list(behaviour.keys()),
                "feature_values": list(behaviour.values()),
                "intelligence_summary": intelligence_summary
            }

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)