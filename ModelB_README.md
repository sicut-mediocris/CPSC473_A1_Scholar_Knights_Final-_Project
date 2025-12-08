#  Algerian Forest Fire Prediction (Raw Weather Data)

##  Project Overview
This project focuses on predicting forest fire risks using **raw meteorological data** (Temperature, Humidity, Wind, Rain).

Unlike traditional approaches that rely on pre-calculated fire indices (like FWI or FFMC), this model attempts to predict fire occurrences using only basic weather station metrics. This simulates a real-world scenario where advanced forestry calculations might not be available, testing the power of Machine Learning to derive those patterns from scratch.

* **Model Type:** Binary Classification (Fire vs. No Fire)
* **Algorithm:** Random Forest Classifier
* **Dataset:** Algerian Forest Fires Dataset (UCI Machine Learning Repository)

---

##  The Dataset
The dataset includes 244 instances of fire and non-fire data from two regions of Algeria (Bejaia and Sidi Bel-abbes).

| Feature Used | Description |
| :--- | :--- |
| **Temperature** | Max temperature at noon (Celsius) |
| **RH** | Relative Humidity (%) |
| **Ws** | Wind Speed (km/h) |
| **Rain** | Total day rainfall (mm) |

> **Note:** We intentionally excluded the "Fire Weather Indices" (FFMC, DMC, DC, ISI, FWI) to test the model's ability to learn purely from raw weather data.

---

##  Model Performance
Because this model uses only 4 raw features (instead of the full 12 including scientific indices), it serves as a baseline "stress test" for forest fire prediction.

* **Accuracy:** ~85% (Varies slightly based on random split)
* **Key Insight:** The model successfully identifies high-risk days using only basic weather data, though it naturally performs slightly below models that have access to pre-calculated fuel moisture codes.

### Visualizations
The script generates two key insights:
1.  **Confusion Matrix:** Shows exactly where the model confuses "Fire" and "No Fire."
2.  **Feature Importance:** Visualizes which weather factor (Temp vs. Wind vs. Rain) is the strongest predictor of fire.

---

##  Future Improvements
* **Feature Engineering:** Manually calculate the FWI (Fire Weather Index) from the raw data to improve accuracy.
* **Hyperparameter Tuning:** Use GridSearch to find the perfect number of trees for the Random Forest.
* **Data Augmentation:** Incorporate historical data from other similar Mediterranean climates (e.g., Portugal) to increase the training set size.

---
* **Derek Binemma** - Model Development (Full Indices Approach)

> *This project was developed for CPSC 473.*
