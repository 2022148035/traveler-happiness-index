A Python-based project analyzing traveler happiness across global cities using THI (Traveler Happiness Index).

Project Overview

This project aims to answer the question:
“Which city provides the highest level of happiness for travelers?”

To quantify traveler happiness, the project defines a custom index called THI (Traveler Happiness Index) using six normalized indicators:
	Tourist Rating
	Hotel Price (USD)
	Safety Index
	•PM2.5 (Air Quality)
	Transit Score
	Green Space Percentage

Negative-direction variables (hotel price, PM2.5) were reversed so that all indicators follow a consistent “higher is better” direction.

Data Sources

Data was constructed from publicly available sources:
TripAdvisor
Numbeo
IQAir
Hotels.com
Seoul / Tokyo / Singapore / Taipei Open Data

Raw data: cities.csv
Processed data: cities_processed_with_thi.csv

THI Calculation

THI is computed as the average of six normalized factors:
THI = (tourist_rating + safety_index + transit_score + green_space_pct + price_good + pm25_good) / 6

Repository Structure

analyze.py — main analysis script
cities.csv — raw dataset
cities_processed_with_thi.csv — processed dataset with THI
figs/
• correlation_matrix.png
• thi_ranking.png

How to Run

Install required packages:
pip install pandas numpy matplotlib scikit-learn

Run:
python analyze.py

Outputs are saved under figs/:
• correlation_matrix.png
• thi_ranking.png

Processed data is saved as:
• cities_processed_with_thi.csv

Results Summary
	•	Singapore, Tokyo, and Seoul recorded the highest THI scores.
	•	Safety, air quality, and transit accessibility strongly influence traveler happiness.
	•	Simple regression showed high explanatory power (R² = 0.904).

Author

Chenhao Yu
