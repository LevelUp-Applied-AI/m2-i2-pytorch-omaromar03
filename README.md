[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/YUvA8hIt)
# Integration 2 — PyTorch: Housing Price Prediction

**Module 2 — Programming for AI & Data Science**

See the [Module 2 Integration Task Guide](https://levelup-applied-ai.github.io/aispire-14005-pages/modules/module-2/learner/integration-guide) for full instructions.

---

## Quick Reference

**File to complete:** `train.py`

**Install PyTorch before running:**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**Branch:** `integration-2/pytorch`

**Submit:** PR URL → TalentLMS Unit 8 text field
# M2-I2 PyTorch Housing Price Prediction

## Overview
This project predicts apartment prices in Jordanian Dinars (JOD) using a simple PyTorch neural network.

## Target Variable
- `price_jod`: the apartment price in Jordanian Dinars

## Input Features
The model uses 5 input features:
- `area_sqm`
- `bedrooms`
- `floor`
- `age_years`
- `distance_to_center_km`

## Model Architecture
The neural network architecture is:
- Linear(5, 32)
- ReLU
- Linear(32, 1)

## Training Configuration
- Epochs: 100
- Optimizer: Adam
- Learning Rate: 0.01
- Loss Function: MSELoss

## Training Outcome
The model was trained for 100 epochs, and the loss decreased during training.
Final loss value: [PUT YOUR FINAL LOSS HERE]

## Observation
The loss decreased quickly in the early epochs and then continued decreasing more gradually as training progressed.

## Output
After training, the script saves predictions to:
- `predictions.csv`

This file contains:
- `actual`
- `predicted`