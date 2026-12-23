---
title: Indic Hate Speech Detector
emoji: 🔍
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Hate/offensive speech scores for en, hi, mr and bn comments
---

# Indic Hate Speech Detector

Scores comments in English, Hindi, Marathi and Bengali for hateful or offensive content with an
INT8 ONNX build of a fine-tuned MuRIL model, and scans the comments of a YouTube video. The Model
card page shows per-language results, baselines and the compression trade-off.

This Space contains only the serving code: FastAPI serves the API and the built React app from one
container, and the model is downloaded from the Hub at build time. Scores are meant to help human
moderators prioritise, not to make automatic decisions.
