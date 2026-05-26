# 🏷️ Named Entity Recognition (NER) Tagger

A sleek, web-based Python application that instantly extracts named entities—such as **People**, **Organizations**, **Locations**, and **Miscellaneous entities**—from any raw text. Built using the **Hugging Face `pipeline` API** and wrapped in a responsive **Gradio UI**, this app is fully optimized and deployed onto **Hugging Face Spaces**.

## 🚀 Live Demo: https://huggingface.co/spaces/svont/NER
---

## ✨ Features
* **State-of-the-Art Accuracy:** Powered by the `dbmdz/bert-large-cased-finetuned-conll03-english` model.
* **Smart Token Aggregation:** Groups sub-word splits together automatically so entities like `"Elon Musk"` or `"San Francisco"` display as whole phrases instead of broken tokens.
* **Interactive UI:** A modern Gradio theme featuring built-in highlighted text displays and pre-loaded test examples.
* **Production-Ready:** Production pipelines cached locally to ensure lightning-fast inference times.

---

## 🏗️ Project Architecture & Files

```text
├── app.py             # Main Python script containing Gradio UI & Hugging Face pipeline
├── requirements.txt   # Dependencies required to run the application
└── README.md          # Project documentation
