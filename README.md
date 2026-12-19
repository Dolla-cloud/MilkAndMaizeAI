@'
# MilkAndMaizeAI — Codebase Guide

A modular Python and Streamlit application organized around separating interactive UI rendering (`app.py`) from domain modeling logic (`milk_model.py` and `maize_model.py`), while keeping local data, trained artifacts, and virtual environments out of version control.

## How the Code Fits Together

```text
User Inputs & Controls (Streamlit UI)
              │
              ▼
         ┌────────┐
         │ app.py │  ──► Coordinates layout, state, and user actions
         └────────┘
          ╱        ╲
         ▼          ▼
┌──────────────┐  ┌───────────────┐
│milk_model.py │  │maize_model.py │  ──► Domain data prep, training & inference
└──────────────┘  └───────────────┘
