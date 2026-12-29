"""Streamlit Community Cloud deployment entry point for PolicyFinder.

Streamlit Community Cloud (and `streamlit run` without an explicit file)
looks for a file named **`streamlit_app.py`** as the default application
entry point. This file is a thin wrapper that delegates to the real
application in `app.py`, so all application logic stays in one place and
this file only exists to make deployment straightforward.

Why a separate file?
-------------------
When you deploy on Streamlit Community Cloud you specify the entry-point
file. Using the conventional name `streamlit_app.py` means the deployment
works out of the box with no extra configuration, and reviewers can
recognise it immediately as the file the platform runs.

Locally you can run the exact same app with either command:

    streamlit run streamlit_app.py
    streamlit run app.py

Both start the identical PolicyFinder application.
"""
from app import main

# Run the application. Streamlit calls this module as the entry point.
main()
