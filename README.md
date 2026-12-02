Instructions for Set Up (also in pdf with same name)
Download the complete file from GitHub. It should be named cryocooler-virtual-lab, and already in the correct formatting.
Open a terminal (Windows Powershell) in this file, using cd (file path) to do so.
Code to execute in the terminal after opening file:
  python -m venv venv
    This creates a virtual environment for this project, keeping the downloaded libraries separate on your computer.
  venv\Scripts\Activate.ps1
    If error because it is disabled:
      Set-ExecutionPolicy -Scope Process RemoteSigned
      venv\Scripts\Activate.ps1
        There should now be a (venv) at the beginning of the terminal line.
  pip install -r requirements.txt
  python tests\validate.py
    Runs validation checks.
  streamlit run app.py
    Will open the app in a browser, if not automatically then use the url given in the terminal.
Follow instructions on the model for usage.
